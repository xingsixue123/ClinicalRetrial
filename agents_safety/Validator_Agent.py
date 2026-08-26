import pandas as pd
import numpy as np
import os
import sys
from typing import Dict, Any, List, Optional, Tuple
import json
from dataclasses import dataclass
import re

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)

from agents_base.LLM_Agent import LLMAgent
from tools.tool_wrapper import ToolWrapper
from utils.agent_utils import SAFETY_CONFIG


class ValidatorAgent:
    """
    Safety-focused Validator Agent for clinical trial redesign.

    Role:
      - Acts as a safety + design integrity gatekeeper on top of the Analysis/Augment agents.
      - Uses cached tools (drug / disease / PubMed) and adverse event parsing.
      - Applies archetype-aware rules (e.g., PK_SAFETY_FOLLOWUP) when judging
        primary outcomes and dosage.

    Validates:
      - LIST aspects: eligibility criteria (drug–disease safety, organ-system alignment
        with observed toxicities, design integrity).
      - STRING aspects: dosage (dose–toxicity safety, efficacy preservation),
        target_primary_outcome (alignment with trial archetype and failure mode).

    Design goals:
      - Behave more like a cautious clinical expert:
          * Prefer changes that directly address the observed failure signal
            (organ systems / mechanisms from adverse events).
          * Avoid over-restrictive, low-yield exclusions that are unrelated to the failure.
          * Encourage PK/safety-centric primary endpoints when the redesign archetype
            is PK_SAFETY_FOLLOWUP.
      - Avoid trial-specific hacks; keep rules generalizable.
      
    NEW: AE caching optimization to avoid redundant parsing across aspects.
    """

    def __init__(self, llm_agent: LLMAgent, date: str = None, use_gpu: bool = True):
        self.llm = llm_agent
        self.agent_name = "SafetyValidatorAgent"
        self.step_type = "validation"
        self.config = SAFETY_CONFIG
        self.tool_wrapper = ToolWrapper(llm_agent=llm_agent, use_gpu=use_gpu)
        self.date = date

        # Cache tool results per trial to avoid redundant searches
        self._tool_cache = {
            'drugs': {},      # {drug_name: result}
            'diseases': {},   # {disease_name: result}
            'pubmed': {}      # {query: result}
        }

        # Shared adverse event analysis (parsed once, cached to disk - NEW)
        self._ae_analysis_cache: Optional[str] = None

        # Store current trial_context for archetype-aware validation
        self._current_trial_context: Dict[str, Any] = {}

    def execute(self, original_json_path: str, output_dir: str = './results/pruned') -> str:
        """Validate augmentations with safety focus and cost optimization."""

        # Clear in-memory cache for new trial
        self._tool_cache = {'drugs': {}, 'diseases': {}, 'pubmed': {}}
        self._ae_analysis_cache = None
        self._current_trial_context = {}

        # Load original chain
        with open(original_json_path, 'r') as f:
            retrial_chain = json.load(f)

        trial_data = retrial_chain["trial_data"]
        aspect_li = retrial_chain["aspect_li"]
        self._current_trial_context = retrial_chain.get("trial_context", {}) or {}
        nct_id = trial_data.get("nct_id", "UNKNOWN")

        print(f"\n{'='*80}")
        print(f"VALIDATING: {nct_id}")
        print(f"{'='*80}")

        # ====================================================================
        # NEW: LOAD OR PARSE ADVERSE EVENTS (WITH DISK CACHING)
        # ====================================================================
        
        # Determine cache directory (same as Analysis Agent)
        failure_reason = trial_data.get('failure_reason', '')
        if "enroll" in failure_reason.lower():
            task_type = "enrollment"
        elif "safety" in failure_reason.lower():
            task_type = "safety"
        elif "efficacy" in failure_reason.lower():
            task_type = "efficacy"
        else:
            task_type = "safety"
        
        cache_dir = os.path.join(project_root, f"results/{task_type}/{nct_id}")
        os.makedirs(cache_dir, exist_ok=True)
        ae_cache_path = os.path.join(cache_dir, "cached_validator_ae_summary.json")
        
        # Try to load from cache
        ae_summary_loaded = self._load_ae_summary_from_cache(ae_cache_path)
        
        if ae_summary_loaded:
            print(f"  [CACHE] Loaded AE summary from: {ae_cache_path}")
            self._ae_analysis_cache = ae_summary_loaded
        else:
            print(f"  [LLM] No cached AE summary found, parsing adverse events...")
            self._ae_analysis_cache = self._parse_adverse_events_summary(trial_data)
            self._save_ae_summary_to_cache(self._ae_analysis_cache, ae_cache_path)
            print(f"  [CACHE] Saved AE summary to: {ae_cache_path}")
        
        print(f"  [AE SUMMARY] {self._ae_analysis_cache[:150]}...")

        # Initialize stats
        validation_stats = {
            "total_aspects": len(aspect_li),
            "total_augmentations": sum(len(a["augment"]["augment_val_li"]) for a in aspect_li),
            "valid_augmentations": 0,
            "invalid_augmentations": 0,
            "aspects_fully_removed": 0,
            "delete_actions_skipped": 0,
            "dosage_modifications_validated": 0,
            "outcome_modifications_validated": 0,
            "tool_calls": {"drug": 0, "disease": 0, "pubmed": 0}
        }

        validated_aspect_li = []

        for aspect_idx, aspect in enumerate(aspect_li):
            action_type = aspect["analysis"]["action_type"]
            aspect_name = aspect["aspect_name"]
            aspect_type = aspect.get("aspect_type", "list")  # Defensive check

            print(f"\n  [{aspect_idx+1}/{len(aspect_li)}] Validating: {aspect_name} "
                  f"({action_type}, type={aspect_type})")

            # DELETE actions: Skip validation (removal is inherently protective)
            if action_type == "DELETE":
                print(f"    [DELETE] Skipping validation - removal is inherently safety-protective")
                validation_stats["delete_actions_skipped"] += 1
                validation_stats["valid_augmentations"] += len(aspect["augment"]["augment_val_li"])

                aspect["augment"]["validation_results"] = [
                    {
                        "index": i,
                        "augmented_value": aug,
                        "valid": True,
                        "reason": "DELETE action - removal is inherently safety-protective."
                    }
                    for i, aug in enumerate(aspect["augment"]["augment_val_li"])
                ]
                validated_aspect_li.append(aspect)
                continue

            # MODIFY and ADD actions: Validate for safety + integrity
            validated_aspect = self._validate_single_aspect(
                trial_data=trial_data,
                trial_context=self._current_trial_context,
                aspect=aspect,
                validation_stats=validation_stats
            )

            if validated_aspect is None:
                validation_stats["aspects_fully_removed"] += 1
                validation_stats["invalid_augmentations"] += len(aspect["augment"]["augment_val_li"])
                print(f"    [PRUNED] All augmentations invalid - aspect removed")
            else:
                num_original = len(aspect["augment"]["augment_val_li"])
                num_valid = len(validated_aspect["valid_augmentations"])
                num_invalid = num_original - num_valid

                validation_stats["valid_augmentations"] += num_valid
                validation_stats["invalid_augmentations"] += num_invalid

                print(f"    [RESULT] {num_valid}/{num_original} augmentations valid")

                if num_valid > 0:
                    updated_aspect = aspect.copy()
                    updated_aspect["augment"]["augment_val_li"] = aspect["augment"]["augment_val_li"]
                    updated_aspect["augment"]["validation_results"] = [
                        {
                            "index": i,
                            "augmented_value": aug,
                            "valid": any(
                                r["index"] == i and r["valid"]
                                for r in validated_aspect["reasons"]
                            ),
                            "reason": next(
                                (r["reason"] for r in validated_aspect["reasons"]
                                 if r["index"] == i),
                                ""
                            )
                        }
                        for i, aug in enumerate(aspect["augment"]["augment_val_li"])
                    ]
                    validated_aspect_li.append(updated_aspect)
                else:
                    validation_stats["aspects_fully_removed"] += 1

        # Build pruned chain
        pruned_chain = {
            "trial_data": trial_data,
            "model_config": retrial_chain.get("model_config", {}),
            "trial_context": self._current_trial_context,
            "react_reasoning": retrial_chain.get("react_reasoning", {}),
            "failure_analysis": retrial_chain.get("failure_analysis", ""),
            "aspect_li": validated_aspect_li,
            "validation_stats": validation_stats
        }

        # Save pruned chain
        os.makedirs(output_dir, exist_ok=True)
        pruned_json_path = os.path.join(
            output_dir,
            f"{nct_id}_reasoning_chain_pruned.json"
        )

        with open(pruned_json_path, 'w') as f:
            json.dump(pruned_chain, f, indent=2)

        print(f"\n{'='*80}")
        print(f"VALIDATION SUMMARY")
        print(f"{'='*80}")
        print(f"  Total Aspects: {validation_stats['total_aspects']}")
        print(f"  Total Augmentations: {validation_stats['total_augmentations']}")
        print(f"  Valid: {validation_stats['valid_augmentations']}")
        print(f"  Invalid: {validation_stats['invalid_augmentations']}")
        print(f"  Aspects Removed: {validation_stats['aspects_fully_removed']}")
        print(f"  DELETE Skipped: {validation_stats['delete_actions_skipped']}")
        print(
            f"  Tool Calls: Drug={validation_stats['tool_calls']['drug']}, "
            f"Disease={validation_stats['tool_calls']['disease']}, "
            f"PubMed={validation_stats['tool_calls']['pubmed']}"
        )
        print(f"\n✓ Pruned chain saved: {pruned_json_path}")

        return pruned_json_path

    # ========================================================================
    # NEW: AE CACHING (DISK-BASED)
    # ========================================================================
    
    def _load_ae_summary_from_cache(self, cache_path: str) -> Optional[str]:
        """Load AE summary from cache file."""
        if not os.path.exists(cache_path):
            return None
        
        try:
            with open(cache_path, 'r') as f:
                cached_data = json.load(f)
            
            # Verify cache structure
            if "ae_summary" not in cached_data:
                return None
            
            return cached_data["ae_summary"]
        
        except Exception as e:
            print(f"  [CACHE] Error loading AE summary: {e}")
            return None
    
    def _save_ae_summary_to_cache(self, ae_summary: str, cache_path: str):
        """Save AE summary to cache file."""
        cache_data = {
            "ae_summary": ae_summary,
            "timestamp": pd.Timestamp.now().isoformat(),
            "version": "1.0_validator_ae_cache"
        }
        
        try:
            with open(cache_path, 'w') as f:
                json.dump(cache_data, f, indent=2)
        except Exception as e:
            print(f"  [CACHE] Error saving AE summary: {e}")

    # ========================================================================
    # ADVERSE EVENT PARSING (CALLED ONCE, CACHED)
    # ========================================================================

    def _parse_adverse_events_summary(self, trial_data: Dict) -> str:
        """
        Parse adverse events ONCE and cache for all aspects.
        Extract key toxicities and organ systems.
        """
        adverse_events = trial_data.get('adverse_events', 'No adverse events reported')

        if not adverse_events or adverse_events == 'No adverse events reported':
            return "No adverse events reported"

        ae_lower = adverse_events.lower()

        toxicities = []
        # Very light organ-system tagging; generic, not trial-specific.
        if any(k in ae_lower for k in ['hepatotoxicity', 'liver', 'ast', 'alt']):
            toxicities.append('hepatotoxicity')
        if any(k in ae_lower for k in ['nephrotoxicity', 'renal', 'kidney', 'creatinine']):
            toxicities.append('nephrotoxicity')
        if any(k in ae_lower for k in ['neutropenia', 'myelosuppression', 'anc']):
            toxicities.append('myelosuppression')
        if any(k in ae_lower for k in ['cardiotoxicity', 'cardiac', 'qtc']):
            toxicities.append('cardiotoxicity')
        if any(k in ae_lower for k in ['gi', 'gastrointestinal', 'diarrhea', 'nausea']):
            toxicities.append('GI toxicity')
        if any(k in ae_lower for k in ['hemorrhage', 'bleed', 'anemia', 'inr']):
            toxicities.append('bleeding / hematologic risk')

        has_grade_3_plus = any(k in ae_lower for k in ['grade 3', 'grade 4', 'grade 5'])

        summary = (
            f"Adverse Events: {adverse_events[:200]}... | "
            f"Primary Toxicities: {', '.join(toxicities) if toxicities else 'General'} | "
            f"Grade 3+: {'Yes' if has_grade_3_plus else 'Not mentioned'}"
        )

        return summary

    # ========================================================================
    # SINGLE ASPECT VALIDATION
    # ========================================================================

    def _validate_single_aspect(
        self,
        trial_data: Dict,
        trial_context: Dict,
        aspect: Dict,
        validation_stats: Dict
    ) -> Optional[Dict]:
        """Validate a single aspect (dispatch based on aspect_type)."""

        aspect_type = aspect.get("aspect_type", "list")  # Defensive check
        aspect_name = aspect["aspect_name"]

        if aspect_type == 'list':
            # Eligibility criteria
            return self._validate_list_aspect(trial_data, trial_context, aspect, validation_stats)

        elif aspect_type == 'string':
            if aspect_name == 'dosage':
                validation_stats["dosage_modifications_validated"] += 1
                return self._validate_dosage_aspect(trial_data, trial_context, aspect, validation_stats)
            elif aspect_name == 'target_primary_outcome':
                validation_stats["outcome_modifications_validated"] += 1
                return self._validate_outcome_aspect(trial_data, trial_context, aspect, validation_stats)
            else:
                # Unknown string aspect - accept but annotate
                print(f"    [WARNING] Unknown string aspect: {aspect_name}, accepting all augmentations")
                return {
                    "valid_augmentations": aspect["augment"]["augment_val_li"],
                    "reasons": [
                        {
                            "index": i,
                            "valid": True,
                            "reason": (
                                "Unknown string aspect type - validation skipped; "
                                "manual review recommended."
                            )
                        }
                        for i in range(len(aspect["augment"]["augment_val_li"]))
                    ]
                }

        else:
            print(f"    [ERROR] Unknown aspect_type: {aspect_type}")
            return None

    # ========================================================================
    # LIST ASPECT VALIDATION (eligibility criteria)
    # ========================================================================

    def _validate_list_aspect(
        self,
        trial_data: Dict,
        trial_context: Dict,
        aspect: Dict,
        validation_stats: Dict
    ) -> Optional[Dict]:
        """
        Validate eligibility criteria with safety focus.

        Emphasis:
          - Prefer augmentations that directly address organ systems and mechanisms
            implicated in the observed toxicities (from adverse_events_summary).
          - Be cautious about broad comorbidity exclusions that:
              * do not clearly connect to the failure mechanism, AND
              * would drastically shrink the population without strong safety benefit.
        """

        action_type = aspect["analysis"]["action_type"]

        # Step 1: Detect tool needs (aspect-specific)
        tool_needs = self._detect_tool_needs_aspect_specific(aspect, trial_data)

        # Step 2: Fetch tool context (max 2 tools per aspect, use cache)
        tool_context = self._fetch_tool_context(tool_needs, validation_stats)

        # Step 3: Build validation prompt
        summary = trial_data.get('summary', 'N/A')
        if len(summary) > 500:
            summary = summary[:500] + "..."

        ae_summary = self._ae_analysis_cache or "No adverse events reported"

        redesign_archetype = (trial_context.get('redesign_archetype', '') or '').upper()
        failure_reason = (trial_data.get('failure_reason', '') or '').lower()

        trial_context_xml = f"""<trial_context>
<nct_id>{trial_data.get('nct_id', 'N/A')}</nct_id>
<condition>{trial_data.get('condition', 'N/A')}</condition>
<intervention>{trial_data.get('intervention/intervention_name', 'N/A')}</intervention>
<failure_reason>{failure_reason}</failure_reason>
<redesign_archetype>{redesign_archetype}</redesign_archetype>
<adverse_events_summary>{ae_summary}</adverse_events_summary>
<summary>{summary}</summary>
</trial_context>"""

        tool_context_xml = ""
        if tool_context:
            tool_context_xml = "\n<critical_safety_information>\n"
            tool_context_xml += "USE THIS INFORMATION TO CHECK FOR CONTRAINDICATIONS AND ORGAN-SYSTEM RISKS:\n"
            for key, value in tool_context.items():
                tool_context_xml += f"<{key}>{value}</{key}>\n"
            tool_context_xml += "</critical_safety_information>\n"

        aspect_xml = f"""<aspect>
<action_type>{action_type}</action_type>
<aspect_name>{aspect['aspect_name']}</aspect_name>
<aspect_index>{aspect.get('aspect_index', 'N/A')}</aspect_index>
<original_value>{aspect['original_value']}</original_value>
<strategy>{aspect['analysis']['strategy']}</strategy>
<augmentations>
{self._format_augmentations_xml(aspect['augment']['augment_val_li'])}
</augmentations>
</aspect>"""

        prompt = f"""You are a cautious clinical trialist validating proposed eligibility criteria modifications.

Goal: ACCEPT only those augmentations that are:
  - Mechanistically aligned with the observed failure mode and adverse events.
  - Objectively measurable.
  - Proportionate in restrictiveness to the safety benefit they provide.

{trial_context_xml}
{tool_context_xml}
<aspect_to_validate>
{aspect_xml}
</aspect_to_validate>

<validation_rules>
1. LINK TO FAILURE MECHANISM:
   - Use <adverse_events_summary> and, if provided, <critical_safety_information>.
   - Prefer exclusions that directly target the ORGAN SYSTEMS and PATHWAYS implicated
     by the observed serious AEs (e.g., if hemorrhage/anemia/coagulopathy, prioritize
     bleeding/hematologic/coagulation risk factors and related comorbidities).
   - Downgrade or reject exclusions that are only loosely connected to the failure
     mechanism and mainly decrease enrollment without clear safety gain.

2. CONTRAINDICATION AND INTERACTION CHECK:
   - Consider drug–disease and drug–drug interactions using critical_safety_information.
   - Flag an augmentation as INVALID if it introduces a clear contraindicated
     drug–disease combination or contradicts known safety profiles.

3. PROPORTIONALITY AND ENROLLMENT IMPACT:
   - Strongly prefer **targeted** exclusions (e.g., specific bleeding disorders,
     clinically significant anemia, severe coagulopathy) over very broad "fragility"
     criteria that could exclude large populations without directly addressing the
     observed toxicity.
   - If an exclusion is extremely restrictive and only weakly linked to the failure
     mechanism, mark it INVALID (too much enrollment loss for too little safety gain).

4. STUDY DESIGN INTEGRITY:
   - Ensure the augmented criteria preserve the intended study population and
     mechanism of action.
   - Avoid augmentations that would select an entirely different disease domain
     or collapse the trial into an unfeasible niche.

Action-specific:
- MODIFY: Compare against original value; ensure the new wording clarifies or tightens
  safety in line with observed failure (especially when failure_reason includes "safety").
- ADD: Ensure new criteria are clearly safety-enriching, mechanistically justified,
  and measurable.

Mark an augmentation INVALID if:
- It conflicts with known safety information or creates contraindicated exposures.
- It is very broad and not clearly connected to the real failure signal.
- It materially undermines the study's feasibility or shifts to an unintended population.

Provide concise reasoning (1–2 sentences) for each augmentation, explicitly mentioning:
  - Whether it targets the observed adverse event pattern.
  - Whether it is too broad or appropriately focused.
</validation_rules>

<output_format>
<validation_results>
<aug index="0">
<augmented_value>[repeat augmented]</augmented_value>
<reason>
SAFETY: [link or lack of link to observed AEs / organ systems]
PROPORTIONALITY: [is it appropriately targeted vs overly broad?]
</reason>
<valid>true/false</valid>
</aug>
<aug index="1">
...
</aug>
</validation_results>
</output_format>"""

        response = self.llm.chat(prompt)
        validation_result = self._parse_validation_response(response, aspect)
        return validation_result

    # ========================================================================
    # DOSAGE ASPECT VALIDATION (archetype-aware, more flexible)
    # ========================================================================

    def _validate_dosage_aspect(
        self,
        trial_data: Dict,
        trial_context: Dict,
        aspect: Dict,
        validation_stats: Dict
    ) -> Optional[Dict]:
        """
        Validate dosage modifications.

        Changes vs previous version:
          - Remove rigid "dose reduction >75% ⇒ INVALID" rule.
          - Lean on therapeutic_range_info when available.
          - For safety-driven redesigns (e.g., failure_reason includes "safety"
            and archetype PK_SAFETY_FOLLOWUP), allow more aggressive
            de-escalation IF:
              * still plausibly within or near therapeutic window, OR
              * there is a clear argument for "safety-first with possible
                efficacy loss".
        """

        original_dosage = aspect['original_value']
        augmentations = aspect['augment']['augment_val_li']

        dosage_text = original_dosage if len(original_dosage) <= 1000 else original_dosage[:1000] + "..."

        summary = trial_data.get('summary', 'N/A')
        if len(summary) > 500:
            summary = summary[:500] + "..."

        ae_summary = self._ae_analysis_cache or "No adverse events reported"

        failure_reason = (trial_data.get('failure_reason', '') or '').lower()
        redesign_archetype = (trial_context.get('redesign_archetype', '') or '').upper()

        # Fetch tool context (max 1 PubMed call for therapeutic range)
        intervention = trial_data.get('intervention/intervention_name', '')

        tool_context = ""
        if intervention and intervention not in self._tool_cache['pubmed']:
            try:
                date_before = self.date if self.date else "2025-12-31"
                result = self.tool_wrapper.search_pubmed_semantic(
                    query=f"{intervention} dose range therapeutic efficacy safety local anesthetic",
                    date_before=date_before,
                    top_k=1
                )
                if result and not result.get('is_synthetic', True) and 'abstract' in result:
                    tool_context = f"Therapeutic Range Info: {result['abstract'][:400]}..."
                    self._tool_cache['pubmed'][intervention] = tool_context
                    validation_stats['tool_calls']['pubmed'] += 1
            except Exception:
                pass
        elif intervention in self._tool_cache['pubmed']:
            tool_context = self._tool_cache['pubmed'][intervention]

        tool_context_xml = ""
        if tool_context:
            tool_context_xml = f"\n<therapeutic_range_info>\n{tool_context}\n</therapeutic_range_info>\n"

        trial_context_xml = f"""<trial_context>
<nct_id>{trial_data.get('nct_id', 'N/A')}</nct_id>
<intervention>{intervention}</intervention>
<failure_reason>{failure_reason}</failure_reason>
<redesign_archetype>{redesign_archetype}</redesign_archetype>
<adverse_events_summary>{ae_summary}</adverse_events_summary>
<summary>{summary}</summary>
</trial_context>"""

        aug_xml = "\n".join([f'<aug index="{i}">{aug}</aug>' for i, aug in enumerate(augmentations)])

        prompt = f"""You are validating dose modifications for a clinical trial, with special attention to
previous safety failures.

{trial_context_xml}
{tool_context_xml}
<dosage_validation>
<original_dosage>{dosage_text}</original_dosage>
<augmented_dosages>
{aug_xml}
</augmented_dosages>
</dosage_validation>

<validation_rules>
1. DOSE–TOXICITY SAFETY:
   - Use <adverse_events_summary> and <therapeutic_range_info> (if available).
   - For safety-driven redesigns (failure_reason includes "safety" or Grade 3+ AEs):
       * It is acceptable to favor safety at the expense of some efficacy,
         as long as the dose is not clearly below any known minimally effective
         range from therapeutic_range_info or drug label knowledge.
   - Mark an augmentation INVALID only if it clearly falls far below plausible
     therapeutic exposure AND has no strong safety justification.

2. EFFICACY PRESERVATION:
   - Consider whether the proposed dose is still within or near known therapeutic
     range. If tool info suggests the new dose is:
       * within range → OK.
       * slightly below but still plausible → VALID with a warning that efficacy
         might diminish.
       * clearly sub-therapeutic → consider INVALID unless the trial explicitly
         prioritizes safety/PK mapping over analgesia.

3. REGIMEN STRUCTURE:
   - Prefer simpler, single intraoperative regimens when the redesign archetype
     is PK_SAFETY_FOLLOWUP or the trial is clearly focused on understanding safety.

4. ADHERENCE AND PRACTICALITY:
   - Avoid regimens that create unrealistic complexity (e.g., many intra-op
     manipulations or difficult post-op schedules).
   - Single intra-op or simple fractionated intra-op schedules are usually
     feasible in surgical trials.

5. DECISION LOGIC (IMPORTANT):
   - DO NOT automatically reject large percentage reductions.
   - Instead, use:
       a) mechanistic reasoning + failure_reason,
       b) therapeutic_range_info (if available),
       c) your background knowledge of local anesthetic dosing.
   - Favor SAFETY-FIRST choices in safety/PK follow-ups, even if analgesia might
     be somewhat weaker; this is acceptable.

Mark an augmentation INVALID if:
  - The proposed dose is clearly incompatible with any plausible therapeutic effect
    and there is no rationale that the trial is purely exploratory/PK.
  - The regimen meaningfully increases exposure in a trial
    that already failed on safety, without strong justification.
  - The schedule is operationally unrealistic.

Provide concise reasoning (2–3 sentences per dosage) in terms of:
  - SAFETY (does it meaningfully reduce the specific observed toxicity risk?)
  - EFFICACY (is it likely still adequate or consciously lower in a safety-first context?)
  - PRACTICALITY (is the schedule realistic intra-operatively?).
</validation_rules>

<output_format>
<validation_results>
<aug index="0">
<augmented_value>[repeat dosage]</augmented_value>
<reason>
SAFETY: [...]
EFFICACY: [...]
PRACTICALITY: [...]
</reason>
<valid>true/false</valid>
</aug>
...
</validation_results>
</output_format>"""

        response = self.llm.chat(prompt)
        validation_result = self._parse_validation_response(response, aspect)
        return validation_result

    # ========================================================================
    # OUTCOME ASPECT VALIDATION (rule-based, archetype-aware)
    # ========================================================================

    def _validate_outcome_aspect(
        self,
        trial_data: Dict,
        trial_context: Dict,
        aspect: Dict,
        validation_stats: Dict
    ) -> Optional[Dict]:
        """
        Validate target_primary_outcome modifications.

        Design choice:
          - Keep this *cheap* (no LLM call) and apply simple, transparent rules.
          - For PK_SAFETY_FOLLOWUP archetype:
              * Prefer endpoints whose PRIMARY signal is pharmacokinetics and/or
                safety event incidence.
              * Down-rank or reject endpoints that remain purely analgesia-centric.
          - For other archetypes: pass-through with basic sanity check.
        """

        augmentations = aspect['augment']['augment_val_li']
        redesign_archetype = (trial_context.get('redesign_archetype', '') or '').upper()

        reasons: List[Dict[str, Any]] = []
        valid_augmentations: List[str] = []

        for i, aug in enumerate(augmentations):
            text = aug.strip()
            lower = text.lower()

            # Simple lexical heuristics
            has_pk = bool(re.search(
                r'\b(pharmacokinetic|pharmacokinetics|pk|cmax|auc|tmax|half[-\s]?life|'
                r'plasma concentration|exposure|lambda ?z)\b',
                lower
            ))
            has_safety = bool(re.search(
                r'\b(grade\s*3|grade\s*4|grade\s*5|serious adverse event|sae|'
                r'incidence of|safety profile|adverse event rate)\b',
                lower
            ))
            has_analgesia_keywords = bool(re.search(
                r'\b(pain|obas|opioid|nrs|vrs|vaps?)\b',
                lower
            ))

            # Default assumption: valid unless clearly misaligned
            is_valid = True
            reason_lines = []

            # Archetype-specific logic
            if redesign_archetype == "PK_SAFETY_FOLLOWUP":
                # We want primary focus on PK and/or safety, not pure analgesia.
                if has_pk or (has_safety and not has_analgesia_keywords):
                    reason_lines.append(
                        "Archetype: PK_SAFETY_FOLLOWUP – endpoint primarily tracks "
                        "PK/safety, which is aligned with follow-up design."
                    )
                elif has_pk and has_analgesia_keywords:
                    reason_lines.append(
                        "Archetype: PK_SAFETY_FOLLOWUP – composite includes PK and "
                        "analgesia; acceptable but analgesia should remain secondary."
                    )
                elif has_safety and has_analgesia_keywords:
                    # Composite analgesia + safety, but not explicitly PK.
                    # We keep it valid but clearly mark that it's more complex.
                    reason_lines.append(
                        "Endpoint mixes analgesia and safety event incidence. "
                        "This is acceptable as long as PK and safety remain primary, "
                        "but consider simplifying to a clearer PK/safety primary."
                    )
                else:
                    # Analgesia-only or generic functional endpoint without PK/safety.
                    is_valid = False
                    reason_lines.append(
                        "Archetype: PK_SAFETY_FOLLOWUP – this endpoint is primarily "
                        "analgesia- or symptom-centric without explicit PK/safety "
                        "focus, so it is misaligned as a primary endpoint."
                    )
            else:
                # Non-PK follow-ups: minimal rule, accept and annotate
                reason_lines.append(
                    "Non-PK_SAFETY archetype – outcome modification accepted; "
                    "manual review recommended for endpoint hierarchy."
                )

            reason = " ".join(reason_lines)

            if is_valid:
                valid_augmentations.append(text)

            reasons.append({
                "index": i,
                "valid": is_valid,
                "reason": reason
            })

        if not valid_augmentations:
            # If everything is invalid, return None to signal pruning
            return None

        return {
            "valid_augmentations": valid_augmentations,
            "reasons": reasons
        }

    # ========================================================================
    # TOOL CONTEXT (ASPECT-SPECIFIC, CACHED)
    # ========================================================================

    def _detect_tool_needs_aspect_specific(self, aspect: Dict, trial_data: Dict) -> Dict[str, List[str]]:
        """
        Detect tool needs ONLY for this aspect (not full trial).
        Focus on aspect + augmentations to avoid redundant lookups.
        """
        tool_needs = {
            'drugs': [],
            'diseases': []
        }

        original_value = aspect.get('original_value', '')
        augmentations = aspect['augment']['augment_val_li']
        aspect_text = original_value + " " + " ".join(augmentations)
        aspect_text_lower = aspect_text.lower()

        # Drug detection (if not already cached)
        if not self._tool_cache['drugs']:
            intervention = str(trial_data.get('intervention/intervention_name', '')).lower()
            aspect_text_lower += " " + intervention

        drug_patterns = [
            r'\b\w+cillin\b', r'\b\w+statin\b', r'\b\w+pril\b', r'\b\w+sartan\b',
            r'\b\w+lol\b', r'\b\w+pine\b', r'\b\w+mab\b', r'\b\w+tinib\b'
        ]

        drug_matches = []
        for pattern in drug_patterns:
            matches = re.findall(pattern, aspect_text_lower)
            for m in matches:
                if m not in drug_matches and m not in self._tool_cache['drugs']:
                    drug_matches.append(m)
        tool_needs['drugs'] = drug_matches[:1]  # Max 1 per aspect

        # Disease detection (if not already cached)
        if not self._tool_cache['diseases']:
            condition = str(trial_data.get('condition', '')).lower()
            aspect_text_lower += " " + condition

        disease_patterns = [
            r'\bhepatic\b', r'\bliver\b', r'\brenal\b', r'\bkidney\b',
            r'\bcardiac\b', r'\bheart\b', r'\bneurologic\b'
        ]

        disease_matches = []
        for pattern in disease_patterns:
            matches = re.findall(pattern, aspect_text_lower)
            for m in matches:
                if m not in disease_matches and m not in self._tool_cache['diseases']:
                    disease_matches.append(m)
        tool_needs['diseases'] = disease_matches[:1]  # Max 1 per aspect

        return tool_needs

    def _fetch_tool_context(self, tool_needs: Dict[str, List[str]], validation_stats: Dict) -> Dict[str, str]:
        """Fetch tool context (max 2 tools per aspect, use cache)."""
        context = {}

        # Drug info (max 1, with cache)
        if tool_needs['drugs']:
            drug = tool_needs['drugs'][0]

            if drug in self._tool_cache['drugs']:
                context['drug_info'] = self._tool_cache['drugs'][drug]
            else:
                try:
                    result = self.tool_wrapper.search_drug(drug, entry='toxicity')
                    if result and 'entry_text' in result:
                        text = f"{drug}: {result['entry_text'][:200]}..."
                        context['drug_info'] = text
                        self._tool_cache['drugs'][drug] = text
                        validation_stats['tool_calls']['drug'] += 1
                except Exception:
                    pass

        # Disease info (max 1, with cache)
        if tool_needs['diseases']:
            disease = tool_needs['diseases'][0]

            if disease in self._tool_cache['diseases']:
                context['disease_info'] = self._tool_cache['diseases'][disease]
            else:
                try:
                    result = self.tool_wrapper.search_disease(disease)
                    if result and 'related_text' in result:
                        text = f"{disease}: {result['related_text'][:200]}..."
                        context['disease_info'] = text
                        self._tool_cache['diseases'][disease] = text
                        validation_stats['tool_calls']['disease'] += 1
                except Exception:
                    pass

        return context

    # ========================================================================
    # PARSING HELPERS
    # ========================================================================

    def _format_augmentations_xml(self, augmentations: List[str]) -> str:
        """Format augmentations as XML."""
        xml_items = []
        for idx, aug in enumerate(augmentations):
            aug_escaped = (
                aug.replace('&', '&amp;')
                   .replace('<', '&lt;')
                   .replace('>', '&gt;')
            )
            xml_items.append(f'<aug index="{idx}">{aug_escaped}</aug>')
        return "\n".join(xml_items)

    def _parse_validation_response(self, response: str, aspect: Dict) -> Optional[Dict]:
        """Parse LLM validation response."""
        if '<validation_results>' not in response or '</validation_results>' not in response:
            return None

        validation_section = response.split('<validation_results>')[1].split('</validation_results>')[0]
        aug_pattern = (
            r'<aug(?:mentation)? index="(\d+)">.*?<reason>(.*?)</reason>\s*'
            r'<valid>(.*?)</valid>\s*</aug(?:mentation)?>'
        )
        aug_matches = re.findall(aug_pattern, validation_section, re.DOTALL)

        valid_augmentations = []
        reasons = []

        for aug_idx_str, reason, valid_str in aug_matches:
            aug_idx = int(aug_idx_str)
            is_valid = valid_str.strip().lower() == 'true'
            reason = reason.strip()

            if is_valid and aug_idx < len(aspect["augment"]["augment_val_li"]):
                valid_augmentations.append(aspect["augment"]["augment_val_li"][aug_idx])

            reasons.append({"index": aug_idx, "valid": is_valid, "reason": reason})

        if len(aug_matches) == 0:
            # Fallback: simple parsing
            simple_valid = len(re.findall(r'<valid>true</valid>', validation_section, re.IGNORECASE))
            if simple_valid > 0:
                valid_augmentations = aspect["augment"]["augment_val_li"]
                reasons = [
                    {"index": i, "valid": True, "reason": "Parsed as valid"}
                    for i in range(len(valid_augmentations))
                ]
            else:
                return None

        if len(valid_augmentations) > 0:
            return {
                "valid_augmentations": valid_augmentations,
                "reasons": reasons
            }
        else:
            return None