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
from utils.agent_utils import EFFICACY_CONFIG


class ValidatorAgent:
    """
    Efficacy-focused Validator Agent with NOVELTIES:
    - Disk-based caching for efficacy gap summary
    - Improved outcome validation (rule-based checks for endpoint hierarchy)
    
    Validates:
    - LIST aspects: eligibility criteria (biomarker validity, mechanism alignment)
    - STRING aspects: dosage (dose-efficacy relationship, PK/PD rationale)
                     target_primary_outcome (endpoint feasibility, surrogate validity)
    
    Cost-optimized: batch validation per aspect, shared context, tool caching.
    """
    
    def __init__(self, llm_agent: LLMAgent, date: str = None, use_gpu: bool = True):
        self.llm = llm_agent
        self.agent_name = "EfficacyValidatorAgent"
        self.step_type = "validation"
        self.config = EFFICACY_CONFIG
        self.tool_wrapper = ToolWrapper(llm_agent=llm_agent, use_gpu=use_gpu)
        self.date = date
        
        # Cache tool results per trial to avoid redundant searches
        # Shared across all aspects in same trial
        self._tool_cache = {
            'drugs': {},      # {drug_name: result}
            'diseases': {},   # {disease_name: result}
            'pubmed': {}      # {query: result}
        }
        
        # NOVELTY 1: Disk-based efficacy gap cache (not in-memory)
        self._efficacy_gap_cache_path = None
    
    def execute(self, original_json_path: str, output_dir: str = './results/pruned') -> str:
        """Validate augmentations with efficacy focus and cost optimization."""
        
        # Clear in-memory cache for new trial
        self._tool_cache = {'drugs': {}, 'diseases': {}, 'pubmed': {}}
        
        # Load original chain
        with open(original_json_path, 'r') as f:
            retrial_chain = json.load(f)
        
        trial_data = retrial_chain["trial_data"]
        aspect_li = retrial_chain["aspect_li"]
        nct_id = trial_data.get("nct_id", "UNKNOWN")
        
        print(f"\n{'='*80}")
        print(f"VALIDATING: {nct_id}")
        print(f"{'='*80}")
        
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
        
        # NOVELTY 1: Setup disk cache path for efficacy gap
        cache_dir = os.path.join(project_root, f"results/efficacy/{nct_id}")
        os.makedirs(cache_dir, exist_ok=True)
        self._efficacy_gap_cache_path = os.path.join(cache_dir, "cached_validator_efficacy_summary.json")
        
        # Parse efficacy gap ONCE (with disk caching)
        efficacy_gap_summary = self._load_efficacy_summary_from_cache()
        
        if efficacy_gap_summary:
            print(f"  [CACHE HIT] Loaded efficacy gap summary from disk")
        else:
            print(f"  [CACHE MISS] Parsing efficacy gap summary")
            efficacy_gap_summary = self._parse_efficacy_gap_summary(trial_data, retrial_chain)
            self._save_efficacy_summary_to_cache(efficacy_gap_summary)
        
        validated_aspect_li = []
        
        for aspect_idx, aspect in enumerate(aspect_li):
            action_type = aspect["analysis"]["action_type"]
            aspect_name = aspect["aspect_name"]
            aspect_type = aspect["aspect_type"]
            
            print(f"\n  [{aspect_idx+1}/{len(aspect_li)}] Validating: {aspect_name} ({action_type}, type={aspect_type})")
            
            # DELETE actions: Skip validation (removal is safe)
            if action_type == "DELETE":
                print(f"    [DELETE] Skipping validation - removal is inherently safe")
                validation_stats["delete_actions_skipped"] += 1
                validation_stats["valid_augmentations"] += len(aspect["augment"]["augment_val_li"])
                
                # Mark as valid without LLM call
                aspect["augment"]["validation_results"] = [
                    {
                        "index": i,
                        "augmented_value": aug,
                        "valid": True,
                        "reason": "DELETE action - removal is inherently safe"
                    }
                    for i, aug in enumerate(aspect["augment"]["augment_val_li"])
                ]
                validated_aspect_li.append(aspect)
                continue
            
            # MODIFY and ADD actions: Validate for efficacy
            validated_aspect = self._validate_single_aspect(
                trial_data=trial_data,
                aspect=aspect,
                efficacy_gap_summary=efficacy_gap_summary,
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
                    # Update aspect with validation results
                    updated_aspect = aspect.copy()
                    updated_aspect["augment"]["augment_val_li"] = aspect["augment"]["augment_val_li"]
                    updated_aspect["augment"]["validation_results"] = [
                        {
                            "index": i,
                            "augmented_value": aug,
                            "valid": any(r["index"] == i and r["valid"] for r in validated_aspect["reasons"]),
                            "reason": next((r["reason"] for r in validated_aspect["reasons"] if r["index"] == i), "")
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
            "trial_context": retrial_chain.get("trial_context", {}),
            "react_reasoning": retrial_chain.get("react_reasoning", {}),
            "failure_analysis": retrial_chain.get("failure_analysis", ""),
            "aspect_li": validated_aspect_li,
            "validation_stats": validation_stats
        }
        
        # Save pruned chain
        os.makedirs(output_dir, exist_ok=True)
        pruned_json_path = os.path.join(output_dir, f"{nct_id}_reasoning_chain_pruned.json")
        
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
        print(f"  Tool Calls: Drug={validation_stats['tool_calls']['drug']}, Disease={validation_stats['tool_calls']['disease']}, PubMed={validation_stats['tool_calls']['pubmed']}")
        print(f"\n✓ Pruned chain saved: {pruned_json_path}")
        
        return pruned_json_path
    
    # ========================================================================
    # NOVELTY 1: DISK-BASED EFFICACY GAP CACHING
    # ========================================================================
    
    def _load_efficacy_summary_from_cache(self) -> Optional[str]:
        """Load efficacy gap summary from disk cache."""
        if not self._efficacy_gap_cache_path or not os.path.exists(self._efficacy_gap_cache_path):
            return None
        
        try:
            with open(self._efficacy_gap_cache_path, 'r') as f:
                cache_data = json.load(f)
            return cache_data.get("efficacy_gap_summary", None)
        except Exception as e:
            print(f"  [CACHE ERROR] Failed to load efficacy gap cache: {e}")
            return None
    
    def _save_efficacy_summary_to_cache(self, efficacy_summary: str):
        """Save efficacy gap summary to disk cache."""
        if not self._efficacy_gap_cache_path:
            return
        
        try:
            cache_data = {"efficacy_gap_summary": efficacy_summary}
            with open(self._efficacy_gap_cache_path, 'w') as f:
                json.dump(cache_data, f, indent=2)
            print(f"  [CACHE] Saved efficacy gap summary to {self._efficacy_gap_cache_path}")
        except Exception as e:
            print(f"  [CACHE ERROR] Failed to save efficacy gap cache: {e}")
    
    def _parse_efficacy_gap_summary(self, trial_data: Dict, retrial_chain: Dict) -> str:
        """
        Parse efficacy gap ONCE and cache for all aspects.
        Extract key information about efficacy failure.
        """
        
        # Try to get from trial_context (stored by Analysis Agent)
        trial_context = retrial_chain.get("trial_context", {})
        if isinstance(trial_context, dict) and 'efficacy_gap_profile' in trial_context:
            egp = trial_context['efficacy_gap_profile']
            
            endpoint = egp.get('endpoint', 'Unknown')
            observed = egp.get('observed_result', 'N/A')
            expected = egp.get('expected_result', 'N/A')
            gap = egp.get('efficacy_gap', 0.0)
            missing_enrichment = egp.get('missing_enrichment_hint', 'None')
            
            summary = f"Efficacy Gap: {endpoint} - Observed {observed} vs Expected {expected} (Gap: {gap}%) | Missing Enrichment: {missing_enrichment}"
            return summary
        
        # Fallback: parse from failure_reason
        failure_reason = trial_data.get('failure_reason', 'Efficacy failure')
        
        if len(failure_reason) < 50:
            return f"Efficacy failure detected (details limited): {failure_reason}"
        
        return f"Efficacy failure: {failure_reason[:200]}..."
    
    # ========================================================================
    # SINGLE ASPECT VALIDATION
    # ========================================================================
    
    def _validate_single_aspect(
        self,
        trial_data: Dict,
        aspect: Dict,
        efficacy_gap_summary: str,
        validation_stats: Dict
    ) -> Optional[Dict]:
        """Validate a single aspect (dispatch based on aspect_type)."""
        
        aspect_type = aspect["aspect_type"]
        aspect_name = aspect["aspect_name"]
        
        # Dispatch based on aspect_type
        if aspect_type == 'list':
            # Eligibility criteria
            return self._validate_list_aspect(trial_data, aspect, efficacy_gap_summary, validation_stats)
        
        elif aspect_type == 'string':
            # Dosage or target_primary_outcome
            if aspect_name == 'dosage':
                validation_stats["dosage_modifications_validated"] += 1
                return self._validate_dosage_aspect(trial_data, aspect, efficacy_gap_summary, validation_stats)
            elif aspect_name == 'target_primary_outcome':
                validation_stats["outcome_modifications_validated"] += 1
                return self._validate_outcome_aspect(trial_data, aspect, efficacy_gap_summary, validation_stats)
            else:
                # Unknown string aspect - skip validation
                print(f"    [WARNING] Unknown string aspect: {aspect_name}, accepting all augmentations")
                return {
                    "valid_augmentations": aspect["augment"]["augment_val_li"],
                    "reasons": [
                        {"index": i, "valid": True, "reason": "Unknown aspect type - validation skipped"}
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
        aspect: Dict,
        efficacy_gap_summary: str,
        validation_stats: Dict
    ) -> Optional[Dict]:
        """Validate eligibility criteria (EFFICACY FOCUS: biomarker validity, mechanism alignment)."""
        
        action_type = aspect["analysis"]["action_type"]
        
        # Step 1: Detect tool needs (aspect-specific)
        tool_needs = self._detect_tool_needs_aspect_specific(aspect, trial_data)
        
        # Step 2: Fetch tool context (max 2 tools per aspect, use cache)
        tool_context = self._fetch_tool_context(tool_needs, validation_stats)
        
        # Step 3: Build validation prompt
        summary = trial_data.get('summary', 'N/A')
        if len(summary) > 500:
            summary = summary[:500] + "..."
        
        trial_context = f"""<trial_context>
<nct_id>{trial_data.get('nct_id', 'N/A')}</nct_id>
<condition>{trial_data.get('condition', 'N/A')}</condition>
<intervention>{trial_data.get('intervention/intervention_name', 'N/A')}</intervention>
<failure_reason>{trial_data.get('failure_reason', 'N/A')}</failure_reason>
<efficacy_gap_summary>{efficacy_gap_summary}</efficacy_gap_summary>
<summary>{summary}</summary>
</trial_context>"""

        tool_context_xml = ""
        if tool_context:
            tool_context_xml = "\n<critical_efficacy_information>\n"
            tool_context_xml += "USE THIS INFORMATION TO CHECK BIOMARKER VALIDITY AND MECHANISM ALIGNMENT:\n"
            for key, value in tool_context.items():
                tool_context_xml += f"<{key}>{value}</{key}>\n"
            tool_context_xml += "</critical_efficacy_information>\n"
        
        # Build aspect XML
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
        
        prompt = f"""Validate clinical trial eligibility augmentations for EFFICACY optimization and study integrity.

{trial_context}
{tool_context_xml}
<aspect_to_validate>
{aspect_xml}
</aspect_to_validate>

<validation_rules>
For each augmentation, perform systematic EFFICACY analysis:

1. BIOMARKER VALIDITY CHECK (if critical_efficacy_information provided):
   - Extract mechanism of action from intervention
   - Check critical_efficacy_information for biomarker-outcome associations
   - Flag if biomarker is NOT predictive of response

2. EFFICACY ANALYSIS: Does augmentation INCREASE treatment effect detection vs original?
   - Biomarker enrichment validity (is it truly predictive?)
   - Mechanism alignment (does marker match drug target?)
   - Prevalence feasibility (is population large enough?)
   - Literature support (validated in similar trials?)

3. STUDY DESIGN INTEGRITY: Does augmentation preserve core study validity?
   - Alignment with intervention mechanism of action
   - Consistency with study objectives and summary
   - Preservation of sufficient patient pool for statistical power
   - Avoids over-restriction that eliminates enrollment

Action-specific considerations:
- MODIFY: Compare against original value - does change improve responder selection for EFFICACY failure context?
- ADD: Is new criterion a validated predictive biomarker with mechanism alignment?

Mark as INVALID if:
- Biomarker is NOT predictive of response (prognostic but not predictive)
- Biomarker cutoff is NOT clinically validated
- Mechanism mismatch (e.g., PD-L1 for non-immunotherapy)
- Over-restriction eliminates >90% of patient pool
- Conflicts with known efficacy predictors in critical_efficacy_information
- (ADD only) Uses subjective/vague language or lacks measurable threshold

Provide concise reasoning (1-2 sentences per criterion).
</validation_rules>

<output_format>
<validation_results>
<aug index="0">
<augmented_value>[repeat augmented]</augmented_value>
<reason>
EFFICACY: [one sentence on biomarker validity / response prediction]
DESIGN: [one sentence on design integrity / feasibility]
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
    # DOSAGE ASPECT VALIDATION
    # ========================================================================
    
    def _validate_dosage_aspect(
        self,
        trial_data: Dict,
        aspect: Dict,
        efficacy_gap_summary: str,
        validation_stats: Dict
    ) -> Optional[Dict]:
        """Validate dosage modifications (EFFICACY FOCUS: dose-efficacy relationship, PK/PD)."""
        
        original_dosage = aspect['original_value']
        augmentations = aspect['augment']['augment_val_li']
        
        dosage_text = original_dosage if len(original_dosage) <= 1000 else original_dosage[:1000] + "..."
        
        summary = trial_data.get('summary', 'N/A')
        if len(summary) > 500:
            summary = summary[:500] + "..."
        
        # Fetch tool context (max 1 pubmed call for dose-response data)
        intervention = trial_data.get('intervention/intervention_name', '')
        
        tool_context = ""
        if intervention and intervention not in self._tool_cache['pubmed']:
            try:
                date_before = self.date if self.date else "2025-12-31"
                result = self.tool_wrapper.search_pubmed_semantic(
                    query=f"{intervention} dose escalation efficacy response",
                    date_before=date_before,
                    top_k=1
                )
                if result and not result.get('is_synthetic', True) and 'abstract' in result:
                    tool_context = f"Dose-Efficacy Literature: {result['abstract'][:200]}..."
                    self._tool_cache['pubmed'][intervention] = tool_context
                    validation_stats['tool_calls']['pubmed'] += 1
            except:
                pass
        elif intervention in self._tool_cache['pubmed']:
            tool_context = self._tool_cache['pubmed'][intervention]
        
        tool_context_xml = ""
        if tool_context:
            tool_context_xml = f"\n<dose_efficacy_literature>\n{tool_context}\n</dose_efficacy_literature>\n"
        
        trial_context = f"""<trial_context>
<nct_id>{trial_data.get('nct_id', 'N/A')}</nct_id>
<intervention>{intervention}</intervention>
<failure_reason>{trial_data.get('failure_reason', 'N/A')}</failure_reason>
<efficacy_gap_summary>{efficacy_gap_summary}</efficacy_gap_summary>
<summary>{summary}</summary>
</trial_context>"""
        
        # Build augmentations XML
        aug_xml = "\n".join([f'<aug index="{i}">{aug}</aug>' for i, aug in enumerate(augmentations)])
        
        prompt = f"""Validate DOSAGE modifications for efficacy optimization and safety maintenance.

{trial_context}
{tool_context_xml}
<dosage_validation>
<original_dosage>{dosage_text}</original_dosage>
<augmented_dosages>
{aug_xml}
</augmented_dosages>
</dosage_validation>

<validation_rules>
For each dosage modification:

1. DOSE-EFFICACY RELATIONSHIP:
   - Does increase address efficacy gap in efficacy_gap_summary?
   - Is dose within known efficacy-optimal range? (check dose_efficacy_literature if available)
   - For dose escalation: Is there PK/PD evidence for improved response?
   - For loading dose: Does mechanism support faster steady-state benefit?
   - For dose-dense: Does cumulative exposure improve outcomes?

2. SAFETY MAINTENANCE:
   - Is dose within tolerable safety range? (avoid Grade 4+ toxicity)
   - For escalation >50%: Is there safety data at proposed dose?
   - Does dosing schedule match PK half-life?

3. OPERATIONAL FEASIBILITY:
   - Is dosing schedule practical for patients?
   - Can patients adhere to proposed regimen?
   - Are dose adjustments clearly specified?

Mark as INVALID if:
- Dose escalation >100% WITHOUT strong PK/PD justification
- Dose exceeds known maximum tolerated dose (MTD)
- Creates adherence barriers (e.g., 6x/day dosing)
- Dosing schedule incompatible with drug PK (e.g., weekly for 48h half-life)
- Decreases dose (should escalate for efficacy failure)

Mark as VALID WITH WARNING if:
- Dose escalation >50% BUT supported by Phase 1 data
- Include warning in reason

Provide concise reasoning (2-3 sentences per dosage).
</validation_rules>

<output_format>
<validation_results>
<aug index="0">
<augmented_value>[repeat dosage]</augmented_value>
<reason>
EFFICACY: [does it increase response based on literature/PK/PD?]
SAFETY: [is it tolerable at proposed dose?]
FEASIBILITY: [is schedule practical?]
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
    # OUTCOME ASPECT VALIDATION (NOVELTY 2: IMPROVED RULE-BASED CHECKS)
    # ========================================================================
    
    def _validate_outcome_aspect(
        self,
        trial_data: Dict,
        aspect: Dict,
        efficacy_gap_summary: str,
        validation_stats: Dict
    ) -> Optional[Dict]:
        """
        Validate target_primary_outcome modifications (EFFICACY FOCUS: feasibility).
        IMPROVED: Rule-based checks for endpoint hierarchy + LLM validation.
        """
        
        original_outcome = aspect['original_value']
        augmentations = aspect['augment']['augment_val_li']
        
        # Step 1: Rule-based pre-filtering (fast checks)
        print(f"    [OUTCOME] Applying rule-based hierarchy checks...")
        pre_filtered = []
        pre_filtered_reasons = []
        
        for i, aug in enumerate(augmentations):
            is_valid, reason = self._check_endpoint_hierarchy_validity(original_outcome, aug)
            
            if is_valid:
                pre_filtered.append(aug)
                pre_filtered_reasons.append({"index": i, "valid": True, "reason": reason})
            else:
                print(f"      [INVALID] Aug[{i}]: {reason}")
                pre_filtered_reasons.append({"index": i, "valid": False, "reason": reason})
        
        if len(pre_filtered) == 0:
            print(f"    [OUTCOME] All augmentations failed rule-based checks")
            return {
                "valid_augmentations": [],
                "reasons": pre_filtered_reasons
            }
        
        print(f"    [OUTCOME] {len(pre_filtered)}/{len(augmentations)} passed rule-based checks")
        
        # Step 2: LLM validation for feasibility (only for pre-filtered)
        outcome_text = original_outcome if len(original_outcome) <= 1000 else original_outcome[:1000] + "..."
        
        summary = trial_data.get('summary', 'N/A')
        if len(summary) > 500:
            summary = summary[:500] + "..."
        
        trial_context = f"""<trial_context>
<nct_id>{trial_data.get('nct_id', 'N/A')}</nct_id>
<intervention>{trial_data.get('intervention/intervention_name', 'N/A')}</intervention>
<failure_reason>{trial_data.get('failure_reason', 'N/A')}</failure_reason>
<efficacy_gap_summary>{efficacy_gap_summary}</efficacy_gap_summary>
<summary>{summary}</summary>
</trial_context>"""
        
        # Build augmentations XML (only pre-filtered)
        aug_xml = "\n".join([f'<aug index="{i}">{aug}</aug>' for i, aug in enumerate(pre_filtered)])
        
        prompt = f"""Validate TARGET PRIMARY OUTCOME modifications for feasibility and regulatory acceptability.

{trial_context}
<outcome_validation>
<original_outcome>{outcome_text}</original_outcome>
<augmented_outcomes>
{aug_xml}
</augmented_outcomes>
</outcome_validation>

<validation_rules>
For each outcome modification (already passed hierarchy checks):

1. REGULATORY ACCEPTABILITY:
   - Is this endpoint acceptable to regulatory agencies (FDA, EMA)?
   - For surrogate endpoints: Is it a validated surrogate for this condition?
   - For composite endpoints: Are components clinically meaningful?

2. CLINICAL MEANINGFULNESS:
   - Does endpoint measure meaningful patient benefit?
   - Is timepoint appropriate for mechanism of action?
   - Can endpoint differentiate effective from ineffective treatments?

3. FEASIBILITY:
   - Can endpoint be measured reliably?
   - Is follow-up duration practical?
   - Are assessment criteria well-defined?

Mark as INVALID if:
- Surrogate endpoint NOT validated for this condition
- Composite endpoint includes non-meaningful components
- Timepoint too short for mechanism to show effect
- Assessment method unclear or unreliable

Provide concise reasoning (2-3 sentences per outcome).
</validation_rules>

<output_format>
<validation_results>
<aug index="0">
<augmented_value>[repeat outcome]</augmented_value>
<reason>
REGULATORY: [acceptable to FDA/EMA?]
CLINICAL: [clinically meaningful?]
FEASIBILITY: [measurable and practical?]
</reason>
<valid>true/false</valid>
</aug>
...
</validation_results>
</output_format>"""
        
        response = self.llm.chat(prompt)
        llm_result = self._parse_validation_response_outcome(response, pre_filtered)
        
        # Merge rule-based + LLM results
        final_valid = []
        final_reasons = []
        
        pre_filtered_indices = [r["index"] for r in pre_filtered_reasons if r["valid"]]
        
        for original_idx in range(len(augmentations)):
            if original_idx not in pre_filtered_indices:
                # Failed rule-based check
                reason = next(r["reason"] for r in pre_filtered_reasons if r["index"] == original_idx)
                final_reasons.append({"index": original_idx, "valid": False, "reason": reason})
            else:
                # Passed rule-based, check LLM result
                pre_filtered_idx = pre_filtered_indices.index(original_idx)
                
                if llm_result and pre_filtered_idx < len(llm_result["reasons"]):
                    llm_reason = llm_result["reasons"][pre_filtered_idx]
                    final_reasons.append({"index": original_idx, "valid": llm_reason["valid"], "reason": llm_reason["reason"]})
                    
                    if llm_reason["valid"]:
                        final_valid.append(augmentations[original_idx])
                else:
                    # LLM didn't process, mark as invalid
                    final_reasons.append({"index": original_idx, "valid": False, "reason": "LLM validation failed"})
        
        return {
            "valid_augmentations": final_valid,
            "reasons": final_reasons
        }
    
    def _check_endpoint_hierarchy_validity(self, original: str, augmented: str) -> Tuple[bool, str]:
        """
        Rule-based check for endpoint hierarchy validity.
        
        Returns: (is_valid, reason)
        """
        original_lower = original.lower()
        augmented_lower = augmented.lower()
        
        # Extract endpoint types
        original_type = self._extract_endpoint_type(original_lower)
        augmented_type = self._extract_endpoint_type(augmented_lower)
        
        # Hierarchy: OS > PFS > ORR > DCR > Biomarker
        hierarchy = {
            "os": 5,
            "pfs": 4,
            "ors": 3,  # ORR
            "dcr": 2,
            "biomarker": 1,
            "unknown": 0
        }
        
        original_rank = hierarchy.get(original_type, 0)
        augmented_rank = hierarchy.get(augmented_type, 0)
        
        # Valid switches:
        # 1. OS → PFS (acceptable)
        # 2. PFS → ORR (acceptable)
        # 3. ORR → DCR (marginal, but ok)
        # 4. Extending timepoint (ok)
        # 5. Adding co-primary (ok)
        
        if augmented_rank < original_rank:
            # Downgrade in hierarchy
            if original_rank - augmented_rank <= 1:
                return (True, f"HIERARCHY: Acceptable downgrade from {original_type.upper()} to {augmented_type.upper()}")
            else:
                return (False, f"HIERARCHY: Invalid large downgrade from {original_type.upper()} to {augmented_type.upper()}")
        
        elif augmented_rank == original_rank:
            # Same level, check for timepoint extension or co-primary
            if "co-primary" in augmented_lower or "coprimary" in augmented_lower:
                return (True, "HIERARCHY: Co-primary endpoint addition is acceptable")
            
            # Check timepoint extension
            original_time = self._extract_timepoint(original_lower)
            augmented_time = self._extract_timepoint(augmented_lower)
            
            if augmented_time > original_time:
                return (True, f"HIERARCHY: Timepoint extension from {original_time} to {augmented_time} weeks is acceptable")
            elif augmented_time == original_time:
                return (True, "HIERARCHY: Same endpoint type with refinements")
            else:
                return (False, f"HIERARCHY: Timepoint reduction from {original_time} to {augmented_time} weeks not recommended for efficacy failure")
        
        else:
            # Upgrade in hierarchy (rare, but potentially valid)
            return (True, f"HIERARCHY: Upgrade from {original_type.upper()} to {augmented_type.upper()} (unusual but valid)")
    
    def _extract_endpoint_type(self, text: str) -> str:
        """Extract endpoint type from text."""
        if "overall survival" in text or " os " in text or text.endswith("os"):
            return "os"
        elif "progression-free" in text or "progression free" in text or "pfs" in text:
            return "pfs"
        elif "objective response" in text or "orr" in text or "response rate" in text:
            return "orr"
        elif "disease control" in text or "dcr" in text:
            return "dcr"
        elif "biomarker" in text or "pharmacokinetic" in text or "pk" in text:
            return "biomarker"
        else:
            return "unknown"
    
    def _extract_timepoint(self, text: str) -> int:
        """Extract timepoint in weeks from text."""
        # Look for patterns like "12 weeks", "24 months", "6 months"
        week_match = re.search(r'(\d+)\s*week', text)
        if week_match:
            return int(week_match.group(1))
        
        month_match = re.search(r'(\d+)\s*month', text)
        if month_match:
            return int(month_match.group(1)) * 4  # Convert to weeks
        
        return 0  # Unknown
    
    def _parse_validation_response_outcome(self, response: str, augmentations: List[str]) -> Optional[Dict]:
        """Parse LLM validation response for outcomes."""
        if '<validation_results>' not in response or '</validation_results>' not in response:
            return None
        
        validation_section = response.split('<validation_results>')[1].split('</validation_results>')[0]
        aug_pattern = r'<aug(?:mentation)? index="(\d+)">.*?<reason>(.*?)</reason>\s*<valid>(.*?)</valid>\s*</aug(?:mentation)?>'
        aug_matches = re.findall(aug_pattern, validation_section, re.DOTALL)
        
        valid_augmentations = []
        reasons = []
        
        for aug_idx_str, reason, valid_str in aug_matches:
            aug_idx = int(aug_idx_str)
            is_valid = valid_str.strip().lower() == 'true'
            reason = reason.strip()
            
            reasons.append({"index": aug_idx, "valid": is_valid, "reason": reason})
            
            if is_valid and aug_idx < len(augmentations):
                valid_augmentations.append(augmentations[aug_idx])
        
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
            'diseases': [],
            'pubmed': []
        }
        
        # Focus on aspect-specific text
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
            r'\bnsclc\b', r'\blung cancer\b', r'\bmelanoma\b', r'\bleukemia\b',
            r'\blymphoma\b', r'\bbreast cancer\b', r'\bcolorectal\b'
        ]
        
        disease_matches = []
        for pattern in disease_patterns:
            matches = re.findall(pattern, aspect_text_lower)
            for m in matches:
                if m not in disease_matches and m not in self._tool_cache['diseases']:
                    disease_matches.append(m)
        tool_needs['diseases'] = disease_matches[:1]  # Max 1 per aspect
        
        # PubMed for biomarker validation (EFFICACY FOCUS)
        biomarker_patterns = [
            r'\bPD-L1\b', r'\bEGFR\b', r'\bALK\b', r'\bROS1\b', r'\bHER2\b',
            r'\bKRAS\b', r'\bBRAF\b', r'\bTMB\b', r'\bMSI-H\b'
        ]
        
        biomarker_matches = []
        for pattern in biomarker_patterns:
            matches = re.findall(pattern, aspect_text, re.IGNORECASE)
            for m in matches:
                if m.upper() not in biomarker_matches:
                    biomarker_matches.append(m.upper())
        
        # Max 1 pubmed call per aspect for biomarker validation
        if biomarker_matches and len(biomarker_matches) > 0:
            intervention = trial_data.get('intervention/intervention_name', '')
            query = f"{biomarker_matches[0]} {intervention} response prediction"
            if query not in self._tool_cache['pubmed']:
                tool_needs['pubmed'] = [query]
        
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
                    result = self.tool_wrapper.search_drug(drug, entry='indication')
                    if result and 'entry_text' in result:
                        text = f"{drug}: {result['entry_text'][:200]}..."
                        context['drug_info'] = text
                        self._tool_cache['drugs'][drug] = text
                        validation_stats['tool_calls']['drug'] += 1
                except:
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
                except:
                    pass
        
        # PubMed for biomarker validation (max 1, with cache)
        if tool_needs['pubmed']:
            query = tool_needs['pubmed'][0]
            
            if query in self._tool_cache['pubmed']:
                context['biomarker_evidence'] = self._tool_cache['pubmed'][query]
            else:
                try:
                    date_before = self.date if self.date else "2025-12-31"
                    result = self.tool_wrapper.search_pubmed_semantic(
                        query=query,
                        date_before=date_before,
                        top_k=1
                    )
                    if result and not result.get('is_synthetic', True) and 'abstract' in result:
                        text = f"{query}: {result['abstract'][:200]}..."
                        context['biomarker_evidence'] = text
                        self._tool_cache['pubmed'][query] = text
                        validation_stats['tool_calls']['pubmed'] += 1
                except:
                    pass
        
        return context
    
    # ========================================================================
    # PARSING HELPERS
    # ========================================================================
    
    def _format_augmentations_xml(self, augmentations: List[str]) -> str:
        """Format augmentations as XML."""
        xml_items = []
        for idx, aug in enumerate(augmentations):
            aug_escaped = aug.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            xml_items.append(f'<aug index="{idx}">{aug_escaped}</aug>')
        return "\n".join(xml_items)
    
    def _parse_validation_response(self, response: str, aspect: Dict) -> Optional[Dict]:
        """Parse LLM validation response."""
        if '<validation_results>' not in response or '</validation_results>' not in response:
            return None
        
        validation_section = response.split('<validation_results>')[1].split('</validation_results>')[0]
        aug_pattern = r'<aug(?:mentation)? index="(\d+)">.*?<reason>(.*?)</reason>\s*<valid>(.*?)</valid>\s*</aug(?:mentation)?>'
        aug_matches = re.findall(aug_pattern, validation_section, re.DOTALL)
        
        valid_augmentations = []
        reasons = []
        
        for aug_idx_str, reason, valid_str in aug_matches:
            aug_idx = int(aug_idx_str)
            is_valid = valid_str.strip().lower() == 'true'
            reason = reason.strip()
            
            if is_valid:
                if aug_idx < len(aspect["augment"]["augment_val_li"]):
                    valid_augmentations.append(aspect["augment"]["augment_val_li"][aug_idx])
                    reasons.append({"index": aug_idx, "valid": True, "reason": reason})
            else:
                reasons.append({"index": aug_idx, "valid": False, "reason": reason})
        
        if len(aug_matches) == 0:
            # Fallback: simple parsing
            simple_valid = len(re.findall(r'<valid>true</valid>', validation_section, re.IGNORECASE))
            if simple_valid > 0:
                valid_augmentations = aspect["augment"]["augment_val_li"]
                reasons = [{"index": i, "valid": True, "reason": "Parsed as valid"} for i in range(len(valid_augmentations))]
            else:
                return None
        
        if len(valid_augmentations) > 0:
            result = {
                "valid_augmentations": valid_augmentations,
                "reasons": reasons
            }
            return result
        else:
            return None