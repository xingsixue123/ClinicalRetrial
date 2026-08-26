import pandas as pd
import numpy as np
import os
import sys
import json
import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)

from agents_base.LLM_Agent import LLMAgent
from utils.agent_utils import (
    Aspect, Analysis, Metadata, 
    TrialContext, CriterionClassification, TradeOffAnalysis, ReActReasoning,
    EFFICACY_CONFIG, extract_aspect_value, validate_aspect_index, is_action_supported
)

# Hard-coded path to verify against actual CSV
trial_test_df_path = os.path.join(project_root, 'data/clinicaltrial/csv/trial-failure-reason-identification/merge/all_phases_merged.csv')

# check file exist if not, raise error
if not os.path.exists(trial_test_df_path):
    raise FileNotFoundError(f"CSV file not found at path: {trial_test_df_path}, please run reTrial/data/clinicaltrial/preprocess.py first.")


# =============================================================================
# Global-memory-guided aspect expansion.
# When global_pool is enabled, the selection stage is allowed up to this many
# EXTRA aspect slots beyond `max_aspects`, but only for aspects the pool has
# explicitly calibrated (see `_apply_efficacy_decision_rules` pool-calibration
# block). Hardcoded capability of the memory module, NOT a user-tunable config.
# wo_mem pipeline: self._has_global_pool is False -> this constant is never
# consulted in the selection path (see `_select_aspects_with_coverage`).
# =============================================================================
EXPLORE_EXTRA_ASPECT_FROM_MEM = 2

# Keyword dictionary used to guess a pool category for a criterion text.
# Only consulted when global_pool is provided; no effect on wo_mem runs.
# The dict is deliberately broad -- exclusion-side coverage (pregnancy,
# HIV, hepatic, pacemaker, etc.) matters as much as inclusion-side coverage.
_CATEGORY_KEYWORDS = {
    "demographic":          ["age", "years", "weight", "kg", "bmi", "height", "body mass",
                             "male", "female", "gender", "pediatric", "adult", "elderly",
                             "menopaus", "childbearing",
                             "pregnan", "lactat", "contracept", "nursing", "fertil"],
    "procedural":           ["surgery", "surgical", "procedure", "visit", "screening",
                             "baseline", "washout", "biopsy", "imaging", "scan"],
    "vague_safety":         ["severe", "serious", "investigator", "may ", "might ",
                             "risk of", "judgment", "significant",
                             "allergic", "hypersensitiv", "unable to", "unwilling",
                             "psychiatric", "compliance", "adverse"],
    "biomarker_enrichment": ["biomarker", "level", "score", "threshold", "count",
                             "ng/ml", "mg/dl", "positive for", ">=", "elevated"],
    "broad_medication":     ["medication", "drug", "therapy", "treatment", "antibiotic",
                             "anticoag", "steroid", "immunosuppress",
                             "anticoagulant", "concurrent", "contraindicated",
                             "chemotherapy", "radiation"],
    "comorbidity":          ["history of", "diagnosis", "condition", "disease",
                             "infection", "hypertens", "diabetes", "cancer", "tumor",
                             "hepatic", "renal", "cardiac", "hematolog", "hepatitis",
                             "hiv", "infect", "bleeding", "pulmonary", "neurologic",
                             "pacemaker", "dependence"],
    "timing_restrictions":  ["within", "prior to", "days", "weeks", "months", "washout"],
}


def _guess_aspect_category(criterion_text: str) -> Optional[str]:
    """Keyword-match a criterion text to a pool category. None if no match."""
    if not criterion_text:
        return None
    t = criterion_text.lower()
    for cat, kws in _CATEGORY_KEYWORDS.items():
        for kw in kws:
            if kw in t:
                return cat
    return None


@dataclass
class EfficacyGapProfile:
    """Structured efficacy gap analysis (LLM-parsed from failure_reason)"""
    endpoint: str = ''
    observed_result: str = ''
    expected_result: str = ''
    efficacy_gap: float = 0.0  # percentage points
    mechanism: str = ''
    disease: str = ''
    missing_enrichment_hint: str = ''
    prior_therapy: str = ''
    line_of_therapy_mismatch: bool = False

    def to_dict(self):
        return {
            'endpoint': self.endpoint,
            'observed_result': self.observed_result,
            'expected_result': self.expected_result,
            'efficacy_gap': self.efficacy_gap,
            'mechanism': self.mechanism,
            'disease': self.disease,
            'missing_enrichment_hint': self.missing_enrichment_hint,
            'prior_therapy': self.prior_therapy,
            'line_of_therapy_mismatch': self.line_of_therapy_mismatch
        }

@dataclass
class DosageAssessment:
    """Dosage efficacy classification"""
    classification: str = ''  # SUBOPTIMAL | APPROPRIATE | EXCESSIVE
    reasoning: str = ''
    suggested_modification: str = ''

    def to_dict(self):
        return {
            'classification': self.classification,
            'reasoning': self.reasoning,
            'suggested_modification': self.suggested_modification
        }

@dataclass
class OutcomeAssessment:
    """Target primary outcome assessment"""
    classification: str = ''  # TOO_AMBITIOUS | APPROPRIATE | INSUFFICIENTLY_POWERED
    reasoning: str = ''
    suggested_modification: str = ''

    def to_dict(self):
        return {
            'classification': self.classification,
            'reasoning': self.reasoning,
            'suggested_modification': self.suggested_modification
        }

@dataclass
class PowerAssessment:
    """Statistical power assessment (LLM-driven)"""
    enrollment: int = 0
    is_underpowered: bool = False
    power_confidence: str = ''  # DEFINITE | LIKELY | POSSIBLE | ADEQUATE
    required_sample_size: int = 0
    power_multiplier: float = 1.0
    primary_root_cause: str = ''  # POWER | DESIGN | BOTH | UNCLEAR
    reasoning: str = ''

    def to_dict(self):
        return {
            'enrollment': self.enrollment,
            'is_underpowered': self.is_underpowered,
            'power_confidence': self.power_confidence,
            'required_sample_size': self.required_sample_size,
            'power_multiplier': self.power_multiplier,
            'primary_root_cause': self.primary_root_cause,
            'reasoning': self.reasoning
        }

class AnalysisAgent:
    """
    FIXED Efficacy Analysis Agent with CRITICAL BUG FIX:
    - Dosage/Outcome now get EXPLICIT trade-off analysis (like eligibility criteria)
    - Not just auto-add, but full LLM reasoning visible in chain
    
    Novelties:
    - Disk-based caching (trial_context, efficacy_gap_profile, classifications, assessments)
    - Global pool warm-start injection (iteration 1 only)
    - Aspect coverage tracking (explored_aspects, banned_aspects)
    - Improved feasibility encoding in TradeOffAnalysis reasoning

    Key Principles:
    - LLM extracts ALL domain context (no regex patterns)
    - LLM determines thresholds contextually (no hardcoded rules)
    - LLM suggests enrichment based on mechanism (no oncology checklist)
    - LLM estimates feasibility based on formulation (no arbitrary multipliers)

    ReAct Steps:
    0. Contextualize trial (LLM extracts domain, mechanism, endpoint type) [CACHED]
    0.5. Efficacy Gap Profiling (LLM parses failure_reason) [CACHED]
    1. Classify criteria + dosage + outcome (LLM multi-label) [CACHED]
    1.5. Statistical Power Assessment (LLM contextual analysis) [CACHED]
    2. Mechanism alignment check (LLM domain-specific enrichment)
    3. Trade-off analysis (FIX: dosage/outcome get explicit LLM analysis)
    4. Prioritize with SIMPLICITY-FIRST (LLM decision tree with prev_rules)
    5. Synthesize with tiered recommendations (LLM stratification with global pool warm-start)
    6. Select aspects (prefer high confidence with aspect coverage filtering)
    """

    def __init__(self, llm_agent: LLMAgent, max_aspects: int = 5):
        self.llm = llm_agent
        self.agent_name = "EfficacyAnalysisAgent"
        self.step_type = "analysis"
        self.max_aspects = max_aspects
        self.config = EFFICACY_CONFIG
        # Set per-call in execute() based on whether global_pool is provided.
        # Gates pool calibration, rotation, memory-guided expansion, and the
        # random KEEP->MODIFY exploration probe. When False, every pool-gated
        # branch is skipped and the selection pipeline reduces to vanilla.
        self._has_global_pool = False

    def execute(self, retrial_chain, prev_rules_path: Optional[str] = None, global_pool=None, iteration: int = 1):
        """Execute efficacy-aware ReAct analysis with caching and global pool integration."""

        # Record pool availability for downstream gating. wo_mem sets this
        # False and never enters any pool-specific branch.
        self._has_global_pool = (global_pool is not None)

        input_data = retrial_chain.trial_data
        nct_id = input_data.get('nct_id', 'UNKNOWN')

        # Setup cache directory
        cache_dir = os.path.join(project_root, f"results/efficacy/{nct_id}")
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, "cached_analysis_components.json")

        # Load previous rules if available
        prev_rules = None
        if prev_rules_path and os.path.exists(prev_rules_path):
            with open(prev_rules_path, 'r') as f:
                prev_rules = json.load(f)
            print(f"\n  [ITERATION {iteration}] Loaded previous rules from: {prev_rules_path}")

        # Initialize ReAct reasoning chain
        react_reasoning = ReActReasoning()

        # Try load from cache
        cached_data = self._load_cached_components(cache_path)

        if cached_data:
            print(f"\n  [CACHE HIT] Loaded cached analysis components from {cache_path}")
            trial_context = self._deserialize_trial_context(cached_data["trial_context"])
            efficacy_gap_profile = self._deserialize_efficacy_gap_profile(cached_data["efficacy_gap_profile"])
            classification = self._deserialize_classifications(cached_data["classifications"])
            dosage_assessment = self._deserialize_dosage_assessment(cached_data["dosage_assessment"])
            outcome_assessment = self._deserialize_outcome_assessment(cached_data["outcome_assessment"])
            power_assessment = self._deserialize_power_assessment(cached_data["power_assessment"])
            
            # Populate react_reasoning from cache
            react_reasoning.step0_contextualize = json.dumps({
                **trial_context.to_dict(),
                'efficacy_gap_profile': efficacy_gap_profile.to_dict(),
                'dosage_assessment': dosage_assessment.to_dict(),
                'outcome_assessment': outcome_assessment.to_dict(),
                'power_assessment': power_assessment.to_dict()
            }, indent=2)
            react_reasoning.step1_classification = classification
            
            retrial_chain.trial_context = trial_context
            
            print(f"  [CACHE] Skipped Steps 0, 0.5, 1, 1.5 (0 LLM calls)")
        else:
            print(f"\n  [CACHE MISS] Running fresh analysis (will cache for future iterations)")
            
            # STEP 0: Contextualize trial
            print(f"\n{'='*80}")
            print("STEP 0: CONTEXTUALIZE TRIAL")
            print(f"{'='*80}")

            trial_context = self._contextualize_trial(input_data)
            react_reasoning.step0_contextualize = json.dumps(trial_context.to_dict(), indent=2)
            retrial_chain.trial_context = trial_context

            print(f"Phase: {trial_context.phase}")
            print(f"Mechanism: {trial_context.mechanism_of_action}")
            print(f"Endpoint Type: {trial_context.primary_endpoint_type}")

            # STEP 0.5: Efficacy Gap Profiling
            print(f"\n{'='*80}")
            print("STEP 0.5: EFFICACY GAP PROFILING (LLM)")
            print(f"{'='*80}")

            efficacy_gap_profile = self._profile_efficacy_gap(input_data, trial_context)

            # Store in react_reasoning
            contextualize_dict = json.loads(react_reasoning.step0_contextualize)
            contextualize_dict['efficacy_gap_profile'] = efficacy_gap_profile.to_dict()
            react_reasoning.step0_contextualize = json.dumps(contextualize_dict, indent=2)

            print(f"Endpoint: {efficacy_gap_profile.endpoint}")
            print(f"Observed: {efficacy_gap_profile.observed_result}, Expected: {efficacy_gap_profile.expected_result}")
            print(f"Efficacy Gap: {efficacy_gap_profile.efficacy_gap}%")
            print(f"Missing Enrichment Hint: {efficacy_gap_profile.missing_enrichment_hint[:100]}...")

            # STEP 1: Classify criteria + dosage + outcome
            print(f"\n{'='*80}")
            print("STEP 1: CLASSIFY CRITERIA + DOSAGE + OUTCOME (EFFICACY LENS)")
            print(f"{'='*80}")

            classification, dosage_assessment, outcome_assessment = self._classify_criteria_dosage_outcome(
                input_data, trial_context, efficacy_gap_profile
            )
            react_reasoning.step1_classification = classification

            # Store assessments in step0 context
            contextualize_dict['dosage_assessment'] = dosage_assessment.to_dict()
            contextualize_dict['outcome_assessment'] = outcome_assessment.to_dict()
            react_reasoning.step0_contextualize = json.dumps(contextualize_dict, indent=2)

            print(f"  Classified {len(classification)} criteria")
            print(f"  Dosage: {dosage_assessment.classification}")
            print(f"  Outcome: {outcome_assessment.classification}")

            # STEP 1.5: Statistical Power Assessment
            print(f"\n{'='*80}")
            print("STEP 1.5: STATISTICAL POWER ASSESSMENT (LLM)")
            print(f"{'='*80}")

            power_assessment = self._assess_statistical_power(
                input_data, trial_context, efficacy_gap_profile
            )

            # Store in context
            contextualize_dict['power_assessment'] = power_assessment.to_dict()
            react_reasoning.step0_contextualize = json.dumps(contextualize_dict, indent=2)

            print(f"Enrollment: {power_assessment.enrollment}")
            print(f"Underpowered: {power_assessment.is_underpowered} ({power_assessment.power_confidence})")
            print(f"Required Sample Size: {power_assessment.required_sample_size}")
            print(f"Power Multiplier: {power_assessment.power_multiplier:.2f}x")
            print(f"Primary Root Cause: {power_assessment.primary_root_cause}")
            print(f"Reasoning: {power_assessment.reasoning}")
            
            # Save to cache
            self._save_to_cache(
                trial_context=trial_context,
                efficacy_gap_profile=efficacy_gap_profile,
                classification=classification,
                dosage_assessment=dosage_assessment,
                outcome_assessment=outcome_assessment,
                power_assessment=power_assessment,
                cache_path=cache_path
            )

        # STEP 2: Mechanism alignment (with power context)
        print(f"\n{'='*80}")
        print("STEP 2: MECHANISM ALIGNMENT (WITH POWER CONTEXT)")
        print(f"{'='*80}")

        mechanism_analysis, missing_enrichment, dosage_gap, endpoint_gap = self._check_mechanism_alignment_efficacy(
            input_data, trial_context, classification, efficacy_gap_profile, 
            dosage_assessment, outcome_assessment, power_assessment
        )
        react_reasoning.step2_mechanism_alignment = mechanism_analysis

        print(f"Mechanism Analysis:\n{mechanism_analysis[:200]}...")
        if missing_enrichment:
            print(f"\n[DETECTED] {len(missing_enrichment)} missing enrichments")
            for me in missing_enrichment[:3]:
                print(f"  - {me['criterion'][:80]}...")
                print(f"    Expected benefit: {me.get('expected_benefit', 'N/A')}")
        if dosage_gap:
            print(f"\n[DOSAGE GAP] {dosage_gap[:150]}...")
        if endpoint_gap:
            print(f"\n[ENDPOINT GAP] {endpoint_gap[:150]}...")

        # STEP 3: Trade-off analysis (FIXED: dosage/outcome get explicit analysis)
        print(f"\n{'='*80}")
        print("STEP 3: TRADE-OFF ANALYSIS (FIXED: DOSAGE/OUTCOME EXPLICIT)")
        print(f"{'='*80}")

        tradeoff_analysis = self._analyze_tradeoffs_efficacy(
            input_data, trial_context, classification, efficacy_gap_profile,
            dosage_assessment, outcome_assessment, power_assessment,
            mechanism_analysis, missing_enrichment, dosage_gap, endpoint_gap,
            global_pool=global_pool,
        )
        react_reasoning.step3_tradeoff_analysis = tradeoff_analysis

        print(f"  Analyzed {len(tradeoff_analysis)} potential modifications")

        # STEP 4: Prioritize
        print(f"\n{'='*80}")
        print("STEP 4: PRIORITIZE (SIMPLICITY-FIRST WITH PREV_RULES)")
        print(f"{'='*80}")

        prioritization = self._prioritize_actions_simplicity_first(
            input_data, trial_context, efficacy_gap_profile, power_assessment, 
            tradeoff_analysis, prev_rules
        )
        react_reasoning.step4_prioritization = prioritization

        print(f"Prioritization:\n{prioritization[:200]}...")

        # STEP 5: Synthesize
        print(f"\n{'='*80}")
        print("STEP 5: SYNTHESIZE (TIERED RECOMMENDATIONS WITH GLOBAL POOL)")
        print(f"{'='*80}")

        synthesis = self._synthesize_analysis_tiered(
            input_data, trial_context, efficacy_gap_profile, power_assessment,
            tradeoff_analysis, prioritization, global_pool, iteration
        )
        react_reasoning.step5_synthesis = synthesis
        retrial_chain.failure_analysis = synthesis
        retrial_chain.react_reasoning = react_reasoning

        print(f"\nSynthesis:\n{synthesis}")

        # STEP 6: Select aspects
        print(f"\n{'='*80}")
        print("STEP 6: SELECT ASPECTS (WITH ASPECT COVERAGE FILTERING)")
        print(f"{'='*80}")

        selected_aspects = self._select_aspects_with_coverage(
            tradeoff_analysis, efficacy_gap_profile, power_assessment, input_data, prev_rules,
            iteration=iteration,
        )

        # Validate against CSV
        print(f"\n{'='*80}")
        print("STEP 7: CSV VALIDATION")
        print(f"{'='*80}")

        validated_aspects = self._validate_aspects_against_csv(
            aspects=selected_aspects,
            nct_id=nct_id
        )

        retrial_chain.aspect_li = validated_aspects

        print(f"\n{'='*80}")
        print(f"TOTAL VALIDATED ASPECTS: {len(validated_aspects)}")
        print(f"{'='*80}")

        for aspect in validated_aspects:
            action_label = f"[{aspect.analysis.action_type}] {aspect.aspect_name}"
            if aspect.aspect_index is not None:
                action_label += f"[{aspect.aspect_index}]"
            else:
                action_label += "[ADD/SCALAR]"
            print(f"  {action_label}")

        return validated_aspects

    # ========================================================================
    # CACHING METHODS
    # ========================================================================

    def _load_cached_components(self, cache_path: str) -> Optional[Dict]:
        """Load cached trial_context, efficacy_gap_profile, classifications, assessments."""
        if not os.path.exists(cache_path):
            return None
        
        try:
            with open(cache_path, 'r') as f:
                cached_data = json.load(f)
            return cached_data
        except Exception as e:
            print(f"  [CACHE ERROR] Failed to load cache: {e}")
            return None

    def _save_to_cache(
        self,
        trial_context: TrialContext,
        efficacy_gap_profile: EfficacyGapProfile,
        classification: List[CriterionClassification],
        dosage_assessment: DosageAssessment,
        outcome_assessment: OutcomeAssessment,
        power_assessment: PowerAssessment,
        cache_path: str
    ):
        """Save all expensive LLM results to cache."""
        cache_data = {
            "trial_context": trial_context.to_dict(),
            "efficacy_gap_profile": efficacy_gap_profile.to_dict(),
            "classifications": [
                {
                    "aspect_name": c.aspect_name,
                    "aspect_index": c.aspect_index,
                    "criterion_text": c.criterion_text,
                    "participation_barrier_score": c.participation_barrier_score,
                    "safety_exclusion_score": c.safety_exclusion_score,
                    "selection_criterion_score": c.selection_criterion_score,
                    "enrichment_criterion_score": c.enrichment_criterion_score,
                    "primary_category": c.primary_category,
                    "reasoning": c.reasoning
                }
                for c in classification
            ],
            "dosage_assessment": dosage_assessment.to_dict(),
            "outcome_assessment": outcome_assessment.to_dict(),
            "power_assessment": power_assessment.to_dict()
        }
        
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'w') as f:
            json.dump(cache_data, f, indent=2)
        
        print(f"  [CACHE] Saved to {cache_path}")

    def _deserialize_trial_context(self, context_dict: Dict) -> TrialContext:
        """Deserialize trial context from cache."""
        return TrialContext(
            phase=context_dict.get("phase", "Unknown"),
            mechanism_of_action=context_dict.get("mechanism_of_action", "Unknown"),
            primary_endpoint_type=context_dict.get("primary_endpoint_type", "Unknown"),
            condition_severity=context_dict.get("condition_severity", "Unknown")
        )

    def _deserialize_efficacy_gap_profile(self, egp_dict: Dict) -> EfficacyGapProfile:
        """Deserialize efficacy gap profile from cache."""
        return EfficacyGapProfile(
            endpoint=egp_dict.get("endpoint", ""),
            observed_result=egp_dict.get("observed_result", ""),
            expected_result=egp_dict.get("expected_result", ""),
            efficacy_gap=egp_dict.get("efficacy_gap", 0.0),
            mechanism=egp_dict.get("mechanism", ""),
            disease=egp_dict.get("disease", ""),
            missing_enrichment_hint=egp_dict.get("missing_enrichment_hint", ""),
            prior_therapy=egp_dict.get("prior_therapy", ""),
            line_of_therapy_mismatch=egp_dict.get("line_of_therapy_mismatch", False)
        )

    def _deserialize_classifications(self, class_list: List[Dict]) -> List[CriterionClassification]:
        """Deserialize classifications from cache."""
        classifications = []
        for c in class_list:
            classification = CriterionClassification(
                aspect_name=c["aspect_name"],
                aspect_index=c["aspect_index"],
                criterion_text=c["criterion_text"],
                participation_barrier_score=c["participation_barrier_score"],
                safety_exclusion_score=c["safety_exclusion_score"],
                selection_criterion_score=c["selection_criterion_score"],
                enrichment_criterion_score=c["enrichment_criterion_score"],
                primary_category=c["primary_category"],
                reasoning=c["reasoning"]
            )
            classifications.append(classification)
        return classifications

    def _deserialize_dosage_assessment(self, da_dict: Dict) -> DosageAssessment:
        """Deserialize dosage assessment from cache."""
        return DosageAssessment(
            classification=da_dict.get("classification", "APPROPRIATE"),
            reasoning=da_dict.get("reasoning", ""),
            suggested_modification=da_dict.get("suggested_modification", "N/A")
        )

    def _deserialize_outcome_assessment(self, oa_dict: Dict) -> OutcomeAssessment:
        """Deserialize outcome assessment from cache."""
        return OutcomeAssessment(
            classification=oa_dict.get("classification", "APPROPRIATE"),
            reasoning=oa_dict.get("reasoning", ""),
            suggested_modification=oa_dict.get("suggested_modification", "N/A")
        )

    def _deserialize_power_assessment(self, pa_dict: Dict) -> PowerAssessment:
        """Deserialize power assessment from cache."""
        return PowerAssessment(
            enrollment=pa_dict.get("enrollment", 0),
            is_underpowered=pa_dict.get("is_underpowered", False),
            power_confidence=pa_dict.get("power_confidence", "ADEQUATE"),
            required_sample_size=pa_dict.get("required_sample_size", 0),
            power_multiplier=pa_dict.get("power_multiplier", 1.0),
            primary_root_cause=pa_dict.get("primary_root_cause", "UNCLEAR"),
            reasoning=pa_dict.get("reasoning", "")
        )

    # ========================================================================
    # STEP 0: CONTEXTUALIZE (same as before)
    # ========================================================================

    def _contextualize_trial(self, trial_data: Dict) -> TrialContext:
        """STEP 0: Extract trial characteristics (LLM extracts domain context)."""

        condition = trial_data.get('condition', '')
        intervention = trial_data.get('intervention/intervention_name', '')
        phase = trial_data.get('phase', 'Unknown')
        failure_reason = trial_data.get('failure_reason', '')
        summary = trial_data.get('summary', '')[:500]
        target_outcome = trial_data.get('target_primary_outcome', '')[:300]

        prompt = f"""Extract trial context for domain reasoning. DO NOT use hardcoded patterns - reason from the data.

<trial_info>
<phase>{phase}</phase>
<condition>{condition}</condition>
<intervention>{intervention}</intervention>
<failure_reason>{failure_reason}</failure_reason>
<summary>{summary}</summary>
<target_outcome>{target_outcome}</target_outcome>
</trial_info>

<task>
Extract (reason from context, don't pattern-match):
1. MECHANISM_OF_ACTION: How does the intervention work? What pathways/targets? (1-2 sentences)
2. PRIMARY_ENDPOINT_TYPE: What outcome is measured? (survival, response rate, symptom score, biomarker, quality of life)
   - Also note: how many primary endpoints does this trial have? (single vs multiple/co-primary)
   - What comparator is used? (concurrent placebo, active control, external benchmark/threshold, no comparator)
   - Is the endpoint measured against the comparator arm or against a fixed reference value?
3. CONDITION_SEVERITY: Is this acute/chronic? Severe/moderate/mild? Life-threatening or quality-of-life?

Additionally extract:
4. REGIMEN_STRUCTURE: Describe the treatment regimen beyond just dose magnitude:
   - Route of administration (oral, IV, SC, IM, topical, etc.)
   - Dosing frequency and schedule
   - Treatment paradigm (monotherapy, adjunctive/add-on to background therapy, combination, sequential)
   - Whether background/concomitant therapies are maintained, tapered, or removed during the trial
5. COMPARATOR_ARCHITECTURE: What is the trial compared against?
   - Concurrent control (placebo, active comparator, standard of care)
   - External/historical benchmark or threshold
   - Single-arm with predefined success criterion

CRITICAL: Be specific to THIS trial. Don't assume:
- "Phase 2 = ORR" (could be pain scores, biomarkers, etc.)
- "Cancer = response rate" (could be survival)
- "Pain = VAS" (could be composite scores)

Extract ACTUAL endpoint type from target_outcome if available.
</task>

<output_format>
<context>
<mechanism_of_action>[mechanism with pathways/targets]</mechanism_of_action>
<primary_endpoint_type>[actual endpoint being measured - be specific, note if multiple co-primary endpoints exist]</primary_endpoint_type>
<condition_severity>[severity assessment]</condition_severity>
</context>
</output_format>"""

        response = self.llm.chat(prompt)

        # Parse response
        moa_match = re.search(r'<mechanism_of_action>(.*?)</mechanism_of_action>', response, re.DOTALL)
        endpoint_match = re.search(r'<primary_endpoint_type>(.*?)</primary_endpoint_type>', response, re.DOTALL)
        severity_match = re.search(r'<condition_severity>(.*?)</condition_severity>', response, re.DOTALL)

        trial_context = TrialContext(
            phase=phase,
            mechanism_of_action=moa_match.group(1).strip() if moa_match else "Unknown",
            primary_endpoint_type=endpoint_match.group(1).strip() if endpoint_match else "Unknown",
            condition_severity=severity_match.group(1).strip() if severity_match else "Unknown"
        )

        return trial_context

    # ========================================================================
    # STEP 0.5: EFFICACY GAP PROFILING (same as before)
    # ========================================================================

    def _profile_efficacy_gap(
        self,
        trial_data: Dict,
        trial_context: TrialContext
    ) -> EfficacyGapProfile:
        """STEP 0.5: Parse efficacy gap from failure_reason (LLM extracts, no regex patterns)."""

        failure_reason = trial_data.get('failure_reason', '')
        intervention = trial_data.get('intervention/intervention_name', '')
        condition = trial_data.get('condition', '')
        phase = trial_context.phase
        mechanism = trial_context.mechanism_of_action
        endpoint_type = trial_context.primary_endpoint_type

        prompt = f"""Extract efficacy gap information from failure description. DO NOT use pattern matching - reason from context.

<trial_info>
<phase>{phase}</phase>
<condition>{condition}</condition>
<intervention>{intervention}</intervention>
<mechanism>{mechanism}</mechanism>
<endpoint_type>{endpoint_type}</endpoint_type>
<failure_reason>{failure_reason}</failure_reason>
</trial_info>

<task>
Extract (reason contextually, no keyword matching):
1. ENDPOINT: What metric failed? Use endpoint_type if failure_reason is vague.
   - CRITICAL: If the termination/failure reason specifies WHICH DIMENSION of efficacy failed
     (e.g., failed on one endpoint but not another, failed on a specific disease measure),
     this is the most important diagnostic signal. Extract it precisely.
   - If the trial had multiple primary endpoints, identify which one(s) drove the failure.
2. OBSERVED_RESULT: What was actually observed? (extract numbers if present, otherwise "Unknown")
3. EXPECTED_RESULT: What was expected/hoped for? (extract if stated, otherwise "Unknown")
4. EFFICACY_GAP: Numeric gap in percentage points. If unknown, estimate from severity of failure.
   - If failure_reason says "failed" with no details: estimate 20-30% gap (moderate)
   - If says "insufficient" or "marginal": estimate 10-20% gap (small)
   - If says "no benefit" or "negative": estimate 30%+ gap (large)
5. MISSING_ENRICHMENT_HINT: Any hints about patient selection issues? (unselected, no biomarker, heterogeneous)
   - Also consider: is the enrolled population too refractory (pre-treated, resistant) such that
     the expected treatment effect is attenuated? Or is it too broad (unselected) such that
     responders are diluted? Think about BOTH directions.
6. PRIOR_THERAPY: Any mention of treatment line? (first-line, refractory, treatment-naive)
7. LINE_MISMATCH: Does mechanism suggest one line but trial enrolled another?
8. STRUCTURAL_DIAGNOSIS: Beyond the numeric gap, what structural design features may have
   contributed to failure? Consider:
   - Was the comparator architecture (what the drug is measured against) appropriate?
   - Was the treatment paradigm (how the drug is given in context of other therapies) appropriate?
   - Was the endpoint paradigm (what is measured and how success is defined) well-matched to
     the drug's expected mechanism and the enrolled population?
   - Could the trial design have made it structurally difficult to demonstrate efficacy
     regardless of the drug's true effect?

CRITICAL: Don't assume patterns like "Phase 2 = ORR". Extract from actual data.
The "Why Stopped" or termination reason is often the single most informative field — read it
carefully for specific diagnostic signals about what went wrong and why.
</task>

<output_format>
<efficacy_gap>
<endpoint>[specific endpoint that failed]</endpoint>
<observed_result>[value or "Unknown"]</observed_result>
<expected_result>[value or "Unknown"]</expected_result>
<efficacy_gap>[number only]</efficacy_gap>
<missing_enrichment_hint>[selection issues or "None detected"]</missing_enrichment_hint>
<prior_therapy>[treatment line or "Unknown"]</prior_therapy>
<line_mismatch>[true/false]</line_mismatch>
<reasoning>[1-2 sentences explaining your extraction]</reasoning>
</efficacy_gap>
</output_format>"""

        response = self.llm.chat(prompt)

        # Parse response
        profile = EfficacyGapProfile()
        profile.mechanism = mechanism
        profile.disease = condition

        try:
            endpoint_match = re.search(r'<endpoint>(.*?)</endpoint>', response, re.DOTALL)
            observed_match = re.search(r'<observed_result>(.*?)</observed_result>', response, re.DOTALL)
            expected_match = re.search(r'<expected_result>(.*?)</expected_result>', response, re.DOTALL)
            gap_match = re.search(r'<efficacy_gap>(.*?)</efficacy_gap>', response, re.DOTALL)
            enrichment_match = re.search(r'<missing_enrichment_hint>(.*?)</missing_enrichment_hint>', response, re.DOTALL)
            therapy_match = re.search(r'<prior_therapy>(.*?)</prior_therapy>', response, re.DOTALL)
            mismatch_match = re.search(r'<line_mismatch>(.*?)</line_mismatch>', response, re.DOTALL)

            profile.endpoint = endpoint_match.group(1).strip() if endpoint_match else endpoint_type
            profile.observed_result = observed_match.group(1).strip() if observed_match else "Unknown"
            profile.expected_result = expected_match.group(1).strip() if expected_match else "Unknown"

            if gap_match:
                gap_text = gap_match.group(1).strip()
                gap_number = re.search(r'(\d+\.?\d*)', gap_text)
                profile.efficacy_gap = float(gap_number.group(1)) if gap_number else 20.0
            else:
                profile.efficacy_gap = 20.0

            profile.missing_enrichment_hint = enrichment_match.group(1).strip() if enrichment_match else "None detected"
            profile.prior_therapy = therapy_match.group(1).strip() if therapy_match else "Unknown"

            if mismatch_match:
                mismatch_text = mismatch_match.group(1).strip().lower()
                profile.line_of_therapy_mismatch = mismatch_text == 'true'
            else:
                profile.line_of_therapy_mismatch = False

        except Exception as e:
            print(f"  [WARNING] Failed to parse efficacy gap: {e}")
            profile.endpoint = endpoint_type
            profile.efficacy_gap = 20.0

        return profile

# ========================================================================
# STEPS 1 AND 1.5 CONTINUE IN PART 2 DUE TO LENGTH
# ========================================================================
# ========================================================================
    # STEP 1: CLASSIFY CRITERIA + DOSAGE + OUTCOME (same as before)
    # ========================================================================

    def _classify_criteria_dosage_outcome(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        efficacy_gap_profile: EfficacyGapProfile
    ) -> Tuple[List[CriterionClassification], DosageAssessment, OutcomeAssessment]:
        """STEP 1: Multi-label classification with EFFICACY focus."""

        incl_criteria = trial_data.get('eligibility/inclusion_criteria', [])
        excl_criteria = trial_data.get('eligibility/exclusion_criteria', [])
        dosage = trial_data.get('dosage', 'Not specified')
        target_outcome = trial_data.get('target_primary_outcome', 'Not specified')

        dosage_text = dosage if len(dosage) <= 1000 else dosage[:1000] + "..."
        outcome_text = target_outcome if len(target_outcome) <= 1000 else target_outcome[:1000] + "..."

        # Build criteria XML
        criteria_xml = []
        for idx, crit in enumerate(incl_criteria):
            if crit and crit.strip():
                criteria_xml.append(
                    f'<criterion aspect_name="eligibility/inclusion_criteria" index="{idx}">{crit}</criterion>'
                )

        for idx, crit in enumerate(excl_criteria):
            if crit and crit.strip():
                criteria_xml.append(
                    f'<criterion aspect_name="eligibility/exclusion_criteria" index="{idx}">{crit}</criterion>'
                )

        criteria_section = "\n".join(criteria_xml)

        # Build efficacy gap summary
        efficacy_summary = f"""Endpoint: {efficacy_gap_profile.endpoint}
Observed: {efficacy_gap_profile.observed_result}, Expected: {efficacy_gap_profile.expected_result}
Efficacy Gap: {efficacy_gap_profile.efficacy_gap}%
Missing Enrichment Hint: {efficacy_gap_profile.missing_enrichment_hint}
Prior Therapy: {efficacy_gap_profile.prior_therapy}
Line Mismatch: {efficacy_gap_profile.line_of_therapy_mismatch}"""

        prompt = f"""Classify eligibility criteria, DOSAGE, and TARGET OUTCOME with EFFICACY focus.

Context: {trial_context.phase}, {trial_context.mechanism_of_action}, measuring {trial_context.primary_endpoint_type}

<efficacy_gap_context>
{efficacy_summary}
</efficacy_gap_context>

<current_dosage>{dosage_text}</current_dosage>
<current_outcome>{outcome_text}</current_outcome>

Criteria to classify:
{criteria_section}

Categories (assign scores [0-1] to ALL 4):
1. PARTICIPATION_BARRIER: Timing/waiting requirements, administrative hurdles.
2. SAFETY_EXCLUSION: Medical risks - allergies, drug interactions, organ dysfunction.
3. SELECTION_CRITERION: Defines WHO is eligible - disease type, procedure type.
4. ENRICHMENT_CRITERION: Selects likely responders - biomarkers, mechanism-aligned.

CRITICAL: For efficacy task, weight enrichment_criterion_score HIGHER.
If efficacy gap suggests missing biomarker, flag MISSING enrichment criteria.

<dosage_classification>
Assess the FULL REGIMEN for EFFICACY (not just dose magnitude — context-aware, no assumptions):
- DOSE MAGNITUDE: Is the dose level appropriate? Too low? Too high?
- ROUTE OF ADMINISTRATION: Is the current route optimal for this drug and population?
  Could a different route (oral, SC, IV, IM) improve bioavailability or patient adherence?
- DOSING FREQUENCY/SCHEDULE: Is the interval between doses appropriate for the drug's PK?
- TREATMENT PARADIGM: Is the drug given as monotherapy when adjunctive use might be better?
  Is background therapy appropriately managed (maintained vs removed)?
- DOSE RANGE: If multiple dose arms exist, is the range appropriate? Too narrow? Too low?

Classifications:
- SUBOPTIMAL: Regimen appears suboptimal — this could be dose too low, wrong route,
  wrong frequency, inappropriate treatment paradigm, or dose range that misses the
  therapeutic window. Specify WHICH dimension is suboptimal.
- EXCESSIVE: Dose appears too high (rare, but check for inverted-U curves)
- APPROPRIATE: Full regimen reasonable for mechanism and population

Don't assume "higher is always better" - reason from mechanism.
Don't default to APPROPRIATE — critically evaluate each dimension of the regimen.
</dosage_classification>

<outcome_classification>
Assess target primary outcome for FEASIBILITY (context-aware):
- Consider endpoint type: Survival? Response? Symptom score? Biomarker?
- Consider phase: Is this endpoint typical for this phase?
- Consider sample size: Is current N adequate for this endpoint?
- Consider endpoint multiplicity: Does the trial have multiple co-primary endpoints?
  If so, does each one individually have adequate power? Does the statistical burden
  of multiple primaries reduce the probability of overall success?
- Consider endpoint-comparator fit: Is the endpoint well-suited to the comparator design?
  (e.g., an endpoint defined relative to an external reference may be harder to achieve
  than one defined relative to a concurrent control arm)
- Consider endpoint-population fit: Can the enrolled population realistically achieve
  the success threshold on this endpoint given their baseline characteristics?

Classifications:
- TOO_AMBITIOUS: Endpoint unlikely achievable with current design (including cases where
  the endpoint structure, comparator architecture, or success threshold makes success
  structurally difficult)
- INSUFFICIENTLY_POWERED: Endpoint feasible in principle but needs more subjects
- APPROPRIATE: Endpoint feasible and clinically meaningful

Don't assume patterns - reason from actual endpoint and design.
Don't default to APPROPRIATE — critically evaluate endpoint feasibility.
</outcome_classification>

<output_format>
<classifications>
<classification aspect_name="..." index="X">
<participation_barrier_score>0.X</participation_barrier_score>
<safety_exclusion_score>0.X</safety_exclusion_score>
<selection_criterion_score>0.X</selection_criterion_score>
<enrichment_criterion_score>0.X</enrichment_criterion_score>
<primary_category>PARTICIPATION_BARRIER | SAFETY_EXCLUSION | SELECTION_CRITERION | ENRICHMENT_CRITERION</primary_category>
<reasoning>[1 sentence]</reasoning>
</classification>
...
</classifications>

<dosage_assessment>
<classification>SUBOPTIMAL | APPROPRIATE | EXCESSIVE</classification>
<reasoning>[2 sentences on dose-efficacy relationship, context-aware]</reasoning>
<suggested_modification>[If SUBOPTIMAL: specific dose OR "N/A"]</suggested_modification>
</dosage_assessment>

<outcome_assessment>
<classification>TOO_AMBITIOUS | APPROPRIATE | INSUFFICIENTLY_POWERED</classification>
<reasoning>[2 sentences on endpoint feasibility, context-aware]</reasoning>
<suggested_modification>[If not APPROPRIATE: specific endpoint OR "N/A"]</suggested_modification>
</outcome_assessment>
</output_format>"""

        response = self.llm.chat(prompt)

        # Parse classifications
        classifications = []
        class_pattern = r'<classification aspect_name="(.*?)" index="(\d+)">(.*?)</classification>'
        matches = re.findall(class_pattern, response, re.DOTALL)

        for aspect_name, idx_str, content in matches:
            idx = int(idx_str)

            try:
                pb_score = float(re.search(r'<participation_barrier_score>(.*?)</participation_barrier_score>', content).group(1))
                se_score = float(re.search(r'<safety_exclusion_score>(.*?)</safety_exclusion_score>', content).group(1))
                sc_score = float(re.search(r'<selection_criterion_score>(.*?)</selection_criterion_score>', content).group(1))
                ec_score = float(re.search(r'<enrichment_criterion_score>(.*?)</enrichment_criterion_score>', content).group(1))

                primary_cat = re.search(r'<primary_category>(.*?)</primary_category>', content).group(1).strip()
                reasoning = re.search(r'<reasoning>(.*?)</reasoning>', content, re.DOTALL).group(1).strip()

                # Get criterion text
                if "inclusion" in aspect_name:
                    criterion_text = incl_criteria[idx] if idx < len(incl_criteria) else ""
                else:
                    criterion_text = excl_criteria[idx] if idx < len(excl_criteria) else ""

                classification = CriterionClassification(
                    aspect_name=aspect_name,
                    aspect_index=idx,
                    criterion_text=criterion_text,
                    participation_barrier_score=pb_score,
                    safety_exclusion_score=se_score,
                    selection_criterion_score=sc_score,
                    enrichment_criterion_score=ec_score,
                    primary_category=primary_cat,
                    reasoning=reasoning
                )

                classifications.append(classification)

            except Exception as e:
                print(f"  [WARNING] Failed to parse classification for {aspect_name}[{idx}]: {e}")
                continue

        # Parse dosage assessment
        try:
            dosage_class_match = re.search(
                r'<dosage_assessment>.*?<classification>(.*?)</classification>.*?<reasoning>(.*?)</reasoning>.*?<suggested_modification>(.*?)</suggested_modification>.*?</dosage_assessment>',
                response, re.DOTALL
            )

            if dosage_class_match:
                dosage_assessment = DosageAssessment(
                    classification=dosage_class_match.group(1).strip(),
                    reasoning=dosage_class_match.group(2).strip(),
                    suggested_modification=dosage_class_match.group(3).strip()
                )
            else:
                dosage_assessment = DosageAssessment(
                    classification='APPROPRIATE',
                    reasoning='Unable to parse dosage assessment',
                    suggested_modification='N/A'
                )
        except Exception as e:
            print(f"  [WARNING] Failed to parse dosage assessment: {e}")
            dosage_assessment = DosageAssessment(
                classification='APPROPRIATE',
                reasoning='Parse error',
                suggested_modification='N/A'
            )

        # Parse outcome assessment
        try:
            outcome_class_match = re.search(
                r'<outcome_assessment>.*?<classification>(.*?)</classification>.*?<reasoning>(.*?)</reasoning>.*?<suggested_modification>(.*?)</suggested_modification>.*?</outcome_assessment>',
                response, re.DOTALL
            )

            if outcome_class_match:
                outcome_assessment = OutcomeAssessment(
                    classification=outcome_class_match.group(1).strip(),
                    reasoning=outcome_class_match.group(2).strip(),
                    suggested_modification=outcome_class_match.group(3).strip()
                )
            else:
                outcome_assessment = OutcomeAssessment(
                    classification='APPROPRIATE',
                    reasoning='Unable to parse outcome assessment',
                    suggested_modification='N/A'
                )
        except Exception as e:
            print(f"  [WARNING] Failed to parse outcome assessment: {e}")
            outcome_assessment = OutcomeAssessment(
                classification='APPROPRIATE',
                reasoning='Parse error',
                suggested_modification='N/A'
            )

        return classifications, dosage_assessment, outcome_assessment

    # ========================================================================
    # STEP 1.5: POWER ASSESSMENT (same as before)
    # ========================================================================

    def _assess_statistical_power(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        efficacy_gap_profile: EfficacyGapProfile
    ) -> PowerAssessment:
        """STEP 1.5: Assess if trial failure is power-related (LLM determines thresholds contextually)."""

        enrollment = trial_data.get('enrollment', 0)
        phase = trial_context.phase
        endpoint_type = trial_context.primary_endpoint_type
        condition_severity = trial_context.condition_severity
        efficacy_gap = efficacy_gap_profile.efficacy_gap

        prompt = f"""Assess statistical power contextually (NO hardcoded thresholds - reason from trial characteristics).

<trial_info>
<enrollment>{enrollment}</enrollment>
<phase>{phase}</phase>
<endpoint_type>{endpoint_type}</endpoint_type>
<condition_severity>{condition_severity}</condition_severity>
<efficacy_gap>{efficacy_gap}%</efficacy_gap>
</trial_info>

<task>
Determine if trial was underpowered by reasoning from:
1. Endpoint type requirements:
   - Survival endpoints (OS, PFS): Need 200-500+ subjects for adequate events
   - Response rates (ORR, DCR): Need 80-150 subjects depending on expected rate
   - Continuous outcomes (pain scores, QOL): Need 50-120 subjects for moderate effects
   - Biomarker outcomes: May need only 30-60 if large effect expected
   - Time-to-event with short follow-up: May need more subjects than long follow-up

2. Effect size vs sample size:
   - Large efficacy gap (>30%): Even small N might detect, so likely design issue
   - Moderate gap (15-30%): Typical N needed depends on endpoint variance
   - Small gap (<15%): May need large N, or could be execution/noise

3. Trial phase context:
   - Phase 1: N=20-40 typical (dose-finding)
   - Phase 2: N varies widely (50-200) based on endpoint
   - Phase 3: N=200-1000+ (confirmatory)
   - Rare diseases: Lower N acceptable

4. Domain-specific norms:
   - Oncology Phase 2: 80-120 typical
   - Pain trials: 100-200 typical
   - Cardiovascular: 300-500 typical
   - Rare disease: 30-60 may be adequate

CRITICAL DISTINCTION — "too small" vs "structurally unable":
Many efficacy failures are NOT power problems. Before concluding POWER is the root cause,
ask yourself: "If we doubled or tripled the sample size with the SAME design, would the
trial likely succeed?" If the answer is uncertain, the problem is probably DESIGN, not POWER.

Structural design problems that mimic power problems but are not:
- The comparator architecture makes it hard to measure the drug's true effect (e.g., measuring
  against an external benchmark when the enrolled population differs from the benchmark source)
- The treatment paradigm creates confounds (e.g., removing a therapy that patients depend on
  for disease stability, creating noise that overwhelms the signal)
- The endpoint does not match what the drug actually does (measuring the wrong thing)
- The enrolled population has been pre-selected to have a smaller expected treatment effect
  (e.g., requiring prior failure of similar agents)
- The endpoint success bar is set relative to a reference that may not be achievable in
  the enrolled population under the study conditions
- Early termination at interim due to futility may reflect design mismatch, not just bad luck

When the failure reason mentions specific dimensions that failed, interim analyses, or
termination for futility, lean toward DESIGN unless the sample size is obviously inadequate
for the endpoint type.

Output:
- is_underpowered: [true/false] based on contextual analysis
- power_confidence: [DEFINITE | LIKELY | POSSIBLE | ADEQUATE]
- required_sample_size: [estimated N needed for 80% power]
- power_multiplier: [required_N / current_N]
- primary_root_cause: [POWER | DESIGN | BOTH | UNCLEAR]
  * POWER: If N clearly too small for endpoint AND design is otherwise sound
  * DESIGN: If N adequate OR if the trial's fundamental design (comparator structure,
    treatment paradigm, endpoint paradigm, population selection) made success structurally
    difficult regardless of sample size. This is the MORE COMMON root cause for efficacy failures.
  * BOTH: If N borderline AND design issues
  * UNCLEAR: If insufficient data to determine
- reasoning: [3-4 sentences explaining your assessment. If you conclude DESIGN, specifically
  name which design elements are problematic.]
</task>

<output_format>
<power_assessment>
<is_underpowered>true/false</is_underpowered>
<power_confidence>DEFINITE | LIKELY | POSSIBLE | ADEQUATE</power_confidence>
<required_sample_size>[number]</required_sample_size>
<power_multiplier>[number]</power_multiplier>
<primary_root_cause>POWER | DESIGN | BOTH | UNCLEAR</primary_root_cause>
<reasoning>[3-4 sentences with contextual analysis]</reasoning>
</power_assessment>
</output_format>"""

        response = self.llm.chat(prompt)

        # Parse response
        assessment = PowerAssessment()
        assessment.enrollment = enrollment

        try:
            underpowered_match = re.search(r'<is_underpowered>(.*?)</is_underpowered>', response, re.DOTALL)
            confidence_match = re.search(r'<power_confidence>(.*?)</power_confidence>', response, re.DOTALL)
            required_match = re.search(r'<required_sample_size>(.*?)</required_sample_size>', response, re.DOTALL)
            multiplier_match = re.search(r'<power_multiplier>(.*?)</power_multiplier>', response, re.DOTALL)
            cause_match = re.search(r'<primary_root_cause>(.*?)</primary_root_cause>', response, re.DOTALL)
            reasoning_match = re.search(r'<reasoning>(.*?)</reasoning>', response, re.DOTALL)

            if underpowered_match:
                underpowered_text = underpowered_match.group(1).strip().lower()
                assessment.is_underpowered = underpowered_text == 'true'

            assessment.power_confidence = confidence_match.group(1).strip() if confidence_match else "ADEQUATE"

            if required_match:
                required_text = required_match.group(1).strip()
                required_number = re.search(r'(\d+)', required_text)
                assessment.required_sample_size = int(required_number.group(1)) if required_number else enrollment
            else:
                assessment.required_sample_size = enrollment

            if multiplier_match:
                multiplier_text = multiplier_match.group(1).strip()
                multiplier_number = re.search(r'(\d+\.?\d*)', multiplier_text)
                assessment.power_multiplier = float(multiplier_number.group(1)) if multiplier_number else 1.0
            else:
                assessment.power_multiplier = assessment.required_sample_size / enrollment if enrollment > 0 else 1.0

            assessment.primary_root_cause = cause_match.group(1).strip() if cause_match else "UNCLEAR"
            assessment.reasoning = reasoning_match.group(1).strip() if reasoning_match else "Unable to assess power"

        except Exception as e:
            print(f"  [WARNING] Failed to parse power assessment: {e}")
            assessment.is_underpowered = False
            assessment.power_confidence = "ADEQUATE"
            assessment.required_sample_size = enrollment
            assessment.power_multiplier = 1.0
            assessment.primary_root_cause = "UNCLEAR"
            assessment.reasoning = "Parse error in power assessment"

        return assessment

    # ========================================================================
    # STEP 2: MECHANISM ALIGNMENT (same as before)
    # ========================================================================

    def _check_mechanism_alignment_efficacy(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        classification: List[CriterionClassification],
        efficacy_gap_profile: EfficacyGapProfile,
        dosage_assessment: DosageAssessment,
        outcome_assessment: OutcomeAssessment,
        power_assessment: PowerAssessment
    ) -> Tuple[str, List[Dict], Optional[str], Optional[str]]:
        """STEP 2: Check if design maximizes treatment effect."""

        failure_reason = trial_data.get('failure_reason', '')
        dosage = trial_data.get('dosage', 'Not specified')
        target_outcome = trial_data.get('target_primary_outcome', 'Not specified')

        dosage_text = dosage if len(dosage) <= 1000 else dosage[:1000] + "..."
        outcome_text = target_outcome if len(target_outcome) <= 1000 else target_outcome[:1000] + "..."

        # Build classification summary
        class_summary = []
        for c in classification[:15]:
            class_summary.append(
                f"[{c.primary_category}] {c.aspect_name}[{c.aspect_index}]: {c.criterion_text[:80]}..."
            )

        class_section = "\n".join(class_summary)

        # Build efficacy gap summary
        efficacy_summary = f"""Endpoint: {efficacy_gap_profile.endpoint}
Observed: {efficacy_gap_profile.observed_result}, Expected: {efficacy_gap_profile.expected_result}
Gap: {efficacy_gap_profile.efficacy_gap}%
Mechanism: {efficacy_gap_profile.mechanism}
Missing Enrichment: {efficacy_gap_profile.missing_enrichment_hint}"""

        # Build power assessment summary
        power_summary = f"""Enrollment: {power_assessment.enrollment}
Underpowered: {power_assessment.is_underpowered} ({power_assessment.power_confidence})
Required Sample Size: {power_assessment.required_sample_size} ({power_assessment.power_multiplier:.1f}x current)
Primary Root Cause: {power_assessment.primary_root_cause}
Reasoning: {power_assessment.reasoning}"""

        prompt = f"""Suggest domain-specific enrichment based on mechanism (NO hardcoded oncology patterns - reason from trial context).

<mechanism>{trial_context.mechanism_of_action}</mechanism>
<condition>{trial_context.condition_severity}</condition>
<endpoint_type>{trial_context.primary_endpoint_type}</endpoint_type>

<efficacy_gap_profile>
{efficacy_summary}
</efficacy_gap_profile>

<power_assessment>
{power_summary}
</power_assessment>

<current_dosage>{dosage_text}</current_dosage>
<dosage_assessment>{dosage_assessment.classification} - {dosage_assessment.reasoning}</dosage_assessment>
<current_outcome>{outcome_text}</current_outcome>
<outcome_assessment>{outcome_assessment.classification} - {outcome_assessment.reasoning}</outcome_assessment>
<failure_reason>{failure_reason}</failure_reason>

Criteria classified:
{class_section}

<task>
Assess whether the trial design maximizes the ability to detect the drug's true treatment effect.
This goes beyond biomarker enrichment — consider the full design architecture.

DESIGN ARCHITECTURE ASSESSMENT (evaluate each independently):

A. COMPARATOR ARCHITECTURE:
   - Is the comparator appropriate for measuring the drug's effect?
   - Would a different comparator structure (e.g., concurrent control instead of external
     benchmark, active comparator instead of placebo) better isolate the treatment signal?
   - Is the success criterion anchored to an achievable reference for this population?

B. TREATMENT PARADIGM / REGIMEN STRUCTURE:
   - Is the drug given in a context that allows its effect to be observed?
   - Are concomitant/background therapies managed in a way that preserves the signal?
   - Could changing the treatment paradigm (e.g., how the drug relates to other therapies)
     improve the chance of demonstrating efficacy?
   - Is the route/formulation/schedule optimal for exposure and adherence?

C. ENDPOINT PARADIGM:
   - Does the primary endpoint measure what the drug actually does?
   - If there are multiple primary endpoints, does the structure help or hinder success?
   - Is the measurement timepoint appropriate for the drug's expected time to effect?

D. POPULATION SELECTION (enrichment/broadening):
   - Is the population appropriately selected for the drug's mechanism?
   - Consider BOTH directions: the population might be too narrow (over-selected, too
     refractory, too pre-treated → attenuated effect) OR too broad (unselected → diluted effect)
   - Suggest mechanism-aligned enrichment OR broadening based on the specific context
   - Consider domain-specific biomarkers/phenotypes:
     * Oncology: Molecular markers (PD-L1, gene mutations, MSI, TMB)
     * Pain: Phenotypes (opioid tolerance, pain duration, centralized pain, catastrophizing)
     * Cardiovascular: Risk factors (prior MI, diabetes, LDL, blood pressure)
     * Metabolic: Baseline values (HbA1c, BMI, insulin resistance)
     * Psychiatric: Baseline severity, prior treatment failure, symptom profiles
     * Autoimmune: Biomarkers (CRP, ESR, antibody levels)
   → Don't default to oncology markers for non-cancer trials!

If power_assessment says POWER is root cause:
  → Prioritize sample size increase over enrichment
  → Suggest EXPLORATORY biomarker collection (don't select on it)

If power_assessment says DESIGN is root cause:
  → Identify WHICH design elements need to change (A, B, C, D above)
  → Consider whether changes are coupled (changing the comparator may require changing
     the endpoint; changing the treatment paradigm may require changing the population)

Estimate feasibility based on formulation:
  - Simple oral/intranasal: 1-3 months, LOW burden, 1.2x cost
  - Injectable/IV: 3-6 months, MEDIUM burden, 1.5x cost
  - Biologic/antibody: 9-12 months, HIGH burden, 3x cost
  - Gene therapy: 18-24 months, VERY HIGH burden, 5x cost

Provide quantified expected benefit based on literature/mechanism.
</task>

<output_format>
<mechanism_efficacy_alignment>
<analysis>
[3-4 sentences on whether existing criteria + dosage + endpoint MAXIMIZE efficacy]
[MUST address power_assessment conclusion first]
</analysis>

<missing_enrichment>
<enrichment priority="CRITICAL | HIGH | MEDIUM | EXPLORATORY">
<criterion>[Specific inclusion criterion that should exist - domain-appropriate]</criterion>
<expected_benefit>[Quantified benefit with mechanism reasoning]</expected_benefit>
<prevalence>[% of population with marker/phenotype]</prevalence>
<rationale>[Why needed - reference power_assessment]</rationale>
<feasibility>[Time: X-Ymo; Burden: LOW|MED|HIGH; Cost: Zx - based on formulation]</feasibility>
</enrichment>
<!-- Repeat for each domain-appropriate enrichment -->
</missing_enrichment>

<dosage_gap>
[If dosage is SUBOPTIMAL AND power_assessment != "POWER": describe optimization]
[If power_assessment == "POWER": "Dosage secondary to power issue - defer to Phase 2b"]
[Otherwise: "N/A" or "Dosage appropriate"]
</dosage_gap>

<endpoint_gap>
[If outcome is TOO_AMBITIOUS/INSUFFICIENTLY_POWERED: describe adjustment]
[Otherwise: "N/A" or "Endpoint appropriate"]
</endpoint_gap>
</mechanism_efficacy_alignment>
</output_format>"""

        response = self.llm.chat(prompt)

        # Parse mechanism analysis
        analysis_match = re.search(r'<analysis>(.*?)</analysis>', response, re.DOTALL)
        if analysis_match:
            mechanism_analysis = analysis_match.group(1).strip()
        else:
            mechanism_analysis = response.strip()[:500]

        # Parse missing enrichment
        missing_enrichment = []
        enrichment_matches = re.findall(r'<enrichment priority="(.*?)">(.*?)</enrichment>', response, re.DOTALL)
        for priority, enrichment_content in enrichment_matches:
            criterion_match = re.search(r'<criterion>(.*?)</criterion>', enrichment_content, re.DOTALL)
            benefit_match = re.search(r'<expected_benefit>(.*?)</expected_benefit>', enrichment_content, re.DOTALL)
            prevalence_match = re.search(r'<prevalence>(.*?)</prevalence>', enrichment_content, re.DOTALL)
            rationale_match = re.search(r'<rationale>(.*?)</rationale>', enrichment_content, re.DOTALL)
            feasibility_match = re.search(r'<feasibility>(.*?)</feasibility>', enrichment_content, re.DOTALL)

            if criterion_match:
                missing_enrichment.append({
                    'priority': priority,
                    'criterion': criterion_match.group(1).strip(),
                    'expected_benefit': benefit_match.group(1).strip() if benefit_match else 'N/A',
                    'prevalence': prevalence_match.group(1).strip() if prevalence_match else 'Unknown',
                    'rationale': rationale_match.group(1).strip() if rationale_match else '',
                    'feasibility': feasibility_match.group(1).strip() if feasibility_match else 'Unknown'
                })

        # Parse dosage gap
        dosage_gap_match = re.search(r'<dosage_gap>(.*?)</dosage_gap>', response, re.DOTALL)
        if dosage_gap_match:
            dosage_gap_text = dosage_gap_match.group(1).strip()
            dosage_gap = dosage_gap_text if dosage_gap_text.lower() not in ['n/a', 'dosage appropriate'] else None
        else:
            dosage_gap = None

        # Parse endpoint gap
        endpoint_gap_match = re.search(r'<endpoint_gap>(.*?)</endpoint_gap>', response, re.DOTALL)
        if endpoint_gap_match:
            endpoint_gap_text = endpoint_gap_match.group(1).strip()
            endpoint_gap = endpoint_gap_text if endpoint_gap_text.lower() not in ['n/a', 'endpoint appropriate'] else None
        else:
            endpoint_gap = None

        return mechanism_analysis, missing_enrichment, dosage_gap, endpoint_gap

    # ========================================================================
    # NEW: DOSAGE TRADE-OFF ANALYSIS (CRITICAL FIX)
    # ========================================================================
    
    def _analyze_dosage_tradeoff_efficacy(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        dosage_assessment: DosageAssessment,
        efficacy_gap_profile: EfficacyGapProfile,
        power_assessment: PowerAssessment,
        dosage_gap: Optional[str]
    ) -> TradeOffAnalysis:
        """
        NEW METHOD: Generate full LLM-based trade-off analysis for DOSAGE (EFFICACY focus).
        
        This ensures dosage gets explicit reasoning visible in the reasoning chain,
        not just auto-add conditional logic.
        """
        
        dosage = trial_data.get('dosage', 'Not specified')
        dosage_text = dosage if len(dosage) <= 1000 else dosage[:1000] + "..."
        
        efficacy_summary = f"{efficacy_gap_profile.endpoint}: {efficacy_gap_profile.observed_result} vs {efficacy_gap_profile.expected_result} (gap: {efficacy_gap_profile.efficacy_gap}%)"
        power_summary = f"Power: {power_assessment.power_confidence}, Root Cause: {power_assessment.primary_root_cause}"
        
        prompt = f"""Analyze DOSAGE trade-offs for EFFICACY failure (not safety).

<current_dosage>{dosage_text}</current_dosage>

<dosage_assessment>
Classification: {dosage_assessment.classification}
Reasoning: {dosage_assessment.reasoning}
Suggested: {dosage_assessment.suggested_modification}
</dosage_assessment>

<context>
Mechanism: {trial_context.mechanism_of_action}
Efficacy Gap: {efficacy_summary}
Power Assessment: {power_summary}
Dosage Gap: {dosage_gap if dosage_gap else "None identified"}
</context>

<task>
For EFFICACY failures, analyze the FULL REGIMEN from efficacy lens (not just dose magnitude):

The "dosage" field encodes the complete treatment regimen: dose magnitude, route, frequency,
schedule, and treatment paradigm. All of these are modifiable and may contribute to efficacy failure.

1. RECOMMENDATION:
   - If SUBOPTIMAL on ANY dimension (dose level, route, frequency, treatment paradigm) AND
     power is not the sole root cause → MODIFY
   - If SUBOPTIMAL but power IS the sole root cause → KEEP (defer to Phase 2b)
   - If APPROPRIATE across all dimensions → KEEP

   Consider these modification dimensions independently:
   a) Dose magnitude (increase/decrease within therapeutic window)
   b) Route of administration (switch to route with better bioavailability or adherence)
   c) Dosing frequency/schedule (more frequent, loading dose, extended duration)
   d) Treatment paradigm (change relationship to background/concomitant therapies)
   e) Dose range across arms (shift range upward/downward, widen)

2. IMPACTS (use symbols: --, -, 0, +, ++):
   - EFFICACY_SIGNAL: Will regimen change improve response?
   - ENROLLMENT: Effect on pool size
   - SAFETY: Patient risk
   - MECHANISM_ALIGNMENT: Does modification align with PK/PD?

3. CONFIDENCE:
   - High (0.80-0.90) if clear PK/PD data supports change
   - Medium (0.65-0.79) if moderate evidence
   - Low (<0.65) if speculative

4. REASONING (2-3 sentences):
   - Why MODIFY or KEEP? Which dimension(s) of the regimen need change?
   - Expected efficacy benefit (quantify if possible)
   - Include feasibility: "FEASIBILITY: Time: X-Ymo; Burden: LOW|MED|HIGH; Cost: Zx"
</task>

<output_format>
<dosage_tradeoff>
<recommendation>MODIFY | KEEP</recommendation>
<efficacy_signal>++ | + | 0 | - | --</efficacy_signal>
<enrollment>++ | + | 0 | - | --</enrollment>
<safety>++ | + | 0 | - | --</safety>
<mechanism_alignment>ESSENTIAL | ALIGNED | NEUTRAL | MISALIGNED</mechanism_alignment>
<confidence>0.XX</confidence>
<reasoning>[2-3 sentences with efficacy focus and FEASIBILITY encoding]</reasoning>
</dosage_tradeoff>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse response
        try:
            recommendation = re.search(r'<recommendation>(.*?)</recommendation>', response).group(1).strip()
            efficacy_signal = re.search(r'<efficacy_signal>(.*?)</efficacy_signal>', response).group(1).strip()
            enrollment = re.search(r'<enrollment>(.*?)</enrollment>', response).group(1).strip()
            safety = re.search(r'<safety>(.*?)</safety>', response).group(1).strip()
            mechanism = re.search(r'<mechanism_alignment>(.*?)</mechanism_alignment>', response).group(1).strip()
            confidence_str = re.search(r'<confidence>(.*?)</confidence>', response).group(1).strip()
            reasoning = re.search(r'<reasoning>(.*?)</reasoning>', response, re.DOTALL).group(1).strip()
            
            confidence = float(confidence_str)
            
        except Exception as e:
            print(f"  [WARNING] Failed to parse dosage tradeoff: {e}")
            # Fallback
            recommendation = "MODIFY" if dosage_assessment.classification == "SUBOPTIMAL" else "KEEP"
            efficacy_signal = "++" if dosage_assessment.classification == "SUBOPTIMAL" else "0"
            enrollment = "0"
            safety = "-" if dosage_assessment.classification == "SUBOPTIMAL" else "0"
            mechanism = "ALIGNED"
            confidence = 0.70
            reasoning = f"Dosage {dosage_assessment.classification}. {dosage_assessment.reasoning} FEASIBILITY: Time: 1-3mo; Burden: LOW; Cost: 1.2x"
        
        return TradeOffAnalysis(
            aspect_name="dosage",
            aspect_index=None,  # STRING aspect
            enrollment_impact=enrollment,
            efficacy_signal_impact=efficacy_signal,
            safety_risk_impact=safety,
            mechanism_alignment=mechanism,
            net_recommendation=recommendation,
            confidence=confidence,
            reasoning=reasoning
        )
    
    # ========================================================================
    # NEW: OUTCOME TRADE-OFF ANALYSIS (CRITICAL FIX)
    # ========================================================================
    
    def _analyze_outcome_tradeoff_efficacy(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        outcome_assessment: OutcomeAssessment,
        efficacy_gap_profile: EfficacyGapProfile,
        power_assessment: PowerAssessment,
        endpoint_gap: Optional[str]
    ) -> TradeOffAnalysis:
        """
        NEW METHOD: Generate full LLM-based trade-off analysis for OUTCOME (EFFICACY focus).
        
        This ensures outcome gets explicit reasoning visible in the reasoning chain,
        not just auto-add conditional logic.
        """
        
        target_outcome = trial_data.get('target_primary_outcome', 'Not specified')
        outcome_text = target_outcome if len(target_outcome) <= 1000 else target_outcome[:1000] + "..."
        
        efficacy_summary = f"{efficacy_gap_profile.endpoint}: {efficacy_gap_profile.observed_result} vs {efficacy_gap_profile.expected_result} (gap: {efficacy_gap_profile.efficacy_gap}%)"
        power_summary = f"Power: {power_assessment.power_confidence}, Root Cause: {power_assessment.primary_root_cause}"
        
        prompt = f"""Analyze TARGET PRIMARY OUTCOME trade-offs for EFFICACY failure.

<current_outcome>{outcome_text}</current_outcome>

<outcome_assessment>
Classification: {outcome_assessment.classification}
Reasoning: {outcome_assessment.reasoning}
Suggested: {outcome_assessment.suggested_modification}
</outcome_assessment>

<context>
Mechanism: {trial_context.mechanism_of_action}
Efficacy Gap: {efficacy_summary}
Power Assessment: {power_summary}
Endpoint Gap: {endpoint_gap if endpoint_gap else "None identified"}
</context>

<task>
For EFFICACY failures, analyze the endpoint PARADIGM from feasibility lens:

The endpoint is not just "what is measured" — it includes the measurement approach,
success criteria, comparator reference, multiplicity structure, and timepoint. All of these
are modifiable and may contribute to efficacy failure.

1. RECOMMENDATION:
   - If TOO_AMBITIOUS or INSUFFICIENTLY_POWERED → MODIFY (make more feasible)
   - If APPROPRIATE → KEEP

   Consider these endpoint dimensions:
   a) What is measured (the specific clinical outcome or biomarker)
   b) Success criteria (what threshold defines success, and against what reference)
   c) Multiplicity (if there are multiple co-primary endpoints, whether consolidating
      to fewer primaries with others as key secondaries would improve success probability)
   d) Timepoint (when the outcome is assessed — too early or too late for the drug's mechanism?)
   e) Comparator reference (is success defined against a concurrent arm, external benchmark,
      or fixed threshold? Would changing the reference improve feasibility?)

2. IMPACTS (use symbols: --, -, 0, +, ++):
   - EFFICACY_SIGNAL: Will endpoint change improve detection?
   - ENROLLMENT: Effect on pool size
   - SAFETY: Patient risk from measurement
   - MECHANISM_ALIGNMENT: Does endpoint measure relevant biology?

3. CONFIDENCE:
   - High (0.75-0.85) if clear feasibility issue
   - Medium (0.60-0.74) if moderate concern
   - Low (<0.60) if unclear

4. REASONING (2-3 sentences):
   - Why MODIFY or KEEP? Which dimension(s) of the endpoint paradigm need change?
   - What makes the modified endpoint more achievable?
   - If the trial had multiple co-primary endpoints and the failure reason indicates one
     dimension failed, explicitly address whether endpoint consolidation would help.
   - Include feasibility: "FEASIBILITY: Time: X-Ymo; Burden: LOW|MED|HIGH; Cost: Zx"
</task>

<output_format>
<outcome_tradeoff>
<recommendation>MODIFY | KEEP</recommendation>
<efficacy_signal>++ | + | 0 | - | --</efficacy_signal>
<enrollment>++ | + | 0 | - | --</enrollment>
<safety>++ | + | 0 | - | --</safety>
<mechanism_alignment>ESSENTIAL | ALIGNED | NEUTRAL | MISALIGNED</mechanism_alignment>
<confidence>0.XX</confidence>
<reasoning>[2-3 sentences with feasibility focus and FEASIBILITY encoding]</reasoning>
</outcome_tradeoff>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse response
        try:
            recommendation = re.search(r'<recommendation>(.*?)</recommendation>', response).group(1).strip()
            efficacy_signal = re.search(r'<efficacy_signal>(.*?)</efficacy_signal>', response).group(1).strip()
            enrollment = re.search(r'<enrollment>(.*?)</enrollment>', response).group(1).strip()
            safety = re.search(r'<safety>(.*?)</safety>', response).group(1).strip()
            mechanism = re.search(r'<mechanism_alignment>(.*?)</mechanism_alignment>', response).group(1).strip()
            confidence_str = re.search(r'<confidence>(.*?)</confidence>', response).group(1).strip()
            reasoning = re.search(r'<reasoning>(.*?)</reasoning>', response, re.DOTALL).group(1).strip()
            
            confidence = float(confidence_str)
            
        except Exception as e:
            print(f"  [WARNING] Failed to parse outcome tradeoff: {e}")
            # Fallback
            recommendation = "MODIFY" if outcome_assessment.classification in ["TOO_AMBITIOUS", "INSUFFICIENTLY_POWERED"] else "KEEP"
            efficacy_signal = "+" if outcome_assessment.classification in ["TOO_AMBITIOUS", "INSUFFICIENTLY_POWERED"] else "0"
            enrollment = "0"
            safety = "0"
            mechanism = "ALIGNED"
            confidence = 0.70
            reasoning = f"Endpoint {outcome_assessment.classification}. {outcome_assessment.reasoning} FEASIBILITY: Time: 3-6mo; Burden: MEDIUM; Cost: 1.5x"
        
        return TradeOffAnalysis(
            aspect_name="target_primary_outcome",
            aspect_index=None,  # STRING aspect
            enrollment_impact=enrollment,
            efficacy_signal_impact=efficacy_signal,
            safety_risk_impact=safety,
            mechanism_alignment=mechanism,
            net_recommendation=recommendation,
            confidence=confidence,
            reasoning=reasoning
        )

# ========================================================================
# STEP 3 CONTINUES IN PART 3 DUE TO LENGTH
# ========================================================================

# ========================================================================
    # STEP 3: TRADE-OFF ANALYSIS (CRITICAL FIX - DOSAGE/OUTCOME EXPLICIT)
    # ========================================================================
    
    def _analyze_tradeoffs_efficacy(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        classification: List[CriterionClassification],
        efficacy_gap_profile: EfficacyGapProfile,
        dosage_assessment: DosageAssessment,
        outcome_assessment: OutcomeAssessment,
        power_assessment: PowerAssessment,
        mechanism_analysis: str,
        missing_enrichment: List[Dict],
        dosage_gap: Optional[str],
        endpoint_gap: Optional[str],
        global_pool=None,
    ) -> List[TradeOffAnalysis]:
        """
        STEP 3: Trade-off analysis with CRITICAL FIX.
        
        FIX: Dosage and outcome now get EXPLICIT LLM analysis (not just auto-add).
        This ensures they appear in reasoning chain with full reasoning.
        """
        
        failure_reason = trial_data.get('failure_reason', '')
        
        tradeoffs = []
        
        # =====================================================================
        # CRITICAL FIX: Analyze DOSAGE FIRST (explicit LLM analysis)
        # =====================================================================
        print(f"\n  [NEW] Analyzing DOSAGE trade-off explicitly...")
        dosage_tradeoff = self._analyze_dosage_tradeoff_efficacy(
            trial_data, trial_context, dosage_assessment,
            efficacy_gap_profile, power_assessment, dosage_gap
        )
        tradeoffs.append(dosage_tradeoff)
        print(f"  [{dosage_tradeoff.net_recommendation}] dosage (conf={dosage_tradeoff.confidence:.2f}): {dosage_tradeoff.reasoning[:60]}...")
        
        # =====================================================================
        # CRITICAL FIX: Analyze OUTCOME SECOND (explicit LLM analysis)
        # =====================================================================
        print(f"\n  [NEW] Analyzing OUTCOME trade-off explicitly...")
        outcome_tradeoff = self._analyze_outcome_tradeoff_efficacy(
            trial_data, trial_context, outcome_assessment,
            efficacy_gap_profile, power_assessment, endpoint_gap
        )
        tradeoffs.append(outcome_tradeoff)
        print(f"  [{outcome_tradeoff.net_recommendation}] target_primary_outcome (conf={outcome_tradeoff.confidence:.2f}): {outcome_tradeoff.reasoning[:60]}...")
        
        # =====================================================================
        # THEN: Process eligibility criteria (as before)
        # =====================================================================
        print(f"\n  [THEN] Processing {len(classification)} eligibility criteria...")
        for c in classification:
            tradeoff = self._apply_efficacy_decision_rules(
                c, trial_context, failure_reason, efficacy_gap_profile, power_assessment,
                global_pool=global_pool,
            )
            tradeoffs.append(tradeoff)
        
        # =====================================================================
        # FINALLY: AUTO-ADD missing biomarker enrichment
        # =====================================================================
        if missing_enrichment and efficacy_gap_profile.efficacy_gap > 15:
            print(f"\n  [AUTO-ADD] Injecting {len(missing_enrichment)} missing biomarker enrichments from Step 2")
            
            for enrichment in missing_enrichment:
                priority = enrichment.get('priority', 'MEDIUM')
                
                # Map priority to confidence based on power assessment
                if power_assessment.primary_root_cause == "POWER":
                    confidence_map = {
                        'CRITICAL': 0.70,
                        'HIGH': 0.65,
                        'MEDIUM': 0.60,
                        'EXPLORATORY': 0.55
                    }
                elif power_assessment.primary_root_cause == "DESIGN":
                    confidence_map = {
                        'CRITICAL': 0.92,
                        'HIGH': 0.85,
                        'MEDIUM': 0.75,
                        'EXPLORATORY': 0.65
                    }
                else:  # BOTH or UNCLEAR
                    confidence_map = {
                        'CRITICAL': 0.80,
                        'HIGH': 0.75,
                        'MEDIUM': 0.68,
                        'EXPLORATORY': 0.60
                    }
                
                confidence = confidence_map.get(priority, 0.70)
                
                # Encode feasibility in structured format
                feasibility_str = enrichment.get('feasibility', 'Unknown')
                reasoning_with_feasibility = f"[{priority}] BIOMARKER ENRICHMENT. {enrichment['criterion']}. Expected benefit: {enrichment['expected_benefit']}. Prevalence: {enrichment['prevalence']}. {enrichment['rationale']} FEASIBILITY: {feasibility_str}"
                
                enrichment_tradeoff = TradeOffAnalysis(
                    aspect_name="eligibility/inclusion_criteria",
                    aspect_index=None,  # ADD action
                    enrollment_impact="--" if priority in ['CRITICAL', 'HIGH'] else "-",
                    efficacy_signal_impact="++",
                    safety_risk_impact="0",
                    mechanism_alignment="ESSENTIAL" if priority == 'CRITICAL' else "ALIGNED",
                    net_recommendation="ADD",
                    confidence=confidence,
                    reasoning=reasoning_with_feasibility
                )
                
                tradeoffs.append(enrichment_tradeoff)
                print(f"  [ADD] eligibility/inclusion_criteria[NEW]: {enrichment['criterion'][:60]}...")
        
        print(f"\n  [SUMMARY] Total trade-offs: {len(tradeoffs)} (dosage + outcome + {len(classification)} criteria + {len(missing_enrichment)} enrichments)")
        
        return tradeoffs
    
    def _apply_efficacy_decision_rules(
        self,
        classification: CriterionClassification,
        trial_context: TrialContext,
        failure_reason: str,
        efficacy_gap_profile: EfficacyGapProfile,
        power_assessment: PowerAssessment,
        global_pool=None,
    ) -> TradeOffAnalysis:
        """Apply efficacy-first decision tree (with power awareness)."""

        primary_cat = classification.primary_category
        ec_score = classification.enrichment_criterion_score
        pb_score = classification.participation_barrier_score

        # EFFICACY RULE 1: Keep strong enrichment criteria
        if primary_cat == "ENRICHMENT_CRITERION" and ec_score >= 0.8:
            net_recommendation = "KEEP"
            confidence = 0.95

        # EFFICACY RULE 2: Delete participation barriers
        elif primary_cat == "PARTICIPATION_BARRIER" and pb_score >= 0.7:
            net_recommendation = "DELETE"
            confidence = 0.80

        # EFFICACY RULE 3: Modify overly restrictive selection criteria
        elif primary_cat == "SELECTION_CRITERION" and self._is_overly_restrictive(classification.criterion_text):
            net_recommendation = "MODIFY"
            confidence = 0.75

        # EFFICACY RULE 4: Keep safety exclusions
        elif primary_cat == "SAFETY_EXCLUSION":
            net_recommendation = "KEEP"
            confidence = 0.70

        # Default
        else:
            net_recommendation = "KEEP"
            confidence = 0.60

        # ================================================================
        # POOL ROI CALIBRATION (soft, keyword-gated). Only runs in full mode.
        # Mirrors the enrollment task's _apply_decision_rules pool block.
        # Channels the pool's most actionable knowledge --
        #   "category C on aspect_type T with action MODIFY has historical ROI X"
        # -- into Step 3 (not Step 5 narrative). Safety rails:
        #   1. global_pool is not None and has patterns (no-op for wo_mem)
        #   2. has_signal: some Step-1 score >= 0.3 (skip all-zero default KEEPs
        #      like "healthy subject")
        #   3. keyword-match criterion text to a pool category
        #   4. matching pool pattern must have sample_count>=5 and eff>0.008
        #
        # EFFICACY-SPECIFIC PATCH (alpha): clinical-soundness guard.
        # Skip promotion when confidence >= 0.90. This protects Rule 1
        # (ENRICHMENT_CRITERION + ec>=0.8 -> KEEP 0.95) from being promoted to
        # MODIFY, because modifying a strong biomarker/responder criterion
        # would DILUTE the efficacy signal -- opposite of the trial goal.
        # Rule 4 SAFETY_EXCLUSION KEEP (0.70) and default KEEP (0.60) remain
        # eligible (Validator downstream still guards against unsafe
        # modifications; default KEEPs are where exploration lift lives).
        #
        # Effect when all guards pass:
        #   - KEEP -> MODIFY, conf = max(conf, 0.65)
        #   - confidence += min(0.15, (eff-0.008)*10), final capped at 0.95
        #   - flag `_pool_calibrated_flag = True` attached to the returned
        #     TradeOffAnalysis so Step-6 selection can expand slots for it.
        # Pool-cal NEVER converts DELETE to KEEP/MODIFY -- Rule 2 is untouchable.
        # ================================================================
        pool_calibrated_flag = False
        if global_pool is not None and getattr(global_pool, "patterns", None):
            has_signal = (classification.participation_barrier_score >= 0.3
                          or classification.safety_exclusion_score >= 0.3
                          or classification.selection_criterion_score >= 0.3
                          or classification.enrichment_criterion_score >= 0.3)
            # Patch alpha: strong-KEEP guard -- do not override explicit
            # high-evidence rule-derived decisions.
            if (has_signal
                    and net_recommendation in ("KEEP", "MODIFY")
                    and confidence < 0.90):
                guessed_cat = _guess_aspect_category(classification.criterion_text)
                if guessed_cat:
                    aspect_type = "inclusion_criteria" if "inclusion" in classification.aspect_name else "exclusion_criteria"
                    pool_key = f"{guessed_cat}_{aspect_type}_MODIFY"
                    pool_pat = global_pool.patterns.get(pool_key)
                    if pool_pat is not None and pool_pat.sample_count >= 5:
                        pool_eff = pool_pat.success_rate * pool_pat.avg_reward
                        if pool_eff > 0.008:
                            old_rec = net_recommendation
                            old_conf = confidence
                            if net_recommendation == "KEEP":
                                net_recommendation = "MODIFY"
                                confidence = max(confidence, 0.65)
                            bonus = min(0.15, (pool_eff - 0.008) * 10.0)
                            confidence = min(0.95, confidence + bonus)
                            pool_calibrated_flag = True
                            print(f"    [POOL-CAL] {classification.aspect_name}[{classification.aspect_index}] "
                                  f"guess={guessed_cat} eff={pool_eff:.4f} "
                                  f"({old_rec} {old_conf:.2f}) -> ({net_recommendation} {confidence:.2f})")

        # LLM: Get impacts and reasoning
        impacts_reasoning = self._get_impacts_and_reasoning_efficacy(
            classification, net_recommendation, trial_context, failure_reason,
            efficacy_gap_profile, power_assessment
        )

        tradeoff = TradeOffAnalysis(
            aspect_name=classification.aspect_name,
            aspect_index=classification.aspect_index,
            enrollment_impact=impacts_reasoning['enrollment'],
            efficacy_signal_impact=impacts_reasoning['efficacy'],
            safety_risk_impact=impacts_reasoning['safety'],
            mechanism_alignment=impacts_reasoning['mechanism'],
            net_recommendation=net_recommendation,
            confidence=confidence,
            reasoning=impacts_reasoning['reasoning']
        )
        # Attach pool-calibration flag as dynamic attribute (not a dataclass
        # field) so serialization/deserialization is unchanged for wo_mem.
        tradeoff._pool_calibrated_flag = pool_calibrated_flag
        return tradeoff
    
    def _is_overly_restrictive(self, criterion_text: str) -> bool:
        """Check if criterion is unnecessarily restrictive."""
        restrictive_terms = [
            "must have completed",
            "requires prior",
            "only if",
            "mandatory",
            "within 7 days",
            "within 14 days"
        ]
        criterion_lower = criterion_text.lower()
        return any(term in criterion_lower for term in restrictive_terms)
    
    def _get_impacts_and_reasoning_efficacy(
        self,
        classification: CriterionClassification,
        recommendation: str,
        trial_context: TrialContext,
        failure_reason: str,
        efficacy_gap_profile: EfficacyGapProfile,
        power_assessment: PowerAssessment
    ) -> Dict:
        """LLM provides impacts and reasoning (with feasibility encoding)."""
        
        efficacy_summary = f"{efficacy_gap_profile.endpoint}: {efficacy_gap_profile.observed_result} vs {efficacy_gap_profile.expected_result} (gap: {efficacy_gap_profile.efficacy_gap}%)"
        power_summary = f"Power: {power_assessment.power_confidence}, Root Cause: {power_assessment.primary_root_cause}"
        
        prompt = f"""Assess impact of {recommendation} action on this criterion (EFFICACY FOCUS + POWER CONTEXT).

Criterion: [{classification.primary_category}] {classification.criterion_text[:100]}
Context: {trial_context.mechanism_of_action}, {failure_reason}
Efficacy Gap: {efficacy_summary}
Power Assessment: {power_summary}

If {recommendation}:
1. EFFICACY SIGNAL: [--,-,0,+,++] Will this improve treatment effect detection?
2. Enrollment impact: [--,-,0,+,++] Pool size change
   - Consider BOTH directions: modifying a criterion can BROADEN the pool (include more patients,
     potentially including treatment-naive or less refractory patients with larger expected effect)
     OR NARROW it (enrich for likely responders). State which direction and why.
3. Safety risk: [--,-,0,+,++] Patient risk change
4. Mechanism alignment: [ESSENTIAL, ALIGNED, NEUTRAL, MISALIGNED]
5. Reasoning: Why {recommendation}? Focus on efficacy impact. (2 sentences, quantify if possible)
   - If this eligibility change is coupled with other design changes (e.g., broadening the
     population may be most effective when combined with endpoint or regimen changes), note this.
   CRITICAL: Include feasibility estimate in format: "FEASIBILITY: Time: X-Ymo; Burden: LOW|MED|HIGH; Cost: Zx"

<output_format>
<impacts>
<efficacy>++</efficacy>
<enrollment>-</enrollment>
<safety>0</safety>
<mechanism>ALIGNED</mechanism>
<reasoning>[2 sentences focusing on efficacy impact, with FEASIBILITY encoding]</reasoning>
</impacts>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse impacts
        try:
            efficacy = re.search(r'<efficacy>(.*?)</efficacy>', response).group(1).strip()
            enrollment = re.search(r'<enrollment>(.*?)</enrollment>', response).group(1).strip()
            safety = re.search(r'<safety>(.*?)</safety>', response).group(1).strip()
            mechanism = re.search(r'<mechanism>(.*?)</mechanism>', response).group(1).strip()
            reasoning = re.search(r'<reasoning>(.*?)</reasoning>', response, re.DOTALL).group(1).strip()
            
            return {
                'efficacy': efficacy,
                'enrollment': enrollment,
                'safety': safety,
                'mechanism': mechanism,
                'reasoning': reasoning
            }
        except:
            # Fallback
            return {
                'efficacy': '0',
                'enrollment': '0',
                'safety': '0',
                'mechanism': 'NEUTRAL',
                'reasoning': f'Decision rule applied: {recommendation}. FEASIBILITY: Time: 3-6mo; Burden: MEDIUM; Cost: 1.5x'
            }
    
    # ========================================================================
    # STEP 4: PRIORITIZATION (same as before)
    # ========================================================================
    
    def _prioritize_actions_simplicity_first(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        efficacy_gap_profile: EfficacyGapProfile,
        power_assessment: PowerAssessment,
        tradeoff_analysis: List[TradeOffAnalysis],
        prev_rules: Optional[Dict]
    ) -> str:
        """STEP 4: SIMPLICITY-FIRST prioritization with tiered recommendations and prev_rules injection."""
        
        failure_reason = trial_data.get('failure_reason', '')
        
        # Build tradeoff summary
        tradeoff_summary = []
        for t in tradeoff_analysis:
            idx_str = str(t.aspect_index) if t.aspect_index is not None else "ADD/SCALAR"
            tradeoff_summary.append(
                f"[{t.net_recommendation}] {t.aspect_name}[{idx_str}] (conf={t.confidence:.2f})\n"
                f"  EFFICACY: {t.efficacy_signal_impact} | Enrollment: {t.enrollment_impact} | Safety: {t.safety_risk_impact} | Mechanism: {t.mechanism_alignment}\n"
                f"  Reasoning: {t.reasoning}"
            )
        
        tradeoff_section = "\n\n".join(tradeoff_summary)
        
        # Build efficacy gap summary
        efficacy_summary = f"""EFFICACY GAP: {efficacy_gap_profile.endpoint} - Observed {efficacy_gap_profile.observed_result} vs Expected {efficacy_gap_profile.expected_result} (Gap: {efficacy_gap_profile.efficacy_gap}%)
MECHANISM: {efficacy_gap_profile.mechanism}
MISSING ENRICHMENT: {efficacy_gap_profile.missing_enrichment_hint}
PRIOR THERAPY: {efficacy_gap_profile.prior_therapy}"""
        
        # Build power assessment summary
        power_summary = f"""POWER ASSESSMENT:
Enrollment: {power_assessment.enrollment}
Underpowered: {power_assessment.is_underpowered} ({power_assessment.power_confidence})
Required Sample Size: {power_assessment.required_sample_size} ({power_assessment.power_multiplier:.1f}x current)
PRIMARY ROOT CAUSE: {power_assessment.primary_root_cause}
Reasoning: {power_assessment.reasoning}"""
        
        # Build iteration context (inject prev_rules if available)
        iteration_context = ""
        if prev_rules and "action_patterns" in prev_rules:
            action_patterns = prev_rules.get("action_patterns", {})
            global_insight = prev_rules.get("global_insight", "")
            
            delete_rec = action_patterns.get("DELETE", {}).get("recommendation", "").strip()
            modify_rec = action_patterns.get("MODIFY", {}).get("recommendation", "").strip()
            add_rec = action_patterns.get("ADD", {}).get("recommendation", "").strip()
            global_insight = global_insight.strip()
            
            action_lines = []
            if delete_rec:
                action_lines.append(f"DELETE: {delete_rec}")
            if modify_rec:
                action_lines.append(f"MODIFY: {modify_rec}")
            if add_rec:
                action_lines.append(f"ADD: {add_rec}")
            
            if action_lines or global_insight:
                action_patterns_section = "\n".join(action_lines) if action_lines else "No specific action recommendations available."
                
                iteration_context = f"""
<previous_iteration_learnings iteration="{prev_rules.get('iteration', 1)}">
<action_patterns>
{action_patterns_section}
</action_patterns>
<global_insight>{global_insight if global_insight else "No global insights available."}</global_insight>

Apply these learnings when prioritizing actions below.
</previous_iteration_learnings>

"""
                print(f"  [ITERATION] Injected learnings from iteration {prev_rules.get('iteration', 1)}")
        
        prompt = f"""Prioritize actions for EFFICACY failure using SIMPLICITY-FIRST approach. Max {self.max_aspects} modifications.

Context: {failure_reason}, {trial_context.mechanism_of_action}

<efficacy_gap_context>
{efficacy_summary}
</efficacy_gap_context>

<power_assessment>
{power_summary}
</power_assessment>

{iteration_context}Recommendations:
{tradeoff_section}

<simplicity_first_decision_tree>
CRITICAL DECISION TREE (FOLLOW THIS ORDER):

STEP 1: Check power assessment
IF power_assessment.primary_root_cause == "POWER":
  → PRIMARY (High Confidence, 90%+): Increase sample size by {power_assessment.power_multiplier:.1f}x
  → SECONDARY (Medium Confidence, 70-80%): Add EXPLORATORY biomarker collection (don't select)
  → TERTIARY (Low Confidence, 50-70%): Defer dose/endpoint changes to Phase 2b
  → RECOMMENDATION: "Phase 2b with {power_assessment.required_sample_size} subjects before enrichment"

STEP 2: If power_assessment.primary_root_cause == "DESIGN":
  → This is the MOST COMMON root cause for efficacy failures.
  → Identify which design elements need to change. Consider ALL of:
     a) Comparator architecture (what the drug is measured against)
     b) Treatment paradigm/regimen structure (how the drug is given in context of other therapies,
        including route of administration, dosing schedule, and relationship to background therapy)
     c) Endpoint paradigm (what is measured, success criteria, multiplicity, comparator reference)
     d) Population selection (enrichment for likely responders OR broadening to capture larger effect)
  → CRITICAL: Design failures often require COUPLED changes across multiple dimensions.
     When you modify one element, check whether other elements need to change in concert.
     For example: changing the comparator may require changing the endpoint definition;
     changing the treatment paradigm may require changing the population; changing the
     population may require adjusting the expected effect size and therefore the endpoint.
  → PRIMARY: The design change(s) most directly addressing the failure mechanism
  → SECONDARY: Supporting changes that complement the primary fix
  → TERTIARY: Changes to defer to later phases

STEP 3: If power_assessment.primary_root_cause == "BOTH":
  → PRIMARY: Address design issues first (they are more impactful than sample size alone)
  → SECONDARY: Increase sample size modestly (1.2-1.5x) to complement design changes
  → TERTIARY: Full enrichment strategy
  → RECOMMENDATION: "Redesigned trial with modest power increase"

STEP 4: If power_assessment.primary_root_cause == "UNCLEAR":
  → PRIMARY: Try simplest fix first (power or single design change)
  → SECONDARY: Comprehensive modifications if first fails
  → RECOMMENDATION: "Staged approach: Phase 2b → Phase 3 with learnings"

TIER DEFINITIONS:
- PRIMARY: Fast (1-6 months), low cost (1-1.5x), high confidence (≥0.85)
- SECONDARY: Moderate (6-12 months), moderate cost (1.5-2.5x), medium confidence (0.65-0.84)
- TERTIARY: Slow (12+ months), high cost (2.5x+), lower confidence (<0.65)
</simplicity_first_decision_tree>

<feasibility_scoring>
For each recommendation, consider:
- Time to implementation (from FEASIBILITY in reasoning)
- Regulatory burden (biomarker validation > dose change > sample size)
- Cost multiplier (enrichment > dose optimization > power increase)

Prefer fast, cheap, simple solutions UNLESS efficacy gain is massive (>50% improvement).
</feasibility_scoring>

Write 6-8 sentences:
1. What does power assessment say? (PRIMARY, SECONDARY, TERTIARY recommendations)
2. Should we try power first or go straight to design modifications?
3. What is the SIMPLEST solution that could work? (Occam's Razor)
4. Which modifications are PRIMARY tier (do now)?
5. Which are SECONDARY tier (consider)?
6. Which are TERTIARY tier (future Phase 3)?
7. Expected benefit with TIMELINE (e.g., "ORR: 20% → 35% in 6 months" vs "ORR: 20% → 50% in 18 months")
8. Confidence level? (HIGH for power/simple, MEDIUM for moderate, LOW for complex)

<output_format>
<prioritization>
[6-8 sentences with TIERED recommendations (PRIMARY/SECONDARY/TERTIARY), timeline, and confidence]
</prioritization>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse response
        match = re.search(r'<prioritization>(.*?)</prioritization>', response, re.DOTALL)
        if match:
            prioritization = match.group(1).strip()
        else:
            prioritization = response.strip()
        
        return prioritization
    
    # ========================================================================
    # STEP 5: SYNTHESIZE (same as before)
    # ========================================================================
    
    def _synthesize_analysis_tiered(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        efficacy_gap_profile: EfficacyGapProfile,
        power_assessment: PowerAssessment,
        tradeoff_analysis: List[TradeOffAnalysis],
        prioritization: str,
        global_pool=None,
        iteration: int = 1
    ) -> str:
        """STEP 5: Synthesize with tiered recommendations and GLOBAL POOL WARM-START (iteration 1 only)."""
        
        failure_reason = trial_data.get('failure_reason', '')
        
        # Count recommendations
        delete_count = sum(1 for t in tradeoff_analysis if t.net_recommendation == "DELETE")
        modify_count = sum(1 for t in tradeoff_analysis if t.net_recommendation == "MODIFY")
        add_count = sum(1 for t in tradeoff_analysis if t.net_recommendation == "ADD")
        keep_count = sum(1 for t in tradeoff_analysis if t.net_recommendation == "KEEP")
        
        # Check if dosage/endpoint modified
        dosage_modified = any(t.aspect_name == "dosage" and t.net_recommendation == "MODIFY" for t in tradeoff_analysis)
        endpoint_modified = any(t.aspect_name == "target_primary_outcome" and t.net_recommendation == "MODIFY" for t in tradeoff_analysis)
        
        efficacy_summary = f"{efficacy_gap_profile.endpoint}: {efficacy_gap_profile.observed_result} vs {efficacy_gap_profile.expected_result} (gap: {efficacy_gap_profile.efficacy_gap}%)"
        power_summary = f"Power: {power_assessment.power_confidence} ({power_assessment.primary_root_cause}), Required N: {power_assessment.required_sample_size} ({power_assessment.power_multiplier:.1f}x)"
        
        # Warmstart injection removed. Pool knowledge now flows
        # through Step-3 confidence calibration (_apply_efficacy_decision_rules
        # pool-calibration block) and Step-6 memory-guided expansion -- both of
        # which actually influence aspect SELECTION, unlike the previous
        # narrative-only injection here. wo_mem path is unaffected: it never
        # entered this if-branch either (global_pool was None).
        global_context = ""
        
        prompt = f"""Synthesize EFFICACY failure analysis with TIERED recommendations (4-6 sentences).

Failure: {failure_reason}, Mechanism: {trial_context.mechanism_of_action}
Efficacy Gap: {efficacy_summary}
Power Assessment: {power_summary}
Missing Enrichment: {efficacy_gap_profile.missing_enrichment_hint}

Counts: DELETE={delete_count}, MODIFY={modify_count}, ADD={add_count}, KEEP={keep_count}
Dosage Modified: {dosage_modified}, Endpoint Modified: {endpoint_modified}

Priority: {prioritization}

{global_context}<synthesis_structure>
Structure your synthesis in TIERS:

1. ROOT CAUSE DIAGNOSIS (sentence 1):
   - Start with what actually caused the failure: structural design mismatch, inadequate power,
     or both. Name the specific design elements involved.
   - If the termination reason pointed to a specific dimension of failure, reference it.

2. PRIMARY RECOMMENDATION (sentence 2-3):
   - What to do FIRST — the change(s) that most directly address the root cause
   - If design issue: identify which design elements to change (comparator architecture,
     treatment paradigm/regimen, endpoint paradigm, population selection)
   - If multiple design elements must change together (coupled redesign), say so explicitly
   - If power issue: "Increase sample size to {power_assessment.required_sample_size} (Phase 2b)"
   - Include: expected benefit, timeline, confidence

3. SECONDARY CONSIDERATIONS (sentence 4-5):
   - Supporting changes that complement the primary fix
   - Include: trade-offs, alternative approaches
   - Acknowledge uncertainty

4. TERTIARY / FUTURE (sentence 6):
   - What to defer to Phase 3 or later
   - Overall confidence level (HIGH/MEDIUM/LOW)

CRITICAL: Do NOT default to "increase sample size" as the primary recommendation unless
power is genuinely the root cause. Most efficacy failures stem from design mismatches that
no amount of additional enrollment will fix. If the power assessment says DESIGN, the primary
recommendation MUST address the specific design elements that need to change.
</synthesis_structure>

<output_format>
<synthesis>
[4-6 sentences structured as PRIMARY → SECONDARY → TERTIARY with quantification and confidence]
</synthesis>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse response
        match = re.search(r'<synthesis>(.*?)</synthesis>', response, re.DOTALL)
        if match:
            synthesis = match.group(1).strip()
        else:
            synthesis = response.strip()
        
        return synthesis
    
    # ========================================================================
    # STEP 6: SELECT ASPECTS (same as before)
    # ========================================================================
    
    def _select_aspects_with_coverage(
        self,
        tradeoff_analysis: List[TradeOffAnalysis],
        efficacy_gap_profile: EfficacyGapProfile,
        power_assessment: PowerAssessment,
        trial_data: Dict,
        prev_rules: Optional[Dict],
        iteration: int = 1,
    ) -> List[Aspect]:
        """STEP 6: Select aspects with ASPECT COVERAGE FILTERING from prev_rules.

        Pool-on additions (gated on self._has_global_pool):
          * Random KEEP->MODIFY exploration probe (iter>=2) to break Step-1
            cache-driven iter2+ stall by injecting iter-varying novelty.
          * Forced aspect rotation (iter>=2 when cumulative_selected exists)
            that reserves ceil(max_aspects*0.6) slots for never-before-picked
            aspects.
          * Memory-guided expansion of up to EXPLORE_EXTRA_ASPECT_FROM_MEM
            EXTRA slots, reserved exclusively for aspects whose Step-3 flag
            `_pool_calibrated_flag = True`.

        wo_mem (pool-off) path: self._has_global_pool is False, so the
        pool-gated blocks are skipped. The function reduces to the original
        vanilla logic: build ban set, apply -0.3 explored penalty, sort by
        confidence, cap at max_aspects.
        """

        print(f"\n  [SELECT] Selecting top {self.max_aspects} aspects with coverage filtering")

        # Cumulative-selected set across ALL prior iterations (pool-mode only).
        # wo_mem path: prev_rules has no "cumulative_selected" key -> empty set.
        cumulative_selected_keys = set()
        if self._has_global_pool and prev_rules and "cumulative_selected" in prev_rules:
            for ex in prev_rules["cumulative_selected"]:
                cumulative_selected_keys.add((ex["aspect_name"], ex.get("aspect_index")))

        # ============================================================
        # RANDOM KEEP->MODIFY EXPLORATION PROBE (pool mode, iter>=2).
        # With Step-1 classifications cached and
        # deterministic, Step-3 produces an identical actionable set every
        # iter. cumulative_selected after iter1 covers it entirely, so
        # rotation's "novel pool" collapses to 0 and iter2-5 just revisit.
        # Fix: inject iter-varying novelty by deterministically promoting 1-2
        # KEEP tradeoffs (with valid aspect_index) to MODIFY each iter.
        #
        # EFFICACY-SPECIFIC PATCH (beta): clinical-soundness guard.
        # Skip KEEP candidates with confidence >= 0.90. This protects Rule 1
        # strong-enrichment KEEPs from being exploratory-probed; those
        # criteria are important to keep pure. Default KEEPs (0.60) and
        # Rule 4 SAFETY_EXCLUSION KEEPs (0.70) remain eligible.
        # ============================================================
        if self._has_global_pool and iteration >= 2:
            import random as _rand
            rng = _rand.Random(iteration * 37 + 101)
            keep_candidates = [
                t for t in tradeoff_analysis
                if t.net_recommendation == "KEEP"
                and t.aspect_index is not None
                and (t.aspect_name, t.aspect_index) not in cumulative_selected_keys
                and t.confidence < 0.90
            ]
            n_promote = min(2, len(keep_candidates))
            if n_promote > 0:
                to_promote = rng.sample(keep_candidates, n_promote)
                for t in to_promote:
                    old_rec = t.net_recommendation
                    old_conf = t.confidence
                    t.net_recommendation = "MODIFY"
                    # Moderate conf: below pool-calibrated MODIFYs (0.65-0.95)
                    # and below rule-derived MODIFYs (0.70+), but above default
                    # KEEP (0.60), so the promote is real but doesn't steamroll
                    # legitimate picks.
                    t.confidence = 0.55
                    # Overwrite reasoning so downstream Augment LLM doesn't see
                    # the old "keep this criterion because..." rationale.
                    t.reasoning = (
                        f"[Exploration probe, iter{iteration}] Try modifying this "
                        f"criterion (e.g., broaden threshold, adjust timing window) "
                        f"to diversify the efficacy-optimization search."
                    )
                    print(f"  [RAND-PROMOTE] iter{iteration} {t.aspect_name}[{t.aspect_index}] "
                          f"({old_rec} {old_conf:.2f}) -> (MODIFY 0.55)")

        # Get all non-KEEP recommendations (after any random promotes above).
        actionable = [
            t for t in tradeoff_analysis
            if t.net_recommendation != "KEEP"
        ]

        print(f"  [SELECT] Found {len(actionable)} actionable trade-offs (excluding KEEP)")

        # Apply aspect coverage filtering (from prev_rules) -- unchanged from vanilla.
        if prev_rules and "aspect_coverage" in prev_rules:
            explored_aspects = prev_rules["aspect_coverage"].get("explored_aspects", [])
            banned_aspects = prev_rules["aspect_coverage"].get("banned_aspects", [])

            print(f"  [COVERAGE] Explored: {len(explored_aspects)}, Banned: {len(banned_aspects)}")

            # Build ban set
            ban_set = set()
            for banned in banned_aspects:
                aspect_name = banned.get("aspect_name")
                aspect_index = banned.get("aspect_index")
                action_type = banned.get("action_type")
                ban_set.add((aspect_name, aspect_index, action_type))

            # Filter out banned
            filtered = []
            for t in actionable:
                key = (t.aspect_name, t.aspect_index, t.net_recommendation)
                if key in ban_set:
                    print(f"    [BANNED] Skipping {t.aspect_name}[{t.aspect_index}][{t.net_recommendation}] (failed in previous iteration)")
                else:
                    # Apply confidence penalties for explored LIST aspects
                    if t.aspect_index is not None:  # LIST aspect
                        for explored in explored_aspects:
                            if (explored.get("aspect_name") == t.aspect_name and
                                explored.get("aspect_index") == t.aspect_index and
                                explored.get("action_type") == t.net_recommendation):
                                old_conf = t.confidence
                                t.confidence = max(0.0, t.confidence - 0.3)
                                print(f"    [EXPLORED] Penalty: {t.aspect_name}[{t.aspect_index}][{t.net_recommendation}] conf {old_conf:.2f} → {t.confidence:.2f}")
                                break

                    filtered.append(t)

            actionable = filtered
            print(f"  [COVERAGE] After filtering: {len(actionable)} aspects remain")

        # ============================================================
        # 0-ACTIONABLE RESCUE (pool mode only).
        # Failure mode this guards against: Step 0.5 parses an efficacy_gap
        # below the `gap > 15` auto-add gate at `_analyze_tradeoffs_efficacy`,
        # Step 3 then returns all-KEEP for dosage, outcome and every
        # criterion, actionable becomes empty, and the driver aborts the trial
        # with 0 iters instead of producing any augmentations.
        #
        # Rescue path: if actionable is empty under pool mode, pick the KEEP
        # tradeoff with the strongest has-signal + highest confidence and
        # promote it to MODIFY at conf=0.50 (below rule-derived MODIFYs
        # 0.70+, pool-calibrated MODIFYs 0.65+, rand-promoted 0.55, and
        # default KEEP 0.60 -- so the rescue is genuine but never outranks
        # legitimate actionables when they exist). Overwrites `reasoning`
        # so the downstream Augment LLM doesn't see the old KEEP rationale.
        #
        # Rules:
        #   * Pool mode only (self._has_global_pool) -- wo_mem path untouched.
        #   * Fires only when actionable is empty after ban/explored filtering.
        #   * Candidate must have aspect_index (no SCALAR/ADD) and pass Patch β
        #     clinical-soundness guard (confidence < 0.90) to avoid promoting
        #     Rule 1 strong-enrichment KEEPs.
        #   * Criterion with at least one Step-1 score >= 0.3 (has-signal).
        # ============================================================
        if self._has_global_pool and len(actionable) == 0:
            rescue_candidates = [
                t for t in tradeoff_analysis
                if t.net_recommendation == "KEEP"
                and t.aspect_index is not None
                and t.confidence < 0.90
            ]
            if rescue_candidates:
                # Highest-confidence among candidates (ties broken arbitrarily).
                # Higher confidence == stronger a-priori signal that this is
                # a well-formed criterion worth modifying even if Step-3 rules
                # didn't find actionable evidence.
                rescued = max(rescue_candidates, key=lambda t: t.confidence)
                old_rec = rescued.net_recommendation
                old_conf = rescued.confidence
                rescued.net_recommendation = "MODIFY"
                rescued.confidence = 0.50
                rescued.reasoning = (
                    "[RESCUE] Step-3 produced 0 actionable aspects (likely LLM "
                    "variance in gap/classification crossed a hard gate). "
                    "Promoting highest-confidence KEEP to MODIFY so the trial "
                    "still generates augmentations this iteration."
                )
                actionable.append(rescued)
                print(f"  [RESCUE] pool-mode rescue: {rescued.aspect_name}[{rescued.aspect_index}] "
                      f"({old_rec} {old_conf:.2f}) -> (MODIFY 0.50)")
            else:
                print(f"  [RESCUE] no rescue candidate (no KEEP with aspect_index<0.90 conf). "
                      f"Trial will produce 0 aspects this iter.")

        # Sort by confidence (highest first)
        actionable.sort(key=lambda t: t.confidence, reverse=True)

        # ============================================================
        # BASE SELECTION (size = max_aspects). Behavior contract:
        #   wo_mem / iter1 pool:   top-max_aspects by confidence (vanilla).
        #   iter>=2 pool with cumulative_selected: rotation reserves
        #     ceil(max_aspects * 0.6) slots for aspects never picked in any
        #     prior iter. Opportunistic -- if no unexplored actionables
        #     remain, falls back to confidence ranking.
        # ============================================================
        if (self._has_global_pool and iteration >= 2 and cumulative_selected_keys):
            novel = [t for t in actionable
                     if (t.aspect_name, t.aspect_index) not in cumulative_selected_keys]
            revisit = [t for t in actionable
                       if (t.aspect_name, t.aspect_index) in cumulative_selected_keys]
            novel_target = int(np.ceil(self.max_aspects * 0.6))
            novel_slots = min(len(novel), novel_target)
            revisit_slots = self.max_aspects - novel_slots
            selected_tradeoffs = novel[:novel_slots] + revisit[:max(0, revisit_slots)]
            print(f"  [ROTATION] iter{iteration}: cumulative_selected={len(cumulative_selected_keys)}, "
                  f"novel={novel_slots}/{novel_target} mandatory + revisit={min(len(revisit), revisit_slots)} "
                  f"(novel pool size={len(novel)})")
        else:
            # Vanilla path: top-max_aspects by confidence. This is what wo_mem
            # executes (self._has_global_pool is False), byte-equivalent to the
            # original selection logic.
            selected_tradeoffs = actionable[:self.max_aspects]

        # ============================================================
        # MEMORY-GUIDED ASPECT EXPANSION (pool mode only).
        # Up to EXPLORE_EXTRA_ASPECT_FROM_MEM extra slots are unlocked
        # EXCLUSIVELY for aspects the pool calibrated in Step-3 (flag
        # `_pool_calibrated_flag=True`) that did not fit the base selection.
        # wo_mem: self._has_global_pool is False -> block skipped -> no extras.
        # ============================================================
        if self._has_global_pool and EXPLORE_EXTRA_ASPECT_FROM_MEM > 0:
            base_keys = {(t.aspect_name, t.aspect_index) for t in selected_tradeoffs}
            calibrated_candidates = [
                t for t in actionable
                if getattr(t, "_pool_calibrated_flag", False)
                and (t.aspect_name, t.aspect_index) not in base_keys
            ]
            extras = calibrated_candidates[:EXPLORE_EXTRA_ASPECT_FROM_MEM]
            if extras:
                print(f"  [MEM-EXPAND] +{len(extras)} pool-calibrated extras beyond base={len(selected_tradeoffs)} (budget={EXPLORE_EXTRA_ASPECT_FROM_MEM})")
                for e in extras:
                    idx = str(e.aspect_index) if e.aspect_index is not None else "ADD"
                    print(f"    [MEM-EXPAND] extra: {e.aspect_name}[{idx}] {e.net_recommendation} conf={e.confidence:.2f}")
                selected_tradeoffs = selected_tradeoffs + extras

        # Convert to Aspect objects
        aspects = []
        
        for t in selected_tradeoffs:
            aspect_config = self.config.get_aspect_config(t.aspect_name)
            
            if aspect_config is None:
                print(f"  [WARNING] Unknown aspect: {t.aspect_name}, skipping")
                continue
            
            aspect_type = aspect_config.aspect_type
            original_value = extract_aspect_value(trial_data, aspect_config, t.aspect_index)
            
            if t.net_recommendation == "ADD" and aspect_type == "string":
                original_value = "N/A"
            
            # Determine impact level from confidence
            if t.confidence >= 0.85:
                impact_level = "MAJOR"
            elif t.confidence >= 0.65:
                impact_level = "MINOR"
            else:
                impact_level = "NOT_RELATED"
            
            analysis = Analysis(
                failure_analysis=t.reasoning,
                impact_level=impact_level,
                action_type=t.net_recommendation,
                strategy=t.reasoning,
                confidence=t.confidence,
                metadata=Metadata(to_do='to_do')
            )
            
            aspect = Aspect(
                aspect_name=t.aspect_name,
                aspect_index=t.aspect_index,
                original_value=original_value,
                analysis=analysis,
                aspect_type=aspect_type
            )
            
            aspects.append(aspect)
            
            idx_str = str(t.aspect_index) if t.aspect_index is not None else "ADD/SCALAR"
            print(f"  ✓ Selected: [{t.net_recommendation}] {t.aspect_name}[{idx_str}] (conf={t.confidence:.2f}, tier={'PRIMARY' if t.confidence >= 0.85 else 'SECONDARY' if t.confidence >= 0.70 else 'TERTIARY'})")
        
        return aspects
    
    # ========================================================================
    # STEP 7: CSV VALIDATION (same as before)
    # ========================================================================
    
    def _load_csv_criteria(self, nct_id: str, aspect_name: str) -> Optional[List[str]]:
        """Load criteria from actual CSV for validation."""
        try:
            if not os.path.exists(trial_test_df_path):
                print(f"  [CSV] Not found: {trial_test_df_path}")
                return None
            
            df = pd.read_csv(trial_test_df_path)
            
            if nct_id not in df['nctid'].values:
                print(f"  [CSV] NCT ID {nct_id} not found")
                return None
            
            row = df[df['nctid'] == nct_id].iloc[0]
            
            if "inclusion" in aspect_name:
                csv_col = 'eligibility/incl_text/without_age'
            elif "exclusion" in aspect_name:
                csv_col = 'eligibility/excl_text/without_age'
            else:
                return None
            
            criteria_raw = row[csv_col]
            criteria_list = eval(criteria_raw) if isinstance(criteria_raw, str) else []
            
            return criteria_list
            
        except Exception as e:
            print(f"  [CSV] Error: {e}")
            return None
    
    def _find_matching_index(self, text: str, csv_criteria: List[str], threshold: float = 0.7) -> Optional[int]:
        """Find matching index in CSV by fuzzy string matching."""
        text_lower = text.lower().strip()
        best_match_idx = None
        best_similarity = 0.0
        
        for idx, csv_text in enumerate(csv_criteria):
            csv_lower = csv_text.lower().strip()
            
            if text_lower == csv_lower:
                return idx
            
            if text_lower in csv_lower or csv_lower in text_lower:
                similarity = min(len(text_lower), len(csv_lower)) / max(len(text_lower), len(csv_lower))
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_idx = idx
            
            text_tokens = set(text_lower.split())
            csv_tokens = set(csv_lower.split())
            if len(text_tokens) > 0 and len(csv_tokens) > 0:
                overlap = len(text_tokens & csv_tokens)
                similarity = overlap / max(len(text_tokens), len(csv_tokens))
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_idx = idx
        
        if best_similarity >= threshold:
            return best_match_idx
        
        return None
    
    def _validate_aspects_against_csv(
        self,
        aspects: List[Aspect],
        nct_id: str
    ) -> List[Aspect]:
        """Validate aspects against CSV data."""
        
        if not aspects:
            return []
        
        by_aspect_name = {}
        for aspect in aspects:
            aspect_name = aspect.aspect_name
            if aspect_name not in by_aspect_name:
                by_aspect_name[aspect_name] = []
            by_aspect_name[aspect_name].append(aspect)
        
        validated = []
        
        for aspect_name, aspect_group in by_aspect_name.items():
            aspect_config = self.config.get_aspect_config(aspect_name)
            
            if aspect_config is None:
                print(f"  [VALIDATION] Unknown aspect: {aspect_name}, skipping")
                continue
            
            if aspect_config.aspect_type == 'string':
                print(f"  [VALIDATION] String aspect {aspect_name}, skipping CSV validation")
                validated.extend(aspect_group)
                continue
            
            csv_criteria = self._load_csv_criteria(nct_id, aspect_name)
            
            if not csv_criteria:
                print(f"  [VALIDATION] No CSV data for {aspect_name}, keeping all {len(aspect_group)} aspects")
                validated.extend(aspect_group)
                continue
            
            print(f"  [VALIDATION] Validating {len(aspect_group)} aspects for {aspect_name} ({len(csv_criteria)} criteria in CSV)")
            
            for aspect in aspect_group:
                action_type = aspect.analysis.action_type
                
                if action_type == "ADD":
                    print(f"  [ADD] Skipping validation for ADD action")
                    validated.append(aspect)
                    continue
                
                if action_type == "DELETE":
                    idx = aspect.aspect_index
                    if idx >= len(csv_criteria):
                        print(f"  [INVALID] DELETE index {idx} out of bounds, pruning")
                        continue
                    else:
                        aspect.original_value = csv_criteria[idx]
                        validated.append(aspect)
                        continue
                
                idx = aspect.aspect_index
                text = aspect.original_value
                
                if idx >= len(csv_criteria):
                    print(f"  [INVALID] Index {idx} out of bounds (max: {len(csv_criteria)-1})")
                    print(f"    Text: {text[:60]}...")
                    
                    matched_idx = self._find_matching_index(text, csv_criteria)
                    if matched_idx is not None:
                        print(f"    [FUZZY] Corrected {idx} → {matched_idx}")
                        aspect.aspect_index = matched_idx
                        aspect.original_value = csv_criteria[matched_idx]
                        validated.append(aspect)
                    else:
                        print(f"    [PRUNED] No match found - aspect removed")
                    continue
                
                csv_text = csv_criteria[idx]
                if text.lower().strip() != csv_text.lower().strip():
                    print(f"  [MISMATCH] Index {idx}:")
                    print(f"    Chain: {text[:60]}...")
                    print(f"    CSV:   {csv_text[:60]}...")
                    
                    if text.lower().strip() == csv_text.lower().strip():
                        print(f"    [OK] Case mismatch only")
                        aspect.original_value = csv_text
                        validated.append(aspect)
                    elif text.lower() in csv_text.lower() or csv_text.lower() in text.lower():
                        print(f"    [OK] Substring match accepted")
                        aspect.original_value = csv_text
                        validated.append(aspect)
                    else:
                        matched_idx = self._find_matching_index(text, csv_criteria)
                        if matched_idx is not None and matched_idx != idx:
                            print(f"    [FUZZY] Corrected {idx} → {matched_idx}")
                            aspect.aspect_index = matched_idx
                            aspect.original_value = csv_criteria[matched_idx]
                            validated.append(aspect)
                        else:
                            print(f"    [PRUNED] No match found - aspect removed")
                else:
                    aspect.original_value = csv_text
                    validated.append(aspect)
        
        print(f"  [VALIDATION] Result: {len(validated)}/{len(aspects)} aspects valid")
        
        return validated