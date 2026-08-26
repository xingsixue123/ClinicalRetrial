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
    Aspect, Analysis, Metadata, CriterionClassification, TradeOffAnalysis, ReActReasoning,
    SAFETY_CONFIG, extract_aspect_value, validate_aspect_index, is_action_supported
)


# Hard-coded path to verify against actual CSV
trial_test_df_path = os.path.join(project_root, 'data/clinicaltrial/csv/trial-failure-reason-identification/merge/all_phases_merged.csv')

# check file exist if not, raise error
if not os.path.exists(trial_test_df_path):
    raise FileNotFoundError(f"CSV file not found at path: {trial_test_df_path}, please run reTrial/data/clinicaltrial/preprocess.py first.")


# Keyword dictionary used to guess a pool category for a criterion text.
# Only consulted when global_pool is provided; no effect on wo_mem runs.
# Mirrors the dictionary in agents_efficacy/Analysis_Agent.py. Used by the
# pool-calibration block in
# _apply_safety_decision_rules to match a criterion to a pool pattern.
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
class AdverseEventProfile:
    """Structured adverse event analysis"""
    primary_toxicity: Dict[str, any] = None
    secondary_toxicities: List[Dict[str, any]] = None
    mechanism_consistency: str = ''
    root_cause_hypothesis: str = ''
    critical_gaps: List[str] = None
    
    def to_dict(self):
        return {
            'primary_toxicity': self.primary_toxicity,
            'secondary_toxicities': self.secondary_toxicities,
            'mechanism_consistency': self.mechanism_consistency,
            'root_cause_hypothesis': self.root_cause_hypothesis,
            'critical_gaps': self.critical_gaps or []
        }


@dataclass
class DosageAssessment:
    """Dosage safety classification"""
    classification: str = ''  # EXCESSIVE | BORDERLINE | APPROPRIATE
    reasoning: str = ''
    suggested_reduction: str = ''
    
    def to_dict(self):
        return {
            'classification': self.classification,
            'reasoning': self.reasoning,
            'suggested_reduction': self.suggested_reduction
        }


@dataclass
class TrialContext:
    phase: str
    mechanism_of_action: str
    primary_endpoint_type: str
    condition_severity: str
    # NEW
    redesign_archetype: str = "UNKNOWN"
    index_surgical_model: str = "UNKNOWN"

    def to_dict(self):
        return {
            'phase': self.phase,
            'mechanism_of_action': self.mechanism_of_action,
            'primary_endpoint_type': self.primary_endpoint_type,
            'condition_severity': self.condition_severity,
            'redesign_archetype': self.redesign_archetype,
            'index_surgical_model': self.index_surgical_model
        }


@dataclass
class DesignPivots:
    """High-level trial design pivot recommendation."""
    trial_type: str                    # PK_SAFETY | DOSE_FINDING | ENRICHED_EFFICACY | KEEP_CURRENT | OTHER
    endpoint_family: str               # PK_SAFETY | CLINICAL_SYMPTOM | MIXED
    dose_regimen_direction: str        # SIMPLER | SIMILAR | MORE_COMPLEX
    surgical_model_change: str         # NO_CHANGE | CONSIDER_ALTERNATIVE_MODEL | RECOMMEND_CHANGE
    proposed_surgical_model: str       # free text
    proposed_primary_outcome: str      # free text

    # NEW: route and design-structure pivots
    route_change: str = "NO_CHANGE"         # NO_CHANGE | CONSIDER_ALTERNATIVE_ROUTE | RECOMMEND_ROUTE_CHANGE
    proposed_route: str = ""                # free text
    sample_size_direction: str = "SIMILAR"  # SMALLER | SIMILAR | LARGER
    design_structure: str = "OTHER"         # PK_SINGLE_ARM | PK_DOSE_FINDING | RANDOMIZED_RCT | OTHER

    summary: str = ""                  # narrative summary


class AnalysisAgent:
    """
    Safety-focused Analysis Agent with adverse event profiling.
    
    ReAct Steps (Safety-Specific):
    0. Contextualize trial (phase, mechanism, endpoint, redesign archetype)
    0.5. Adverse Event Profiling (parse adverse_events)
    1. Classify criteria + dosage with SAFETY lens
    2. Mechanism + Toxicity alignment check
    2.5. Design-level pivot analysis (PK/safety vs efficacy, surgical model, endpoints)
    3. Trade-off analysis (safety-first priority + design pivots)
    4. Prioritize with safety constraints + aspect coverage filtering (NEW)
    5. Synthesize with quantification + global pool warm-start (NEW)
    6. Select aspects based on prioritization + exploration bonus (NEW)
    7. CSV validation
    """
    
    def __init__(self, llm_agent: LLMAgent, max_aspects: int = 5):
        self.llm = llm_agent
        self.agent_name = "SafetyAnalysisAgent"
        self.step_type = "analysis"
        self.max_aspects = max_aspects
        self.config = SAFETY_CONFIG
        self._has_global_pool = False
        
    def _load_cached_components(self, cache_path: str) -> Optional[Dict]:
        """Load all cached components from unified cache file."""
        if not os.path.exists(cache_path):
            return None
        
        try:
            with open(cache_path, 'r') as f:
                cached_data = json.load(f)
            return cached_data
        except Exception as e:
            print(f"  [CACHE] Error loading cache: {e}")
            return None
        
    def _save_trial_context_to_cache(self, trial_context: TrialContext, ae_profile: AdverseEventProfile, cache_path: str):
        """Save trial context AND adverse event profile to unified cache file."""
        # Load existing cache or create new
        cached_data = self._load_cached_components(cache_path) or {}
        
        # Add trial context
        cached_data["trial_context"] = {
            "phase": trial_context.phase,
            "mechanism_of_action": trial_context.mechanism_of_action,
            "primary_endpoint_type": trial_context.primary_endpoint_type,
            "condition_severity": trial_context.condition_severity,
            "index_surgical_model": trial_context.index_surgical_model,
            "redesign_archetype": trial_context.redesign_archetype
        }
        
        # Add adverse event profile (NEW)
        cached_data["ae_profile"] = {
            "primary_toxicity": ae_profile.primary_toxicity,
            "secondary_toxicities": ae_profile.secondary_toxicities,
            "mechanism_consistency": ae_profile.mechanism_consistency,
            "root_cause_hypothesis": ae_profile.root_cause_hypothesis,
            "critical_gaps": ae_profile.critical_gaps
        }
        
        # Update timestamp
        cached_data["timestamp"] = pd.Timestamp.now().isoformat()
        
        # Save
        with open(cache_path, 'w') as f:
            json.dump(cached_data, f, indent=2)
        
        print(f"  [CACHE] Saved trial context + AE profile")
        
    def _deserialize_trial_context(self, context_dict: Dict) -> TrialContext:
        """Reconstruct TrialContext from cached dictionary."""
        return TrialContext(
            phase=context_dict.get("phase", "Unknown"),
            mechanism_of_action=context_dict.get("mechanism_of_action", "Unknown"),
            primary_endpoint_type=context_dict.get("primary_endpoint_type", "Unknown"),
            condition_severity=context_dict.get("condition_severity", "Unknown"),
            index_surgical_model=context_dict.get("index_surgical_model", "Unknown"),
            redesign_archetype=context_dict.get("redesign_archetype", "UNKNOWN")
        )
        
    def _deserialize_ae_profile(self, ae_dict: Dict) -> AdverseEventProfile:
        """Reconstruct AdverseEventProfile from cached data."""
        return AdverseEventProfile(
            primary_toxicity=ae_dict.get("primary_toxicity", {}),
            secondary_toxicities=ae_dict.get("secondary_toxicities", []),
            mechanism_consistency=ae_dict.get("mechanism_consistency", ""),
            root_cause_hypothesis=ae_dict.get("root_cause_hypothesis", ""),
            critical_gaps=ae_dict.get("critical_gaps", [])
        )
    
    def execute(self, retrial_chain, prev_rules_path: Optional[str] = None, global_pool=None, iteration: int = 1):
        """Execute safety-aware ReAct analysis with aspect coverage filtering and warm-start."""

        # Record pool availability for downstream gating. wo_mem sets this False
        # so pool-only mechanisms (calibration, rotation, KEEP->MODIFY probe)
        # remain bit-identical to the vanilla safety pipeline.
        self._has_global_pool = (global_pool is not None)

        input_data = retrial_chain.trial_data
        nct_id = input_data.get('nct_id', 'UNKNOWN')
        
        # Load previous rules if available
        prev_rules = None
        if prev_rules_path and os.path.exists(prev_rules_path):
            with open(prev_rules_path, 'r') as f:
                prev_rules = json.load(f)
            print(f"\n  [ITERATION] Loaded previous rules from: {prev_rules_path}")
            
            # Print coverage summary
            if "aspect_coverage" in prev_rules:
                explored = prev_rules["aspect_coverage"].get("explored_aspects", [])
                banned = prev_rules["aspect_coverage"].get("banned_aspects", [])
                print(f"  [COVERAGE] {len(explored)} explored aspects, {len(banned)} banned aspects")
        
        # Initialize ReAct reasoning chain
        react_reasoning = ReActReasoning()
        
        # Determine task type from failure reason (needed for cache path)
        failure_reason = input_data.get('failure_reason', '')
        if "enroll" in failure_reason.lower():
            task_type = "enrollment"
        elif "safety" in failure_reason.lower():
            task_type = "safety"
        elif "efficacy" in failure_reason.lower():
            task_type = "efficacy"
        else:
            task_type = "safety"  # Default for this agent
        
        # Cache directory
        cache_dir = os.path.join(project_root, f"results/{task_type}/{nct_id}")
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, "cached_analysis_components.json")
        
        # STEP 0: Contextualize trial (WITH CACHING)
        print(f"\n{'='*80}")
        print("STEP 0: CONTEXTUALIZE TRIAL")
        print(f"{'='*80}")
        
        # Try to load from cache
        cached_data = self._load_cached_components(cache_path)
        
        if cached_data and "trial_context" in cached_data:
            print(f"  [CACHE] Loading cached trial context from: {cache_path}")
            trial_context = self._deserialize_trial_context(cached_data["trial_context"])
            print(f"  [CACHE] Loaded trial context")
        else:
            print(f"  [LLM] No cached trial context found, calling LLM...")
            trial_context = self._contextualize_trial(input_data)
            # Note: Will save trial_context + ae_profile together after Step 0.5
        
        react_reasoning.step0_contextualize = json.dumps(trial_context.__dict__, indent=2)
        retrial_chain.trial_context = trial_context
        
        print(f"Phase: {trial_context.phase}")
        print(f"Mechanism: {trial_context.mechanism_of_action}")
        print(f"Endpoint Type: {trial_context.primary_endpoint_type}")
        print(f"Index Surgical Model: {trial_context.index_surgical_model}")
        print(f"Redesign Archetype: {trial_context.redesign_archetype}")
        
        # STEP 0.5: Adverse Event Profiling (WITH CACHING - NEW)
        print(f"\n{'='*80}")
        print("STEP 0.5: ADVERSE EVENT PROFILING")
        print(f"{'='*80}")
        
        # Try to load from cache (NEW)
        if cached_data and "ae_profile" in cached_data:
            print(f"  [CACHE] Loading cached AE profile from: {cache_path}")
            ae_profile = self._deserialize_ae_profile(cached_data["ae_profile"])
            print(f"  [CACHE] Loaded AE profile")
        else:
            print(f"  [LLM] No cached AE profile found, calling LLM...")
            ae_profile = self._profile_adverse_events(input_data, trial_context)
            
            # Save trial_context + ae_profile together (NEW)
            print(f"  [CACHE] Saving trial context + AE profile to cache")
            self._save_trial_context_to_cache(trial_context, ae_profile, cache_path)
        
        # Store in react_reasoning (extend step0_contextualize with AE profile)
        contextualize_dict = json.loads(react_reasoning.step0_contextualize)
        contextualize_dict['adverse_event_profile'] = ae_profile.to_dict()
        react_reasoning.step0_contextualize = json.dumps(contextualize_dict, indent=2)
        
        print(f"Primary Toxicity: {ae_profile.primary_toxicity.get('event', 'N/A')}")
        print(f"Root Cause: {ae_profile.root_cause_hypothesis[:150]}...")
        
        # STEP 1: Classify criteria + dosage (WITH CACHING)
        print(f"\n{'='*80}")
        print("STEP 1: CLASSIFY CRITERIA + DOSAGE (SAFETY LENS)")
        print(f"{'='*80}")
        
        # Try to load from cache
        if cached_data and "classifications" in cached_data and "dosage_assessment" in cached_data:
            print(f"  [CACHE] Loading cached classifications from: {cache_path}")
            classification = self._deserialize_classifications(cached_data["classifications"], input_data)
            dosage_assessment = self._deserialize_dosage_assessment(cached_data["dosage_assessment"])
            print(f"  [CACHE] Loaded {len(classification)} cached classifications")
            print(f"  [CACHE] Dosage assessment: {dosage_assessment.classification}")
        else:
            print(f"  [LLM] No cached classifications found, calling LLM...")
            classification, dosage_assessment = self._classify_criteria_and_dosage(
                input_data, trial_context, ae_profile
            )
            print(f"  [CACHE] Saving classifications and dosage assessment to cache")
            self._save_classifications_to_cache(classification, dosage_assessment, cache_path)
        
        react_reasoning.step1_classification = classification
        
        # Store dosage assessment in step0 context
        contextualize_dict['dosage_assessment'] = dosage_assessment.to_dict()
        react_reasoning.step0_contextualize = json.dumps(contextualize_dict, indent=2)
        
        print(f"  Classified {len(classification)} criteria")
        print(f"  Dosage: {dosage_assessment.classification}")
        
        # STEP 2: Mechanism + Toxicity alignment
        print(f"\n{'='*80}")
        print("STEP 2: MECHANISM + TOXICITY ALIGNMENT")
        print(f"{'='*80}")
        
        mechanism_analysis, missing_exclusions, dosage_gap = self._check_mechanism_toxicity_alignment(
            input_data, trial_context, classification, ae_profile, dosage_assessment
        )
        react_reasoning.step2_mechanism_alignment = mechanism_analysis
        
        print(f"Mechanism Analysis:\n{mechanism_analysis[:200]}...")
        if missing_exclusions:
            print(f"\n[DETECTED] {len(missing_exclusions)} missing safety exclusions")
            for me in missing_exclusions[:3]:
                print(f"  - {me[:100]}...")
        if dosage_gap:
            print(f"\n[DOSAGE GAP] {dosage_gap[:150]}...")
        
        # STEP 2.5: Design-level pivot
        print(f"\n{'='*80}")
        print("STEP 2.5: DESIGN-LEVEL PIVOT OPTIONS")
        print(f"{'='*80}")
        
        design_pivots = self._propose_design_pivots(
            input_data, trial_context, ae_profile, dosage_assessment
        )
        react_reasoning.step2_5_design_pivots = design_pivots.summary
        print(design_pivots.summary[:400] + "...")
        
        # STEP 3: Trade-off analysis (safety-first)
        print(f"\n{'='*80}")
        print("STEP 3: TRADE-OFF ANALYSIS (SAFETY-FIRST)")
        print(f"{'='*80}")
        
        tradeoff_analysis = self._analyze_tradeoffs_safety(
            input_data, trial_context, classification, ae_profile,
            dosage_assessment, mechanism_analysis, missing_exclusions, dosage_gap,
            global_pool=global_pool
        )
        
        # Trial-level design tradeoffs from design pivots
        design_tradeoffs = self._design_pivots_to_tradeoffs(design_pivots, trial_context, ae_profile)
        for t in design_tradeoffs:
            print(f"  [DESIGN {t.net_recommendation}] {t.aspect_name}: {t.reasoning[:80]}...")
        tradeoff_analysis.extend(design_tradeoffs)
        
        react_reasoning.step3_tradeoff_analysis = tradeoff_analysis
        
        print(f"  Analyzed {len(tradeoff_analysis)} potential modifications (including design-level pivots)")
        
        # STEP 4: Prioritize (safety constraints + aspect coverage filtering)
        print(f"\n{'='*80}")
        print("STEP 4: PRIORITIZE WITH SAFETY CONSTRAINTS + COVERAGE FILTERING")
        print(f"{'='*80}")
        
        prioritization = self._prioritize_actions_safety(
            input_data, trial_context, ae_profile, tradeoff_analysis, prev_rules,
            design_pivots=design_pivots
        )
        react_reasoning.step4_prioritization = prioritization
        
        print(f"Prioritization:\n{prioritization[:200]}...")
        
        # STEP 5: Synthesize with quantification + global pool warm-start
        print(f"\n{'='*80}")
        print("STEP 5: SYNTHESIZE SAFETY ANALYSIS")
        print(f"{'='*80}")
        
        synthesis = self._synthesize_analysis_safety(
            input_data, trial_context, ae_profile, tradeoff_analysis, prioritization,
            design_pivots=design_pivots,
            global_pool=global_pool
        )
        react_reasoning.step5_synthesis = synthesis
        retrial_chain.failure_analysis = synthesis
        retrial_chain.react_reasoning = react_reasoning
        
        print(f"\nSynthesis:\n{synthesis}")
        
        # STEP 6: Select aspects + exploration bonus
        print(f"\n{'='*80}")
        print("STEP 6: SELECT ASPECTS + EXPLORATION BONUS")
        print(f"{'='*80}")
        
        selected_aspects = self._select_aspects_from_tradeoffs(
            tradeoff_analysis, input_data, prev_rules, iteration=iteration
        )
        
        # STEP 7: CSV Validation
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
    
    def _deserialize_classifications(
        self,
        classifications_data: List[Dict],
        trial_data: Dict
    ) -> List[CriterionClassification]:
        """Reconstruct classifications from cached data."""
        classifications = []
        for c_dict in classifications_data:
            classification = CriterionClassification(
                aspect_name=c_dict["aspect_name"],
                aspect_index=c_dict["aspect_index"],
                criterion_text=c_dict["criterion_text"],
                participation_barrier_score=c_dict["participation_barrier_score"],
                safety_exclusion_score=c_dict["safety_exclusion_score"],
                selection_criterion_score=c_dict["selection_criterion_score"],
                enrichment_criterion_score=c_dict["enrichment_criterion_score"],
                primary_category=c_dict["primary_category"],
                reasoning=c_dict["reasoning"]
            )
            classifications.append(classification)
        
        return classifications

    def _deserialize_dosage_assessment(self, dosage_dict: Dict) -> DosageAssessment:
        """Reconstruct DosageAssessment from cached data."""
        return DosageAssessment(
            classification=dosage_dict["classification"],
            reasoning=dosage_dict["reasoning"],
            suggested_reduction=dosage_dict["suggested_reduction"]
        )

    def _save_classifications_to_cache(
        self,
        classifications: List[CriterionClassification],
        dosage_assessment: DosageAssessment,
        cache_path: str
    ):
        """Save classifications + dosage assessment to unified cache file."""
        # Load existing cache or create new
        cached_data = self._load_cached_components(cache_path) or {}
        
        # Add classifications
        cached_data["classifications"] = [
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
            for c in classifications
        ]
        
        # Add dosage assessment
        cached_data["dosage_assessment"] = {
            "classification": dosage_assessment.classification,
            "reasoning": dosage_assessment.reasoning,
            "suggested_reduction": dosage_assessment.suggested_reduction
        }
        
        # Update metadata
        cached_data["num_classifications"] = len(classifications)
        cached_data["timestamp"] = pd.Timestamp.now().isoformat()
        
        # Save
        with open(cache_path, 'w') as f:
            json.dump(cached_data, f, indent=2)
        
        print(f"  [CACHE] Saved {len(classifications)} classifications + dosage assessment")
    
    # ========================================================================
    # STEP 0: CONTEXTUALIZE TRIAL
    # ========================================================================
    
    def _contextualize_trial(self, trial_data: Dict) -> TrialContext:
        """STEP 0: Extract trial characteristics and redesign archetype."""
        
        condition = trial_data.get('condition', '')
        intervention = trial_data.get('intervention/intervention_name', '')
        phase = trial_data.get('phase', 'Unknown')
        failure_reason = trial_data.get('failure_reason', '')
        summary = trial_data.get('summary', '')[:500]
        
        prompt = f"""Extract trial context for domain reasoning.

<trial_info>
<phase>{phase}</phase>
<condition>{condition}</condition>
<intervention>{intervention}</intervention>
<failure_reason>{failure_reason}</failure_reason>
<summary>{summary}</summary>
</trial_info>

<task>
Extract:
1. MECHANISM_OF_ACTION: How does the intervention work? (1 sentence)
2. PRIMARY_ENDPOINT_TYPE: What is being measured as the main sign of benefit or effect? (1 sentence)
3. CONDITION_SEVERITY: Describe whether the condition is acute or chronic, and whether it is mild, moderate, or severe. (1 sentence)
4. INDEX_SURGICAL_MODEL: Briefly describe the main procedural or interventional setting in which the intervention is used. If not surgical, describe the typical treatment setting. (1 sentence)
5. REDESIGN_ARCHETYPE:
   Choose ONE label that best summarizes the redesign pattern implied by the phase, context, and primary reason for failure:
   - PK_SAFETY_FOLLOWUP: Later-stage evaluation where exposure or safety is the dominant concern and a safety-focused, often smaller, follow-up is appropriate.
   - DOSE_FINDING_REDESIGN: Earlier or intermediate-stage evaluation where dose, schedule, or route are uncertain but overall benefit–risk can still be explored.
   - ENRICHED_EFFICACY_RETRY: The main problem is lack of effect while safety is acceptable, so a refined and more targeted version of the same basic design is appropriate.
   - PRAGMATIC_EFFECTIVENESS: The intervention appears acceptable in terms of benefit and risk, and the next step is to confirm performance under broader, more routine conditions.
   - OTHER: When none of the above patterns clearly apply.

Base the choice of REDESIGN_ARCHETYPE on phase, failure reason, and whether adverse events or lack of effect are the main concern.
</task>

<output_format>
<context>
<mechanism_of_action>[mechanism]</mechanism_of_action>
<primary_endpoint_type>[endpoint]</primary_endpoint_type>
<condition_severity>[severity]</condition_severity>
<index_surgical_model>[model]</index_surgical_model>
<redesign_archetype>[PK_SAFETY_FOLLOWUP | DOSE_FINDING_REDESIGN | ENRICHED_EFFICACY_RETRY | PRAGMATIC_EFFECTIVENESS | OTHER]</redesign_archetype>
</context>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse response
        moa_match = re.search(r'<mechanism_of_action>(.*?)</mechanism_of_action>', response, re.DOTALL)
        endpoint_match = re.search(r'<primary_endpoint_type>(.*?)</primary_endpoint_type>', response, re.DOTALL)
        severity_match = re.search(r'<condition_severity>(.*?)</condition_severity>', response, re.DOTALL)
        model_match = re.search(r'<index_surgical_model>(.*?)</index_surgical_model>', response, re.DOTALL)
        arch_match = re.search(r'<redesign_archetype>(.*?)</redesign_archetype>', response, re.DOTALL)
        
        trial_context = TrialContext(
            phase=phase,
            mechanism_of_action=moa_match.group(1).strip() if moa_match else "Unknown",
            primary_endpoint_type=endpoint_match.group(1).strip() if endpoint_match else "Unknown",
            condition_severity=severity_match.group(1).strip() if severity_match else "Unknown",
            index_surgical_model=model_match.group(1).strip() if model_match else "Unknown",
            redesign_archetype=arch_match.group(1).strip() if arch_match else "UNKNOWN"
        )
        
        return trial_context
    
    # ========================================================================
    # STEP 0.5: ADVERSE EVENT PROFILING (NEW)
    # ========================================================================
    
    def _profile_adverse_events(
        self, 
        trial_data: Dict, 
        trial_context: TrialContext
    ) -> AdverseEventProfile:
        """STEP 0.5: Parse and categorize adverse events."""
        
        adverse_events = trial_data.get('adverse_events', 'No adverse events reported')
        mechanism = trial_context.mechanism_of_action
        intervention = trial_data.get('intervention/intervention_name', '')
        
        prompt = f"""Parse and categorize adverse events for safety redesign.

<adverse_events>{adverse_events}</adverse_events>
<intervention>{intervention}</intervention>
<mechanism>{mechanism}</mechanism>

<task>
1. SEVERITY CLASSIFICATION:
   - Extract Grade 3-5 events (dose-limiting toxicities)
   - Extract Grade 2 events (tolerability concerns)
   - Calculate % incidence for each event

2. ORGAN SYSTEM MAPPING:
   - Map each toxicity to organ system (Liver, Kidney, Bone marrow, Heart, GI, etc.)

3. MECHANISM CONSISTENCY CHECK:
   - Does toxicity profile match expected mechanism?
   - Flag unexpected toxicities

4. DOSE-RESPONSE INFERENCE:
   - Is toxicity dose-dependent? (infer from severity distribution)
   - Are events acute or cumulative?

5. PRIORITY RANKING:
   - CRITICAL: Grade 3+ events >10%
   - HIGH: Grade 2+ events >30% OR any Grade 4+
   - MEDIUM: Grade 2 events 10-30%
   - LOW: Grade 1 events only

6. ROOT CAUSE HYPOTHESIS:
   - What's causing the toxicity? (excessive dose, inadequate exclusions, off-target effects)
</task>

<output_format>
<adverse_event_profile>
<primary_toxicity>
  <event>[event name]</event>
  <grade>[1-5]</grade>
  <incidence>[X%]</incidence>
  <organ_system>[organ]</organ_system>
  <priority>CRITICAL | HIGH | MEDIUM | LOW</priority>
  <dose_dependent>likely | unlikely | unclear</dose_dependent>
</primary_toxicity>

<secondary_toxicity>
  <event>[event name]</event>
  <grade>[1-5]</grade>
  <incidence>[X%]</incidence>
  <organ_system>[organ]</organ_system>
  <priority>CRITICAL | HIGH | MEDIUM | LOW</priority>
</secondary_toxicity>

<mechanism_consistency>
[ALIGNED | UNEXPECTED] - [1 sentence explanation]
</mechanism_consistency>

<root_cause_hypothesis>
[2-3 sentences on likely cause: excessive dose, inadequate screening, drug interactions, etc.]
</root_cause_hypothesis>

<critical_gaps>
<gap>[Specific missing exclusion or dosage issue]</gap>
</critical_gaps>
</adverse_event_profile>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse response
        try:
            primary_tox_match = re.search(r'<primary_toxicity>(.*?)</primary_toxicity>', response, re.DOTALL)
            primary_toxicity = {}
            if primary_tox_match:
                pt_content = primary_tox_match.group(1)
                primary_toxicity = {
                    'event': re.search(r'<event>(.*?)</event>', pt_content, re.DOTALL).group(1).strip() if re.search(r'<event>(.*?)</event>', pt_content, re.DOTALL) else '',
                    'grade': re.search(r'<grade>(.*?)</grade>', pt_content, re.DOTALL).group(1).strip() if re.search(r'<grade>(.*?)</grade>', pt_content, re.DOTALL) else '',
                    'incidence': re.search(r'<incidence>(.*?)</incidence>', pt_content, re.DOTALL).group(1).strip() if re.search(r'<incidence>(.*?)</incidence>', pt_content, re.DOTALL) else '',
                    'organ_system': re.search(r'<organ_system>(.*?)</organ_system>', pt_content, re.DOTALL).group(1).strip() if re.search(r'<organ_system>(.*?)</organ_system>', pt_content, re.DOTALL) else '',
                    'priority': re.search(r'<priority>(.*?)</priority>', pt_content, re.DOTALL).group(1).strip() if re.search(r'<priority>(.*?)</priority>', pt_content, re.DOTALL) else '',
                    'dose_dependent': re.search(r'<dose_dependent>(.*?)</dose_dependent>', pt_content, re.DOTALL).group(1).strip() if re.search(r'<dose_dependent>(.*?)</dose_dependent>', pt_content, re.DOTALL) else ''
                }
            
            secondary_toxicities = []
            sec_tox_matches = re.findall(r'<secondary_toxicity>(.*?)</secondary_toxicity>', response, re.DOTALL)
            for st_content in sec_tox_matches:
                secondary_toxicities.append({
                    'event': re.search(r'<event>(.*?)</event>', st_content, re.DOTALL).group(1).strip() if re.search(r'<event>(.*?)</event>', st_content, re.DOTALL) else '',
                    'grade': re.search(r'<grade>(.*?)</grade>', st_content, re.DOTALL).group(1).strip() if re.search(r'<grade>(.*?)</grade>', st_content, re.DOTALL) else '',
                    'incidence': re.search(r'<incidence>(.*?)</incidence>', st_content, re.DOTALL).group(1).strip() if re.search(r'<incidence>(.*?)</incidence>', st_content, re.DOTALL) else '',
                    'organ_system': re.search(r'<organ_system>(.*?)</organ_system>', st_content, re.DOTALL).group(1).strip() if re.search(r'<organ_system>(.*?)</organ_system>', st_content, re.DOTALL) else '',
                    'priority': re.search(r'<priority>(.*?)</priority>', st_content, re.DOTALL).group(1).strip() if re.search(r'<priority>(.*?)</priority>', st_content, re.DOTALL) else ''
                })
            
            mech_match = re.search(r'<mechanism_consistency>(.*?)</mechanism_consistency>', response, re.DOTALL)
            mechanism_consistency = mech_match.group(1).strip() if mech_match else ''
            
            root_match = re.search(r'<root_cause_hypothesis>(.*?)</root_cause_hypothesis>', response, re.DOTALL)
            root_cause = root_match.group(1).strip() if root_match else ''
            
            gaps = []
            gap_matches = re.findall(r'<gap>(.*?)</gap>', response, re.DOTALL)
            for gap in gap_matches:
                gaps.append(gap.strip())
            
            ae_profile = AdverseEventProfile(
                primary_toxicity=primary_toxicity,
                secondary_toxicities=secondary_toxicities,
                mechanism_consistency=mechanism_consistency,
                root_cause_hypothesis=root_cause,
                critical_gaps=gaps
            )
            
            return ae_profile
        
        except Exception as e:
            print(f"  [WARNING] Failed to parse adverse event profile: {e}")
            return AdverseEventProfile(
                primary_toxicity={'event': 'Unknown', 'priority': 'MEDIUM'},
                secondary_toxicities=[],
                mechanism_consistency='Unable to parse',
                root_cause_hypothesis=adverse_events[:200],
                critical_gaps=[]
            )
    
    # ========================================================================
    # STEP 1: CLASSIFY CRITERIA + DOSAGE
    # ========================================================================
    
    def _classify_criteria_and_dosage(
        self, 
        trial_data: Dict, 
        trial_context: TrialContext,
        ae_profile: AdverseEventProfile
    ) -> Tuple[List[CriterionClassification], DosageAssessment]:
        """STEP 1: Multi-label classification + dosage assessment."""
        
        incl_criteria = trial_data.get('eligibility/inclusion_criteria', [])
        excl_criteria = trial_data.get('eligibility/exclusion_criteria', [])
        dosage = trial_data.get('dosage', 'Not specified')
        failure_reason = trial_data.get('failure_reason', '')
        
        dosage_text = dosage if len(dosage) <= 1000 else dosage[:1000] + "..."
        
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
        
        ae_summary = f"""Primary Toxicity: {ae_profile.primary_toxicity.get('event', 'N/A')} (Grade {ae_profile.primary_toxicity.get('grade', '?')}, {ae_profile.primary_toxicity.get('incidence', '?')}, {ae_profile.primary_toxicity.get('priority', '?')} priority)
Root Cause: {ae_profile.root_cause_hypothesis}
Critical Gaps: {', '.join(ae_profile.critical_gaps) if ae_profile.critical_gaps else 'None identified'}"""
        
        prompt = f"""Classify eligibility criteria AND dosage with SAFETY focus.

Context: {trial_context.phase}, {trial_context.mechanism_of_action}, measuring {trial_context.primary_endpoint_type}
Failure_reason: {failure_reason}, Redesign_archetype: {trial_context.redesign_archetype}

<adverse_event_profile>
{ae_summary}
</adverse_event_profile>

<current_dosage>{dosage_text}</current_dosage>

Criteria to classify:
{criteria_section}

Categories (assign scores [0-1] to ALL 5):
1. PARTICIPATION_BARRIER: Timing/waiting requirements, legacy rollover requirements, or administrative hurdles that restrict enrollment without direct safety benefit.
2. SAFETY_EXCLUSION: Medical risks, organ dysfunction, or drug interactions that meaningfully reduce toxicity risk.
3. SELECTION_CRITERION: Defines WHO is eligible (disease type, severity, procedure type, baseline characteristics).
4. ENRICHMENT_CRITERION: Selects likely responders or patients where mechanism suggests stronger signal.
5. SAFETY_INADEQUATE (NEW): Exclusion that SHOULD exist but DOESN'T, or missing restriction that would be expected given the adverse event profile.

<dosage_classification>
When assessing the dosage and regimen, follow these principles:

CRITICAL SAFETY PRIOR:
- When the primary reason for failure relates to safety or exposure, or when the redesign follows a safety-focused follow-up archetype:
  - Prefer regimens that reduce overall exposure (lower total dose, shorter duration, fewer administrations) and use simpler structures.
  - Consider whether a more local or targeted route, or a shorter-acting regimen, could reduce systemic toxicity.
  - It is acceptable to recommend a smaller, more intensive exploratory or PK-focused design rather than a large efficacy trial.

- When the primary reason for failure relates to insufficient effectiveness with acceptable safety:
  - More extended or multi-administration regimens may be considered, but must still include clear safety justification and monitoring.

If the dosage is excessive or borderline, explicitly state whether the proposed alternative:
  - reduces the total dose,
  - simplifies or complicates the structure (number of doses, days, or administrations),
  - and whether it would be suitable for a smaller, exploratory PK/safety or dose-finding study.

<classification>[EXCESSIVE | BORDERLINE | APPROPRIATE]</classification>
<reasoning>[Two sentences describing the safety and structural rationale behind the classification, including route and exposure considerations when relevant.]</reasoning>
<suggested_reduction>[Alternative regimen or "N/A", clearly indicating if the new regimen is simpler or more complex and whether it is compatible with an exploratory PK/safety or dose-finding design.]</suggested_reduction>
</dosage_classification>

<output_format>
<classifications>
<classification aspect_name="..." index="X">
<participation_barrier_score>0.X</participation_barrier_score>
<safety_exclusion_score>0.X</safety_exclusion_score>
<selection_criterion_score>0.X</selection_criterion_score>
<enrichment_criterion_score>0.X</enrichment_criterion_score>
<safety_inadequate_score>0.X</safety_inadequate_score>
<primary_category>PARTICIPATION_BARRIER | SAFETY_EXCLUSION | SELECTION_CRITERION | ENRICHMENT_CRITERION | SAFETY_INADEQUATE</primary_category>
<reasoning>[1 sentence]</reasoning>
</classification>
</classifications>

<dosage_assessment>
<classification>EXCESSIVE | BORDERLINE | APPROPRIATE</classification>
<reasoning>[2 sentences on dose-toxicity relationship]</reasoning>
<suggested_reduction>[If EXCESSIVE/BORDERLINE: specific dose/regimen OR "N/A"]</suggested_reduction>
</dosage_assessment>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        classifications: List[CriterionClassification] = []
        class_pattern = r'<classification aspect_name="(.*?)" index="(\d+)">(.*?)</classification>'
        matches = re.findall(class_pattern, response, re.DOTALL)
        
        for aspect_name, idx_str, content in matches:
            idx = int(idx_str)
            try:
                pb_score = float(re.search(r'<participation_barrier_score>(.*?)</participation_barrier_score>', content).group(1))
                se_score = float(re.search(r'<safety_exclusion_score>(.*?)</safety_exclusion_score>', content).group(1))
                sc_score = float(re.search(r'<selection_criterion_score>(.*?)</selection_criterion_score>', content).group(1))
                ec_score = float(re.search(r'<enrichment_criterion_score>(.*?)</enrichment_criterion_score>', content).group(1))
                si_match = re.search(r'<safety_inadequate_score>(.*?)</safety_inadequate_score>', content)
                si_score = float(si_match.group(1)) if si_match else 0.0
                primary_cat = re.search(r'<primary_category>(.*?)</primary_category>', content).group(1).strip()
                reasoning = re.search(r'<reasoning>(.*?)</reasoning>', content, re.DOTALL).group(1).strip()
                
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
                print(f"  [{primary_cat}] {aspect_name}[{idx}]: {reasoning[:60]}...")
            
            except Exception as e:
                print(f"  [WARNING] Failed to parse classification for {aspect_name}[{idx}]: {e}")
                continue
        
        # Parse dosage assessment
        try:
            dosage_class_match = re.search(
                r'<dosage_assessment>.*?<classification>(.*?)</classification>.*?<reasoning>(.*?)</reasoning>.*?<suggested_reduction>(.*?)</suggested_reduction>.*?</dosage_assessment>',
                response, re.DOTALL
            )
            if dosage_class_match:
                dosage_assessment = DosageAssessment(
                    classification=dosage_class_match.group(1).strip(),
                    reasoning=dosage_class_match.group(2).strip(),
                    suggested_reduction=dosage_class_match.group(3).strip()
                )
            else:
                dosage_assessment = DosageAssessment(
                    classification='APPROPRIATE',
                    reasoning='Unable to parse dosage assessment',
                    suggested_reduction='N/A'
                )
        except Exception as e:
            print(f"  [WARNING] Failed to parse dosage assessment: {e}")
            dosage_assessment = DosageAssessment(
                classification='APPROPRIATE',
                reasoning='Parse error',
                suggested_reduction='N/A'
            )
        
        return classifications, dosage_assessment
    
    # ========================================================================
    # STEP 2: MECHANISM + TOXICITY ALIGNMENT
    # ========================================================================
    
    def _check_mechanism_toxicity_alignment(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        classification: List[CriterionClassification],
        ae_profile: AdverseEventProfile,
        dosage_assessment: DosageAssessment
    ) -> Tuple[str, List[str], Optional[str]]:
        """STEP 2: Check if criteria + dosage protect against toxicities."""
        
        failure_reason = trial_data.get('failure_reason', '')
        dosage = trial_data.get('dosage', 'Not specified')
        dosage_text = dosage if len(dosage) <= 1000 else dosage[:1000] + "..."
        
        class_summary = []
        for c in classification:
            class_summary.append(
                f"[{c.primary_category}] {c.aspect_name}[{c.aspect_index}]: {c.criterion_text[:80]}..."
            )
        class_section = "\n".join(class_summary[:15])
        
        ae_summary = f"""Primary: {ae_profile.primary_toxicity.get('event', 'N/A')} (Grade {ae_profile.primary_toxicity.get('grade', '?')}, {ae_profile.primary_toxicity.get('incidence', '?')}, organ: {ae_profile.primary_toxicity.get('organ_system', '?')})
Secondary: {', '.join([f"{t.get('event', '?')} (Grade {t.get('grade', '?')})" for t in ae_profile.secondary_toxicities[:3]])}
Root Cause: {ae_profile.root_cause_hypothesis}"""
        
        prompt = f"""Check if eligibility criteria + dosage PROTECT against mechanism-predicted toxicities.

<mechanism>{trial_context.mechanism_of_action}</mechanism>
<adverse_event_profile>
{ae_summary}
</adverse_event_profile>
<current_dosage>{dosage_text}</current_dosage>
<dosage_assessment>{dosage_assessment.classification} - {dosage_assessment.reasoning}</dosage_assessment>
<failure_reason>{failure_reason}</failure_reason>

Criteria classified:
{class_section}

<cross_reference_rules>
1. IF hepatotoxicity detected AND no liver function exclusion → FLAG.
2. IF nephrotoxicity detected AND no renal function exclusion → FLAG.
3. IF myelosuppression detected AND no marrow reserve exclusion → FLAG.
4. IF cardiotoxicity detected AND no cardiac function exclusion → FLAG.
5. IF dosage EXCESSIVE/BORDERLINE AND no dose modification history → FLAG.
</cross_reference_rules>

<output_format>
<mechanism_toxicity_alignment>
<analysis>
[3-4 sentences on whether existing criteria + dosage adequately protect against observed toxicities]
</analysis>

<critical_gaps>
<gap type="MISSING_EXCLUSION">
<criterion>[Specific exclusion criterion that should exist]</criterion>
<priority>CRITICAL | HIGH | MEDIUM</priority>
<rationale>[Why needed based on adverse_event_profile]</rationale>
</gap>
</critical_gaps>

<dosage_gap>
[If dosage is EXCESSIVE/BORDERLINE: describe specific issue, otherwise "N/A" or "Dosage appropriate"]
</dosage_gap>

<missing_enrichment>
[Optional: biomarker-based exclusion to reduce toxicity risk OR "N/A"]
</missing_enrichment>
</mechanism_toxicity_alignment>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        analysis_match = re.search(r'<analysis>(.*?)</analysis>', response, re.DOTALL)
        mechanism_analysis = analysis_match.group(1).strip() if analysis_match else response.strip()[:500]
        
        missing_exclusions = []
        gap_matches = re.findall(r'<gap type="MISSING_EXCLUSION">(.*?)</gap>', response, re.DOTALL)
        for gap_content in gap_matches:
            criterion_match = re.search(r'<criterion>(.*?)</criterion>', gap_content, re.DOTALL)
            if criterion_match:
                missing_exclusions.append(criterion_match.group(1).strip())
        
        dosage_gap_match = re.search(r'<dosage_gap>(.*?)</dosage_gap>', response, re.DOTALL)
        if dosage_gap_match:
            dosage_gap_text = dosage_gap_match.group(1).strip()
            dosage_gap = dosage_gap_text if dosage_gap_text.lower() not in ['n/a', 'dosage appropriate'] else None
        else:
            dosage_gap = None
        
        return mechanism_analysis, missing_exclusions, dosage_gap
    
    # ========================================================================
    # STEP 2.5: DESIGN-LEVEL PIVOTS (NEW)
    # ========================================================================
    
    def _propose_design_pivots(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        ae_profile: AdverseEventProfile,
        dosage_assessment: DosageAssessment
    ) -> DesignPivots:
        """STEP 2.5: Propose high-level design pivots (PK/safety, model, endpoints, route, size)."""
        
        failure_reason = trial_data.get('failure_reason', '')
        primary_outcome = trial_data.get('target_primary_outcome', '')[:400]
        
        prompt = f"""You are advising on TRIAL-LEVEL REDESIGN, not just criteria tweaks.

<context>
Phase: {trial_context.phase}
Mechanism: {trial_context.mechanism_of_action}
Primary_endpoint_type: {trial_context.primary_endpoint_type}
Condition_severity: {trial_context.condition_severity}
Index_surgical_or_care_model: {trial_context.index_surgical_model}
Failure_reason: {failure_reason}
Redesign_archetype: {trial_context.redesign_archetype}
Primary_outcome: {primary_outcome}
</context>

<adverse_event_profile>
Primary_toxicity: {ae_profile.primary_toxicity.get('event', 'N/A')} (Grade {ae_profile.primary_toxicity.get('grade', '?')}, {ae_profile.primary_toxicity.get('incidence', '?')}, {ae_profile.primary_toxicity.get('priority', '?')})
Organ_system: {ae_profile.primary_toxicity.get('organ_system', 'Unknown')}
Mechanism_consistency: {ae_profile.mechanism_consistency}
Root_cause: {ae_profile.root_cause_hypothesis}
</adverse_event_profile>

<dosage_assessment>
{dosage_assessment.classification} - {dosage_assessment.reasoning}
</dosage_assessment>

<design_pivot_rules>
1. If the redesign archetype is PK_SAFETY_FOLLOWUP or the main failure is clearly safety-driven:
   - Prefer a PK_SAFETY or DOSE_FINDING trial_type over another full-scale efficacy trial.
   - Prefer primary endpoints focused on PK parameters and objective safety signals; move clinical symptom endpoints to secondary or exploratory status unless the disease has a single dominant symptom that must be demonstrated early.
   - Prefer a clean, standardized care model with lower background risk and fewer confounders (this can include a different procedural field or disease context if it preserves the mechanism but simplifies risk).
   - Prefer simpler dosing (single-dose or short-duration) rather than complex, multi-day regimens.

2. When systemic toxicity is suspected (for example, organ_system suggests systemic exposure problems):
   - Consider recommending a shift toward a more local, regional, or otherwise less systemic route if that is coherent with the mechanism.
   - Consider a smaller, denser design (e.g., PK_SINGLE_ARM or PK_DOSE_FINDING with intensive sampling) instead of a large randomized trial.

3. When the original trial is a narrow extension or rollover:
   - Consider broadening to a representative clinical population with a de-novo design structure rather than remaining restricted to prior participants.

4. If the main problem is lack of effect and safety is acceptable (ENRICHED_EFFICACY_RETRY):
   - Emphasize enrichment, design structure, and endpoints for efficacy while still respecting safety, rather than pivoting entirely to PK.

Always explain how the pivot reduces recurrence of observed toxicities and clarifies the benefit–risk profile.
</design_pivot_rules>

<output_format>
<design_pivots>
<trial_type>[PK_SAFETY | DOSE_FINDING | ENRICHED_EFFICACY | KEEP_CURRENT | OTHER]</trial_type>
<endpoint_family>[PK_SAFETY | CLINICAL_SYMPTOM | MIXED]</endpoint_family>
<dose_regimen_direction>[SIMPLER | SIMILAR | MORE_COMPLEX]</dose_regimen_direction>
<surgical_model_change>[NO_CHANGE | CONSIDER_ALTERNATIVE_MODEL | RECOMMEND_CHANGE]</surgical_model_change>
<proposed_surgical_model>[brief description of recommended care or procedural model or "N/A"]</proposed_surgical_model>
<route_change>[NO_CHANGE | CONSIDER_ALTERNATIVE_ROUTE | RECOMMEND_ROUTE_CHANGE]</route_change>
<proposed_route>[brief description of recommended route or regimen focus, or "N/A"]</proposed_route>
<sample_size_direction>[SMALLER | SIMILAR | LARGER]</sample_size_direction>
<design_structure>[PK_SINGLE_ARM | PK_DOSE_FINDING | RANDOMIZED_RCT | OTHER]</design_structure>
<proposed_primary_outcome>[one-line primary outcome focusing on PK/safety, core clinical symptom, or mixed as appropriate]</proposed_primary_outcome>
<summary>[3-5 sentences explaining the recommended high-level pivot (trial type, care/procedural model, route, endpoints, dosing, and size)
and how it addresses the observed safety or efficacy issues, including whether the design becomes smaller and more PK/safety-focused or remains a larger efficacy-oriented study.]</summary>
</design_pivots>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        def _tag(name: str, default: str = "") -> str:
            m = re.search(fr'<{name}>(.*?)</{name}>', response, re.DOTALL)
            return m.group(1).strip() if m else default
        
        return DesignPivots(
            trial_type=_tag("trial_type", "KEEP_CURRENT"),
            endpoint_family=_tag("endpoint_family", trial_context.primary_endpoint_type or "MIXED"),
            dose_regimen_direction=_tag("dose_regimen_direction", "SIMILAR"),
            surgical_model_change=_tag("surgical_model_change", "NO_CHANGE"),
            proposed_surgical_model=_tag("proposed_surgical_model", trial_context.index_surgical_model or "N/A"),
            proposed_primary_outcome=_tag("proposed_primary_outcome", primary_outcome or ""),
            route_change=_tag("route_change", "NO_CHANGE"),
            proposed_route=_tag("proposed_route", ""),
            sample_size_direction=_tag("sample_size_direction", "SIMILAR"),
            design_structure=_tag("design_structure", "OTHER"),
            summary=_tag("summary") or response.strip()
        )
    
    # ========================================================================
    # STEP 3: TRADE-OFF ANALYSIS (SAFETY-FIRST)
    # ========================================================================

    def _analyze_dosage_tradeoff_safety(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        dosage_assessment: DosageAssessment,
        ae_profile: AdverseEventProfile,
        dosage_gap: Optional[str]
    ) -> TradeOffAnalysis:
        """
        Explicit LLM-based trade-off analysis for DOSAGE (SAFETY focus).
        Ported from efficacy _analyze_dosage_tradeoff_efficacy (UNGATED --
        runs in both wo_mem and pool-on). Inverts efficacy's semantic: for
        safety, EXCESSIVE/BORDERLINE -> MODIFY (reduce exposure), APPROPRIATE
        -> KEEP. Makes dosage a first-class tradeoff with full reasoning
        visible in the reasoning chain, rather than a conditional auto-add.
        """

        dosage = trial_data.get('dosage', 'Not specified')
        dosage_text = dosage if len(dosage) <= 1000 else dosage[:1000] + "..."

        primary_tox = ae_profile.primary_toxicity.get('event', 'toxicity') if ae_profile.primary_toxicity else 'toxicity'
        tox_grade = ae_profile.primary_toxicity.get('grade', '?') if ae_profile.primary_toxicity else '?'
        tox_incidence = ae_profile.primary_toxicity.get('incidence', '?') if ae_profile.primary_toxicity else '?'
        ae_root_cause = ae_profile.root_cause_hypothesis or "Not specified"

        prompt = f"""Analyze DOSAGE trade-offs for SAFETY failure (not efficacy).

<current_dosage>{dosage_text}</current_dosage>

<dosage_assessment>
Classification: {dosage_assessment.classification}
Reasoning: {dosage_assessment.reasoning}
Suggested reduction: {dosage_assessment.suggested_reduction}
</dosage_assessment>

<adverse_event_profile>
Primary toxicity: {primary_tox} (grade {tox_grade}, incidence {tox_incidence})
Mechanism consistency: {ae_profile.mechanism_consistency}
Root cause hypothesis: {ae_root_cause}
</adverse_event_profile>

<context>
Mechanism: {trial_context.mechanism_of_action}
Phase: {trial_context.phase}
Dosage Gap: {dosage_gap if dosage_gap else "None identified"}
</context>

<task>
For SAFETY failures, analyze the FULL REGIMEN from safety lens (not just dose magnitude):

The "dosage" field encodes the complete treatment regimen: dose magnitude, route, frequency,
schedule, and treatment paradigm. All of these are modifiable and may contribute to toxicity.

1. RECOMMENDATION:
   - If EXCESSIVE on ANY dimension (dose magnitude, frequency, schedule, paradigm) → MODIFY (reduce exposure)
   - If BORDERLINE and primary toxicity is dose-related → MODIFY
   - If APPROPRIATE across all dimensions → KEEP (toxicity likely not dose-driven)

   Consider these modification dimensions independently:
   a) Dose magnitude (reduce within therapeutic window)
   b) Route of administration (switch to route with lower systemic exposure)
   c) Dosing frequency/schedule (less frequent, lower loading, shorter duration)
   d) Treatment paradigm (sequence/spacing with concomitant therapies to reduce overlap)
   e) Dose range across arms (cap high-dose arm, narrow range)

2. IMPACTS (use symbols: --, -, 0, +, ++):
   - EFFICACY_SIGNAL: Will dose reduction sacrifice response? (negative = worse)
   - ENROLLMENT: Effect on pool size
   - SAFETY: Toxicity reduction (positive = safer)
   - MECHANISM_ALIGNMENT: Does modification align with PK/PD and toxicity mechanism?

3. CONFIDENCE:
   - High (0.80-0.90) if clear PK/PD-toxicity data supports change
   - Medium (0.65-0.79) if moderate AE-mechanism linkage
   - Low (<0.65) if toxicity unlikely dose-driven

4. REASONING (2-3 sentences):
   - Why MODIFY or KEEP? Which regimen dimension needs change?
   - Expected toxicity reduction (quantify if possible)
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
<reasoning>[2-3 sentences with safety focus and FEASIBILITY encoding]</reasoning>
</dosage_tradeoff>
</output_format>"""

        response = self.llm.chat(prompt)

        try:
            recommendation = re.search(r'<recommendation>(.*?)</recommendation>', response).group(1).strip()
            efficacy_signal = re.search(r'<efficacy_signal>(.*?)</efficacy_signal>', response).group(1).strip()
            enrollment = re.search(r'<enrollment>(.*?)</enrollment>', response).group(1).strip()
            safety = re.search(r'<safety>(.*?)</safety>', response).group(1).strip()
            mechanism = re.search(r'<mechanism_alignment>(.*?)</mechanism_alignment>', response).group(1).strip()
            confidence = float(re.search(r'<confidence>(.*?)</confidence>', response).group(1).strip())
            reasoning = re.search(r'<reasoning>(.*?)</reasoning>', response, re.DOTALL).group(1).strip()
        except Exception as e:
            print(f"  [WARNING] Failed to parse dosage tradeoff: {e}")
            is_risky = dosage_assessment.classification in ("EXCESSIVE", "BORDERLINE")
            recommendation = "MODIFY" if is_risky else "KEEP"
            efficacy_signal = "-" if is_risky else "0"
            enrollment = "0"
            safety = "++" if is_risky else "0"
            mechanism = "ALIGNED"
            confidence = 0.75 if is_risky else 0.60
            reasoning = (
                f"Dosage {dosage_assessment.classification}. {dosage_assessment.reasoning} "
                f"Suggested: {dosage_assessment.suggested_reduction}. "
                f"Expected reduction in {primary_tox}. "
                f"FEASIBILITY: Time: 1-3mo; Burden: LOW; Cost: 1.0x"
            )

        return TradeOffAnalysis(
            aspect_name="dosage",
            aspect_index=None,
            enrollment_impact=enrollment,
            efficacy_signal_impact=efficacy_signal,
            safety_risk_impact=safety,
            mechanism_alignment=mechanism,
            net_recommendation=recommendation,
            confidence=confidence,
            reasoning=reasoning
        )

    def _analyze_tradeoffs_safety(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        classification: List[CriterionClassification],
        ae_profile: AdverseEventProfile,
        dosage_assessment: DosageAssessment,
        mechanism_analysis: str,
        missing_exclusions: List[str],
        dosage_gap: Optional[str],
        global_pool=None
    ) -> List[TradeOffAnalysis]:
        """STEP 3: Safety-first trade-off analysis."""

        failure_reason = trial_data.get('failure_reason', '')
        dosage = trial_data.get('dosage', 'Not specified')
        dosage_text = dosage if len(dosage) <= 1000 else dosage[:1000] + "..."

        tradeoffs: List[TradeOffAnalysis] = []

        # DOSAGE is analyzed explicitly (first-class tradeoff, UNGATED).
        # Replaces the old conditional auto-add: dosage now gets LLM-driven
        # reasoning that reflects EXCESSIVE/BORDERLINE/APPROPRIATE semantics
        # directly. Prepended so downstream code sees it before eligibility.
        print(f"\n  [NEW] Analyzing DOSAGE trade-off explicitly...")
        dosage_tradeoff = self._analyze_dosage_tradeoff_safety(
            trial_data, trial_context, dosage_assessment, ae_profile, dosage_gap
        )
        tradeoffs.append(dosage_tradeoff)
        print(f"  [{dosage_tradeoff.net_recommendation}] dosage (conf={dosage_tradeoff.confidence:.2f}): {dosage_tradeoff.reasoning[:60]}...")

        for c in classification:
            tradeoff = self._apply_safety_decision_rules(
                c, trial_context, failure_reason, ae_profile, global_pool=global_pool
            )
            tradeoffs.append(tradeoff)
            print(f"  [{tradeoff.net_recommendation}] {c.aspect_name}[{c.aspect_index}]: {tradeoff.reasoning[:60]}...")

        if missing_exclusions:
            print(f"\n  [AUTO-ADD] Injecting {len(missing_exclusions)} missing safety exclusions from Step 2")
            for missing_ex in missing_exclusions:
                exclusion_tradeoff = TradeOffAnalysis(
                    aspect_name="eligibility/exclusion_criteria",
                    aspect_index=None,
                    enrollment_impact="--",
                    efficacy_signal_impact="0",
                    safety_risk_impact="++",
                    mechanism_alignment="ESSENTIAL",
                    net_recommendation="ADD",
                    confidence=0.90,
                    reasoning=f"CRITICAL safety gap detected in Step 2. Missing exclusion: {missing_ex}. Based on adverse event profile ({ae_profile.primary_toxicity.get('event', 'toxicity')}), this exclusion is essential to prevent recurrence."
                )
                tradeoffs.append(exclusion_tradeoff)
                print(f"  [ADD] eligibility/exclusion_criteria[NEW]: {missing_ex[:60]}...")

        return tradeoffs
    
    def _apply_safety_decision_rules(
        self,
        classification: CriterionClassification,
        trial_context: TrialContext,
        failure_reason: str,
        ae_profile: AdverseEventProfile,
        global_pool=None
    ) -> TradeOffAnalysis:
        """Apply safety-first decision tree."""

        primary_cat = classification.primary_category
        pb_score = classification.participation_barrier_score
        se_score = classification.safety_exclusion_score

        if primary_cat == "SAFETY_EXCLUSION" and se_score >= 0.8:
            net_recommendation = "KEEP"
            confidence = 0.95
        elif primary_cat == "PARTICIPATION_BARRIER" and pb_score >= 0.7:
            net_recommendation = "DELETE"
            confidence = 0.80
        elif primary_cat == "SAFETY_EXCLUSION" and self._is_vague(classification.criterion_text):
            net_recommendation = "MODIFY"
            confidence = 0.85
        elif primary_cat == "SELECTION_CRITERION":
            net_recommendation = "KEEP"
            confidence = 0.70
        else:
            net_recommendation = "KEEP"
            confidence = 0.60

        # ================================================================
        # POOL ROI CALIBRATION (soft, keyword-gated). Pool-mode only.
        # Ported from agents_efficacy/Analysis_Agent.py:1800-1829.
        # Channels pool knowledge -- "category C on aspect_type T with action
        # MODIFY has historical ROI X" -- into Step 3 decisions. Safety rails:
        #   1. global_pool is not None and has patterns (no-op for wo_mem)
        #   2. has_signal: some Step-1 score >= 0.3
        #   3. keyword-match criterion text to a pool category
        #   4. matching pool pattern must have sample_count>=5 and eff>0.008
        #
        # Clinical-soundness guard: confidence < 0.90 protects the strong
        # SAFETY_EXCLUSION rule (se>=0.8 -> KEEP 0.95) from being overridden.
        # Other KEEPs (SELECTION_CRITERION 0.70, default 0.60) remain eligible
        # -- the Validator still guards against unsafe modifications.
        # Pool-cal NEVER overrides DELETE (PARTICIPATION_BARRIER) rule.
        # ================================================================
        pool_calibrated_flag = False
        if global_pool is not None and getattr(global_pool, "patterns", None):
            has_signal = (classification.participation_barrier_score >= 0.3
                          or classification.safety_exclusion_score >= 0.3
                          or classification.selection_criterion_score >= 0.3
                          or classification.enrichment_criterion_score >= 0.3)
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

        impacts_reasoning = self._get_impacts_and_reasoning_safety(
            classification, net_recommendation, trial_context, failure_reason, ae_profile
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
        # Attach pool-calibration flag as dynamic attr (not a dataclass field)
        # so serialization/deserialization is unchanged for wo_mem.
        tradeoff._pool_calibrated_flag = pool_calibrated_flag
        return tradeoff
    
    def _is_vague(self, criterion_text: str) -> bool:
        """Check if criterion uses vague language."""
        vague_terms = ["severe", "serious", "investigator feels", "may increase risk", "might", "clinically significant"]
        criterion_lower = criterion_text.lower()
        return any(term in criterion_lower for term in vague_terms)
    
    def _get_impacts_and_reasoning_safety(
        self,
        classification: CriterionClassification,
        recommendation: str,
        trial_context: TrialContext,
        failure_reason: str,
        ae_profile: AdverseEventProfile
    ) -> Dict:
        """LLM provides impacts and reasoning (safety-focused)."""
        
        ae_summary = f"{ae_profile.primary_toxicity.get('event', 'toxicity')} (Grade {ae_profile.primary_toxicity.get('grade', '?')}, {ae_profile.primary_toxicity.get('incidence', '?')})"
        
        prompt = f"""Assess impact of {recommendation} action on this criterion (SAFETY FOCUS).

Criterion: [{classification.primary_category}] {classification.criterion_text[:100]}
Context: {trial_context.mechanism_of_action}, {failure_reason}
Adverse Events: {ae_summary}

If {recommendation}:
1. SAFETY RISK: [--,-,0,+,++] Will this reduce adverse events?
2. Enrollment impact: [--,-,0,+,++] Pool size change
3. Efficacy signal: [--,-,0,+,++] Detection ability
4. Mechanism alignment: [ESSENTIAL, ALIGNED, NEUTRAL, MISALIGNED]
5. Reasoning: Why {recommendation}? Focus on safety impact. (2 sentences, quantify if possible)

<output_format>
<impacts>
<safety>++</safety>
<enrollment>-</enrollment>
<efficacy>0</efficacy>
<mechanism>ALIGNED</mechanism>
<reasoning>[2 sentences focusing on safety impact, quantify reduction in adverse events if possible]</reasoning>
</impacts>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        try:
            safety = re.search(r'<safety>(.*?)</safety>', response).group(1).strip()
            enrollment = re.search(r'<enrollment>(.*?)</enrollment>', response).group(1).strip()
            efficacy = re.search(r'<efficacy>(.*?)</efficacy>', response).group(1).strip()
            mechanism = re.search(r'<mechanism>(.*?)</mechanism>', response).group(1).strip()
            reasoning = re.search(r'<reasoning>(.*?)</reasoning>', response, re.DOTALL).group(1).strip()
            return {
                'safety': safety,
                'enrollment': enrollment,
                'efficacy': efficacy,
                'mechanism': mechanism,
                'reasoning': reasoning
            }
        except Exception:
            return {
                'safety': '0',
                'enrollment': '0',
                'efficacy': '0',
                'mechanism': 'NEUTRAL',
                'reasoning': f'Decision rule applied: {recommendation}'
            }
    
    # ========================================================================
    # DESIGN PIVOTS → TRADEOFFS (NEW)
    # ========================================================================
    
    def _design_pivots_to_tradeoffs(
        self,
        design_pivots: DesignPivots,
        trial_context: TrialContext,
        ae_profile: AdverseEventProfile
    ) -> List[TradeOffAnalysis]:
        """Convert high-level design pivots into TradeOffAnalysis entries."""
        
        tradeoffs: List[TradeOffAnalysis] = []
        
        # Primary outcome / endpoint pivot
        if design_pivots.proposed_primary_outcome:
            net_recommendation = "MODIFY" if design_pivots.trial_type in ["PK_SAFETY", "DOSE_FINDING"] else "KEEP"
            safety_impact = "++" if design_pivots.endpoint_family == "PK_SAFETY" else "+"
            enrollment_impact = "-"
            efficacy_impact = "0"
            reasoning = (
                f"Pivoting the primary outcome to '{design_pivots.proposed_primary_outcome}' aligns the trial "
                f"with a {design_pivots.trial_type} orientation and directly targets the observed risk profile "
                f"({ae_profile.primary_toxicity.get('event', 'toxicity')}). Emphasizing PK and safety parameters "
                f"clarifies exposure–toxicity relationships and reduces the chance of repeating serious adverse events, "
                f"while moving symptom endpoints to secondary or exploratory status when appropriate."
            )
            tradeoffs.append(
                TradeOffAnalysis(
                    aspect_name="target_primary_outcome",
                    aspect_index=None,
                    enrollment_impact=enrollment_impact,
                    efficacy_signal_impact=efficacy_impact,
                    safety_risk_impact=safety_impact,
                    mechanism_alignment="ALIGNED",
                    net_recommendation=net_recommendation,
                    confidence=0.9 if net_recommendation == "MODIFY" else 0.7,
                    reasoning=reasoning
                )
            )
        
        # Surgical / care model pivot
        if design_pivots.surgical_model_change in ["CONSIDER_ALTERNATIVE_MODEL", "RECOMMEND_CHANGE"] \
           and design_pivots.proposed_surgical_model:
            net_recommendation = "MODIFY"
            safety_impact = "++"
            enrollment_impact = "-"
            efficacy_impact = "0"
            reasoning = (
                f"Changing the procedural or care model from '{trial_context.index_surgical_model}' "
                f"to '{design_pivots.proposed_surgical_model}' is expected to create a cleaner, lower-noise context "
                f"for evaluating exposure and safety. This reduces background variability and confounders, making it "
                f"easier to attribute serious adverse events to the intervention versus the setting."
            )
            tradeoffs.append(
                TradeOffAnalysis(
                    aspect_name="surgical_model",
                    aspect_index=None,
                    enrollment_impact=enrollment_impact,
                    efficacy_signal_impact=efficacy_impact,
                    safety_risk_impact=safety_impact,
                    mechanism_alignment="ALIGNED",
                    net_recommendation=net_recommendation,
                    confidence=0.85,
                    reasoning=reasoning
                )
            )
        
        # Route pivot
        if design_pivots.route_change in ["CONSIDER_ALTERNATIVE_ROUTE", "RECOMMEND_ROUTE_CHANGE"] \
           and design_pivots.proposed_route:
            net_recommendation = "MODIFY"
            safety_impact = "++"
            enrollment_impact = "0"
            efficacy_impact = "0"
            reasoning = (
                f"Shifting the route or delivery focus toward '{design_pivots.proposed_route}' is intended to reduce "
                f"systemic exposure and mitigate the primary toxicity ({ae_profile.primary_toxicity.get('event', 'toxicity')}). "
                f"This should lower the frequency and severity of organ-specific adverse events while preserving the "
                f"mechanistic rationale of the intervention."
            )
            tradeoffs.append(
                TradeOffAnalysis(
                    aspect_name="route_of_administration",
                    aspect_index=None,
                    enrollment_impact=enrollment_impact,
                    efficacy_signal_impact=efficacy_impact,
                    safety_risk_impact=safety_impact,
                    mechanism_alignment="ALIGNED",
                    net_recommendation=net_recommendation,
                    confidence=0.85,
                    reasoning=reasoning
                )
            )
        
        return tradeoffs
    
    # ========================================================================
    # STEP 4: PRIORITIZE WITH SAFETY CONSTRAINTS
    # ========================================================================
    
    def _prioritize_actions_safety(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        ae_profile: AdverseEventProfile,
        tradeoff_analysis: List[TradeOffAnalysis],
        prev_rules: Optional[Dict],
        design_pivots: Optional[DesignPivots] = None
    ) -> str:
        """STEP 4: Prioritize actions with SAFETY-FIRST constraints."""
        
        failure_reason = trial_data.get('failure_reason', '')
        
        tradeoff_summary = []
        for t in tradeoff_analysis:
            idx_str = str(t.aspect_index) if t.aspect_index is not None else "ADD/SCALAR"
            tradeoff_summary.append(
                f"[{t.net_recommendation}] {t.aspect_name}[{idx_str}] (conf={t.confidence:.2f})\n"
                f"  SAFETY: {t.safety_risk_impact} | Enrollment: {t.enrollment_impact} | "
                f"Efficacy: {t.efficacy_signal_impact} | Mechanism: {t.mechanism_alignment}\n"
                f"  Reasoning: {t.reasoning}"
            )
        tradeoff_section = "\n\n".join(tradeoff_summary)
        
        ae_summary = f"""PRIMARY TOXICITY: {ae_profile.primary_toxicity.get('event', 'N/A')} (Grade {ae_profile.primary_toxicity.get('grade', '?')}, {ae_profile.primary_toxicity.get('incidence', '?')}, {ae_profile.primary_toxicity.get('priority', '?')} priority)
ORGAN: {ae_profile.primary_toxicity.get('organ_system', 'Unknown')}
ROOT CAUSE: {ae_profile.root_cause_hypothesis}"""
        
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
</previous_iteration_learnings>
"""
                print(f"  [ITERATION] Injected learnings from iteration {prev_rules.get('iteration', 1)}")
        
        if design_pivots is None:
            design_pivots = DesignPivots(
                trial_type="KEEP_CURRENT",
                endpoint_family=trial_context.primary_endpoint_type or "MIXED",
                dose_regimen_direction="SIMILAR",
                surgical_model_change="NO_CHANGE",
                proposed_surgical_model=trial_context.index_surgical_model,
                proposed_primary_outcome=trial_data.get('target_primary_outcome', ''),
                summary="No explicit design pivot proposed."
            )
        
        design_context = f"""
<design_pivots>
<trial_type>{design_pivots.trial_type}</trial_type>
<endpoint_family>{design_pivots.endpoint_family}</endpoint_family>
<dose_regimen_direction>{design_pivots.dose_regimen_direction}</dose_regimen_direction>
<surgical_model_change>{design_pivots.surgical_model_change}</surgical_model_change>
<proposed_surgical_model>{design_pivots.proposed_surgical_model}</proposed_surgical_model>
<route_change>{design_pivots.route_change}</route_change>
<proposed_route>{design_pivots.proposed_route}</proposed_route>
<sample_size_direction>{design_pivots.sample_size_direction}</sample_size_direction>
<design_structure>{design_pivots.design_structure}</design_structure>
<proposed_primary_outcome>{design_pivots.proposed_primary_outcome}</proposed_primary_outcome>
<summary>{design_pivots.summary}</summary>
</design_pivots>
"""
        
        prompt = f"""Prioritize actions for SAFETY failure. Max {self.max_aspects} modifications.

Context: {failure_reason}, {trial_context.mechanism_of_action}

<adverse_event_context>
{ae_summary}
</adverse_event_context>

{design_context}
{iteration_context}Recommendations:
{tradeoff_section}

<safety_first_rules>
When ranking actions under safety-driven redesign:

- Prioritize changes that directly address the primary safety concern.
- If the redesign requires a shift in trial type, primary endpoints, or care/procedural model, integrate these explicitly.
- Eligibility modifications that reduce risk should be considered essential when they align with the identified failure mechanism.
- When dosage must be altered, state whether the resulting regimen becomes simpler or more complex.
- When route or delivery are altered to reduce systemic exposure, treat this as a high-impact action.
- Improvements that produce meaningful reductions in adverse event rates should be emphasized even if enrollment becomes more restrictive or the design becomes smaller and more intensive.
</safety_first_rules>

Write 5–7 sentences addressing:

1. The primary safety issue and how it affects high-level design decisions.
2. Whether the redesign requires changes to the trial type, primary outcomes, care/procedural model, route, or sample size.
3. Which eligibility and dosage adjustments are needed to support the design changes.
4. Whether the new dosing and route structure is simpler or more complex than the original, and whether the design becomes more PK/safety-focused or remains a larger efficacy trial.
5. A quantitative estimate of how the proposed modifications improve safety.
6. Expected trade-offs between enrollment and safety.
7. How broadly applicable the redesign principles are to similar studies.

<output_format>
<prioritization>
[5–7 sentences produced under the rules above]
</prioritization>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        match = re.search(r'<prioritization>(.*?)</prioritization>', response, re.DOTALL)
        prioritization = match.group(1).strip() if match else response.strip()
        
        return prioritization
    
    # ========================================================================
    # STEP 5: SYNTHESIZE ANALYSIS (WITH GLOBAL POOL WARM-START - NEW)
    # ========================================================================
    
    def _synthesize_analysis_safety(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        ae_profile: AdverseEventProfile,
        tradeoff_analysis: List[TradeOffAnalysis],
        prioritization: str,
        design_pivots: Optional[DesignPivots] = None,
        global_pool=None  # NEW PARAMETER
    ) -> str:
        """STEP 5: Synthesize safety failure analysis with quantification + global pool warm-start."""
        
        failure_reason = trial_data.get('failure_reason', '')
        
        delete_count = sum(1 for t in tradeoff_analysis if t.net_recommendation == "DELETE")
        modify_count = sum(1 for t in tradeoff_analysis if t.net_recommendation == "MODIFY")
        add_count = sum(1 for t in tradeoff_analysis if t.net_recommendation == "ADD")
        keep_count = sum(1 for t in tradeoff_analysis if t.net_recommendation == "KEEP")
        dosage_modified = any(t.aspect_name == "dosage" and t.net_recommendation == "MODIFY" for t in tradeoff_analysis)
        
        ae_summary = f"{ae_profile.primary_toxicity.get('event', 'toxicity')} (Grade {ae_profile.primary_toxicity.get('grade', '?')}, {ae_profile.primary_toxicity.get('incidence', '?')})"
        
        if design_pivots is None:
            design_pivots = DesignPivots(
                trial_type="KEEP_CURRENT",
                endpoint_family=trial_context.primary_endpoint_type or "MIXED",
                dose_regimen_direction="SIMILAR",
                surgical_model_change="NO_CHANGE",
                proposed_surgical_model=trial_context.index_surgical_model,
                proposed_primary_outcome=trial_data.get('target_primary_outcome', ''),
                summary="No explicit design pivot proposed."
            )
        
        # NEW: Build global context if global_pool provided
        global_context = ""
        if global_pool:
            warmstart = global_pool.get_warmstart_injection(
                llm_agent=self.llm,
                task_type="safety",
                top_k=3
            )
            if warmstart:
                global_context = f"\n<cross_trial_patterns>\n{warmstart}\n</cross_trial_patterns>\n"
        
        prompt = f"""Synthesize SAFETY failure analysis (4-6 sentences with QUANTIFICATION).

Failure: {failure_reason}, Mechanism: {trial_context.mechanism_of_action}
Primary Adverse Event: {ae_summary}
Root Cause: {ae_profile.root_cause_hypothesis}

Counts: DELETE={delete_count}, MODIFY={modify_count}, ADD={add_count}, KEEP={keep_count}
Dosage Modified: {dosage_modified}

Design Pivot:
- Trial_type: {design_pivots.trial_type}
- Endpoint_family: {design_pivots.endpoint_family}
- Dose_regimen_direction: {design_pivots.dose_regimen_direction}
- Surgical_model_change: {design_pivots.surgical_model_change}
- Proposed_surgical_model: {design_pivots.proposed_surgical_model}
- Route_change: {design_pivots.route_change}
- Proposed_route: {design_pivots.proposed_route}
- Sample_size_direction: {design_pivots.sample_size_direction}
- Design_structure: {design_pivots.design_structure}
- Proposed_primary_outcome: {design_pivots.proposed_primary_outcome}

Priority narrative: {prioritization}
{global_context}
<output_format>
<synthesis>
Include the following elements in a coherent 4–6 sentence summary:

1. Identify the main safety concern, including its severity and estimated frequency.
2. Explain the underlying cause in terms of dosage structure, eligibility structure, route or setting, or higher-level design issues.
3. Describe the key modifications that directly address the problem, including:
   - adjustments to eligibility criteria,
   - changes in trial-level structure or primary outcomes,
   - changes in procedural or care models and route of administration when relevant,
   - dosage alterations with an explicit note on whether the revised regimen is simpler or more complex,
   - and whether the design becomes smaller and more PK/safety-focused or remains a larger efficacy-oriented study.
4. Provide a quantitative estimate of how the redesign reduces risk or improves study performance.
5. Summarize trade-offs such as reduced enrollment or increased operational burden.
6. Describe uncertainties and how transferable the redesign principles are to similar trials.

</synthesis>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        match = re.search(r'<synthesis>(.*?)</synthesis>', response, re.DOTALL)
        synthesis = match.group(1).strip() if match else response.strip()
        
        return synthesis
    
    # ========================================================================
    # STEP 6: SELECT ASPECTS (WITH ASPECT COVERAGE FILTERING - NEW)
    # ========================================================================
    
    def _select_aspects_from_tradeoffs(
        self,
        tradeoff_analysis: List[TradeOffAnalysis],
        trial_data: Dict,
        prev_rules: Optional[Dict] = None,
        iteration: int = 1
    ) -> List[Aspect]:
        """STEP 6: Select top aspects with aspect coverage filtering and exploration bonus."""

        # Cumulative-selected set across ALL prior iterations (pool-mode only).
        # wo_mem path: prev_rules has no "cumulative_selected" key -> empty set
        # -> rotation path below is inert. Ported from
        # agents_efficacy/Analysis_Agent.py:2244-2248.
        cumulative_selected_keys = set()
        if self._has_global_pool and prev_rules and "cumulative_selected" in prev_rules:
            for ex in prev_rules["cumulative_selected"]:
                cumulative_selected_keys.add((ex["aspect_name"], ex.get("aspect_index")))

        # ============================================================
        # RANDOM KEEP->MODIFY EXPLORATION PROBE (pool mode, iter>=2).
        # Ported from agents_efficacy/Analysis_Agent.py:2265-2295.
        # With Step-1 classifications cached, Step-3 produces an identical
        # actionable set every iter; cumulative_selected fills up fast and
        # rotation's novel pool collapses. Inject iter-varying novelty by
        # promoting 1-2 KEEP tradeoffs (with aspect_index, conf<0.90) to
        # MODIFY at conf=0.55 -- below rule-derived MODIFYs but above default
        # KEEP 0.60, so the probe is real without steamrolling legitimate
        # picks. The conf<0.90 guard protects SAFETY_EXCLUSION strong-KEEP
        # (se>=0.8 -> KEEP 0.95) which must stay pure.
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
                    t.confidence = 0.55
                    t.reasoning = (
                        f"[Exploration probe, iter{iteration}] Try modifying this "
                        f"criterion (e.g., narrow threshold, tighten timing window, "
                        f"add safety qualifier) to diversify the safety-optimization search."
                    )
                    print(f"  [RAND-PROMOTE] iter{iteration} {t.aspect_name}[{t.aspect_index}] "
                          f"({old_rec} {old_conf:.2f}) -> (MODIFY 0.55)")

        # Build ban list from prev_rules
        banned_keys = set()
        if prev_rules and "aspect_coverage" in prev_rules:
            for ban in prev_rules["aspect_coverage"].get("banned_aspects", []):
                key = (ban["aspect_name"], ban.get("aspect_index"), ban["action_type"])
                banned_keys.add(key)
                idx_str = str(ban.get("aspect_index")) if ban.get("aspect_index") is not None else "ADD/SCALAR"
                print(f"  [BAN LIST] Filtering out: {ban['aspect_name']}[{idx_str}][{ban['action_type']}]")

        # Build explored set
        explored_keys = set()
        if prev_rules and "aspect_coverage" in prev_rules:
            for ex in prev_rules["aspect_coverage"].get("explored_aspects", []):
                key = (ex["aspect_name"], ex.get("aspect_index"))
                explored_keys.add(key)

        # Filter for actionable recommendations (not KEEP) and not banned
        actionable = []
        for t in tradeoff_analysis:
            if t.net_recommendation == "KEEP":
                continue
            
            # Check if banned
            key = (t.aspect_name, t.aspect_index, t.net_recommendation)
            if key in banned_keys:
                idx_str = str(t.aspect_index) if t.aspect_index is not None else "ADD/SCALAR"
                print(f"  [BANNED] Skipping {t.aspect_name}[{idx_str}][{t.net_recommendation}] - all augmentations failed previously")
                continue
            
            # Apply confidence penalties for explored aspects (LIST aspects only)
            if prev_rules and "aspect_coverage" in prev_rules and t.aspect_index is not None:
                for ex in prev_rules["aspect_coverage"].get("explored_aspects", []):
                    if (ex["aspect_name"] == t.aspect_name and 
                        ex.get("aspect_index") == t.aspect_index):
                        old_confidence = t.confidence
                        t.confidence = max(0.0, t.confidence - 0.3)
                        print(f"  [EXPLORED] Penalty: {t.aspect_name}[{t.aspect_index}]: {old_confidence:.2f} → {t.confidence:.2f}")
                        break
            
            # Apply exploration bonus for unexplored aspects (LIST aspects only)
            if t.aspect_index is not None:  # Skip ADD/string aspects
                aspect_key = (t.aspect_name, t.aspect_index)
                if aspect_key not in explored_keys:
                    old_confidence = t.confidence
                    t.confidence = min(1.0, t.confidence + 0.15)
                    print(f"  [UNEXPLORED] Bonus: {t.aspect_name}[{t.aspect_index}]: {old_confidence:.2f} → {t.confidence:.2f}")
            
            actionable.append(t)
        
        # Sort by safety priority (safety score primary, confidence secondary)
        def safety_priority_score(t: TradeOffAnalysis):
            safety_map = {'++': 5, '+': 4, '0': 3, '-': 2, '--': 1}
            safety_score = safety_map.get(t.safety_risk_impact, 3)
            return (safety_score, t.confidence)

        actionable.sort(key=safety_priority_score, reverse=True)

        # ============================================================
        # BASE SELECTION (size = max_aspects).
        #   wo_mem / iter1 pool:   top-max_aspects by safety priority (vanilla).
        #   iter>=2 pool with cumulative_selected: rotation reserves
        #     ceil(max_aspects * 0.6) slots for aspects never picked in any
        #     prior iter. Ported from agents_efficacy/Analysis_Agent.py:2411-2425.
        # Sort-key preserved: novel/revisit lists stay in safety-priority order.
        # ============================================================
        if self._has_global_pool and iteration >= 2 and cumulative_selected_keys:
            novel = [t for t in actionable
                     if (t.aspect_name, t.aspect_index) not in cumulative_selected_keys]
            revisit = [t for t in actionable
                       if (t.aspect_name, t.aspect_index) in cumulative_selected_keys]
            novel_target = int(np.ceil(self.max_aspects * 0.6))
            novel_slots = min(len(novel), novel_target)
            revisit_slots = self.max_aspects - novel_slots
            selected = novel[:novel_slots] + revisit[:max(0, revisit_slots)]
            print(f"  [ROTATION] iter{iteration}: cumulative_selected={len(cumulative_selected_keys)}, "
                  f"novel={novel_slots}/{novel_target} mandatory + revisit={min(len(revisit), revisit_slots)} "
                  f"(novel pool size={len(novel)})")
        else:
            selected = actionable[:self.max_aspects]
        
        aspects: List[Aspect] = []
        
        for t in selected:
            aspect_config = self.config.get_aspect_config(t.aspect_name)
            if aspect_config is None:
                print(f"  [WARNING] Unknown aspect: {t.aspect_name}, skipping")
                continue
            
            aspect_type = aspect_config.aspect_type
            original_value = extract_aspect_value(trial_data, aspect_config, t.aspect_index)
            
            if t.net_recommendation == "ADD" and aspect_type == "string":
                original_value = "N/A"
            
            if t.confidence >= 0.8:
                impact_level = "MAJOR"
            elif t.confidence >= 0.6:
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
            print(f"  ✓ Selected: [{t.net_recommendation}] {t.aspect_name}[{idx_str}] (conf={t.confidence:.2f}, safety={t.safety_risk_impact})")
        
        return aspects
    
    # ========================================================================
    # CSV VALIDATION (UNCHANGED)
    # ========================================================================
    
    # [Keeping _load_csv_criteria, _find_matching_index, _validate_aspects_against_csv 
    #  from document 7 - no changes needed]
    
    # ========================================================================
    # CSV VALIDATION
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
        """Validate aspects against CSV data (handles both list and string aspects)."""
        
        if not aspects:
            return []
        
        by_aspect_name: Dict[str, List[Aspect]] = {}
        for aspect in aspects:
            by_aspect_name.setdefault(aspect.aspect_name, []).append(aspect)
        
        validated: List[Aspect] = []
        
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
