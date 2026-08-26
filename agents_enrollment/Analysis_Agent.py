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
    TrialContext, CriterionClassification, TradeOffAnalysis, ReActReasoning
)


# Hard-coded path to verify against actual CSV
trial_test_df_path = os.path.join(project_root, 'data/clinicaltrial/csv/trial-failure-reason-identification/merge/all_phases_merged.csv')


# =============================================================================
# Global-memory-guided aspect expansion.
# When global_pool is enabled, the selection stage is allowed up to this many
# EXTRA aspect slots beyond `max_aspects`, but only for aspects the pool has
# explicitly calibrated (see `_apply_decision_rules` pool-calibration block).
# This is a hardcoded capability of the memory module, NOT a user-tunable config.
# =============================================================================
EXPLORE_EXTRA_ASPECT_FROM_MEM = 2

# Keyword dictionary used to guess a pool category for a criterion text.
# Only consulted when global_pool is provided; no effect on wo_mem runs.
# Covers exclusion-side keywords as well as inclusion-side ones: a dictionary
# leaning on age/BMI/weight alone leaves exclusion aspects unmatched, which
# blocks memory from reaching a large share of the winning aspects.
_CATEGORY_KEYWORDS = {
    "demographic":          ["age", "years", "weight", "kg", "bmi", "height", "body mass",
                             "male", "female", "gender", "pediatric", "adult", "elderly",
                             "menopaus", "childbearing",
                             # P1 additions (exclusion-side demographic)
                             "pregnan", "lactat", "contracept", "nursing", "fertil"],
    "procedural":           ["surgery", "surgical", "procedure", "visit", "screening",
                             "baseline", "washout", "biopsy", "imaging", "scan"],
    "vague_safety":         ["severe", "serious", "investigator", "may ", "might ",
                             "risk of", "judgment", "significant",
                             # P1 additions (exclusion-side safety)
                             "allergic", "hypersensitiv", "unable to", "unwilling",
                             "psychiatric", "compliance", "adverse"],
    "biomarker_enrichment": ["biomarker", "level", "score", "threshold", "count",
                             "ng/ml", "mg/dl", "positive for", ">=", "elevated"],
    "broad_medication":     ["medication", "drug", "therapy", "treatment", "antibiotic",
                             "anticoag", "steroid", "immunosuppress",
                             # P1 additions
                             "anticoagulant", "concurrent", "contraindicated",
                             "chemotherapy", "radiation"],
    "comorbidity":          ["history of", "diagnosis", "condition", "disease",
                             "infection", "hypertens", "diabetes", "cancer", "tumor",
                             # P1 additions (common exclusion co-occurrences)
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

# check file exist if not, raise error
if not os.path.exists(trial_test_df_path):
    raise FileNotFoundError(f"CSV file not found at path: {trial_test_df_path}, please run reTrial/data/clinicaltrial/preprocess.py first.")

class AnalysisAgent:
    """
    Domain-aware Analysis Agent with 6-step ReAct reasoning.
    
    ReAct Steps:
    0. Contextualize trial (phase, mechanism, endpoint)
    1. Classify criteria (multi-label with confidence)
    2. Mechanism alignment check + detect missing enrichment
    3. Trade-off analysis with hybrid decision rules + aspect coverage
    4. Synthesize with uncertainty
    5. Select aspects based on confidence + exploration bonus
    6. Validate against CSV
    """
    
    def __init__(self, llm_agent: LLMAgent, max_aspects: int = 3):
        self.llm = llm_agent
        self.agent_name = "AnalysisAgent"
        self.step_type = "analysis"
        self.max_aspects = max_aspects
        # Set per-call in execute() based on whether global_pool is provided.
        # Gates pool calibration, rotation, and memory-guided expansion.
        self._has_global_pool = False

    def execute(self, retrial_chain, prev_rules_path: Optional[str] = None,
                global_pool=None, iteration: int = 1):
        """Execute domain-aware ReAct analysis.

        New kwargs vs vanilla:
          - iteration: current iteration number; enables iter>=2 rotation
                       (no effect when global_pool is None).
        """
        # Record pool availability for downstream gating. wo_mem sets this False
        # and never enters any pool-specific branch.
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
        else:
            raise ValueError(f"Unsupported failure reason for analysis: {failure_reason}")
        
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
            print(f"  [CACHE] Saving trial context to cache")
            self._save_trial_context_to_cache(trial_context, cache_path)
        
        react_reasoning.step0_contextualize = json.dumps(trial_context.to_dict(), indent=2)
        retrial_chain.trial_context = trial_context
        
        print(f"Phase: {trial_context.phase}")
        print(f"Mechanism: {trial_context.mechanism_of_action}")
        print(f"Endpoint Type: {trial_context.primary_endpoint_type}")
        
        # STEP 1: Classify criteria (WITH CACHING)
        print(f"\n{'='*80}")
        print("STEP 1: CLASSIFY CRITERIA")
        print(f"{'='*80}")
        
        # Try to load from cache
        if cached_data and "classifications" in cached_data:
            print(f"  [CACHE] Loading cached classifications from: {cache_path}")
            classification = self._deserialize_classifications(cached_data["classifications"], input_data)
            print(f"  [CACHE] Loaded {len(classification)} cached classifications")
        else:
            print(f"  [LLM] No cached classifications found, calling LLM...")
            classification = self._classify_criteria(input_data, trial_context)
            print(f"  [CACHE] Saving classifications to cache")
            self._save_classifications_to_cache(classification, cache_path)
        
        react_reasoning.step1_classification = classification
        
        print(f"  Classified {len(classification)} criteria")
        
        # STEP 2: Mechanism alignment check + detect missing enrichment
        print(f"\n{'='*80}")
        print("STEP 2: MECHANISM ALIGNMENT CHECK")
        print(f"{'='*80}")
        
        mechanism_analysis, missing_enrichment = self._check_mechanism_alignment(
            input_data, trial_context, classification
        )
        react_reasoning.step2_mechanism_alignment = mechanism_analysis
        
        print(f"Mechanism Analysis:\n{mechanism_analysis[:200]}...")
        if missing_enrichment:
            print(f"\n[DETECTED] Missing enrichment criterion:")
            print(f"  {missing_enrichment[:150]}...")
        
        # STEP 3: Trade-off analysis with hybrid decision rules + aspect coverage
        print(f"\n{'='*80}")
        print("STEP 3: TRADE-OFF ANALYSIS (with aspect coverage)")
        print(f"{'='*80}")
        
        tradeoff_analysis = self._analyze_tradeoffs(
            input_data, trial_context, classification, mechanism_analysis, missing_enrichment,
            prev_rules=prev_rules, global_pool=global_pool,
        )
        react_reasoning.step3_tradeoff_analysis = tradeoff_analysis
        
        print(f"  Analyzed {len(tradeoff_analysis)} potential modifications")
        
        # STEP 4: Synthesize with uncertainty (simplified)
        print(f"\n{'='*80}")
        print("STEP 4: SYNTHESIZE FAILURE ANALYSIS")
        print(f"{'='*80}")
        
        synthesis = self._synthesize_analysis(
            input_data, trial_context, tradeoff_analysis, global_pool=global_pool
        )
        react_reasoning.step4_prioritization = synthesis  # Reuse field
        react_reasoning.step5_synthesis = synthesis
        retrial_chain.failure_analysis = synthesis
        retrial_chain.react_reasoning = react_reasoning
        
        print(f"\nSynthesis:\n{synthesis}")
        
        # STEP 5: Select aspects based on confidence + exploration bonus
        print(f"\n{'='*80}")
        print("STEP 5: SELECT ASPECTS (with exploration bonus)")
        print(f"{'='*80}")
        
        selected_aspects = self._select_aspects_from_tradeoffs(
            tradeoff_analysis, input_data, prev_rules=prev_rules, iteration=iteration,
        )
        
        # STEP 6: Validate against CSV
        print(f"\n{'='*80}")
        print("STEP 6: CSV VALIDATION")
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
                action_label += "[ADD]"
            print(f"  {action_label}")
        
        return validated_aspects
    
    # ========================================================================
    # CACHING HELPERS (NEW)
    # ========================================================================
    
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
    
    def _save_trial_context_to_cache(self, trial_context: TrialContext, cache_path: str):
        """Save trial context to unified cache file."""
        # Load existing cache or create new
        cached_data = self._load_cached_components(cache_path) or {}
        
        # Add trial context
        cached_data["trial_context"] = {
            "phase": trial_context.phase,
            "mechanism_of_action": trial_context.mechanism_of_action,
            "primary_endpoint_type": trial_context.primary_endpoint_type,
            "condition_severity": trial_context.condition_severity
        }
        
        # Update timestamp
        cached_data["timestamp"] = pd.Timestamp.now().isoformat()
        
        # Save
        with open(cache_path, 'w') as f:
            json.dump(cached_data, f, indent=2)
        
        print(f"  [CACHE] Saved trial context")
    
    def _deserialize_trial_context(self, context_dict: Dict) -> TrialContext:
        """Reconstruct TrialContext from cached dictionary."""
        return TrialContext(
            phase=context_dict.get("phase", "Unknown"),
            mechanism_of_action=context_dict.get("mechanism_of_action", "Unknown"),
            primary_endpoint_type=context_dict.get("primary_endpoint_type", "Unknown"),
            condition_severity=context_dict.get("condition_severity", "Unknown")
        )
    
    def _save_classifications_to_cache(
        self,
        classifications: List[CriterionClassification],
        cache_path: str
    ):
        """Save classifications to unified cache file."""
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
        
        # Update metadata
        cached_data["num_classifications"] = len(classifications)
        cached_data["timestamp"] = pd.Timestamp.now().isoformat()
        
        # Save
        with open(cache_path, 'w') as f:
            json.dump(cached_data, f, indent=2)
        
        print(f"  [CACHE] Saved {len(classifications)} classifications")
    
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
    
    # ========================================================================
    # STEP 0: CONTEXTUALIZE TRIAL
    # ========================================================================
    
    def _contextualize_trial(self, trial_data: Dict) -> TrialContext:
        """STEP 0: Extract trial characteristics for domain reasoning."""
        
        condition = trial_data.get('condition', '')
        intervention = trial_data.get('intervention/intervention_name', '')
        phase = trial_data.get('phase', 'Unknown')
        failure_reason = trial_data.get('failure_reason', '')
        summary = trial_data.get('summary', '')[:500]
        primary_outcome = trial_data.get('target_primary_outcome', 'Not specified')  # NEW: Added primary outcome
        
        prompt = f"""Extract trial context for domain reasoning.

<trial_info>
<phase>{phase}</phase>
<condition>{condition}</condition>
<intervention>{intervention}</intervention>
<primary_outcome>{primary_outcome}</primary_outcome>
<failure_reason>{failure_reason}</failure_reason>
<summary>{summary}</summary>
</trial_info>

<task>
Extract:
1. MECHANISM_OF_ACTION: How does the intervention work? (1 sentence)

2. PRIMARY_ENDPOINT_TYPE: What is being measured? Consider the stated primary outcome "{primary_outcome}".
Specify: measurement type (lab/score/time-to-event), baseline requirement needed to demonstrate change. (1-2 sentences)

3. CONDITION_SEVERITY: Acute or chronic? Severe or mild? (1 sentence)

4. STUDY_DESIGN_AND_LOGISTICS: Describe the study design and identify any logistical features that may affect recruitment. Consider:
   (a) What is the study design (RCT, open-label, single-arm, crossover, etc.)? Is there a control arm, and if so what does it receive?
   (b) How many distinct patient populations or cohorts must be enrolled simultaneously? Are there interdependencies between them?
   (c) What is the dosing regimen (frequency, route, duration)? How many clinic visits does it require?
   (d) At what point in the patient's clinical journey does enrollment occur? Does enrollment timing interact with standard clinical workflows?
   (e) Is there an established standard-of-care for this condition, and how does the trial design relate to it?
   (2-4 sentences)

Be specific to enable mechanism-alignment checking later.
Focus on what baseline patient characteristics are needed to demonstrate the primary outcome.
</task>

<output_format>
<context>
<mechanism_of_action>[mechanism]</mechanism_of_action>
<primary_endpoint_type>[endpoint with baseline requirements]</primary_endpoint_type>
<condition_severity>[severity, standard-of-care status, study design type and logistical features affecting enrollment]</condition_severity>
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
    # STEP 1: CLASSIFY CRITERIA
    # ========================================================================
    
    def _classify_criteria(
        self, 
        trial_data: Dict, 
        trial_context: TrialContext
    ) -> List[CriterionClassification]:
        """STEP 1: Multi-label classification with confidence scores."""
        
        incl_criteria = trial_data.get('eligibility/inclusion_criteria', [])
        excl_criteria = trial_data.get('eligibility/exclusion_criteria', [])
        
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
        
        prompt = f"""Classify eligibility criteria into 4 categories with confidence scores.

Context: {trial_context.phase}, {trial_context.mechanism_of_action}, measuring {trial_context.primary_endpoint_type}
Condition and design context: {trial_context.condition_severity}

Criteria to classify:
{criteria_section}

Categories:
1. PARTICIPATION_BARRIER: Criteria that deter willing, eligible patients from actually enrolling. Common sources include:
   - Administrative or timing requirements that create logistical friction (waiting periods, visit frequency, scheduling constraints)
   - Conflicts between study restrictions and what patients/investigators consider standard clinical practice
   - Requirements that the enrollment window fall at a point in the clinical workflow where compliance is difficult
   - Structural complexity that creates interdependencies across patient subgroups
   - Participation burden from the treatment regimen itself (visit frequency, administration complexity)
   Score based on the ACTUAL study design described in the context above. A barrier relevant to one study design may not apply to another.
   NOT: criteria that simply define who is eligible (e.g., "candidates for X surgery" defines a population, not a barrier)

2. SAFETY_EXCLUSION: Medical risks - allergies, drug interactions, severe conditions.

3. SELECTION_CRITERION: Defines WHO is eligible - disease type, procedure type, demographics.
   Example: defines the target population

4. ENRICHMENT_CRITERION: Selects likely responders - biomarkers, mechanism-aligned traits.

IMPORTANT scoring principles:
- Score each criterion against ALL four categories independently. The primary category is the highest-scoring one.
- When scoring PARTICIPATION_BARRIER, think about the criterion from the perspective of both the patient and the investigator. Would this criterion cause a willing, appropriate patient to not enroll, or cause an investigator to not refer patients?
- Consider whether the criterion interacts with standard clinical workflows in a way that creates friction.
- A criterion can be both a SELECTION_CRITERION and a PARTICIPATION_BARRIER if it defines a population that is inherently difficult to recruit.

For each criterion, assign scores [0-1] to ALL categories, pick PRIMARY (highest), give 1-sentence reason.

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
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse classifications
        classifications = []
        class_pattern = r'<classification aspect_name="(.*?)" index="(\d+)">(.*?)</classification>'
        matches = re.findall(class_pattern, response, re.DOTALL)
        
        for aspect_name, idx_str, content in matches:
            idx = int(idx_str)
            
            try:
                # Extract scores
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
                print(f"  [{primary_cat}] {aspect_name}[{idx}]: {reasoning[:60]}...")
            
            except Exception as e:
                print(f"  [WARNING] Failed to parse classification for {aspect_name}[{idx}]: {e}")
                continue
        
        return classifications
    
    # ========================================================================
    # STEP 2: MECHANISM ALIGNMENT CHECK + MISSING ENRICHMENT DETECTION
    # ========================================================================
    
    def _check_mechanism_alignment(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        classification: List[CriterionClassification]
    ) -> Tuple[str, Optional[str]]:
        """STEP 2: Check if criteria align with drug mechanism and detect missing enrichment."""
        
        failure_reason = trial_data.get('failure_reason', '')
        primary_outcome = trial_data.get('target_primary_outcome', 'Not specified')  # NEW: Added primary outcome
        
        # Extract failure-specific question
        failure_question = ""
        if "enroll" in failure_reason.lower():
            failure_question = """Think systematically about WHY enrollment failed. Work through these analytical layers:

LAYER 1 — INDIVIDUAL CRITERION BARRIERS:
Which specific criteria create the most friction for patients or investigators? Consider whether any criterion:
- Conflicts with how patients are normally managed in clinical practice
- Requires patients or investigators to deviate from established treatment workflows
- Imposes logistical burden (frequent visits, complex procedures, narrow scheduling windows)
- Is so restrictive that the qualifying population is impractically small

LAYER 2 — STRUCTURAL AND DESIGN BARRIERS:
Look beyond individual criteria to the overall trial design:
- Does the trial structure create interdependencies where difficulty recruiting one subgroup delays the entire study?
- Does enrollment occur at a natural point in the patient's clinical journey, or does the timing create conflicts?
- Does the treatment regimen (dosing frequency, route, visit schedule) create burden that deters participation?
- Is the control arm design appropriate, or does it create reluctance to enroll (consider what the actual study design is)?
- Is the target population definition too narrow for the available patient pool, or is there a more accessible related population?

LAYER 3 — ENROLLMENT MOTIVATION:
Consider the psychology of enrollment from the patient/caregiver and investigator perspective:
- Is the risk-benefit ratio compelling enough? Would selecting patients with greater disease severity or unmet need increase willingness?
- For vulnerable populations (pediatric, elderly, critically ill), are the enrollment requirements realistic given the clinical context?
- Could structural changes to how the study is designed make participation less burdensome?

Identify the PRIMARY root cause — is it individual criterion restrictions, structural design issues, population definition, or a combination?"""
        elif "safety" in failure_reason.lower():
            failure_question = "Are we missing critical exclusions for this mechanism?"
        elif "efficacy" in failure_reason.lower():
            failure_question = "Is population too heterogeneous or missing key responder characteristics?"
        
        # Build classification summary
        class_summary = []
        for c in classification:
            class_summary.append(
                f"[{c.primary_category}] {c.aspect_name}[{c.aspect_index}]: {c.criterion_text[:80]}..."
            )
        
        class_section = "\n".join(class_summary[:15])  # Limit to first 15
        
        prompt = f"""Check if criteria select patients who can respond to {trial_context.mechanism_of_action}
and demonstrate change in the primary outcome. Also evaluate structural and design-level enrollment barriers.

<trial_context>
<mechanism>{trial_context.mechanism_of_action}</mechanism>
<primary_outcome>{primary_outcome}</primary_outcome>
<endpoint_requirements>{trial_context.primary_endpoint_type}</endpoint_requirements>
<condition_and_design>{trial_context.condition_severity}</condition_and_design>
</trial_context>

Criteria classified:
{class_section}

Analyze the following questions systematically:

1. MECHANISM-POPULATION FIT: Do the criteria select patients who have the target condition this mechanism treats? Do they ensure baseline values that allow measuring the primary outcome "{primary_outcome}"?

2. CRITERION-LEVEL BARRIERS: Are any individual criteria creating enrollment friction?
   - Do any criteria conflict with how patients are normally managed in routine clinical practice?
   - Are safety exclusions so broad they block potential responders?
   - Are any criteria logistically burdensome (narrow time windows, excessive visit requirements)?

3. STRUCTURAL BARRIERS: Look at the trial design holistically:
   - Does the trial require simultaneous enrollment across multiple distinct subpopulations? If so, are there interdependencies that create bottlenecks?
   - Does enrollment occur at a natural point in the patient's clinical journey? Would a different enrollment timing better align with clinical workflows and allow objective baseline assessment?
   - Does the treatment regimen (dosing frequency, route, visit schedule) create participation burden?
   - Is the control arm design creating reluctance? (Consider what the actual study design is — this only applies if there IS a control arm that withholds established treatment)
   - Is the endpoint design itself a barrier (long observation, invasive measurement, uncertain success)?

4. POPULATION STRATEGY: Consider whether the current population definition is optimal:
   - Is the target population too narrow to recruit, or would a related but more accessible population serve the same therapeutic question?
   - Would enriching for higher-severity patients actually IMPROVE enrollment by making the risk-benefit ratio more compelling?
   - Is the population so broad that many enrolled patients lack motivation because their condition is not severe enough?

5. For {failure_reason}: {failure_question}

Answer in 5-8 sentences. Identify the PRIMARY root cause of enrollment failure — distinguish between criterion-level issues vs. structural/design-level barriers. Be specific about which barriers are most impactful.

If you identify a needed change, propose ONE objective recommendation. This can be:
- A new enrichment criterion (measurement method, threshold, timing) that selects patients most likely to benefit
- A change that resolves a conflict between the trial requirements and standard clinical practice
- A structural simplification expressed as a criterion modification
- A change that reduces participation burden
Must be specific, actionable, and expressible as a criterion-level change (MODIFY, ADD, or DELETE). Not subjective ("anticipated"/"likely").

<output_format>
<mechanism_analysis>
[5-8 sentences identifying the primary root cause of enrollment failure and covering both criterion-level and structural barriers]
</mechanism_analysis>

<missing_enrichment_criterion>
[Specific criterion with measurement method, threshold, and timing — or "NONE_NEEDED"]
</missing_enrichment_criterion>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse mechanism analysis
        analysis_match = re.search(r'<mechanism_analysis>(.*?)</mechanism_analysis>', response, re.DOTALL)
        if analysis_match:
            mechanism_analysis = analysis_match.group(1).strip()
        else:
            mechanism_analysis = response.strip()
        
        # Parse missing enrichment criterion
        enrichment_match = re.search(r'<missing_enrichment_criterion>(.*?)</missing_enrichment_criterion>', response, re.DOTALL)
        if enrichment_match:
            enrichment_text = enrichment_match.group(1).strip()
            if "NONE_NEEDED" in enrichment_text or "none" in enrichment_text.lower():
                missing_enrichment = None
            else:
                missing_enrichment = enrichment_text
        else:
            missing_enrichment = None
        
        return mechanism_analysis, missing_enrichment
    
    # ========================================================================
    # STEP 3: TRADE-OFF ANALYSIS WITH HYBRID DECISION RULES + ASPECT COVERAGE
    # ========================================================================
    
    def _analyze_tradeoffs(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        classification: List[CriterionClassification],
        mechanism_analysis: str,
        missing_enrichment: Optional[str],
        prev_rules: Optional[Dict] = None,
        global_pool=None,
    ) -> List[TradeOffAnalysis]:
        """STEP 3: Hybrid approach - Python applies rules with aspect coverage, LLM does reasoning."""

        failure_reason = trial_data.get('failure_reason', '')

        tradeoffs = []

        # Process each classified criterion
        for c in classification:
            # HYBRID: Python applies decision tree with aspect coverage, LLM provides reasoning
            tradeoff = self._apply_decision_rules(
                c, trial_context, failure_reason, mechanism_analysis, prev_rules,
                global_pool=global_pool,
            )
            
            tradeoffs.append(tradeoff)
            print(f"  [{tradeoff.net_recommendation}] {c.aspect_name}[{c.aspect_index}]: {tradeoff.reasoning[:60]}...")
        
        # Add missing enrichment criterion if detected
        if missing_enrichment:
            print(f"\n  [AUTO-ADD] Injecting enrichment criterion from Step 2")
            
            enrichment_tradeoff = TradeOffAnalysis(
                aspect_name="eligibility/inclusion_criteria",
                aspect_index=None,  # ADD action
                enrollment_impact="--",
                efficacy_signal_impact="++",
                safety_risk_impact="0",
                mechanism_alignment="ALIGNED",
                net_recommendation="ADD",
                confidence=0.85,
                reasoning=f"Missing mechanism-aligned enrichment criterion detected in Step 2. Proposed criterion: {missing_enrichment}"
            )
            
            tradeoffs.append(enrichment_tradeoff)
            print(f"  [ADD] eligibility/inclusion_criteria[NEW]: {missing_enrichment[:60]}...")
        
        return tradeoffs
    
    def _apply_decision_rules(
        self,
        classification: CriterionClassification,
        trial_context: TrialContext,
        failure_reason: str,
        mechanism_analysis: str,
        prev_rules: Optional[Dict] = None,
        global_pool=None,
    ) -> TradeOffAnalysis:
        """Apply decision tree in Python with aspect coverage adjustments, use LLM for reasoning + impacts."""
        
        # PYTHON DECISION TREE
        primary_cat = classification.primary_category
        pb_score = classification.participation_barrier_score
        se_score = classification.safety_exclusion_score
        
        # Rule 1: Participation barriers
        if primary_cat == "PARTICIPATION_BARRIER" and pb_score >= 0.7:
            net_recommendation = "DELETE"
            confidence = 0.85
            if "Phase 3" in trial_context.phase and "enroll" in failure_reason.lower():
                confidence = 0.95
        
        # Rule 2: Vague safety exclusions
        elif primary_cat == "SAFETY_EXCLUSION" and self._is_vague(classification.criterion_text):
            net_recommendation = "MODIFY"
            confidence = 0.8
        
        # Rule 3: Specific safety exclusions
        elif primary_cat == "SAFETY_EXCLUSION" and se_score >= 0.8:

            if se_score >= 0.9:
                net_recommendation = "KEEP"
                confidence = 0.9
            else:  # 0.8 <= se_score < 0.9
                net_recommendation = "MODIFY"
                confidence = 0.65

        elif primary_cat == "SAFETY_EXCLUSION" and 0.6 <= se_score < 0.8:
            net_recommendation = "MODIFY"
            confidence = 0.7
        
        # Rule 4: Selection criteria needing enrichment
        elif primary_cat == "SELECTION_CRITERION" and classification.enrichment_criterion_score < 0.3:
            net_recommendation = "MODIFY"
            confidence = 0.7
        
        # Default
        else:
            net_recommendation = "KEEP"
            confidence = 0.6
        
        # ASPECT COVERAGE ADJUSTMENTS
        if prev_rules and "aspect_coverage" in prev_rules:
            coverage = prev_rules["aspect_coverage"]
            
            # Check if this aspect was explored (had EXCELLENT/GOOD augmentations)
            for ex in coverage.get("explored_aspects", []):
                if (ex["aspect_name"] == classification.aspect_name and 
                    ex.get("aspect_index") == classification.aspect_index):
                    # Penalize confidence for explored aspects
                    old_confidence = confidence
                    confidence = max(0.0, confidence - 0.3)
                    print(f"    [EXPLORED] {classification.aspect_name}[{classification.aspect_index}]: {old_confidence:.2f} → {confidence:.2f}")
                    break
            
            # Check if this aspect was banned (all augmentations BAD/BANNED)
            for ban in coverage.get("banned_aspects", []):
                if (ban["aspect_name"] == classification.aspect_name and 
                    ban.get("aspect_index") == classification.aspect_index):
                    # Zero out confidence for banned aspects
                    print(f"    [BANNED] {classification.aspect_name}[{classification.aspect_index}]: confidence → 0.0")
                    confidence = 0.0
                    net_recommendation = "KEEP"  # Force KEEP so it won't be selected
                    break
        
        # ================================================================
        # POOL ROI CALIBRATION (soft, keyword-gated). Only runs in full mode.
        # Channels the pool's most actionable knowledge --
        #   "category C on aspect_type T with action MODIFY has historical ROI X"
        # -- into Step-3 (not Step-4 narrative). Safety rails:
        #   1. global_pool is not None and has patterns (no-op for wo_mem)
        #   2. has_signal: some Step-1 score >= 0.3 (skip all-zero default KEEPs
        #      like "healthy subject")
        #   3. keyword-match criterion text to a pool category
        #   4. matching pool pattern must have sample_count>=10 and eff>0.012
        #      (median-equivalent: top half of pool patterns)
        # Effect when all guards pass:
        #   - KEEP -> MODIFY, conf = max(conf, 0.65)
        #   - confidence += min(0.15, (eff-0.012)*10), final capped at 0.95
        #   - flag `_pool_calibrated_flag = True` attached to the returned
        #     TradeOffAnalysis so Step-5 can expand slots for it.
        # ================================================================
        pool_calibrated_flag = False
        if global_pool is not None and getattr(global_pool, "patterns", None):
            # has_signal includes the se (safety_exclusion) score.
            # Previously SAFETY_EXCLUSION primary aspects with pb=sc=ec=0 could
            # never be calibrated even when pool had a matching high-ROI pattern.
            # This unlocks exclusion-side calibration (the half of the win that
            # wo_mem was getting by luck on excl[0,1,2,4] etc.).
            has_signal = (classification.participation_barrier_score >= 0.3
                          or classification.safety_exclusion_score >= 0.3
                          or classification.selection_criterion_score >= 0.3
                          or classification.enrichment_criterion_score >= 0.3)
            if has_signal and net_recommendation in ("KEEP", "MODIFY"):
                guessed_cat = _guess_aspect_category(classification.criterion_text)
                if guessed_cat:
                    aspect_type = "inclusion_criteria" if "inclusion" in classification.aspect_name else "exclusion_criteria"
                    pool_key = f"{guessed_cat}_{aspect_type}_MODIFY"
                    pool_pat = global_pool.patterns.get(pool_key)
                    # sample_count gate loosened to 5 and eff gate to 0.008
                    # to capture more high-succ but
                    # small-sample patterns (e.g. vague_safety_exclusion_MODIFY
                    # has n=3 100% succ but was gated out).
                    if pool_pat is not None and pool_pat.sample_count >= 5:
                        pool_eff = pool_pat.success_rate * pool_pat.avg_reward
                        if pool_eff > 0.008:
                            old_rec = net_recommendation
                            old_conf = confidence
                            if net_recommendation == "KEEP":
                                net_recommendation = "MODIFY"
                                confidence = max(confidence, 0.65)
                            # Bonus: linear in excess over the new 0.008 floor, capped at +0.15
                            bonus = min(0.15, (pool_eff - 0.008) * 10.0)
                            confidence = min(0.95, confidence + bonus)
                            pool_calibrated_flag = True
                            print(f"    [POOL-CAL] {classification.aspect_name}[{classification.aspect_index}] "
                                  f"guess={guessed_cat} eff={pool_eff:.4f} "
                                  f"({old_rec} {old_conf:.2f}) -> ({net_recommendation} {confidence:.2f})")

        # LLM: Reasoning + Impacts (short prompt)
        impacts_reasoning = self._get_impacts_and_reasoning(
            classification, net_recommendation, trial_context, failure_reason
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
            reasoning=impacts_reasoning['reasoning'],
        )
        # Attach pool-calibration flag as dynamic attribute (not a dataclass field,
        # so serialization/deserialization is unchanged for wo_mem).
        tradeoff._pool_calibrated_flag = pool_calibrated_flag
        return tradeoff
    
    def _is_vague(self, criterion_text: str) -> bool:
        """Check if criterion uses vague language."""
        vague_terms = ["severe", "serious", "investigator feels", "may increase risk", "might"]
        criterion_lower = criterion_text.lower()
        return any(term in criterion_lower for term in vague_terms)
    
    def _get_impacts_and_reasoning(
        self,
        classification: CriterionClassification,
        recommendation: str,
        trial_context: TrialContext,
        failure_reason: str
    ) -> Dict:
        """LLM provides impacts and reasoning for decision."""
        
        prompt = f"""Assess impact of {recommendation} action on this criterion.

Criterion: [{classification.primary_category}] {classification.criterion_text[:150]}

<context>
<mechanism>{trial_context.mechanism_of_action}</mechanism>
<endpoint_requirements>{trial_context.primary_endpoint_type}</endpoint_requirements>
<condition_and_design>{trial_context.condition_severity}</condition_and_design>
<failure_reason>{failure_reason}</failure_reason>
</context>

Consider:
- Does this criterion affect our ability to enroll patients who can demonstrate the primary endpoint ({trial_context.primary_endpoint_type})?
- Does this criterion interact with standard clinical workflows or create logistical friction?
- If the action is MODIFY: Should the modification broaden access, enrich for likely responders, or resolve a structural conflict? Consider that enriching for higher-severity patients can paradoxically IMPROVE enrollment when low-severity patients lack motivation.
- Does this criterion connect to a broader structural issue (trial design, enrollment timing, treatment regimen) that goes beyond just this one criterion?

When reasoning, identify the most impactful dimension of change. Consider both pool size AND enrollment willingness — a smaller but more motivated patient pool often enrolls faster.

If {recommendation}:
1. Enrollment impact: [--,-,0,+,++] (consider both pool size AND willingness to enroll)
2. Efficacy signal: [--,-,0,+,++] (detection ability, can patients show endpoint change?)
3. Safety risk: [--,-,0,+,++] (adverse event risk)
4. Mechanism alignment: [ESSENTIAL, ALIGNED, NEUTRAL, MISALIGNED]
5. Reasoning: Why {recommendation}? Identify what type of fix this represents (broadening, enrichment, structural change, conflict resolution, burden reduction, etc.) and explain how it addresses the enrollment barrier. (2-3 sentences)

<output_format>
<impacts>
<enrollment>++</enrollment>
<efficacy>0</efficacy>
<safety>0</safety>
<mechanism>NEUTRAL</mechanism>
<reasoning>[2-3 sentences]</reasoning>
</impacts>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse impacts
        try:
            enrollment = re.search(r'<enrollment>(.*?)</enrollment>', response).group(1).strip()
            efficacy = re.search(r'<efficacy>(.*?)</efficacy>', response).group(1).strip()
            safety = re.search(r'<safety>(.*?)</safety>', response).group(1).strip()
            mechanism = re.search(r'<mechanism>(.*?)</mechanism>', response).group(1).strip()
            reasoning = re.search(r'<reasoning>(.*?)</reasoning>', response, re.DOTALL).group(1).strip()
            
            return {
                'enrollment': enrollment,
                'efficacy': efficacy,
                'safety': safety,
                'mechanism': mechanism,
                'reasoning': reasoning
            }
        except:
            # Fallback
            return {
                'enrollment': '0',
                'efficacy': '0',
                'safety': '0',
                'mechanism': 'NEUTRAL',
                'reasoning': f'Decision rule applied: {recommendation}'
            }
    
    # ========================================================================
    # STEP 4: SYNTHESIZE ANALYSIS (SIMPLIFIED)
    # ========================================================================
    
    def _synthesize_analysis(
        self,
        trial_data: Dict,
        trial_context: TrialContext,
        tradeoff_analysis: List[TradeOffAnalysis],
        global_pool=None  # NEW PARAMETER
    ) -> str:
        """STEP 4: Synthesize final failure analysis (simplified)."""
        
        failure_reason = trial_data.get('failure_reason', '')
        
        # Count recommendations
        delete_count = sum(1 for t in tradeoff_analysis if t.net_recommendation == "DELETE")
        modify_count = sum(1 for t in tradeoff_analysis if t.net_recommendation == "MODIFY")
        add_count = sum(1 for t in tradeoff_analysis if t.net_recommendation == "ADD")
        
        # Get top k actionable aspects by confidence
        actionable = [t for t in tradeoff_analysis if t.net_recommendation != "KEEP"]
        actionable.sort(key=lambda x: x.confidence, reverse=True)
        top_k = actionable[:self.max_aspects]
        
        top_k_summary = []
        for t in top_k:
            idx_str = str(t.aspect_index) if t.aspect_index is not None else "ADD"
            top_k_summary.append(f"[{t.net_recommendation}] {t.aspect_name}[{idx_str}]")
        
        # Warmstart injection removed. Pool knowledge now flows through Step-3
        # confidence calibration (pool-calibration block in _apply_decision_rules)
        # and Step-5 memory-guided expansion -- both of which actually influence
        # aspect SELECTION, unlike the previous narrative-only injection here.
        global_context = ""
        
        prompt = f"""Synthesize failure analysis in 4-7 sentences. You MUST end with an explicit FIX DIRECTION statement.

Failure: {failure_reason}
Mechanism: {trial_context.mechanism_of_action}
Condition and design context: {trial_context.condition_severity}

Proposed actions: DELETE={delete_count}, MODIFY={modify_count}, ADD={add_count}
Top {self.max_aspects} aspects by confidence: {', '.join(top_k_summary)}
{global_context}
SYNTHESIS FRAMEWORK:
Your synthesis must do three things:

1. IDENTIFY THE ROOT CAUSE: What is the primary reason enrollment failed? Think at multiple levels:
   - Is it individual criterion restrictions (too narrow, too burdensome, conflicting with clinical practice)?
   - Is it structural (trial design creates bottlenecks, enrollment timing misaligned with clinical workflows, treatment regimen too burdensome)?
   - Is it a population definition problem (wrong population, too narrow, or too broad with insufficient motivation)?
   Name the root cause explicitly. Often the biggest barrier is structural or design-level, not criterion wording.

2. DETERMINE THE FIX DIRECTION: Based on the root cause, what type of change is needed? For each proposed change, note whether it involves broadening access OR enriching/tightening for a specific subgroup, so downstream steps know the intent. Consider:
   - Broadening criteria (only if pool size is the true bottleneck and broadening will not dilute efficacy)
   - Enrichment/narrowing (if many potential enrollees lack motivation because disease severity is low; selecting higher-severity patients can paradoxically increase enrollment speed)
   - Structural redesign (if the trial design itself creates barriers — expressed as criterion-level changes since that is the only available output format)
   - Resolving conflicts between the trial requirements and standard clinical practice
   - Reducing participation burden (treatment regimen, visit frequency, endpoint measurement)
   - Redefining the target population (if a more accessible but therapeutically equivalent population exists)

3. SPECIFY CONCRETE ACTIONS: Each fix direction must include a specific, actionable description (1-2 sentences) that can be directly translated into criterion text. Describe:
   - What specific change to make
   - How it addresses the root cause
   - How it maps to criterion-level modifications (MODIFY, ADD, or DELETE)

IMPORTANT: Every criterion classified with participation_barrier_score >= 0.7 MUST be addressed in the synthesis.

<output_format>
<synthesis>[4-7 sentences identifying the root cause and primary fix strategy.
End with one or more FIX DIRECTION lines in this format:
FIX DIRECTION: [label]: [1-2 sentence concrete description of the specific change, detailed enough that the augmentation step can directly implement it as criterion text.]]</synthesis>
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
    # STEP 5: SELECT ASPECTS FROM TRADEOFFS (WITH EXPLORATION BONUS)
    # ========================================================================
    
    def _select_aspects_from_tradeoffs(
        self,
        tradeoff_analysis: List[TradeOffAnalysis],
        trial_data: Dict,
        prev_rules: Optional[Dict] = None,
        iteration: int = 1,
    ) -> List[Aspect]:
        """STEP 5: Select top aspects based on trade-off analysis with coverage filtering and exploration bonus."""

        # Build ban list from prev_rules
        banned_keys = set()
        if prev_rules and "aspect_coverage" in prev_rules:
            for ban in prev_rules["aspect_coverage"].get("banned_aspects", []):
                key = (ban["aspect_name"], ban.get("aspect_index"), ban["action_type"])
                banned_keys.add(key)
                idx_str = str(ban.get("aspect_index")) if ban.get("aspect_index") is not None else "ADD"
                print(f"  [BAN LIST] Filtering out: {ban['aspect_name']}[{idx_str}][{ban['action_type']}]")

        # Build explored set (for the soft confidence bonus)
        explored_keys = set()
        if prev_rules and "aspect_coverage" in prev_rules:
            for ex in prev_rules["aspect_coverage"].get("explored_aspects", []):
                key = (ex["aspect_name"], ex.get("aspect_index"))
                explored_keys.add(key)

        # Cumulative-selected set across ALL prior iterations (full-mode rotation).
        # wo_mem path: prev_rules has no "cumulative_selected" key -> empty set -> no rotation.
        cumulative_selected_keys = set()
        if self._has_global_pool and prev_rules and "cumulative_selected" in prev_rules:
            for ex in prev_rules["cumulative_selected"]:
                cumulative_selected_keys.add((ex["aspect_name"], ex.get("aspect_index")))

        # ============================================================
        # RANDOM KEEP->MODIFY EXPLORATION PROMOTE (full only, iter>=2).
        # Problem this solves: with Step-1 cached, Step-3 produces an identical
        # actionable set every iter. cumulative_selected after iter1 covers it
        # entirely, so rotation's `novel pool size` collapses to 0 and iter2-5
        # just revisit, with [ROTATION] logs showing `novel=0/3` for
        # every iter>=2.
        # Fix: inject iter-varying novelty by deterministically promoting 1-2
        # KEEP tradeoffs (with valid aspect_index) to MODIFY each iter.
        # Deterministic seed = iteration so reruns match; gated on pool so
        # wo_mem behavior is bit-identical.
        # ============================================================
        promoted_keys = set()
        if self._has_global_pool and iteration >= 2:
            import random as _rand
            rng = _rand.Random(iteration * 37 + 101)
            keep_candidates = [
                t for t in tradeoff_analysis
                if t.net_recommendation == "KEEP"
                and t.aspect_index is not None
                and (t.aspect_name, t.aspect_index) not in cumulative_selected_keys
            ]
            # Don't exhaust the KEEP pool; cap at 2 promotes / iter.
            n_promote = min(2, len(keep_candidates))
            if n_promote > 0:
                to_promote = rng.sample(keep_candidates, n_promote)
                for t in to_promote:
                    old_rec = t.net_recommendation
                    old_conf = t.confidence
                    t.net_recommendation = "MODIFY"
                    # Moderate confidence: below pool-calibrated MODIFYs (0.65-0.95)
                    # and below rule-derived MODIFYs (0.70-0.85), but above default
                    # KEEP (0.60), so the promote is real but doesn't steamroll
                    # legitimate high-conf picks.
                    t.confidence = 0.55
                    # Overwrite reasoning so the downstream Augment LLM doesn't see
                    # the old "KEEP this criterion because..." rationale.
                    t.reasoning = (
                        f"[Exploration probe, iter{iteration}] Try modifying this "
                        f"criterion to broaden the eligible population with a "
                        f"specific numeric threshold and/or measurement timing."
                    )
                    promoted_keys.add((t.aspect_name, t.aspect_index))
                    print(f"  [RAND-PROMOTE] iter{iteration} {t.aspect_name}[{t.aspect_index}] "
                          f"({old_rec} {old_conf:.2f}) -> (MODIFY 0.55)")

        # Filter for actionable recommendations (not KEEP) and not banned
        actionable = []
        for t in tradeoff_analysis:
            if t.net_recommendation == "KEEP":
                continue

            # Check if banned
            key = (t.aspect_name, t.aspect_index, t.net_recommendation)
            if key in banned_keys:
                idx_str = str(t.aspect_index) if t.aspect_index is not None else "ADD"
                print(f"  [BANNED] Skipping {t.aspect_name}[{idx_str}][{t.net_recommendation}] - all augmentations failed previously")
                continue

            # Apply exploration bonus for unexplored aspects
            if t.aspect_index is not None:  # Skip ADD actions
                aspect_key = (t.aspect_name, t.aspect_index)
                if aspect_key not in explored_keys:
                    old_confidence = t.confidence
                    t.confidence = min(1.0, t.confidence + 0.15)  # Bonus for unexplored (capped at 1.0)
                    print(f"  [UNEXPLORED] Bonus: {t.aspect_name}[{t.aspect_index}]: {old_confidence:.2f} -> {t.confidence:.2f}")

            actionable.append(t)

        # Sort by confidence descending
        actionable.sort(key=lambda x: x.confidence, reverse=True)

        # ============================================================
        # BASE SELECTION (size = max_aspects). Behavior contract:
        #   wo_mem / iter1 full: top-max_aspects by confidence (vanilla).
        #   iter>=2 full with cumulative_selected: rotation reserves
        #     ceil(max_aspects*0.6) slots for novel aspects.
        # ============================================================
        if iteration >= 2 and self._has_global_pool and cumulative_selected_keys:
            novel = [t for t in actionable
                     if (t.aspect_name, t.aspect_index) not in cumulative_selected_keys]
            revisit = [t for t in actionable
                       if (t.aspect_name, t.aspect_index) in cumulative_selected_keys]
            novel_target = int(np.ceil(self.max_aspects * 0.6))
            novel_slots = min(len(novel), novel_target)
            revisit_slots = self.max_aspects - novel_slots
            base_selected = novel[:novel_slots] + revisit[:max(0, revisit_slots)]
            print(f"  [ROTATION] iter{iteration}: cumulative_selected={len(cumulative_selected_keys)}, "
                  f"novel={novel_slots}/{novel_target} mandatory + revisit={min(len(revisit), revisit_slots)} "
                  f"(novel pool size={len(novel)})")
        else:
            base_selected = actionable[:self.max_aspects]

        # ============================================================
        # MEMORY-GUIDED ASPECT EXPANSION (full only).
        # Up to EXPLORE_EXTRA_ASPECT_FROM_MEM extra slots are unlocked
        # EXCLUSIVELY for aspects the pool calibrated in Step-3 that did
        # not make it into the base selection.
        # wo_mem: self._has_global_pool is False -> no extras.
        # ============================================================
        extras = []
        if self._has_global_pool and EXPLORE_EXTRA_ASPECT_FROM_MEM > 0:
            base_keys = {(t.aspect_name, t.aspect_index) for t in base_selected}
            calibrated_candidates = [
                t for t in actionable
                if getattr(t, "_pool_calibrated_flag", False)
                and (t.aspect_name, t.aspect_index) not in base_keys
            ]
            # already sorted by confidence; take up to the extra budget
            extras = calibrated_candidates[:EXPLORE_EXTRA_ASPECT_FROM_MEM]
            if extras:
                print(f"  [MEM-EXPAND] +{len(extras)} pool-calibrated extras beyond base={len(base_selected)} (budget={EXPLORE_EXTRA_ASPECT_FROM_MEM})")
                for e in extras:
                    idx = str(e.aspect_index) if e.aspect_index is not None else "ADD"
                    print(f"    [MEM-EXPAND] extra: {e.aspect_name}[{idx}] {e.net_recommendation} conf={e.confidence:.2f}")

        selected = base_selected + extras
        
        # Convert to Aspect objects
        aspects = []
        
        incl_criteria = trial_data.get('eligibility/inclusion_criteria', [])
        excl_criteria = trial_data.get('eligibility/exclusion_criteria', [])
        
        for t in selected:
            # Get original value
            if t.aspect_index is not None:
                if "inclusion" in t.aspect_name:
                    original_value = incl_criteria[t.aspect_index] if t.aspect_index < len(incl_criteria) else ""
                else:
                    original_value = excl_criteria[t.aspect_index] if t.aspect_index < len(excl_criteria) else ""
            else:
                original_value = "N/A"  # ADD action
            
            # Determine impact level based on confidence
            if t.confidence >= 0.8:
                impact_level = "MAJOR"
            elif t.confidence >= 0.6:
                impact_level = "MINOR"
            else:
                impact_level = "NOT_RELATED"
            
            # Build strategy from reasoning
            strategy = t.reasoning
            
            # Create Analysis
            analysis = Analysis(
                failure_analysis=t.reasoning,
                impact_level=impact_level,
                action_type=t.net_recommendation,
                strategy=strategy,
                confidence=t.confidence,
                metadata=Metadata(to_do='to_do')
            )
            
            # Create Aspect
            aspect = Aspect(
                aspect_name=t.aspect_name,
                aspect_index=t.aspect_index,
                original_value=original_value,
                analysis=analysis
            )
            
            aspects.append(aspect)
            
            idx_str = str(t.aspect_index) if t.aspect_index is not None else "ADD"
            print(f"  ✓ Selected: [{t.net_recommendation}] {t.aspect_name}[{idx_str}] (conf={t.confidence:.2f})")
        
        return aspects
    
    # ========================================================================
    # STEP 6: CSV VALIDATION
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
            
            # Map aspect_name to CSV column
            if "inclusion" in aspect_name:
                csv_col = 'eligibility/incl_text/without_age'
            else:
                csv_col = 'eligibility/excl_text/without_age'
            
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
            
            # Exact match
            if text_lower == csv_lower:
                return idx
            
            # Substring match
            if text_lower in csv_lower or csv_lower in text_lower:
                similarity = min(len(text_lower), len(csv_lower)) / max(len(text_lower), len(csv_lower))
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_idx = idx
            
            # Token overlap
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
        """Validate aspects against CSV data and prune invalid ones."""
        
        if not aspects:
            return []
        
        # Group aspects by aspect_name for batch validation
        by_aspect_name = {}
        for aspect in aspects:
            aspect_name = aspect.aspect_name
            if aspect_name not in by_aspect_name:
                by_aspect_name[aspect_name] = []
            by_aspect_name[aspect_name].append(aspect)
        
        validated = []
        
        for aspect_name, aspect_group in by_aspect_name.items():
            # Load CSV criteria for this aspect_name
            csv_criteria = self._load_csv_criteria(nct_id, aspect_name)
            
            if not csv_criteria:
                print(f"  [VALIDATION] No CSV data for {aspect_name}, keeping all {len(aspect_group)} aspects")
                validated.extend(aspect_group)
                continue
            
            print(f"  [VALIDATION] Validating {len(aspect_group)} aspects for {aspect_name} ({len(csv_criteria)} criteria in CSV)")
            
            for aspect in aspect_group:
                action_type = aspect.analysis.action_type
                
                # ADD actions: Skip validation (no index to check)
                if action_type == "ADD":
                    print(f"  [ADD] Skipping validation for ADD action")
                    validated.append(aspect)
                    continue
                
                # DELETE actions: Validate index exists
                if action_type == "DELETE":
                    idx = aspect.aspect_index
                    if idx >= len(csv_criteria):
                        print(f"  [INVALID] DELETE index {idx} out of bounds, pruning")
                        continue
                    else:
                        aspect.original_value = csv_criteria[idx]
                        validated.append(aspect)
                        continue
                
                # MODIFY actions: Validate index and text
                idx = aspect.aspect_index
                text = aspect.original_value
                
                # Check 1: Out of bounds
                if idx >= len(csv_criteria):
                    print(f"  [INVALID] Index {idx} out of bounds (max: {len(csv_criteria)-1})")
                    print(f"    Text: {text[:60]}...")
                    
                    # Try fuzzy match
                    matched_idx = self._find_matching_index(text, csv_criteria)
                    if matched_idx is not None:
                        print(f"    [FUZZY] Corrected {idx} → {matched_idx}")
                        aspect.aspect_index = matched_idx
                        aspect.original_value = csv_criteria[matched_idx]
                        validated.append(aspect)
                    else:
                        print(f"    [PRUNED] No match found - aspect removed")
                    continue
                
                # Check 2: Text mismatch
                csv_text = csv_criteria[idx]
                if text.lower().strip() != csv_text.lower().strip():
                    print(f"  [MISMATCH] Index {idx}:")
                    print(f"    Chain: {text[:60]}...")
                    print(f"    CSV:   {csv_text[:60]}...")
                    
                    # Try exact match (case insensitive)
                    if text.lower().strip() == csv_text.lower().strip():
                        print(f"    [OK] Case mismatch only")
                        aspect.original_value = csv_text
                        validated.append(aspect)
                    # Try substring match
                    elif text.lower() in csv_text.lower() or csv_text.lower() in text.lower():
                        print(f"    [OK] Substring match accepted")
                        aspect.original_value = csv_text
                        validated.append(aspect)
                    else:
                        # Try fuzzy match
                        matched_idx = self._find_matching_index(text, csv_criteria)
                        if matched_idx is not None and matched_idx != idx:
                            print(f"    [FUZZY] Corrected {idx} → {matched_idx}")
                            aspect.aspect_index = matched_idx
                            aspect.original_value = csv_criteria[matched_idx]
                            validated.append(aspect)
                        else:
                            print(f"    [PRUNED] No match found - aspect removed")
                else:
                    # Valid - ensure exact CSV text
                    aspect.original_value = csv_text
                    validated.append(aspect)
        
        print(f"  [VALIDATION] Result: {len(validated)}/{len(aspects)} aspects valid")
        
        return validated