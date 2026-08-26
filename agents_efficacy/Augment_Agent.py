import pandas as pd
import numpy as np
import os
import sys
import json
import re
from typing import Dict, List, Optional
from dataclasses import dataclass

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)

from agents_base.LLM_Agent import LLMAgent
from utils.agent_utils import Aspect, Augment, Metadata, EFFICACY_CONFIG, extract_aspect_value


class AugmentAgent:
    """
    Efficacy-focused Augment Agent with NOVELTIES:
    - Batch strategy classification (1 LLM call, shared with Exploration Agent via global pool)
    - Adaptive num_augment based on variance percentile (2-10 range, no LLM)
    - Few-shot examples for STRING aspects (dosage, target_primary_outcome)
    - Full prev_rules integration for both LIST and STRING aspects
    
    Action-type aware (SAME STRUCTURE AS SAFETY):
    - MODIFY (list): Generate diverse biomarker enrichment/broadening (with few-shot examples)
    - MODIFY (string - dosage): Generate dose escalation, loading, dose-dense (with few-shot examples)
    - MODIFY (string - target_primary_outcome): Generate feasible endpoint modifications (with few-shot examples)
    - DELETE: Return empty string (no LLM call)
    - ADD (list): Generate new biomarker criteria from scratch (no few-shot)
    - ADD (string): Not supported for scalar values
    """
    
    def __init__(self, llm_agent: LLMAgent):
        self.llm = llm_agent
        self.agent_name = "EfficacyAugmentAgent"
        self.step_type = "augmentation"
        self.config = EFFICACY_CONFIG
    
    def execute(self, retrial_chain, num_augment: int = 3, prev_rules_path: Optional[str] = None, global_pool=None):
        """Execute augmentation with efficacy focus, global pool integration, and adaptive num_augment."""
        
        # Load previous rules if available (iteration 2+)
        prev_rules = None
        if prev_rules_path and os.path.exists(prev_rules_path):
            with open(prev_rules_path, 'r') as f:
                prev_rules = json.load(f)
            print(f"\n  [ITERATION] Loaded augment rules from: {prev_rules_path}")
        
        # NOVELTY 1: BATCH CLASSIFY STRATEGIES (before aspect loop)
        strategy_categories = self._batch_classify_strategies(retrial_chain, global_pool)

        # --------------------------------------------------------------
        # Pool-on pre-pass: compute all per-aspect budgets ONCE, then apply
        # a TOTAL_TRIAL_BUDGET cap so that expansion * ROI doesn't blow up
        # LLM cost. Mirrors the enrollment task's Augment_Agent branch.
        #
        # wo_mem path (global_pool is None): pre_computed_budgets stays None,
        # the loop below falls through to the original per-aspect call of
        # _compute_adaptive_num_augment, which itself returns base_num_augment
        # when global_pool is None. Net effect: wo_mem behavior is
        # functionally identical to the pool-free baseline.
        # --------------------------------------------------------------
        pre_computed_budgets = None
        if global_pool is not None:
            TOTAL_TRIAL_BUDGET = 30   # LLM-call cap per trial per iteration
            pre_computed_budgets = {}
            for aspect_idx, aspect in enumerate(retrial_chain.aspect_li):
                pre_computed_budgets[aspect_idx] = self._compute_adaptive_num_augment(
                    aspect=aspect,
                    base_num_augment=num_augment,
                    strategy_categories=strategy_categories,
                    global_pool=global_pool,
                )

            total_req = sum(pre_computed_budgets.values())
            if total_req > TOTAL_TRIAL_BUDGET:
                # Scale only MODIFY/ADD budgets; preserve DELETE=1 floor.
                scalable_total = sum(
                    b for i, b in pre_computed_budgets.items()
                    if retrial_chain.aspect_li[i].analysis.action_type in ("MODIFY", "ADD")
                )
                delete_total = total_req - scalable_total
                scalable_cap = max(0, TOTAL_TRIAL_BUDGET - delete_total)
                if scalable_total > 0 and scalable_cap > 0:
                    scale = scalable_cap / scalable_total
                    for i, b in list(pre_computed_budgets.items()):
                        at = retrial_chain.aspect_li[i].analysis.action_type
                        if at in ("MODIFY", "ADD"):
                            pre_computed_budgets[i] = max(2, int(b * scale))
                print(f"  [BUDGET-CAP] requested={total_req} > cap={TOTAL_TRIAL_BUDGET}; scaled to {sum(pre_computed_budgets.values())}")
            else:
                print(f"  [BUDGET] total requested={total_req} (cap={TOTAL_TRIAL_BUDGET})")

        # Process each aspect individually (enumerate only required so the
        # pool-on branch can index into pre_computed_budgets; iteration order
        # is unchanged).
        for aspect_idx, aspect in enumerate(retrial_chain.aspect_li):
            action_type = aspect.analysis.action_type
            aspect_type = aspect.aspect_type
            aspect_label = f"[{aspect.aspect_name}][{aspect.aspect_index if aspect.aspect_index is not None else 'ADD/SCALAR'}]"

            print(f"\n{'='*80}")
            print(f"Augmenting: {aspect_label} ({action_type}, type={aspect_type})")
            print(f"{'='*80}")

            # NOVELTY 2: COMPUTE ADAPTIVE NUM_AUGMENT.
            # Pool-on: use pre-computed (and total-trial-capped) budget.
            # Pool-off: original per-aspect call -- returns base_num_augment
            # because _compute_adaptive_num_augment short-circuits when
            # global_pool is None. Byte-equivalent to the pool-free baseline.
            if pre_computed_budgets is not None:
                adaptive_num_augment = pre_computed_budgets[aspect_idx]
            else:
                adaptive_num_augment = self._compute_adaptive_num_augment(
                    aspect=aspect,
                    base_num_augment=num_augment,
                    strategy_categories=strategy_categories,
                    global_pool=global_pool
                )

            augmentations = self._generate_augmentations(
                aspect=aspect,
                trial_data=retrial_chain.trial_data,
                trial_context=retrial_chain.trial_context,
                failure_analysis=retrial_chain.failure_analysis,
                num_augment=adaptive_num_augment,
                prev_rules=prev_rules
            )

            aspect.augment = Augment(
                augment_val_li=augmentations,
                metadata=Metadata(to_do='to_do')
            )

            print(f"  ✓ Generated {len(augmentations)} augmentations")
            for i, aug in enumerate(augmentations):
                preview = aug if len(aug) <= 100 else aug[:100] + "..."
                display_preview = preview if preview != "" else "[DELETE]"
                print(f"    [{i}] {display_preview}")
    
    # ========================================================================
    # NOVELTY 1: BATCH STRATEGY CLASSIFICATION (VIA GLOBAL POOL)
    # ========================================================================
    
    def _batch_classify_strategies(self, retrial_chain, global_pool) -> Dict[str, str]:
        """
        Batch classify strategies via global pool (1 LLM call, ~80% cache hit after first trial).
        
        Returns: Dict[strategy → category]
        """
        if not global_pool:
            print(f"  [STRATEGY] Global pool not available, skipping batch classification")
            return {}
        
        # Collect strategies and action_types from all aspects
        strategies = []
        action_types = []
        
        for aspect in retrial_chain.aspect_li:
            if aspect.analysis.action_type in ["MODIFY", "ADD"]:
                strategies.append(aspect.analysis.strategy)
                action_types.append(aspect.analysis.action_type)
        
        if not strategies:
            return {}
        
        print(f"\n  [STRATEGY] Batch classifying {len(strategies)} strategies...")
        
        # Call global pool (will use cache if available)
        strategy_categories = global_pool.classify_strategies_batch(
            strategies=strategies,
            action_types=action_types,
            llm_agent=self.llm
        )
        
        return strategy_categories
    
    # ========================================================================
    # NOVELTY 2: ADAPTIVE NUM_AUGMENT (VARIANCE-BASED, NO LLM)
    # ========================================================================
    
    def _compute_adaptive_num_augment(
        self,
        aspect: Aspect,
        base_num_augment: int,
        strategy_categories: Dict[str, str],
        global_pool
    ) -> int:
        """
        Compute adaptive num_augment based on variance percentile (2-10 range, NO LLM).
        
        Algorithm:
        1. Get category for this aspect's strategy
        2. Call global_pool.get_adaptive_num_augment()
        3. Return adaptive value (2-10)
        """
        action_type = aspect.analysis.action_type
        
        # DELETE: always 1
        if action_type == "DELETE":
            return 1
        
        # No global pool: return base
        if not global_pool:
            return base_num_augment
        
        # Get category for this strategy
        strategy = aspect.analysis.strategy
        category = strategy_categories.get(strategy)
        
        # Call global pool for adaptive num_augment
        adaptive_num_augment = global_pool.get_adaptive_num_augment(
            aspect_name=aspect.aspect_name,
            aspect_index=aspect.aspect_index,
            action_type=action_type,
            category=category,
            base_num_augment=base_num_augment
        )
        
        return adaptive_num_augment
    
    # ========================================================================
    # AUGMENTATION DISPATCHER
    # ========================================================================
    
    def _generate_augmentations(
        self,
        aspect: Aspect,
        trial_data: Dict,
        trial_context,
        failure_analysis: str,
        num_augment: int,
        prev_rules: Optional[Dict] = None
    ) -> List[str]:
        """Generate augmentations based on action type and aspect type."""
        
        action_type = aspect.analysis.action_type
        aspect_type = aspect.aspect_type
        
        if action_type == "DELETE":
            # DELETE: No LLM call, return empty string
            return [""]
        
        elif action_type == "ADD":
            if aspect_type == 'string':
                # Can't ADD to scalar values
                print(f"  [WARNING] ADD not supported for string aspect {aspect.aspect_name}, skipping")
                return []
            else:
                # ADD to list (eligibility criteria)
                return self._generate_add_augmentations_list(
                    aspect, trial_data, trial_context, failure_analysis, num_augment, prev_rules
                )
        
        elif action_type == "MODIFY":
            if aspect_type == 'list':
                # MODIFY list (eligibility criteria)
                return self._generate_modify_augmentations_list(
                    aspect, trial_data, trial_context, failure_analysis, num_augment, prev_rules
                )
            else:
                # MODIFY string (dosage or target_primary_outcome)
                if aspect.aspect_name == "dosage":
                    return self._generate_modify_augmentations_dosage(
                        aspect, trial_data, trial_context, failure_analysis, num_augment, prev_rules
                    )
                elif aspect.aspect_name == "target_primary_outcome":
                    return self._generate_modify_augmentations_outcome(
                        aspect, trial_data, trial_context, failure_analysis, num_augment, prev_rules
                    )
                else:
                    print(f"  [WARNING] Unknown string aspect: {aspect.aspect_name}, defaulting to generic MODIFY")
                    return self._generate_modify_augmentations_generic_string(
                        aspect, trial_data, trial_context, failure_analysis, num_augment, prev_rules
                    )
        
        else:
            print(f"  [WARNING] Unknown action_type: {action_type}, defaulting to MODIFY")
            return self._generate_modify_augmentations_list(
                aspect, trial_data, trial_context, failure_analysis, num_augment, prev_rules
            )
    
    # ========================================================================
    # LIST AUGMENTATIONS (MODIFY/ADD)
    # ========================================================================
    
    def _generate_modify_augmentations_list(
        self,
        aspect: Aspect,
        trial_data: Dict,
        trial_context,
        failure_analysis: str,
        num_augment: int,
        prev_rules: Optional[Dict] = None
    ) -> List[str]:
        """Generate MODIFY augmentations for list aspects (EFFICACY FOCUS with few-shot)."""
        
        failure_reason = trial_data.get('failure_reason', 'unknown')
        
        # Get efficacy gap context from trial_context (stored by Analysis Agent)
        efficacy_gap_summary = "Efficacy failure detected"
        if hasattr(trial_context, 'to_dict'):
            context_dict = trial_context.to_dict()
            if 'efficacy_gap_profile' in context_dict:
                egp = context_dict['efficacy_gap_profile']
                efficacy_gap_summary = f"""Endpoint: {egp.get('endpoint', 'Unknown')}
Observed: {egp.get('observed_result', 'N/A')}, Expected: {egp.get('expected_result', 'N/A')}
Gap: {egp.get('efficacy_gap', 0.0)}%
Missing Enrichment: {egp.get('missing_enrichment_hint', 'None')}"""
        
        aspect_name = aspect.aspect_name
        aspect_type_cat = "INCLUSION" if "inclusion" in aspect_name else "EXCLUSION"
        original_value = aspect.original_value
        strategy = aspect.analysis.strategy
        impact_level = aspect.analysis.impact_level
        
        # Get mechanism context
        mechanism = trial_context.mechanism_of_action if trial_context else "Unknown"
        endpoint = trial_context.primary_endpoint_type if trial_context else "Unknown"
        phase = trial_context.phase if trial_context else "Unknown"
        
        # Extract failure-specific guidance (EFFICACY-FOCUSED)
        guidance = self._get_failure_specific_guidance_efficacy(failure_reason, "MODIFY", aspect_type_cat)
        
        # NOVELTY 3: Check for few-shot examples (LIST aspects)
        few_shot_section = ""
        if prev_rules:
            matching_examples = self._get_matching_examples(aspect, prev_rules)
            
            if matching_examples:
                has_examples = False
                few_shot_lines = []
                
                for grade in ["EXCELLENT", "GOOD", "MODERATE", "BAD", "BANNED"]:
                    if grade in matching_examples and matching_examples[grade]:
                        if not has_examples:
                            few_shot_lines.insert(0, "<few_shot_examples>")
                            few_shot_lines.insert(1, "Previous iteration examples for THIS EXACT criterion:")
                            few_shot_lines.insert(2, "")
                            has_examples = True
                        
                        few_shot_lines.append(f"{grade}:")
                        for ex in matching_examples[grade][:2]:
                            few_shot_lines.append(f"  - {ex}")
                        few_shot_lines.append("")
                
                if has_examples:
                    few_shot_lines.append("Generate variations that learn from EXCELLENT/GOOD patterns,")
                    few_shot_lines.append("avoid BAD patterns, and NEVER replicate BANNED augmentations.")
                    few_shot_lines.append("</few_shot_examples>")
                    few_shot_lines.append("")
                    
                    few_shot_section = "\n".join(few_shot_lines)
                    print(f"  [ITERATION] Injected few-shot examples for [{aspect_name}][{aspect.aspect_index}]")
        
        prompt = f"""Generate {num_augment} variations of this criterion (EFFICACY FOCUS).

Context: {mechanism}, {endpoint}, {phase}, {failure_reason}

<efficacy_gap_context>
{efficacy_gap_summary}
</efficacy_gap_context>

Original: {original_value}
Type: {aspect_type_cat} ({impact_level} impact)
Strategy: {strategy}

{few_shot_section}{guidance}

Requirements:
- Objective & measurable (use thresholds, timeframes, specific terms)
- EFFICACY-AWARE: Consider BOTH directions for eligibility modifications:
  * BROADENING: If the original criterion is overly restrictive (e.g., requiring extensive
    prior treatment failure), generate variations that relax it to include patients with
    potentially larger treatment effects
  * ENRICHING: If the original criterion is too permissive, generate variations that select
    for patients more likely to respond based on mechanism-aligned characteristics
  * The strategy field indicates which direction — follow it
- For biomarkers: specify assay, threshold, validated markers
- For disease: specify stage, prior therapy line, mechanism-aligned
- Avoid vague: "anticipated", "expected", "likely", "may"
- Ready to use as-is

Generate {num_augment} distinct variations.

<output_format>
<augmentations>
<augmentation>[variation 1]</augmentation>
<augmentation>[variation 2]</augmentation>
</augmentations>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse response
        pattern = r'<augmentation>(.*?)</augmentation>'
        matches = re.findall(pattern, response, re.DOTALL)
        
        augmentations = [match.strip() for match in matches]
        
        print(f"  [PARSE] Extracted {len(augmentations)} augmentations")
        
        # Ensure we have at least num_augment
        if len(augmentations) < num_augment:
            print(f"  [WARNING] Only got {len(augmentations)}/{num_augment} augmentations")
            while len(augmentations) < num_augment:
                augmentations.append(f"{original_value}")
        
        return augmentations[:num_augment]
    
    def _generate_add_augmentations_list(
        self,
        aspect: Aspect,
        trial_data: Dict,
        trial_context,
        failure_analysis: str,
        num_augment: int,
        prev_rules: Optional[Dict] = None
    ) -> List[str]:
        """Generate ADD augmentations for list aspects (EFFICACY-FOCUSED: biomarker enrichment, NO few-shot)."""
        
        failure_reason = trial_data.get('failure_reason', 'unknown')
        
        # Get efficacy gap context
        efficacy_gap_summary = "Efficacy failure detected"
        if hasattr(trial_context, 'to_dict'):
            context_dict = trial_context.to_dict()
            if 'efficacy_gap_profile' in context_dict:
                egp = context_dict['efficacy_gap_profile']
                efficacy_gap_summary = f"""Endpoint: {egp.get('endpoint', 'Unknown')}
Observed: {egp.get('observed_result', 'N/A')}, Expected: {egp.get('expected_result', 'N/A')}
Gap: {egp.get('efficacy_gap', 0.0)}%
Missing Enrichment: {egp.get('missing_enrichment_hint', 'None')}"""
        
        aspect_name = aspect.aspect_name
        aspect_type_cat = "INCLUSION" if "inclusion" in aspect_name else "EXCLUSION"
        strategy = aspect.analysis.strategy
        impact_level = aspect.analysis.impact_level
        
        # Get mechanism context
        mechanism = trial_context.mechanism_of_action if trial_context else "Unknown"
        endpoint = trial_context.primary_endpoint_type if trial_context else "Unknown"
        phase = trial_context.phase if trial_context else "Unknown"
        
        # Extract failure-specific guidance (EFFICACY-FOCUSED)
        guidance = self._get_failure_specific_guidance_efficacy(failure_reason, "ADD", aspect_type_cat)
        
        prompt = f"""Generate {num_augment} NEW {aspect_type_cat} criteria (EFFICACY FOCUS: BIOMARKER ENRICHMENT).

Context: {mechanism}, {endpoint}, {phase}, {failure_reason}

<efficacy_gap_context>
{efficacy_gap_summary}
</efficacy_gap_context>

Need: {strategy}

{guidance}

Critical - Must be:
- Objective (specify assay, threshold, measurement method) NOT subjective ("anticipated", "likely")
- Mechanism-aligned: criteria should select for patients where the drug's mechanism is most
  likely to produce a measurable treatment effect
- This can include:
  * Biomarker-based predictive enrichment (validated markers with assay details)
  * Clinical characteristic selection (baseline disease activity, prior treatment history)
  * Baseline disease severity thresholds (ensure measurable room for improvement)
- Consider the failure analysis: if the problem was a diluted effect in a broad population,
  add enrichment criteria. If the problem was something else, the added criteria should
  address that specific gap.
- Measurable at screening/baseline
- Include prevalence estimate if known
- Distinct variations

Generate {num_augment} new biomarker enrichment criteria.

<output_format>
<augmentations>
<augmentation>[new criterion 1]</augmentation>
<augmentation>[new criterion 2]</augmentation>
</augmentations>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse response
        pattern = r'<augmentation>(.*?)</augmentation>'
        matches = re.findall(pattern, response, re.DOTALL)
        
        augmentations = [match.strip() for match in matches]
        
        print(f"  [PARSE] Extracted {len(augmentations)} new criteria")
        
        # Ensure we have at least num_augment
        if len(augmentations) < num_augment:
            print(f"  [WARNING] Only got {len(augmentations)}/{num_augment} augmentations")
            while len(augmentations) < num_augment:
                augmentations.append(f"New biomarker enrichment criterion for {mechanism}")
        
        return augmentations[:num_augment]
    
    # ========================================================================
    # STRING AUGMENTATIONS (MODIFY ONLY - ADD not supported)
    # ========================================================================
    
    def _generate_modify_augmentations_dosage(
        self,
        aspect: Aspect,
        trial_data: Dict,
        trial_context,
        failure_analysis: str,
        num_augment: int,
        prev_rules: Optional[Dict] = None
    ) -> List[str]:
        """Generate DOSAGE modifications to INCREASE efficacy (OPPOSITE of safety) with few-shot."""
        
        failure_reason = trial_data.get('failure_reason', 'unknown')
        
        # Get efficacy gap context
        efficacy_gap_summary = "Efficacy failure detected"
        if hasattr(trial_context, 'to_dict'):
            context_dict = trial_context.to_dict()
            if 'efficacy_gap_profile' in context_dict:
                egp = context_dict['efficacy_gap_profile']
                efficacy_gap_summary = f"""Endpoint: {egp.get('endpoint', 'Unknown')}
Observed: {egp.get('observed_result', 'N/A')}, Expected: {egp.get('expected_result', 'N/A')}
Gap: {egp.get('efficacy_gap', 0.0)}%"""
        
        original_dosage = aspect.original_value
        dosage_text = original_dosage if len(original_dosage) <= 1000 else original_dosage[:1000] + "..."
        
        strategy = aspect.analysis.strategy
        
        # Get mechanism context
        mechanism = trial_context.mechanism_of_action if trial_context else "Unknown"
        phase = trial_context.phase if trial_context else "Unknown"
        
        # NOVELTY 3: Check for few-shot examples (STRING aspects with index="None")
        few_shot_section = ""
        if prev_rules:
            matching_examples = self._get_matching_examples_string(aspect, prev_rules)
            
            if matching_examples:
                has_examples = False
                few_shot_lines = []
                
                for grade in ["EXCELLENT", "GOOD", "MODERATE", "BAD", "BANNED"]:
                    if grade in matching_examples and matching_examples[grade]:
                        if not has_examples:
                            few_shot_lines.insert(0, "<few_shot_examples>")
                            few_shot_lines.insert(1, "Previous iteration examples for dosage modifications:")
                            few_shot_lines.insert(2, "")
                            has_examples = True
                        
                        few_shot_lines.append(f"{grade}:")
                        for ex in matching_examples[grade][:2]:
                            few_shot_lines.append(f"  - {ex}")
                        few_shot_lines.append("")
                
                if has_examples:
                    few_shot_lines.append("Generate variations that learn from EXCELLENT/GOOD patterns,")
                    few_shot_lines.append("avoid BAD patterns, and NEVER replicate BANNED augmentations.")
                    few_shot_lines.append("</few_shot_examples>")
                    few_shot_lines.append("")
                    
                    few_shot_section = "\n".join(few_shot_lines)
                    print(f"  [ITERATION] Injected few-shot examples for dosage")
        
        prompt = f"""Generate {num_augment} DOSAGE modifications to INCREASE efficacy signal (EFFICACY FOCUS).

<original_dosage>{dosage_text}</original_dosage>

<efficacy_gap_context>
{efficacy_gap_summary}
</efficacy_gap_context>

<context>
Mechanism: {mechanism}
Phase: {phase}
Failure: {failure_reason}
Strategy: {strategy}
</context>

{few_shot_section}<dosage_modification_strategies_efficacy>
Modify the FULL REGIMEN, not just dose magnitude. Consider ALL of these dimensions:

DOSE MAGNITUDE:
1. DOSE ESCALATION: Increase total daily dose by 25-50%
2. LOADING DOSE: Add loading dose to achieve steady-state faster
3. DOSE RANGE SHIFT: If multiple dose arms, shift range upward or widen it

ROUTE AND FORMULATION:
4. ROUTE OPTIMIZATION: Switch route of administration if current route has suboptimal
   bioavailability, adherence, or PK profile for the target indication
5. FORMULATION CHANGE: Modify formulation for better absorption, longer half-life,
   or improved patient compliance (e.g., extended-release, depot, different concentration)

SCHEDULE AND FREQUENCY:
6. DOSE-DENSE SCHEDULING: Increase frequency to maximize cumulative exposure
7. EXTENDED TREATMENT DURATION: Continuous vs intermittent to maximize exposure
8. TITRATION TO EFFICACY: Start low, escalate based on response/tolerance

TREATMENT PARADIGM:
9. TREATMENT CONTEXT: Change how the investigational drug relates to other therapies —
   e.g., if given as standalone, consider whether adding it to maintained background
   therapy would better demonstrate efficacy; if background therapy is being removed,
   consider whether keeping it stable would preserve the efficacy signal
10. COMBINATION DOSING: Add synergistic agent to enhance efficacy

IMPORTANT: Each variation should specify a COMPLETE regimen (dose, route, frequency,
duration, and relationship to concomitant therapies). Do not just change one number —
consider whether the full regimen design is optimal for demonstrating efficacy.
</dosage_modification_strategies_efficacy>

<requirements>
Select {num_augment} variations that:
- Increase estimated response rate by ≥30%
- Maintain tolerable safety profile (avoid Grade 4+ toxicity)
- Are OPERATIONALIZABLE:
  * Specify exact mg
  * Specify frequency (QD, BID, weekly, Q3W)
  * Specify duration
  * If conditional, specify threshold/trigger (e.g., "if no response at week 4")
- Use proper dosing format: "[dose] [unit] [frequency] [for duration/schedule]"
- Evidence-based (Phase 1 PK/PD data, dose-finding studies)
</requirements>

<output_format>
<augmentations>
<augmentation>
<dosage_modification>[complete dosing regimen]</dosage_modification>
<rationale>[Why this increases efficacy, estimated impact]</rationale>
</augmentation>
<!-- Repeat for {num_augment} variations -->
</augmentations>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse response
        pattern = r'<dosage_modification>(.*?)</dosage_modification>'
        matches = re.findall(pattern, response, re.DOTALL)
        
        augmentations = [match.strip() for match in matches]
        
        print(f"  [PARSE] Extracted {len(augmentations)} dosage modifications")
        
        # Ensure we have at least num_augment
        if len(augmentations) < num_augment:
            print(f"  [WARNING] Only got {len(augmentations)}/{num_augment} augmentations")
            while len(augmentations) < num_augment:
                augmentations.append(f"Optimized dose regimen for efficacy")
        
        return augmentations[:num_augment]
    
    def _generate_modify_augmentations_outcome(
        self,
        aspect: Aspect,
        trial_data: Dict,
        trial_context,
        failure_analysis: str,
        num_augment: int,
        prev_rules: Optional[Dict] = None
    ) -> List[str]:
        """Generate TARGET_PRIMARY_OUTCOME modifications (EFFICACY-FOCUSED: feasibility) with few-shot."""
        
        failure_reason = trial_data.get('failure_reason', 'unknown')
        
        # Get efficacy gap context
        efficacy_gap_summary = "Efficacy failure detected"
        if hasattr(trial_context, 'to_dict'):
            context_dict = trial_context.to_dict()
            if 'efficacy_gap_profile' in context_dict:
                egp = context_dict['efficacy_gap_profile']
                efficacy_gap_summary = f"""Endpoint: {egp.get('endpoint', 'Unknown')}
Observed: {egp.get('observed_result', 'N/A')}, Expected: {egp.get('expected_result', 'N/A')}
Gap: {egp.get('efficacy_gap', 0.0)}%"""
        
        original_outcome = aspect.original_value
        outcome_text = original_outcome if len(original_outcome) <= 1000 else original_outcome[:1000] + "..."
        
        strategy = aspect.analysis.strategy
        
        # Get mechanism context
        mechanism = trial_context.mechanism_of_action if trial_context else "Unknown"
        endpoint_type = trial_context.primary_endpoint_type if trial_context else "Unknown"
        phase = trial_context.phase if trial_context else "Unknown"
        
        # NOVELTY 3: Check for few-shot examples (STRING aspects with index="None")
        few_shot_section = ""
        if prev_rules:
            matching_examples = self._get_matching_examples_string(aspect, prev_rules)
            
            if matching_examples:
                has_examples = False
                few_shot_lines = []
                
                for grade in ["EXCELLENT", "GOOD", "MODERATE", "BAD", "BANNED"]:
                    if grade in matching_examples and matching_examples[grade]:
                        if not has_examples:
                            few_shot_lines.insert(0, "<few_shot_examples>")
                            few_shot_lines.insert(1, "Previous iteration examples for outcome modifications:")
                            few_shot_lines.insert(2, "")
                            has_examples = True
                        
                        few_shot_lines.append(f"{grade}:")
                        for ex in matching_examples[grade][:2]:
                            few_shot_lines.append(f"  - {ex}")
                        few_shot_lines.append("")
                
                if has_examples:
                    few_shot_lines.append("Generate variations that learn from EXCELLENT/GOOD patterns,")
                    few_shot_lines.append("avoid BAD patterns, and NEVER replicate BANNED augmentations.")
                    few_shot_lines.append("</few_shot_examples>")
                    few_shot_lines.append("")
                    
                    few_shot_section = "\n".join(few_shot_lines)
                    print(f"  [ITERATION] Injected few-shot examples for target_primary_outcome")
        
        prompt = f"""Generate {num_augment} TARGET PRIMARY OUTCOME modifications (EFFICACY FOCUS: FEASIBILITY).

<original_outcome>{outcome_text}</original_outcome>

<efficacy_gap_context>
{efficacy_gap_summary}
</efficacy_gap_context>

<context>
Mechanism: {mechanism}
Endpoint Type: {endpoint_type}
Phase: {phase}
Failure: {failure_reason}
Strategy: {strategy}
</context>

{few_shot_section}<outcome_modification_strategies_efficacy>
For efficacy failures, outcome modifications should address the FULL ENDPOINT PARADIGM:

ENDPOINT SELECTION:
1. SWITCH HIERARCHY: Replace an overly ambitious primary with a more achievable one
2. COMPOSITE ENDPOINT: Combine multiple measures to increase detection sensitivity

ENDPOINT STRUCTURE:
3. CONSOLIDATE MULTIPLE PRIMARIES: If the trial has multiple co-primary endpoints and
   failure was driven by one dimension, consider keeping the strongest endpoint as the
   single primary and demoting others to key secondary endpoints. This reduces the
   statistical bar while preserving the clinical decision value.
4. REFRAME SUCCESS CRITERIA: Change how success is defined on the same endpoint —
   different threshold, different statistical test, different comparator reference

COMPARATOR REFERENCE:
5. CHANGE COMPARATOR REFERENCE: If the endpoint is currently defined against an external
   benchmark or fixed threshold, consider whether defining it against a concurrent control
   arm would be more achievable. If against placebo, consider active comparator.
6. ADD CONCURRENT CONTROL: If the trial currently uses a single-arm design with a fixed
   success criterion, consider adding a concurrent comparator arm to allow a relative
   comparison rather than an absolute one.

MEASUREMENT APPROACH:
7. CHANGE RESPONSE CRITERIA: Use criteria aligned with mechanism
8. ADJUST TIMEPOINT: Move assessment to a timepoint better matched to the drug's
   expected time to effect
9. EXTEND FOLLOW-UP: Allow more time for effect to manifest

IMPORTANT: Each variation should specify a COMPLETE endpoint description including what
is measured, against what reference, at what timepoint, and with what success criteria.
Consider whether the endpoint change is coupled with other necessary design changes
(e.g., adding a comparator arm requires changes to randomization and sample size).
</outcome_modification_strategies_efficacy>

<requirements>
Select {num_augment} variations that:
- More achievable than original (reduce sample size or timeline)
- Maintain clinical meaningfulness and regulatory acceptability
- Are MEASURABLE and OBJECTIVE
- Specify:
  * What is measured
  * When it's measured (timepoint)
  * Success criteria/threshold
  * Assessment method (RECIST, iRECIST, etc.)
- Validated surrogate if switching from OS
</requirements>

<output_format>
<augmentations>
<augmentation>
<outcome_modification>[complete outcome description]</outcome_modification>
<rationale>[Why this is more feasible while maintaining validity]</rationale>
</augmentation>
<!-- Repeat for {num_augment} variations -->
</augmentations>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        # Parse response
        pattern = r'<outcome_modification>(.*?)</outcome_modification>'
        matches = re.findall(pattern, response, re.DOTALL)
        
        augmentations = [match.strip() for match in matches]
        
        print(f"  [PARSE] Extracted {len(augmentations)} outcome modifications")
        
        # Ensure we have at least num_augment
        if len(augmentations) < num_augment:
            print(f"  [WARNING] Only got {len(augmentations)}/{num_augment} augmentations")
            while len(augmentations) < num_augment:
                augmentations.append(f"More feasible efficacy endpoint")
        
        return augmentations[:num_augment]
    
    def _generate_modify_augmentations_generic_string(
        self,
        aspect: Aspect,
        trial_data: Dict,
        trial_context,
        failure_analysis: str,
        num_augment: int,
        prev_rules: Optional[Dict] = None
    ) -> List[str]:
        """Fallback for unknown string aspects."""
        
        original_value = aspect.original_value
        value_text = original_value if len(original_value) <= 1000 else original_value[:1000] + "..."
        
        prompt = f"""Generate {num_augment} modifications for this aspect.

<original_value>{value_text}</original_value>

<context>
Aspect: {aspect.aspect_name}
Strategy: {aspect.analysis.strategy}
</context>

Generate {num_augment} variations that address the strategy.

<output_format>
<augmentations>
<augmentation>[variation 1]</augmentation>
<augmentation>[variation 2]</augmentation>
</augmentations>
</output_format>"""
        
        response = self.llm.chat(prompt)
        
        pattern = r'<augmentation>(.*?)</augmentation>'
        matches = re.findall(pattern, response, re.DOTALL)
        
        augmentations = [match.strip() for match in matches]
        
        return augmentations[:num_augment] if augmentations else [original_value] * num_augment
    
    # ========================================================================
    # NOVELTY 3: FEW-SHOT MATCHING (SUPPORTS BOTH LIST AND STRING)
    # ========================================================================
    
    def _get_matching_examples(self, aspect: Aspect, prev_rules: Optional[Dict]) -> Optional[Dict]:
        """
        Extract examples matching exact (aspect_name, aspect_index, action_type) tuple.
        For LIST aspects only (aspect_index is not None).
        """
        
        if not prev_rules or "seen_indices" not in prev_rules:
            return None
        
        aspect_name = aspect.aspect_name
        aspect_index = aspect.aspect_index
        action_type = aspect.analysis.action_type
        
        # String aspects or ADD actions: use _get_matching_examples_string instead
        if aspect.aspect_type == 'string' or action_type == "ADD" or aspect_index is None:
            return None
        
        # Navigate to exact match
        seen_indices = prev_rules.get("seen_indices", {})
        aspect_dict = seen_indices.get(aspect_name, {})
        index_key = str(aspect_index)
        
        if index_key not in aspect_dict:
            return None
        
        index_data = aspect_dict[index_key]
        
        # Verify action_type matches
        if index_data.get("action_type") != action_type:
            return None
        
        # Extract examples
        examples = index_data.get("examples", {})
        
        # Filter out empty lists
        filtered_examples = {
            grade: augs for grade, augs in examples.items() if augs
        }
        
        if not filtered_examples:
            return None
        
        return filtered_examples
    
    def _get_matching_examples_string(self, aspect: Aspect, prev_rules: Optional[Dict]) -> Optional[Dict]:
        """
        Extract examples for STRING aspects (dosage, target_primary_outcome).
        Uses index="None" key in prev_rules.
        """
        
        if not prev_rules or "seen_indices" not in prev_rules:
            return None
        
        aspect_name = aspect.aspect_name
        action_type = aspect.analysis.action_type
        
        # Only for STRING aspects
        if aspect.aspect_type != 'string':
            return None
        
        # Navigate to string aspect examples (stored with index="None")
        seen_indices = prev_rules.get("seen_indices", {})
        aspect_dict = seen_indices.get(aspect_name, {})
        index_key = "None"  # STRING marker
        
        if index_key not in aspect_dict:
            return None
        
        index_data = aspect_dict[index_key]
        
        # Verify action_type matches
        if index_data.get("action_type") != action_type:
            return None
        
        # Extract examples
        examples = index_data.get("examples", {})
        
        # Filter out empty lists
        filtered_examples = {
            grade: augs for grade, augs in examples.items() if augs
        }
        
        if not filtered_examples:
            return None
        
        return filtered_examples
    
    # ========================================================================
    # HELPER FUNCTIONS
    # ========================================================================
    
    def _get_failure_specific_guidance_efficacy(
        self, 
        failure_reason: str, 
        action_type: str, 
        aspect_type: str
    ) -> str:
        """Extract failure-specific guidance (EFFICACY-FOCUSED)."""
        
        failure_lower = failure_reason.lower()
        
        # EFFICACY FAILURE (most common for this agent)
        if "efficacy" in failure_lower or "inefficacy" in failure_lower or "failed" in failure_lower:
            if action_type == "MODIFY":
                if "INCLUSION" in aspect_type:
                    return """Guidance (EFFICACY FOCUS):
- Consider BOTH directions based on failure context:
  * BROADEN if the population is too restrictive (e.g., requiring extensive prior treatment
    history that attenuates the expected treatment effect — a broader population may show
    a larger treatment-vs-control difference)
  * ENRICH if the population is too heterogeneous (select for patients most likely to respond
    based on mechanism-aligned biomarkers or clinical characteristics)
- The correct direction depends on the specific failure: read the failure analysis carefully
  to determine whether the problem is an attenuated effect (→ broaden) or a diluted effect (→ enrich)
- Remove procedural barriers that don't affect efficacy
- Target likely responders based on mechanism
- Ensure adequate baseline disease activity (not too restrictive, not too mild)"""
                else:  # EXCLUSION
                    return """Guidance (EFFICACY FOCUS):
- KEEP safety exclusions (safety agent handles those)
- Remove non-safety exclusions that unnecessarily reduce eligible pool
- Consider whether any exclusion requiring specific prior treatment history is too restrictive
  and whether removing or relaxing it would capture patients with larger expected treatment effect
- Focus on enriching responders via inclusions, not excluding non-responders"""
            else:  # ADD
                if "INCLUSION" in aspect_type:
                    return """Guidance (EFFICACY FOCUS):
- Add mechanism-aligned selection criteria:
  * Biomarker enrichment (validated predictive markers with assay details)
  * Clinical characteristic selection (disease severity, prior treatment history)
  * Baseline disease activity thresholds (ensure enrolled patients have measurable disease)
- Consider whether the failure analysis suggests enrichment (select likely responders)
  or broadening (include patients with larger expected effect) — add criteria accordingly
- Specify validated markers with assay details
- Include prevalence estimate when possible
- Target responder populations based on mechanism"""
                else:  # EXCLUSION
                    return """Guidance (EFFICACY FOCUS):
- Generally avoid adding exclusions for efficacy
- If needed, exclude populations known to have zero benefit
- Keep minimal - focus on inclusions instead"""
        
        # ENROLLMENT FAILURE (secondary - rare for efficacy agent)
        elif "enroll" in failure_lower:
            if action_type == "MODIFY":
                if "INCLUSION" in aspect_type:
                    return """Guidance:
- Broaden definitions to increase pool
- Lower non-critical thresholds
- Remove unnecessary procedural requirements
- Maintain efficacy-relevant criteria"""
                else:  # EXCLUSION
                    return """Guidance:
- Narrow overly broad criteria
- Keep safety-critical exclusions
- Remove barriers to enrollment"""
            else:  # ADD
                return """Guidance:
- Add enrichment criteria if needed
- Balance enrollment vs efficacy
- Target responders while maintaining feasibility"""
        
        # SAFETY FAILURE (rare for efficacy agent, but handle)
        elif "safety" in failure_lower or "adverse" in failure_lower:
            if action_type == "MODIFY":
                return """Guidance:
- Safety failures should be handled by safety agent
- If modifying for efficacy, maintain safety protections
- Don't compromise patient safety for efficacy gains"""
            else:  # ADD
                return """Guidance:
- Safety criteria should be added by safety agent
- Focus on efficacy enrichment instead"""
        
        # FALLBACK
        else:
            return """Guidance:
- Make criteria objective and measurable
- Focus on patient selection for efficacy
- Align with mechanism of action
- Target responder populations"""