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
from utils.agent_utils import Aspect, Augment, Metadata, SAFETY_CONFIG, extract_aspect_value

STRING_ASPECT_COLUMN_MAPPING = {
    "target_primary_outcome": "primary_outcome",
    "dosage": "dosage"  # Already matches, but explicit is better
}

class AugmentAgent:
    """
    Safety-focused Augment Agent with dosage-aware augmentation.
    
    Key Features (Novelty):
    1. Strategy classification batching (1 LLM call before loop, cached by global_pool)
    2. Adaptive num_augment based on variance percentiles (2-10 augmentations)
    3. Few-shot learning for STRING aspects (dosage, target_primary_outcome)
    4. Graded examples (EXCELLENT/GOOD/MODERATE/BAD/BANNED)
    
    Action-type aware:
    - MODIFY (list): Generate diverse relaxations/modifications (with few-shot examples)
    - MODIFY (string - dosage): Generate dose reductions, fractionation, titration
    - MODIFY (string - target_primary_outcome): Generate endpoint modifications
    - DELETE: Return empty string (no LLM call)
    - ADD (list): Generate new criteria from scratch (no few-shot)
    - ADD (string): Not supported for scalar values
    """
    
    def __init__(self, llm_agent: LLMAgent):
        self.llm = llm_agent
        self.agent_name = "SafetyAugmentAgent"
        self.step_type = "augmentation"
        self.config = SAFETY_CONFIG
    
    def execute(self, retrial_chain, num_augment: int = 3, prev_rules_path: Optional[str] = None, global_pool=None):
        """
        Execute augmentation with safety focus, adaptive num_augment, and aspect-type awareness.
        
        Args:
            retrial_chain: Chain with trial_data and aspect_li
            num_augment: Base number of augmentations (will be adapted per aspect)
            prev_rules_path: Path to previous iteration's augment_rules.json
            global_pool: GlobalKnowledgePool for strategy classification and adaptive num_augment
        """
        
        # Load previous rules if available (iteration 2+)
        prev_rules = None
        if prev_rules_path and os.path.exists(prev_rules_path):
            with open(prev_rules_path, 'r') as f:
                prev_rules = json.load(f)
            print(f"\n  [ITERATION] Loaded augment rules from: {prev_rules_path}")
        
        # ========================================================================
        # NOVELTY 1: BATCH CLASSIFY STRATEGIES (before aspect loop)
        # ========================================================================
        
        strategy_categories = self._batch_classify_strategies(retrial_chain, global_pool)
        
        # ========================================================================
        # PROCESS EACH ASPECT
        # ========================================================================
        
        for aspect in retrial_chain.aspect_li:
            action_type = aspect.analysis.action_type
            aspect_type = aspect.aspect_type
            aspect_label = f"[{aspect.aspect_name}][{aspect.aspect_index if aspect.aspect_index is not None else 'ADD/SCALAR'}]"
            
            print(f"\n{'='*80}")
            print(f"Augmenting: {aspect_label} ({action_type}, type={aspect_type})")
            print(f"{'='*80}")
            
            # ====================================================================
            # NOVELTY 2: COMPUTE ADAPTIVE NUM_AUGMENT (per aspect)
            # ====================================================================
            
            adaptive_num_augment = self._compute_adaptive_num_augment(
                aspect=aspect,
                base_num_augment=num_augment,
                strategy_categories=strategy_categories,
                global_pool=global_pool
            )
            
            # ====================================================================
            # GENERATE AUGMENTATIONS
            # ====================================================================
            
            augmentations = self._generate_augmentations(
                aspect=aspect,
                trial_data=retrial_chain.trial_data,
                trial_context=retrial_chain.trial_context,
                failure_analysis=retrial_chain.failure_analysis,
                num_augment=adaptive_num_augment,  # Use adaptive count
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
    # NOVELTY 1: BATCH STRATEGY CLASSIFICATION
    # ========================================================================
    
    def _batch_classify_strategies(self, retrial_chain, global_pool) -> Dict[str, str]:
        """
        Batch classify all strategies ONCE before aspect loop.
        
        Returns:
            Dict mapping strategy → category
        """
        
        if not global_pool:
            print(f"  [STRATEGY] No global pool provided, skipping classification")
            return {}
        
        # Extract strategies for MODIFY/ADD actions only
        strategies = []
        action_types = []
        
        for aspect in retrial_chain.aspect_li:
            action_type = aspect.analysis.action_type
            
            if action_type in ["MODIFY", "ADD"]:
                strategy = aspect.analysis.strategy
                strategies.append(strategy)
                action_types.append(action_type)
        
        if not strategies:
            print(f"  [STRATEGY] No MODIFY/ADD actions to classify")
            return {}
        
        # Batch classify (1 LLM call, cached)
        strategy_categories = global_pool.classify_strategies_batch(
            strategies=strategies,
            action_types=action_types,
            llm_agent=self.llm
        )
        
        print(f"  [STRATEGY] Classified {len(strategies)} strategies")
        
        return strategy_categories
    
    # ========================================================================
    # NOVELTY 2: ADAPTIVE NUM_AUGMENT
    # ========================================================================
    
    def _compute_adaptive_num_augment(
        self,
        aspect: Aspect,
        base_num_augment: int,
        strategy_categories: Dict[str, str],
        global_pool
    ) -> int:
        """
        Compute adaptive num_augment based on variance percentile.
        
        Returns:
            Adaptive number of augmentations (2-10)
        """
        
        action_type = aspect.analysis.action_type
        
        # DELETE: always 1 augmentation (empty string)
        if action_type == "DELETE":
            return 1
        
        # No global pool: use base
        if not global_pool:
            return base_num_augment
        
        # Get category from strategy classification
        strategy = aspect.analysis.strategy
        category = strategy_categories.get(strategy)
        
        if not category:
            # Fallback: no category found, use base
            return base_num_augment
        
        # Call global pool's adaptive algorithm
        adaptive_num_augment = global_pool.get_adaptive_num_augment(
            aspect_name=aspect.aspect_name,
            aspect_index=aspect.aspect_index,
            action_type=action_type,
            category=category,
            base_num_augment=base_num_augment
        )
        
        return adaptive_num_augment
    
    # ========================================================================
    # GENERATE AUGMENTATIONS (dispatcher)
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
        """Generate MODIFY augmentations for list aspects (eligibility criteria)."""
        
        failure_reason = trial_data.get('failure_reason', 'unknown')
        adverse_events = trial_data.get('adverse_events', 'Not specified')
        ae_summary = adverse_events if len(adverse_events) <= 300 else adverse_events[:300] + "..."
        
        aspect_name = aspect.aspect_name
        aspect_type_cat = "INCLUSION" if "inclusion" in aspect_name else "EXCLUSION"
        original_value = aspect.original_value
        strategy = aspect.analysis.strategy
        impact_level = aspect.analysis.impact_level
        
        # Get mechanism context
        mechanism = trial_context.mechanism_of_action if trial_context else "Unknown"
        endpoint = trial_context.primary_endpoint_type if trial_context else "Unknown"
        phase = trial_context.phase if trial_context else "Unknown"
        
        # Extract failure-specific guidance (SAFETY-FOCUSED)
        guidance = self._get_failure_specific_guidance_safety(failure_reason, "MODIFY", aspect_type_cat)
        
        # ====================================================================
        # NOVELTY 3: FEW-SHOT EXAMPLES (for list aspects)
        # ====================================================================
        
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
        
        prompt = f"""Generate {num_augment} variations of this criterion (SAFETY FOCUS).

Context: {mechanism}, {endpoint}, {phase}, {failure_reason}

<adverse_events_context>
{ae_summary}
</adverse_events_context>

Original: {original_value}
Type: {aspect_type_cat} ({impact_level} impact)
Strategy: {strategy}

{few_shot_section}{guidance}

Requirements:
- Objective & measurable (use thresholds, timeframes, specific terms)
- SAFETY-AWARE: If modifying safety exclusion, maintain or strengthen protection
- Avoid vague: "anticipated", "expected", "likely", "may", "severe without definition"
- For drugs: specify classes, not "any drugs"
- For conditions: specify grades/severity levels
- For organ function: use specific lab thresholds (e.g., "AST >2x ULN", "CrCl <60 mL/min")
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
        """Generate ADD augmentations for list aspects (SAFETY-FOCUSED)."""
        
        failure_reason = trial_data.get('failure_reason', 'unknown')
        adverse_events = trial_data.get('adverse_events', 'Not specified')
        ae_summary = adverse_events if len(adverse_events) <= 300 else adverse_events[:300] + "..."
        
        aspect_name = aspect.aspect_name
        aspect_type_cat = "INCLUSION" if "inclusion" in aspect_name else "EXCLUSION"
        strategy = aspect.analysis.strategy
        impact_level = aspect.analysis.impact_level
        
        # Get mechanism context
        mechanism = trial_context.mechanism_of_action if trial_context else "Unknown"
        endpoint = trial_context.primary_endpoint_type if trial_context else "Unknown"
        phase = trial_context.phase if trial_context else "Unknown"
        
        # Extract failure-specific guidance (SAFETY-FOCUSED)
        guidance = self._get_failure_specific_guidance_safety(failure_reason, "ADD", aspect_type_cat)
        
        prompt = f"""Generate {num_augment} NEW {aspect_type_cat} criteria (SAFETY FOCUS).

Context: {mechanism}, {endpoint}, {phase}, {failure_reason}

<adverse_events_context>
{ae_summary}
</adverse_events_context>

Need: {strategy}

{guidance}

Critical - Must be:
- Objective (grades, scores, measurements, lab thresholds) NOT subjective ("anticipated", "likely")
- Specific threshold + timing + measurement method
- SAFETY-PROTECTIVE: For exclusions, use organ-specific thresholds
- Measurable at screening/baseline
- Distinct variations

Generate {num_augment} new criteria.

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
                augmentations.append(f"New safety exclusion criterion for {mechanism}")
        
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
        """Generate DOSAGE modifications to reduce toxicity."""
        
        failure_reason = trial_data.get('failure_reason', 'unknown')
        adverse_events = trial_data.get('adverse_events', 'Not specified')
        ae_summary = adverse_events if len(adverse_events) <= 300 else adverse_events[:300] + "..."
        
        original_dosage = aspect.original_value
        dosage_text = original_dosage if len(original_dosage) <= 1000 else original_dosage[:1000] + "..."
        
        strategy = aspect.analysis.strategy
        
        # Get mechanism context
        mechanism = trial_context.mechanism_of_action if trial_context else "Unknown"
        phase = trial_context.phase if trial_context else "Unknown"
        
        # ====================================================================
        # NOVELTY 3: FEW-SHOT EXAMPLES (for string aspects - NEW)
        # ====================================================================
        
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
        
        prompt = f"""Generate {num_augment} DOSAGE modifications to reduce adverse events.

<original_dosage>{dosage_text}</original_dosage>

<adverse_events>
{ae_summary}
</adverse_events>

<context>
Mechanism: {mechanism}
Phase: {phase}
Failure: {failure_reason}
Strategy: {strategy}
</context>

{few_shot_section}<dosage_modification_strategies>
1. DOSE REDUCTION:
   - Reduce total daily dose by 25-50%
   - Example: "80mg once daily" → "40mg once daily" or "60mg once daily"

2. FRACTIONATED DOSING:
   - Split dose to reduce Cmax (peak concentration → peak toxicity)
   - Example: "80mg once daily" → "40mg twice daily" (same total, lower peak)

3. TITRATION SCHEDULE:
   - Start low, escalate if tolerated based on safety monitoring
   - Example: "80mg once daily" → "40mg once daily for weeks 1-2, then 60mg once daily if AST/ALT <1.5x ULN"

4. INTERMITTENT/PULSE DOSING:
   - Reduce cumulative exposure for cumulative toxicities
   - Example: "80mg daily continuous" → "80mg on days 1-5, off days 6-7 of each week"

5. PATIENT-FACTOR ADJUSTED:
   - Reduce dose for vulnerable populations
   - Example: "80mg once daily" → "40mg once daily in patients >65 years or CrCl <60 mL/min"

6. LOADING DOSE ELIMINATION:
   - If original has loading dose causing acute toxicity
   - Example: "Loading 160mg day 1, then 80mg daily" → "80mg daily from day 1"
</dosage_modification_strategies>

<requirements>
Select {num_augment} variations that:
- Reduce estimated Grade 3+ toxicity by ≥30%
- Maintain dose intensity ≥60% of original (preserve efficacy)
- Are OPERATIONALIZABLE:
  * Specify exact mg
  * Specify frequency (QD, BID, TID)
  * Specify duration
  * If conditional, specify threshold/trigger (e.g., "if AST <2x ULN")
- Use proper dosing format: "[dose] [unit] [frequency] [for duration/schedule]"
- Include safety monitoring if titration used
</requirements>

<output_format>
<augmentations>
<augmentation>
<dosage_modification>[complete dosing regimen]</dosage_modification>
<rationale>[Why this reduces toxicity, estimated impact]</rationale>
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
                augmentations.append(f"Reduced dose regimen for safety")
        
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
        """Generate TARGET_PRIMARY_OUTCOME modifications (safety-driven)."""
        
        failure_reason = trial_data.get('failure_reason', 'unknown')
        adverse_events = trial_data.get('adverse_events', 'Not specified')
        ae_summary = adverse_events if len(adverse_events) <= 300 else adverse_events[:300] + "..."
        
        original_outcome = aspect.original_value
        outcome_text = original_outcome if len(original_outcome) <= 1000 else original_outcome[:1000] + "..."
        
        strategy = aspect.analysis.strategy
        
        # Get mechanism context
        mechanism = trial_context.mechanism_of_action if trial_context else "Unknown"
        endpoint_type = trial_context.primary_endpoint_type if trial_context else "Unknown"
        phase = trial_context.phase if trial_context else "Unknown"
        
        # ====================================================================
        # NOVELTY 3: FEW-SHOT EXAMPLES (for string aspects - NEW)
        # ====================================================================
        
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
        
        prompt = f"""Generate {num_augment} TARGET PRIMARY OUTCOME modifications (SAFETY-DRIVEN).

<original_outcome>{outcome_text}</original_outcome>

<adverse_events>
{ae_summary}
</adverse_events>

<context>
Mechanism: {mechanism}
Endpoint Type: {endpoint_type}
Phase: {phase}
Failure: {failure_reason}
Strategy: {strategy}
</context>

{few_shot_section}<outcome_modification_strategies_safety>
For safety failures, outcome modifications should:

1. EARLIER TIMEPOINT:
   - Detect safety signals sooner (allow early stopping)
   - Example: "Change from baseline at Week 12" → "Change from baseline at Week 4"

2. COMPOSITE SAFETY ENDPOINT:
   - Combine efficacy + safety
   - Example: "% achieving target BP" → "% achieving target BP without Grade 3+ adverse events"

3. DOSE-ADJUSTED EFFICACY:
   - Account for dose modifications
   - Example: "Response rate at 12 weeks" → "Response rate at 12 weeks, allowing dose reduction for toxicity"

4. TOLERABILITY-WEIGHTED:
   - Penalize efficacy if high toxicity
   - Example: "Tumor response rate" → "Composite: response rate - (0.5 × Grade 3+ event rate)"

5. SAFETY-QUALIFIED SUCCESS:
   - Add safety criteria to efficacy endpoint
   - Example: "Complete remission" → "Complete remission with treatment-emergent SAE rate <15%"

Note: Only suggest modifications if original outcome doesn't account for safety trade-offs.
</outcome_modification_strategies_safety>

<requirements>
Select {num_augment} variations that:
- Incorporate safety considerations into efficacy assessment
- Are MEASURABLE and OBJECTIVE
- Specify:
  * What is measured
  * When it's measured (timepoint)
  * Success criteria/threshold
  * Any safety qualifications
- Maintain clinical relevance
</requirements>

<output_format>
<augmentations>
<augmentation>
<outcome_modification>[complete outcome description]</outcome_modification>
<rationale>[Why this balances efficacy + safety]</rationale>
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
                augmentations.append(f"Safety-qualified outcome measure")
        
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
    # NOVELTY 3: FEW-SHOT MATCHING (supports STRING aspects)
    # ========================================================================
    
    def _get_matching_examples(self, aspect: Aspect, prev_rules: Optional[Dict]) -> Optional[Dict]:
        """
        Extract examples matching exact (aspect_name, aspect_index, action_type) tuple.
        
        NEW: Supports STRING aspects by matching with aspect_index=None (key="None").
        """
        
        if not prev_rules or "seen_indices" not in prev_rules:
            return None
        
        aspect_name = aspect.aspect_name
        aspect_index = aspect.aspect_index
        aspect_type = aspect.aspect_type
        action_type = aspect.analysis.action_type
        
        # Navigate to aspect_name level
        seen_indices = prev_rules.get("seen_indices", {})
        aspect_dict = seen_indices.get(aspect_name, {})
        
        # ====================================================================
        # STRING ASPECTS: Match by aspect_name only (use "None" as key)
        # ====================================================================
        
        if aspect_type == "string":
            index_key = "None"  # String aspects stored with "None" key
            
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
        
        # ====================================================================
        # ADD ACTIONS: No few-shot (generate from scratch)
        # ====================================================================
        
        elif action_type == "ADD":
            return None
        
        # ====================================================================
        # LIST ASPECTS: Match by aspect_name + index (existing logic)
        # ====================================================================
        
        else:
            if aspect_index is None:
                return None
            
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
    
    # ========================================================================
    # HELPER FUNCTIONS
    # ========================================================================
    
    def _get_failure_specific_guidance_safety(
        self, 
        failure_reason: str, 
        action_type: str, 
        aspect_type: str
    ) -> str:
        """Extract failure-specific guidance (SAFETY-FOCUSED)."""
        
        failure_lower = failure_reason.lower()
        
        # SAFETY FAILURE (most common for this agent)
        if "safety" in failure_lower or "adverse" in failure_lower or "toxic" in failure_lower:
            if action_type == "MODIFY":
                if "INCLUSION" in aspect_type:
                    return """Guidance (SAFETY FOCUS):
- MAINTAIN restrictiveness - don't over-relax
- Add biomarker/phenotype selection if relevant
- Ensure adequate baseline health"""
                else:  # EXCLUSION
                    return """Guidance (SAFETY FOCUS):
- TIGHTEN criteria - make more protective
- Replace vague terms with objective thresholds
- Add organ-specific lab limits (AST, CrCl, ANC, etc.)
- Specify drug classes instead of "any drugs"
- Define severity grades explicitly"""
            else:  # ADD
                if "INCLUSION" in aspect_type:
                    return """Guidance (SAFETY FOCUS):
- Add criteria requiring adequate organ function
- Require baseline safety labs within normal limits
- Consider biomarkers predicting low toxicity risk"""
                else:  # EXCLUSION
                    return """Guidance (SAFETY FOCUS):
- Add organ dysfunction thresholds (liver, kidney, bone marrow, heart)
- Specify contraindicated drug classes
- Define vulnerable populations to exclude
- Use objective lab/measurement thresholds"""
        
        # ENROLLMENT FAILURE (secondary)
        elif "enroll" in failure_lower:
            if action_type == "MODIFY":
                if "INCLUSION" in aspect_type:
                    return """Guidance:
- Broaden definitions cautiously (maintain safety)
- Lower non-safety thresholds
- Remove unnecessary procedural requirements"""
                else:  # EXCLUSION
                    return """Guidance:
- Narrow overly broad criteria (but keep safety-critical)
- Add objective definitions for vague safety terms"""
            else:  # ADD
                return """Guidance:
- Add enrichment criteria if needed
- Maintain safety focus"""
        
        # EFFICACY FAILURE (rare for safety agent, but handle)
        elif "efficacy" in failure_lower:
            if action_type == "MODIFY":
                return """Guidance:
- Balance enrichment with safety
- Tighten to target responders
- Don't compromise safety exclusions"""
            else:  # ADD
                return """Guidance:
- Add responder biomarkers
- Maintain safety protections"""
        
        # FALLBACK
        else:
            return """Guidance:
- Make criteria objective and measurable
- Maintain patient safety as priority
- Align with mechanism of action"""