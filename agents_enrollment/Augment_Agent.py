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
from utils.agent_utils import Aspect, Augment, Metadata


class AugmentAgent:
    """
    Augment Agent that generates operationalizable augmentation variations.
    
    Action-type aware:
    - MODIFY: Generate diverse relaxations/modifications (with few-shot examples from prev iteration)
    - DELETE: Return empty string (no LLM call)
    - ADD: Generate new criteria from scratch with objective requirements (no few-shot)
    """
    
    def __init__(self, llm_agent: LLMAgent):
        self.llm = llm_agent
        self.agent_name = "AugmentAgent"
        self.step_type = "augmentation"
    
    def execute(
        self, 
        retrial_chain, 
        num_augment: int = 3, 
        prev_rules_path: Optional[str] = None,
        global_pool=None  # NEW PARAMETER
    ):
        """Execute augmentation with adaptive num_augment from global pool."""
        
        input_data = retrial_chain.trial_data
        nct_id = input_data.get('nct_id', 'UNKNOWN')
        
        print(f"\n{'='*80}")
        print(f"AUGMENT AGENT: {nct_id}")
        print(f"{'='*80}")
        print(f"Augmenting {len(retrial_chain.aspect_li)} aspects with base num_augment={num_augment}")
        
        # Load previous rules if available
        prev_rules = None
        if prev_rules_path and os.path.exists(prev_rules_path):
            with open(prev_rules_path, 'r') as f:
                prev_rules = json.load(f)
            print(f"  [ITERATION] Loaded previous augmentation rules from: {prev_rules_path}")
        
        # NEW: Batch classify strategies ONCE (before aspect loop)
        strategy_categories = {}
        if global_pool:
            strategies = []
            action_types = []
            aspect_indices = []  # Track which aspect each strategy belongs to
            
            for idx, aspect in enumerate(retrial_chain.aspect_li):
                if aspect.analysis.action_type in ["MODIFY", "ADD"]:  # Only these use num_augment
                    strategies.append(aspect.analysis.strategy)
                    action_types.append(aspect.analysis.action_type)
                    aspect_indices.append(idx)
            
            if strategies:
                strategy_categories = global_pool.classify_strategies_batch(
                    strategies, action_types, self.llm
                )
                cached_count = sum(1 for s in strategies if hash(s) in global_pool.strategy_cache)
                llm_count = len(strategies) - cached_count
                print(f"  [STRATEGY] Classified {len(strategies)} strategies ({cached_count} cached, {llm_count} LLM calls)")
        
        # ================================================================
        # BRANCH: pool-on vs pool-off.
        # wo_mem path below is the ORIGINAL buggy-but-working nested loop,
        # kept VERBATIM so wo_mem produces byte-identical stats to vanilla.
        # pool-on path uses pre-pass + total-trial budget cap + single loop.
        # ================================================================
        if global_pool is not None:
            # -------- Pool-aware path (new) --------
            TOTAL_TRIAL_BUDGET = 30   # LLM-call cap per trial per iteration
            DELETE_BUDGET = 1

            adaptive_budgets = {}
            for aspect_idx, aspect in enumerate(retrial_chain.aspect_li):
                action_type = aspect.analysis.action_type
                if action_type == "DELETE":
                    adaptive_budgets[aspect_idx] = DELETE_BUDGET
                    continue
                if action_type in ["MODIFY", "ADD"] and aspect.analysis.strategy in strategy_categories:
                    category = strategy_categories[aspect.analysis.strategy]
                    adaptive_budgets[aspect_idx] = global_pool.get_adaptive_num_augment(
                        aspect_name=aspect.aspect_name,
                        aspect_index=aspect.aspect_index,
                        action_type=action_type,
                        category=category,
                        base_num_augment=num_augment,
                    )
                else:
                    adaptive_budgets[aspect_idx] = num_augment

            # Total-trial cap: scale MODIFY/ADD budgets proportionally (floor=2).
            total_req = sum(adaptive_budgets.values())
            if total_req > TOTAL_TRIAL_BUDGET:
                scalable_total = sum(
                    b for i, b in adaptive_budgets.items()
                    if retrial_chain.aspect_li[i].analysis.action_type in ("MODIFY", "ADD")
                )
                delete_total = total_req - scalable_total
                scalable_cap = max(0, TOTAL_TRIAL_BUDGET - delete_total)
                if scalable_total > 0 and scalable_cap > 0:
                    scale = scalable_cap / scalable_total
                    for i, b in list(adaptive_budgets.items()):
                        at = retrial_chain.aspect_li[i].analysis.action_type
                        if at in ("MODIFY", "ADD"):
                            adaptive_budgets[i] = max(2, int(b * scale))
                print(f"  [BUDGET-CAP] requested={total_req} > cap={TOTAL_TRIAL_BUDGET}; scaled to {sum(adaptive_budgets.values())}")
            else:
                print(f"  [BUDGET] total requested={total_req} (cap={TOTAL_TRIAL_BUDGET})")

            for aspect_idx, aspect in enumerate(retrial_chain.aspect_li):
                action_type = aspect.analysis.action_type
                aspect_name = aspect.aspect_name
                adaptive_num_augment = adaptive_budgets[aspect_idx]

                print(f"\n  [{action_type}] {aspect_name}[{aspect.aspect_index}]  budget={adaptive_num_augment}")
                print(f"  Strategy: {aspect.analysis.strategy[:80]}...")

                augmentations = []
                if action_type == "DELETE":
                    augmentations = self._generate_delete_augmentations(
                        aspect=aspect, prev_rules=prev_rules,
                    )
                elif action_type == "MODIFY":
                    augmentations = self._generate_modify_augmentations(
                        aspect=aspect,
                        trial_data=input_data,
                        trial_context=retrial_chain.trial_context,
                        failure_analysis=retrial_chain.failure_analysis,
                        num_augment=adaptive_num_augment,
                        prev_rules=prev_rules,
                    )
                elif action_type == "ADD":
                    augmentations = self._generate_add_augmentations(
                        aspect=aspect,
                        trial_data=input_data,
                        trial_context=retrial_chain.trial_context,
                        failure_analysis=retrial_chain.failure_analysis,
                        num_augment=adaptive_num_augment,
                        prev_rules=prev_rules,
                    )
                else:
                    print(f"  [WARNING] Unknown action type: {action_type}")

                aspect.augment = Augment(
                    augment_val_li=augmentations,
                    metadata=Metadata(to_do='to_do'),
                )
                print(f"  Generated {len(augmentations)} augmentations")
                for i, aug in enumerate(augmentations):
                    preview = aug if len(aug) <= 80 else aug[:80] + "..."
                    display_preview = preview if preview != "" else "[DELETE]"
                    print(f"    [{i}] {display_preview}")

            print(f"\n{'='*80}")
            print(f"AUGMENTATION COMPLETE")
            print(f"{'='*80}")
            return retrial_chain

        # -------- wo_mem path (original verbatim) --------
        # Process each aspect
        for aspect_idx, aspect in enumerate(retrial_chain.aspect_li):
            action_type = aspect.analysis.action_type
            aspect_name = aspect.aspect_name

            print(f"\n  [{action_type}] {aspect_name}[{aspect.aspect_index}]")
            print(f"  Strategy: {aspect.analysis.strategy[:80]}...")

            # Compute adaptive num_augment for MODIFY and ADD
            adaptive_num_augment = num_augment  # Default to base value

            if action_type in ["MODIFY", "ADD"] and global_pool and aspect.analysis.strategy in strategy_categories:
                category = strategy_categories[aspect.analysis.strategy]
                adaptive_num_augment = global_pool.get_adaptive_num_augment(
                    aspect_name=aspect.aspect_name,
                    aspect_index=aspect.aspect_index,
                    action_type=action_type,
                    category=category,
                    base_num_augment=num_augment
                )

                if adaptive_num_augment != num_augment:
                    print(f"  [ADAPTIVE] Category={category}, {num_augment} → {adaptive_num_augment} augmentations")

            # Process each aspect
            for aspect_idx, aspect in enumerate(retrial_chain.aspect_li):
                action_type = aspect.analysis.action_type
                aspect_name = aspect.aspect_name

                print(f"\n  [{action_type}] {aspect_name}[{aspect.aspect_index}]")
                print(f"  Strategy: {aspect.analysis.strategy[:80]}...")

                # Compute adaptive num_augment for MODIFY and ADD
                adaptive_num_augment = num_augment  # Default to base value

                if action_type in ["MODIFY", "ADD"] and global_pool and aspect.analysis.strategy in strategy_categories:
                    category = strategy_categories[aspect.analysis.strategy]
                    adaptive_num_augment = global_pool.get_adaptive_num_augment(
                        aspect_name=aspect.aspect_name,
                        aspect_index=aspect.aspect_index,
                        action_type=action_type,
                        category=category,
                        base_num_augment=num_augment
                    )

                    if adaptive_num_augment != num_augment:
                        print(f"  [ADAPTIVE] Category={category}, {num_augment} → {adaptive_num_augment} augmentations")

                # Generate augmentations based on action type
                augmentations = []  # NEW: Collect results

                if action_type == "DELETE":
                    augmentations = self._generate_delete_augmentations(
                        aspect=aspect,
                        prev_rules=prev_rules
                    )

                elif action_type == "MODIFY":
                    augmentations = self._generate_modify_augmentations(
                        aspect=aspect,
                        trial_data=input_data,
                        trial_context=retrial_chain.trial_context,
                        failure_analysis=retrial_chain.failure_analysis,
                        num_augment=adaptive_num_augment,
                        prev_rules=prev_rules
                    )

                elif action_type == "ADD":
                    augmentations = self._generate_add_augmentations(
                        aspect=aspect,
                        trial_data=input_data,
                        trial_context=retrial_chain.trial_context,
                        failure_analysis=retrial_chain.failure_analysis,
                        num_augment=adaptive_num_augment,
                        prev_rules=prev_rules
                    )

                else:
                    print(f"  [WARNING] Unknown action type: {action_type}")

                # NEW: Save augmentations to aspect.augment
                aspect.augment = Augment(
                    augment_val_li=augmentations,
                    metadata=Metadata(to_do='to_do')
                )

                # NEW: Print confirmation
                print(f"  ✓ Generated {len(augmentations)} augmentations")
                for i, aug in enumerate(augmentations):
                    preview = aug if len(aug) <= 80 else aug[:80] + "..."
                    display_preview = preview if preview != "" else "[DELETE]"
                    print(f"    [{i}] {display_preview}")

            print(f"\n{'='*80}")
            print(f"AUGMENTATION COMPLETE")
            print(f"{'='*80}")

            return retrial_chain
    
    def _generate_augmentations(
        self,
        aspect: Aspect,
        trial_data: Dict,
        trial_context,
        failure_analysis: str,
        num_augment: int,
        prev_rules: Optional[Dict] = None
    ) -> List[str]:
        """Generate augmentations based on action type."""
        
        action_type = aspect.analysis.action_type
        
        if action_type == "DELETE":
            # DELETE: No LLM call, return empty string
            return [""]
        
        elif action_type == "MODIFY":
            return self._generate_modify_augmentations(
                aspect, trial_data, trial_context, failure_analysis, num_augment, prev_rules
            )
        
        elif action_type == "ADD":
            return self._generate_add_augmentations(
                aspect, trial_data, trial_context, failure_analysis, num_augment, prev_rules
            )
        
        else:
            print(f"  [WARNING] Unknown action_type: {action_type}, defaulting to MODIFY")
            return self._generate_modify_augmentations(
                aspect, trial_data, trial_context, failure_analysis, num_augment, prev_rules
            )
    
    def _get_matching_examples(self, aspect: Aspect, prev_rules: Optional[Dict]) -> Optional[Dict]:
        """
        Extract examples matching exact (aspect_name, aspect_index, action_type) tuple.
        
        Args:
            aspect: Current aspect being augmented
            prev_rules: Previous iteration augment_rules.json
            
        Returns:
            Dict with EXCELLENT, GOOD, MODERATE, BAD, BANNED lists or None
        """
        
        if not prev_rules or "seen_indices" not in prev_rules:
            return None
        
        aspect_name = aspect.aspect_name
        aspect_index = aspect.aspect_index
        action_type = aspect.analysis.action_type
        
        # ADD has no index - skip matching
        if action_type == "ADD":
            return None
        
        # DELETE/MODIFY must have index
        if aspect_index is None:
            return None
        
        # Navigate to exact match: seen_indices[aspect_name][str(aspect_index)]
        seen_indices = prev_rules.get("seen_indices", {})
        aspect_dict = seen_indices.get(aspect_name, {})
        index_key = str(aspect_index)
        
        if index_key not in aspect_dict:
            return None
        
        index_data = aspect_dict[index_key]
        
        # Verify action_type matches
        if index_data.get("action_type") != action_type:
            return None
        
        # Extract examples by grade
        examples = index_data.get("examples", {})
        
        # Filter out empty lists
        filtered_examples = {
            grade: augs for grade, augs in examples.items() if augs
        }
        
        if not filtered_examples:
            return None
        
        return filtered_examples
    
    
    def _generate_delete_augmentations(
        self,
        aspect: Aspect,
        prev_rules: Optional[Dict] = None
    ) -> List[str]:
        """Generate DELETE augmentation - just return empty string (no LLM call)."""
    
        print(f"  [DELETE] No augmentation needed - returning empty string")
        return [""]
    
    def _generate_modify_augmentations(
        self,
        aspect: Aspect,
        trial_data: Dict,
        trial_context,
        failure_analysis: str,
        num_augment: int,
        prev_rules: Optional[Dict] = None
    ) -> List[str]:
        """Generate MODIFY augmentations with operationalization focus and few-shot examples."""
        
        failure_reason = trial_data.get('failure_reason', 'unknown')
        
        aspect_name = aspect.aspect_name
        aspect_type = "INCLUSION" if "inclusion" in aspect_name else "EXCLUSION"
        original_value = aspect.original_value
        strategy = aspect.analysis.strategy
        impact_level = aspect.analysis.impact_level
        
        # Get mechanism context
        mechanism = trial_context.mechanism_of_action if trial_context else "Unknown"
        endpoint = trial_context.primary_endpoint_type if trial_context else "Unknown"
        phase = trial_context.phase if trial_context else "Unknown"
        
        # Extract failure-specific guidance
        guidance = self._get_failure_specific_guidance(failure_reason, "MODIFY", aspect_type)
        
        # Check if we have matching examples from previous iteration
        few_shot_section = ""
        if prev_rules:  # Only try if prev_rules exists (iteration ≥2)
            matching_examples = self._get_matching_examples(aspect, prev_rules)
            
            # CRITICAL: Only build section if we have actual examples
            if matching_examples:
                # Collect non-empty grade examples
                has_examples = False
                few_shot_lines = []
                
                for grade in ["EXCELLENT", "GOOD", "MODERATE", "BAD", "BANNED"]:
                    if grade in matching_examples and matching_examples[grade]:
                        if not has_examples:
                            # First time we find examples - add header
                            few_shot_lines.insert(0, "<few_shot_examples>")
                            few_shot_lines.insert(1, "Previous iteration examples for THIS EXACT criterion:")
                            few_shot_lines.insert(2, "")
                            has_examples = True
                        
                        few_shot_lines.append(f"{grade}:")
                        for ex in matching_examples[grade][:2]:  # Limit to 2 per grade
                            few_shot_lines.append(f"  - {ex}")
                        few_shot_lines.append("")
                
                # Only add closing text if we actually have examples
                if has_examples:
                    few_shot_lines.append("Generate variations that learn from EXCELLENT/GOOD patterns,")
                    few_shot_lines.append("avoid BAD patterns, and NEVER replicate BANNED augmentations.")
                    few_shot_lines.append("</few_shot_examples>")
                    few_shot_lines.append("")  # Extra newline for spacing
                    
                    few_shot_section = "\n".join(few_shot_lines)
                    print(f"  [ITERATION] Injected few-shot examples for [{aspect_name}][{aspect.aspect_index}]")
                else:
                    print(f"  [ITERATION] No examples found for [{aspect_name}][{aspect.aspect_index}] - clean prompt")
            else:
                print(f"  [ITERATION] No matching rules for [{aspect_name}][{aspect.aspect_index}] - clean prompt")
        
        # ===== GENERALIZED, STRATEGY-ALIGNED MODIFY PROMPT =====
        prompt = f"""Generate {num_augment} variations of this eligibility criterion.

Original criterion:
{original_value}

Strategy (MANDATORY — all variations must operationalize this):
{strategy}

Context: {mechanism}, {endpoint}, {phase}, {failure_reason}

Failure Analysis (guides fix direction — read the FIX DIRECTION lines carefully):
{failure_analysis}

{few_shot_section}{guidance}

Universal Requirements:
- Each variation MUST directly implement the Strategy above.
  - Do NOT introduce ideas unrelated to the Strategy.
  - Do NOT contradict the Strategy or change restrictiveness unless the Strategy clearly implies doing so.
- Preserve the clinical intent of the Original criterion, but make it more operational, measurable, or specific.
- Variations must be objective and quantifiable (use thresholds, time windows, and clearly specified methods or instruments).
- Avoid vague language: "anticipated", "expected", "likely", "may", "might", or "severe" unless tied to a defined scale or grade.
- Maintain consistency with clinical safety and the overall mechanism of action.
- All variations must be distinct from each other while still aligned with the same Strategy.

SAFETY CHECK: If a variation removes or lowers a disease severity threshold, verify this would NOT enroll patients who lack the target condition at clinically meaningful severity. In vulnerable populations, removing acuity thresholds can be harmful. When in doubt, REPLACE with a more appropriate threshold rather than removing entirely.

TRANSLATING STRUCTURAL INSIGHTS INTO CRITERION MODIFICATIONS:
The Failure Analysis may identify structural or design-level barriers. Since the pipeline can only modify individual eligibility criteria, you must translate structural insights into concrete criterion-level changes. The key principle is: express the design change through the criterion text itself.

For example, if the structural issue is:
- Trial design creates bottlenecks across subgroups → modify the criterion to define eligibility for a single focused population
- Enrollment timing conflicts with clinical workflows → modify the criterion to specify a different enrollment window with appropriate baseline assessments
- Treatment regimen creates excessive burden → modify the criterion to accommodate a less burdensome regimen
- Control arm creates reluctance (only relevant if there IS a control arm withholding treatment) → modify to permit standard care, but verify the permitted treatment would not confound the endpoint
- Population is too narrow or inaccessible → modify to define a related but more accessible population
- Population includes too many low-severity patients → modify to enrich for higher severity where enrollment motivation is stronger

Read the FIX DIRECTION lines in the Failure Analysis. Translate each concrete description directly into revised criterion text. The description is your specification — implement it faithfully, with specific clinical parameters (measurements, thresholds, time windows).
Note: modifications can mean either broadening a criterion to widen access OR tightening it to enrich for a defined high-need subgroup, depending on the fix direction.

DIVERSITY REQUIREMENT: Each variation must take a DIFFERENT approach to implementing the Strategy. Vary the specific parameters, measurement methods, thresholds, or structural framing. Do not produce near-identical variations that differ only in minor wording.

Output exactly {num_augment} distinct variations.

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
    
    def _generate_add_augmentations(
        self,
        aspect: Aspect,
        trial_data: Dict,
        trial_context,
        failure_analysis: str,
        num_augment: int,
        prev_rules: Optional[Dict] = None
    ) -> List[str]:
        """Generate ADD augmentations with strong enrichment focus (NO few-shot examples)."""
        
        failure_reason = trial_data.get('failure_reason', 'unknown')
        
        aspect_name = aspect.aspect_name
        aspect_type = "INCLUSION" if "inclusion" in aspect_name else "EXCLUSION"
        strategy = aspect.analysis.strategy
        impact_level = aspect.analysis.impact_level
        
        # Get mechanism context
        mechanism = trial_context.mechanism_of_action if trial_context else "Unknown"
        endpoint = trial_context.primary_endpoint_type if trial_context else "Unknown"
        phase = trial_context.phase if trial_context else "Unknown"
        
        # Extract failure-specific guidance
        guidance = self._get_failure_specific_guidance(failure_reason, "ADD", aspect_type)
        
        # NOTE: NO few-shot examples for ADD (no index to match)
        
        # ===== GENERALIZED, STRATEGY-ALIGNED ADD PROMPT =====
        prompt = f"""Generate {num_augment} NEW eligibility criteria.

Purpose / Strategy (MANDATORY — defines what the new criteria must accomplish):
{strategy}

Context: {mechanism}, {endpoint}, {phase}, {failure_reason}

Failure Analysis (guides fix direction — read the FIX DIRECTION lines carefully):
{failure_analysis}

{guidance}

Universal Requirements:
- Each NEW criterion MUST strictly implement the Purpose / Strategy above.
  - Do NOT add criteria that address unrelated problems.
  - Do NOT contradict the Strategy or the overall clinical intent.
- Criteria must be objective, measurable, and clinically interpretable:
  - Include a clear measurement method, a specific threshold/cutoff, and a timing window (e.g., "within X days").
  - Avoid subjective terminology such as "anticipated", "likely", "may", or "might".
- The {num_augment} criteria must be distinct from each other but all aligned with the same Strategy.

SAFETY CHECK: When enriching or adding severity requirements, always SPECIFY a threshold rather than removing one. In vulnerable populations, omitting acuity thresholds can be harmful by exposing patients without sufficient clinical need to experimental treatments.

EXPRESSING DESIGN CHANGES AS NEW CRITERIA:
The pipeline can only add individual eligibility criteria. If the Failure Analysis identifies a structural or design-level barrier, you must express the design change as a new criterion. The key principle: encode the structural change in criterion text that a site coordinator can implement.

For example, if the structural issue is:
- Multiple subgroups creating enrollment bottlenecks → add a criterion defining eligibility for a single focused population, decoupling from other subgroups
- Enrollment timing conflicts with clinical workflows → add a criterion specifying when enrollment occurs relative to clinical events, with an objective baseline assessment
- Treatment regimen too burdensome → add a criterion specifying a less burdensome regimen with concrete parameters
- Control arm deterring enrollment (only if applicable to this study design) → add a criterion ensuring standard care for all participants, but verify it would not confound the endpoint
- Population too narrow or inaccessible → add a criterion precisely defining a more accessible but therapeutically equivalent population
- Low-severity patients lack motivation → add a criterion with severity thresholds that select patients with greater unmet need

Read the FIX DIRECTION lines in the Failure Analysis. Translate each concrete description directly into new criterion text. The description is your specification — implement it faithfully, with specific clinical parameters.
New criteria can either broaden access to a wider population OR tighten eligibility to enrich for a defined high-need subgroup, depending on the fix direction.

Each new criterion must be a SPECIFIC, COMPLETE criterion text that a site coordinator could directly implement. Do NOT write abstract recommendations.

DIVERSITY REQUIREMENT: Each new criterion must take a DIFFERENT approach to implementing the Strategy. Vary the specific parameters, measurement methods, thresholds, or structural framing. Do not produce near-identical criteria that differ only in minor wording.

Output exactly {num_augment} new criteria.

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
                augmentations.append(f"New criterion operationalizing the strategy: {strategy}")
        
        return augmentations[:num_augment]
    
    def _get_failure_specific_guidance(self, failure_reason: str, action_type: str, aspect_type: str) -> str:
        """Extract failure-specific guidance - pre-filtered by Python."""
        
        failure_lower = failure_reason.lower()
        
        # ENROLLMENT FAILURE
        if "enroll" in failure_lower:
            if action_type == "MODIFY":
                if "INCLUSION" in aspect_type:
                    return """Guidance:
- Read the Failure Analysis and its FIX DIRECTION carefully. Let the fix direction guide your approach.
- Do NOT default to broadening criteria. Consider whether the fix direction calls for enrichment (narrowing to higher-severity patients), structural change, burden reduction, population redefinition, or conflict resolution.
- If enriching: add severity thresholds, biomarker requirements, or disease-stage specifications. A smaller pool of highly motivated patients often enrolls faster than a large pool of reluctant patients. When the failure analysis identifies a heterogeneous population, enriching for a defined high-risk subgroup may improve enrollment by concentrating unmet medical need.
- If the criterion creates a conflict with standard clinical workflows: restructure it to align with how patients are normally managed (e.g., adjust enrollment timing, permit standard treatments).
- If the criterion encodes structural complexity (multiple subgroups, interdependent cohorts): simplify it to define eligibility for a single focused population.
- If the treatment regimen creates participation burden: consider how the criterion can be modified to accommodate a less burdensome approach.
- Consider the actual study design when proposing changes — barriers that apply to one design type may not apply to another.
- All modifications must include specific clinical parameters (measurements, thresholds, time windows)."""
                else:  # EXCLUSION
                    return """Guidance:
- Read the Failure Analysis and its FIX DIRECTION carefully.
- Check whether this exclusion conflicts with standard clinical practice. If it prohibits a treatment investigators would routinely administer, modify to explicitly allow it — but verify the allowed treatment would not confound the primary endpoint (same drug class as study drug).
- Replace overly broad exclusions ("any drugs") with specific drug classes or agents that truly affect safety or efficacy.
- Narrow overly broad safety exclusions to focus on clinically meaningful risks.
- Add objective definitions for vague terms (define severity or risk levels with quantitative criteria).
- Consider how this exclusion interacts with the trial's enrollment timing, treatment regimen, and structural design."""
            else:  # ADD
                if "INCLUSION" in aspect_type:
                    return """Guidance:
- Read the Failure Analysis and its FIX DIRECTION carefully. New criteria should directly implement the fix direction.
- If enriching: add criteria with severity thresholds, biomarker cutoffs, or disease-stage requirements that select patients with clear unmet need. In vulnerable populations, caregivers are more willing to enroll when clinical urgency is high.
- If restructuring: add criteria that encode design-level changes — defining single-population eligibility, specifying enrollment timing relative to clinical events with objective baseline assessments, or simplifying multi-arm designs.
- If reducing burden: add criteria specifying less burdensome treatment parameters with concrete clinical details (dose, frequency, route, timing).
- If redefining population: add criteria that precisely define the new target population with specific characteristics and measurable parameters.
- If resolving conflicts with clinical practice: add criteria that ensure standard care is provided, but verify the proposed treatment would not confound the endpoint.
- Consider the actual study design when proposing criteria — tailor to the specific barriers of this design type.
- Specify measurements, thresholds, and timing clearly.
- Do NOT default to adding broad criteria that expand the pool indiscriminately."""
                else:  # EXCLUSION
                    return """Guidance:
- Read the Failure Analysis and its FIX DIRECTION carefully.
- Add criteria that clarify existing ambiguities without unnecessarily shrinking the pool.
- Specify allowable co-medications or comorbidities, explicitly permitting standard-of-care treatments that might otherwise be ambiguously excluded — but verify they would not confound the endpoint.
- Define clinically important risk groups to exclude, if needed.
- Consider how new exclusion criteria interact with the trial's structural design and enrollment logistics."""
        
        # SAFETY FAILURE
        elif "safety" in failure_lower:
            if action_type == "MODIFY":
                return """Guidance:
- Tighten eligibility to exclude clear high-risk populations
- Add or refine specific contraindications where safety is a concern
- Strengthen safety monitoring or thresholds to protect participants"""
            else:  # ADD
                return """Guidance:
- Add exclusions for known or plausible drug–drug interactions
- Specify organ dysfunction thresholds (e.g., liver, kidney, cardiac)
- Define vulnerable populations that should be excluded for safety"""
        
        # EFFICACY FAILURE
        elif "efficacy" in failure_lower:
            if action_type == "MODIFY":
                return """Guidance:
- Tighten criteria to better target likely responders
- Add or refine biomarker, phenotype, or disease-severity requirements
- Reduce population heterogeneity that dilutes the efficacy signal"""
            else:  # ADD
                return """Guidance:
- Add responder-enriching criteria (e.g., specific disease stages, biomarker levels, or phenotypes)
- Specify minimum disease activity or severity thresholds
- Exclude known non-responder subgroups where justified"""
        
        # FALLBACK
        else:
            return """Guidance:
- Make all criteria objective and measurable
- Maintain appropriate medical safety
- Ensure alignment with the intervention's mechanism of action and primary endpoint"""
