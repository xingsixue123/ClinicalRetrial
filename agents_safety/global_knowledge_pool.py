"""
Global Knowledge Pool for Safety-Focused Clinical Trial Redesign
Cross-trial learning for dose optimization, endpoint modification, and safety criteria refinement.

Key Features:
1. Unified strategy classification (used by both Augment and Exploration agents)
2. Pure Python statistics computation (no LLM for math)
3. Persistent cache across trials
4. Support for STRING aspects (dosage, target_primary_outcome) in addition to LIST aspects
5. Safety-specific pattern categories (dosage_reduction, pk_safety_endpoint, organ_protection)
"""

import json
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Set
from datetime import datetime
from collections import defaultdict


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class PatternEntry:
    """
    Aggregated pattern across trials.
    
    Key format: "{category}_{aspect_type}_{action_type}"
    Examples:
    - "timing_restrictions_inclusion_DELETE"
    - "vague_safety_exclusion_MODIFY"
    - "dosage_reduction_dosage_MODIFY"  # NEW for safety
    - "pk_safety_endpoint_target_primary_outcome_MODIFY"  # NEW for safety
    """
    category: str  # Semantic category (e.g., "dosage_reduction")
    aspect_type: str  # "inclusion_criteria", "exclusion_criteria", "dosage", "target_primary_outcome"
    action_type: str  # "DELETE", "MODIFY", "ADD"
    
    # Statistics (aggregated across trials)
    success_rate: float  # % of augmentations with reward > 0.01 (GOOD+)
    avg_reward: float    # Mean reward of successful augmentations
    variance: float      # Variance of all augmentation rewards
    sample_count: int    # Total augmentations contributing
    
    # Human context
    key_insight: str     # Why this works (1 sentence)
    example_best_aug: str  # Best augmentation example
    
    # Metadata
    contributing_trials: List[str] = field(default_factory=list)  # NCT IDs
    last_updated: str = ""


@dataclass
class GlobalKnowledgePool:
    """
    Cross-trial memory for self-improving safety redesign agents.
    
    Enables:
    1. Warm-start: Inject high-success patterns into Analysis Agent
    2. Adaptive augmentation: Adjust num_augment based on variance
    3. Safety-specific learning: Dosage reduction, endpoint pivoting, organ protection
    
    LLM Call Budget per Iteration:
    - Augment Agent: 1 call (classify strategies, batched)
    - Exploration Agent: 0 calls (cache hit from augment)
    - Analysis Agent: 1 call (warm-start injection)
    Total: 2 calls per iteration
    """
    # Core: pattern_key → PatternEntry
    patterns: Dict[str, PatternEntry] = field(default_factory=dict)
    
    # Fast variance lookup: "{aspect_type}_{action_type}" → variance
    aspect_variance: Dict[str, float] = field(default_factory=dict)
    
    # Strategy classification cache: hash(strategy) → category
    # Shared between Augment Agent and Exploration Agent
    strategy_cache: Dict[int, str] = field(default_factory=dict)
    
    # Metadata
    trials_processed: int = 0
    last_updated: str = ""
    version: str = "1.0_safety"
    
    # ========================================================================
    # PERSISTENCE
    # ========================================================================
    
    def save(self, path: str):
        """Save pool to JSON file."""
        data = {
            'patterns': {k: asdict(v) for k, v in self.patterns.items()},
            'aspect_variance': self.aspect_variance,
            'strategy_cache': {str(k): v for k, v in self.strategy_cache.items()},
            'trials_processed': self.trials_processed,
            'last_updated': datetime.now().isoformat(),
            'version': self.version
        }
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'GlobalKnowledgePool':
        """Load pool from JSON file."""
        if not os.path.exists(path):
            print(f"[GLOBAL] No existing pool at {path}, creating new")
            return cls()
        
        with open(path, 'r') as f:
            data = json.load(f)
        
        pool = cls()
        pool.patterns = {
            k: PatternEntry(**v) for k, v in data.get('patterns', {}).items()
        }
        pool.aspect_variance = data.get('aspect_variance', {})
        pool.strategy_cache = {
            int(k): v for k, v in data.get('strategy_cache', {}).items()
        }
        pool.trials_processed = data.get('trials_processed', 0)
        pool.last_updated = data.get('last_updated', '')
        pool.version = data.get('version', '1.0_safety')
        
        return pool
    
    # ========================================================================
    # UNIFIED STRATEGY CLASSIFICATION (used by Augment + Exploration)
    # ========================================================================
    
    def classify_strategies_batch(
        self,
        strategies: List[str],
        action_types: List[str],
        llm_agent
    ) -> Dict[str, str]:
        """
        Classify strategies into semantic categories (1 LLM call, cached).
        
        Used by:
        1. Augment Agent: Determine adaptive num_augment before generating
        2. Exploration Agent: Distill patterns from reward JSON (cache hit)
        
        Cache key: hash(strategy)
        
        Args:
            strategies: List of strategy strings (from aspect.analysis.strategy)
            action_types: Parallel list of action types (DELETE/MODIFY/ADD)
            llm_agent: LLM agent for classification
            
        Returns:
            Dict mapping strategy → category
        """
        
        if len(strategies) != len(action_types):
            print(f"[STRATEGY] Warning: strategies and action_types length mismatch")
            return {}
        
        # Check cache first
        cache_hits = {}
        uncached = []
        
        for i, (strategy, action_type) in enumerate(zip(strategies, action_types)):
            if not strategy or strategy == "N/A":
                # Fallback for empty strategy
                cache_hits[strategy] = self._default_category_for_action(action_type)
                continue
            
            cache_key = hash(strategy)
            
            if cache_key in self.strategy_cache:
                cache_hits[strategy] = self.strategy_cache[cache_key]
            else:
                uncached.append((i, strategy, action_type))
        
        if not uncached:
            print(f"  [STRATEGY] All {len(strategies)} strategies cached")
            return cache_hits
        
        # Build batched classification prompt
        strategies_xml = []
        for i, strategy, action_type in uncached:
            # Truncate long strategies
            strategy_truncated = strategy[:200] if len(strategy) > 200 else strategy
            strategies_xml.append(
                f'<strategy id="{i}" action="{action_type}">{strategy_truncated}</strategy>'
            )
        
        strategies_section = "\n".join(strategies_xml)
        
        prompt = f"""Classify each strategy into ONE semantic category for SAFETY-focused trial redesign.

<strategies>
{strategies_section}
</strategies>

<categories>
ELIGIBILITY CATEGORIES:
- timing_restrictions: removing/relaxing washout periods, waiting times, scheduling delays
- vague_safety: clarifying ambiguous medical terms ("severe", "significant") with thresholds
- broad_medication: narrowing "any drug" clauses, specifying medication restrictions
- biomarker_enrichment: adding/modifying lab values, genetic markers, objective thresholds
- demographic: age, gender, BMI, pregnancy status criteria
- procedural: logistics, scheduling, documentation, administrative requirements
- comorbidity: disease interactions, condition-based inclusions/exclusions

SAFETY-SPECIFIC CATEGORIES (NEW):
- dosage_reduction: Reducing total dose, mg/kg, or cumulative exposure to mitigate toxicity
- dosage_fractionation: Splitting doses to reduce peak concentration (Cmax) and peak toxicity
- dosage_titration: Start-low-go-slow strategies with safety monitoring triggers
- dosage_schedule_simplification: Reducing frequency/complexity (e.g., QD→single-dose, eliminating loading doses)
- organ_protection: Adding organ function thresholds (AST/ALT for liver, CrCl for kidney, ANC for marrow)
- pk_safety_endpoint: Shifting primary outcome to PK parameters (Cmax, AUC, half-life) or safety event incidence
- composite_safety_endpoint: Adding safety qualifications to efficacy (e.g., "response without Grade 3+ AE")
- route_modification: Changing route of administration to reduce systemic exposure (e.g., IV→topical, systemic→local)
- other: if none above fit well

<classification_hints>
For ELIGIBILITY (inclusion/exclusion criteria):
- DELETE timing_restrictions → often high success (removes barriers)
- MODIFY vague_safety → often medium success (adds clarity)
- ADD organ_protection → often high success for safety failures (hepatotoxicity→AST/ALT threshold)

For DOSAGE (string aspect):
- MODIFY with dose reduction → dosage_reduction
- MODIFY with split dosing → dosage_fractionation
- MODIFY with escalation schedule → dosage_titration
- MODIFY with simplified schedule → dosage_schedule_simplification

For TARGET_PRIMARY_OUTCOME (string aspect):
- MODIFY to PK/safety focus → pk_safety_endpoint
- MODIFY adding safety criteria → composite_safety_endpoint

Consider action_type and aspect context when ambiguous.
</classification_hints>

<output_format>
For each strategy, output ONE line:
<result id="0" category="dosage_reduction" insight="Reducing dose mitigates Grade 3+ hepatotoxicity by 40%"/>
<result id="1" category="organ_protection" insight="AST threshold prevents liver injury recurrence"/>
...

insight = Why this pattern works for SAFETY (max 15 words)
</output_format>

Respond with ONLY the result tags (no preamble, no explanation)."""
        
        response = llm_agent.chat(prompt)
        
        # Parse classifications
        result_pattern = r'<result id="(\d+)" category="(.*?)" insight="(.*?)"\s*/>'
        matches = re.findall(result_pattern, response)
        
        results = {}
        for match in matches:
            try:
                idx = int(match[0])
                category = match[1].strip()
                insight = match[2].strip()
                
                # Find corresponding strategy
                for i, strategy, action_type in uncached:
                    if i == idx:
                        results[strategy] = category
                        
                        # Update cache
                        cache_key = hash(strategy)
                        self.strategy_cache[cache_key] = category
                        break
            except Exception as e:
                print(f"  [STRATEGY] Parse error: {e}")
                continue
        
        # Fallback for unparsed strategies
        for i, strategy, action_type in uncached:
            if strategy not in results:
                # Try keyword matching
                category = self._keyword_match_category(strategy, action_type)
                results[strategy] = category
                
                # Update cache
                cache_key = hash(strategy)
                self.strategy_cache[cache_key] = category
        
        # Merge with cache hits
        results.update(cache_hits)
        
        print(f"  [STRATEGY] Classified {len(results)} strategies ({len(cache_hits)} cached, {len(uncached)} LLM)")
        
        return results
    
    def _keyword_match_category(self, text: str, action_type: str = "") -> str:
        """Fallback: keyword-based category matching for SAFETY."""
        text_lower = text.lower()
        
        # SAFETY-SPECIFIC patterns (check first)
        
        # Dosage patterns
        if any(kw in text_lower for kw in ['dose reduction', 'reduce dose', 'lower dose', 'decrease dose', 'mg reduction']):
            return "dosage_reduction"
        
        elif any(kw in text_lower for kw in ['split dose', 'fractionated', 'divided dose', 'bid', 'tid', 'reduce cmax', 'reduce peak']):
            return "dosage_fractionation"
        
        elif any(kw in text_lower for kw in ['titration', 'titrate', 'start low', 'escalate', 'dose escalation', 'step-up']):
            return "dosage_titration"
        
        elif any(kw in text_lower for kw in ['simplify', 'single dose', 'single administration', 'eliminate loading', 'reduce frequency']):
            return "dosage_schedule_simplification"
        
        # Endpoint patterns
        elif any(kw in text_lower for kw in ['pk', 'pharmacokinetic', 'cmax', 'auc', 'tmax', 'half-life', 'plasma concentration', 'exposure']):
            return "pk_safety_endpoint"
        
        elif any(kw in text_lower for kw in ['composite', 'without grade 3', 'without sae', 'safety-qualified', 'response with safety']):
            return "composite_safety_endpoint"
        
        # Organ protection patterns
        elif any(kw in text_lower for kw in ['ast', 'alt', 'liver function', 'hepatic', 'bilirubin', 'hepatotoxicity']):
            return "organ_protection"
        
        elif any(kw in text_lower for kw in ['crcl', 'creatinine', 'renal function', 'kidney', 'nephrotoxicity', 'egfr']):
            return "organ_protection"
        
        elif any(kw in text_lower for kw in ['anc', 'neutrophil', 'wbc', 'platelet', 'marrow', 'myelosuppression']):
            return "organ_protection"
        
        elif any(kw in text_lower for kw in ['cardiac', 'ejection fraction', 'qtc', 'ecg', 'cardiotoxicity']):
            return "organ_protection"
        
        # Route modification
        elif any(kw in text_lower for kw in ['route', 'topical', 'local', 'regional', 'systemic', 'iv to', 'oral to']):
            return "route_modification"
        
        # GENERIC eligibility patterns (from enrollment)
        
        # Timing patterns
        elif any(kw in text_lower for kw in ['wait', 'washout', 'days', 'weeks', 'prior', 'within', 'after', 'timing', 'delay']):
            return "timing_restrictions"
        
        # Vague safety patterns
        elif any(kw in text_lower for kw in ['severe', 'significant', 'clinically', 'investigator', 'anticipated', 'ambiguous', 'clarify', 'threshold']):
            return "vague_safety"
        
        # Medication patterns
        elif any(kw in text_lower for kw in ['any', 'all drugs', 'all medications', 'therapy', 'medication', 'drug']):
            return "broad_medication"
        
        # Biomarker patterns
        elif any(kw in text_lower for kw in ['lab', 'biomarker', 'level', 'score', 'measure', 'test', 'marker']):
            return "biomarker_enrichment"
        
        # Demographic patterns
        elif any(kw in text_lower for kw in ['age', 'gender', 'bmi', 'pregnant', 'male', 'female', 'demographic', 'gestation']):
            return "demographic"
        
        # Procedural patterns
        elif any(kw in text_lower for kw in ['schedule', 'document', 'consent', 'procedure', 'visit', 'logistic', 'administrative']):
            return "procedural"
        
        # Comorbidity patterns
        elif any(kw in text_lower for kw in ['disease', 'condition', 'diagnosis', 'comorbid', 'history of', 'interaction']):
            return "comorbidity"
        
        # Fallback based on action_type
        else:
            return self._default_category_for_action(action_type)
    
    def _default_category_for_action(self, action_type: str) -> str:
        """Default category based on action type (safety context)."""
        if action_type == "DELETE":
            return "timing_restrictions"  # Most DELETEs are timing/procedural
        elif action_type == "MODIFY":
            return "vague_safety"  # Most MODIFYs clarify vague criteria or adjust dose
        elif action_type == "ADD":
            return "organ_protection"  # Most ADDs add organ function thresholds
        else:
            return "other"
    
    # ========================================================================
    # DISTILL FROM REWARD JSON (after trial completes)
    # ========================================================================
    
    def merge_trial(
        self,
        nct_id: str,
        rewarded_chain_path: str,
        llm_agent,
        task_type: str = "safety"
    ):
        """
        Extract patterns from trial's reward JSON.
        
        Strategy:
        1. Python: Compute all statistics (success_rate, avg_reward, variance)
        2. LLM: Classify strategies → categories (cache hit from augmentation)
        3. Merge into global pool
        
        Args:
            nct_id: Trial ID
            rewarded_chain_path: Path to {nct_id}_reasoning_chain_rewarded.json
            llm_agent: LLM agent for classification (usually cache hit)
            task_type: "safety" (default)
        """
        
        if not os.path.exists(rewarded_chain_path):
            print(f"[GLOBAL] Warning: Reward JSON not found: {rewarded_chain_path}")
            return
        
        with open(rewarded_chain_path, 'r') as f:
            rewarded_chain = json.load(f)
        
        # ====================================================================
        # STEP 1: COMPUTE STATISTICS IN PURE PYTHON
        # ====================================================================
        
        aspect_stats = []  # List of dicts with computed stats
        strategies_for_classification = []  # Parallel lists for LLM
        action_types_for_classification = []
        
        for aspect in rewarded_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
            aspect_type = aspect.get("aspect_type", "list")  # NEW: handle string aspects
            action_type = aspect["analysis"]["action_type"]
            strategy = aspect["analysis"].get("strategy", "")
            
            # Extract valid rewards
            reward_results = aspect["augment"].get("reward_results", [])
            valid_rewards = [
                r["reward"] for r in reward_results if r.get("valid", False)
            ]
            
            if not valid_rewards:
                continue  # Skip if no valid augmentations
            
            # COMPUTE STATISTICS (pure Python)
            total_count = len(valid_rewards)
            positive_rewards = [r for r in valid_rewards if r > 0.01]  # GOOD+ threshold
            
            if positive_rewards:
                success_rate = len(positive_rewards) / total_count
                avg_reward = sum(positive_rewards) / len(positive_rewards)
            else:
                success_rate = 0.0
                avg_reward = 0.0
            
            # Variance across ALL valid augmentations
            if len(valid_rewards) > 1:
                mean = sum(valid_rewards) / len(valid_rewards)
                variance = sum((r - mean) ** 2 for r in valid_rewards) / len(valid_rewards)
            else:
                variance = 0.0
            
            # Find best augmentation example
            best_aug = ""
            if positive_rewards:
                best_reward_result = max(
                    [r for r in reward_results if r.get("valid", False) and r["reward"] > 0.01],
                    key=lambda x: x["reward"]
                )
                best_aug = best_reward_result["augmented_value"][:150]  # Truncate
            
            # Store computed stats
            aspect_stats.append({
                "aspect_name": aspect_name,
                "aspect_index": aspect_index,
                "aspect_type": aspect_type,  # NEW
                "action_type": action_type,
                "strategy": strategy,
                "success_rate": success_rate,
                "avg_reward": avg_reward,
                "variance": variance,
                "sample_count": total_count,
                "best_aug": best_aug
            })
            
            # Prepare for classification (only if positive)
            if success_rate > 0:
                strategies_for_classification.append(strategy)
                action_types_for_classification.append(action_type)
        
        if not aspect_stats:
            print(f"[GLOBAL] No valid augmentations in {nct_id}, skipping")
            return
        
        # ====================================================================
        # STEP 2: CLASSIFY STRATEGIES (usually cache hit from augmentation)
        # ====================================================================
        
        if not strategies_for_classification:
            print(f"[GLOBAL] No positive rewards in {nct_id}, skipping classification")
            return
        
        strategy_categories = self.classify_strategies_batch(
            strategies=strategies_for_classification,
            action_types=action_types_for_classification,
            llm_agent=llm_agent
        )
        
        # ====================================================================
        # STEP 3: MERGE INTO GLOBAL POOL
        # ====================================================================
        
        patterns_merged = 0
        
        for stats in aspect_stats:
            # Skip if no positive rewards
            if stats["success_rate"] == 0:
                continue
            
            strategy = stats["strategy"]
            category = strategy_categories.get(strategy, "other")
            
            # Build pattern key
            # Map aspect_name to aspect_type for pattern key
            aspect_name = stats["aspect_name"]
            aspect_type_raw = stats["aspect_type"]
            action_type = stats["action_type"]
            
            # Normalize aspect_type for pattern key
            if aspect_type_raw == "list":
                if "inclusion" in aspect_name:
                    aspect_type_normalized = "inclusion_criteria"
                elif "exclusion" in aspect_name:
                    aspect_type_normalized = "exclusion_criteria"
                else:
                    aspect_type_normalized = "criteria"
            elif aspect_type_raw == "string":
                # Use aspect_name directly (dosage, target_primary_outcome)
                aspect_type_normalized = aspect_name
            else:
                aspect_type_normalized = aspect_name
            
            pattern_key = f"{category}_{aspect_type_normalized}_{action_type}"
            
            # Merge or create pattern
            if pattern_key in self.patterns:
                # AGGREGATE with existing pattern
                existing = self.patterns[pattern_key]
                
                total_samples = existing.sample_count + stats["sample_count"]
                
                # Weighted averages
                existing.success_rate = (
                    existing.success_rate * existing.sample_count +
                    stats["success_rate"] * stats["sample_count"]
                ) / total_samples
                
                existing.avg_reward = (
                    existing.avg_reward * existing.sample_count +
                    stats["avg_reward"] * stats["sample_count"]
                ) / total_samples
                
                existing.variance = (
                    existing.variance * existing.sample_count +
                    stats["variance"] * stats["sample_count"]
                ) / total_samples
                
                existing.sample_count = total_samples
                
                if nct_id not in existing.contributing_trials:
                    existing.contributing_trials.append(nct_id)
                
                existing.last_updated = datetime.now().isoformat()
                
                # Update example if new one is better
                if stats["avg_reward"] > existing.avg_reward:
                    existing.example_best_aug = stats["best_aug"]
                    # Keep original insight (from first classification)
            
            else:
                # CREATE new pattern
                # Generate insight from category + action
                insight = self._generate_insight(category, action_type, stats["success_rate"])
                
                self.patterns[pattern_key] = PatternEntry(
                    category=category,
                    aspect_type=aspect_type_normalized,
                    action_type=action_type,
                    success_rate=stats["success_rate"],
                    avg_reward=stats["avg_reward"],
                    variance=stats["variance"],
                    sample_count=stats["sample_count"],
                    key_insight=insight,
                    example_best_aug=stats["best_aug"],
                    contributing_trials=[nct_id],
                    last_updated=datetime.now().isoformat()
                )
            
            # Update aspect variance lookup
            aspect_key = f"{aspect_type_normalized}_{action_type}"
            if aspect_key in self.aspect_variance:
                # Running average of variance
                self.aspect_variance[aspect_key] = (
                    self.aspect_variance[aspect_key] + stats["variance"]
                ) / 2
            else:
                self.aspect_variance[aspect_key] = stats["variance"]
            
            patterns_merged += 1
        
        self.trials_processed += 1
        
        print(f"[GLOBAL] Distilled {nct_id}:")
        print(f"  - Computed stats for {len(aspect_stats)} aspects (pure Python)")
        print(f"  - Classified {len(strategy_categories)} strategies (cache: {len(strategies_for_classification) - len([s for s in strategies_for_classification if hash(s) not in self.strategy_cache])} hits)")
        print(f"  - Merged {patterns_merged} patterns into pool")
        print(f"  - Total patterns: {len(self.patterns)}, Trials: {self.trials_processed}")
    
    def _generate_insight(self, category: str, action_type: str, success_rate: float) -> str:
        """Generate insight based on category + action pattern (SAFETY-focused)."""
        insights = {
            # Eligibility criteria (from enrollment)
            ("timing_restrictions", "DELETE"): "Removing timing barriers increases enrollment without safety impact",
            ("timing_restrictions", "MODIFY"): "Relaxing timing requirements broadens eligible population",
            ("vague_safety", "MODIFY"): "Specifying thresholds reduces ambiguity and improves safety targeting",
            ("broad_medication", "MODIFY"): "Narrowing medication exclusions to specific classes improves clarity",
            ("biomarker_enrichment", "ADD"): "Adding objective thresholds enriches safer patient population",
            ("demographic", "MODIFY"): "Broadening demographic criteria increases pool size with acceptable risk",
            ("procedural", "DELETE"): "Removing administrative barriers improves enrollment",
            ("comorbidity", "MODIFY"): "Clarifying comorbidity criteria balances safety and enrollment",
            ("organ_protection", "ADD"): "Adding organ function thresholds prevents toxicity recurrence",
            
            # Safety-specific patterns (NEW)
            ("dosage_reduction", "MODIFY"): "Reducing dose mitigates Grade 3+ toxicity while preserving efficacy",
            ("dosage_fractionation", "MODIFY"): "Splitting doses reduces peak concentration and peak toxicity",
            ("dosage_titration", "MODIFY"): "Titration with monitoring allows individualized safe dosing",
            ("dosage_schedule_simplification", "MODIFY"): "Simplifying schedule improves adherence and reduces cumulative exposure",
            ("pk_safety_endpoint", "MODIFY"): "PK/safety primary endpoint clarifies exposure-toxicity relationship",
            ("composite_safety_endpoint", "MODIFY"): "Composite endpoint balances efficacy with safety criteria",
            ("route_modification", "MODIFY"): "Route change reduces systemic exposure and organ toxicity",
        }
        
        key = (category, action_type)
        return insights.get(key, f"{action_type} on {category} shows {success_rate:.0%} success rate")
    
    # ========================================================================
    # ADAPTIVE num_augment ALGORITHM (no LLM)
    # ========================================================================
    
    def get_adaptive_num_augment(
        self,
        aspect_name: str,
        aspect_index: Optional[int],
        action_type: str,
        category: str,
        base_num_augment: int = 3,
        exploration_bonus_prob: float = 0.15  # 15% chance of boost
    ) -> int:
        """
        Compute adaptive num_augment with RELATIVE variance ranking.
        
        Supports STRING aspects (dosage, target_primary_outcome) where aspect_index=None.
        
        Algorithm:
        - Variance is ranked relative to all patterns in the pool (percentile-based)
        - High relative variance + high success → moderate exploration (refining winners)
        - High relative variance + low success → aggressive exploration (searching)
        - Medium relative variance + very high success → keep exploring (optimizing)
        - Low relative variance + high success → maintain exploration (ceiling search)
        - Low relative variance + low success → reduce exploration (consistent failure)
        - Random exploration bonus (15% chance) → prevents getting stuck
        
        Args:
            aspect_name: e.g., "eligibility/inclusion_criteria", "dosage", "target_primary_outcome"
            aspect_index: Index in list (or None for string aspects)
            action_type: "DELETE", "MODIFY", "ADD"
            category: Semantic category from classify_strategies_batch()
            base_num_augment: Default number of augmentations
            exploration_bonus_prob: Probability of random exploration boost (default 0.15)
            
        Returns:
            Adaptive number of augmentations
        """
        import random
        
        # Normalize aspect_name to aspect_type for pattern lookup
        if aspect_name == "dosage" or aspect_name == "target_primary_outcome":
            aspect_type = aspect_name  # String aspects use aspect_name directly
        elif "inclusion" in aspect_name:
            aspect_type = "inclusion_criteria"
        elif "exclusion" in aspect_name:
            aspect_type = "exclusion_criteria"
        else:
            aspect_type = "criteria"
        
        # Try pattern-specific variance
        pattern_key = f"{category}_{aspect_type}_{action_type}"
        
        if pattern_key in self.patterns:
            pattern = self.patterns[pattern_key]
            variance = pattern.variance
            success_rate = pattern.success_rate
            sample_count = pattern.sample_count
        else:
            # Fallback: aspect_type + action variance
            fallback_key = f"{aspect_type}_{action_type}"
            variance = self.aspect_variance.get(fallback_key, 0.015)  # Default medium
            success_rate = 0.5  # Neutral assumption
            sample_count = 0
        
        # Need at least 3 samples for reliable variance
        if sample_count < 3:
            idx_str = str(aspect_index) if aspect_index is not None else "SCALAR"
            print(f"  [ADAPTIVE] {category}_{action_type}[{idx_str}]: insufficient samples ({sample_count}) → default {base_num_augment} augs")
            return base_num_augment
        
        # ========================================================================
        # COMPUTE RELATIVE VARIANCE RANK (percentile-based)
        # ========================================================================
        
        variance_rank = self._get_variance_percentile(variance, aspect_type, action_type)
        
        # Classify as high/medium/low based on percentile
        if variance_rank >= 0.67:
            variance_level = "high"
        elif variance_rank >= 0.33:
            variance_level = "medium"
        else:
            variance_level = "low"
        
        # ========================================================================
        # MULTI-FACTOR DECISION TREE (using relative variance)
        # ========================================================================
        
        # CASE 1: High relative variance = unpredictable, explore more
        if variance_level == "high":
            if success_rate > 0.7:
                # High variance + high success → moderate exploration (refinement)
                adaptive = min(10, int(base_num_augment * 2))
                reason = f"high rel.var (p{variance_rank:.0%}) + high success (refining winners)"
            else:
                # High variance + low success → aggressive exploration
                adaptive = min(10, int(base_num_augment * 3))
                reason = f"high rel.var (p{variance_rank:.0%}) + low success (searching)"
        
        # CASE 2: Medium relative variance = moderate predictability
        elif variance_level == "medium":
            if success_rate > 0.8:
                # Medium variance + very high success → keep exploring for improvements
                adaptive = min(10, int(base_num_augment * 1.5))
                reason = f"medium rel.var (p{variance_rank:.0%}) + very high success (optimizing)"
            else:
                adaptive = base_num_augment
                reason = f"medium rel.var (p{variance_rank:.0%}) (default)"
        
        # CASE 3: Low relative variance = predictable patterns
        else:
            if success_rate > 0.8:
                # Low variance + high success → STILL explore (find ceiling)
                adaptive = base_num_augment  # Keep at default
                reason = f"low rel.var (p{variance_rank:.0%}) + high success (ceiling search)"
            else:
                # Low variance + low success → pattern is consistently bad, reduce
                adaptive = max(2, base_num_augment // 2)
                reason = f"low rel.var (p{variance_rank:.0%}) + low success (consistent failure)"
        
        # ========================================================================
        # EXPLORATION BONUS (prevents getting stuck in local optima)
        # ========================================================================
        
        if random.random() < exploration_bonus_prob:
            adaptive = min(10, int(adaptive * 1.5))
            reason += " + exploration bonus"
        
        # ========================================================================
        # OUTPUT
        # ========================================================================
        
        idx_str = str(aspect_index) if aspect_index is not None else "SCALAR"
        print(f"  [ADAPTIVE] {category}_{action_type}[{idx_str}]: var={variance:.4f} ({reason}, n={sample_count}) → {adaptive} augs")
        
        return adaptive
    
    def _get_variance_percentile(
        self,
        variance: float,
        aspect_type: str,
        action_type: str
    ) -> float:
        """
        Calculate percentile rank of variance relative to all patterns.
        
        Strategy:
        1. Collect all variances for patterns matching aspect_type + action_type
        2. Compute percentile of current variance in that distribution
        3. Return 0.0-1.0 (0 = lowest variance, 1 = highest variance)
        
        Args:
            variance: Current pattern's variance
            aspect_type: "inclusion_criteria", "exclusion_criteria", "dosage", "target_primary_outcome"
            action_type: "DELETE", "MODIFY", "ADD"
            
        Returns:
            Percentile rank (0.0 to 1.0)
        """
        
        # Collect all variances for same aspect_type + action_type
        relevant_variances = []
        
        for pattern_key, pattern in self.patterns.items():
            # Parse pattern_key: "{category}_{aspect_type}_{action_type}"
            parts = pattern_key.split('_')
            if len(parts) < 3:
                continue
            
            p_action = parts[-1]  # Last part is action_type
            # aspect_type is everything between category and action_type
            # For multi-word aspect_types (e.g., "target_primary_outcome"), need to reconstruct
            p_aspect = '_'.join(parts[1:-1])  # Everything except first (category) and last (action)
            
            # Actually, safer to use pattern.aspect_type directly
            if p_action == action_type and pattern.aspect_type == aspect_type:
                if pattern.sample_count >= 3:  # Only include reliable patterns
                    relevant_variances.append(pattern.variance)
        
        # Need at least 3 patterns for meaningful percentile
        if len(relevant_variances) < 3:
            # Fallback: use all variances in pool
            relevant_variances = [
                p.variance for p in self.patterns.values() if p.sample_count >= 3
            ]
        
        # Still not enough data? Return middle percentile
        if len(relevant_variances) < 3:
            return 0.5  # Neutral middle rank
        
        # Compute percentile: how many patterns have lower variance?
        lower_count = sum(1 for v in relevant_variances if v < variance)
        percentile = lower_count / len(relevant_variances)
        
        return percentile
    
    # ========================================================================
    # WARM-START PROMPT INJECTION (for Analysis Agent)
    # ========================================================================
    
    def get_warmstart_injection(
        self,
        llm_agent,
        task_type: str = "safety",
        top_k: int = 3
    ) -> str:
        """
        Generate 1-2 sentence warm-start prompt injection.
        
        Args:
            llm_agent: LLM agent
            task_type: "safety" (default)
            top_k: Number of top patterns to include
            
        Returns:
            Prompt injection string (or empty if no patterns)
        """
        
        if not self.patterns:
            return ""
        
        # Get top patterns by effectiveness (success_rate * avg_reward)
        sorted_patterns = sorted(
            self.patterns.items(),
            key=lambda x: x[1].success_rate * x[1].avg_reward,
            reverse=True
        )
        
        top_patterns = sorted_patterns[:top_k]
        
        if not top_patterns:
            return ""
        
        # Build compact summary
        pattern_summaries = []
        for key, pattern in top_patterns:
            pattern_summaries.append(
                f"{pattern.action_type} {pattern.category} ({pattern.aspect_type}): "
                f"{pattern.success_rate:.0%} success, {pattern.key_insight}"
            )
        
        summary_text = " | ".join(pattern_summaries)
        
        # LLM: Distill into 1-2 sentences
        prompt = f"""Distill these safety-focused trial patterns into 1-2 concise sentences for domain guidance.

<patterns>
Based on {self.trials_processed} previous trials:
{summary_text}
</patterns>

<task>
Write 1-2 sentences that:
1. Highlight the most effective actions (DELETE/MODIFY/ADD on which categories)
2. Explain WHY these patterns succeed in SAFETY redesign context
3. Use imperative tone ("Prioritize...", "Focus on...")
4. Stay under 40 words total
5. Mention dosage/endpoint modifications if relevant
</task>

<output_format>
[1-2 sentences, no XML tags, no preamble]
</output_format>"""
        
        response = llm_agent.chat(prompt)
        
        # Clean response
        injection = response.strip()
        
        # Remove common LLM artifacts
        injection = re.sub(r'^(Here|Based on|The patterns suggest).*?:', '', injection, flags=re.IGNORECASE)
        injection = injection.strip()
        
        # Truncate if too long
        if len(injection.split()) > 50:
            words = injection.split()[:50]
            injection = ' '.join(words) + '...'
        
        print(f"  [WARMSTART] Generated injection ({len(injection.split())} words):")
        print(f"    {injection}")
        
        return injection
    
    # ========================================================================
    # UTILITY METHODS
    # ========================================================================
    
    def get_top_patterns(self, top_k: int = 5) -> List[Dict]:
        """Get top patterns by effectiveness (for debugging/inspection)."""
        sorted_patterns = sorted(
            self.patterns.items(),
            key=lambda x: x[1].success_rate * x[1].avg_reward,
            reverse=True
        )
        
        return [
            {
                'pattern_key': key,
                'category': p.category,
                'aspect_type': p.aspect_type,
                'action_type': p.action_type,
                'success_rate': p.success_rate,
                'avg_reward': p.avg_reward,
                'variance': p.variance,
                'key_insight': p.key_insight,
                'sample_count': p.sample_count,
                'trials': len(p.contributing_trials)
            }
            for key, p in sorted_patterns[:top_k]
        ]
    
    def get_confidence_boost(self, category: str, action_type: str, aspect_type: str) -> float:
        """
        Get confidence boost for matching pattern (for Analysis Agent).
        
        Returns:
            Boost value (0.0 - 0.15) based on success_rate
        """
        pattern_key = f"{category}_{aspect_type}_{action_type}"
        
        if pattern_key not in self.patterns:
            return 0.0
        
        pattern = self.patterns[pattern_key]
        
        # Boost proportional to success_rate, capped at 0.15
        boost = min(0.15, pattern.success_rate * 0.2)
        
        return boost
    
    def print_summary(self):
        """Print summary of global pool for debugging."""
        print(f"\n{'='*80}")
        print(f"GLOBAL KNOWLEDGE POOL SUMMARY (SAFETY)")
        print(f"{'='*80}")
        print(f"Trials Processed: {self.trials_processed}")
        print(f"Total Patterns: {len(self.patterns)}")
        print(f"Cached Strategies: {len(self.strategy_cache)}")
        print(f"Last Updated: {self.last_updated}")
        print(f"Version: {self.version}")
        
        if self.patterns:
            print(f"\nTop 5 Patterns:")
            for i, pattern_dict in enumerate(self.get_top_patterns(5), 1):
                print(f"  {i}. {pattern_dict['pattern_key']}")
                print(f"     Success: {pattern_dict['success_rate']:.1%}, "
                      f"Reward: {pattern_dict['avg_reward']:+.3f}, "
                      f"Variance: {pattern_dict['variance']:.3f}")
                print(f"     Insight: {pattern_dict['key_insight']}")
                print(f"     Samples: {pattern_dict['sample_count']} from {pattern_dict['trials']} trials")
        
        print(f"{'='*80}\n")
    
    def __repr__(self) -> str:
        return (f"GlobalKnowledgePool(patterns={len(self.patterns)}, "
                f"trials={self.trials_processed}, "
                f"cached_strategies={len(self.strategy_cache)}, "
                f"task=safety)")