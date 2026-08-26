"""
Global Knowledge Pool for Efficacy Failure Redesign

Maintains cross-trial patterns for:
- Biomarker enrichment strategies (PD-L1, EGFR, ALK, etc.)
- Dosage escalation patterns (loading dose, dose-dense, titration)
- Endpoint feasibility (OS→PFS, PFS→ORR hierarchy)
- Power optimization (sample size recommendations)

Key Features:
- Strategy classification cache (shared with Augment Agent)
- Variance-based adaptive augmentation (2-10 augmentations per aspect)
- Persistent JSON storage
- Efficacy-specific pattern categories
"""

import json
import os
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import numpy as np
from datetime import datetime


# ============================================================================
# EFFICACY-SPECIFIC STRATEGY CATEGORIES
# ============================================================================

EFFICACY_CATEGORIES = {
    # ELIGIBILITY CRITERIA (inherited from enrollment + efficacy-specific)
    "timing_restrictions": "Removing enrollment barriers (screening windows, washout periods)",
    "vague_selection": "Clarifying eligibility language for precision",
    "demographic_barriers": "Age/gender/BMI restrictions that reduce pool",
    
    # BIOMARKER ENRICHMENT (efficacy-specific)
    "biomarker_enrichment": "Adding predictive biomarkers (PD-L1, EGFR, ALK, KRAS, BRAF, HER2, MSI-H, TMB)",
    "prior_therapy_selection": "Treatment line restrictions (1L, 2L+, refractory, treatment-naive)",
    "disease_stage_enrichment": "Stage-based selection (Stage III vs IV, advanced vs metastatic, resectable)",
    "mechanism_alignment": "Selecting patients where drug mechanism is most active",
    
    # DOSAGE OPTIMIZATION (efficacy-specific - OPPOSITE of safety)
    "dosage_escalation": "Increasing total daily dose to improve response rate",
    "dosage_loading": "Adding loading dose for faster steady-state and earlier efficacy",
    "dosage_dense": "Increasing frequency/cumulative exposure (weekly vs Q3W)",
    "dosage_titration_efficacy": "Start low, escalate to efficacy target with tolerance monitoring",
    "dosage_combination": "Adding synergistic agent to enhance efficacy",
    
    # ENDPOINT FEASIBILITY (efficacy-specific)
    "endpoint_feasibility": "Switching endpoint hierarchy (OS→PFS, PFS→ORR, ORR→CBR)",
    "endpoint_composite": "Adding co-primary or composite endpoints to reduce risk",
    "endpoint_timepoint": "Adjusting assessment timepoint for mechanism kinetics",
    "endpoint_criteria": "Changing response criteria (RECIST→iRECIST for immunotherapy)",
    
    # POWER OPTIMIZATION (efficacy-specific)
    "power_optimization": "Sample size increase based on endpoint type and effect size",
    "power_enrichment_tradeoff": "Balancing enrichment (higher effect) vs enrollment (lower N)",
    
    # FALLBACK
    "other": "Unclassified efficacy pattern"
}


@dataclass
class PatternEntry:
    """
    Cross-trial pattern for efficacy optimization.
    
    Key format: f"{category}_{aspect_type}_{action_type}"
    Example: "biomarker_enrichment_inclusion_criteria_ADD"
    """
    category: str  # From EFFICACY_CATEGORIES
    aspect_type: str  # "inclusion_criteria", "exclusion_criteria", "dosage", "target_primary_outcome"
    action_type: str  # "DELETE", "MODIFY", "ADD"
    
    # Statistics (aggregated across trials)
    success_rate: float  # % with reward > 0.01
    avg_reward: float  # Mean of positive rewards
    variance: float  # Variance of all valid rewards
    sample_count: int  # Number of augmentations contributing
    
    # Insight (LLM-distilled or Python-computed)
    key_insight: str  # 1 sentence: why this pattern works
    example_best_aug: str  # Best augmentation example
    
    # Metadata
    contributing_trials: List[str]  # NCT IDs
    last_updated: str  # ISO timestamp
    
    def to_dict(self):
        return asdict(self)
    
    @staticmethod
    def from_dict(data: dict):
        return PatternEntry(**data)


class GlobalKnowledgePool:
    """
    Cross-trial knowledge pool for efficacy failure redesign.
    
    Maintains:
    1. patterns: Dict[pattern_key, PatternEntry] - aggregated statistics
    2. aspect_variance: Dict[aspect_key, float] - variance for adaptive num_augment
    3. strategy_cache: Dict[hash, category] - LLM classification cache
    4. trials_processed: int - total trials merged
    """
    
    def __init__(self):
        self.patterns: Dict[str, PatternEntry] = {}
        self.aspect_variance: Dict[str, float] = {}  # Key: f"{aspect_type}_{action_type}"
        self.strategy_cache: Dict[int, str] = {}  # Key: hash(strategy)
        self.trials_processed: int = 0
        self.last_updated: str = datetime.now().isoformat()
    
    # ========================================================================
    # PERSISTENCE
    # ========================================================================
    
    def save(self, filepath: str):
        """Save pool to JSON."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        data = {
            "patterns": {k: v.to_dict() for k, v in self.patterns.items()},
            "aspect_variance": self.aspect_variance,
            "strategy_cache": {str(k): v for k, v in self.strategy_cache.items()},
            "trials_processed": self.trials_processed,
            "last_updated": self.last_updated
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"  [GLOBAL POOL] Saved to {filepath}")
        print(f"    Patterns: {len(self.patterns)}")
        print(f"    Variance keys: {len(self.aspect_variance)}")
        print(f"    Strategy cache: {len(self.strategy_cache)}")
        print(f"    Trials processed: {self.trials_processed}")
    
    @staticmethod
    def load(filepath: str) -> 'GlobalKnowledgePool':
        """Load pool from JSON."""
        pool = GlobalKnowledgePool()
        
        if not os.path.exists(filepath):
            print(f"  [GLOBAL POOL] No existing pool at {filepath}, starting fresh")
            return pool
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        pool.patterns = {k: PatternEntry.from_dict(v) for k, v in data.get("patterns", {}).items()}
        pool.aspect_variance = data.get("aspect_variance", {})
        pool.strategy_cache = {int(k): v for k, v in data.get("strategy_cache", {}).items()}
        pool.trials_processed = data.get("trials_processed", 0)
        pool.last_updated = data.get("last_updated", datetime.now().isoformat())
        
        print(f"  [GLOBAL POOL] Loaded from {filepath}")
        print(f"    Patterns: {len(pool.patterns)}")
        print(f"    Variance keys: {len(pool.aspect_variance)}")
        print(f"    Strategy cache: {len(pool.strategy_cache)}")
        print(f"    Trials processed: {pool.trials_processed}")
        
        return pool
    
    # ========================================================================
    # STRATEGY CLASSIFICATION (SHARED WITH AUGMENT AGENT)
    # ========================================================================
    
    def classify_strategies_batch(
        self,
        strategies: List[str],
        action_types: List[str],
        llm_agent
    ) -> Dict[str, str]:
        """
        Batch classify strategies into EFFICACY_CATEGORIES (1 LLM call, cached).
        
        Returns: Dict[strategy → category]
        
        Cache hit rate: ~80% after first trial (strategies are repetitive)
        """
        if not strategies:
            return {}
        
        # Check cache
        strategy_to_category = {}
        uncached_strategies = []
        uncached_actions = []
        
        for strategy, action_type in zip(strategies, action_types):
            cache_key = hash(strategy + action_type)
            
            if cache_key in self.strategy_cache:
                strategy_to_category[strategy] = self.strategy_cache[cache_key]
            else:
                uncached_strategies.append(strategy)
                uncached_actions.append(action_type)
        
        if not uncached_strategies:
            print(f"  [STRATEGY CACHE] 100% hit rate ({len(strategies)}/{len(strategies)} cached)")
            return strategy_to_category
        
        print(f"  [STRATEGY CACHE] {len(strategies) - len(uncached_strategies)}/{len(strategies)} cached, classifying {len(uncached_strategies)} new")
        
        # Build classification prompt
        strategies_xml = []
        for i, (strategy, action_type) in enumerate(zip(uncached_strategies, uncached_actions)):
            strategy_escaped = strategy.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            strategies_xml.append(f'<strategy index="{i}" action_type="{action_type}">{strategy_escaped}</strategy>')
        
        strategies_section = "\n".join(strategies_xml)
        
        categories_text = "\n".join([f"- {k}: {v}" for k, v in EFFICACY_CATEGORIES.items()])
        
        prompt = f"""Classify redesign strategies into EFFICACY-FOCUSED categories.

<categories>
{categories_text}
</categories>

<strategies_to_classify>
{strategies_section}
</strategies_to_classify>

<classification_rules>
For EFFICACY failure redesign:

1. BIOMARKER ENRICHMENT (most common for efficacy):
   - Adding PD-L1, EGFR, ALK, KRAS, BRAF, HER2, MSI-H, TMB
   - Prior therapy line restrictions (1L, 2L+, refractory)
   - Disease stage selection (Stage III vs IV)
   → Use: biomarker_enrichment, prior_therapy_selection, disease_stage_enrichment

2. DOSAGE OPTIMIZATION (INCREASE efficacy, opposite of safety):
   - Dose escalation: "increase dose by 25-50%"
   - Loading dose: "add 2x loading dose on day 1"
   - Dose-dense: "weekly instead of Q3W"
   → Use: dosage_escalation, dosage_loading, dosage_dense

3. ENDPOINT FEASIBILITY:
   - OS→PFS, PFS→ORR hierarchy switch
   - Adding co-primary endpoints
   - Changing assessment timepoint
   → Use: endpoint_feasibility, endpoint_composite, endpoint_timepoint

4. POWER OPTIMIZATION:
   - Sample size increase recommendations
   - Balancing enrichment vs enrollment
   → Use: power_optimization, power_enrichment_tradeoff

5. ENROLLMENT BARRIERS (inherited from enrollment task):
   - Timing restrictions, vague language, demographic barriers
   → Use: timing_restrictions, vague_selection, demographic_barriers

6. FALLBACK:
   - If none match: "other"
</classification_rules>

<output_format>
<classifications>
<classification index="0">biomarker_enrichment</classification>
<classification index="1">dosage_escalation</classification>
...
</classifications>
</output_format>"""
        
        response = llm_agent.chat(prompt)
        
        # Parse response
        pattern = r'<classification index="(\d+)">(.*?)</classification>'
        matches = re.findall(pattern, response, re.DOTALL)
        
        for idx_str, category in matches:
            idx = int(idx_str)
            category = category.strip()
            
            if idx < len(uncached_strategies):
                strategy = uncached_strategies[idx]
                action_type = uncached_actions[idx]
                
                # Validate category
                if category not in EFFICACY_CATEGORIES:
                    print(f"  [WARNING] Invalid category '{category}' for strategy: {strategy[:50]}... → defaulting to 'other'")
                    category = "other"
                
                strategy_to_category[strategy] = category
                
                # Cache it
                cache_key = hash(strategy + action_type)
                self.strategy_cache[cache_key] = category
        
        # Fill missing with "other"
        for strategy in uncached_strategies:
            if strategy not in strategy_to_category:
                strategy_to_category[strategy] = "other"
                cache_key = hash(strategy + uncached_actions[uncached_strategies.index(strategy)])
                self.strategy_cache[cache_key] = "other"
        
        print(f"  [STRATEGY CACHE] Classified {len(uncached_strategies)} strategies")
        
        return strategy_to_category
    
    # ========================================================================
    # ADAPTIVE NUM_AUGMENT (VARIANCE-BASED)
    # ========================================================================
    
    def get_adaptive_num_augment(
        self,
        aspect_name: str,
        aspect_index: Optional[int],
        action_type: str,
        category: Optional[str],
        base_num_augment: int = 3,
        exploration_bonus_prob: float = 0.10,
    ) -> int:
        """
        ROI-driven adaptive num_augment.

        Budget is keyed on pool effectiveness percentiles (success_rate *
        avg_reward), not on variance. Replaces the old variance-driven rule
        which allocated x3 budget to 'high variance + low success' patterns --
        the reward-hacking anti-pattern. Only invoked when global_pool is
        enabled (Augment_Agent._compute_adaptive_num_augment returns
        base_num_augment early when global_pool is None, so wo_mem is
        unaffected by this rewrite).

        Tiers over patterns with sample_count >= 3:
            eff >= p80 -> x3  (capped at PER_ASPECT_CAP=6)
            p50..p80   -> x2
            p20..p50   -> x1  (default)
            < p20      -> //2 (starve, min 2)
        Cold pattern (sample_count < 3): weak prior from aspect_type+action avg.

        Preserves efficacy-specific aspect_type detection (dosage /
        target_primary_outcome / inclusion / exclusion).
        """
        import random

        PER_ASPECT_CAP = 6

        # Preserve efficacy-specific aspect_type detection.
        if aspect_name == "dosage":
            aspect_type = "dosage"
        elif aspect_name == "target_primary_outcome":
            aspect_type = "target_primary_outcome"
        elif "inclusion" in aspect_name:
            aspect_type = "inclusion_criteria"
        elif "exclusion" in aspect_name:
            aspect_type = "exclusion_criteria"
        else:
            aspect_type = "other"

        pattern_key = f"{category}_{aspect_type}_{action_type}" if category else None
        pattern = self.patterns.get(pattern_key) if pattern_key else None
        idx_str = str(aspect_index) if aspect_index is not None else "ADD"

        # Track whether the per-pattern branch put us into the bottom-20%
        # "starve" tier -- used by the per_pattern_bad guard below.
        per_pattern_bottom_starve = False

        # Cold pattern: weak prior, no hard-gate bypass.
        if pattern is None or pattern.sample_count < 3:
            type_eff = self._aspect_type_action_avg_effectiveness(aspect_type, action_type)
            if type_eff > 0.018:
                adaptive = min(PER_ASPECT_CAP, base_num_augment + 1)
                reason = f"cold; weak prior eff={type_eff:.4f} -> +1"
            else:
                adaptive = base_num_augment
                reason = f"cold; weak prior eff={type_eff:.4f} -> default"
            pattern_n_for_log = 0
        else:
            eff = pattern.success_rate * pattern.avg_reward
            p80, p50, p20 = self._pool_eff_percentiles()

            if eff >= p80:
                adaptive = min(PER_ASPECT_CAP, base_num_augment * 3)
                reason = f"top-20% ROI (eff={eff:.4f} >= p80={p80:.4f})"
            elif eff >= p50:
                adaptive = min(PER_ASPECT_CAP, base_num_augment * 2)
                reason = f"50-80% ROI (eff={eff:.4f}, p50={p50:.4f})"
            elif eff >= p20:
                adaptive = base_num_augment
                reason = f"20-50% ROI (eff={eff:.4f}) -> default"
            else:
                adaptive = max(2, base_num_augment // 2)
                reason = f"bottom-20% ROI (eff={eff:.4f} < p20={p20:.4f}) -> starve"
                per_pattern_bottom_starve = True

            if random.random() < exploration_bonus_prob:
                adaptive = min(PER_ASPECT_CAP, adaptive + 1)
                reason += " +explore"

            pattern_n_for_log = pattern.sample_count

        # =====================================================================
        # ASPECT-TYPE HIGH-LEVERAGE OVERRIDE (efficacy-specific).
        # For `dosage` and `target_primary_outcome` -- unique to efficacy and
        # with outsize influence on the reward model -- consult aggregate
        # historical success across ALL patterns of that (aspect_type,
        # action_type). If the aggregate signal says "historically most
        # modifications of this aspect_type succeeded" (weighted success_rate
        # >= 0.50 over at least 10 events), grant a larger exploration budget:
        # cap 10, floor 6. This captures the efficacy pool's real structure
        # (e.g. dosage_MODIFY shows sr=71% across 7 patterns and 24 events;
        # target_primary_outcome_MODIFY shows sr=14% across 2 patterns and
        # 35 events and thus does NOT trigger the override).
        #
        # Refinement: also require NOT(per-pattern bottom-20% starve).
        # Rationale: the aggregate signal says "dosage generally works" but a
        # specific pattern that already has n>=3 AND eff<p20 is the pool
        # actively saying "this particular sub-category fails". Firing the
        # override on such a sub-category forces extra augmentations onto a
        # pattern the pool has already rejected. Respecting per-pattern starve
        # keeps aggregate-driven lift on healthy patterns and avoids wasting
        # budget on ones the pool explicitly rejects.
        #
        # Rules:
        #   * Only applies when aspect_type in {"dosage", "target_primary_outcome"}.
        #   * Requires agg_n >= 10 AND agg_sr >= 0.50.
        #   * Skip if per-pattern decision was bottom-20% starve.
        #     Cold patterns (n<3) still qualify -- no evidence yet, use the
        #     aggregate signal.
        #   * Floor 6, cap 10. Never lowers a higher tier result.
        #   * wo_mem: this function is only called when global_pool is not
        #     None. Zero wo_mem impact.
        # =====================================================================
        if aspect_type in ("dosage", "target_primary_outcome"):
            agg_sr, agg_n = self._aspect_type_aggregate_success(aspect_type, action_type)
            if agg_n >= 10 and agg_sr >= 0.50 and not per_pattern_bottom_starve:
                HIGH_LEV_CAP = 10
                HIGH_LEV_FLOOR = 6
                new_adaptive = min(HIGH_LEV_CAP, max(HIGH_LEV_FLOOR, adaptive))
                if new_adaptive != adaptive:
                    reason += f" [HIGH-LEV agg_sr={agg_sr:.2f} n={agg_n}: {adaptive}->{new_adaptive}]"
                    adaptive = new_adaptive

        print(f"  [ADAPTIVE-ROI] {category}_{aspect_type}_{action_type}[{idx_str}]: {reason}, n={pattern_n_for_log} -> {adaptive} augs")
        return adaptive

    def _pool_eff_percentiles(self):
        """Cached (p80,p50,p20) of pool pattern effectiveness (sample_count>=10).

        Invalidates on pattern-count change. Falls back to hand-calibrated
        defaults when pool is too small. Only called by the ROI path in
        get_adaptive_num_augment, so wo_mem never touches this.
        """
        reliable = [p.success_rate * p.avg_reward
                    for p in self.patterns.values()
                    if p.sample_count >= 10]
        cache_key = (len(reliable), len(self.patterns))
        if getattr(self, "_eff_pct_cache_key", None) == cache_key:
            return self._eff_pct_cache
        if len(reliable) < 5:
            p80, p50, p20 = 0.018, 0.013, 0.010
        else:
            p80 = float(np.percentile(reliable, 80))
            p50 = float(np.percentile(reliable, 50))
            p20 = float(np.percentile(reliable, 20))
        self._eff_pct_cache_key = cache_key
        self._eff_pct_cache = (p80, p50, p20)
        return self._eff_pct_cache

    def _aspect_type_aggregate_success(self, aspect_type: str, action_type: str):
        """Sample-count-weighted success_rate across all patterns matching
        (aspect_type, action_type) with sample_count >= 3.

        Returns (weighted_sr, total_n). Used by the aspect-type
        HIGH-LEVERAGE override in `get_adaptive_num_augment` to detect
        aspect-type-level success signals (e.g. dosage MODIFY succeeding
        across many distinct category-patterns even when each individual
        category-pattern has small sample_count).
        """
        total_n = 0
        w_sr = 0.0
        for p in self.patterns.values():
            if (p.aspect_type == aspect_type
                    and p.action_type == action_type
                    and p.sample_count >= 3):
                w_sr += p.success_rate * p.sample_count
                total_n += p.sample_count
        if total_n == 0:
            return 0.0, 0
        return w_sr / total_n, total_n

    def _aspect_type_action_avg_effectiveness(self, aspect_type: str, action_type: str) -> float:
        """Mean(success_rate * avg_reward) over patterns matching aspect_type+action.

        Used as a weak prior for cold patterns (sample_count<3). Returns 0.013
        (a neutral default, matching the p50 fallback) when no patterns match.
        """
        vals = [p.success_rate * p.avg_reward
                for p in self.patterns.values()
                if p.aspect_type == aspect_type
                and p.action_type == action_type
                and p.sample_count >= 3]
        if not vals:
            return 0.013
        return sum(vals) / len(vals)
    
    # ========================================================================
    # MERGE TRIAL (DISTILL PATTERNS FROM REWARDED CHAIN)
    # ========================================================================
    
    def merge_trial(
        self,
        nct_id: str,
        rewarded_chain_path: str,
        llm_agent,
        task_type: str = "efficacy"
    ):
        """
        Distill patterns from rewarded chain and merge into global pool.
        
        Process:
        1. Load rewarded chain
        2. Compute statistics (Python)
        3. Classify strategies (LLM, usually cache hit)
        4. Merge into patterns (Python weighted average)
        5. Update variance lookup (Python)
        
        LLM calls: 0-1 (only if strategy cache miss)
        """
        
        print(f"\n[GLOBAL POOL] Merging trial {nct_id}...")
        
        # Load rewarded chain
        with open(rewarded_chain_path, 'r') as f:
            rewarded_chain = json.load(f)
        
        # Collect strategies for classification
        strategies_to_classify = []
        action_types_to_classify = []
        aspect_data = []
        
        for aspect in rewarded_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
            aspect_type = aspect.get("aspect_type", "list")
            action_type = aspect["analysis"]["action_type"]
            strategy = aspect["analysis"]["strategy"]
            reward_results = aspect["augment"]["reward_results"]
            
            # Skip if no valid rewards
            valid_rewards = [r["reward"] for r in reward_results if r["valid"]]
            if not valid_rewards:
                continue
            
            # Compute statistics
            success_rate = len([r for r in valid_rewards if r > 0.01]) / len(valid_rewards)
            avg_reward = np.mean([r for r in valid_rewards if r > 0.01]) if any(r > 0.01 for r in valid_rewards) else 0.0
            variance = np.var(valid_rewards)
            sample_count = len(valid_rewards)
            
            # Get best augmentation
            best_result = max(reward_results, key=lambda x: x["reward"] if x["valid"] else -999)
            best_aug = best_result["augmented_value"]
            
            # Collect for classification
            strategies_to_classify.append(strategy)
            action_types_to_classify.append(action_type)
            
            # Determine aspect_type for patterns
            if aspect_name == "dosage":
                pattern_aspect_type = "dosage"
            elif aspect_name == "target_primary_outcome":
                pattern_aspect_type = "target_primary_outcome"
            elif "inclusion" in aspect_name:
                pattern_aspect_type = "inclusion_criteria"
            elif "exclusion" in aspect_name:
                pattern_aspect_type = "exclusion_criteria"
            else:
                pattern_aspect_type = "other"
            
            aspect_data.append({
                "aspect_name": aspect_name,
                "aspect_index": aspect_index,
                "aspect_type": pattern_aspect_type,
                "action_type": action_type,
                "strategy": strategy,
                "success_rate": success_rate,
                "avg_reward": avg_reward,
                "variance": variance,
                "sample_count": sample_count,
                "best_aug": best_aug
            })
        
        if not strategies_to_classify:
            print(f"  [GLOBAL POOL] No valid aspects to merge from {nct_id}")
            return
        
        # Classify strategies (usually cache hit)
        strategy_categories = self.classify_strategies_batch(
            strategies_to_classify,
            action_types_to_classify,
            llm_agent
        )
        
        # Merge into patterns
        for data in aspect_data:
            strategy = data["strategy"]
            category = strategy_categories.get(strategy, "other")
            aspect_type = data["aspect_type"]
            action_type = data["action_type"]
            
            pattern_key = f"{category}_{aspect_type}_{action_type}"
            
            if pattern_key in self.patterns:
                # Weighted average merge
                existing = self.patterns[pattern_key]
                old_n = existing.sample_count
                new_n = data["sample_count"]
                total_n = old_n + new_n
                
                existing.success_rate = (existing.success_rate * old_n + data["success_rate"] * new_n) / total_n
                existing.avg_reward = (existing.avg_reward * old_n + data["avg_reward"] * new_n) / total_n
                existing.variance = (existing.variance * old_n + data["variance"] * new_n) / total_n
                existing.sample_count = total_n
                
                # Update best if better
                if data["avg_reward"] > existing.avg_reward:
                    existing.example_best_aug = data["best_aug"]
                
                # Add trial to contributors
                if nct_id not in existing.contributing_trials:
                    existing.contributing_trials.append(nct_id)
                
                existing.last_updated = datetime.now().isoformat()
                
                print(f"  [MERGE] {pattern_key}: {old_n} + {new_n} = {total_n} samples")
            
            else:
                # Create new pattern
                key_insight = f"{category} with {action_type} action shows {data['success_rate']:.1%} success rate"
                
                self.patterns[pattern_key] = PatternEntry(
                    category=category,
                    aspect_type=aspect_type,
                    action_type=action_type,
                    success_rate=data["success_rate"],
                    avg_reward=data["avg_reward"],
                    variance=data["variance"],
                    sample_count=data["sample_count"],
                    key_insight=key_insight,
                    example_best_aug=data["best_aug"],
                    contributing_trials=[nct_id],
                    last_updated=datetime.now().isoformat()
                )
                
                print(f"  [NEW] {pattern_key}: {data['sample_count']} samples")
        
        # Update variance lookup
        for data in aspect_data:
            aspect_key = f"{data['aspect_type']}_{data['action_type']}"
            
            if aspect_key in self.aspect_variance:
                # Running average (simple approach)
                self.aspect_variance[aspect_key] = (self.aspect_variance[aspect_key] + data['variance']) / 2
            else:
                self.aspect_variance[aspect_key] = data['variance']
        
        # Increment trials processed
        self.trials_processed += 1
        self.last_updated = datetime.now().isoformat()
        
        print(f"  [GLOBAL POOL] Merged {nct_id} → {len(self.patterns)} patterns total")
    
    # ========================================================================
    # WARM-START INJECTION (FOR ANALYSIS AGENT)
    # ========================================================================
    
    def get_warmstart_injection(
        self,
        llm_agent,
        task_type: str = "efficacy",
        top_k: int = 3
    ) -> Optional[str]:
        """
        Generate warm-start injection for Analysis Agent (iteration 1 only).
        
        Returns: 1-2 sentence summary of top K patterns
        
        LLM call: 1 (distill patterns into guidance)
        """
        
        if not self.patterns or self.trials_processed == 0:
            return None
        
        # Get top K patterns by success_rate * sample_count
        patterns_sorted = sorted(
            self.patterns.values(),
            key=lambda p: p.success_rate * p.sample_count,
            reverse=True
        )
        
        top_patterns = patterns_sorted[:top_k]
        
        if not top_patterns:
            return None
        
        # Build patterns summary
        patterns_text = []
        for i, pattern in enumerate(top_patterns):
            patterns_text.append(
                f"{i+1}. {pattern.category} ({pattern.aspect_type}, {pattern.action_type}): "
                f"{pattern.success_rate:.1%} success, avg_reward={pattern.avg_reward:+.3f}, "
                f"N={pattern.sample_count}, trials={len(pattern.contributing_trials)}"
            )
            patterns_text.append(f"   Example: {pattern.example_best_aug[:100]}...")
        
        patterns_section = "\n".join(patterns_text)
        
        prompt = f"""Distill cross-trial patterns into ACTIONABLE guidance for trial redesign (EFFICACY focus).

<top_patterns>
{patterns_section}
</top_patterns>

<task>
Synthesize these patterns into 1-2 concise sentences for Analysis Agent.

Focus on:
1. HIGHEST IMPACT actions (what works best for efficacy)
2. CONCRETE guidance (specific biomarkers, dose changes, endpoint switches)
3. EFFICACY-SPECIFIC insights (biomarker enrichment, dose escalation, endpoint feasibility)

Do NOT:
- List patterns individually
- Use generic language
- Mention pattern IDs or statistics

Example good synthesis:
"Prioritize DELETE on timing_restrictions (85% success) and ADD biomarker enrichment with PD-L1 ≥50% or EGFR mutation. Dosage escalation by 30-50% consistently improves ORR when safety margin permits."

Example bad synthesis:
"Pattern 1 shows 85% success. Pattern 2 shows biomarker enrichment is good. Consider dosage changes."
</task>

<output_format>
[1-2 sentences of actionable guidance for efficacy optimization]
</output_format>"""
        
        response = llm_agent.chat(prompt)
        
        # Clean response
        guidance = response.strip()
        
        # Remove XML tags if present
        if "<" in guidance and ">" in guidance:
            guidance = re.sub(r'<[^>]+>', '', guidance).strip()
        
        print(f"  [WARM-START] Generated guidance from {len(top_patterns)} patterns:")
        print(f"    {guidance}")
        
        return guidance
    
    # ========================================================================
    # UTILITY METHODS
    # ========================================================================
    
    def get_pattern_summary(self) -> Dict:
        """Get summary statistics for debugging."""
        summary = {
            "total_patterns": len(self.patterns),
            "total_trials": self.trials_processed,
            "by_category": defaultdict(int),
            "by_aspect_type": defaultdict(int),
            "by_action_type": defaultdict(int),
            "top_5_patterns": []
        }
        
        for pattern in self.patterns.values():
            summary["by_category"][pattern.category] += 1
            summary["by_aspect_type"][pattern.aspect_type] += 1
            summary["by_action_type"][pattern.action_type] += 1
        
        # Get top 5 by success_rate * sample_count
        top_5 = sorted(
            self.patterns.items(),
            key=lambda x: x[1].success_rate * x[1].sample_count,
            reverse=True
        )[:5]
        
        for key, pattern in top_5:
            summary["top_5_patterns"].append({
                "key": key,
                "success_rate": pattern.success_rate,
                "avg_reward": pattern.avg_reward,
                "sample_count": pattern.sample_count,
                "trials": len(pattern.contributing_trials)
            })
        
        return summary
    
    def print_summary(self):
        """Print human-readable summary."""
        summary = self.get_pattern_summary()
        
        print(f"\n{'='*80}")
        print("GLOBAL KNOWLEDGE POOL SUMMARY (EFFICACY)")
        print(f"{'='*80}")
        print(f"Total patterns: {summary['total_patterns']}")
        print(f"Total trials processed: {summary['total_trials']}")
        print(f"Last updated: {self.last_updated}")
        
        print(f"\nBy Category:")
        for category, count in sorted(summary['by_category'].items(), key=lambda x: x[1], reverse=True):
            print(f"  {category}: {count}")
        
        print(f"\nBy Aspect Type:")
        for aspect_type, count in sorted(summary['by_aspect_type'].items(), key=lambda x: x[1], reverse=True):
            print(f"  {aspect_type}: {count}")
        
        print(f"\nBy Action Type:")
        for action_type, count in sorted(summary['by_action_type'].items(), key=lambda x: x[1], reverse=True):
            print(f"  {action_type}: {count}")
        
        print(f"\nTop 5 Patterns:")
        for i, p in enumerate(summary['top_5_patterns']):
            print(f"  {i+1}. {p['key']}")
            print(f"     Success: {p['success_rate']:.1%}, Reward: {p['avg_reward']:+.3f}, N={p['sample_count']}, Trials={p['trials']}")
        
        print(f"{'='*80}\n")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Example: Create and save empty pool
    pool = GlobalKnowledgePool()
    pool.save("./saves/efficacy/global_knowledge_pool.json")
    
    # Example: Load and print summary
    loaded_pool = GlobalKnowledgePool.load("./saves/efficacy/global_knowledge_pool.json")
    loaded_pool.print_summary()