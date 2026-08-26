import json
import pandas as pd
import os
import sys
import itertools
import copy
import re
import numpy as np
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict
from xml.etree import ElementTree as ET

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)

from tools.env_simulator.gbdt import test_gbdt, test_loader, FeatureConfig
from tools.reward_model.reward_calculator_safety import compare_chains_and_generate_reports
from utils.csv2encode import encode_csv
from agents_base.LLM_Agent import LLMAgent
from utils.agent_utils import SAFETY_CONFIG, extract_aspect_value


# Temp file path
trial_test_df_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/split/safety/all.csv")
# Hard-coded model path
model_dir = os.path.join(project_root, "tools/env_simulator/checkpoints/gbdt_safety_model.txt")

STRING_ASPECT_COLUMN_MAPPING = {
    "target_primary_outcome": "primary_outcome",
    "dosage": "dosage"
}

class ExplorationAgent:
    """
    Safety Exploration Agent with dosage/outcome support.
    
    Key features (Novelties):
    1. Historical augmentation aggregation across ALL iterations (not just last)
    2. Aspect coverage tracking (explored vs banned aspects)
    3. String aspect support (dosage, target_primary_outcome) in examples
    4. Action-level avg_reward injection into analysis rules
    5. Global pool integration for cross-trial learning
    
    Supports:
    - LIST aspects (eligibility criteria): factorial combinations
    - STRING aspects (dosage, target_primary_outcome): direct replacement
    - CRITICAL: Handles missing SMILES/ICD with zero-padding (768 dims each)
    """
    
    def __init__(self, llm_agent: LLMAgent, max_candidates_threshold: int = 1000, beam_width: int = 8):
        self.llm = llm_agent
        self.agent_name = "SafetyExplorationAgent"
        self.step_type = "exploration"
        self.max_candidates_threshold = max_candidates_threshold
        self.beam_width = beam_width
        self.config = SAFETY_CONFIG
        # Set to True by the driver (Retrial_Agent.py:565) when global_pool is
        # enabled. When True, _distill_iteration_rules writes a
        # `cumulative_selected` key into analysis_rules.json so Analysis
        # Agent's next-iter rotation block can read it. When False (wo_mem),
        # the key is never written -- analysis_rules.json stays byte-identical
        # to the pre-port schema.
        self.write_cumulative_selected = False

    def execute(
        self,
        pruned_chain_path: str,
        output_dir: str,
        iteration: int = 1,
        prev_rewarded_chain_path: Optional[str] = None,
        global_pool=None  # NEW: Global knowledge pool for cross-trial learning
    ) -> pd.DataFrame:
        """
        Execute exploration pipeline with safety focus.
        
        Args:
            pruned_chain_path: Path to pruned reasoning chain JSON
            output_dir: Directory to save augmented trials and rewards
            iteration: Current iteration number
            prev_rewarded_chain_path: Path to previous iteration's rewarded chain (used for multi-iter aggregation)
            global_pool: GlobalKnowledgePool for cross-trial pattern aggregation
            
        Returns:
            ranked_df: DataFrame with ranked augmented trials
        """
        
        # Load pruned chain
        with open(pruned_chain_path, 'r') as f:
            pruned_chain = json.load(f)
        
        nct_id = pruned_chain["trial_data"]["nct_id"]
        
        print(f"\n{'='*80}")
        print(f"SAFETY EXPLORATION AGENT: {nct_id} (Iteration {iteration})")
        print(f"{'='*80}")
        
        # ====================================================================
        # NOVELTY 1: LOAD HISTORICAL AUGMENTATIONS (ALL ITERATIONS)
        # ====================================================================
        
        historical_augs = None
        if iteration > 1 and prev_rewarded_chain_path and os.path.exists(prev_rewarded_chain_path):
            print(f"\n[HISTORY] Loading top augmentations from ALL previous iterations")
            historical_augs = self._extract_historical_augmentations_aggregated(
                prev_rewarded_chain_path
            )
            total_historical = sum(len(v) for v in historical_augs.values())
            print(f"[HISTORY] Extracted {total_historical} historical augmentations across all iterations")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Step 1: Estimate candidate space size
        print("\nStep 1: Estimating candidate space...")
        estimated_size = self._estimate_candidate_space_with_history(pruned_chain, historical_augs)
        print(f"  Estimated candidates: {estimated_size:,}")
        
        # Decide exploration strategy
        use_beam_search = estimated_size >= self.max_candidates_threshold
        strategy = "BEAM SEARCH" if use_beam_search else "FULL FACTORIAL"
        print(f"  Strategy: {strategy}")
        
        # Step 2: Generate combinations
        df_save_path = os.path.join(output_dir, "augmented.csv")
        encode_save_path = os.path.join(output_dir, "augmented.pt")
        ranked_df_save_path = os.path.join(output_dir, "augmented_ranked.csv")
        
        print(f"\nStep 2: Generating combinations ({strategy})...")
        if use_beam_search:
            candidate_df = self._trial_df_beam_search_reconstruction(
                pruned_chain, 
                df_save_path,
                historical_augs
            )
        else:
            candidate_df = self._trial_df_full_factorial_reconstruction(
                pruned_chain, 
                df_save_path,
                historical_augs
            )
        
        # Step 3: Encode features with FORCED zero-padding for missing ADMET/ICD
        print("\nStep 3: Encoding features (safety config with zero-padding fallback)...")
        
        # Check if SMILES/ICD exist in CSV
        df_check = pd.read_csv(df_save_path)
        has_valid_smiles = False
        has_valid_icd = False
        
        if 'smiless' in df_check.columns:
            valid_smiles = (df_check['smiless'].notna() & 
                            (df_check['smiless'] != '') & 
                            (df_check['smiless'] != 'Not specified')).sum()
            has_valid_smiles = valid_smiles > 0
            print(f"  [INFO] SMILES data: {valid_smiles}/{len(df_check)} rows have valid data")
        
        if 'icdcode' in df_check.columns:
            valid_icd = (df_check['icdcode'].notna() & 
                         (df_check['icdcode'] != '') & 
                         (df_check['icdcode'] != 'Not specified')).sum()
            has_valid_icd = valid_icd > 0
            print(f"  [INFO] ICD data: {valid_icd}/{len(df_check)} rows have valid data")
        
        if not has_valid_smiles:
            print(f"  [WARNING] No valid SMILES found - ADMET will be zero-padded (768 dims)")
        if not has_valid_icd:
            print(f"  [WARNING] No valid ICD found - ICD will be zero-padded (768 dims)")
        
        # Clear cache to force fresh encoding
        import shutil
        cache_dir = os.path.join(output_dir, "encoding_cache")
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
        
        # Encode (will zero-pad ADMET/ICD if missing)
        encode_csv(
            csv_path=df_save_path,
            encode_path=output_dir,
            encode_modules=None,  # All modules
            use_trialbench_style=True,
            batch_size=32,
            encode_protocols=True,
            encode_admet=True,  # Will zero-pad if no SMILES
            encode_icd=True,    # Will zero-pad if no ICD
            encode_dosage=True,
            smiles_column='smiless',
            icd_column='icdcode',
            dosage_column='dosage',
            verbose=True
        )
        
        # Step 4: Test with GBDT model (handle zero-padded features)
        print("\nStep 4: Testing with GBDT model (safety config)...")
        safety_config = FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=False,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=True,  # Will be zero-padded if missing
            use_icd=True,    # Will be zero-padded if missing
            use_dosage=True
        )
        
        augmented_test_X, augmented_test_y = test_loader(encode_save_path, safety_config)
        
        # Verify dimensions (should be 6173 even with zero-padded ADMET/ICD)
        expected_dims = 6173
        actual_dims = augmented_test_X.shape[1]
        
        if actual_dims != expected_dims:
            print(f"\n[ERROR] Dimension mismatch!")
            print(f"  Expected: {expected_dims}")
            print(f"  Got: {actual_dims}")
            print(f"  Missing: {expected_dims - actual_dims}")
            
            # Debug: Check .pt file
            import torch
            from utils.csv2encode import ClinicalDataset
            torch.serialization.add_safe_globals([ClinicalDataset])
            encoded_data = torch.load(encode_save_path, weights_only=False)
            first_sample = encoded_data[0]
            
            print(f"\n[DEBUG] First sample in .pt file:")
            print(f"  admet_features: {type(first_sample.admet_features)}")
            print(f"  icd_features: {type(first_sample.icd_features)}")
            print(f"  dosage_features: {type(first_sample.dosage_features)}")
            
            raise ValueError(
                f"Dimension mismatch! Expected {expected_dims}, got {actual_dims}. "
                f"Even with zero-padding, dimensions should match. "
                f"Check csv2encode.py zero-padding logic."
            )
        
        print(f"  [✓] Feature dimensions verified: {actual_dims} (including zero-padded ADMET/ICD if needed)")
        
        _, y_pred = test_gbdt(augmented_test_X, augmented_test_y, model_dir)
        
        # Step 5: Rank results
        print("\nStep 5: Ranking results...")
        candidate_df.insert(1, "pred_prob", y_pred)
        
        # Keep original first row, sort others by prob descending
        original_row = candidate_df.iloc[[0]]
        candidate_rows = candidate_df.iloc[1:].sort_values(by="pred_prob", ascending=False)
        ranked_df = pd.concat([original_row, candidate_rows], ignore_index=True)
        
        ranked_df.to_csv(ranked_df_save_path, index=False)
        
        print(f"\nOriginal prob: {ranked_df.iloc[0]['pred_prob']:.4f}")
        print(f"Best prob: {ranked_df['pred_prob'].max():.4f}")
        print(f"Improvement: {ranked_df['pred_prob'].max() - ranked_df.iloc[0]['pred_prob']:.4f}")
        
        # Step 6: Generate reward reports
        print("\nStep 6: Generating reward reports...")
        rewards_dir = os.path.join(output_dir, "rewards")
        historical_report, rewarded_json_path = compare_chains_and_generate_reports(
            pruned_chain_path,
            ranked_df_save_path,
            rewards_dir
        )
        
        # Step 7: Distill rules for next iteration
        print("\nStep 7: Distilling rules for next iteration...")
        self._distill_iteration_rules(
            rewarded_json_path,
            rewards_dir,
            iteration
        )
        
        # Step 8: Update top augmentations tracker
        print("\nStep 8: Updating top augmentations tracker...")
        self._update_top_augmentations_tracker(
            rewarded_json_path=rewarded_json_path,
            iteration=iteration,
            nct_id=nct_id,
            task_type="safety"
        )
        
        # ====================================================================
        # NOVELTY 5: GLOBAL POOL INTEGRATION
        # ====================================================================
        
        if global_pool:
            print(f"\n[GLOBAL] Merging trial into global knowledge pool...")
            global_pool.merge_trial(
                nct_id=nct_id,
                rewarded_chain_path=rewarded_json_path,
                llm_agent=self.llm,
                task_type="safety"
            )
            
            # Save pool
            global_pool_path = os.path.join(
                project_root,
                f"results/safety/global_knowledge_pool.json"
            )
            global_pool.save(global_pool_path)
            print(f"[GLOBAL] Saved updated pool: {global_pool_path}")
        
        print(f"\n{'='*80}")
        print(f"Exploration complete! Results saved to: {output_dir}")
        print(f"{'='*80}\n")
        
        return ranked_df
    
    # ========================================================================
    # NOVELTY 1: HISTORICAL AGGREGATION ACROSS ALL ITERATIONS
    # ========================================================================
    
    def _extract_historical_augmentations_aggregated(
        self,
        rewarded_chain_path: str,
        percentile_threshold: float = 75.0,
        min_reward: float = -0.005  # MODERATE threshold (changed from 0.01)
    ) -> Dict[Tuple[str, Optional[int], str, str], List[str]]:
        """
        Extract top-performing augmentations from ALL previous iterations.
        
        Aggregates across iter1, iter2, ..., iterN-1 (not just last iteration).
        
        Args:
            rewarded_chain_path: Path to most recent iteration's rewarded chain
            percentile_threshold: Percentile cutoff for reward ranking
            min_reward: Minimum reward threshold (MODERATE = -0.005, includes near-zero)
            
        Returns:
            Dict mapping (aspect_name, aspect_index, action_type, aspect_type) → List[augmentation]
        """
        
        historical_augs: Dict[Tuple[str, Optional[int], str, str], List[str]] = defaultdict(list)
        total_candidates = 0
        extracted_count = 0

        # ====================================================================
        # 1) REGEX: Extract iteration number from path
        # ====================================================================
        
        # Example path: ./results/safety/NCT123/iter3/augmented/rewards/NCT123_reasoning_chain_rewarded.json
        iter_dir = os.path.dirname(rewarded_chain_path)
        m = re.search(r"iter(\d+)", iter_dir)
        
        if m:
            current_iter = int(m.group(1))
            # Root up to (but not including) "iter{current_iter}"
            trial_root_dir = iter_dir[:m.start()].rstrip("/\\")
        else:
            # Fallback: no iteration in path, behave as single-iteration (iteration 1)
            current_iter = None
            trial_root_dir = None
            print(f"  [HISTORY] No iteration number found in path, processing single file")

        # ====================================================================
        # 2) HELPER: Process a single rewarded_chain JSON
        # ====================================================================
        
        def _process_chain(chain_path: str, iter_label: Optional[int]) -> Tuple[int, int]:
            nonlocal historical_augs
            local_total = 0
            local_extracted = 0

            if not os.path.exists(chain_path):
                # Silently skip missing iterations
                return 0, 0

            with open(chain_path, 'r') as f:
                rewarded_chain = json.load(f)

            for aspect in rewarded_chain["aspect_li"]:
                aspect_name = aspect["aspect_name"]
                aspect_index = aspect.get("aspect_index")
                aspect_type = aspect.get("aspect_type", "list")
                action_type = aspect["analysis"]["action_type"]
                reward_results = aspect["augment"]["reward_results"]

                for result in reward_results:
                    local_total += 1

                    if not result.get("valid", False):
                        continue

                    reward = result.get("reward", 0.0)
                    if reward < min_reward:
                        continue

                    percentile = result.get("percentile", 0.0)
                    if percentile < percentile_threshold:
                        continue

                    aug_value = result["augmented_value"]
                    key = (aspect_name, aspect_index, action_type, aspect_type)
                    historical_augs[key].append(aug_value)
                    local_extracted += 1

                    idx_str = str(aspect_index) if aspect_index is not None else "ADD/SCALAR"
                    iter_info = f"iter{iter_label}" if iter_label is not None else "iter?"
                    print(
                        f"  [HISTORY] Extracted ({iter_info}): "
                        f"[{aspect_name}][{idx_str}][{action_type}] (type={aspect_type}) "
                        f"reward={reward:+.4f}, percentile={percentile:.1f}%"
                    )

            return local_total, local_extracted

        # ====================================================================
        # 3) AGGREGATE OVER ALL PREVIOUS ITERATIONS
        # ====================================================================
        
        if current_iter is not None and trial_root_dir is not None:
            # Include all iterations from 1..current_iter (skip missing on disk)
            filename = os.path.basename(rewarded_chain_path)
            
            for iter_id in range(1, current_iter + 1):
                chain_dir = os.path.join(trial_root_dir, f"iter{iter_id}", "augmented", "rewards")
                chain_path = os.path.join(chain_dir, filename)
                
                t, e = _process_chain(chain_path, iter_id)
                total_candidates += t
                extracted_count += e
        else:
            # Fallback (no iter regex found): behave like single file
            t, e = _process_chain(rewarded_chain_path, None)
            total_candidates += t
            extracted_count += e

        print(f"  [HISTORY] Extraction summary: {extracted_count}/{total_candidates} augmentations extracted")

        return dict(historical_augs)
    
    def _update_top_augmentations_tracker(
        self,
        rewarded_json_path: str,
        iteration: int,
        nct_id: str,
        task_type: str = "safety",
        percentile_threshold: float = 75.0,
        min_reward: float = 0.0
    ):
        """
        Update the consolidated top augmentations tracker JSON.
        
        Accumulates top-25% augmentations across iterations into a single
        human-inspectable JSON file at the trial level.
        
        File: ./results/{task_type}/{nct_id}/top_augmentations_tracker.json
        """
        
        # Load rewarded chain
        with open(rewarded_json_path, 'r') as f:
            rewarded_chain = json.load(f)
        
        # Tracker file path (trial level, not per-iteration)
        tracker_path = f'./results/{task_type}/{nct_id}/top_augmentations_tracker.json'
        
        # Load existing tracker or create new
        if os.path.exists(tracker_path):
            with open(tracker_path, 'r') as f:
                tracker = json.load(f)
        else:
            tracker = {
                "nct_id": nct_id,
                "task_type": task_type,
                "last_updated_iter": 0,
                "total_top_augmentations": 0,
                "augmentations": []
            }
        
        # Collect existing aug_ids to avoid duplicates
        existing_aug_ids = {a["aug_id"] for a in tracker["augmentations"]}
        
        new_count = 0
        
        for aspect in rewarded_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
            aspect_type = aspect.get("aspect_type", "list")
            action_type = aspect["analysis"]["action_type"]
            original_value = aspect.get("original_value", "N/A")
            failure_analysis = aspect["analysis"].get("failure_analysis", "")
            strategy = aspect["analysis"].get("strategy", "")
            confidence = aspect["analysis"].get("confidence", 0.0)
            reward_results = aspect["augment"].get("reward_results", [])
            
            for idx, result in enumerate(reward_results):
                if not result["valid"]:
                    continue
                
                reward = result["reward"]
                percentile = result.get("percentile", 0)
                
                if reward < min_reward or percentile < percentile_threshold:
                    continue
                
                # Build unique aug_id
                idx_str = str(aspect_index) if aspect_index is not None else "ADD"
                aug_id = f"iter{iteration}_{aspect_name}_{idx_str}_{action_type}_{idx}"
                
                if aug_id in existing_aug_ids:
                    continue
                
                entry = {
                    "aug_id": aug_id,
                    "source_iteration": iteration,
                    "plan": {
                        "failure_analysis": failure_analysis,
                        "strategy": strategy,
                        "action_type": action_type,
                        "confidence": confidence
                    },
                    "identity": {
                        "aspect_name": aspect_name,
                        "aspect_index": aspect_index,
                        "aspect_type": aspect_type,
                        "action_type": action_type,
                        "original_value": original_value
                    },
                    "augmented_value": result["augmented_value"],
                    "rewards": {
                        "isolated_reward": result["reward"],
                        "best_combined_reward": result.get("best_combined", result["reward"]),
                        "marginal_contribution": result.get("marginal", 0.0),
                        "appears_in_top_k": result.get("appears_in_top_k", 0),
                        "rank_within_aspect": result.get("rank"),
                        "percentile_within_aspect": percentile
                    }
                }
                
                tracker["augmentations"].append(entry)
                existing_aug_ids.add(aug_id)
                new_count += 1
                
                print(f"  [TRACKER] Added: [{aspect_name}][{idx_str}][{action_type}] "
                      f"reward={reward:+.4f}, percentile={percentile:.1f}%")
        
        # Sort by isolated_reward descending
        tracker["augmentations"].sort(
            key=lambda x: x["rewards"]["isolated_reward"],
            reverse=True
        )
        
        tracker["last_updated_iter"] = iteration
        tracker["total_top_augmentations"] = len(tracker["augmentations"])
        
        # Save
        os.makedirs(os.path.dirname(tracker_path), exist_ok=True)
        with open(tracker_path, 'w') as f:
            json.dump(tracker, f, indent=2)
        
        print(f"\n  [TRACKER] Saved: {tracker_path}")
        print(f"  [TRACKER] This iteration: +{new_count} new | Total: {tracker['total_top_augmentations']} augmentations")
    
    def _estimate_candidate_space_with_history(
        self,
        retrial_chain: dict,
        historical_augs: Optional[Dict[Tuple[str, Optional[int], str, str], List[str]]] = None
    ) -> int:
        """Estimate total number of candidates (supports string aspects)."""
        
        feature_space = {}
        
        for aspect in retrial_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
            aspect_type = aspect.get("aspect_type", "list")
            action_type = aspect["analysis"]["action_type"]
            orig_val = aspect.get("original_value", "N/A")
            aug_vals = aspect["augment"]["augment_val_li"]
            
            if action_type == "DELETE":
                value_space = {"", orig_val}
            elif action_type == "MODIFY":
                value_space = {orig_val} | set(aug_vals)
            elif action_type == "ADD":
                value_space = {"SKIP"} | set(aug_vals)
            else:
                value_space = {orig_val}
            
            key = (aspect_name, aspect_index, action_type, aspect_type)
            feature_space[key] = value_space
        
        if historical_augs:
            for key, hist_aug_vals in historical_augs.items():
                if key in feature_space:
                    feature_space[key].update(hist_aug_vals)
                else:
                    aspect_name, aspect_index, action_type, aspect_type = key
                    if action_type == "ADD":
                        feature_space[key] = {"SKIP"} | set(hist_aug_vals)
                    else:
                        feature_space[key] = set(hist_aug_vals)
        
        total = 1
        for key, value_space in feature_space.items():
            total *= len(value_space)
        
        return total
    
    # ========================================================================
    # TRIAL RECONSTRUCTION (supports string aspects + historical augs)
    # ========================================================================
    
    def _trial_df_full_factorial_reconstruction(
        self,
        retrial_chain: dict,
        save_path: str,
        historical_augs: Optional[Dict[Tuple[str, Optional[int], str, str], List[str]]] = None
    ) -> pd.DataFrame:
        """Generate full factorial combinations (supports string aspects)."""
        
        nct_id = retrial_chain["trial_data"]["nct_id"]
        print(f"  Processing trial: {nct_id}")
        
        df = pd.read_csv(trial_test_df_path)
        base_row = df[df["nctid"] == nct_id].iloc[0].copy()
        base_incl = eval(base_row["eligibility/incl_text/without_age"])
        base_excl = eval(base_row["eligibility/excl_text/without_age"])
        
        # Preserve non-modifiable columns (including SMILES/ICD even if empty)
        preserved_columns = {}
        for col in df.columns:
            if col not in ['eligibility/incl_text/without_age', 
                        'eligibility/excl_text/without_age',
                        'dosage',
                        'primary_outcome']:
                preserved_columns[col] = base_row[col]
        
        print(f"  [✓] Preserved {len(preserved_columns)} non-modifiable columns (including smiless, icdcode)")
        
        # Check SMILES/ICD status
        if 'smiless' in preserved_columns:
            smiles_val = preserved_columns['smiless']
            if pd.notna(smiles_val) and smiles_val != '' and smiles_val != 'Not specified':
                print(f"  [✓] SMILES data present: {str(smiles_val)[:50]}...")
            else:
                print(f"  [INFO] SMILES is missing/empty (will be zero-padded during encoding)")
        
        if 'icdcode' in preserved_columns:
            icd_val = preserved_columns['icdcode']
            if pd.notna(icd_val) and icd_val != '' and icd_val != 'Not specified':
                print(f"  [✓] ICD data present: {str(icd_val)[:50]}...")
            else:
                print(f"  [INFO] ICD is missing/empty (will be zero-padded during encoding)")
        
        feature_space = {}
        
        for aspect in retrial_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
            aspect_type = aspect.get("aspect_type", "list")
            action_type = aspect["analysis"]["action_type"]
            orig_val = aspect.get("original_value", "N/A")
            aug_vals = aspect["augment"]["augment_val_li"]
            
            if action_type == "DELETE":
                value_space = {"", orig_val}
            elif action_type == "MODIFY":
                value_space = {orig_val} | set(aug_vals)
            elif action_type == "ADD":
                value_space = {"SKIP"} | set(aug_vals)
            else:
                value_space = {orig_val}
            
            key = (aspect_name, aspect_index, action_type, aspect_type)
            feature_space[key] = value_space
            
            idx_str = str(aspect_index) if aspect_index is not None else "ADD/SCALAR"
            print(f"  [Current] {aspect_name}[{idx_str}][{action_type}] (type={aspect_type}) → {len(value_space)} values")
        
        if historical_augs:
            print(f"  [HISTORY] Merging historical augmentations...")
            for key, hist_aug_vals in historical_augs.items():
                if key in feature_space:
                    before_size = len(feature_space[key])
                    feature_space[key].update(hist_aug_vals)
                    after_size = len(feature_space[key])
                    
                    aspect_name, aspect_index, action_type, aspect_type = key
                    idx_str = str(aspect_index) if aspect_index is not None else "ADD/SCALAR"
                    print(f"  [History+Merge] {aspect_name}[{idx_str}][{action_type}] → {before_size} + {len(hist_aug_vals)} = {after_size}")
                else:
                    aspect_name, aspect_index, action_type, aspect_type = key
                    
                    # Get original value for this aspect
                    if aspect_type == 'list':
                        if action_type == "ADD":
                            feature_space[key] = {"SKIP"} | set(hist_aug_vals)
                        else:
                            if aspect_name == "eligibility/inclusion_criteria":
                                if aspect_index < len(base_incl):
                                    orig_val = base_incl[aspect_index]
                                    feature_space[key] = {orig_val} | set(hist_aug_vals)
                            elif aspect_name == "eligibility/exclusion_criteria":
                                if aspect_index < len(base_excl):
                                    orig_val = base_excl[aspect_index]
                                    feature_space[key] = {orig_val} | set(hist_aug_vals)
                    else:  # string
                        # FIXED: Map aspect_name to CSV column name
                        csv_column = STRING_ASPECT_COLUMN_MAPPING.get(aspect_name, aspect_name)
                        orig_val = base_row[csv_column]
                        feature_space[key] = {orig_val} | set(hist_aug_vals)
                    
                    idx_str = str(aspect_index) if aspect_index is not None else "SCALAR"
                    print(f"  [History+New] {aspect_name}[{idx_str}][{action_type}] → {len(feature_space[key])}")
        
        all_factors = []
        for key, value_space in feature_space.items():
            aspect_name, aspect_index, action_type, aspect_type = key
            vals = list(value_space)
            all_factors.append((aspect_name, aspect_index, action_type, aspect_type, vals))
        
        combo_lists = [f[4] for f in all_factors]
        all_combinations = list(itertools.product(*combo_lists))
        print(f"  Total combinations: {len(all_combinations):,}")
        
        augmented_rows = []
        for combo in all_combinations:
            # Start with preserved columns (includes SMILES/ICD even if NaN)
            new_row = preserved_columns.copy()
            
            incl_mod = copy.deepcopy(base_incl)
            excl_mod = copy.deepcopy(base_excl)
            
            delete_ops = []
            
            for (aspect_name, aspect_index, action_type, aspect_type, vals), chosen_val in zip(all_factors, combo):
                if aspect_type == 'list':
                    # LIST ASPECTS (eligibility criteria)
                    if action_type == "DELETE":
                        if chosen_val == "":
                            delete_ops.append((aspect_name, aspect_index))
                    
                    elif action_type == "MODIFY":
                        if "inclusion" in aspect_name:
                            incl_mod[aspect_index] = chosen_val
                        else:
                            excl_mod[aspect_index] = chosen_val
                    
                    elif action_type == "ADD":
                        if chosen_val != "SKIP":
                            if "inclusion" in aspect_name:
                                incl_mod.append(chosen_val)
                            else:
                                excl_mod.append(chosen_val)
                
                else:  # string
                    # STRING ASPECTS (dosage, target_primary_outcome)
                    if action_type == "MODIFY":
                        # FIXED: Map aspect_name to CSV column name
                        csv_column = STRING_ASPECT_COLUMN_MAPPING.get(aspect_name, aspect_name)
                        new_row[csv_column] = chosen_val
            
            # Apply deletes (LIST only)
            delete_ops.sort(key=lambda x: x[1], reverse=True)
            for aspect_name, aspect_index in delete_ops:
                if "inclusion" in aspect_name:
                    del incl_mod[aspect_index]
                else:
                    del excl_mod[aspect_index]
            
            new_row["eligibility/incl_text/without_age"] = incl_mod
            new_row["eligibility/excl_text/without_age"] = excl_mod
            augmented_rows.append(new_row)
        
        augmented_df = pd.DataFrame(augmented_rows)
        candidate_df = pd.concat([df[df["nctid"] == nct_id], augmented_df], ignore_index=True)
        
        def row_key(row):
            incl = str(row["eligibility/incl_text/without_age"])
            excl = str(row["eligibility/excl_text/without_age"])
            dosage = str(row.get("dosage", ""))
            outcome = str(row.get("primary_outcome", ""))
            return incl + "|" + excl + "|" + dosage + "|" + outcome
        
        candidate_df['_key'] = candidate_df.apply(row_key, axis=1)
        candidate_df = candidate_df.drop_duplicates(subset=['_key'], keep='first')
        candidate_df = candidate_df.drop(columns=['_key'])
        
        candidate_df.to_csv(save_path, index=False)
        print(f"  Saved {len(candidate_df)} unique trials → {save_path}")
        
        return candidate_df

    def _trial_df_beam_search_reconstruction(
        self,
        retrial_chain: dict,
        save_path: str,
        historical_augs: Optional[Dict[Tuple[str, Optional[int], str, str], List[str]]] = None
    ) -> pd.DataFrame:
        """Generate candidates using beam search (supports string aspects)."""
        
        nct_id = retrial_chain["trial_data"]["nct_id"]
        print(f"  Processing trial (BEAM SEARCH): {nct_id}")
        
        df = pd.read_csv(trial_test_df_path)
        base_row = df[df["nctid"] == nct_id].iloc[0].copy()
        base_incl = eval(base_row["eligibility/incl_text/without_age"])
        base_excl = eval(base_row["eligibility/excl_text/without_age"])
        
        # Preserve non-modifiable columns (including SMILES/ICD even if empty)
        preserved_columns = {}
        for col in df.columns:
            if col not in ['eligibility/incl_text/without_age', 
                        'eligibility/excl_text/without_age',
                        'dosage',
                        'primary_outcome']:
                preserved_columns[col] = base_row[col]
        
        print(f"  [✓] Preserved {len(preserved_columns)} non-modifiable columns")
        
        all_modifications = []
        
        for aspect in retrial_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
            aspect_type = aspect.get("aspect_type", "list")
            action_type = aspect["analysis"]["action_type"]
            orig_val = aspect.get("original_value", "N/A")
            aug_vals = aspect["augment"]["augment_val_li"]
            
            for aug_val in aug_vals:
                all_modifications.append((aspect_name, aspect_index, action_type, aspect_type, orig_val, aug_val))
        
        if historical_augs:
            print(f"  [HISTORY] Adding historical modifications...")
            for key, hist_aug_vals in historical_augs.items():
                aspect_name, aspect_index, action_type, aspect_type = key
                
                # Get original value
                if aspect_type == 'list':
                    if action_type != "ADD":
                        if aspect_name == "eligibility/inclusion_criteria":
                            if aspect_index >= len(base_incl):
                                continue
                            orig_val = base_incl[aspect_index]
                        elif aspect_name == "eligibility/exclusion_criteria":
                            if aspect_index >= len(base_excl):
                                continue
                            orig_val = base_excl[aspect_index]
                    else:
                        orig_val = "N/A"
                else:  # string
                    # FIXED: Map aspect_name to CSV column name
                    csv_column = STRING_ASPECT_COLUMN_MAPPING.get(aspect_name, aspect_name)
                    orig_val = base_row[csv_column]
                
                for hist_aug_val in hist_aug_vals:
                    if not any(m[0] == aspect_name and m[1] == aspect_index and 
                            m[2] == action_type and m[5] == hist_aug_val 
                            for m in all_modifications):
                        all_modifications.append((aspect_name, aspect_index, action_type, aspect_type, orig_val, hist_aug_val))
        
        print(f"  Total possible modifications: {len(all_modifications)}")
        
        # BUGFIX (mirror efficacy Exploration_Agent.py:828-861): all_candidates
        # must be a homogeneous list of pandas Series. Seeding the beam with
        # preserved_columns.copy() (dict) and then appending base_row.copy()
        # (Series) made pd.DataFrame(all_candidates) crash with
        # "AttributeError: 'dict' object has no attribute 'dtype'" whenever
        # BEAM SEARCH actually triggered (wo_mem never tripped it; the
        # pool-on path did).
        beam = [({}, base_incl.copy(), base_excl.copy(), base_row.copy())]
        all_candidates = [base_row.copy()]
        
        for depth in range(min(len(all_modifications), self.beam_width)):
            candidates = []
            
            for modifications_dict, current_incl, current_excl, current_row in beam:
                for aspect_name, aspect_index, action_type, aspect_type, orig_val, aug_val in all_modifications:
                    mod_key = (aspect_name, aspect_index, action_type, aspect_type)
                    if mod_key in modifications_dict:
                        continue
                    
                    # Start with current row (includes preserved SMILES/ICD)
                    new_row = current_row.copy()
                    new_incl = current_incl.copy()
                    new_excl = current_excl.copy()
                    new_mods = modifications_dict.copy()
                    
                    if aspect_type == 'list':
                        # LIST ASPECTS
                        if action_type == "DELETE":
                            if aug_val == "":
                                if aspect_name == "eligibility/inclusion_criteria":
                                    if aspect_index < len(new_incl):
                                        del new_incl[aspect_index]
                                else:
                                    if aspect_index < len(new_excl):
                                        del new_excl[aspect_index]
                        
                        elif action_type == "MODIFY":
                            if aspect_name == "eligibility/inclusion_criteria":
                                if aspect_index < len(new_incl):
                                    new_incl[aspect_index] = aug_val
                            else:
                                if aspect_index < len(new_excl):
                                    new_excl[aspect_index] = aug_val
                        
                        elif action_type == "ADD":
                            if aug_val != "SKIP":
                                if aspect_name == "eligibility/inclusion_criteria":
                                    new_incl.append(aug_val)
                                else:
                                    new_excl.append(aug_val)
                    
                    else:  # string
                        # STRING ASPECTS (dosage, target_primary_outcome)
                        if action_type == "MODIFY":
                            # FIXED: Map aspect_name to CSV column name
                            csv_column = STRING_ASPECT_COLUMN_MAPPING.get(aspect_name, aspect_name)
                            new_row[csv_column] = aug_val
                    
                    new_mods[mod_key] = aug_val
                    
                    new_row["eligibility/incl_text/without_age"] = new_incl
                    new_row["eligibility/excl_text/without_age"] = new_excl
                    
                    candidates.append((new_mods, new_incl, new_excl, new_row))
            
            if not candidates:
                break
            
            temp_df = pd.DataFrame([c[3] for c in candidates])
            temp_csv_path = save_path.replace(".csv", f"_temp_beam_{depth}.csv")
            temp_encode_path = os.path.dirname(save_path)
            
            temp_df.to_csv(temp_csv_path, index=False)
            
            # Clear temp cache
            import shutil
            temp_cache_dir = os.path.join(temp_encode_path, "encoding_cache")
            if os.path.exists(temp_cache_dir):
                shutil.rmtree(temp_cache_dir)
            
            encode_csv(
                csv_path=temp_csv_path,
                encode_path=temp_encode_path,
                encode_modules=None,
                use_trialbench_style=True,
                batch_size=32,
                encode_protocols=True,
                encode_admet=True,
                encode_icd=True,
                encode_dosage=True,
                smiles_column='smiless',
                icd_column='icdcode',
                dosage_column='dosage',
                verbose=False
            )
            
            safety_config = FeatureConfig(
                use_intervention=True,
                use_condition=True,
                use_criteria=False,
                use_text_features=True,
                use_protocol_inclusion=True,
                use_protocol_exclusion=True,
                use_tabular=True,
                use_admet=True,
                use_icd=True,
                use_dosage=True
            )
            
            temp_encode_file = temp_csv_path.replace(".csv", ".pt")
            temp_X, temp_y = test_loader(temp_encode_file, safety_config)
            _, y_pred = test_gbdt(temp_X, temp_y, model_dir)
            
            top_k_indices = np.argsort(y_pred)[-self.beam_width:][::-1]
            
            beam = [(candidates[i][0], candidates[i][1], candidates[i][2], candidates[i][3]) for i in top_k_indices]
            all_candidates.extend([candidates[i][3] for i in top_k_indices])
            
            print(f"  Beam depth {depth+1}: {len(candidates)} candidates → kept top {len(beam)}")
        
        print(f"  Adding single-modification candidates...")
        for aspect_name, aspect_index, action_type, aspect_type, orig_val, aug_val in all_modifications:
            # BUGFIX: use base_row (Series) to match beam seed, see comment above.
            new_row = base_row.copy()
            new_incl = base_incl.copy()
            new_excl = base_excl.copy()
            
            if aspect_type == 'list':
                if action_type == "DELETE":
                    if aug_val == "":
                        if aspect_name == "eligibility/inclusion_criteria":
                            if aspect_index < len(new_incl):
                                del new_incl[aspect_index]
                        else:
                            if aspect_index < len(new_excl):
                                del new_excl[aspect_index]
                
                elif action_type == "MODIFY":
                    if aspect_name == "eligibility/inclusion_criteria":
                        if aspect_index < len(new_incl):
                            new_incl[aspect_index] = aug_val
                    else:
                        if aspect_index < len(new_excl):
                            new_excl[aspect_index] = aug_val
                
                elif action_type == "ADD":
                    if aug_val != "SKIP":
                        if aspect_name == "eligibility/inclusion_criteria":
                            new_incl.append(aug_val)
                        else:
                            new_excl.append(aug_val)
            
            else:  # string
                if action_type == "MODIFY":
                    # FIXED: Map aspect_name to CSV column name
                    csv_column = STRING_ASPECT_COLUMN_MAPPING.get(aspect_name, aspect_name)
                    new_row[csv_column] = aug_val
            
            new_row["eligibility/incl_text/without_age"] = new_incl
            new_row["eligibility/excl_text/without_age"] = new_excl
            all_candidates.append(new_row)
        
        augmented_df = pd.DataFrame(all_candidates)
        
        def row_key(row):
            incl = str(row["eligibility/incl_text/without_age"])
            excl = str(row["eligibility/excl_text/without_age"])
            dosage = str(row.get("dosage", ""))
            outcome = str(row.get("primary_outcome", ""))
            return incl + "|" + excl + "|" + dosage + "|" + outcome
        
        augmented_df['_key'] = augmented_df.apply(row_key, axis=1)
        augmented_df = augmented_df.drop_duplicates(subset=['_key'], keep='first')
        augmented_df = augmented_df.drop(columns=['_key'])
        
        original_df = df[df["nctid"] == nct_id]
        candidate_df = pd.concat([original_df, augmented_df], ignore_index=True)
        
        candidate_df['_key'] = candidate_df.apply(row_key, axis=1)
        candidate_df = candidate_df.drop_duplicates(subset=['_key'], keep='first')
        candidate_df = candidate_df.drop(columns=['_key'])
        
        candidate_df.to_csv(save_path, index=False)
        print(f"  Saved {len(candidate_df)} trials → {save_path}")
        
        return candidate_df
    
    # ========================================================================
    # NOVELTY 2, 3, 4: COMPREHENSIVE DISTILLATION
    # ========================================================================
    
    def _distill_iteration_rules(
        self,
        rewarded_json_path: str,
        output_dir: str,
        iteration: int
    ):
        """
        Distill rules for next iteration with ALL novelties:
        - Aspect coverage tracking (explored vs banned)
        - String aspect examples (dosage, target_primary_outcome)
        - Action-level avg_reward injection
        
        Makes 2 LLM calls:
        1. Analysis rules (aspect-name + action-level patterns + coverage) - XML
        2. Augment rules (concrete examples with grades including strings) - XML
        """
        
        with open(rewarded_json_path, 'r') as f:
            rewarded_chain = json.load(f)
        
        nct_id = rewarded_chain["trial_data"]["nct_id"]
        condition = rewarded_chain["trial_data"].get("condition", "N/A")
        
        # ====================================================================
        # BUILD SUMMARIES
        # ====================================================================
        
        by_aspect_name = defaultdict(lambda: {"indices": [], "rewards": [], "actions": []})
        by_action_type = defaultdict(lambda: {"rewards": [], "count": 0})
        
        # NOVELTY 2: Collect aspect coverage data
        explored_aspects = []
        banned_aspects = []
        
        # NOVELTY 3: Collect concrete examples (including string aspects)
        concrete_examples = []

        # All aspects SELECTED this iter (outcome-independent), used by
        # pool-mode rotation next iter. Only populated when
        # write_cumulative_selected is True. wo_mem: stays None, never
        # written -- analysis_rules.json schema unchanged.
        iter_selected = [] if self.write_cumulative_selected else None

        for aspect in rewarded_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
            aspect_type = aspect.get("aspect_type", "list")
            action_type = aspect["analysis"]["action_type"]
            original_value = aspect.get("original_value", "N/A")
            reward_results = aspect["augment"]["reward_results"]

            if iter_selected is not None:
                iter_selected.append({
                    "aspect_name": aspect_name,
                    "aspect_index": aspect_index,
                    "action_type": action_type,
                })

            valid_rewards = [r["reward"] for r in reward_results if r["valid"]]
            if valid_rewards:
                by_aspect_name[aspect_name]["indices"].append(aspect_index)
                by_aspect_name[aspect_name]["rewards"].extend(valid_rewards)
                by_aspect_name[aspect_name]["actions"].append(action_type)
                
                by_action_type[action_type]["rewards"].extend(valid_rewards)
                by_action_type[action_type]["count"] += 1
            
            # ================================================================
            # NOVELTY 2: ASPECT COVERAGE TRACKING
            # ================================================================
            
            # Check if aspect is explored (has EXCELLENT/GOOD/MODERATE)
            has_positive_or_moderate = any(
                r["valid"] and r["reward"] > -0.005  # MODERATE threshold
                for r in reward_results
            )
            
            if has_positive_or_moderate:
                # Count by grade
                num_excellent = sum(1 for r in reward_results if r["valid"] and r["reward"] > 0.02)
                num_good = sum(1 for r in reward_results if r["valid"] and 0.01 < r["reward"] <= 0.02)
                num_moderate = sum(1 for r in reward_results if r["valid"] and -0.005 < r["reward"] <= 0.01)
                
                best_reward = max(r["reward"] for r in reward_results if r["valid"])
                
                explored_aspects.append({
                    "aspect_name": aspect_name,
                    "aspect_index": aspect_index,
                    "action_type": action_type,
                    "best_reward": best_reward,
                    "num_excellent": num_excellent,
                    "num_good": num_good,
                    "num_moderate": num_moderate
                })
            
            # Check if aspect is banned (ALL augmentations BAD/BANNED)
            all_bad_or_banned = all(
                (not r["valid"]) or (r["valid"] and r["reward"] < -0.005)
                for r in reward_results
            ) and len(reward_results) > 0
            
            if all_bad_or_banned:
                banned_aspects.append({
                    "aspect_name": aspect_name,
                    "aspect_index": aspect_index,
                    "action_type": action_type,
                    "num_failed": len(reward_results)
                })
            
            # ================================================================
            # NOVELTY 3: COLLECT CONCRETE EXAMPLES (STRING ASPECT SUPPORT)
            # ================================================================
            
            # Collect examples for MODIFY/DELETE (including strings)
            if action_type in ["MODIFY", "DELETE"]:
                # LIST ASPECTS: Only if aspect_index is not None
                if aspect_type == "list" and aspect_index is not None:
                    # Get top 2 and bottom 1 for this index
                    valid_results = [r for r in reward_results if r["valid"]]
                    valid_results.sort(key=lambda x: x["reward"], reverse=True)
                    
                    top_augs = valid_results[:2]  # Top 2
                    bottom_augs = valid_results[-1:] if len(valid_results) > 2 else []  # Bottom 1
                    
                    pruned_results = [r for r in reward_results if not r["valid"]]
                    
                    concrete_examples.append({
                        "aspect_name": aspect_name,
                        "aspect_index": aspect_index,
                        "aspect_type": aspect_type,
                        "action_type": action_type,
                        "original_value": original_value,
                        "top_augs": top_augs,
                        "bottom_augs": bottom_augs,
                        "pruned_augs": pruned_results[:2]  # Top 2 pruned
                    })
                
                # STRING ASPECTS: Always collect (aspect_index will be None)
                elif aspect_type == "string":
                    valid_results = [r for r in reward_results if r["valid"]]
                    valid_results.sort(key=lambda x: x["reward"], reverse=True)
                    
                    top_augs = valid_results[:2]
                    bottom_augs = valid_results[-1:] if len(valid_results) > 2 else []
                    
                    pruned_results = [r for r in reward_results if not r["valid"]]
                    
                    concrete_examples.append({
                        "aspect_name": aspect_name,
                        "aspect_index": None,  # String aspects have no index
                        "aspect_type": "string",
                        "action_type": action_type,
                        "original_value": original_value[:100],  # Truncate
                        "top_augs": top_augs,
                        "bottom_augs": bottom_augs,
                        "pruned_augs": pruned_results[:2]
                    })
        
        # ====================================================================
        # LLM CALL 1: ANALYSIS RULES (with aspect coverage + action avg_reward)
        # ====================================================================
        
        print("  [LLM Call 1/2] Distilling analysis rules...")
        
        aspect_summary_text = []
        for aspect_name, data in by_aspect_name.items():
            avg_reward = np.mean(data["rewards"])
            best_reward = max(data["rewards"])
            num_positive = sum(1 for r in data["rewards"] if r > 0)
            num_negative = sum(1 for r in data["rewards"] if r < 0)
            action_counts = {a: data["actions"].count(a) for a in set(data["actions"])}
            
            aspect_summary_text.append(
                f"{aspect_name}: {len(data['indices'])} indices, "
                f"actions={action_counts}, "
                f"best={best_reward:+.4f}, avg={avg_reward:+.4f}, "
                f"+{num_positive}/-{num_negative}"
            )
        
        action_summary_text = []
        for action_type, data in by_action_type.items():
            avg_reward = np.mean(data["rewards"])
            num_positive = sum(1 for r in data["rewards"] if r > 0)
            num_negative = sum(1 for r in data["rewards"] if r < 0)
            
            action_summary_text.append(
                f"{action_type}: {data['count']} aspects, "
                f"avg={avg_reward:+.4f}, "
                f"+{num_positive}/-{num_negative}"
            )
        
        # ================================================================
        # NOVELTY 4: COMPUTE avg_reward PER ACTION TYPE
        # ================================================================
        
        def _avg_for_action(action: str) -> float:
            data = by_action_type.get(action)
            if not data or not data["rewards"]:
                return 0.0
            return float(np.mean(data["rewards"]))
        
        avg_delete = _avg_for_action("DELETE")
        avg_modify = _avg_for_action("MODIFY")
        avg_add = _avg_for_action("ADD")

        analysis_prompt = f"""Extract patterns for criterion selection (SAFETY TASK).

TRIAL: {nct_id} | {condition}
Improvement: {rewarded_chain['trial_reward_summary']['improvement']:+.4f}

ASPECT SUMMARIES:
{chr(10).join(aspect_summary_text)}

ACTION-LEVEL PATTERNS:
{chr(10).join(action_summary_text)}

TASK: Generate:
1. For each aspect_name (including dosage, target_primary_outcome):
- pattern: Why modifications worked/failed (1 sentence)
- recommendation: What actions to prioritize (1 sentence)

2. Action-level insights:
- DELETE: When it worked best, recommendation
- MODIFY: When it worked best, recommendation  
- ADD: When it worked best, recommendation

OUTPUT FORMAT REQUIREMENTS:
- Return ONLY valid XML
- No markdown code blocks, no explanations, no text before or after
- Start with <analysis_rules> and end with </analysis_rules>
- Escape special XML characters (&lt; &gt; &amp; &quot; &apos;)

XML OUTPUT:
<analysis_rules>
<aspect name="eligibility/inclusion_criteria">
    <pattern>Why modifications worked/failed (1 sentence)</pattern>
    <recommendation>Prioritize DELETE/MODIFY/ADD (1 sentence)</recommendation>
</aspect>
<aspect name="eligibility/exclusion_criteria">
    <pattern>Why modifications worked/failed (1 sentence)</pattern>
    <recommendation>Prioritize DELETE/MODIFY/ADD (1 sentence)</recommendation>
</aspect>
<aspect name="dosage">
    <pattern>Why dose modifications worked/failed (1 sentence)</pattern>
    <recommendation>Dose adjustment strategy (1 sentence)</recommendation>
</aspect>
<aspect name="target_primary_outcome">
    <pattern>Why outcome modifications worked/failed (1 sentence)</pattern>
    <recommendation>Outcome modification strategy (1 sentence)</recommendation>
</aspect>
<action_patterns>
    <action type="DELETE" avg_reward="{avg_delete}">
    <worked_best_for>What criteria/situations (1 sentence)</worked_best_for>
    <recommendation>When to use DELETE (1 sentence)</recommendation>
    </action>
    <action type="MODIFY" avg_reward="{avg_modify}">
    <worked_best_for>What criteria/situations (1 sentence)</worked_best_for>
    <recommendation>When to use MODIFY (1 sentence)</recommendation>
    </action>
    <action type="ADD" avg_reward="{avg_add}">
    <worked_best_for>What criteria/situations (1 sentence)</worked_best_for>
    <recommendation>When to use ADD (1 sentence)</recommendation>
    </action>
</action_patterns>
<global_insight>Overall pattern across all aspects (1-2 sentences)</global_insight>
</analysis_rules>"""

        analysis_response = self.llm.chat(analysis_prompt)
        
        # Parse XML
        try:
            xml_str = analysis_response.strip()
            
            if "```" in xml_str:
                parts = xml_str.split("```")
                for part in parts:
                    part = part.strip()
                    if part.startswith("xml"):
                        part = part[3:].strip()
                    if part.startswith("<analysis_rules>"):
                        xml_str = part
                        break
            
            if "<analysis_rules>" in xml_str:
                start_idx = xml_str.index("<analysis_rules>")
                end_idx = xml_str.rindex("</analysis_rules>") + len("</analysis_rules>")
                xml_str = xml_str[start_idx:end_idx]
            
            root = ET.fromstring(xml_str)
            
            analysis_rules = {
                "iteration": iteration,
                "nct_id": nct_id,
            }
            
            for aspect_elem in root.findall("aspect"):
                aspect_name = (aspect_elem.get("name") or "").strip()
                if not aspect_name:
                    continue
                
                pattern_elem = aspect_elem.find("pattern")
                recommendation_elem = aspect_elem.find("recommendation")
                
                pattern_text = ""
                if pattern_elem is not None and pattern_elem.text:
                    pattern_text = pattern_elem.text.strip()
                
                recommendation_text = ""
                if recommendation_elem is not None and recommendation_elem.text:
                    recommendation_text = recommendation_elem.text.strip()
                
                analysis_rules[aspect_name] = {
                    "pattern": pattern_text,
                    "recommendation": recommendation_text,
                }
            
            # Action-level patterns
            action_patterns_elem = root.find("action_patterns")
            if action_patterns_elem is not None:
                action_patterns = {}
                
                for action_elem in action_patterns_elem.findall("action"):
                    action_type = (action_elem.get("type") or "").strip()
                    if not action_type:
                        continue
                    
                    # avg_reward attribute
                    avg_reward_str = (action_elem.get("avg_reward") or "0.0").strip()
                    try:
                        avg_reward = float(avg_reward_str)
                    except ValueError:
                        avg_reward = 0.0
                    
                    worked_best_elem = action_elem.find("worked_best_for")
                    recommendation_elem = action_elem.find("recommendation")
                    
                    worked_best_text = ""
                    if worked_best_elem is not None and worked_best_elem.text:
                        worked_best_text = worked_best_elem.text.strip()
                    
                    recommendation_text = ""
                    if recommendation_elem is not None and recommendation_elem.text:
                        recommendation_text = recommendation_elem.text.strip()
                    
                    action_patterns[action_type] = {
                        "avg_reward": avg_reward,
                        "worked_best_for": worked_best_text,
                        "recommendation": recommendation_text,
                    }
                
                analysis_rules["action_patterns"] = action_patterns
            
            # Global insight
            global_insight_elem = root.find("global_insight")
            if global_insight_elem is not None and global_insight_elem.text:
                analysis_rules["global_insight"] = global_insight_elem.text.strip()
            else:
                analysis_rules["global_insight"] = ""
            
            # ============================================================
            # NOVELTY 2: ADD ASPECT COVERAGE
            # ============================================================
            
            analysis_rules["aspect_coverage"] = {
                "explored_aspects": explored_aspects,
                "banned_aspects": banned_aspects
            }
        
        except Exception as e:
            print(f"  [WARNING] Failed to parse analysis rules: {e}")
            analysis_rules = {
                "iteration": iteration,
                "nct_id": nct_id,
                "error": f"Parse failed: {str(e)}",
                "raw_response": analysis_response[:1000],
                "aspect_coverage": {
                    "explored_aspects": explored_aspects,
                    "banned_aspects": banned_aspects
                }
            }

        # --- Cumulative-selected tracking (pool mode only) ---
        # Ported from agents_efficacy/Exploration_Agent.py:1386-1417.
        # When write_cumulative_selected=True: read prior iter's
        # cumulative_selected from its analysis_rules.json, union with this
        # iter's iter_selected, and write the union under 'cumulative_selected'
        # so Analysis Agent rotation can consume it next iter.
        # wo_mem path: flag False, iter_selected None, block skipped entirely.
        if self.write_cumulative_selected and iter_selected is not None:
            cumulative_selected = []
            seen = set()
            try:
                # output_dir layout: {nct_id}/iter{N}/augmented/rewards
                iter_dir_this = os.path.dirname(os.path.dirname(output_dir))  # iter{N}
                parent_dir = os.path.dirname(iter_dir_this)                    # {nct_id}
                this_iter_name = os.path.basename(iter_dir_this)
                if this_iter_name.startswith("iter"):
                    cur_iter = int(this_iter_name[4:])
                    if cur_iter > 1:
                        prior_rules_path = os.path.join(
                            parent_dir, f"iter{cur_iter-1}", "augmented", "rewards",
                            "analysis_rules.json",
                        )
                        if os.path.exists(prior_rules_path):
                            with open(prior_rules_path, 'r') as pf:
                                prior_rules = json.load(pf)
                            for ex in (prior_rules.get("cumulative_selected") or []):
                                k = (ex["aspect_name"], ex.get("aspect_index"))
                                if k not in seen:
                                    seen.add(k)
                                    cumulative_selected.append(ex)
            except Exception as _e:
                print(f"  [ROTATION-TRACK] Could not read prior cumulative_selected: {_e}")
            for ex in iter_selected:
                k = (ex["aspect_name"], ex.get("aspect_index"))
                if k not in seen:
                    seen.add(k)
                    cumulative_selected.append(ex)
            analysis_rules["cumulative_selected"] = cumulative_selected
            print(f"  [ROTATION-TRACK] cumulative_selected size = {len(cumulative_selected)}")

        analysis_rules_path = os.path.join(output_dir, "analysis_rules.json")
        with open(analysis_rules_path, 'w') as f:
            json.dump(analysis_rules, f, indent=2)
        
        print(f"  ✓ Analysis rules saved: {analysis_rules_path}")
        print(f"    - Explored aspects: {len(explored_aspects)}")
        print(f"    - Banned aspects: {len(banned_aspects)}")
        
        # ====================================================================
        # LLM CALL 2: AUGMENT RULES (with string aspect support)
        # ====================================================================
        
        print("  [LLM Call 2/2] Distilling augment rules (concrete examples)...")
        
        examples_xml = []
        
        for ex in concrete_examples:
            aspect_name = ex["aspect_name"]
            aspect_index = ex["aspect_index"]
            aspect_type = ex["aspect_type"]
            action_type = ex["action_type"]
            original = ex["original_value"][:100] + "..." if len(ex["original_value"]) > 100 else ex["original_value"]
            
            original = original.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            
            # ============================================================
            # NOVELTY 3: STRING ASPECT HANDLING (index="None")
            # ============================================================
            
            index_str = str(aspect_index) if aspect_index is not None else "None"
            
            examples_xml.append(f'<example aspect_name="{aspect_name}" index="{index_str}" action_type="{action_type}" aspect_type="{aspect_type}">')
            examples_xml.append(f'  <original>{original}</original>')
            
            for aug in ex["top_augs"]:
                reward = aug["reward"]
                aug_value = aug["augmented_value"]
                
                if reward > 0.02:
                    grade = "EXCELLENT"
                elif reward > 0.01:
                    grade = "GOOD"
                elif reward > -0.005:
                    grade = "MODERATE"
                else:
                    grade = "BAD"
                
                display_val = "[DELETE]" if (action_type == "DELETE" and aug_value == "") else aug_value[:80]
                display_val = display_val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                examples_xml.append(f'  <augmentation grade="{grade}" reward="{reward:+.4f}">{display_val}</augmentation>')
            
            for aug in ex["bottom_augs"]:
                reward = aug["reward"]
                aug_value = aug["augmented_value"]
                display_val = "[DELETE]" if (action_type == "DELETE" and aug_value == "") else aug_value[:80]
                display_val = display_val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                examples_xml.append(f'  <augmentation grade="BAD" reward="{reward:+.4f}">{display_val}</augmentation>')
            
            for aug in ex["pruned_augs"]:
                aug_value = aug["augmented_value"]
                display_val = "[DELETE]" if (action_type == "DELETE" and aug_value == "") else aug_value[:80]
                display_val = display_val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                examples_xml.append(f'  <augmentation grade="BANNED" reward="-1.0">{display_val}</augmentation>')
            
            examples_xml.append('</example>')
            examples_xml.append('')
        
        examples_section = "\n".join(examples_xml)
        
        augment_prompt = f"""Extract concrete augmentation examples from reward history (SAFETY TASK).

TRIAL: {nct_id}

CONCRETE EXAMPLES:
{examples_section}

TASK: For EACH [aspect_name][index][action_type], list all augmentations with their grades.

NOTE: For STRING aspects (dosage, target_primary_outcome), index="None" instead of a number.

Grades:
- EXCELLENT: reward > 0.02 (definitely reuse)
- GOOD: 0.01 < reward <= 0.02 (reuse)
- MODERATE: -0.005 < reward <= 0.01 (consider)
- BAD: reward < -0.005 (avoid)
- BANNED: failed validation (never use)

OUTPUT FORMAT REQUIREMENTS:
- Return ONLY valid XML
- No markdown code blocks, no explanations, no text before or after
- Start with <augment_rules> and end with </augment_rules>
- Escape special XML characters (&lt; &gt; &amp; &quot; &apos;)

XML OUTPUT:
<augment_rules>
<aspect_examples aspect_name="eligibility/inclusion_criteria" index="0" action_type="MODIFY">
    <augmentation grade="EXCELLENT">augmentation text</augmentation>
    <augmentation grade="GOOD">augmentation text</augmentation>
    <augmentation grade="BAD">augmentation text</augmentation>
    <augmentation grade="BANNED">augmentation text</augmentation>
</aspect_examples>

<aspect_examples aspect_name="dosage" index="None" action_type="MODIFY">
    <augmentation grade="EXCELLENT">40mg once daily with titration</augmentation>
</aspect_examples>

<aspect_examples aspect_name="target_primary_outcome" index="None" action_type="MODIFY">
    <augmentation grade="EXCELLENT">PK Cmax at 2 hours</augmentation>
</aspect_examples>
</augment_rules>

CRITICAL: Include examples for both LIST aspects (with numeric index) and STRING aspects (with index="None")."""
        
        augment_response = self.llm.chat(augment_prompt)
        
        # Parse XML
        try:
            xml_str = augment_response.strip()
            
            if "```" in xml_str:
                parts = xml_str.split("```")
                for part in parts:
                    part = part.strip()
                    if part.startswith("xml"):
                        part = part[3:].strip()
                    if part.startswith("<augment_rules>"):
                        xml_str = part
                        break
            
            if "<augment_rules>" in xml_str:
                start_idx = xml_str.index("<augment_rules>")
                end_idx = xml_str.rindex("</augment_rules>") + len("</augment_rules>")
                xml_str = xml_str[start_idx:end_idx]
            
            root = ET.fromstring(xml_str)
            
            augment_rules = {
                "iteration": iteration,
                "nct_id": nct_id,
                "seen_indices": {}
            }
            
            for aspect_examples_elem in root.findall("aspect_examples"):
                aspect_name = aspect_examples_elem.get("aspect_name")
                index_str = aspect_examples_elem.get("index")
                action_type = aspect_examples_elem.get("action_type")
                
                if not aspect_name or not index_str:
                    continue
                
                examples_by_grade = {
                    "EXCELLENT": [],
                    "GOOD": [],
                    "MODERATE": [],
                    "BAD": [],
                    "BANNED": []
                }
                
                for aug_elem in aspect_examples_elem.findall("augmentation"):
                    grade = aug_elem.get("grade")
                    aug_text = aug_elem.text.strip() if aug_elem.text else ""
                    
                    if grade in examples_by_grade:
                        examples_by_grade[grade].append(aug_text)
                
                if aspect_name not in augment_rules["seen_indices"]:
                    augment_rules["seen_indices"][aspect_name] = {}
                
                # Store with index_str (could be "None" for string aspects)
                augment_rules["seen_indices"][aspect_name][index_str] = {
                    "action_type": action_type,
                    "examples": examples_by_grade
                }
            
        except Exception as e:
            print(f"  [WARNING] Failed to parse augment rules: {e}")
            augment_rules = {
                "iteration": iteration, 
                "nct_id": nct_id, 
                "error": f"Parse failed: {str(e)}",
                "raw_response": augment_response[:1000]
            }
        
        augment_rules_path = os.path.join(output_dir, "augment_rules.json")
        with open(augment_rules_path, 'w') as f:
            json.dump(augment_rules, f, indent=2)
        
        print(f"  ✓ Augment rules saved: {augment_rules_path}")
        
        print(f"\n  Distillation Summary:")
        print(f"    LLM calls: 2")
        print(f"    Aspect names: {len(by_aspect_name)}")
        print(f"    Action types: {len(by_action_type)}")
        print(f"    Concrete examples: {len(concrete_examples)}")
        print(f"    Explored aspects: {len(explored_aspects)}")
        print(f"    Banned aspects: {len(banned_aspects)}")