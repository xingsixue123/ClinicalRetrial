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
from tools.reward_model.reward_calculator_enrollment import compare_chains_and_generate_reports
from utils.csv2encode import encode_csv
from agents_base.LLM_Agent import LLMAgent


# Temp file path
trial_test_df_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/split/enroll/all.csv")
# Hard-coded model path
model_dir = os.path.join(project_root, "tools/env_simulator/checkpoints/gbdt_enroll_model.txt")

class ExplorationAgent:
    """
    Exploration Agent with comprehensive feedback loop.
    
    Key features:
    - DELETE/MODIFY/ADD support
    - Historical augmentation reuse
    - Action-level pattern analysis
    - Comprehensive distillation for next iteration
    """
    
    def __init__(self, llm_agent: LLMAgent, max_candidates_threshold: int = 1000, beam_width: int = 8):
        self.llm = llm_agent
        self.agent_name = "ExplorationAgent"
        self.step_type = "exploration"
        self.max_candidates_threshold = max_candidates_threshold
        self.beam_width = beam_width
        # Set to True by the driver when global_pool is enabled. When True,
        # _distill_iteration_rules writes a `cumulative_selected` key into
        # analysis_rules.json so that Analysis Agent's next-iter rotation block
        # can read it. When False (wo_mem), NO change to the JSON schema.
        self.write_cumulative_selected = False
    
    def execute(
        self,
        pruned_chain_path: str,
        output_dir: str,
        iteration: int = 1,
        prev_rewarded_chain_path: Optional[str] = None  # Keep this for backward compatibility
    ) -> pd.DataFrame:
        """
        Execute exploration pipeline with comprehensive feedback.
        
        Args:
            pruned_chain_path: Path to pruned reasoning chain JSON
            output_dir: Directory to save augmented trials and rewards
            iteration: Current iteration number
            prev_rewarded_chain_path: Path to previous iteration's rewarded chain (DEPRECATED - auto-collected)
            
        Returns:
            ranked_df: DataFrame with ranked augmented trials
        """
        
        # Load pruned chain
        with open(pruned_chain_path, 'r') as f:
            pruned_chain = json.load(f)
        
        nct_id = pruned_chain["trial_data"]["nct_id"]
        
        print(f"\n{'='*80}")
        print(f"EXPLORATION AGENT: {nct_id} (Iteration {iteration})")
        print(f"{'='*80}")
        
        # Auto-collect ALL previous iteration rewarded chains
        prev_rewarded_chain_paths = []
        if iteration > 1:
            # Extract task_type and nct_id from pruned_chain_path
            # Path format: ./results/{task_type}/{nct_id}/iter{iteration}/...
            path_parts = pruned_chain_path.split(os.sep)
            
            # Find task_type and nct_id
            task_type = None
            nct_id_from_path = None
            for i, part in enumerate(path_parts):
                if part == "results" and i + 2 < len(path_parts):
                    task_type = path_parts[i + 1]
                    nct_id_from_path = path_parts[i + 2]
                    break
            
            if not task_type:
                # Fallback: try to infer from current directory
                task_type = "enrollment"  # default
            
            # Collect all previous iterations' rewarded chains
            for prev_iter in range(1, iteration):
                prev_rewarded_path = f'./results/{task_type}/{nct_id}/iter{prev_iter}/augmented/rewards/{nct_id}_reasoning_chain_rewarded.json'
                if os.path.exists(prev_rewarded_path):
                    prev_rewarded_chain_paths.append(prev_rewarded_path)
                else:
                    print(f"  [WARNING] Iteration {prev_iter} rewarded chain not found: {prev_rewarded_path}")
            
            if prev_rewarded_chain_paths:
                print(f"\n[HISTORY] Auto-collected {len(prev_rewarded_chain_paths)} previous iteration(s) for aggregation")
        
        # Load historical augmentations from ALL previous iterations
        historical_augs = None
        if prev_rewarded_chain_paths:
            historical_augs = self._extract_historical_augmentations_aggregated(
                prev_rewarded_chain_paths
            )
            total_historical = sum(len(v) for v in historical_augs.values())
            print(f"[HISTORY] Extracted {total_historical} historical augmentations across {len(prev_rewarded_chain_paths)} iteration(s)")
        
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
        
        # Step 3: Encode features
        print("\nStep 3: Encoding features...")
        encode_csv(csv_path=df_save_path, encode_path=output_dir)
        
        # Step 4: Test with GBDT model
        print("\nStep 4: Testing with GBDT model...")
        enroll_config = FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=False,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=False,
            use_icd=False,
            use_dosage=False
        )
        augmented_test_X, augmented_test_y = test_loader(encode_save_path, enroll_config)
        _, y_pred = test_gbdt(augmented_test_X, augmented_test_y, model_dir, verbose=False)
        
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
        
        # Step 6: Generate reward reports (with comprehensive metrics)
        print("\nStep 6: Generating reward reports...")
        rewards_dir = os.path.join(output_dir, "rewards")
        historical_report, rewarded_json_path = compare_chains_and_generate_reports(
            pruned_chain_path,
            ranked_df_save_path,
            rewards_dir
        )
        
        # Step 7: Distill rules for next iteration (with action-level analysis)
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
            task_type="enrollment"
        )
        
        print(f"\n{'='*80}")
        print(f"Exploration complete! Results saved to: {output_dir}")
        print(f"{'='*80}\n")
        
        return ranked_df
    

    def _extract_historical_augmentations_aggregated(
        self,
        rewarded_chain_paths: List[str],
        percentile_threshold: float = 75.0,
        min_reward: float = 0  # MODERATE threshold
    ) -> Dict[Tuple[str, Optional[int], str], List[str]]:
        """
        Extract top-performing augmentations from ALL previous iterations.
        
        Args:
            rewarded_chain_paths: List of paths to rewarded chains from iterations 1 to i-1
            percentile_threshold: Minimum percentile to extract (default: 75%)
            min_reward: Minimum reward threshold (default: -0.005 for MODERATE+)
            
        Returns:
            Dict mapping (aspect_name, aspect_index, action_type) -> list of augmentations
        """
        
        historical_augs = defaultdict(list)
        total_candidates = 0
        extracted_count = 0
        
        print(f"  [HISTORY] Processing {len(rewarded_chain_paths)} previous iteration(s)...")
        
        for iter_idx, rewarded_chain_path in enumerate(rewarded_chain_paths, start=1):
            if not os.path.exists(rewarded_chain_path):
                print(f"  [HISTORY] Warning: File not found - {rewarded_chain_path}")
                continue
            
            print(f"\n  [HISTORY] Loading iteration {iter_idx}: {os.path.basename(rewarded_chain_path)}")
            
            with open(rewarded_chain_path, 'r') as f:
                rewarded_chain = json.load(f)
            
            iter_candidates = 0
            iter_extracted = 0
            
            for aspect in rewarded_chain["aspect_li"]:
                aspect_name = aspect["aspect_name"]
                aspect_index = aspect.get("aspect_index")
                action_type = aspect["analysis"]["action_type"]
                reward_results = aspect["augment"]["reward_results"]
                
                for result in reward_results:
                    iter_candidates += 1
                    total_candidates += 1
                    
                    if not result["valid"]:
                        continue
                    
                    reward = result["reward"]
                    if reward < min_reward:
                        continue
                    
                    percentile = result.get("percentile", 0)
                    if percentile < percentile_threshold:
                        continue
                    
                    aug_value = result["augmented_value"]
                    key = (aspect_name, aspect_index, action_type)
                    
                    # Avoid duplicates
                    if aug_value not in historical_augs[key]:
                        historical_augs[key].append(aug_value)
                        iter_extracted += 1
                        extracted_count += 1
                        
                        idx_str = str(aspect_index) if aspect_index is not None else "ADD"
                        print(f"    [ITER-{iter_idx}] [{aspect_name}][{idx_str}][{action_type}] "
                            f"reward={reward:+.4f}, percentile={percentile:.1f}%")
            
            print(f"  [HISTORY] Iteration {iter_idx} summary: {iter_extracted}/{iter_candidates} augmentations extracted")
        
        print(f"\n  [HISTORY] TOTAL AGGREGATION: {extracted_count}/{total_candidates} augmentations extracted from {len(rewarded_chain_paths)} iteration(s)")
        
        # Print per-key summary
        if historical_augs:
            print(f"\n  [HISTORY] Augmentation counts per (aspect_name, index, action_type):")
            for key, aug_list in historical_augs.items():
                aspect_name, aspect_index, action_type = key
                idx_str = str(aspect_index) if aspect_index is not None else "ADD"
                print(f"    [{aspect_name}][{idx_str}][{action_type}]: {len(aug_list)} unique augmentations")
        
        return dict(historical_augs)  
    

    def _extract_historical_augmentations(
        self,
        rewarded_chain_path: str,
        percentile_threshold: float = 75.0,
        min_reward: float = 0.01
    ) -> Dict[Tuple[str, Optional[int], str], List[str]]:
        """Extract top-performing augmentations from previous iteration."""
        
        with open(rewarded_chain_path, 'r') as f:
            rewarded_chain = json.load(f)
        
        historical_augs = defaultdict(list)
        total_candidates = 0
        extracted_count = 0
        
        for aspect in rewarded_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
            action_type = aspect["analysis"]["action_type"]
            reward_results = aspect["augment"]["reward_results"]
            
            for result in reward_results:
                total_candidates += 1
                
                if not result["valid"]:
                    continue
                
                reward = result["reward"]
                if reward < min_reward:
                    continue
                
                percentile = result.get("percentile", 0)
                if percentile < percentile_threshold:
                    continue
                
                aug_value = result["augmented_value"]
                key = (aspect_name, aspect_index, action_type)
                historical_augs[key].append(aug_value)
                extracted_count += 1
                
                idx_str = str(aspect_index) if aspect_index is not None else "ADD"
                print(f"  [HISTORY] Extracted: [{aspect_name}][{idx_str}][{action_type}] "
                      f"reward={reward:+.4f}, percentile={percentile:.1f}%")
        
        print(f"  [HISTORY] Extraction summary: {extracted_count}/{total_candidates} augmentations extracted")
        
        return dict(historical_augs)
    
    def _update_top_augmentations_tracker(
        self,
        rewarded_json_path: str,
        iteration: int,
        nct_id: str,
        task_type: str = "enrollment",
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
        historical_augs: Optional[Dict[Tuple[str, Optional[int], str], List[str]]] = None
    ) -> int:
        """Estimate total number of candidates in factorial space."""
        
        feature_space = {}
        
        for aspect in retrial_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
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
            
            key = (aspect_name, aspect_index, action_type)
            feature_space[key] = value_space
        
        if historical_augs:
            for key, hist_aug_vals in historical_augs.items():
                if key in feature_space:
                    feature_space[key].update(hist_aug_vals)
                else:
                    aspect_name, aspect_index, action_type = key
                    if action_type == "ADD":
                        feature_space[key] = {"SKIP"} | set(hist_aug_vals)
                    else:
                        feature_space[key] = set(hist_aug_vals)
        
        total = 1
        for key, value_space in feature_space.items():
            total *= len(value_space)
        
        return total
    
    def _trial_df_full_factorial_reconstruction(
        self,
        retrial_chain: dict,
        save_path: str,
        historical_augs: Optional[Dict[Tuple[str, Optional[int], str], List[str]]] = None
    ) -> pd.DataFrame:
        """Generate full factorial combinations."""
        
        nct_id = retrial_chain["trial_data"]["nct_id"]
        print(f"  Processing trial: {nct_id}")
        
        df = pd.read_csv(trial_test_df_path)
        base_row = df[df["nctid"] == nct_id].iloc[0]
        base_incl = eval(base_row["eligibility/incl_text/without_age"])
        base_excl = eval(base_row["eligibility/excl_text/without_age"])
        
        feature_space = {}
        
        # Build feature space from current iteration
        for aspect in retrial_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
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
            
            key = (aspect_name, aspect_index, action_type)
            feature_space[key] = value_space
            
            idx_str = str(aspect_index) if aspect_index is not None else "ADD"
            print(f"  [Current] {aspect_name}[{idx_str}][{action_type}] → {len(value_space)} values")
        
        # Merge historical augmentations
        if historical_augs:
            print(f"  [HISTORY] Merging historical augmentations...")
            for key, hist_aug_vals in historical_augs.items():
                aspect_name, aspect_index, action_type = key
                idx_str = str(aspect_index) if aspect_index is not None else "ADD"
                
                if key in feature_space:
                    # Aspect exists in current iteration
                    
                    if action_type == "DELETE":
                        # DELETE: Skip historical (already have {"", orig_val})
                        print(f"  [History+Skip] {aspect_name}[{idx_str}][DELETE] → already has delete option")
                    
                    elif action_type in ["MODIFY", "ADD"]:
                        # MODIFY/ADD: Merge historical augmentations
                        before_size = len(feature_space[key])
                        feature_space[key].update(hist_aug_vals)
                        after_size = len(feature_space[key])
                        print(f"  [History+Merge] {aspect_name}[{idx_str}][{action_type}] → {before_size} + {len(hist_aug_vals)} = {after_size}")
                
                else:
                    # Aspect NOT in current iteration - add from history
                    
                    if action_type == "DELETE":
                        # DELETE: Add historical delete augmentation
                        if aspect_name == "eligibility/inclusion_criteria":
                            if aspect_index < len(base_incl):
                                orig_val = base_incl[aspect_index]
                                # Only add delete option (empty string) since historical had it
                                feature_space[key] = {orig_val, ""}
                                print(f"  [History+New] {aspect_name}[{idx_str}][DELETE] → 2 values (from history)")
                        elif aspect_name == "eligibility/exclusion_criteria":
                            if aspect_index < len(base_excl):
                                orig_val = base_excl[aspect_index]
                                feature_space[key] = {orig_val, ""}
                                print(f"  [History+New] {aspect_name}[{idx_str}][DELETE] → 2 values (from history)")
                    
                    elif action_type == "MODIFY":
                        # MODIFY: Add historical modifications
                        if aspect_name == "eligibility/inclusion_criteria":
                            if aspect_index < len(base_incl):
                                orig_val = base_incl[aspect_index]
                                feature_space[key] = {orig_val} | set(hist_aug_vals)
                                print(f"  [History+New] {aspect_name}[{idx_str}][MODIFY] → {len(feature_space[key])} values (from history)")
                        elif aspect_name == "eligibility/exclusion_criteria":
                            if aspect_index < len(base_excl):
                                orig_val = base_excl[aspect_index]
                                feature_space[key] = {orig_val} | set(hist_aug_vals)
                                print(f"  [History+New] {aspect_name}[{idx_str}][MODIFY] → {len(feature_space[key])} values (from history)")
                    
                    elif action_type == "ADD":
                        # ADD: Add historical additions
                        feature_space[key] = {"SKIP"} | set(hist_aug_vals)
                        print(f"  [History+New] {aspect_name}[{idx_str}][ADD] → {len(feature_space[key])} values (from history)")
        
        # Generate all combinations
        all_factors = []
        for key, value_space in feature_space.items():
            aspect_name, aspect_index, action_type = key
            vals = list(value_space)
            all_factors.append((aspect_name, aspect_index, action_type, vals))
        
        combo_lists = [f[3] for f in all_factors]
        all_combinations = list(itertools.product(*combo_lists))
        print(f"  Total combinations: {len(all_combinations):,}")
        
        augmented_rows = []
        for combo in all_combinations:
            new_row = copy.deepcopy(base_row)
            incl_mod = copy.deepcopy(base_incl)
            excl_mod = copy.deepcopy(base_excl)
            
            delete_ops = []
            
            for (aspect_name, aspect_index, action_type, vals), chosen_val in zip(all_factors, combo):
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
            return incl + "|" + excl
        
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
        historical_augs: Optional[Dict[Tuple[str, Optional[int], str], List[str]]] = None
    ) -> pd.DataFrame:
        """Generate candidates using beam search."""
        
        nct_id = retrial_chain["trial_data"]["nct_id"]
        print(f"  Processing trial (BEAM SEARCH): {nct_id}")
        
        df = pd.read_csv(trial_test_df_path)
        base_row = df[df["nctid"] == nct_id].iloc[0].copy()
        base_incl = eval(base_row["eligibility/incl_text/without_age"])
        base_excl = eval(base_row["eligibility/excl_text/without_age"])
        
        all_modifications = []
        current_modification_keys = set()  # Track what's in current iteration
        
        # Collect modifications from current iteration
        for aspect in retrial_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
            action_type = aspect["analysis"]["action_type"]
            orig_val = aspect.get("original_value", "N/A")
            aug_vals = aspect["augment"]["augment_val_li"]
            
            key = (aspect_name, aspect_index, action_type)
            current_modification_keys.add(key)
            
            for aug_val in aug_vals:
                all_modifications.append((aspect_name, aspect_index, action_type, orig_val, aug_val))
        
        # Add historical modifications
        if historical_augs:
            print(f"  [HISTORY] Adding historical modifications...")
            for key, hist_aug_vals in historical_augs.items():
                aspect_name, aspect_index, action_type = key
                
                # Determine if this is a current modification or historical-only
                is_current = key in current_modification_keys
                
                # Get original value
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
                
                # Apply DELETE logic
                if action_type == "DELETE":
                    if is_current:
                        # Current iteration already has DELETE option, skip historical
                        idx_str = str(aspect_index) if aspect_index is not None else "ADD"
                        print(f"  [History+Skip] {aspect_name}[{idx_str}][DELETE] - already has delete option")
                        continue
                    else:
                        # Add DELETE option from history
                        # DELETE is represented by aug_val = ""
                        all_modifications.append((aspect_name, aspect_index, action_type, orig_val, ""))
                        idx_str = str(aspect_index) if aspect_index is not None else "ADD"
                        print(f"  [History+New] {aspect_name}[{idx_str}][DELETE] - added from history")
                
                elif action_type in ["MODIFY", "ADD"]:
                    # Add all historical augmentations (will merge with current if exists)
                    for hist_aug_val in hist_aug_vals:
                        # Check if this exact modification already exists
                        if not any(m[0] == aspect_name and m[1] == aspect_index and 
                                m[2] == action_type and m[4] == hist_aug_val 
                                for m in all_modifications):
                            all_modifications.append((aspect_name, aspect_index, action_type, orig_val, hist_aug_val))
                    
                    if is_current:
                        idx_str = str(aspect_index) if aspect_index is not None else "ADD"
                        print(f"  [History+Merge] {aspect_name}[{idx_str}][{action_type}] - merged {len(hist_aug_vals)} historical augs")
                    else:
                        idx_str = str(aspect_index) if aspect_index is not None else "ADD"
                        print(f"  [History+New] {aspect_name}[{idx_str}][{action_type}] - added {len(hist_aug_vals)} augs from history")
        
        print(f"  Total possible modifications: {len(all_modifications)}")
        
        beam = [({}, base_incl.copy(), base_excl.copy())]
        all_candidates = [base_row.copy()]
        
        for depth in range(min(len(all_modifications), self.beam_width)):
            candidates = []
            
            for modifications_dict, current_incl, current_excl in beam:
                for aspect_name, aspect_index, action_type, orig_val, aug_val in all_modifications:
                    mod_key = (aspect_name, aspect_index, action_type)
                    if mod_key in modifications_dict:
                        continue
                    
                    new_row = base_row.copy()
                    new_incl = current_incl.copy()
                    new_excl = current_excl.copy()
                    new_mods = modifications_dict.copy()
                    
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
            encode_csv(csv_path=temp_csv_path, encode_path=temp_encode_path)
            
            enroll_config = FeatureConfig(
                use_intervention=True,
                use_condition=True,
                use_criteria=False,
                use_text_features=True,
                use_protocol_inclusion=True,
                use_protocol_exclusion=True,
                use_tabular=True,
                use_admet=False,
                use_icd=False,
                use_dosage=False
            )
            
            temp_encode_file = temp_csv_path.replace(".csv", ".pt")
            temp_X, temp_y = test_loader(temp_encode_file, enroll_config)
            _, y_pred = test_gbdt(temp_X, temp_y, model_dir, verbose=False)
            
            top_k_indices = np.argsort(y_pred)[-self.beam_width:][::-1]
            
            beam = [(candidates[i][0], candidates[i][1], candidates[i][2]) for i in top_k_indices]
            all_candidates.extend([candidates[i][3] for i in top_k_indices])
            
            print(f"  Beam depth {depth+1}: {len(candidates)} candidates → kept top {len(beam)}")
        
        # Add single-modification candidates
        print(f"  Adding single-modification candidates...")
        for aspect_name, aspect_index, action_type, orig_val, aug_val in all_modifications:
            new_row = base_row.copy()
            new_incl = base_incl.copy()
            new_excl = base_excl.copy()
            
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
            
            new_row["eligibility/incl_text/without_age"] = new_incl
            new_row["eligibility/excl_text/without_age"] = new_excl
            all_candidates.append(new_row)
        
        augmented_df = pd.DataFrame(all_candidates)
        
        def row_key(row):
            incl = str(row["eligibility/incl_text/without_age"])
            excl = str(row["eligibility/excl_text/without_age"])
            return incl + "|" + excl
        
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
    
    def _distill_iteration_rules(
        self,
        rewarded_json_path: str,
        output_dir: str,
        iteration: int
    ):
        """
        Distill rules for next iteration with action-level analysis.
        
        Makes 2 LLM calls:
        1. Analysis rules (aspect-name + action-level patterns) - XML format
        2. Augment rules (concrete examples with grades - XML format)
        """
        
        with open(rewarded_json_path, 'r') as f:
            rewarded_chain = json.load(f)
        
        nct_id = rewarded_chain["trial_data"]["nct_id"]
        condition = rewarded_chain["trial_data"].get("condition", "N/A")
        
        # Build summaries
        by_aspect_name = defaultdict(lambda: {"indices": [], "rewards": [], "actions": []})
        by_action_type = defaultdict(lambda: {"rewards": [], "count": 0})
        
        # Collect concrete examples for augment rules (MODIFY/DELETE only, with grades)
        concrete_examples = []
        
        # Track aspect coverage for next iteration
        explored_aspects = []
        banned_aspects = []
        # All aspects SELECTED this iter (outcome-independent), used by full-mode
        # rotation next iter. Only populated when write_cumulative_selected=True.
        iter_selected = [] if self.write_cumulative_selected else None

        for aspect in rewarded_chain["aspect_li"]:
            aspect_name = aspect["aspect_name"]
            aspect_index = aspect.get("aspect_index")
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
            
            # Track explored aspects (has ANY positive or moderate augmentations)
            # Changed threshold: reward > -0.005 (MODERATE+) instead of only EXCELLENT/GOOD
            has_positive_or_moderate = any(r["valid"] and r["reward"] > -0.005 for r in reward_results)
            
            if has_positive_or_moderate:
                num_excellent = sum(1 for r in reward_results if r["valid"] and r["reward"] > 0.02)
                num_good = sum(1 for r in reward_results if r["valid"] and 0.01 < r["reward"] <= 0.02)
                num_moderate = sum(1 for r in reward_results if r["valid"] and -0.005 < r["reward"] <= 0.01)
                best_reward = max((r["reward"] for r in reward_results if r["valid"]), default=0.0)
                
                explored_aspects.append({
                    "aspect_name": aspect_name,
                    "aspect_index": aspect_index,
                    "action_type": action_type,
                    "best_reward": best_reward,
                    "num_excellent": num_excellent,
                    "num_good": num_good,
                    "num_moderate": num_moderate
                })
                
                print(f"  [EXPLORED] {aspect_name}[{aspect_index}][{action_type}]: "
                    f"best={best_reward:+.4f}, EX={num_excellent}, GOOD={num_good}, MOD={num_moderate}")
            
            # Track banned aspects (ALL augmentations were BAD or BANNED)
            all_bad_or_banned = all(
                (not r["valid"]) or r["reward"] < -0.005
                for r in reward_results
            )
            
            if all_bad_or_banned and len(reward_results) > 0:
                num_banned = sum(1 for r in reward_results if not r["valid"])
                num_bad = sum(1 for r in reward_results if r["valid"] and r["reward"] < -0.005)
                
                banned_aspects.append({
                    "aspect_name": aspect_name,
                    "aspect_index": aspect_index,
                    "action_type": action_type,
                    "reason": f"All augmentations failed: {num_banned} BANNED, {num_bad} BAD"
                })
                
                print(f"  [BANNED] {aspect_name}[{aspect_index}][{action_type}]: "
                    f"{num_banned} BANNED, {num_bad} BAD")
            
            # Collect concrete examples for augment rules (MODIFY/DELETE only, skip ADD)
            if action_type in ["MODIFY", "DELETE"] and aspect_index is not None:
                # Get top 2 and bottom 1 for this index
                valid_results = [r for r in reward_results if r["valid"]]
                valid_results.sort(key=lambda x: x["reward"], reverse=True)
                
                top_augs = valid_results[:2]  # Top 2
                bottom_augs = valid_results[-1:] if len(valid_results) > 2 else []  # Bottom 1
                
                pruned_results = [r for r in reward_results if not r["valid"]]
                
                concrete_examples.append({
                    "aspect_name": aspect_name,
                    "aspect_index": aspect_index,
                    "action_type": action_type,
                    "original_value": original_value,
                    "top_augs": top_augs,
                    "bottom_augs": bottom_augs,
                    "pruned_augs": pruned_results[:2]  # Top 2 pruned
                })
        
        # Compute exact average rewards per action type
        def _avg_for_action(action: str) -> float:
            data = by_action_type.get(action)
            if not data or not data["rewards"]:
                return 0.0
            return float(np.mean(data["rewards"]))
        
        avg_delete = _avg_for_action("DELETE")
        avg_modify = _avg_for_action("MODIFY")
        avg_add = _avg_for_action("ADD")
        
        # ========================================================================
        # LLM Call 1: Analysis rules with action-level patterns - XML FORMAT
        # ========================================================================
        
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
        
        analysis_prompt = f"""Extract patterns for criterion selection.

    TRIAL: {nct_id} | {condition}
    Improvement: {rewarded_chain['trial_reward_summary']['improvement']:+.4f}

    ASPECT SUMMARIES:
    {chr(10).join(aspect_summary_text)}

    ACTION-LEVEL PATTERNS:
    {chr(10).join(action_summary_text)}

    TASK: Generate:
    1. For each aspect_name:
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
    - DO NOT include avg_reward attributes - they will be added automatically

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
    <action_patterns>
        <action type="DELETE">
        <worked_best_for>What criteria/situations (1 sentence)</worked_best_for>
        <recommendation>When to use DELETE (1 sentence)</recommendation>
        </action>
        <action type="MODIFY">
        <worked_best_for>What criteria/situations (1 sentence)</worked_best_for>
        <recommendation>When to use MODIFY (1 sentence)</recommendation>
        </action>
        <action type="ADD">
        <worked_best_for>What criteria/situations (1 sentence)</worked_best_for>
        <recommendation>When to use ADD (1 sentence)</recommendation>
        </action>
    </action_patterns>
    <global_insight>Overall pattern across all aspects (1-2 sentences)</global_insight>
    </analysis_rules>"""
        
        analysis_response = self.llm.chat(analysis_prompt)
        
        # Parse XML and convert to JSON
        try:
            # Extract XML from response (remove any markdown or surrounding text)
            xml_str = analysis_response.strip()
            
            # Remove markdown code blocks if present
            if "```" in xml_str:
                # Find content between code fences
                parts = xml_str.split("```")
                for part in parts:
                    part = part.strip()
                    if part.startswith("xml"):
                        part = part[3:].strip()
                    if part.startswith("<analysis_rules>"):
                        xml_str = part
                        break
            
            # Find XML boundaries
            if "<analysis_rules>" in xml_str:
                start_idx = xml_str.index("<analysis_rules>")
                end_idx = xml_str.rindex("</analysis_rules>") + len("</analysis_rules>")
                xml_str = xml_str[start_idx:end_idx]
            
            # Parse XML
            root = ET.fromstring(xml_str)
            
            # Convert to JSON structure
            analysis_rules = {
                "iteration": iteration,
                "nct_id": nct_id
            }
            
            # Parse aspect elements
            for aspect_elem in root.findall("aspect"):
                aspect_name = aspect_elem.get("name")
                pattern_elem = aspect_elem.find("pattern")
                recommendation_elem = aspect_elem.find("recommendation")
                
                analysis_rules[aspect_name] = {
                    "pattern": pattern_elem.text.strip() if pattern_elem is not None and pattern_elem.text else "",
                    "recommendation": recommendation_elem.text.strip() if recommendation_elem is not None and recommendation_elem.text else ""
                }
            
            # Parse action_patterns
            action_patterns_elem = root.find("action_patterns")
            if action_patterns_elem is not None:
                analysis_rules["action_patterns"] = {}
                
                for action_elem in action_patterns_elem.findall("action"):
                    action_type = action_elem.get("type")
                    
                    # Use computed average reward instead of parsing from XML
                    if action_type == "DELETE":
                        avg_reward = avg_delete
                    elif action_type == "MODIFY":
                        avg_reward = avg_modify
                    elif action_type == "ADD":
                        avg_reward = avg_add
                    else:
                        avg_reward = 0.0
                    
                    worked_best_elem = action_elem.find("worked_best_for")
                    recommendation_elem = action_elem.find("recommendation")
                    
                    analysis_rules["action_patterns"][action_type] = {
                        "avg_reward": avg_reward,
                        "worked_best_for": worked_best_elem.text.strip() if worked_best_elem is not None and worked_best_elem.text else "",
                        "recommendation": recommendation_elem.text.strip() if recommendation_elem is not None and recommendation_elem.text else ""
                    }
            
            # Parse global_insight
            global_insight_elem = root.find("global_insight")
            if global_insight_elem is not None and global_insight_elem.text:
                analysis_rules["global_insight"] = global_insight_elem.text.strip()
            else:
                analysis_rules["global_insight"] = ""
            
            # Add aspect coverage for next iteration
            analysis_rules["aspect_coverage"] = {
                "explored_aspects": explored_aspects,
                "banned_aspects": banned_aspects
            }
            
        except ET.ParseError as e:
            print(f"  [WARNING] XML Parse Error: {e}")
            print(f"  Raw response preview: {analysis_response[:500]}")
            analysis_rules = {
                "iteration": iteration, 
                "nct_id": nct_id, 
                "error": f"XML parse failed: {str(e)}",
                "raw_response": analysis_response[:1000],
                "aspect_coverage": {
                    "explored_aspects": explored_aspects,
                    "banned_aspects": banned_aspects
                }
            }
        except Exception as e:
            print(f"  [WARNING] Failed to parse analysis rules: {e}")
            print(f"  Raw response preview: {analysis_response[:500]}")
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
        
        # --- Cumulative-selected tracking (full mode only) ---
        # When write_cumulative_selected=True: read prior iter's cumulative_selected
        # from its analysis_rules.json, union with this iter's iter_selected,
        # write the union under 'cumulative_selected' so Analysis Agent rotation
        # can consume it next iter. wo_mem: flag is False, skipped entirely.
        if self.write_cumulative_selected and iter_selected is not None:
            cumulative_selected = []
            seen = set()
            try:
                # output_dir layout: iter{N}/augmented/rewards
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
        print(f"  [COVERAGE] Explored aspects: {len(explored_aspects)}")
        for ex in explored_aspects:
            idx_str = str(ex["aspect_index"]) if ex["aspect_index"] is not None else "ADD"
            print(f"    [{ex['aspect_name']}][{idx_str}][{ex['action_type']}]: "
                f"best={ex['best_reward']:+.4f}, EX={ex['num_excellent']}, GOOD={ex['num_good']}, MOD={ex['num_moderate']}")
        
        print(f"  [COVERAGE] Banned aspects: {len(banned_aspects)}")
        for ban in banned_aspects:
            idx_str = str(ban["aspect_index"]) if ban["aspect_index"] is not None else "ADD"
            print(f"    [{ban['aspect_name']}][{idx_str}][{ban['action_type']}]: {ban['reason']}")
        
        # Continue with LLM Call 2 (augment rules) - unchanged
        # ... rest of the function stays the same ...
        
        # ========================================================================
        # LLM Call 2: Augment rules (concrete examples with grades - XML format)
        # ========================================================================
        
        print("  [LLM Call 2/2] Distilling augment rules (concrete examples)...")
        
        # Build XML with concrete examples
        examples_xml = []
        
        for ex in concrete_examples:
            aspect_name = ex["aspect_name"]
            aspect_index = ex["aspect_index"]
            action_type = ex["action_type"]
            original = ex["original_value"][:100] + "..." if len(ex["original_value"]) > 100 else ex["original_value"]
            
            # Escape XML special characters
            original = original.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            
            examples_xml.append(f'<example aspect_name="{aspect_name}" index="{aspect_index}" action_type="{action_type}">')
            examples_xml.append(f'  <original>{original}</original>')
            
            # Top augmentations (EXCELLENT/GOOD)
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
            
            # Bottom augmentations (BAD)
            for aug in ex["bottom_augs"]:
                reward = aug["reward"]
                aug_value = aug["augmented_value"]
                display_val = "[DELETE]" if (action_type == "DELETE" and aug_value == "") else aug_value[:80]
                display_val = display_val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                examples_xml.append(f'  <augmentation grade="BAD" reward="{reward:+.4f}">{display_val}</augmentation>')
            
            # Pruned augmentations (BANNED)
            for aug in ex["pruned_augs"]:
                aug_value = aug["augmented_value"]
                display_val = "[DELETE]" if (action_type == "DELETE" and aug_value == "") else aug_value[:80]
                display_val = display_val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                examples_xml.append(f'  <augmentation grade="BANNED" reward="-1.0">{display_val}</augmentation>')
            
            examples_xml.append('</example>')
            examples_xml.append('')
        
        examples_section = "\n".join(examples_xml)
        
        augment_prompt = f"""Extract concrete augmentation examples from reward history.

    TRIAL: {nct_id}

    CONCRETE EXAMPLES:
    {examples_section}

    TASK: For EACH [aspect_name][index][action_type], list all augmentations with their grades.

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

    <aspect_examples aspect_name="eligibility/exclusion_criteria" index="2" action_type="MODIFY">
        <augmentation grade="EXCELLENT">augmentation text</augmentation>
    </aspect_examples>
    </augment_rules>

    CRITICAL: Only include MODIFY and DELETE actions (not ADD). Copy exact augmentation text from examples above."""
        
        augment_response = self.llm.chat(augment_prompt)
        
        # Parse XML response and convert to JSON
        try:
            # Extract XML from response
            xml_str = augment_response.strip()
            
            # Remove markdown code blocks if present
            if "```" in xml_str:
                parts = xml_str.split("```")
                for part in parts:
                    part = part.strip()
                    if part.startswith("xml"):
                        part = part[3:].strip()
                    if part.startswith("<augment_rules>"):
                        xml_str = part
                        break
            
            # Find XML boundaries
            if "<augment_rules>" in xml_str:
                start_idx = xml_str.index("<augment_rules>")
                end_idx = xml_str.rindex("</augment_rules>") + len("</augment_rules>")
                xml_str = xml_str[start_idx:end_idx]
            
            # Parse XML
            root = ET.fromstring(xml_str)
            
            augment_rules = {
                "iteration": iteration,
                "nct_id": nct_id,
                "seen_indices": {}
            }
            
            # Extract aspect_examples elements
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
                
                # Extract augmentations
                for aug_elem in aspect_examples_elem.findall("augmentation"):
                    grade = aug_elem.get("grade")
                    aug_text = aug_elem.text.strip() if aug_elem.text else ""
                    
                    if grade in examples_by_grade:
                        examples_by_grade[grade].append(aug_text)
                
                # Store in JSON structure
                if aspect_name not in augment_rules["seen_indices"]:
                    augment_rules["seen_indices"][aspect_name] = {}
                
                augment_rules["seen_indices"][aspect_name][index_str] = {
                    "action_type": action_type,
                    "examples": examples_by_grade
                }
            
        except ET.ParseError as e:
            print(f"  [WARNING] XML Parse Error: {e}")
            print(f"  Raw response preview: {augment_response[:500]}")
            augment_rules = {
                "iteration": iteration, 
                "nct_id": nct_id, 
                "error": f"XML parse failed: {str(e)}",
                "raw_response": augment_response[:1000]
            }
        except Exception as e:
            print(f"  [WARNING] Failed to parse augment rules: {e}")
            print(f"  Raw response preview: {augment_response[:500]}")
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