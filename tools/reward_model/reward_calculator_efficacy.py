import json
import pandas as pd
import numpy as np
import os
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


# ========================================================================
# ADD THIS AT THE TOP (after imports)
# ========================================================================

# Mapping from agent semantic names to actual CSV column names
STRING_ASPECT_COLUMN_MAPPING = {
    "target_primary_outcome": "primary_outcome",
    "dosage": "dosage"
}


def load_json(json_path: str) -> dict:
    """Load a JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def load_ranked_df(csv_path: str) -> pd.DataFrame:
    """Load the ranked augmented trials DataFrame."""
    return pd.read_csv(csv_path)


# ========================================================================
# FIXED: find_augmentation_reward_v2_efficacy
# ========================================================================

def find_augmentation_reward_v2_efficacy(
    ranked_df: pd.DataFrame,
    aspect_name: str,
    aspect_index: Optional[int],
    aspect_type: str,
    action_type: str,
    augmentation_value: str,
    top_k: int = 50
) -> Dict[str, float]:
    """
    Calculate comprehensive reward metrics for an augmentation (EFFICACY-AWARE).
    
    Supports:
    - LIST aspects (eligibility criteria): same logic as enrollment
    - STRING aspects (dosage, target_primary_outcome): value-based matching
    
    Metrics:
    1. isolated_reward: Reward from single-change counterfactual
    2. best_combined_reward: Best reward when combined with other changes
    3. appears_in_top_k: How many times appears in top-K candidates
    4. marginal_contribution: Avg reward when present - avg when absent
    
    Args:
        ranked_df: Ranked augmented trials
        aspect_name: e.g., "eligibility/inclusion_criteria", "dosage", "target_primary_outcome"
        aspect_index: Index in list (None for ADD actions or string aspects)
        aspect_type: "list" or "string"
        action_type: DELETE | MODIFY | ADD
        augmentation_value: Actual value
        top_k: Number of top candidates to analyze
    
    Returns:
        Dict with reward metrics
    """
    
    # Special case: SKIP for ADD
    if action_type == "ADD" and augmentation_value == "SKIP":
        return {
            "isolated": 0.0,
            "best_combined": 0.0,
            "appears_in_top_k": 0,
            "marginal": 0.0
        }
    
    original_prob = ranked_df.iloc[0]["pred_prob"]
    
    # Parse original values based on aspect_type
    if aspect_type == 'list':
        if "inclusion" in aspect_name:
            original_criteria = eval(ranked_df.iloc[0]["eligibility/incl_text/without_age"])
        else:
            original_criteria = eval(ranked_df.iloc[0]["eligibility/excl_text/without_age"])
    else:  # string
        # FIXED: Map aspect_name to CSV column name
        csv_column = STRING_ASPECT_COLUMN_MAPPING.get(aspect_name, aspect_name)
        original_value = ranked_df.iloc[0][csv_column]
    
    # Metrics
    isolated_reward = 0.0
    best_combined_reward = 0.0
    appears_in_top_k = 0
    rewards_with_change = []
    rewards_without_change = []
    
    # Search through all candidates
    for idx, row in ranked_df.iterrows():
        if idx == 0:  # Skip original
            continue
        
        change_present = False
        is_single_change = False
        
        # LIST ASPECTS (eligibility criteria)
        if aspect_type == 'list':
            if "inclusion" in aspect_name:
                criteria = eval(row["eligibility/incl_text/without_age"])
            else:
                criteria = eval(row["eligibility/excl_text/without_age"])
            
            if action_type == "DELETE":
                # Check if deletion was applied
                if len(criteria) == len(original_criteria) - 1:
                    expected = original_criteria[:aspect_index] + original_criteria[aspect_index+1:]
                    if criteria == expected:
                        is_single_change = True
                        change_present = True
                    elif augmentation_value == "" and aspect_index < len(original_criteria):
                        change_present = (original_criteria[aspect_index] not in criteria)
            
            elif action_type == "MODIFY":
                # Check if modification is present
                if aspect_index < len(criteria) and criteria[aspect_index] == augmentation_value:
                    change_present = True
                    # Check if single change
                    if len(criteria) == len(original_criteria):
                        changes = sum(1 for i, (orig, curr) in enumerate(zip(original_criteria, criteria)) if orig != curr)
                        is_single_change = (changes == 1)
            
            elif action_type == "ADD":
                # Check if addition is present
                if augmentation_value in criteria and augmentation_value not in original_criteria:
                    change_present = True
                    # Check if single change
                    if len(criteria) == len(original_criteria) + 1:
                        if criteria[:-1] == original_criteria and criteria[-1] == augmentation_value:
                            is_single_change = True
        
        # STRING ASPECTS (dosage, target_primary_outcome)
        else:  # aspect_type == 'string'
            # FIXED: Map aspect_name to CSV column name
            csv_column = STRING_ASPECT_COLUMN_MAPPING.get(aspect_name, aspect_name)
            current_value = row[csv_column]
            
            if action_type == "MODIFY":
                # Check if this specific modification is present
                if current_value == augmentation_value:
                    change_present = True
                    # Single change: only this aspect modified
                    # (Hard to detect without tracking all aspects - use heuristic)
                    is_single_change = True  # Assume single change for string aspects
            
            # Note: ADD/DELETE not supported for string aspects
        
        # Calculate rewards
        reward = row["pred_prob"] - original_prob
        
        if is_single_change:
            isolated_reward = reward
        
        if change_present:
            rewards_with_change.append(reward)
            if reward > best_combined_reward:
                best_combined_reward = reward
            
            # Count appearances in top-K
            if idx <= top_k:
                appears_in_top_k += 1
        else:
            rewards_without_change.append(reward)
    
    # Calculate marginal contribution
    marginal = 0.0
    if rewards_with_change and rewards_without_change:
        marginal = np.mean(rewards_with_change) - np.mean(rewards_without_change)
    elif rewards_with_change:
        marginal = np.mean(rewards_with_change)
    
    return {
        "isolated": isolated_reward,
        "best_combined": best_combined_reward,
        "appears_in_top_k": appears_in_top_k,
        "marginal": marginal
    }


def generate_historical_augmentation_report(
    rewarded_chain: dict,
    output_dir: str,
    top_k: int = 50
) -> str:
    """
    Generate comprehensive human-readable report of all augmentations with grades (EFFICACY).
    
    Grades:
    ⭐⭐⭐ EXCELLENT (reward > 0.02)
    ⭐⭐ GOOD (0.01 < reward <= 0.02)
    ⭐ MODERATE (-0.005 < reward <= 0.01)
    ❌ BAD (reward < -0.005)
    🚫 PRUNED (failed validation)
    
    Args:
        rewarded_chain: Rewarded chain JSON
        output_dir: Directory to save report
        top_k: Number of top candidates analyzed
        
    Returns:
        Path to saved report
    """
    
    nct_id = rewarded_chain["trial_data"]["nct_id"]
    condition = rewarded_chain["trial_data"].get("condition", "N/A")
    intervention = rewarded_chain["trial_data"].get("intervention/intervention_name", "N/A")
    failure_reason = rewarded_chain["trial_data"].get("failure_reason", "N/A")
    
    trial_summary = rewarded_chain["trial_reward_summary"]
    
    lines = []
    lines.append("=" * 80)
    lines.append(f"HISTORICAL AUGMENTATIONS REPORT (EFFICACY): {nct_id}")
    lines.append("=" * 80)
    lines.append(f"Condition: {condition}")
    lines.append(f"Intervention: {intervention}")
    lines.append(f"Failure Reason: {failure_reason}")
    lines.append(f"Original Probability: {trial_summary['original_prob']:.4f}")
    lines.append(f"Best Probability: {trial_summary['best_prob']:.4f}")
    lines.append(f"Improvement: {trial_summary['improvement']:+.4f}")
    lines.append(f"")
    lines.append(f"Valid Augmentations: {trial_summary['valid_augmentations']}")
    lines.append(f"Pruned Augmentations: {trial_summary['pruned_augmentations']}")
    lines.append(f"Positive/Negative Rewards: {trial_summary['positive_rewards']}/{trial_summary['negative_rewards']}")
    lines.append("=" * 80)
    lines.append("")
    
    # Process each aspect
    for aspect in rewarded_chain["aspect_li"]:
        aspect_name = aspect["aspect_name"]
        aspect_index = aspect.get("aspect_index")
        aspect_type = aspect.get("aspect_type", "list")
        action_type = aspect["analysis"]["action_type"]
        original_value = aspect.get("original_value", "N/A")
        reward_results = aspect["augment"]["reward_results"]
        aspect_summary = aspect["aspect_reward_summary"]
        
        idx_str = str(aspect_index) if aspect_index is not None else "ADD/SCALAR"
        
        lines.append("")
        lines.append("=" * 80)
        lines.append(f"[{aspect_name}][{idx_str}][{action_type}] (type={aspect_type})")
        lines.append("=" * 80)
        
        # Show original value (truncate if too long)
        if action_type != "ADD":
            display_orig = original_value if len(original_value) <= 150 else original_value[:150] + "..."
            lines.append(f"Original: {display_orig}")
            lines.append("")
        
        # Show aspect summary
        lines.append(f"Aspect Summary:")
        lines.append(f"  Best Reward: {aspect_summary['best_reward']:+.4f}")
        lines.append(f"  Average Valid Reward: {aspect_summary['avg_valid_reward']:+.4f}")
        lines.append(f"  Success Rate: {aspect_summary['success_rate']*100:.1f}% ({aspect_summary['num_positive']}/{aspect_summary['num_positive'] + aspect_summary['num_negative']})")
        lines.append(f"  Pruned: {aspect_summary['num_pruned']}")
        lines.append("")
        
        # Sort by reward (valid first, then pruned)
        valid_results = [r for r in reward_results if r["valid"]]
        pruned_results = [r for r in reward_results if not r["valid"]]
        valid_results.sort(key=lambda x: x["reward"], reverse=True)
        
        # Show valid augmentations with grades
        if valid_results:
            lines.append("Valid Augmentations:")
            lines.append("")
            
            for result in valid_results:
                reward = result["reward"]
                aug_value = result["augmented_value"]
                rank = result["rank"]
                percentile = result["percentile"]
                appears = result.get("appears_in_top_k", 0)
                marginal = result.get("marginal", 0.0)
                best_combined = result.get("best_combined", reward)
                
                # Determine grade
                if reward > 0.02:
                    grade = "⭐⭐⭐ EXCELLENT"
                    recommendation = "DEFINITELY REUSE in future iterations"
                elif reward > 0.01:
                    grade = "⭐⭐ GOOD"
                    recommendation = "REUSE - effective modification"
                elif reward > -0.005:
                    grade = "⭐ MODERATE"
                    recommendation = "Consider reuse - MODERATE impact"
                else:
                    grade = "❌ BAD"
                    recommendation = "AVOID - negative impact"
                
                # Display value (truncate if too long)
                if action_type == "DELETE" and aug_value == "":
                    display_val = "[DELETE]"
                else:
                    display_val = aug_value if len(aug_value) <= 150 else aug_value[:150] + "..."
                
                lines.append(f"  {grade} | Reward: {reward:+.4f} | Rank: {rank}/{len(valid_results)} | Percentile: {percentile:.1f}%")
                lines.append(f"  Augmentation: {display_val}")
                lines.append(f"  Appears in top-{top_k}: {appears} times")
                lines.append(f"  Marginal contribution: {marginal:+.4f}")
                if best_combined != reward:
                    lines.append(f"  Best when combined: {best_combined:+.4f}")
                lines.append(f"  Recommendation: {recommendation}")
                lines.append("")
        
        # Show pruned augmentations
        if pruned_results:
            lines.append("Pruned Augmentations:")
            lines.append("")
            
            for result in pruned_results:
                aug_value = result["augmented_value"]
                
                # Get pruning reason from validation_results if available
                validation_results = aspect["augment"].get("validation_results", [])
                reason = "Failed validation"
                for val_result in validation_results:
                    if val_result["augmented_value"] == aug_value and not val_result["valid"]:
                        reason = val_result.get("reason", "Failed validation")[:200]  # Truncate
                        break
                
                display_val = "[DELETE]" if (action_type == "DELETE" and aug_value == "") else aug_value
                if len(display_val) > 150:
                    display_val = display_val[:150] + "..."
                
                lines.append(f"  🚫 PRUNED")
                lines.append(f"  Augmentation: {display_val}")
                lines.append(f"  Reason: {reason}")
                lines.append(f"  Recommendation: NEVER USE - failed validation")
                lines.append("")
    
    # Global insights
    lines.append("")
    lines.append("=" * 80)
    lines.append("TOP 3 AUGMENTATIONS (GLOBALLY)")
    lines.append("=" * 80)
    
    for i, top_aug in enumerate(trial_summary["top_3_augmentations"], start=1):
        lines.append(f"{i}. [{top_aug['aspect_name']}][{top_aug['aspect_index']}][{top_aug['action_type']}]")
        lines.append(f"   Reward: {top_aug['reward']:+.4f}")
        display_val = "[DELETE]" if top_aug['augmented_value'] == "" else top_aug['augmented_value']
        if len(display_val) > 150:
            display_val = display_val[:150] + "..."
        lines.append(f"   Value: {display_val}")
        lines.append("")
    
    # Save report
    report_text = "\n".join(lines)
    report_path = os.path.join(output_dir, "historical_augmentations_report.txt")
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"✓ Historical augmentations report saved: {report_path}")
    
    return report_path


def compare_chains_and_generate_reports(
    pruned_chain_path: str,
    ranked_df_path: str,
    output_dir: str
) -> Tuple[str, str]:
    """
    Generate reward reports with comprehensive metrics (EFFICACY-AWARE).
    
    Args:
        pruned_chain_path: Path to pruned chain (contains everything)
        ranked_df_path: Path to ranked augmented trials
        output_dir: Directory to save reports
        
    Returns:
        Tuple of (human_report_path, rewarded_json_path)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load pruned chain
    pruned_chain = load_json(pruned_chain_path)
    ranked_df = load_ranked_df(ranked_df_path)
    
    trial_data = pruned_chain["trial_data"]
    nct_id = trial_data["nct_id"]
    original_prob = ranked_df.iloc[0]["pred_prob"]
    best_prob = ranked_df["pred_prob"].max()
    
    print(f"\n{'='*80}")
    print(f"CALCULATING REWARDS (EFFICACY): {nct_id}")
    print(f"{'='*80}")
    
    # Process each aspect with comprehensive metrics
    for aspect in pruned_chain["aspect_li"]:
        aspect_name = aspect["aspect_name"]
        aspect_index = aspect.get("aspect_index")
        aspect_type = aspect.get("aspect_type", "list")
        action_type = aspect["analysis"]["action_type"]
        validation_results = aspect["augment"]["validation_results"]
        
        idx_str = str(aspect_index) if aspect_index is not None else "ADD/SCALAR"
        print(f"\nCalculating rewards for [{aspect_name}][{idx_str}][{action_type}] (type={aspect_type})...")
        
        # Calculate comprehensive rewards for each augmentation
        for val_result in validation_results:
            aug_value = val_result["augmented_value"]
            is_valid = val_result["valid"]
            
            if is_valid:
                # Calculate comprehensive metrics
                metrics = find_augmentation_reward_v2_efficacy(
                    ranked_df, aspect_name, aspect_index, aspect_type, action_type, aug_value
                )
                
                # Update validation result with all metrics
                val_result["reward"] = metrics["isolated"]
                val_result["best_combined"] = metrics["best_combined"]
                val_result["appears_in_top_k"] = metrics["appears_in_top_k"]
                val_result["marginal"] = metrics["marginal"]
                
                preview = aug_value[:60] if aug_value and len(aug_value) > 60 else (aug_value if aug_value else '[DELETE]')
                print(f"  ✓ {preview}... → "
                      f"isolated={metrics['isolated']:+.4f}, "
                      f"top_k={metrics['appears_in_top_k']}, "
                      f"marginal={metrics['marginal']:+.4f}")
            else:
                # Pruned augmentation
                val_result["reward"] = -1.0
                val_result["best_combined"] = -1.0
                val_result["appears_in_top_k"] = 0
                val_result["marginal"] = -1.0
    
    # Generate rewarded JSON
    print(f"\n{'='*80}")
    print("GENERATING REWARDED CHAIN...")
    print(f"{'='*80}")
    rewarded_json_path = generate_reward_json(pruned_chain, ranked_df, output_dir)
    
    # Generate historical augmentation report
    print(f"\n{'='*80}")
    print("GENERATING HISTORICAL REPORT...")
    print(f"{'='*80}")
    
    # Reload rewarded chain with all metrics
    with open(rewarded_json_path, 'r') as f:
        rewarded_chain = json.load(f)
    
    historical_report_path = generate_historical_augmentation_report(
        rewarded_chain, output_dir
    )
    
    return historical_report_path, rewarded_json_path


def generate_reward_json(
    pruned_chain: dict,
    ranked_df: pd.DataFrame,
    output_dir: str
) -> str:
    """
    Generate reasoning_chain_rewarded.json with structured reward data (EFFICACY).
    
    Args:
        pruned_chain: Pruned chain (already has validation_results with metrics)
        ranked_df: Ranked augmented trials
        output_dir: Directory to save rewarded chain
        
    Returns:
        Path to rewarded chain JSON
    """
    
    trial_data = pruned_chain["trial_data"]
    nct_id = trial_data["nct_id"]
    original_prob = ranked_df.iloc[0]["pred_prob"]
    best_prob = ranked_df["pred_prob"].max()
    
    # Build rewarded chain (copy from pruned)
    rewarded_chain = pruned_chain.copy()
    
    # Global tracking
    positive_count = 0
    negative_count = 0
    positive_sum = 0.0
    negative_sum = 0.0
    top_augmentations = []
    
    # Process each aspect
    for aspect in rewarded_chain["aspect_li"]:
        aspect_name = aspect["aspect_name"]
        aspect_index = aspect.get("aspect_index")
        action_type = aspect["analysis"]["action_type"]
        validation_results = aspect["augment"]["validation_results"]
        
        # Build reward_results from validation_results (which now have metrics)
        reward_results = []
        valid_rewards = []
        
        for val_result in validation_results:
            idx = val_result["index"]
            aug_value = val_result["augmented_value"]
            is_valid = val_result["valid"]
            reward = val_result.get("reward", -1.0)
            
            if is_valid:
                valid_rewards.append(reward)
                
                # Track global stats
                if reward > 0:
                    positive_count += 1
                    positive_sum += reward
                else:
                    negative_count += 1
                    negative_sum += reward
            
            reward_results.append({
                "index": idx,
                "augmented_value": aug_value,
                "valid": is_valid,
                "reward": reward,
                "best_combined": val_result.get("best_combined", reward),
                "appears_in_top_k": val_result.get("appears_in_top_k", 0),
                "marginal": val_result.get("marginal", 0.0),
                "rank": None,
                "percentile": None
            })
        
        # Rank valid augmentations (by isolated reward descending)
        valid_indices = [i for i, r in enumerate(reward_results) if r["valid"]]
        sorted_valid = sorted(
            valid_indices,
            key=lambda i: reward_results[i]["reward"],
            reverse=True
        )
        
        for rank, i in enumerate(sorted_valid, start=1):
            reward_results[i]["rank"] = rank
            reward_val = reward_results[i]["reward"]
            percentile = (sum(1 for r in valid_rewards if r <= reward_val) / len(valid_rewards)) * 100 if valid_rewards else 0
            reward_results[i]["percentile"] = round(percentile, 1)
        
        # Add reward_results to aspect
        aspect["augment"]["reward_results"] = reward_results
        
        # Calculate aspect summary
        num_positive = sum(1 for r in valid_rewards if r > 0)
        num_negative = sum(1 for r in valid_rewards if r < 0)
        num_pruned = sum(1 for r in reward_results if not r["valid"])
        
        aspect["aspect_reward_summary"] = {
            "action_type": action_type,
            "best_reward": max(valid_rewards) if valid_rewards else 0.0,
            "best_augmentation": next(
                (r["augmented_value"] for r in reward_results if r["rank"] == 1),
                None
            ),
            "avg_valid_reward": float(np.mean(valid_rewards)) if valid_rewards else 0.0,
            "num_positive": num_positive,
            "num_negative": num_negative,
            "num_pruned": num_pruned,
            "success_rate": num_positive / (num_positive + num_negative) if (num_positive + num_negative) > 0 else 0.0
        }
        
        # Track top augmentations globally
        for r in reward_results:
            if r["valid"] and r["reward"] > 0:
                idx_str = str(aspect_index) if aspect_index is not None else "ADD/SCALAR"
                top_augmentations.append({
                    "aspect_name": aspect_name,
                    "aspect_index": idx_str,
                    "action_type": action_type,
                    "augmented_value": r["augmented_value"],
                    "reward": r["reward"]
                })
    
    # Sort and get top 3 globally
    top_augmentations.sort(key=lambda x: x["reward"], reverse=True)
    top_3 = top_augmentations[:3]
    
    # Add trial-level summary
    rewarded_chain["trial_reward_summary"] = {
        "original_prob": float(original_prob),
        "best_prob": float(best_prob),
        "improvement": float(best_prob - original_prob),
        "total_augmentations": sum(len(a["augment"]["augment_val_li"]) for a in rewarded_chain["aspect_li"]),
        "valid_augmentations": sum(
            sum(1 for r in a["augment"]["validation_results"] if r["valid"])
            for a in rewarded_chain["aspect_li"]
        ),
        "pruned_augmentations": sum(
            sum(1 for r in a["augment"]["validation_results"] if not r["valid"])
            for a in rewarded_chain["aspect_li"]
        ),
        "positive_rewards": positive_count,
        "negative_rewards": negative_count,
        "avg_positive_reward": float(positive_sum / positive_count) if positive_count > 0 else 0.0,
        "avg_negative_reward": float(negative_sum / negative_count) if negative_count > 0 else 0.0,
        "top_3_augmentations": top_3
    }
    
    # Add timestamp
    from datetime import datetime
    rewarded_chain["timestamp"] = datetime.now().isoformat()
    
    # Save rewarded chain
    rewarded_json_path = os.path.join(output_dir, f"{nct_id}_reasoning_chain_rewarded.json")
    with open(rewarded_json_path, 'w') as f:
        json.dump(rewarded_chain, f, indent=2)
    
    print(f"✓ Rewarded chain saved: {rewarded_json_path}")
    print(f"  Best reward: {rewarded_chain['trial_reward_summary']['improvement']:+.4f}")
    print(f"  Positive/Negative: {positive_count}/{negative_count}")
    
    return rewarded_json_path