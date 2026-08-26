import pandas as pd
import json
import os
import sys
import torch

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append(project_root)

from utils.csv2encode import encode_csv
from gbdt import test_gbdt, test_loader, FeatureConfig

print(f"Project root: {project_root}")

# Paths
test_all_df_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/merge/all_phases_merged.csv")
enroll_csv_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/split/enroll/all.csv")
safety_csv_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/split/safety/all.csv")
efficacy_csv_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/split/efficacy/all.csv")

model_dir = os.path.join(os.path.dirname(__file__), "checkpoints")
enroll_model_path = os.path.join(model_dir, "gbdt_enroll_model.txt")
safety_model_path = os.path.join(model_dir, "gbdt_safety_model.txt")
efficacy_model_path = os.path.join(model_dir, "gbdt_efficacy_model.txt")

encode_base_dir = os.path.join(project_root, "data/clinicaltrial/encodings")
outdir = "test_samples/"
os.makedirs(outdir, exist_ok=True)

# ============================================================
# Step 1: Select 20 trials per failure reason (60 total)
# ============================================================
print("="*80)
print("Step 1: Selecting 20 trials per failure reason")
print("="*80)

df = pd.read_csv(test_all_df_path)
allowed = ["poor enrollment", "efficacy", "safety"]
df_filtered = df[df["failure_reason"].isin(allowed)]
print(f"Filtered dataset size: {len(df_filtered)} trials")

# Sample 20 from each failure reason
sample_dfs = []
for reason in allowed:
    reason_df = df_filtered[df_filtered["failure_reason"] == reason]
    sampled = reason_df.sample(n=min(20, len(reason_df)), random_state=42)
    sample_dfs.append(sampled)
    print(f"Selected {len(sampled)} trials for '{reason}'")

sample_df = pd.concat(sample_dfs, ignore_index=True)

# Save selected NCTIDs
result = {
    reason: group["nctid"].tolist()
    for reason, group in sample_df.groupby("failure_reason")
}

nctid_json_path = os.path.join(outdir, "selected_nctids.json")
with open(nctid_json_path, "w") as f:
    json.dump(result, f, indent=2)

print(f"Saved grouped NCTIDs to {nctid_json_path}")
print("\n=== Selected Trials by Failure Reason ===")
print(sample_df["failure_reason"].value_counts())
print("\n=== Selected Trials by Phase ===")
print(sample_df["phase"].value_counts())

selected_nctids = sample_df["nctid"].tolist()
print(f"\nTotal selected NCTIDs: {len(selected_nctids)}")

# ============================================================
# Step 2 & 3: Process each task (filter, encode, predict)
# ============================================================

tasks = [
    {
        "name": "enroll",
        "csv_path": enroll_csv_path,
        "model_path": enroll_model_path,
        "config": FeatureConfig(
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
        ),
        "threshold": 0.6
    },
    {
        "name": "safety",
        "csv_path": safety_csv_path,
        "model_path": safety_model_path,
        "config": FeatureConfig(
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
        ),
        "threshold": 0.9
    },
    {
        "name": "efficacy",
        "csv_path": efficacy_csv_path,
        "model_path": efficacy_model_path,
        "config": FeatureConfig(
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
        ),
        "threshold": 0.85
    }
]

all_results = {}

for task in tasks:
    task_name = task["name"]
    print("\n" + "="*80)
    print(f"Processing Task: {task_name.upper()}")
    print("="*80)
    
    # Step 2a: Filter CSV by selected NCTIDs
    print(f"\n[Step 2a] Filtering {task_name} CSV by selected NCTIDs...")
    task_df = pd.read_csv(task["csv_path"])
    task_filtered = task_df[task_df["nctid"].isin(selected_nctids)]
    print(f"Found {len(task_filtered)} matching trials in {task_name} CSV")
    
    if len(task_filtered) == 0:
        print(f"[WARNING] No matching trials found for {task_name}, skipping...")
        continue
    
    # Save filtered CSV
    filtered_csv_path = os.path.join(outdir, f"{task_name}_test_20.csv")
    task_filtered.to_csv(filtered_csv_path, index=False)
    print(f"Saved filtered CSV to: {filtered_csv_path}")
    
    # Step 2b: Encode filtered CSV
    print(f"\n[Step 2b] Encoding {task_name} test samples...")
    encode_output_dir = os.path.join(encode_base_dir, task_name)
    os.makedirs(encode_output_dir, exist_ok=True)
    
    encoded_pt_path = encode_csv(
        csv_path=filtered_csv_path,
        encode_path=encode_output_dir,
        encode_modules=['core', 'text', 'protocol', 'tabular', 'admet', 'icd', 'dosage'],
        use_trialbench_style=True,
        batch_size=32,
        encode_protocols=True,
        encode_admet=task["config"].use_admet,
        encode_icd=task["config"].use_icd,
        encode_dosage=task["config"].use_dosage,
        smiles_column='smiless',
        icd_column='icdcode',
        dosage_column='dosage',
        verbose=False
    )
    print(f"Encoded data saved to: {encoded_pt_path}")
    
    # Step 3: Load encoded data and predict
    print(f"\n[Step 3] Predicting with {task_name} model...")
    test_X, test_y = test_loader(encoded_pt_path, feature_config=task["config"])
    
    # Get predictions
    pr_auc, y_pred_probs = test_gbdt(
        test_X, 
        test_y, 
        task["model_path"], 
        threshold=task["threshold"], 
        verbose=False
    )
    
    # Step 4: Store results
    all_results[task_name] = {
        "nctids": task_filtered["nctid"].tolist(),
        "actual": test_y.tolist(),
        "predicted_probs": y_pred_probs.tolist(),
        "pr_auc": pr_auc
    }

# ============================================================
# Step 4: Print results for all tasks
# ============================================================
print("\n" + "="*80)
print("FINAL RESULTS: Predicted Probability vs Actual Label")
print("="*80)

for task_name, results in all_results.items():
    print(f"\n{'='*80}")
    print(f"Task: {task_name.upper()}")
    print(f"PR-AUC: {results['pr_auc']:.4f}")
    print(f"{'='*80}")
    print(f"{'NCTID':<15} {'Actual':<10} {'Pred Prob':<12} {'Prediction'}")
    print("-"*80)
    
    for nctid, actual, pred_prob in zip(results["nctids"], results["actual"], results["predicted_probs"]):
        actual_label = "Failure" if actual == 0 else "Success"
        pred_label = "Failure" if pred_prob <= tasks[[t["name"] for t in tasks].index(task_name)]["threshold"] else "Success"
        print(f"{nctid:<15} {actual_label:<10} {pred_prob:<12.4f} {pred_label}")

# Save results to JSON
results_json_path = os.path.join(outdir, "prediction_results.json")
with open(results_json_path, "w") as f:
    json.dump(all_results, f, indent=2)

print(f"\n[✓] Saved all results to: {results_json_path}")
print("="*80)