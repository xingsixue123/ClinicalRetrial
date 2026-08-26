import pandas as pd
import json
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
print(f"Project root: {project_root}")

test_all_df_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/merge/all_phases_merged.csv")

enroll_csv_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/split/enroll/all.csv")
safety_csv_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/split/safety/all.csv")
efficacy_csv_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/split/efficacy/all.csv")

df = pd.read_csv(test_all_df_path)

# Allowed failure reasons
allowed = ["poor enrollment", "efficacy", "safety"]

# Filter dataframe
df_filtered = df[df["failure_reason"].isin(allowed)]
print(f"Filtered dataset size: {len(df_filtered)} trials")

# Randomly select 30 trials
sample_df = df_filtered.sample(n=30, random_state=42)

# Group by failure reason
result = {
    reason: group["nctid"].tolist()
    for reason, group in sample_df.groupby("failure_reason")
}

# Save as JSON
outdir = "out/"
os.makedirs(outdir, exist_ok=True)
out_path = os.path.join(outdir, "selected_nctids.json")
with open(out_path, "w") as f:
    json.dump(result, f, indent=2)

print(f"Saved grouped NCTIDs to {out_path}")

# Print statistics
print("\n=== Unique Failure Reasons (count) ===")
print(sample_df["failure_reason"].value_counts())

print("\n=== Trial Phases (count) ===")
print(sample_df["phase"].value_counts())