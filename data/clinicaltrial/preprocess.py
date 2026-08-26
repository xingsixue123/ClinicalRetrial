import os
import sys
import argparse
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from utils.datasplit import split_csv, expand_by_label, merge_train_test
from utils.csv2encode import encode_csv
from utils.extraction.age_extraction import add_age_columns
from utils.extraction.trial_info_extraction import add_trial_info_columns


# CONFIG
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_DIR = os.path.join(SCRIPT_DIR, "raw/trial-failure-reason-identification")
SAVE_DIR = os.path.join(SCRIPT_DIR, "csv/trial-failure-reason-identification")
MERGE_DIR = os.path.join(SAVE_DIR, "merge")
PREPROCESS_DIR = os.path.join(SAVE_DIR, "preprocess")
SPLIT_DIR = os.path.join(SAVE_DIR, "split")
ENCODE_DIR = os.path.join(SCRIPT_DIR, "encodings")

LABELS = ["enroll", "safety", "efficacy"]


def extract_additional_features(df, verbose=True):
    """
    Extract additional features: age information + trial information
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f">>> Extracting Additional Features")
        print(f"{'='*60}")
    
    if verbose:
        print(f"\n[Step 1/2] Extracting age-related information...")
    df = add_age_columns(df)
    if verbose:
        print(f"[✓] Age information extracted")
    
    if verbose:
        print(f"\n[Step 2/2] Extracting trial information from XML files...")
    df = add_trial_info_columns(df, nctid_column='nctid', verbose=verbose)
    if verbose:
        print(f"[✓] Trial information extracted")
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"[✓] Additional features extraction completed")
        print(f"{'='*60}\n")
    
    return df


def merge_csv(phase, mode):
    """
    Simple merge of x and y CSV files for a single phase
    """
    input_dir = os.path.join(BASE_DIR, phase)
    os.makedirs(MERGE_DIR, exist_ok=True)

    x_path = os.path.join(input_dir, f"{mode}_x.csv")
    y_path = os.path.join(input_dir, f"{mode}_y.csv")

    if not os.path.exists(x_path) or not os.path.exists(y_path):
        raise FileNotFoundError(f"❌ Missing {x_path} or {y_path}")

    df_x = pd.read_csv(x_path)
    df_y = pd.read_csv(y_path)

    # Standardize first column name to nctid
    if df_x.columns[0].startswith("Unnamed") or df_x.columns[0] == "":
        df_x.rename(columns={df_x.columns[0]: "nctid"}, inplace=True)
    if df_y.columns[0].startswith("Unnamed") or df_y.columns[0] == "":
        df_y.rename(columns={df_y.columns[0]: "nctid"}, inplace=True)

    print(f"[INFO] {mode}_x shape: {df_x.shape}")
    print(f"[INFO] {mode}_y shape: {df_y.shape}")

    # Merge
    merged = pd.merge(df_x, df_y, on="nctid", how="inner")
    
    # Process failure_reason column
    if "failure_reason" in merged.columns:
        merged["failure_reason"] = merged["failure_reason"].apply(
            lambda x: x.strip().lower() if isinstance(x, str) else x
        )
        print(f"[INFO] Standardized failure_reason column")
    
    # Feature extraction
    merged = extract_additional_features(merged, verbose=True)
    
    # Save
    merged_out = os.path.join(MERGE_DIR, f"{phase}_{mode}_merged.csv")
    merged.to_csv(merged_out, index=False)

    print(f"\n[✓] Merged CSV saved to {merged_out}, total rows: {len(merged)}")
    print(f"[INFO] Columns ({len(merged.columns)}): {merged.columns.tolist()}\n")
    
    return merged


def merge_by_trialbench_style():
    """
    TrialBench style data merging
    
    Strategy:
    1. Merge train and test separately for all Phases
    2. Extract features for train_all and test_all separately
    3. Do not perform random re-split, preserve original train/test split
    4. Save all_phases_merged.csv containing ALL nctids with ALL columns
    
    Returns:
        train_all_df: Train data merged from all Phases
        test_all_df: Test data merged from all Phases
    """
    phases = ["Phase1", "Phase2", "Phase3", "Phase4"]
    
    train_dfs = []
    test_dfs = []
    
    print("="*80)
    print(">>> TrialBench Style Merging: Preserving Original Train/Test Split")
    print("="*80)
    print()
    
    # Step 1: Collect all train and test separately
    for phase in phases:
        print(f"[INFO] Loading {phase} ...")
        
        for mode, df_list in [("train", train_dfs), ("test", test_dfs)]:
            try:
                input_dir = os.path.join(BASE_DIR, phase)
                x_path = os.path.join(input_dir, f"{mode}_x.csv")
                y_path = os.path.join(input_dir, f"{mode}_y.csv")

                if not os.path.exists(x_path) or not os.path.exists(y_path):
                    print(f"[WARN] {phase} [{mode}] files not found, skipping...")
                    continue

                df_x = pd.read_csv(x_path)
                df_y = pd.read_csv(y_path)

                # Standardize column names
                if df_x.columns[0].startswith("Unnamed") or df_x.columns[0] == "":
                    df_x.rename(columns={df_x.columns[0]: "nctid"}, inplace=True)
                if df_y.columns[0].startswith("Unnamed") or df_y.columns[0] == "":
                    df_y.rename(columns={df_y.columns[0]: "nctid"}, inplace=True)

                # Merge x and y
                merged = pd.merge(df_x, df_y, on="nctid", how="inner")
                
                # Standardize failure_reason
                if "failure_reason" in merged.columns:
                    merged["failure_reason"] = merged["failure_reason"].apply(
                        lambda x: x.strip().lower() if isinstance(x, str) else x
                    )
                
                df_list.append(merged)
                print(f"  [✓] {phase} [{mode}] loaded: {len(merged)} rows")
                
            except Exception as e:
                print(f"  [ERROR] Failed to load {phase} [{mode}]: {e}")
                continue
        
        print()
    
    # Step 2: Merge all train data
    print(f"\n{'='*80}")
    print(f">>> Merging All Train Data")
    print(f"{'='*80}\n")
    
    if train_dfs:
        train_all_df = pd.concat(train_dfs, ignore_index=True)
        print(f"[✓] Total train rows before feature extraction: {len(train_all_df)}")
        
        # Feature extraction
        train_all_df = extract_additional_features(train_all_df, verbose=True)
        
        # Save
        train_all_path = os.path.join(MERGE_DIR, "trialbench_train_all.csv")
        train_all_df.to_csv(train_all_path, index=False)
        print(f"[✓] Train (all phases) saved to {train_all_path}")
    else:
        train_all_df = pd.DataFrame()
        print("[ERROR] No train data found!")
    
    # Step 3: Merge all test data
    print(f"\n{'='*80}")
    print(f">>> Merging All Test Data")
    print(f"{'='*80}\n")
    
    if test_dfs:
        test_all_df = pd.concat(test_dfs, ignore_index=True)
        print(f"[✓] Total test rows before feature extraction: {len(test_all_df)}")
        
        # Feature extraction
        test_all_df = extract_additional_features(test_all_df, verbose=True)
        
        # Save
        test_all_path = os.path.join(MERGE_DIR, "trialbench_test_all.csv")
        test_all_df.to_csv(test_all_path, index=False)
        print(f"[✓] Test (all phases) saved to {test_all_path}")
    else:
        test_all_df = pd.DataFrame()
        print("[ERROR] No test data found!")
    
    # Step 4: Create all_phases_merged.csv (union of train + test)
    print(f"\n{'='*80}")
    print(f">>> Creating All Phases Merged File (Train + Test Union)")
    print(f"{'='*80}\n")
    
    if len(train_all_df) > 0 and len(test_all_df) > 0:
        # Concatenate train and test
        all_phases_merged = pd.concat([train_all_df, test_all_df], ignore_index=True)
        
        # Remove duplicates if any (based on nctid)
        original_len = len(all_phases_merged)
        all_phases_merged = all_phases_merged.drop_duplicates(subset=['nctid'], keep='first')
        duplicates_removed = original_len - len(all_phases_merged)
        
        if duplicates_removed > 0:
            print(f"[INFO] Removed {duplicates_removed} duplicate nctids")
        
        # Save all_phases_merged.csv
        all_phases_merged_path = os.path.join(MERGE_DIR, "all_phases_merged.csv")
        all_phases_merged.to_csv(all_phases_merged_path, index=False)
        
        print(f"[✓] All phases merged file created")
        print(f"    Path: {all_phases_merged_path}")
        print(f"    Total unique nctids: {len(all_phases_merged)}")
        print(f"    Total columns: {len(all_phases_merged.columns)}")
        print(f"    Columns: {all_phases_merged.columns.tolist()}")
        
        # Verify coverage
        train_nctids = set(train_all_df['nctid'])
        test_nctids = set(test_all_df['nctid'])
        merged_nctids = set(all_phases_merged['nctid'])
        
        print(f"\n[Verification]")
        print(f"  Train nctids: {len(train_nctids)}")
        print(f"  Test nctids: {len(test_nctids)}")
        print(f"  Merged nctids: {len(merged_nctids)}")
        print(f"  Train ∪ Test: {len(train_nctids | test_nctids)}")
        
        if merged_nctids == (train_nctids | test_nctids):
            print(f"  ✓ All nctids from train and test are included in merged file")
        else:
            missing = (train_nctids | test_nctids) - merged_nctids
            print(f"  ✗ Warning: {len(missing)} nctids missing from merged file")
    else:
        print("[ERROR] Cannot create all_phases_merged.csv - missing train or test data")
    
    print(f"\n{'='*80}")
    print(f"[✓] TrialBench Style Merge Completed")
    print(f"    Train samples: {len(train_all_df)}")
    print(f"    Test samples: {len(test_all_df)}")
    print(f"{'='*80}\n")
    
    return train_all_df, test_all_df


def merge_all_phases_random():
    """
    Original random merge logic: merge all Phase data then randomly split
    """
    phases = ["Phase1", "Phase2", "Phase3", "Phase4"]
    modes = ["train", "test"]
    merged_all = []

    print("="*80)
    print(">>> Random Style Merging: All Data Then Random Split")
    print("="*80)
    print()

    # Merge all data
    for phase in phases:
        for mode in modes:
            try:
                print(f"[INFO] Loading {phase} [{mode}] ...")
                
                input_dir = os.path.join(BASE_DIR, phase)
                x_path = os.path.join(input_dir, f"{mode}_x.csv")
                y_path = os.path.join(input_dir, f"{mode}_y.csv")

                if not os.path.exists(x_path) or not os.path.exists(y_path):
                    print(f"[WARN] Skipped {phase} [{mode}] — files not found\n")
                    continue

                df_x = pd.read_csv(x_path)
                df_y = pd.read_csv(y_path)

                # Standardize column names
                if df_x.columns[0].startswith("Unnamed") or df_x.columns[0] == "":
                    df_x.rename(columns={df_x.columns[0]: "nctid"}, inplace=True)
                if df_y.columns[0].startswith("Unnamed") or df_y.columns[0] == "":
                    df_y.rename(columns={df_y.columns[0]: "nctid"}, inplace=True)

                # Merge
                merged = pd.merge(df_x, df_y, on="nctid", how="inner")
                
                # Standardize failure_reason
                if "failure_reason" in merged.columns:
                    merged["failure_reason"] = merged["failure_reason"].apply(
                        lambda x: x.strip().lower() if isinstance(x, str) else x
                    )
                
                merged_all.append(merged)
                print(f"[✓] {phase} [{mode}] loaded: {len(merged)} rows\n")
                
            except Exception as e:
                print(f"[ERROR] Failed to load {phase} [{mode}]: {e}\n")
                continue

    # Merge all data
    if merged_all:
        print(f"\n{'='*80}")
        print(f">>> Concatenating all phases...")
        print(f"{'='*80}\n")
        
        final_merged_df = pd.concat(merged_all, ignore_index=True)
        print(f"[✓] Total rows before feature extraction: {len(final_merged_df)}")
        
        # Unified feature extraction
        final_merged_df = extract_additional_features(final_merged_df, verbose=True)
        
        # Save
        final_merged_out = os.path.join(MERGE_DIR, "random_all_phases_merged.csv")
        final_merged_df.to_csv(final_merged_out, index=False)
        
        print(f"\n{'='*80}")
        print(f"[✓] All phases merged -> {final_merged_out}")
        print(f"    Total rows: {len(final_merged_df)}")
        print(f"{'='*80}\n")
    else:
        final_merged_df = pd.DataFrame()
        print("[ERROR] No data merged!")

    return final_merged_df


def split_by_label(df, split_method="rand", train_df=None, test_df=None, 
                   use_trialbench_style=True):
    """
    Split data by label and encode
    
    Args:
        df: Merged DataFrame (used for random mode)
        split_method: "rand" or "trialbench"
        train_df: Training set DataFrame for TrialBench mode
        test_df: Test set DataFrame for TrialBench mode
        use_trialbench_style: Whether to encode text_features
    """
    print(f"\n{'='*80}")
    print(f">>> Split Method: {split_method.upper()}")
    print(f"{'='*80}\n")
    
    for key in LABELS:
        print(f"\n{'='*60}")
        print(f">>> Processing Label: {key.upper()}")
        print(f"{'='*60}\n")
        
        preprocess_key_dir = os.path.join(PREPROCESS_DIR, key)
        split_key_dir = os.path.join(SPLIT_DIR, key)
        
        os.makedirs(preprocess_key_dir, exist_ok=True)
        os.makedirs(split_key_dir, exist_ok=True)

        if split_method == "rand":
            # Original random split logic
            df_expanded = expand_by_label(df, LABELS)
            sub = df_expanded[df_expanded["label_type"] == key].copy()
            
            # Remove temporary column
            if "label_type" in sub.columns:
                sub.drop(columns=["label_type"], inplace=True)

            out_path = os.path.join(preprocess_key_dir, "filtered.csv")
            sub.to_csv(out_path, index=False)
            print(f"[✓] {key} samples saved to {out_path} ({len(sub)} rows)")

            # 20/80 train/test split
            split_csv(out_path, split_key_dir)
            print(f"[✓] {key} train/test split (random 20/80) saved under {split_key_dir}/")
            
        elif split_method == "trialbench":
            # TrialBench style: preserve original split
            if train_df is None or test_df is None:
                raise ValueError("TrialBench mode requires train_df and test_df!")
            
            # Expand labels for train and test separately
            train_expanded = expand_by_label(train_df, LABELS)
            test_expanded = expand_by_label(test_df, LABELS)
            
            train_sub = train_expanded[train_expanded["label_type"] == key].copy()
            test_sub = test_expanded[test_expanded["label_type"] == key].copy()
            
            # Remove temporary column
            if "label_type" in train_sub.columns:
                train_sub.drop(columns=["label_type"], inplace=True)
            if "label_type" in test_sub.columns:
                test_sub.drop(columns=["label_type"], inplace=True)
            
            # Save to split_key_dir
            print(f"[INFO] Using TrialBench split (preserving original train/test)")
            merge_train_test(train_sub, test_sub, split_key_dir, save_debug=True)
            print(f"[✓] {key} train/test (TrialBench style) saved under {split_key_dir}/")
            
            # NEW: Create all.csv (train + test union) for better reading
            print(f"\n[INFO] Creating all.csv for {key}...")
            all_df = pd.concat([train_sub, test_sub], ignore_index=True)
            
            # Remove duplicates if any
            original_len = len(all_df)
            all_df = all_df.drop_duplicates(subset=['nctid'], keep='first')
            duplicates_removed = original_len - len(all_df)
            
            if duplicates_removed > 0:
                print(f"[INFO] Removed {duplicates_removed} duplicate nctids from all.csv")
            
            all_csv_path = os.path.join(split_key_dir, "all.csv")
            all_df.to_csv(all_csv_path, index=False)
            
            print(f"[✓] {key} all.csv created: {len(all_df)} rows")
            print(f"    Path: {all_csv_path}")
            print(f"    Train samples: {len(train_sub)}")
            print(f"    Test samples: {len(test_sub)}")
            print(f"    Union samples: {len(all_df)}")
        
        else:
            raise ValueError(f"Unknown split_method: {split_method}")

        # Encoding (skip all.csv, only encode train and test)
        for split_name in ["train", "test"]:
            csv_path = os.path.join(split_key_dir, f"{split_name}.csv")
            if os.path.exists(csv_path):
                encode_path = os.path.join(ENCODE_DIR, key)
                
                print(f"\n[INFO] Encoding {csv_path}...")
                encode_csv(
                    csv_path, 
                    encode_path, 
                    use_trialbench_style=use_trialbench_style
                )
                print(f"[✓] Encoded -> {encode_path}/{split_name}.pt")
            else:
                print(f"[WARN] {csv_path} not found, skip encoding.")
        
        print()


# MAIN ENTRY
if __name__ == "__main__":
    # Ensure directories exist
    for d in [BASE_DIR, SAVE_DIR, MERGE_DIR, PREPROCESS_DIR, SPLIT_DIR, ENCODE_DIR]:
        os.makedirs(d, exist_ok=True)

    # Parameter configuration
    parser = argparse.ArgumentParser(description="TrialBench-style Preprocessing Pipeline")
    parser.add_argument(
        "--split_method",
        type=str,
        default="trialbench",
        choices=["rand", "trialbench"],
        help="Data split method: 'rand' (random 80/20) or 'trialbench' (preserve original split)"
    )
    parser.add_argument(
        "--use_trialbench_encoding",
        action="store_true",
        default=True,
        help="Use TrialBench-style text encoding"
    )
    parser.add_argument(
        "--encode_modules",
        type=str,
        nargs='+',
        default='all',
        choices=['core', 'text', 'protocol', 'tabular', 'admet', 'icd', 'dosage', 'all'],
        help="Specify which modules to re-encode. Default: all modules. Example: --encode_modules admet icd dosage"
    )
    
    args = parser.parse_args()
    
    # Process encode_modules parameter
    if args.encode_modules and 'all' in args.encode_modules:
        args.encode_modules = None  # None means encode all modules
    
    print("="*80)
    print(">>> Clinical Trial Preprocessing Pipeline")
    print("="*80)
    print(f"[CONFIG] Split method: {args.split_method}")
    print(f"[CONFIG] TrialBench encoding: {args.use_trialbench_encoding}")
    
    from utils.preprocess_encoder.tabular_encoder import TABULAR_CONFIG
    print(f"[CONFIG] Tabular encoding: {TABULAR_CONFIG.ENABLE_TABULAR}")
    if TABULAR_CONFIG.ENABLE_TABULAR:
        print(f"  - Include MaskingType: {TABULAR_CONFIG.INCLUDE_MASKING}")
        print(f"  - Include ipd_info_type: {TABULAR_CONFIG.INCLUDE_IPD}")
    print()

    # Choose different flow based on split_method
    if args.split_method == "rand":
        # Original logic: merge all data, then randomly split
        merged = merge_all_phases_random()
        
        if len(merged) > 0:
            split_by_label(
                df=merged, 
                split_method="rand",
                use_trialbench_style=args.use_trialbench_encoding
            )
        else:
            print("[ERROR] No data to process!")
            
    elif args.split_method == "trialbench":
        # TrialBench style: preserve original train/test split
        train_all, test_all = merge_by_trialbench_style()
        
        if len(train_all) > 0 and len(test_all) > 0:
            split_by_label(
                df=None,  # Not used
                split_method="trialbench",
                train_df=train_all,
                test_df=test_all,
                use_trialbench_style=args.use_trialbench_encoding
            )
        else:
            print("[ERROR] No data to process!")
    
    print("="*80)
    print("[✓] Full preprocessing pipeline completed successfully!")
    print("="*80)