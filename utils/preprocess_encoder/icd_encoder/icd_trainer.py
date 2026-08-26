"""
icd_train.py - Train ICD encoder on co-occurrence and hierarchy
"""
import torch
import torch.nn as nn
from tqdm import tqdm
from itertools import combinations
import pandas as pd
import ast
import numpy as np
import os
import sys
import pickle

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)
from icd_encoder.icd_encoder import GRAM, build_icdcode2ancestor_dict_from_list

torch.manual_seed(0)
np.random.seed(0)


def load_icd_data_from_csv(
    csv_path,
    icd_column='icdcode',
    save_path=f"{cwd_path}/icd_data/icd_code_lists.pkl"
):
    """
    Load and parse ICD codes from clinical trial CSV.
    Automatically saves parsed result to file for future loading.

    Returns:
        icd_set: List[List[str]] - Flattened ICD codes per trial
    """
    print(f"Loading ICD data from {csv_path}...")

    # Auto-determine save path if not given
    if save_path is None:
        base_dir = os.path.dirname(csv_path)
        save_path = os.path.join(base_dir, "icd_code_lists.pkl")

    # If cache exists, load directly
    if os.path.exists(save_path):
        print(f"Found cached ICD set at {save_path}, loading...")
        with open(save_path, "rb") as f:
            icd_set = pickle.load(f)
        print(f"Loaded {len(icd_set)} trials from cached file.")
        return icd_set

    # Otherwise parse CSV
    all_trial_df = pd.read_csv(csv_path)
    print(f"Total rows: {len(all_trial_df)}")

    icd_set = []

    for row_icd in all_trial_df[icd_column]:
        if pd.isna(row_icd):
            continue

        try:
            outer_list = ast.literal_eval(row_icd)
            flattened = []

            for inner in outer_list:
                if isinstance(inner, str) and inner.startswith("["):
                    inner_list = ast.literal_eval(inner)
                    flattened.extend(inner_list)
                elif isinstance(inner, list):
                    flattened.extend(inner)
                else:
                    flattened.append(inner)

            clean_codes = [c for c in flattened if c != 'None' and c != '']
            if len(clean_codes) > 0:
                icd_set.append(clean_codes)

        except Exception:
            continue

    print(f"Valid trials with ICD codes: {len(icd_set)}")

    # Stats
    all_codes = set()
    for codes in icd_set:
        all_codes.update(codes)

    code_counts = [len(codes) for codes in icd_set]
    print(f"Unique ICD codes: {len(all_codes)}")
    print(f"Avg codes per trial: {np.mean(code_counts):.1f}")
    print(f"Min codes per trial: {min(code_counts)}")
    print(f"Max codes per trial: {max(code_counts)}")

    # Save to pickle for next time
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(icd_set, f)

    print(f"✅ ICD set saved to {save_path}")
    return icd_set

def read_icd_set(path=f"{cwd_path}/icd_data/icd_code_lists.pkl"):
    """
    Load a pre-parsed ICD set saved by `load_icd_data_from_csv`.
    Behaves identically to load_icd_data_from_csv return.

    Args:
        path (str): Path to saved pickle file (.pkl)

    Returns:
        List[List[str]] - Flattened ICD codes per trial
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"ICD set file not found at: {path}")

    print(f"Loading ICD set from {path}...")
    with open(path, "rb") as f:
        icd_set = pickle.load(f)

    print(f"Loaded {len(icd_set)} trials from file.")
    return icd_set


def evaluate_embeddings(gram_model, icd_code_lists, icdcode2ancestor, device):
    """
    Evaluate embedding quality using co-occurrence and hierarchy metrics
    
    Returns:
        dict with metrics: co_occurrence_sim, hierarchy_sim, embedding_variance
    """
    gram_model.eval()
    
    co_occur_sims = []
    hierarchy_sims = []
    
    # Sample for efficiency
    sample_size = min(500, len(icd_code_lists))
    sampled_trials = np.random.choice(len(icd_code_lists), sample_size, replace=False)
    
    with torch.no_grad():
        # Metric 1: Co-occurrence similarity (codes in same trial)
        for idx in sampled_trials:
            icd_codes = icd_code_lists[idx]
            if len(icd_codes) < 2:
                continue
            
            valid_pairs = [(c1, c2) for c1, c2 in combinations(icd_codes, 2) 
                          if c1 in gram_model.code2index and c2 in gram_model.code2index]
            
            if len(valid_pairs) > 5:
                valid_pairs = valid_pairs[:5]  # Limit pairs per trial
            
            for code1, code2 in valid_pairs:
                emb1 = gram_model.forward_code_lst([code1])
                emb2 = gram_model.forward_code_lst([code2])
                sim = torch.cosine_similarity(emb1, emb2, dim=1).item()
                co_occur_sims.append(sim)
        
        # Metric 2: Hierarchy similarity (child-parent)
        hierarchy_sample = list(icdcode2ancestor.items())[:500]
        for code, ancestors in hierarchy_sample:
            if code not in gram_model.code2index or not ancestors:
                continue
            
            parent = ancestors[0]
            if parent not in gram_model.code2index:
                continue
            
            code_emb = gram_model.forward_code_lst([code])
            parent_emb = gram_model.forward_code_lst([parent])
            sim = torch.cosine_similarity(code_emb, parent_emb, dim=1).item()
            hierarchy_sims.append(sim)
        
        # Metric 3: Embedding variance (avoid collapse)
        all_embeddings = []
        sample_codes = list(gram_model.code2index.keys())[:1000]
        for code in sample_codes:
            emb = gram_model.forward_code_lst([code])
            all_embeddings.append(emb.cpu().numpy())
        
        all_embeddings = np.vstack(all_embeddings)
        embedding_var = np.var(all_embeddings)
    
    gram_model.train()
    
    return {
        'co_occurrence_sim': np.mean(co_occur_sims) if co_occur_sims else 0.0,
        'hierarchy_sim': np.mean(hierarchy_sims) if hierarchy_sims else 0.0,
        'embedding_variance': embedding_var,
        'n_co_occur_pairs': len(co_occur_sims),
        'n_hierarchy_pairs': len(hierarchy_sims)
    }


def train_icd_encoder(
    icd_code_lists,
    embedding_dim=50,
    epochs=20,
    lr=1e-3,
    device='cuda',
    save_path='icd_pretrained.pt',
    patience=5,
    min_delta=1e-4,
    batch_size=256,
    max_pairs_per_trial=20,
    accumulation_steps=4
):
    """
    Train ICD encoder using co-occurrence and hierarchy with early stopping
    
    Args:
        icd_code_lists: List[List[str]] - Flattened ICD codes per trial
        embedding_dim: Embedding dimension
        epochs: Maximum training epochs
        lr: Learning rate
        device: 'cuda' or 'cpu'
        save_path: Where to save trained encoder
        patience: Early stopping patience (epochs without improvement)
        min_delta: Minimum change to qualify as improvement
        batch_size: Number of pairs to process in a batch
        max_pairs_per_trial: Maximum pairs to sample per trial (avoid quadratic explosion)
        accumulation_steps: Gradient accumulation steps
    """
    device = device if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # 1. Collect all unique codes
    print("\nStep 1: Building ICD vocabulary...")
    all_codes = set()
    for codes in icd_code_lists:
        all_codes.update(codes)
    
    print(f"  Total unique codes: {len(all_codes)}")
    
    # 2. Build hierarchy
    print("\nStep 2: Building ICD hierarchy...")
    icdcode2ancestor = build_icdcode2ancestor_dict_from_list(list(all_codes))
    
    # Show examples
    print("\n  Example hierarchies:")
    for code in list(all_codes)[:5]:
        ancestors = icdcode2ancestor.get(code, [])
        print(f"    {code} → {ancestors}")
    
    # 3. Initialize GRAM
    print(f"\nStep 3: Initializing GRAM encoder (embedding_dim={embedding_dim})...")
    gram_model = GRAM(
        embedding_dim=embedding_dim,
        icdcode2ancestor=icdcode2ancestor,
        device=device
    )
    
    print(f"  Vocabulary size: {gram_model.code_num}")
    
    # Save initial random encoder
    initial_save_path = save_path.replace('.pt', '_initial.pt')
    gram_model.save(initial_save_path)
    print(f"Initial (random) encoder saved to: {initial_save_path}")
    
    # 4. Training setup
    optimizer = torch.optim.Adam(gram_model.parameters(), lr=lr)
    loss_fn = nn.CosineEmbeddingLoss()
    
    # Early stopping setup
    best_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    best_model_state = None
    
    # Prepare training pairs ONCE (huge speedup)
    print(f"\nPreparing training pairs (max {max_pairs_per_trial} per trial)...")
    co_occur_pairs = []
    for icd_codes in tqdm(icd_code_lists, desc="Building co-occurrence pairs"):
        if len(icd_codes) < 2:
            continue
        
        valid_codes = [c for c in icd_codes if c in gram_model.code2index]
        if len(valid_codes) < 2:
            continue
        
        # Sample pairs to avoid quadratic explosion
        all_pairs = list(combinations(valid_codes, 2))
        if len(all_pairs) > max_pairs_per_trial:
            sampled_pairs = np.random.choice(len(all_pairs), max_pairs_per_trial, replace=False)
            all_pairs = [all_pairs[i] for i in sampled_pairs]
        
        co_occur_pairs.extend(all_pairs)
    
    print(f"Total co-occurrence pairs: {len(co_occur_pairs):,}")
    
    # Prepare hierarchy pairs ONCE
    hierarchy_pairs = []
    for code, ancestors in icdcode2ancestor.items():
        if code not in gram_model.code2index or not ancestors:
            continue
        
        parent = ancestors[0]
        if parent in gram_model.code2index:
            hierarchy_pairs.append((code, parent))
    
    print(f"Total hierarchy pairs: {len(hierarchy_pairs):,}")
    
    # 5. Training loop
    print(f"\nStep 4: Training for up to {epochs} epochs (patience={patience})...")
    print(f"  Batch size: {batch_size}, Accumulation steps: {accumulation_steps}")
    print("="*70)
    
    for epoch in range(epochs):
        gram_model.train()
        total_loss = 0
        count = 0
        
        # Shuffle pairs each epoch
        np.random.shuffle(co_occur_pairs)
        np.random.shuffle(hierarchy_pairs)
        
        # Combine all pairs for this epoch
        all_pairs = co_occur_pairs + hierarchy_pairs
        n_batches = len(all_pairs) // batch_size
        
        optimizer.zero_grad()
        
        # Batch processing with progress bar
        pbar = tqdm(range(n_batches), desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch_idx in pbar:
            start_idx = batch_idx * batch_size
            end_idx = start_idx + batch_size
            batch_pairs = all_pairs[start_idx:end_idx]
            
            # Get all codes in batch
            codes1 = [pair[0] for pair in batch_pairs]
            codes2 = [pair[1] for pair in batch_pairs]
            
            # Forward pass (batched)
            emb1 = gram_model.forward_code_lst(codes1)
            emb2 = gram_model.forward_code_lst(codes2)
            
            # Target (all similar)
            target = torch.ones(len(batch_pairs)).to(device)
            
            # Compute loss
            loss = loss_fn(emb1, emb2, target)
            loss = loss / accumulation_steps  # Scale loss for accumulation
            loss.backward()
            
            # Update weights every accumulation_steps
            if (batch_idx + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            
            total_loss += loss.item() * accumulation_steps
            count += len(batch_pairs)
            
            # Update progress bar
            if batch_idx % 100 == 0:
                pbar.set_postfix({'loss': f'{total_loss/count:.4f}'})
        
        # Final optimizer step if there are remaining gradients
        if n_batches % accumulation_steps != 0:
            optimizer.step()
            optimizer.zero_grad()
        
        avg_loss = total_loss / count if count > 0 else 0
        
        # Evaluate embedding quality
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{epochs} Summary:")
        print(f"  Training Loss: {avg_loss:.4f}")
        
        metrics = evaluate_embeddings(gram_model, icd_code_lists, icdcode2ancestor, device)
        print(f"  Co-occurrence Similarity: {metrics['co_occurrence_sim']:.4f} (n={metrics['n_co_occur_pairs']})")
        print(f"  Hierarchy Similarity: {metrics['hierarchy_sim']:.4f} (n={metrics['n_hierarchy_pairs']})")
        print(f"  Embedding Variance: {metrics['embedding_variance']:.4f}")
        
        # Early stopping check
        if avg_loss < best_loss - min_delta:
            print(f"  ✅ New best loss! (improved by {best_loss - avg_loss:.4f})")
            best_loss = avg_loss
            best_epoch = epoch + 1
            patience_counter = 0
            # Save best model state
            best_model_state = gram_model.state_dict().copy()
        else:
            patience_counter += 1
            print(f"  ⚠️  No improvement (patience: {patience_counter}/{patience})")
            
            if patience_counter >= patience:
                print(f"\n{'='*70}")
                print(f"Early stopping triggered at epoch {epoch+1}")
                print(f"Best loss: {best_loss:.4f} at epoch {best_epoch}")
                print(f"{'='*70}")
                break
        
        print(f"{'='*70}\n")
    
    # 6. Restore best model
    if best_model_state is not None:
        print(f"Restoring best model from epoch {best_epoch}...")
        gram_model.load_state_dict(best_model_state)
    
    # 7. Save
    print(f"\nStep 5: Saving trained encoder...")
    gram_model.save(save_path)
    
    print("="*70)
    print("✅ ICD ENCODER TRAINING COMPLETE!")
    print(f"Initial (random) encoder: {save_path.replace('.pt', '_initial.pt')}")
    print(f"Trained encoder: {save_path}")
    print(f"   - Best epoch: {best_epoch}")
    print(f"   - Best loss: {best_loss:.4f}")
    print(f"   - Vocabulary: {gram_model.code_num} codes")
    print(f"   - Embedding dim: {embedding_dim}")
    print("="*70)
    
    return gram_model


# if __name__ == "__main__":
#     print("="*70)
#     print("ICD ENCODER PRETRAINING")
#     print("="*70)
    
#     # # 1. Load ICD data
#     # icd_code_lists = load_icd_data_from_csv(
#     #     csv_path='/home/sxing/project/fr_dataset_xing/icd_encoder/all_phases_merged.csv',
#     #     icd_column='icdcode'
#     # )
    
#     icd_code_lists = read_icd_set()
    
#     # 2. Train encoder
#     trained_gram = train_icd_encoder(
#         icd_code_lists=icd_code_lists,
#         embedding_dim=100,
#         epochs=100,
#         lr=1e-3,
#         device='cuda',
#         save_path='icd_encoder.pt',
#         patience=3,
#         min_delta=1e-4,
#         batch_size=32,           # Process 32 pairs at once
#         max_pairs_per_trial=20,   # Limit pairs per trial
#         accumulation_steps=4      # Accumulate gradients over 4 batches
#     )