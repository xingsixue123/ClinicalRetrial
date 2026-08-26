import os
import sys
import pandas as pd
from tqdm import tqdm
import ast
import torch
import json
import glob
from sentence_transformers import util

seed = 0
# Python builtin
torch.manual_seed(seed)
# PyTorch
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# --- path setup ---
cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(os.path.dirname(cwd_path))
sys.path.insert(0, project_root)

FAERS_ABS = os.path.join(project_root, os.path.join(project_root, "data/faers"))
FAERS_CSV_ABS = os.path.join(FAERS_ABS, "out")
FAERS_EMB_ABS = os.path.join(FAERS_ABS, "embs")

if not os.path.exists(FAERS_EMB_ABS):
    os.makedirs(FAERS_EMB_ABS)

from utils.encode_models import miniLM_encoder
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from transformers import AutoTokenizer, AutoModel
model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.to(device)


def test_encoder():
    
    mystr = "The capital of France is Paris."
    encode = miniLM_encoder(mystr, model, tokenizer, device)
    print(encode)

def ensure_list(x):
    """
    Convert x into a proper Python list.
    If x is already a list, return as is.
    If x is a string that looks like a list, parse it.
    If x is a string but not a list, wrap in a list.
    """
    if isinstance(x, list):
        return x
    elif isinstance(x, str):
        x = x.strip()
        if x.startswith("[") and x.endswith("]"):
            try:
                return ast.literal_eval(x)
            except:
                return [x]  # fallback if parsing fails
        else:
            return [x]
    else:
        return []


def construct_clean_text(faers_row):
    """
    row: dict or pandas Series with keys: 'active_substance', 'indication', 'country'
    Returns a concise, clean representation for DPR
    """
    country = faers_row["occurcountry"]
    drug_names = ", ".join(ensure_list(faers_row["activesubstancenames"]))
    disease_names = ", ".join(ensure_list(faers_row["drugindications"]))
    return f"{country}; {drug_names}; {disease_names}"


    

def encode_test():
    
    df = pd.read_csv(f"{FAERS_ABS}/out/1_ADR18Q2_format.csv")
    
    small_texts = []
    indices = []
   
    for idx, row in tqdm(df.iterrows(), total=df.shape[0], desc="Cleaning small texts"):
        text = construct_clean_text(row)
        small_texts.append(text)
        indices.append(idx)  # save original row index
        



    # Encode all small texts with biobert_encoder
    embeddings = []
    for text in tqdm(small_texts, desc="Encoding small texts"):
        emb = miniLM_encoder(text, model, tokenizer, device)
        embeddings.append(emb)

    embeddings = torch.stack(embeddings)  # shape: [num_reports, hidden_dim]
    
    # Save embeddings + indices
    torch.save({
        "embeddings": embeddings,
        "indices": indices
    }, f"{FAERS_EMB_ABS}/small_emb_test.pt")
    
    # Save small_texts + indices as JSON for backup / accuracy check
    small_text_backup = [{"index": idx, "text": text} for idx, text in zip(indices, small_texts)]
    with open(f"{FAERS_EMB_ABS}/small_text_backup.json", "w", encoding="utf-8") as f:
        json.dump(small_text_backup, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(small_texts)} small texts to JSON backup.")


def read_all_faers_csv():

    
    # read
    all_files = sorted(glob.glob(os.path.join(FAERS_CSV_ABS, "*.csv")))

    df_list = []
    for file in all_files:
        print(f"Reading {file} ...")
        df = pd.read_csv(file, dtype=str, encoding="utf-8", on_bad_lines="warn", engine="pyarrow")
        df_list.append(df)

    # ignore_index=True, sort=False
    faers_df = pd.concat(df_list, ignore_index=True, sort=False)
    
    return faers_df

def construct_small_texts(path):
    """
    Construct clean text per row, encode with MiniLM, and save embeddings + JSON backup.
    """
    df = read_all_faers_csv()
    small_texts, indices = [], []

    for idx, row in tqdm(df.iterrows(), total=df.shape[0], desc="Constructing small texts"):
        # Build compact text
        text = construct_clean_text(row)
        small_texts.append(text)
        indices.append(idx)


    # Encode with MiniLM
    embeddings = []
    for text in tqdm(small_texts, desc="Encoding small texts"):
        emb = miniLM_encoder(text, model, tokenizer, device)
        embeddings.append(emb)

    embeddings = torch.stack(embeddings)  # [num_reports, hidden_dim]

    # Save torch file
    torch.save({
        "embeddings": embeddings,
        "indices": indices
    }, os.path.join(path, "faers_small_emb.pt"))

    # Save json backup
    backup = [{"index": idx, "text": text} for idx, text in zip(indices, small_texts)]
    with open(os.path.join(path, "faers_small_text.json"), "w", encoding="utf-8") as f:
        json.dump(backup, f, ensure_ascii=False, indent=2)

    print(f"[FaersDataset] Encoded {len(small_texts)} rows, saved to {path}")
    return embeddings, indices, small_texts


def retrieve_topk(query, top_k=5, subdf_idx=None):
    """
    query: str
    top_k: int
    subdf_idx: list of indices (subset of all_indices)
    """
    
    print(f"Query: {query}")
    
    data = torch.load(f"{FAERS_EMB_ABS}/faers_small_emb.pt")
    all_embeddings = data["embeddings"]
    all_indices = data["indices"]
    
    # Encode query
    query_emb = miniLM_encoder(query, model, tokenizer, device).unsqueeze(0)  # [1, hidden_dim]
    
    # Select subset embeddings
    if subdf_idx is not None:
        # Map subdf_idx to positions in all_indices
        subset_positions = [all_indices.index(i) for i in subdf_idx]
        subset_embeddings = all_embeddings[subset_positions]
        subset_indices = subdf_idx
    else:
        subset_embeddings = all_embeddings
        subset_indices = all_indices
    
    # Compute cosine similarity
    scores = util.cos_sim(query_emb, subset_embeddings)[0]  # [subset_size]
    
    # Get top-k
    topk_scores, topk_pos = torch.topk(scores, k=min(top_k, len(scores)))
    
    # Map back to original row indices
    topk_indices = [subset_indices[i] for i in topk_pos]
    
    return topk_indices, topk_scores


construct_small_texts(FAERS_EMB_ABS)

# # Test
# query = "United States; fluticasone furoate; cough"
# topk_indices, topk_scores = retrieve_topk(query, top_k=5)
# print(topk_indices)
# print(topk_scores)

# # print topk

    



