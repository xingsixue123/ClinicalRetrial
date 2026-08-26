import os
import sys
import subprocess
import json
import torch
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from sentence_transformers import util
from transformers import AutoModel, AutoTokenizer

# --------------------- SETUP ---------------------
torch.manual_seed(0)

# Directories for saving and loading data
disease_risk_raw = "disease_risk_raw"
disease_database_raw = "Disease_Database/raw"
combined_db_path = "combined_disease_database.pt"

os.makedirs(disease_risk_raw, exist_ok=True)
os.makedirs(disease_database_raw, exist_ok=True)

# Hugging Face dataset repo URL
repo_url = "https://huggingface.co/datasets/diseases-risk-factors/qas"
subprocess.run(["git", "clone", repo_url, disease_risk_raw])
git_dir = os.path.join(disease_risk_raw, ".git")
if os.path.exists(git_dir):
    import shutil
    shutil.rmtree(git_dir)

# Load additional dataset
ds = load_dataset("FreedomIntelligence/Disease_Database", "en", cache_dir=disease_database_raw)
data = ds["train"]

# Load MiniLM model and tokenizer
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(device)

# --------------------- ENCODER FUNCTION ---------------------
def miniLM_encoder(text, model, tokenizer, device):
    """Simple MiniLM encoder using sentence-transformers logic."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        model_output = model(**inputs)
    embeddings = model_output.last_hidden_state.mean(dim=1)
    return embeddings.squeeze(0).cpu()

# --------------------- PROCESS AND ENCODE DATA ---------------------
def process_and_encode_disease_risk():
    all_diseases = []
    all_texts = []

    for filename in os.listdir(disease_risk_raw):
        if filename.endswith(".json"):
            file_path = os.path.join(disease_risk_raw, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            disease_name = ", ".join(data.get("disease", {}).get("names", []))
            disease_desc = data.get("disease", {}).get("description", "")
            article_text = data.get("article", {}).get("text", "")
            
            qas_list = data.get("questions", [])
            qas_texts = [
                q.get("text", "") + " " + "; ".join(a.get("text", "") for a in q.get("answers", []))
                for q in qas_list
            ]

            compact_str = " ".join([disease_desc, article_text, " ".join(qas_texts)])
            compact_str = " ".join(compact_str.split())  # remove extra whitespace

            all_diseases.append(disease_name)
            all_texts.append(compact_str)

    print(f"Processed {len(all_diseases)} entries from disease_risk_raw.")

    # Encode all texts
    return encode_texts(all_texts), all_diseases, all_texts

def process_and_encode_disease_database():
    treatment_texts = [t if isinstance(t, str) else ", ".join(t) for t in data["treatment"]]
    disease_names = list(data["disease"])  # Convert to list explicitly
    return encode_texts(treatment_texts), disease_names, treatment_texts




def encode_texts(texts, batch_size=64):
    emb_list = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
        batch = texts[i:i+batch_size]
        batch_embs = [miniLM_encoder(t, model, tokenizer, device).numpy() for t in batch]
        emb_list.append(np.vstack(batch_embs))
    return torch.tensor(np.vstack(emb_list))

def process_and_encode_disease_database():
    treatment_texts = [t if isinstance(t, str) else ", ".join(t) for t in data["treatment"]]
    disease_names = list(data["disease"])  # Convert to list explicitly
    return encode_texts(treatment_texts), disease_names, treatment_texts

# Update the save_combined_database function to include debug prints
def save_combined_database(embeddings1, diseases1, texts1, embeddings2, diseases2, texts2, save_path=combined_db_path):
    # # Debug prints
    # print(f"Type of diseases1: {type(diseases1)}")
    # print(f"Type of diseases2: {type(diseases2)}")
    # print(f"Sample from diseases1: {diseases1[:5]}")
    # print(f"Sample from diseases2: {list(diseases2[:5])}")

    # Ensure both are lists
    diseases2 = list(diseases2)
    
    combined_embeddings = torch.cat([embeddings1, embeddings2], dim=0)
    combined_diseases = diseases1 + diseases2
    combined_texts = texts1 + texts2
    
    torch.save({
        "embeddings": combined_embeddings,
        "disease_names": combined_diseases,
        "texts": combined_texts
    }, save_path)
    print(f"Combined database saved to {save_path}")

# The rest of the code remains unchanged...


# --------------------- RETRIEVAL ---------------------
def retrieve_treatment(query, embeddings, disease_names, texts, top_k=2):
    query_emb = miniLM_encoder(query, model, tokenizer, device).unsqueeze(0)
    scores = util.cos_sim(query_emb, embeddings)[0]
    topk_idx = torch.topk(scores, k=top_k).indices.tolist()
    results = []
    for idx in topk_idx:
        results.append({
            "disease": disease_names[idx],
            "text": texts[idx],
            "score": float(scores[idx])
        })
    return results

if __name__ == "__main__":
    # Process and encode data from both sources
    embeddings1, diseases1, texts1 = process_and_encode_disease_risk()
    embeddings2, diseases2, texts2 = process_and_encode_disease_database()

    # Save combined database
    save_combined_database(embeddings1, diseases1, texts1, embeddings2, diseases2, texts2)

    # "# Load and retrieve examples"
    # combined_db = torch.load(combined_db_path)
    # query = "what is the risk of Hypertriglyceridemia"
    # result = retrieve_treatment(query, combined_db["embeddings"], combined_db["disease_names"], combined_db["texts"])
    # print(result)
