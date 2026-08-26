# "pubmed_search_tool.py"

# 30 seconds loading searcher
# fast pmid search 0.01 seconds
# semantic search 10 seconds

# quant = False, takes 80GB memory
# quant = True, takes 5GB memory

import os
import sqlite3
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import sys
import torch
from tqdm import tqdm
import time
import gc

# Environment setup
os.environ['TRANSFORMERS_OFFLINE'] = '0'
os.environ['HF_HUB_ENABLE_UNSAFE_LOADING'] = '1'

# Python builtin
seed = 0
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(os.path.dirname(cwd_path))
sys.path.insert(0, project_root)




class PubMedSearcher:
    
    def __init__(self, use_gpu=True, quantize=False, pq_m=64, pq_bits=8):
        """
        Initialize PubMed searcher.
        
        Args:
            db_path: Path to SQLite database
            embeddings_dir: Directory containing embeddings and index
            use_gpu: Use GPU for search if available
            quantize: Compress index with Product Quantization (reduces memory 8-10x)
            pq_m: Number of subquantizers (default 64, must divide dimension 768)
            pq_bits: Bits per subquantizer (default 8)
        """
        embeddings_dir = os.path.join(project_root, "data/pubmed/embeddings")
        db_path = os.path.join(project_root, "data/pubmed/pubmed.db")
        
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        
        device = 'cuda' if use_gpu else 'cpu'
        self.model = SentenceTransformer(
            'pritamdeka/S-PubMedBert-MS-MARCO', 
            device=device
        )
        if use_gpu:
            self.model = self.model.half()
            
        
        
        # Load FAISS index
        index_path = os.path.join(embeddings_dir, 'faiss_index.bin')
        quantized_path = os.path.join(embeddings_dir, f'faiss_index_pq_m{pq_m}_b{pq_bits}.bin')
        
        if quantize:
            # Check if pre-built quantized index exists
            if os.path.exists(quantized_path):
                print(f"Loading pre-built quantized index from {quantized_path}...")
                self.index = faiss.read_index(quantized_path)
                print(f"Quantized index loaded: {self.index.ntotal:,} vectors")
                print(f"Memory usage: ~{self.index.ntotal * pq_m * pq_bits // 8 / 1e9:.2f} GB")
            else:
                print(f"Building quantized index (PQ: m={pq_m}, bits={pq_bits})...")
                print("This will take 10-15 minutes but only happens once...")
                
                # Load original index
                print("Loading original index...")
                original_index = faiss.read_index(index_path)
                
                # Get index info
                dim = original_index.d
                n_vectors = original_index.ntotal
                
                # Create quantized index
                quantizer = faiss.IndexFlatIP(dim)
                nlist = 4096  # Number of clusters
                self.index = faiss.IndexIVFPQ(quantizer, dim, nlist, pq_m, pq_bits, faiss.METRIC_INNER_PRODUCT)
                
                print(f"Training quantized index on {min(100000, n_vectors)} samples...")
                # Get training samples from original index
                train_size = min(100000, n_vectors)
                train_vectors = np.zeros((train_size, dim), dtype='float32')
                for i in tqdm(range(train_size), desc="Extracting training samples"):
                    train_vectors[i] = original_index.reconstruct(i)
                
                self.index.train(train_vectors)
                del train_vectors
                gc.collect()
                
                print(f"Transferring {n_vectors:,} vectors to quantized index...")
                # Transfer vectors in batches
                batch_size = 10000
                for i in tqdm(range(0, n_vectors, batch_size), desc="Quantizing"):
                    batch_end = min(i + batch_size, n_vectors)
                    batch_vectors = np.zeros((batch_end - i, dim), dtype='float32')
                    for j, idx in enumerate(range(i, batch_end)):
                        batch_vectors[j] = original_index.reconstruct(idx)
                    self.index.add(batch_vectors)
                    del batch_vectors
                    if i % 100000 == 0:
                        gc.collect()
                
                del original_index
                gc.collect()
                
                # Save quantized index for future use
                print(f"Saving quantized index to {quantized_path}...")
                faiss.write_index(self.index, quantized_path)
                print(f"Quantized index saved! Future loads will be instant.")
                
                # Set search parameters
                self.index.nprobe = 32  # Number of clusters to search
                
                print(f"Quantized index ready: {self.index.ntotal:,} vectors")
                print(f"Memory usage: ~{self.index.ntotal * pq_m * pq_bits // 8 / 1e9:.2f} GB (vs {self.index.ntotal * dim * 4 / 1e9:.2f} GB uncompressed)")
            
            # Set search parameters (in case loaded from disk)
            self.index.nprobe = 32
            
        else:
            print("Loading FAISS index with memory mapping...")
            cpu_index = faiss.read_index(index_path, faiss.IO_FLAG_MMAP)
            
            # Check if index supports GPU
            index_type = type(cpu_index).__name__
            
            if use_gpu and faiss.get_num_gpus() > 0:
                # Only move to GPU if it's a supported index type
                if 'HNSW' in index_type or 'Flat' in index_type:
                    print(f"FAISS index type {index_type} - keeping on CPU (too large for GPU VRAM)")
                    self.index = cpu_index
                else:
                    try:
                        res = faiss.StandardGpuResources()
                        self.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                        print("FAISS index loaded on GPU")
                    except RuntimeError as e:
                        print(f"Failed to load index on GPU: {e}")
                        print("Falling back to CPU")
                        self.index = cpu_index
            else:
                self.index = cpu_index
                print(f"FAISS index loaded on CPU: {self.index.ntotal:,} vectors")
        
        # Load PMID mapping with memory mapping (lazy load)
        print("Loading PMID list with memory mapping...")
        self.pmid_list = np.load(os.path.join(embeddings_dir, 'pmid_list.npy'), mmap_mode='r')
        print(f"Ready to search {len(self.pmid_list):,} papers")
        self.pmid_to_idx = None  # Build on-demand if needed
    
    def search_by_pmid(self, pmid):
        """1. PMID hard match - get abstract."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT pmid, date_completed, abstract FROM papers WHERE pmid = ?", (pmid,))
        result = cursor.fetchone()
        
        if result:
            return {
                'pmid': result[0],
                'date_completed': result[1],
                'abstract': result[2]
            }
        return None
    
    def search_semantic(self, query, date_before=None, limit=20):
        """2. Semantic search (abstract matching) with optional date filtering (exclude time > xxx)."""
        # Encode query
        query_emb = self.model.encode(
            [query], 
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        # Ensure float32 and C-contiguous
        query_emb = np.ascontiguousarray(query_emb.astype('float32'))
        
        # Search in FAISS
        k = limit * 10 if date_before else limit
        distances, indices = self.index.search(query_emb, k)
        
        # Get PMIDs from indices
        candidate_pmids = [self.pmid_list[idx] for idx in indices[0]]
        
        # Apply date filter if needed (exclude time > xxx)
        cursor = self.conn.cursor()
        results = []
        
        for i, pmid in enumerate(candidate_pmids):
            if date_before:
                cursor.execute(
                    "SELECT pmid, date_completed, abstract FROM papers WHERE pmid = ? AND date_completed < ?",
                    (pmid, date_before)
                )
            else:
                cursor.execute(
                    "SELECT pmid, date_completed, abstract FROM papers WHERE pmid = ?",
                    (pmid,)
                )
            
            row = cursor.fetchone()
            if row:
                results.append({
                    'pmid': row[0],
                    'date_completed': row[1],
                    'abstract': row[2],
                    'score': float(distances[0][i])
                })
                
                if len(results) >= limit:
                    break
        
        return results
    
    def close(self):
        self.conn.close()
        
        

        
