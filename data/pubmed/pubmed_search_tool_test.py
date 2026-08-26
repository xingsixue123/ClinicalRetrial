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


from tools.rag.pubmed_search_tool import PubMedSearcher

if __name__ == '__main__':
    
    use_gpu = True
    
    # Test searches
    print("\n" + "="*60)
    print("Testing search functionality...")
    print("="*60)
    

    start_time = time.time()
    
    searcher = PubMedSearcher(use_gpu=use_gpu, quantize=True)
    # Quantized index saved at first run
    
    curr_time = time.time()
    print(f"Time to load searcher: {curr_time - start_time:.2f} seconds")
    
    # Example 1: PMID hard match
    print("\n=== Example 1: PMID Hard Match ===")
    references_PMID = ['27250658', '26201718', '25528350', '20116842']
    for pmid in references_PMID:
        result = searcher.search_by_pmid(pmid)
        if result:
            print(f"PMID: {result['pmid']}, Date: {result['date_completed']}")
            print(f"Abstract: {result['abstract'][:200]}...")
        else:
            print("No result found for PMID {}".format(pmid))
            
    curr_time = time.time()
    print(f"Time taken: {curr_time - start_time:.2f} seconds")
    
    
    # Example 2: Semantic search with date exclusion (exclude time > 2020)
    print("\n=== Example 2: Semantic Search (exclude after 2020-01-01) ===")
    results = searcher.search_semantic("cancer", date_before="2025-01-01", limit=10)
    for r in results[:5]:
        print(f"PMID: {r['pmid']}, Date: {r['date_completed']}, Score: {r['score']:.4f}")
        print(f"Abstract: {r['abstract']}\n")
        
    curr_time = time.time()
    print(f"Time taken: {curr_time - start_time:.2f} seconds")
    
    
    searcher.close()
    print("Done!")
    
    
    
    "dangerous! test unquantized:"

    # searcher = PubMedSearcher(use_gpu=use_gpu, quantize=False)
    # curr_time = time.time()
    # print(f"Time to load searcher: {curr_time - start_time:.2f} seconds")
    
    # # Example 1: PMID hard match
    # print("\n=== Example 1: PMID Hard Match ===")
    # references_PMID = ['27250658', '26201718', '25528350', '20116842']
    # for pmid in references_PMID:
    #     result = searcher.search_by_pmid(pmid)
    #     if result:
    #         print(f"PMID: {result['pmid']}, Date: {result['date_completed']}")
    #         print(f"Abstract: {result['abstract'][:200]}...")
    #     else:
    #         print("No result found for PMID {}".format(pmid))
            
    # curr_time = time.time()
    # print(f"Time taken: {curr_time - start_time:.2f} seconds")
    
    
    # # Example 2: Semantic search with date exclusion (exclude time > 2020)
    # print("\n=== Example 2: Semantic Search (exclude after 2020-01-01) ===")
    # results = searcher.search_semantic("cancer", date_before="2025-01-01", limit=10)
    # for r in results[:5]:
    #     print(f"PMID: {r['pmid']}, Date: {r['date_completed']}, Score: {r['score']:.4f}")
    #     print(f"Abstract: {r['abstract']}\n")
        
    # curr_time = time.time()
    # print(f"Time taken: {curr_time - start_time:.2f} seconds")
    
    
    # searcher.close()
    # print("Done!")