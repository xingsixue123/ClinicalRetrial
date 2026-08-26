import os
import sqlite3
import xml.etree.ElementTree as ET
from tqdm import tqdm
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gc

import torch
# Python builtin
seed = 0
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# ===================== PATHS =====================
cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(os.path.dirname(cwd_path))
xml_dir = os.path.join(project_root, "data/pubmed/xmls")
db_path = os.path.join(project_root, "data/pubmed/pubmed_test.db")  # TEST DB
embeddings_dir = os.path.join(project_root, "data/pubmed/embeddings_test")  # TEST DIR
os.makedirs(embeddings_dir, exist_ok=True)

# ===================== OPTIMIZED XML PARSING =====================
def parse_xml_file(xml_path):
    """Parse single XML file - designed for parallel processing."""
    papers_batch = []
    
    try:
        context = ET.iterparse(xml_path, events=('end',))
        
        for event, elem in context:
            if elem.tag == 'PubmedArticle':
                pmid_elem = elem.find('.//PMID')
                pmid = pmid_elem.text if pmid_elem is not None else None
                
                if pmid is not None:
                    # Extract date
                    date_completed = None
                    date_elem = elem.find('.//DateCompleted')
                    if date_elem is not None:
                        year = date_elem.find('Year')
                        month = date_elem.find('Month')
                        day = date_elem.find('Day')
                        
                        if all(x is not None for x in [year, month, day]):
                            date_completed = f"{year.text}-{month.text.zfill(2)}-{day.text.zfill(2)}"
                    
                    # Extract abstract
                    abstract_elem = elem.find('.//AbstractText')
                    abstract = abstract_elem.text if abstract_elem is not None else None
                    
                    papers_batch.append((pmid, date_completed, abstract))
                
                elem.clear()
        
        return papers_batch
    
    except Exception as e:
        print(f"Error processing {xml_path}: {e}")
        return []

# ===================== STEP 1: BUILD SQLITE DATABASE (PARALLEL) =====================
def build_database(num_workers=2, max_files=3):  # TEST: limited workers and files
    """Extract papers from XML and build SQLite database with parallel processing."""
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create main table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS papers (
            pmid TEXT PRIMARY KEY,
            date_completed TEXT,
            abstract TEXT
        )
    ''')
    
    # Create FTS5 for keyword search
    cursor.execute('''
        CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(
            pmid UNINDEXED,
            abstract,
            content=papers,
            content_rowid=rowid
        )
    ''')
    
    # Create date index for filtering
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_date ON papers(date_completed)')
    
    xml_files = sorted([f for f in os.listdir(xml_dir) if f.endswith('.xml')])
    
    # TEST: Only process first max_files files
    xml_files = xml_files[:max_files]
    print(f"TEST MODE: Processing only {len(xml_files)} files")
    
    xml_paths = [os.path.join(xml_dir, f) for f in xml_files]
    
    total_papers = 0
    
    # Parse XMLs in parallel
    print(f"Parsing {len(xml_files)} XML files with {num_workers} workers...")
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(
            executor.map(parse_xml_file, xml_paths, chunksize=1),
            total=len(xml_paths),
            desc="Building database"
        ))
    
    # Insert all results into database
    print("Inserting into database...")
    for papers_batch in tqdm(results, desc="Inserting batches"):
        if papers_batch:
            cursor.executemany(
                'INSERT OR REPLACE INTO papers (pmid, date_completed, abstract) VALUES (?, ?, ?)',
                papers_batch
            )
            total_papers += len(papers_batch)
    
    conn.commit()
    
    # Build FTS index
    print("Building full-text search index...")
    cursor.execute('INSERT INTO papers_fts(papers_fts) VALUES("rebuild")')
    conn.commit()
    
    # Optimize
    print("Optimizing database...")
    cursor.execute('VACUUM')
    conn.commit()
    
    conn.close()
    print(f"Database built: {total_papers} papers")

# ===================== STEP 2: GENERATE EMBEDDINGS (GPU OPTIMIZED) =====================
def generate_embeddings(batch_size=64, use_gpu=True, max_papers=500):  # TEST: smaller batch, limited papers
    """Generate embeddings with GPU optimization and larger batches."""
    print("Loading PubMedBERT model...")
    device = 'cuda' if use_gpu else 'cpu'
    model = SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO', device=device)
    
    # Enable model optimizations
    if use_gpu:
        model = model.half()  # Use FP16 for faster inference
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Get all papers with abstracts
    cursor.execute("SELECT pmid, abstract FROM papers WHERE abstract IS NOT NULL ORDER BY pmid")
    all_data = cursor.fetchall()
    conn.close()
    
    # TEST: Limit to max_papers
    all_data = all_data[:max_papers]
    print(f"TEST MODE: Processing only {len(all_data)} papers")
    
    pmid_list = [row[0] for row in all_data]
    abstracts = [row[1] for row in all_data]
    
    print(f"Generating embeddings for {len(abstracts)} papers...")
    
    # Generate embeddings in batches with progress bar
    all_embeddings = []
    
    for i in tqdm(range(0, len(abstracts), batch_size), desc="Encoding batches"):
        batch = abstracts[i:i + batch_size]
        
        # Encode with optimizations
        embs = model.encode(
            batch,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=batch_size,
            normalize_embeddings=True
        )
        
        all_embeddings.append(embs)
        
        # Clear GPU cache periodically
        if use_gpu and i % (batch_size * 10) == 0:
            torch.cuda.empty_cache()
    
    # Concatenate all embeddings
    all_embeddings = np.vstack(all_embeddings)
    
    # Save PMID mapping
    np.save(os.path.join(embeddings_dir, 'pmid_list.npy'), np.array(pmid_list))
    
    # Save embeddings
    np.save(os.path.join(embeddings_dir, 'embeddings.npy'), all_embeddings)
    
    print(f"Embeddings saved: {all_embeddings.shape}")
    print(f"Storage: {all_embeddings.nbytes / 1e9:.2f} GB")
    
    return all_embeddings, pmid_list

# ===================== STEP 3: BUILD FAISS INDEX (GPU ACCELERATED) =====================
def build_faiss_index(use_gpu=True):
    """Build FAISS index with optional GPU acceleration."""
    print("Loading embeddings...")
    embeddings = np.load(os.path.join(embeddings_dir, 'embeddings.npy'))
    
    # Ensure float32 and C-contiguous for FAISS
    embeddings = np.ascontiguousarray(embeddings.astype('float32'))
    
    # Normalize if not already normalized
    if not np.allclose(np.linalg.norm(embeddings[0]), 1.0, atol=1e-3):
        faiss.normalize_L2(embeddings)
    
    dim = embeddings.shape[1]
    
    if use_gpu and faiss.get_num_gpus() > 0:
        print(f"Building FAISS index on GPU ({faiss.get_num_gpus()} GPUs available)")
        
        # Use IVFFlat for GPU (HNSW not supported on GPU)
        quantizer = faiss.IndexFlatL2(dim)
        nlist = min(100, embeddings.shape[0] // 39)  # Number of clusters
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        
        # Move to GPU
        res = faiss.StandardGpuResources()
        gpu_index = faiss.index_cpu_to_gpu(res, 0, index)
        
        # Train and add vectors on GPU
        print("Training index on GPU...")
        gpu_index.train(embeddings)
        print("Adding vectors to GPU index...")
        gpu_index.add(embeddings)
        
        # Move back to CPU for saving
        index = faiss.index_gpu_to_cpu(gpu_index)
    else:
        # Build HNSW index on CPU (better quality, slower)
        print("Building FAISS HNSW index on CPU...")
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 40
        
        # Add vectors on CPU
        index.add(embeddings)
    
    # Save index
    index_path = os.path.join(embeddings_dir, 'faiss_index.bin')
    faiss.write_index(index, index_path)
    
    print(f"FAISS index saved: {index_path}")
    return index

# ===================== TEST SEARCH =====================
class PubMedSearcher:
    def __init__(self, db_path, embeddings_dir, use_gpu=True):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        
        device = 'cuda' if use_gpu else 'cpu'
        self.model = SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO', device=device)
        if use_gpu:
            self.model = self.model.half()
        
        # Load FAISS index
        index_path = os.path.join(embeddings_dir, 'faiss_index.bin')
        cpu_index = faiss.read_index(index_path)
        
        # Move to GPU if available
        if use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
            print("FAISS index loaded on GPU")
        else:
            self.index = cpu_index
            print("FAISS index loaded on CPU")
        
        # Load PMID mapping
        self.pmid_list = np.load(os.path.join(embeddings_dir, 'pmid_list.npy'))
    
    def search_by_pmid(self, pmid):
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
        query_emb = self.model.encode(
            [query], 
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        k = limit * 10 if date_before else limit
        distances, indices = self.index.search(query_emb, k)
        
        candidate_pmids = [self.pmid_list[idx] for idx in indices[0]]
        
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

# ===================== USAGE =====================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2, help='Number of workers for XML parsing')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for embeddings')
    parser.add_argument('--max-files', type=int, default=3, help='TEST: Max XML files to process')
    parser.add_argument('--max-papers', type=int, default=500, help='TEST: Max papers to embed')
    parser.add_argument('--no-gpu', action='store_true', help='Disable GPU acceleration')
    parser.add_argument('--skip-db', action='store_true', help='Skip database building')
    parser.add_argument('--skip-embed', action='store_true', help='Skip embedding generation')
    parser.add_argument('--skip-index', action='store_true', help='Skip index building')
    parser.add_argument('--test-search', action='store_true', help='Run search tests')
    
    args = parser.parse_args()
    
    use_gpu = not args.no_gpu
    
    print("="*60)
    print("TEST MODE ENABLED")
    print(f"Max files: {args.max_files}, Max papers: {args.max_papers}")
    print(f"Output: {db_path}")
    print(f"Embeddings: {embeddings_dir}")
    print("="*60)
    
    # Build database
    if not args.skip_db:
        build_database(num_workers=args.workers, max_files=args.max_files)
    
    # Generate embeddings
    if not args.skip_embed:
        generate_embeddings(batch_size=args.batch_size, use_gpu=use_gpu, max_papers=args.max_papers)
    
    # Build FAISS index
    if not args.skip_index:
        build_faiss_index(use_gpu=use_gpu)
    
    # Test search
    if args.test_search:
        print("\n" + "="*60)
        print("Testing search functionality...")
        print("="*60)
        
        searcher = PubMedSearcher(db_path, embeddings_dir, use_gpu=use_gpu)
        
        # Test semantic search
        print("\n=== Semantic Search Test ===")
        results = searcher.search_semantic("heart disease", limit=3)
        for r in results:
            print(f"PMID: {r['pmid']}, Score: {r['score']:.4f}")
            print(f"Abstract: {r['abstract'][:150]}...\n")
        
        searcher.close()
        print("Test complete!")