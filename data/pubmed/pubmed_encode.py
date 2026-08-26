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

# Environment variables for model loading
os.environ['TRANSFORMERS_OFFLINE'] = '0'
os.environ['HF_HUB_ENABLE_UNSAFE_LOADING'] = '1'

# ===================== PATHS =====================
cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(os.path.dirname(cwd_path))
xml_dir = os.path.join(project_root, "data/pubmed/xmls")
db_path = os.path.join(project_root, "data/pubmed/pubmed.db")
embeddings_dir = os.path.join(project_root, "data/pubmed/embeddings")
os.makedirs(embeddings_dir, exist_ok=True)

# ===================== OPTIMIZED XML PARSING =====================
def parse_xml_file(xml_path):
    """Parse single XML file - designed for parallel processing."""
    papers_batch = []
    
    try:
        # Use iterparse for memory efficiency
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
                
                # Clear element to free memory
                elem.clear()
        
        return papers_batch
    
    except Exception as e:
        print(f"Error processing {xml_path}: {e}")
        return []

# ===================== STEP 1: BUILD SQLITE DATABASE (PARALLEL) =====================
def build_database(num_workers=None):
    """Extract papers from XML and build SQLite database with parallel processing."""
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 1)
    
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
            
            # Commit periodically
            if total_papers % 50000 == 0:
                conn.commit()
    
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
def generate_embeddings(batch_size=128, use_gpu=True):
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
            normalize_embeddings=True  # Pre-normalize for cosine similarity
        )
        
        all_embeddings.append(embs)
        
        # Clear GPU cache periodically
        if use_gpu and i % (batch_size * 10) == 0:
            torch.cuda.empty_cache()
    
    # Concatenate all embeddings
    all_embeddings = np.vstack(all_embeddings)
    
    # Save PMID mapping
    np.save(os.path.join(embeddings_dir, 'pmid_list.npy'), np.array(pmid_list))
    
    # Save embeddings (float32 - better for FAISS)
    np.save(os.path.join(embeddings_dir, 'embeddings.npy'), all_embeddings)
    
    print(f"Embeddings saved: {all_embeddings.shape}")
    print(f"Storage: {all_embeddings.nbytes / 1e9:.2f} GB")
    
    return all_embeddings, pmid_list

# ===================== STEP 3: BUILD FAISS INDEX =====================
def build_faiss_index(use_gpu=True, n_shards=10):
    """Build FAISS index in shards to avoid memory issues, then merge."""
    print("Loading embeddings with memory mapping...")
    embeddings = np.load(os.path.join(embeddings_dir, 'embeddings.npy'), mmap_mode='r')
    
    dim = embeddings.shape[1]
    n_vectors = embeddings.shape[0]
    shard_size = (n_vectors + n_shards - 1) // n_shards  # Ceiling division
    
    print(f"Building index for {n_vectors} vectors in {n_shards} shards")
    print(f"Each shard: ~{shard_size:,} vectors")
    
    # Create base index
    if use_gpu and faiss.get_num_gpus() > 0:
        print("GPU mode: building single index with batched adds")
        base_index = faiss.IndexFlatIP(dim)
    else:
        print("CPU mode: building index in shards")
        base_index = faiss.IndexFlatIP(dim)
    
    # Process each shard
    for shard_idx in range(n_shards):
        start_idx = shard_idx * shard_size
        end_idx = min(start_idx + shard_size, n_vectors)
        
        if start_idx >= n_vectors:
            break
            
        print(f"\nProcessing shard {shard_idx + 1}/{n_shards}: vectors {start_idx:,} to {end_idx:,}")
        
        # Load shard into memory
        shard_data = np.array(embeddings[start_idx:end_idx]).astype('float32')
        print(f"Loaded shard: {shard_data.shape}, {shard_data.nbytes / 1e9:.2f} GB")
        
        # Normalize shard
        print("Normalizing shard...")
        faiss.normalize_L2(shard_data)
        
        # Add to index in batches
        batch_size = 10000
        print(f"Adding {len(shard_data):,} vectors in batches of {batch_size:,}...")
        for i in tqdm(range(0, len(shard_data), batch_size), 
                     desc=f"Shard {shard_idx + 1}/{n_shards}"):
            batch_end = min(i + batch_size, len(shard_data))
            base_index.add(shard_data[i:batch_end])
        
        # Free memory
        del shard_data
        gc.collect()
        
        print(f"Shard {shard_idx + 1} complete. Total vectors in index: {base_index.ntotal:,}")
    
    # Save final index
    index_path = os.path.join(embeddings_dir, 'faiss_index.bin')
    print(f"\nSaving merged index to {index_path}...")
    faiss.write_index(base_index, index_path)
    
    print(f"\n{'='*60}")
    print(f"FAISS index saved: {index_path}")
    print(f"Index type: {type(base_index).__name__}")
    print(f"Total vectors: {base_index.ntotal:,}")
    if os.path.exists(index_path):
        print(f"Index size: {os.path.getsize(index_path) / 1e9:.2f} GB")
    print(f"{'='*60}")
    
    return base_index

# ===================== USAGE =====================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=None, help='Number of workers for XML parsing')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size for embeddings')
    parser.add_argument('--no-gpu', action='store_true', help='Disable GPU acceleration')
    parser.add_argument('--skip-db', action='store_true', help='Skip database building')
    parser.add_argument('--skip-embed', action='store_true', help='Skip embedding generation')
    parser.add_argument('--skip-index', action='store_true', help='Skip index building')
    
    args = parser.parse_args()
    
    use_gpu = not args.no_gpu
    
    print("="*60)
    print("PubMed Database & Embedding Pipeline")
    print(f"GPU: {'Enabled' if use_gpu else 'Disabled'}")
    print(f"Workers: {args.workers if args.workers else 'Auto'}")
    print(f"Batch size: {args.batch_size}")
    print("="*60)
    
    # Build database
    if not args.skip_db:
        build_database(num_workers=args.workers)
    
    # Generate embeddings
    if not args.skip_embed:
        generate_embeddings(batch_size=args.batch_size, use_gpu=use_gpu)
    
    # Build FAISS index
    if not args.skip_index:
        build_faiss_index(use_gpu=use_gpu)
    
    print("\n" + "="*60)
    print("Pipeline completed successfully!")
    print("="*60)