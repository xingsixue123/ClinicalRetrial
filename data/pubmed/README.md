
# PubMed Search System Setup

- 128GB+ RAM recommended
- 500GB+ disk space

## Pipeline Steps

### 1. Initialize directories (first time only)
```bash
python pubmed_init.py
```

### 2. Build database (10~20 minutes, 43GB)
```bash
nohup python -u pubmed_encode.py --workers 20 --skip-embed --skip-index > build_db.log 2>&1 &
tail -f build_db.log
```

### 3. Generate embeddings (6~10 hours, 38GB)
```bash
nohup python -u pubmed_encode.py --skip-db --skip-index --batch-size 256 > encode.log 2>&1 &
tail -f encode.log
```

### 4. Build FAISS index (~2 minutes, 38GB)
```bash
nohup python -u pubmed_encode.py --skip-db --skip-embed --no-gpu > build_index.log 2>&1 &
tail -f build_index.log
```

### 5. You can delete /raw and /xmls
```bash
rm -rf /raw /xmls
```

## Final Structure
```
data/pubmed/
├── pubmed.db                  43GB  (SQLite with 26.5M papers)
├── embeddings/
│   ├── embeddings.npy         38GB  (Full embeddings)
│   ├── pmid_list.npy         810MB  (PMID mapping)
│   ├── faiss_index.bin        38GB  (Full index, 40GB RAM)
│   └── faiss_index_pq_m64_b8.bin  5GB  (✨Quantized, 5GB RAM, not initialized by encoder but by searcher, see pubmed_search_tool_test.py) 
```

## Usage

### Basic Search (40GB RAM)， See examples from 'pubmed_search_tool_test.py'
```python
from pubmed_search_tool import PubMedSearcher

searcher = PubMedSearcher(db_path, embeddings_dir, use_gpu=True)

# PMID lookup
paper = searcher.search_by_pmid("27250658")

# Semantic search
results = searcher.search_semantic("cancer treatment", limit=10)

# With date filter (exclude papers after 2020)
results = searcher.search_semantic(
    "myocardial infarction", 
    date_before="2020-01-01", 
    limit=20
)
```

### Memory-Efficient Search (5GB RAM) ✨
```python
# First run: builds quantized index (~5 minutes)
searcher = PubMedSearcher(
    db_path, 
    embeddings_dir, 
    use_gpu=True, 
    quantize=True  # 8x less memory!
)

# Subsequent runs: instant load
# Same API, 95-98% accuracy, 8x less memory
```

## Performance
- **Load time**: 5-30 seconds (quantized vs full)
- **Search time**: 1-2 seconds per query
- **Memory**: 5GB (quantized) or 40GB (full)
- **Dataset**: 26.5M papers (1975-2025)



## Troubleshooting

### Out of Memory during index building
Use the `--no-gpu` flag to build on CPU with sharding.

### Quantized index not found
Run with `quantize=True` once to build it (~5 min first time).

### Slow searches
First search loads index into cache. Subsequent searches are faster.
```

## Code Additions to `pubmed_encode.py`:

Add at the top:
```python
"""
PubMed Database & Embedding Pipeline

Builds a searchable database of 26.5M PubMed papers with semantic search.

Usage:
    # Full pipeline
    python pubmed_encode.py --workers 20 --batch-size 256
    
    # Individual steps
    python pubmed_encode.py --skip-embed --skip-index  # DB only
    python pubmed_encode.py --skip-db --skip-index     # Embeddings only
    python pubmed_encode.py --skip-db --skip-embed     # Index only
"""
```

Perfect setup! Your pipeline is production-ready! 🚀