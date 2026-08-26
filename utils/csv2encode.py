import os
import sys
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Import encoder modules
from utils.preprocess_encoder.core_fields_encoder import batch_encode_core_fields, DEFAULT_COLUMN_MAPPING
from utils.preprocess_encoder.text_encoder import batch_encode_text_features
from utils.preprocess_encoder.protocol_encoder import batch_encode_protocols
from utils.preprocess_encoder.tabular_encoder import encode_single_dataframe, TABULAR_CONFIG

# Import SMILES and ICD processing modules
from utils.extraction.smiles_processor import parse_smiles_column, get_smiles_statistics
from utils.extraction.icd_processor import parse_icd_column, get_icd_statistics

# Import ADMET and ICD encoder
from utils.preprocess_encoder.admet_encoder.admet_encoder import SMILES_to_ADMET_Encoder
from utils.preprocess_encoder.admet_encoder.check_or_train_admet import check_or_train_admet
from utils.preprocess_encoder.icd_encoder.icd_encoder import GRAM
from utils.preprocess_encoder.icd_encoder.check_or_train_icd import check_or_train_icd


class ClinicalDataset:
    def __init__(self, intervention_intervention_name, condition_browse_mesh_term, 
                 eligibility_criteria_textblock, failure_reason, text_features=None,
                 protocol_inclusion=None, protocol_exclusion=None, tabular_features=None,
                 admet_features=None, icd_features=None, dosage_features=None):
        setattr(self, 'intervention/intervention_name', intervention_intervention_name)
        setattr(self, 'condition_browse/mesh_term', condition_browse_mesh_term)
        setattr(self, 'eligibility/criteria/textblock', eligibility_criteria_textblock)
        self.failure_reason = failure_reason
        self.text_features = text_features
        self.protocol_inclusion = protocol_inclusion
        self.protocol_exclusion = protocol_exclusion
        self.tabular_features = tabular_features
        self.admet_features = admet_features
        self.icd_features = icd_features
        self.dosage_features = dosage_features


# CONFIG

DEFAULT_TEXT_COLUMNS = [
    "brief_title", 
    "brief_summary/textblock", 
    "intervention/description", 
    "keyword", 
    "primary_outcome" 
]

PROTOCOL_COLUMNS = {
    'incl_age': 'eligibility/incl_text/age_only',
    'incl_no_age': 'eligibility/text/without_age',
    'excl_age': 'eligibility/excl_text/age_only',
    'excl_no_age': 'eligibility/excl_text/without_age'
}

BIOBERT_MODEL_NAME = "dmis-lab/biobert-base-cased-v1.2"
BIOBERT_CACHE_DIR = os.path.join(os.path.dirname(__file__), "biobert_cache")


# CACHE MANAGEMENT

class EncodingCache:
    """Encoding cache manager"""
    
    CACHE_SUBDIR = "encoding_cache"
    
    CACHE_FILES = {
        'core': 'core_fields.npz',
        'text': 'text_features.npy',
        'protocol': 'protocol_features.npz',
        'tabular': 'tabular_features.npz',
        'admet': 'admet_features.npz',
        'icd': 'icd_features.npz',
        'dosage': 'dosage_features.npy',
        'metadata': 'metadata.pkl'
    }
    
    def __init__(self, encode_path, csv_filename):
        self.cache_dir = os.path.join(encode_path, self.CACHE_SUBDIR, csv_filename)
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def get_cache_path(self, cache_type):
        """Get cache file path"""
        return os.path.join(self.cache_dir, self.CACHE_FILES[cache_type])
    
    def cache_exists(self, cache_type):
        """Check if cache exists"""
        return os.path.exists(self.get_cache_path(cache_type))
    
    def save_core_fields(self, drug_embs, disease_embs, criteria_embs):
        """Save core field encodings"""
        np.savez_compressed(
            self.get_cache_path('core'),
            drug_embs=drug_embs,
            disease_embs=disease_embs,
            criteria_embs=criteria_embs
        )
    
    def load_core_fields(self):
        """Load core field encodings"""
        data = np.load(self.get_cache_path('core'))
        return data['drug_embs'], data['disease_embs'], data['criteria_embs']
    
    def save_text_features(self, text_features_matrix):
        """Save text features"""
        np.save(self.get_cache_path('text'), text_features_matrix)
    
    def load_text_features(self):
        """Load text features"""
        return np.load(self.get_cache_path('text'))
    
    def save_protocol_features(self, inclusion_matrix, exclusion_matrix):
        """Save protocol features"""
        np.savez_compressed(
            self.get_cache_path('protocol'),
            inclusion=inclusion_matrix,
            exclusion=exclusion_matrix
        )
    
    def load_protocol_features(self):
        """Load protocol features"""
        data = np.load(self.get_cache_path('protocol'))
        return data['inclusion'], data['exclusion']
    
    def save_tabular_features(self, tabular_matrix, feature_names):
        """Save tabular features"""
        np.savez_compressed(
            self.get_cache_path('tabular'),
            features=tabular_matrix,
            names=feature_names
        )
    
    def load_tabular_features(self):
        """Load tabular features"""
        data = np.load(self.get_cache_path('tabular'), allow_pickle=True)
        return data['features'], data['names']
    
    def save_admet_features(self, admet_matrix, valid_indices):
        """Save ADMET features (zero-padded for invalid samples)"""
        np.savez_compressed(
            self.get_cache_path('admet'),
            features=admet_matrix,
            valid_indices=valid_indices
        )
    
    def load_admet_features(self):
        """Load ADMET features"""
        data = np.load(self.get_cache_path('admet'), allow_pickle=True)
        return data['features'], data['valid_indices']
    
    def save_icd_features(self, icd_matrix, valid_indices):
        """Save ICD features (zero-padded for invalid samples)"""
        np.savez_compressed(
            self.get_cache_path('icd'),
            features=icd_matrix,
            valid_indices=valid_indices
        )
    
    def load_icd_features(self):
        """Load ICD features"""
        data = np.load(self.get_cache_path('icd'), allow_pickle=True)
        return data['features'], data['valid_indices']
    
    def save_dosage_features(self, dosage_matrix):
        """Save dosage features"""
        np.save(self.get_cache_path('dosage'), dosage_matrix)
    
    def load_dosage_features(self):
        """Load dosage features"""
        return np.load(self.get_cache_path('dosage'))
    
    def save_metadata(self, metadata):
        """Save metadata"""
        import pickle
        with open(self.get_cache_path('metadata'), 'wb') as f:
            pickle.dump(metadata, f)
    
    def load_metadata(self):
        """Load metadata"""
        import pickle
        with open(self.get_cache_path('metadata'), 'rb') as f:
            return pickle.load(f)


# HELPER FUNCTIONS

def load_biobert_model(device, cache_dir=None, verbose=True):
    """Load BioBERT model"""
    if cache_dir is None:
        cache_dir = BIOBERT_CACHE_DIR
    
    os.makedirs(cache_dir, exist_ok=True)
    
    if verbose:
        print(f"\n[Model Loading]")
        print(f"  Model: {BIOBERT_MODEL_NAME}")
        print(f"  Cache directory: {cache_dir}")
        print(f"  Device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(BIOBERT_MODEL_NAME, cache_dir=cache_dir)
    model = AutoModel.from_pretrained(BIOBERT_MODEL_NAME, cache_dir=cache_dir).to(device)
    model.eval()
    
    if verbose:
        print(f"  [✓] Model loaded successfully")
    
    return model, tokenizer


def batch_encode_dosage(df, dosage_column, model, tokenizer, device, batch_size=32, verbose=True):
    """
    Batch encode dosage information using BioBERT
    
    Args:
        df: DataFrame containing dosage column
        dosage_column: Name of the dosage column
        model: BioBERT model
        tokenizer: BioBERT tokenizer
        device: torch device
        batch_size: Batch size for encoding
        verbose: Whether to show progress
    
    Returns:
        numpy array of shape (n_samples, 768)
    """
    if verbose:
        print(f"\n[Dosage Encoding]")
        print(f"  Column: {dosage_column}")
        print(f"  Batch size: {batch_size}")
    
    # Check if column exists
    if dosage_column not in df.columns:
        if verbose:
            print(f"  [WARN] Column '{dosage_column}' not found, skipping dosage encoding")
        return None
    
    dosage_texts = []
    for idx, row in df.iterrows():
        dosage_text = row[dosage_column]
        
        # Handle missing or "Not specified" values
        if pd.isna(dosage_text) or dosage_text == "Not specified" or dosage_text == "":
            dosage_text = "No dosage information available"
        
        dosage_texts.append(str(dosage_text))
    
    if verbose:
        print(f"  Total samples: {len(dosage_texts)}")
    
    # Batch encoding
    all_embeddings = []
    num_batches = (len(dosage_texts) + batch_size - 1) // batch_size
    
    iterator = tqdm(range(num_batches), desc="  Encoding dosage") if verbose else range(num_batches)
    
    for i in iterator:
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(dosage_texts))
        batch_texts = dosage_texts[start_idx:end_idx]
        
        # Tokenize
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        # Encode
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            # Use [CLS] token embedding (first token)
            embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        all_embeddings.append(embeddings)
    
    # Concatenate all batches
    dosage_matrix = np.vstack(all_embeddings)
    
    if verbose:
        print(f"  [✓] Encoding complete, shape: {dosage_matrix.shape}")
    
    return dosage_matrix


def batch_encode_smiles(smiles_trials, encoder, device, verbose=True):
    """Batch encode SMILES"""
    if verbose:
        print(f"\n[ADMET Encoding]")
        print(f"  Total trials: {len(smiles_trials)}")
    
    encoder.eval()
    with torch.no_grad():
        embeddings = encoder.forward_smiles_lst_lst(smiles_trials).cpu().numpy()
    
    if verbose:
        print(f"  [✓] Encoding complete, shape: {embeddings.shape}")
    
    return embeddings


def batch_encode_icd(icd_trials, encoder, device, verbose=True):
    """Batch encode ICD"""
    if verbose:
        print(f"\n[ICD Encoding]")
        print(f"  Total trials: {len(icd_trials)}")
    
    encoder.eval()
    with torch.no_grad():
        embeddings = encoder.forward_code_lst3(icd_trials).cpu().numpy()
    
    if verbose:
        print(f"  [✓] Encoding complete, shape: {embeddings.shape}")
    
    return embeddings


# MAIN ENCODING FUNCTION

def encode_csv(csv_path: str, 
               encode_path: str,
               encode_modules: list = None,
               use_trialbench_style: bool = True, 
               text_columns: list = None, 
               batch_size: int = 32, 
               encode_protocols: bool = True,
               encode_admet: bool = True,
               encode_icd: bool = True,
               encode_dosage: bool = True,
               smiles_column: str = 'smiless',
               icd_column: str = 'icdcode',
               dosage_column: str = 'dosage',
               model_cache_dir: str = None,
               verbose: bool = True):
    """
    Encode CSV file with incremental encoding support
    
    FIXED: All NaN values are now replaced with zero-padding for ADMET and ICD features.
    
    Args:
        encode_modules: List of modules to re-encode, options:
                       ['core', 'text', 'protocol', 'tabular', 'admet', 'icd', 'dosage']
                       If None, re-encode all modules
        encode_dosage: Whether to encode dosage information
        dosage_column: Name of the dosage column
        Other args: same as before...
    """
    csv_filename = os.path.splitext(os.path.basename(csv_path))[0]
    os.makedirs(encode_path, exist_ok=True)
    out_path = os.path.join(encode_path, f"{csv_filename}.pt")
    
    # Initialize cache manager
    cache = EncodingCache(encode_path, csv_filename)
    
    # Default: encode all modules
    if encode_modules is None:
        encode_modules = ['core', 'text', 'protocol', 'tabular', 'admet', 'icd', 'dosage']
    
    # Check which modules can be loaded from cache
    modules_to_encode = set(encode_modules)
    modules_from_cache = []
    
    if verbose:
        print("="*80)
        print(f"Incremental CSV Encoding Pipeline (FIXED: Zero-Padding for NaN)")
        print("="*80)
        print(f"\n[Configuration]")
        print(f"  CSV file: {csv_path}")
        print(f"  Output directory: {encode_path}")
        print(f"  Modules to re-encode: {encode_modules}")
        print(f"\n[Cache Status]")
    
    # Check cache status
    all_modules = ['core', 'text', 'protocol', 'tabular', 'admet', 'icd', 'dosage']
    for module in all_modules:
        exists = cache.cache_exists(module)
        will_use_cache = exists and module not in modules_to_encode
        
        if will_use_cache:
            modules_from_cache.append(module)
            status = "✓ Using cache"
        elif exists and module in modules_to_encode:
            status = "⟳ Re-encoding (cache exists)"
        else:
            status = "⊕ New encoding"
        
        if verbose:
            print(f"  {module:12s}: {status}")
    
    # Load CSV
    if verbose:
        print(f"\n[Loading CSV]")
    df = pd.read_csv(csv_path)
    if verbose:
        print(f"  Loaded {len(df)} rows with {len(df.columns)} columns")
    
    columns_to_use = text_columns if text_columns is not None else DEFAULT_TEXT_COLUMNS
    
    # Check data availability
    has_smiles = smiles_column in df.columns
    has_icd = icd_column in df.columns
    has_dosage = dosage_column in df.columns
    
    if encode_admet and not has_smiles:
        if verbose:
            print(f"\n[WARNING] SMILES column not found, will skip ADMET encoding")
        encode_admet = False
    
    if encode_icd and not has_icd:
        if verbose:
            print(f"\n[WARNING] ICD column not found, will skip ICD encoding")
        encode_icd = False
    
    if encode_dosage and not has_dosage:
        if verbose:
            print(f"\n[WARNING] Dosage column not found, will skip dosage encoding")
        encode_dosage = False
    
    # Initialize device and model
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize variables
    drug_embs = disease_embs = criteria_embs = None
    text_features_matrix = None
    protocol_inclusion_matrix = protocol_exclusion_matrix = None
    tabular_features_matrix = tabular_feature_names = None
    admet_features_matrix = smiles_valid_indices = None
    icd_features_matrix = icd_valid_indices = None
    dosage_features_matrix = None
    
    model = tokenizer = None
    admet_encoder = icd_encoder = None
    
    # Step 1: Core Fields
    if 'core' in modules_to_encode:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 1/7] Encoding Core Fields")
            print(f"{'='*80}")
        
        if model is None:
            model, tokenizer = load_biobert_model(device, model_cache_dir, verbose)
        
        drug_embs, disease_embs, criteria_embs = batch_encode_core_fields(
            df=df, model=model, tokenizer=tokenizer, device=device,
            column_mapping=DEFAULT_COLUMN_MAPPING, batch_size=batch_size, verbose=verbose
        )
        
        cache.save_core_fields(drug_embs, disease_embs, criteria_embs)
        if verbose:
            print(f"  [✓] Core fields cached")
    else:
        if cache.cache_exists('core'):
            if verbose:
                print(f"\n{'='*80}")
                print(f"[Step 1/7] Loading Core Fields from Cache")
                print(f"{'='*80}")
            drug_embs, disease_embs, criteria_embs = cache.load_core_fields()
            if verbose:
                print(f"  [✓] Loaded from cache")
        else:
            raise FileNotFoundError(f"Core fields cache not found! Please encode 'core' module first.")
    
    # Step 2: Text Features
    if use_trialbench_style and 'text' in modules_to_encode:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 2/7] Encoding Text Features")
            print(f"{'='*80}")
        
        if model is None:
            model, tokenizer = load_biobert_model(device, model_cache_dir, verbose)
        
        text_features_matrix = batch_encode_text_features(
            df=df, text_columns=columns_to_use, model=model, tokenizer=tokenizer,
            device=device, batch_size=batch_size, verbose=verbose
        )
        
        cache.save_text_features(text_features_matrix)
        if verbose:
            print(f"  [✓] Text features cached")
            
    elif use_trialbench_style and cache.cache_exists('text'):
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 2/7] Loading Text Features from Cache")
            print(f"{'='*80}")
        text_features_matrix = cache.load_text_features()
        if verbose:
            print(f"  [✓] Loaded from cache")
    else:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 2/7] Skipping Text Features")
            print(f"{'='*80}")
    
    # Step 3: Protocols
    if encode_protocols and 'protocol' in modules_to_encode:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 3/7] Encoding Protocols")
            print(f"{'='*80}")
        
        if model is None:
            model, tokenizer = load_biobert_model(device, model_cache_dir, verbose)
        
        try:
            inclusion_embs, exclusion_embs = batch_encode_protocols(
                df=df, model=model, tokenizer=tokenizer, device=device,
                batch_size=batch_size, verbose=verbose
            )
            protocol_inclusion_matrix = inclusion_embs
            protocol_exclusion_matrix = exclusion_embs
            
            cache.save_protocol_features(protocol_inclusion_matrix, protocol_exclusion_matrix)
            if verbose:
                print(f"  [✓] Protocol features cached")
        except Exception as e:
            if verbose:
                print(f"  [ERROR] {e}")
            encode_protocols = False
            
    elif encode_protocols and cache.cache_exists('protocol'):
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 3/7] Loading Protocols from Cache")
            print(f"{'='*80}")
        protocol_inclusion_matrix, protocol_exclusion_matrix = cache.load_protocol_features()
        if verbose:
            print(f"  [✓] Loaded from cache")
    else:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 3/7] Skipping Protocol Encoding")
            print(f"{'='*80}")
    
    # Step 4: Tabular Features
    if TABULAR_CONFIG.ENABLE_TABULAR and 'tabular' in modules_to_encode:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 4/7] Encoding Tabular Features")
            print(f"{'='*80}")
        
        try:
            tabular_features_matrix, tabular_feature_names = encode_single_dataframe(
                df=df, fitted_encoder=None, mean_values=None,
                mode_values=None, feature_names=None, verbose=verbose
            )
            
            if tabular_features_matrix.size > 0:
                cache.save_tabular_features(tabular_features_matrix, tabular_feature_names)
                if verbose:
                    print(f"  [✓] Tabular features cached")
            else:
                tabular_features_matrix = None
        except Exception as e:
            if verbose:
                print(f"  [ERROR] {e}")
            tabular_features_matrix = None
            
    elif TABULAR_CONFIG.ENABLE_TABULAR and cache.cache_exists('tabular'):
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 4/7] Loading Tabular Features from Cache")
            print(f"{'='*80}")
        tabular_features_matrix, tabular_feature_names = cache.load_tabular_features()
        if verbose:
            print(f"  [✓] Loaded from cache")
    else:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 4/7] Skipping Tabular Features")
            print(f"{'='*80}")
    
    # Step 5: ADMET Features (FIXED: Always use zero-padding for invalid samples)
    if encode_admet and 'admet' in modules_to_encode:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 5/7] Encoding ADMET Features (Zero-Padding for Invalid)")
            print(f"{'='*80}")
        
        try:
            # Parse SMILES column first
            smiles_trials, smiles_valid_indices = parse_smiles_column(
                df=df, column_name=smiles_column, verbose=verbose
            )
            
            if len(smiles_trials) > 0:
                # CASE 1: At least one valid SMILES - encode with zero-padding for invalid
                if verbose:
                    print(f"  [INFO] Found {len(smiles_trials)} valid SMILES, encoding with ADMET model...")
                
                admet_model_path, admet_encoder = check_or_train_admet()
                admet_encoder.eval()
                
                admet_embeddings = batch_encode_smiles(
                    smiles_trials=smiles_trials, encoder=admet_encoder,
                    device=device, verbose=verbose
                )
                
                admet_dim = admet_embeddings.shape[1]
                # FIXED: Use zeros instead of NaN for initialization
                admet_features_matrix = np.zeros((len(df), admet_dim), dtype=np.float32)
                
                # Fill in valid SMILES embeddings
                for i, idx in enumerate(smiles_valid_indices):
                    admet_features_matrix[idx] = admet_embeddings[i]
                
                cache.save_admet_features(admet_features_matrix, smiles_valid_indices)
                if verbose:
                    valid_count = len(smiles_valid_indices)
                    zero_count = len(df) - valid_count
                    print(f"  [✓] ADMET features cached")
                    print(f"      Valid SMILES: {valid_count}/{len(df)} samples")
                    print(f"      Zero-padded: {zero_count}/{len(df)} samples")
            
            else:
                # CASE 2: No valid SMILES - create zero-padded matrix
                if verbose:
                    print(f"  [WARNING] No valid SMILES found in column '{smiles_column}'")
                    print(f"  [WARNING] All values are NaN, empty, or 'Not specified'")
                    print(f"  [INFO] Creating zero-padded ADMET features (768 dimensions)")
                    print(f"  [INFO] Skipping ADMET model loading (not needed for zero-padding)")
                
                # Standard ADMET dimension (no model needed)
                admet_dim = 768
                admet_features_matrix = np.zeros((len(df), admet_dim), dtype=np.float32)
                smiles_valid_indices = []
                
                cache.save_admet_features(admet_features_matrix, smiles_valid_indices)
                if verbose:
                    print(f"  [✓] Zero-padded ADMET cached (shape: {admet_features_matrix.shape})")
                    print(f"      All {len(df)} samples have zero ADMET features")
        
        except Exception as e:
            if verbose:
                print(f"  [ERROR] ADMET encoding failed: {e}")
                import traceback
                traceback.print_exc()
                print(f"  [INFO] Falling back to zero-padded ADMET features")
            
            admet_dim = 768
            admet_features_matrix = np.zeros((len(df), admet_dim), dtype=np.float32)
            smiles_valid_indices = []
            
            if verbose:
                print(f"  [✓] Zero-padded ADMET created as fallback (shape: {admet_features_matrix.shape})")
            
    elif encode_admet and cache.cache_exists('admet'):
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 5/7] Loading ADMET Features from Cache")
            print(f"{'='*80}")
        admet_features_matrix, smiles_valid_indices = cache.load_admet_features()
        if verbose:
            print(f"  [✓] Loaded from cache (shape: {admet_features_matrix.shape})")
    else:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 5/7] Skipping ADMET Features")
            print(f"{'='*80}")
    
    # Step 6: ICD Features (FIXED: Always use zero-padding for invalid samples)
    if encode_icd and 'icd' in modules_to_encode:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 6/7] Encoding ICD Features (Zero-Padding for Invalid)")
            print(f"{'='*80}")
        
        try:
            # Load encoder FIRST (same as original logic)
            icd_model_path, icd_encoder = check_or_train_icd()
            icd_encoder.eval()
            
            # Parse ICD column
            icd_trials, icd_valid_indices = parse_icd_column(
                df=df, column_name=icd_column, verbose=verbose
            )
            
            if len(icd_trials) > 0:
                # CASE 1: At least one valid ICD - encode with zero-padding for invalid
                if verbose:
                    print(f"  [INFO] Found {len(icd_trials)} valid ICD codes, encoding with ICD model...")
                
                icd_embeddings = batch_encode_icd(
                    icd_trials=icd_trials, encoder=icd_encoder,
                    device=device, verbose=verbose
                )
                
                icd_dim = icd_embeddings.shape[1]
                # FIXED: Use zeros instead of NaN for initialization
                icd_features_matrix = np.zeros((len(df), icd_dim), dtype=np.float32)
                
                # Fill in valid ICD embeddings
                for i, idx in enumerate(icd_valid_indices):
                    icd_features_matrix[idx] = icd_embeddings[i]
                
                cache.save_icd_features(icd_features_matrix, icd_valid_indices)
                if verbose:
                    valid_count = len(icd_valid_indices)
                    zero_count = len(df) - valid_count
                    print(f"  [✓] ICD features cached")
                    print(f"      Valid ICD codes: {valid_count}/{len(df)} samples")
                    print(f"      Zero-padded: {zero_count}/{len(df)} samples")
            
            else:
                # CASE 2: No valid ICD codes - create zero-padded matrix
                # Encoder already loaded, get dimension from it
                if verbose:
                    print(f"  [WARNING] No valid ICD codes found in column '{icd_column}'")
                    print(f"  [WARNING] All values are NaN, empty, or 'Not specified'")
                    print(f"  [INFO] Getting dimension from loaded ICD encoder...")
                
                # Try to get dimension from encoder
                try:
                    if hasattr(icd_encoder, 'embedding_dim'):
                        icd_dim = icd_encoder.embedding_dim
                    elif hasattr(icd_encoder, 'output_dim'):
                        icd_dim = icd_encoder.output_dim
                    else:
                        # Encode a dummy sample to get dimension
                        dummy_encoding = icd_encoder.forward_code_lst3([[[]]]).cpu().numpy()
                        icd_dim = dummy_encoding.shape[1]
                    
                    if verbose:
                        print(f"  [INFO] ICD encoder output dimension: {icd_dim}")
                except Exception as dim_error:
                    if verbose:
                        print(f"  [WARNING] Could not determine ICD dimension from encoder: {dim_error}")
                        print(f"  [INFO] Using default dimension: 768")
                    icd_dim = 768
                
                icd_features_matrix = np.zeros((len(df), icd_dim), dtype=np.float32)
                icd_valid_indices = []
                
                cache.save_icd_features(icd_features_matrix, icd_valid_indices)
                if verbose:
                    print(f"  [✓] Zero-padded ICD cached (shape: {icd_features_matrix.shape})")
                    print(f"      All {len(df)} samples have zero ICD features")
        
        except Exception as e:
            if verbose:
                print(f"  [ERROR] ICD encoding failed: {e}")
                import traceback
                traceback.print_exc()
                print(f"  [INFO] Falling back to zero-padded ICD features")
            
            icd_dim = 768
            icd_features_matrix = np.zeros((len(df), icd_dim), dtype=np.float32)
            icd_valid_indices = []
            
            if verbose:
                print(f"  [✓] Zero-padded ICD created as fallback (shape: {icd_features_matrix.shape})")
            
    elif encode_icd and cache.cache_exists('icd'):
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 6/7] Loading ICD Features from Cache")
            print(f"{'='*80}")
        icd_features_matrix, icd_valid_indices = cache.load_icd_features()
        if verbose:
            print(f"  [✓] Loaded from cache (shape: {icd_features_matrix.shape})")
    else:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 6/7] Skipping ICD Features")
            print(f"{'='*80}")
    
    # Step 7: Dosage Features
    if encode_dosage and 'dosage' in modules_to_encode:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 7/7] Encoding Dosage Features")
            print(f"{'='*80}")
        
        try:
            if model is None:
                model, tokenizer = load_biobert_model(device, model_cache_dir, verbose)
            
            dosage_features_matrix = batch_encode_dosage(
                df=df, dosage_column=dosage_column, model=model, 
                tokenizer=tokenizer, device=device, batch_size=batch_size, verbose=verbose
            )
            
            if dosage_features_matrix is not None:
                cache.save_dosage_features(dosage_features_matrix)
                if verbose:
                    print(f"  [✓] Dosage features cached")
        except Exception as e:
            if verbose:
                print(f"  [ERROR] {e}")
            dosage_features_matrix = None
            
    elif encode_dosage and cache.cache_exists('dosage'):
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 7/7] Loading Dosage Features from Cache")
            print(f"{'='*80}")
        dosage_features_matrix = cache.load_dosage_features()
        if verbose:
            print(f"  [✓] Loaded from cache")
    else:
        if verbose:
            print(f"\n{'='*80}")
            print(f"[Step 7/7] Skipping Dosage Features")
            print(f"{'='*80}")
    
    # Step 8: Assemble Dataset (FIXED: Always create tensor, no NaN checks needed)
    if verbose:
        print(f"\n{'='*80}")
        print(f"[Step 8/8] Assembling Dataset")
        print(f"{'='*80}")
    
    encoded_records = []
    iterator = tqdm(range(len(df)), desc="  Creating dataset") if verbose else range(len(df))
    
    for idx in iterator:
        drug_emb = torch.from_numpy(drug_embs[idx]).float()
        disease_emb = torch.from_numpy(disease_embs[idx]).float()
        criteria_emb = torch.from_numpy(criteria_embs[idx]).float()
        failure_reason = df.iloc[idx]['failure_reason'] if 'failure_reason' in df.columns else ""
        
        if pd.isnull(failure_reason):
            failure_reason = ""
        
        text_features = None
        if text_features_matrix is not None:
            text_features = torch.from_numpy(text_features_matrix[idx]).float()
        
        protocol_inclusion = None
        protocol_exclusion = None
        if encode_protocols and protocol_inclusion_matrix is not None:
            protocol_inclusion = torch.from_numpy(protocol_inclusion_matrix[idx]).float()
            protocol_exclusion = torch.from_numpy(protocol_exclusion_matrix[idx]).float()
        
        tabular_features = None
        if tabular_features_matrix is not None:
            tabular_features = torch.from_numpy(tabular_features_matrix[idx]).float()
        
        # ADMET features (FIXED: Always create tensor, all samples have valid embeddings or zeros)
        admet_features = None
        if admet_features_matrix is not None:
            admet_vec = admet_features_matrix[idx]
            # Always create tensor - no NaN checks needed (all zeros or valid embeddings)
            admet_features = torch.from_numpy(admet_vec).float()
        
        # ICD features (FIXED: Always create tensor, all samples have valid embeddings or zeros)
        icd_features = None
        if icd_features_matrix is not None:
            icd_vec = icd_features_matrix[idx]
            # Always create tensor - no NaN checks needed (all zeros or valid embeddings)
            icd_features = torch.from_numpy(icd_vec).float()
        
        dosage_features = None
        if dosage_features_matrix is not None:
            dosage_features = torch.from_numpy(dosage_features_matrix[idx]).float()
        
        dataset_entry = ClinicalDataset(
            intervention_intervention_name=drug_emb,
            condition_browse_mesh_term=disease_emb,
            eligibility_criteria_textblock=criteria_emb,
            failure_reason=failure_reason,
            text_features=text_features,
            protocol_inclusion=protocol_inclusion,
            protocol_exclusion=protocol_exclusion,
            tabular_features=tabular_features,
            admet_features=admet_features,
            icd_features=icd_features,
            dosage_features=dosage_features
        )
        encoded_records.append(dataset_entry)
    
    torch.save(encoded_records, out_path)
    
    if verbose:
        print(f"\n  [✓] Dataset assembled: {len(encoded_records)} samples")
        print(f"\n{'='*80}")
        print(f"[Output Summary]")
        print(f"{'='*80}")
        print(f"\n  Saved to: {out_path}")
        print(f"  Cache directory: {cache.cache_dir}")
        print(f"  Modules from cache: {modules_from_cache}")
        print(f"  Modules re-encoded: {list(modules_to_encode)}")
        print(f"\n{'='*80}")
    
    return out_path