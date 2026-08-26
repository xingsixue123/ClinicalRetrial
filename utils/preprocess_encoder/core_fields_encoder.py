"""
Core Fields Encoder
处理核心字段的 BioBERT 编码：intervention_name, disease, criteria
"""

import torch
import numpy as np
import pandas as pd
import sys
import os
from typing import Dict, Tuple
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from utils.preprocess_encoder.text_encoder import batch_encode_column


# 核心字段的列名映射
DEFAULT_COLUMN_MAPPING = {
    'drug_name': 'intervention/intervention_name',
    'disease': 'condition_browse/mesh_term',
    'criteria': 'eligibility/criteria/textblock',
    'failure_reason': 'failure_reason'
}


def batch_encode_core_fields(
    df: pd.DataFrame,
    model,
    tokenizer,
    device,
    column_mapping: Dict[str, str] = None,
    batch_size: int = 32,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    批量编码核心字段
    
    Args:
        df: DataFrame
        model: BioBERT 模型
        tokenizer: tokenizer
        device: 设备
        column_mapping: 列名映射字典，默认使用 DEFAULT_COLUMN_MAPPING
        batch_size: 批次大小
        verbose: 是否显示详细信息
    
    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]:
            - drug_embeddings: (num_samples, 768)
            - disease_embeddings: (num_samples, 768)
            - criteria_embeddings: (num_samples, 768)
    """
    if column_mapping is None:
        column_mapping = DEFAULT_COLUMN_MAPPING
    
    if verbose:
        print(f"\n[Core Fields Encoding]")
        print(f"  Column mapping:")
        for key, col in column_mapping.items():
            if key != 'failure_reason':  # failure_reason 不需要编码
                exists = col in df.columns
                status = "✓" if exists else "✗"
                print(f"    {status} {key:20s} <- {col}")
    
    # 准备文本列表
    drug_col = column_mapping['drug_name']
    disease_col = column_mapping['disease']
    criteria_col = column_mapping['criteria']
    
    drug_texts = df[drug_col].fillna("").astype(str).tolist() if drug_col in df.columns else [""] * len(df)
    disease_texts = df[disease_col].fillna("").astype(str).tolist() if disease_col in df.columns else [""] * len(df)
    criteria_texts = df[criteria_col].fillna("").astype(str).tolist() if criteria_col in df.columns else [""] * len(df)
    
    # 编码各个字段
    if verbose:
        print(f"\n  Encoding fields:")
    
    if verbose:
        print(f"    → {column_mapping['drug_name']} ({len(drug_texts)} samples)...")
    drug_embs = batch_encode_column(drug_texts, model, tokenizer, device, batch_size)
    
    if verbose:
        print(f"    → {column_mapping['disease']} ({len(disease_texts)} samples)...")
    disease_embs = batch_encode_column(disease_texts, model, tokenizer, device, batch_size)
    
    if verbose:
        print(f"    → {column_mapping['criteria']} ({len(criteria_texts)} samples)...")
    criteria_embs = batch_encode_column(criteria_texts, model, tokenizer, device, batch_size)
    
    if verbose:
        print(f"\n  [✓] Core fields encoded")
        print(f"      Drug embeddings: {drug_embs.shape}")
        print(f"      Disease embeddings: {disease_embs.shape}")
        print(f"      Criteria embeddings: {criteria_embs.shape}")
    
    return drug_embs, disease_embs, criteria_embs


# # ========== 使用示例 ==========
# if __name__ == "__main__":
#     """
#     测试脚本
#     """
#     import pandas as pd
#     from transformers import AutoTokenizer, AutoModel
    
#     # 创建测试数据
#     test_data = {
#         'intervention/intervention_name': ['Aspirin', 'Metformin', 'Placebo'],
#         'condition_browse/mesh_term': ['Headache', 'Type 2 Diabetes', 'Healthy'],
#         'eligibility/criteria/textblock': [
#             'Age 18-65, no pregnancy, willing to participate',
#             'Diagnosed type 2 diabetes, HbA1c > 7%, BMI 25-40',
#             'Healthy volunteers, age 18-80, no chronic diseases'
#         ],
#         'failure_reason': ['', 'efficacy', '']
#     }
    
#     df = pd.DataFrame(test_data)
    
#     # 加载模型
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model_name = "dmis-lab/biobert-base-cased-v1.2"
    
#     print(f"Loading BioBERT: {model_name}")
#     print(f"Device: {device}")
    
#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     model = AutoModel.from_pretrained(model_name).to(device)
#     model.eval()
    
#     # 批量编码核心字段
#     drug_embs, disease_embs, criteria_embs = batch_encode_core_fields(
#         df=df,
#         model=model,
#         tokenizer=tokenizer,
#         device=device,
#         batch_size=32,
#         verbose=True
#     )
    
#     print(f"\n{'='*80}")
#     print(f"Results:")
#     print(f"  Drug embeddings: {drug_embs.shape}")
#     print(f"  Disease embeddings: {disease_embs.shape}")
#     print(f"  Criteria embeddings: {criteria_embs.shape}")
#     print(f"\n  Sample drug embedding (first 10 dims): {drug_embs[0, :10]}")
#     print(f"  Sample disease embedding (first 10 dims): {disease_embs[0, :10]}")
#     print(f"  Sample criteria embedding (first 10 dims): {criteria_embs[0, :10]}")