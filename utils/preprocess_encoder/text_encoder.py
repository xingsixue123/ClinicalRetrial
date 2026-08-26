"""
Text Features Encoder
处理 text_features 的 BioBERT 编码和平均池化
"""

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List, Optional


def clean_text(text):
    """
    清理文本
    
    Args:
        text: 原始文本
    
    Returns:
        str: 清理后的文本
    """
    if pd.isnull(text) or text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    
    text = text.lower()
    text_split = text.split('\n')
    text_split = [line.strip() for line in text_split if len(line.strip()) > 0]
    return ' '.join(text_split)


def biobert_encoder_batch(sentences, model, tokenizer, device, batch_size=32):
    """
    批量句子编码 - 确保返回 CPU tensor
    
    Args:
        sentences: 句子列表 (list of strings)
        model: BioBERT 模型
        tokenizer: tokenizer
        device: 设备
        batch_size: 批次大小
    
    Returns:
        torch.Tensor: (len(sentences), 768) 的 embedding 矩阵（在 CPU 上）
    """
    all_embeddings = []
    
    # 分批处理
    for i in range(0, len(sentences), batch_size):
        batch_sentences = sentences[i:i + batch_size]
        
        # Tokenize batch
        inputs = tokenizer(
            batch_sentences, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=512
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Forward pass
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Extract [CLS] embeddings
        cls_embeddings = outputs.last_hidden_state[:, 0, :]  # shape: (batch_size, 768)
        
        # 关键：确保 detach 并移到 CPU
        cls_embeddings_cpu = cls_embeddings.detach().cpu()
        all_embeddings.append(cls_embeddings_cpu)
    
    # Concatenate all batches（所有 tensor 都在 CPU 上）
    result = torch.cat(all_embeddings, dim=0)  # shape: (len(sentences), 768)
    
    return result


def batch_encode_column(texts, model, tokenizer, device, batch_size=32):
    """
    批量编码一列文本（带 null 处理）- 确保返回 numpy array
    
    Args:
        texts: 文本列表
        model: BioBERT 模型
        tokenizer: tokenizer
        device: 设备
        batch_size: 批次大小
    
    Returns:
        numpy array of shape (len(texts), 768)
    """
    # 清理文本
    cleaned_texts = [clean_text(text) if text else "" for text in texts]
    
    # 找出哪些是空文本
    null_mask = [text.strip() == "" for text in cleaned_texts]
    non_null_indices = [i for i, is_null in enumerate(null_mask) if not is_null]
    non_null_texts = [cleaned_texts[i] for i in non_null_indices]
    
    # 初始化结果矩阵（全部用 0.5 填充）
    result_embeddings = np.full((len(texts), 768), 0.5, dtype=np.float32)
    
    # 如果有非空文本，进行批量编码
    if non_null_texts:
        # 使用批量编码（返回 CPU tensor）
        encoded = biobert_encoder_batch(non_null_texts, model, tokenizer, device, batch_size)
        
        # 确保转换为 numpy
        if isinstance(encoded, torch.Tensor):
            # 已经在 CPU 上了，直接转 numpy
            encoded_np = encoded.numpy()
        else:
            encoded_np = encoded
        
        # 将编码结果填充到对应位置
        for i, orig_idx in enumerate(non_null_indices):
            result_embeddings[orig_idx] = encoded_np[i]
    
    return result_embeddings


def batch_encode_text_features(
    df: pd.DataFrame,
    text_columns: List[str],
    model,
    tokenizer,
    device,
    batch_size: int = 32,
    verbose: bool = True
) -> Optional[np.ndarray]:
    """
    批量编码 text_features 列并进行平均池化
    
    Args:
        df: DataFrame，包含 text_columns 中指定的列
        text_columns: 要编码的文本列名列表
        model: BioBERT 模型
        tokenizer: tokenizer
        device: 设备
        batch_size: 批次大小
        verbose: 是否显示进度条
    
    Returns:
        Optional[np.ndarray]: (num_samples, 768) 的平均 embedding 矩阵，如果没有可用列则返回 None
    """
    # 检查哪些列在 DataFrame 中存在
    text_features_available = [c for c in text_columns if c in df.columns]
    text_features_missing = [c for c in text_columns if c not in df.columns]
    
    if verbose:
        print(f"\n[Text Features Encoding]")
        print(f"  Requested: {len(text_columns)} columns")
        print(f"  Available: {len(text_features_available)} columns")
        print(f"  Missing: {len(text_features_missing)} columns")
        
        if text_features_available:
            print(f"\n  Available text columns:")
            for col in text_features_available:
                non_empty = df[col].notna().sum()
                print(f"    ✓ {col:50s} ({non_empty}/{len(df)} non-empty)")
        
        if text_features_missing:
            print(f"\n  Missing text columns (will be ignored):")
            for col in text_features_missing:
                print(f"    ✗ {col}")
    
    # 如果没有可用列，返回 None
    if not text_features_available:
        if verbose:
            print(f"\n  [WARNING] No text columns available, skipping text_features encoding")
        return None
    
    # 批量编码每一列
    all_text_embs = []
    
    iterator = tqdm(text_features_available, desc="  Encoding text columns") if verbose else text_features_available
    
    for col in iterator:
        col_texts = df[col].fillna("").astype(str).tolist()
        col_embs = batch_encode_column(col_texts, model, tokenizer, device, batch_size)
        all_text_embs.append(col_embs)  # (n_samples, 768) numpy array
    
    # 对每个样本，对其所有文本列的 embedding 求平均
    # all_text_embs: list of (n_samples, 768) -> stack -> (n_cols, n_samples, 768)
    all_text_embs_stacked = np.stack(all_text_embs, axis=0)  # (n_cols, n_samples, 768)
    text_features_matrix = np.mean(all_text_embs_stacked, axis=0)  # (n_samples, 768)
    
    if verbose:
        print(f"\n  [✓] Text features encoded: shape {text_features_matrix.shape}")
        print(f"      Averaged from {len(text_features_available)} columns")
    
    return text_features_matrix


# # ========== 使用示例 ==========
# if __name__ == "__main__":
#     """
#     测试脚本
#     """
#     import pandas as pd
#     from transformers import AutoTokenizer, AutoModel
    
#     # 创建测试数据
#     test_data = {
#         'brief_title': [
#             'Study of Aspirin for Headache',
#             'Metformin Trial for Diabetes',
#             'Placebo Control Study'
#         ],
#         'brief_summary': [
#             'This study evaluates the efficacy of aspirin in treating headaches.',
#             'Testing metformin efficacy in type 2 diabetes patients.',
#             'Control group study with placebo treatment.'
#         ],
#         'detailed_description': [
#             'A randomized controlled trial examining aspirin effects.',
#             'Double-blind study of metformin versus placebo.',
#             'Healthy volunteers receiving placebo.'
#         ],
#         'keyword': [
#             'aspirin, headache, pain relief',
#             'metformin, diabetes, glycemic control',
#             'placebo, healthy volunteers'
#         ],
#         'condition': [
#             'Headache',
#             'Type 2 Diabetes Mellitus',
#             'Healthy'
#         ]
#     }
    
#     df = pd.DataFrame(test_data)
    
#     # 定义要使用的文本列
#     text_columns = [
#         'brief_title',
#         'brief_summary',
#         'detailed_description',
#         'keyword',
#         'condition',
#         'non_existent_column'  # 测试缺失列
#     ]
    
#     # 加载模型
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model_name = "dmis-lab/biobert-base-cased-v1.2"
    
#     print(f"Loading BioBERT: {model_name}")
#     print(f"Device: {device}\n")
    
#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     model = AutoModel.from_pretrained(model_name).to(device)
#     model.eval()
    
#     # 批量编码 text_features
#     text_features_matrix = batch_encode_text_features(
#         df=df,
#         text_columns=text_columns,
#         model=model,
#         tokenizer=tokenizer,
#         device=device,
#         batch_size=32,
#         verbose=True
#     )
    
#     if text_features_matrix is not None:
#         print(f"\n{'='*80}")
#         print(f"Results:")
#         print(f"  Text features matrix shape: {text_features_matrix.shape}")
#         print(f"  Sample embedding (first 10 dims): {text_features_matrix[0, :10]}")
#         print(f"  All values should be different from 0.5 (null embedding)")
#         print(f"  Check: {not np.allclose(text_features_matrix[0], 0.5)}")