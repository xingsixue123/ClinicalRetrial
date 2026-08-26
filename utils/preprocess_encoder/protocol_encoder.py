"""
Protocol Encoder for Inclusion/Exclusion Criteria
处理 inclusion 和 exclusion 文本的 BioBERT 编码

支持多种 Pooling 策略:
- Mean Pooling (平均池化)
- Max Pooling (最大池化)
- Min Pooling (最小池化)
- Flatten Pooling (拼接所有向量)
"""

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List, Tuple
import ast


# ==================== 配置区域 ====================
# 当前使用的 Pooling 策略
CURRENT_POOLING = "max"  # 可选: "mean", "max", "min", "flatten"

# Flatten pooling 的最大句子数限制
MAX_SENTENCES_FOR_FLATTEN = 10  # 防止维度过大
# ==================================================


def parse_criteria_list(text):
    """
    解析存储为字符串的列表
    
    Args:
        text: 可能是字符串形式的列表，如 "['sentence1', 'sentence2']"
    
    Returns:
        list of str: 解析后的句子列表
    """
    if pd.isnull(text) or text is None:
        return []
    
    if isinstance(text, list):
        return text
    
    if isinstance(text, str):
        text = text.strip()
        if text == "" or text == "[]":
            return []
        
        try:
            # 尝试使用 ast.literal_eval 解析
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(s).strip() for s in parsed if str(s).strip()]
            else:
                return []
        except:
            # 如果解析失败，按换行符分割
            sentences = text.split('\n')
            return [s.strip() for s in sentences if s.strip()]
    
    return []


def clean_sentence(sentence: str) -> str:
    """
    清理单个句子
    
    Args:
        sentence: 原始句子
    
    Returns:
        str: 清理后的句子
    """
    if not sentence:
        return ""
    
    sentence = str(sentence).lower().strip()
    return sentence


def encode_criteria_sentences(sentences: List[str], model, tokenizer, device, batch_size=32) -> torch.Tensor:
    """
    批量编码 criteria 句子列表
    
    Args:
        sentences: 句子列表
        model: BioBERT 模型
        tokenizer: tokenizer
        device: 设备
        batch_size: 批次大小
    
    Returns:
        torch.Tensor: (num_sentences, 768) 的编码矩阵，如果为空则返回 (1, 768) 的零向量
    """
    # 清理句子
    cleaned_sentences = [clean_sentence(s) for s in sentences]
    # 过滤空句子
    valid_sentences = [s for s in cleaned_sentences if s]
    
    # 如果没有有效句子，返回零向量
    if not valid_sentences:
        return torch.zeros(1, 768, dtype=torch.float32)
    
    all_embeddings = []
    
    # 分批处理
    for i in range(0, len(valid_sentences), batch_size):
        batch_sentences = valid_sentences[i:i + batch_size]
        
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
        
        # 移到 CPU
        cls_embeddings_cpu = cls_embeddings.detach().cpu()
        all_embeddings.append(cls_embeddings_cpu)
    
    # Concatenate all batches
    result = torch.cat(all_embeddings, dim=0)  # shape: (num_sentences, 768)
    
    return result


def apply_pooling(embeddings_matrix: torch.Tensor, pooling_type: str = "mean") -> torch.Tensor:
    """
    对句子嵌入矩阵应用不同的池化策略
    
    Args:
        embeddings_matrix: (num_sentences, 768) 的句子嵌入矩阵
        pooling_type: 池化类型，可选 "mean", "max", "min", "flatten"
    
    Returns:
        torch.Tensor: 池化后的向量
            - mean/max/min: (768,)
            - flatten: (num_sentences * 768,) 或 (MAX_SENTENCES_FOR_FLATTEN * 768,)
    """
    if embeddings_matrix.shape[0] == 0:
        # 空矩阵，返回零向量
        if pooling_type == "flatten":
            return torch.zeros(MAX_SENTENCES_FOR_FLATTEN * 768, dtype=torch.float32)
        else:
            return torch.zeros(768, dtype=torch.float32)
    
    if pooling_type == "mean":
        # ===== Mean Pooling (平均池化) =====
        # 对所有句子的嵌入取平均
        pooled = torch.mean(embeddings_matrix, dim=0)  # (768,)
        return pooled
    
    elif pooling_type == "max":
        # ===== Max Pooling (最大池化) =====
        # 对每个维度取所有句子的最大值
        pooled, _ = torch.max(embeddings_matrix, dim=0)  # (768,)
        return pooled
    
    elif pooling_type == "min":
        # ===== Min Pooling (最小池化) =====
        # 对每个维度取所有句子的最小值
        pooled, _ = torch.min(embeddings_matrix, dim=0)  # (768,)
        return pooled
    
    elif pooling_type == "flatten":
        # ===== Flatten Pooling (拼接所有向量) =====
        # 将所有句子的嵌入拼接成一个长向量
        num_sentences = embeddings_matrix.shape[0]
        
        if num_sentences <= MAX_SENTENCES_FOR_FLATTEN:
            # 句子数不超过限制，直接拼接
            flattened = embeddings_matrix.flatten()  # (num_sentences * 768,)
            # 填充到固定长度
            target_size = MAX_SENTENCES_FOR_FLATTEN * 768
            if flattened.shape[0] < target_size:
                padding = torch.zeros(target_size - flattened.shape[0], dtype=torch.float32)
                flattened = torch.cat([flattened, padding])
        else:
            # 句子数超过限制，只取前 MAX_SENTENCES_FOR_FLATTEN 个
            truncated = embeddings_matrix[:MAX_SENTENCES_FOR_FLATTEN, :]
            flattened = truncated.flatten()  # (MAX_SENTENCES_FOR_FLATTEN * 768,)
        
        return flattened
    
    else:
        raise ValueError(f"Unknown pooling type: {pooling_type}. Choose from 'mean', 'max', 'min', 'flatten'")


def encode_inclusion_exclusion_pair(
    inclusion_texts: List[str],
    exclusion_texts: List[str],
    model,
    tokenizer,
    device,
    batch_size=32,
    pooling_type=None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    编码一对 inclusion 和 exclusion 文本
    
    Args:
        inclusion_texts: inclusion 句子列表
        exclusion_texts: exclusion 句子列表
        model: BioBERT 模型
        tokenizer: tokenizer
        device: 设备
        batch_size: 批次大小
        pooling_type: 池化类型，如果为 None 则使用 CURRENT_POOLING
    
    Returns:
        Tuple[torch.Tensor, torch.Tensor]: 
            - inclusion_embedding: 池化后的向量
            - exclusion_embedding: 池化后的向量
    """
    if pooling_type is None:
        pooling_type = CURRENT_POOLING
    
    # 编码 inclusion
    inclusion_matrix = encode_criteria_sentences(inclusion_texts, model, tokenizer, device, batch_size)
    # 应用池化
    inclusion_embedding = apply_pooling(inclusion_matrix, pooling_type)
    
    # 编码 exclusion
    exclusion_matrix = encode_criteria_sentences(exclusion_texts, model, tokenizer, device, batch_size)
    # 应用池化
    exclusion_embedding = apply_pooling(exclusion_matrix, pooling_type)
    
    return inclusion_embedding, exclusion_embedding


def batch_encode_protocols(
    df: pd.DataFrame,
    model,
    tokenizer,
    device,
    batch_size=32,
    pooling_type=None,
    verbose=True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    批量编码整个 DataFrame 中的所有 protocols
    
    Args:
        df: DataFrame，包含以下列：
            - 'eligibility/incl_text/age_only'
            - 'eligibility/incl_text/without_age'
            - 'eligibility/excl_text/age_only'
            - 'eligibility/excl_text/without_age'
        model: BioBERT 模型
        tokenizer: tokenizer
        device: 设备
        batch_size: 批次大小
        pooling_type: 池化类型，如果为 None 则使用 CURRENT_POOLING
        verbose: 是否显示进度条
    
    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - inclusion_embeddings: (num_samples, emb_dim) numpy array
            - exclusion_embeddings: (num_samples, emb_dim) numpy array
            
            其中 emb_dim:
                - mean/max/min: 768
                - flatten: MAX_SENTENCES_FOR_FLATTEN * 768
    """
    if pooling_type is None:
        pooling_type = CURRENT_POOLING
    
    # 定义列名
    incl_col_age = 'eligibility/incl_text/age_only'
    incl_col_no_age = 'eligibility/incl_text/without_age'
    excl_col_age = 'eligibility/excl_text/age_only'
    excl_col_no_age = 'eligibility/excl_text/without_age'
    
    # 检查列是否存在
    required_cols = [incl_col_age, incl_col_no_age, excl_col_age, excl_col_no_age]
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        if verbose:
            print(f"[WARNING] Missing columns: {missing_cols}")
            print(f"[WARNING] Will use empty lists for missing columns")
    
    if verbose:
        print(f"[INFO] Using pooling strategy: {pooling_type.upper()}")
        if pooling_type == "flatten":
            print(f"[INFO] Max sentences for flatten: {MAX_SENTENCES_FOR_FLATTEN}")
    
    num_samples = len(df)
    inclusion_embeddings = []
    exclusion_embeddings = []
    
    iterator = tqdm(range(num_samples), desc=f"Encoding protocols ({pooling_type})") if verbose else range(num_samples)
    
    for idx in iterator:
        row = df.iloc[idx]
        
        # 合并 inclusion 文本
        inclusion_texts = []
        if incl_col_age in df.columns:
            inclusion_texts.extend(parse_criteria_list(row[incl_col_age]))
        if incl_col_no_age in df.columns:
            inclusion_texts.extend(parse_criteria_list(row[incl_col_no_age]))
        
        # 合并 exclusion 文本
        exclusion_texts = []
        if excl_col_age in df.columns:
            exclusion_texts.extend(parse_criteria_list(row[excl_col_age]))
        if excl_col_no_age in df.columns:
            exclusion_texts.extend(parse_criteria_list(row[excl_col_no_age]))
        
        # 编码
        incl_emb, excl_emb = encode_inclusion_exclusion_pair(
            inclusion_texts,
            exclusion_texts,
            model,
            tokenizer,
            device,
            batch_size,
            pooling_type
        )
        
        inclusion_embeddings.append(incl_emb.numpy())
        exclusion_embeddings.append(excl_emb.numpy())
    
    # 转换为 numpy array
    inclusion_embeddings = np.stack(inclusion_embeddings, axis=0)  # (num_samples, emb_dim)
    exclusion_embeddings = np.stack(exclusion_embeddings, axis=0)  # (num_samples, emb_dim)
    
    if verbose:
        print(f"[✓] Protocol encoding complete:")
        print(f"    Pooling strategy: {pooling_type.upper()}")
        print(f"    Inclusion embeddings: {inclusion_embeddings.shape}")
        print(f"    Exclusion embeddings: {exclusion_embeddings.shape}")
    
    return inclusion_embeddings, exclusion_embeddings


def concatenate_inclusion_exclusion(
    inclusion_embeddings: np.ndarray,
    exclusion_embeddings: np.ndarray
) -> np.ndarray:
    """
    拼接 inclusion 和 exclusion embeddings
    
    Args:
        inclusion_embeddings: (num_samples, emb_dim)
        exclusion_embeddings: (num_samples, emb_dim)
    
    Returns:
        np.ndarray: (num_samples, 2 * emb_dim) 拼接后的向量
    """
    concatenated = np.concatenate([inclusion_embeddings, exclusion_embeddings], axis=1)
    return concatenated


# ==================== Pooling 策略说明 ====================
"""
各种 Pooling 策略的特点:

1. Mean Pooling (平均池化) - 原始方法
   - 维度: 768
   - 特点: 捕捉所有句子的平均语义
   - 适用: 大多数情况，信息平衡
   - 缺点: 可能丢失极端值信息

2. Max Pooling (最大池化) - 当前使用
   - 维度: 768
   - 特点: 每个维度取最大值，突出显著特征
   - 适用: 想要捕捉最强烈的语义信号
   - 优点: 对关键信息敏感

3. Min Pooling (最小池化)
   - 维度: 768
   - 特点: 每个维度取最小值
   - 适用: 某些特殊场景（较少使用）
   - 注意: 实际应用中较少见

4. Flatten Pooling (拼接所有向量)
   - 维度: MAX_SENTENCES_FOR_FLATTEN * 768 (默认 7680)
   - 特点: 保留所有句子的完整信息
   - 适用: 想要保留句子级别的详细信息
   - 缺点: 维度大幅增加，可能过拟合

切换方法:
只需修改顶部的 CURRENT_POOLING 变量即可
"""

# ==================== 使用示例 ====================
"""
# 示例 1: 使用默认配置（当前设置）
inclusion_embs, exclusion_embs = batch_encode_protocols(
    df, model, tokenizer, device, batch_size=32, verbose=True
)

# 示例 2: 显式指定 pooling 类型
inclusion_embs, exclusion_embs = batch_encode_protocols(
    df, model, tokenizer, device, 
    batch_size=32, 
    pooling_type="max",  # 可选: "mean", "max", "min", "flatten"
    verbose=True
)

# 示例 3: 测试不同 pooling 策略
for pooling in ["mean", "max", "min", "flatten"]:
    print(f"\n{'='*50}")
    print(f"Testing {pooling.upper()} pooling")
    print(f"{'='*50}")
    
    incl_embs, excl_embs = batch_encode_protocols(
        df, model, tokenizer, device,
        pooling_type=pooling,
        verbose=True
    )
    
    # 训练模型并评估...
"""


# # ========== 测试脚本 ==========
# if __name__ == "__main__":
#     """
#     测试不同 pooling 策略
#     """
#     import pandas as pd
#     from transformers import AutoTokenizer, AutoModel
    
#     # 创建测试数据
#     test_data = {
#         'eligibility/incl_text/age_only': [
#             "['Age 18-65 years', 'Must be adult']",
#             "['Age over 21']"
#         ],
#         'eligibility/incl_text/without_age': [
#             "['Has diagnosis of diabetes', 'Willing to participate']",
#             "['Healthy volunteers']"
#         ],
#         'eligibility/excl_text/age_only': [
#             "['Under 18', 'Over 80']",
#             "[]"
#         ],
#         'eligibility/excl_text/without_age': [
#             "['Pregnant women', 'History of cancer']",
#             "['Severe illness']"
#         ]
#     }
    
#     df = pd.DataFrame(test_data)
    
#     # 加载模型
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model_name = "dmis-lab/biobert-base-cased-v1.2"
    
#     print(f"Loading BioBERT: {model_name}")
#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     model = AutoModel.from_pretrained(model_name).to(device)
#     model.eval()
    
#     # 测试所有 pooling 策略
#     pooling_strategies = ["mean", "max", "min", "flatten"]
    
#     for pooling in pooling_strategies:
#         print(f"\n{'='*60}")
#         print(f"Testing {pooling.upper()} Pooling")
#         print(f"{'='*60}")
        
#         incl_embs, excl_embs = batch_encode_protocols(
#             df, model, tokenizer, device, 
#             batch_size=32, 
#             pooling_type=pooling,
#             verbose=True
#         )
        
#         print(f"\nInclusion embeddings shape: {incl_embs.shape}")
#         print(f"Exclusion embeddings shape: {excl_embs.shape}")
        
#         # 拼接
#         concat_embs = concatenate_inclusion_exclusion(incl_embs, excl_embs)
#         print(f"Concatenated embeddings shape: {concat_embs.shape}")