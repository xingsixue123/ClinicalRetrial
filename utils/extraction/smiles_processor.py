"""
SMILES Validation and Processing Module

统一处理 SMILES 数据的验证、解析和清洗功能
"""

import pandas as pd
import ast
from rdkit import Chem
from typing import List, Tuple, Optional
import warnings


def validate_smiles(smiles_str: str) -> bool:
    """
    验证单个 SMILES 字符串是否有效
    
    Args:
        smiles_str: SMILES 字符串
    
    Returns:
        bool: 是否为有效的 SMILES
    """
    try:
        mol = Chem.MolFromSmiles(smiles_str)
        return mol is not None
    except:
        return False


def parse_smiles_column(df: pd.DataFrame, 
                       column_name: str = 'smiless',
                       verbose: bool = True) -> Tuple[List[List[str]], List[int]]:
    """
    从 DataFrame 中解析 SMILES 列
    
    该函数处理以下情况：
    - 列中存储的是字符串形式的列表（需要用 ast.literal_eval 解析）
    - 过滤掉 None 和无效的 SMILES
    - 只保留至少有一个有效 SMILES 的样本
    
    Args:
        df: 包含 SMILES 数据的 DataFrame
        column_name: SMILES 列的名称，默认 'smiless'
        verbose: 是否显示详细信息
    
    Returns:
        Tuple[List[List[str]], List[int]]: 
            - smiles_trials: 每个试验的有效 SMILES 列表
            - valid_indices: 对应的原始 DataFrame 索引
    
    Example:
        >>> df = pd.read_csv('data.csv')
        >>> smiles_trials, valid_indices = parse_smiles_column(df, 'smiless')
        >>> print(f"Valid trials: {len(smiles_trials)}")
    """
    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in DataFrame. "
                        f"Available columns: {df.columns.tolist()}")
    
    smiles_trials = []
    valid_indices = []
    skipped_count = 0
    
    for idx, row in df.iterrows():
        smiles_str = row[column_name]
        
        # 跳过空值
        if pd.isna(smiles_str):
            skipped_count += 1
            continue
        
        try:
            # 尝试解析字符串形式的列表
            smiles_list = ast.literal_eval(smiles_str)
            
            # 确保是列表类型
            if not isinstance(smiles_list, list):
                skipped_count += 1
                continue
            
            # 过滤有效的 SMILES
            valid_smiles = [
                s for s in smiles_list 
                if s and s != 'None' and validate_smiles(s)
            ]
            
            # 只保留至少有一个有效 SMILES 的样本
            if valid_smiles:
                smiles_trials.append(valid_smiles)
                valid_indices.append(idx)
            else:
                skipped_count += 1
                
        except (ValueError, SyntaxError):
            # 解析失败
            skipped_count += 1
            continue
    
    if verbose:
        print(f"  [SMILES Parsing]")
        print(f"    Total rows: {len(df)}")
        print(f"    Valid trials: {len(smiles_trials)}")
        print(f"    Skipped rows: {skipped_count}")
        if len(smiles_trials) > 0:
            total_smiles = sum(len(trial) for trial in smiles_trials)
            avg_smiles = total_smiles / len(smiles_trials)
            print(f"    Total SMILES: {total_smiles}")
            print(f"    Avg SMILES per trial: {avg_smiles:.2f}")
    
    return smiles_trials, valid_indices


def get_smiles_statistics(smiles_trials: List[List[str]], verbose: bool = True) -> dict:
    """
    获取 SMILES 数据的统计信息
    
    Args:
        smiles_trials: SMILES 试验列表
        verbose: 是否打印统计信息
    
    Returns:
        dict: 包含统计信息的字典
    """
    if not smiles_trials:
        return {
            'n_trials': 0,
            'total_smiles': 0,
            'avg_smiles_per_trial': 0,
            'min_smiles': 0,
            'max_smiles': 0
        }
    
    smiles_counts = [len(trial) for trial in smiles_trials]
    stats = {
        'n_trials': len(smiles_trials),
        'total_smiles': sum(smiles_counts),
        'avg_smiles_per_trial': sum(smiles_counts) / len(smiles_counts),
        'min_smiles': min(smiles_counts),
        'max_smiles': max(smiles_counts)
    }
    
    if verbose:
        print(f"  [SMILES Statistics]")
        print(f"    Trials: {stats['n_trials']}")
        print(f"    Total SMILES: {stats['total_smiles']}")
        print(f"    Avg per trial: {stats['avg_smiles_per_trial']:.2f}")
        print(f"    Range: [{stats['min_smiles']}, {stats['max_smiles']}]")
    
    return stats


def filter_dataframe_by_smiles(df: pd.DataFrame,
                               valid_indices: List[int],
                               verbose: bool = True) -> pd.DataFrame:
    """
    根据有效的 SMILES 索引过滤 DataFrame
    
    Args:
        df: 原始 DataFrame
        valid_indices: 有效样本的索引列表
        verbose: 是否显示详细信息
    
    Returns:
        pd.DataFrame: 过滤后的 DataFrame
    """
    filtered_df = df.loc[valid_indices].reset_index(drop=True)
    
    if verbose:
        print(f"  [DataFrame Filtering]")
        print(f"    Original rows: {len(df)}")
        print(f"    Filtered rows: {len(filtered_df)}")
        print(f"    Retention rate: {len(filtered_df)/len(df)*100:.2f}%")
    
    return filtered_df