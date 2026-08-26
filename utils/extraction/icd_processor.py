"""
ICD Code Validation and Processing Module

统一处理 ICD 数据的验证、解析和清洗功能
"""

import pandas as pd
import ast
from typing import List, Tuple, Optional, Set
import warnings
import re


def validate_icd_code(icd_code: str) -> bool:
    """
    验证单个 ICD-10 代码是否有效
    
    基本验证规则：
    - 不能为空或 'None'
    - 应该以字母开头（ICD-10 格式）
    - 长度应在 1-7 个字符之间
    
    Args:
        icd_code: ICD-10 代码字符串
    
    Returns:
        bool: 是否为有效的 ICD 代码
    """
    if not icd_code or icd_code == 'None' or icd_code == '':
        return False
    
    # 基本格式验证：以字母开头
    if not re.match(r'^[A-Z]', icd_code):
        return False
    
    # 长度验证（ICD-10 代码通常在 1-7 字符）
    if len(icd_code) < 1 or len(icd_code) > 10:
        return False
    
    return True


def parse_icd_column(df: pd.DataFrame, 
                     column_name: str = 'icdcode',
                     verbose: bool = True) -> Tuple[List[List[List[str]]], List[int]]:
    """
    从 DataFrame 中解析 ICD 列（支持嵌套结构）
    
    该函数处理以下情况：
    - 单层列表：['C50.1', 'E11.9'] → [['C50.1', 'E11.9']]
    - 嵌套列表：[['C50.1'], ['E11.9', 'I10']] → 保持原结构
    - 字符串形式的列表：需要用 ast.literal_eval 解析
    - 过滤掉 None 和无效的 ICD 代码
    - 只保留至少有一个有效 ICD 代码的样本
    
    Args:
        df: 包含 ICD 数据的 DataFrame
        column_name: ICD 列的名称，默认 'icdcode'
        verbose: 是否显示详细信息
    
    Returns:
        Tuple[List[List[List[str]]], List[int]]: 
            - icd_trials: 每个试验的嵌套 ICD 列表（3层结构：trial → groups → codes）
            - valid_indices: 对应的原始 DataFrame 索引
    
    Example:
        >>> df = pd.read_csv('data.csv')
        >>> icd_trials, valid_indices = parse_icd_column(df, 'icdcode')
        >>> print(f"Valid trials: {len(icd_trials)}")
        >>> # Example structure: [[['C50.1'], ['E11.9', 'I10']], ...]
    """
    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in DataFrame. "
                        f"Available columns: {df.columns.tolist()}")
    
    icd_trials = []
    valid_indices = []
    skipped_count = 0
    parsing_errors = 0
    
    for idx, row in df.iterrows():
        icd_str = row[column_name]
        
        # 跳过空值
        if pd.isna(icd_str):
            skipped_count += 1
            continue
        
        try:
            # 尝试解析字符串形式的列表
            outer_list = ast.literal_eval(icd_str)
            
            # 确保是列表类型
            if not isinstance(outer_list, list):
                skipped_count += 1
                continue
            
            # 判断是单层还是嵌套列表
            nested_icd = []
            
            if outer_list and isinstance(outer_list[0], str):
                # Case 1: ["['C50.1']"] - 字符串表示的列表，需要再次解析
                if outer_list[0].startswith('['):
                    try:
                        inner_list = ast.literal_eval(outer_list[0])
                        nested_icd = [inner_list] if isinstance(inner_list, list) else [[inner_list]]
                    except:
                        # 解析失败，当作单层处理
                        nested_icd = [outer_list]
                else:
                    # Case 2: ['C50.1', 'E11.9'] - 单层列表，包装成嵌套
                    nested_icd = [outer_list]
            elif outer_list and isinstance(outer_list[0], list):
                # Case 3: [['C50.1'], ['E11.9', 'I10']] - 已经是嵌套列表
                nested_icd = outer_list
            else:
                skipped_count += 1
                continue
            
            # 清洗和验证每个组中的 ICD 代码
            cleaned_nested = []
            for group in nested_icd:
                if isinstance(group, list):
                    valid_codes = [
                        code for code in group 
                        if validate_icd_code(code)
                    ]
                    if valid_codes:
                        cleaned_nested.append(valid_codes)
                elif isinstance(group, str) and validate_icd_code(group):
                    # 如果组是单个字符串，也包装成列表
                    cleaned_nested.append([group])
            
            # 只保留至少有一个有效组的样本
            if cleaned_nested:
                icd_trials.append(cleaned_nested)
                valid_indices.append(idx)
            else:
                skipped_count += 1
                
        except (ValueError, SyntaxError) as e:
            # 解析失败
            parsing_errors += 1
            skipped_count += 1
            continue
    
    if verbose:
        print(f"  [ICD Parsing]")
        print(f"    Total rows: {len(df)}")
        print(f"    Valid trials: {len(icd_trials)}")
        print(f"    Skipped rows: {skipped_count}")
        print(f"    Parsing errors: {parsing_errors}")
        
        if len(icd_trials) > 0:
            # 统计总的 ICD 代码数
            total_codes = sum(len(code) for trial in icd_trials for group in trial for code in group)
            total_groups = sum(len(trial) for trial in icd_trials)
            avg_groups = total_groups / len(icd_trials)
            avg_codes_per_group = total_codes / total_groups if total_groups > 0 else 0
            
            print(f"    Total ICD codes: {total_codes}")
            print(f"    Total groups: {total_groups}")
            print(f"    Avg groups per trial: {avg_groups:.2f}")
            print(f"    Avg codes per group: {avg_codes_per_group:.2f}")
    
    return icd_trials, valid_indices


def flatten_icd_trials(icd_trials: List[List[List[str]]]) -> List[List[str]]:
    """
    将嵌套的 ICD 结构展平为单层列表
    
    用于需要扁平化结构的场景（如训练数据准备）
    
    Args:
        icd_trials: 嵌套的 ICD 列表 [trial][group][code]
    
    Returns:
        List[List[str]]: 展平后的列表 [trial][code]
    
    Example:
        >>> nested = [[['C50.1'], ['E11.9', 'I10']], [['A00.1']]]
        >>> flat = flatten_icd_trials(nested)
        >>> print(flat)
        [['C50.1', 'E11.9', 'I10'], ['A00.1']]
    """
    flattened = []
    for trial in icd_trials:
        flat_trial = []
        for group in trial:
            flat_trial.extend(group)
        if flat_trial:
            flattened.append(flat_trial)
    return flattened


def get_icd_statistics(icd_trials: List[List[List[str]]], 
                       verbose: bool = True) -> dict:
    """
    获取 ICD 数据的统计信息
    
    Args:
        icd_trials: 嵌套的 ICD 试验列表
        verbose: 是否打印统计信息
    
    Returns:
        dict: 包含统计信息的字典
    """
    if not icd_trials:
        return {
            'n_trials': 0,
            'total_codes': 0,
            'total_groups': 0,
            'unique_codes': 0,
            'avg_groups_per_trial': 0,
            'avg_codes_per_group': 0,
            'avg_codes_per_trial': 0,
            'min_codes_per_trial': 0,
            'max_codes_per_trial': 0
        }
    
    # 收集所有唯一代码
    all_codes = set()
    trial_code_counts = []
    group_counts = []
    codes_per_group = []
    
    for trial in icd_trials:
        trial_codes = 0
        group_counts.append(len(trial))
        
        for group in trial:
            trial_codes += len(group)
            codes_per_group.append(len(group))
            all_codes.update(group)
        
        trial_code_counts.append(trial_codes)
    
    total_groups = sum(group_counts)
    total_codes = sum(trial_code_counts)
    
    stats = {
        'n_trials': len(icd_trials),
        'total_codes': total_codes,
        'total_groups': total_groups,
        'unique_codes': len(all_codes),
        'avg_groups_per_trial': total_groups / len(icd_trials),
        'avg_codes_per_group': total_codes / total_groups if total_groups > 0 else 0,
        'avg_codes_per_trial': total_codes / len(icd_trials),
        'min_codes_per_trial': min(trial_code_counts),
        'max_codes_per_trial': max(trial_code_counts)
    }
    
    if verbose:
        print(f"  [ICD Statistics]")
        print(f"    Trials: {stats['n_trials']}")
        print(f"    Unique codes: {stats['unique_codes']}")
        print(f"    Total codes: {stats['total_codes']}")
        print(f"    Total groups: {stats['total_groups']}")
        print(f"    Avg groups/trial: {stats['avg_groups_per_trial']:.2f}")
        print(f"    Avg codes/group: {stats['avg_codes_per_group']:.2f}")
        print(f"    Avg codes/trial: {stats['avg_codes_per_trial']:.2f}")
        print(f"    Range: [{stats['min_codes_per_trial']}, {stats['max_codes_per_trial']}]")
    
    return stats


def get_unique_codes(icd_trials: List[List[List[str]]]) -> Set[str]:
    """
    从嵌套的 ICD 结构中提取所有唯一代码
    
    Args:
        icd_trials: 嵌套的 ICD 试验列表
    
    Returns:
        Set[str]: 所有唯一的 ICD 代码集合
    """
    all_codes = set()
    for trial in icd_trials:
        for group in trial:
            all_codes.update(group)
    return all_codes


def filter_dataframe_by_icd(df: pd.DataFrame,
                            valid_indices: List[int],
                            verbose: bool = True) -> pd.DataFrame:
    """
    根据有效的 ICD 索引过滤 DataFrame
    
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


def show_icd_examples(icd_trials: List[List[List[str]]], n: int = 3):
    """
    显示 ICD 数据的示例
    
    Args:
        icd_trials: ICD 试验列表
        n: 显示的示例数量
    """
    print(f"\n  [ICD Examples (first {n} trials)]")
    for i in range(min(n, len(icd_trials))):
        print(f"    Trial {i+1}:")
        for j, group in enumerate(icd_trials[i]):
            print(f"      Group {j+1}: {group}")