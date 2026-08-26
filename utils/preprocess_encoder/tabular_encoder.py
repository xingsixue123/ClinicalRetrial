import pandas as pd
import numpy as np
from category_encoders import LeaveOneOutEncoder
from typing import List, Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


# ==================== 全局配置开关 ====================
class TabularConfig:
    """
    Tabular 特征编码的全局配置
    直接在这里修改 True/False 来控制特征编码
    """
    # 是否启用 tabular 特征编码
    ENABLE_TABULAR = True  # ← 主开关
    
    # Multi-hot 特征开关
    INCLUDE_MASKING = True   # ← 是否包含 MaskingType-* 特征
    INCLUDE_IPD = True       # ← 是否包含 ipd_info_type-* 特征
    
    def __repr__(self):
        return (
            f"TabularConfig(\n"
            f"  ENABLE_TABULAR: {self.ENABLE_TABULAR}\n"
            f"  INCLUDE_MASKING: {self.INCLUDE_MASKING}\n"
            f"  INCLUDE_IPD: {self.INCLUDE_IPD}\n"
            f")"
        )


# 创建全局配置实例
TABULAR_CONFIG = TabularConfig()


# ==================== 特征定义 ====================

# 分类特征
CATEGORY_FEATURES = [
    "eligibility/gender",
    "eligibility/healthy_volunteers",
    "eligibility/sampling_method",
    "has_expanded_access",
    "oversight_info/has_dmc",
    "oversight_info/is_fda_regulated_device",
    "oversight_info/is_fda_regulated_drug",
    "patient_data/sharing_ipd",
    "phase",
    "responsible_party/responsible_party_type",
    "sponsors/lead_sponsor/agency_class",
    "study_design_info/allocation",
    "study_design_info/intervention_model",
    "study_design_info/masking_num",
    "study_design_info/observational_model",
    "study_design_info/primary_purpose",
    "study_design_info/time_perspective",
    "study_type",
]

# 年龄特征
AGE_FEATURES = [
    "eligibility/minimum_age",
    "eligibility/maximum_age",
]

# 整数特征（基础）
BASE_INT_FEATURES = [
    "enrollment",
    "number_of_arms",
]

# Multi-hot 特征前缀
MULTIHOT_PREFIXES = {
    "masking": "MaskingType-",
    "ipd": "ipd_info_type-",
}


# ==================== 辅助函数 ====================

def refine_year(age_str):
    """
    将年龄字符串转换为年份数值
    例如: "18 Years" -> 18, "6 Months" -> 0.5
    """
    if pd.isnull(age_str) or age_str == "":
        return np.nan
    
    age_str = str(age_str).lower()
    
    try:
        if "year" in age_str:
            return float(age_str.split()[0])
        elif "month" in age_str:
            return float(age_str.split()[0]) / 12.0
        elif "week" in age_str:
            return float(age_str.split()[0]) / 52.0
        elif "day" in age_str:
            return float(age_str.split()[0]) / 365.0
        else:
            # 尝试直接转换为数字
            return float(age_str)
    except:
        return np.nan


def get_multihot_columns(df: pd.DataFrame) -> List[str]:
    """
    根据全局配置获取数据集中的 multi-hot 特征列
    
    Args:
        df: DataFrame
    
    Returns:
        List[str]: multi-hot 特征列名列表
    """
    multihot_cols = []
    
    if TABULAR_CONFIG.INCLUDE_MASKING:
        masking_cols = [c for c in df.columns if c.startswith(MULTIHOT_PREFIXES["masking"])]
        multihot_cols.extend(masking_cols)
    
    if TABULAR_CONFIG.INCLUDE_IPD:
        ipd_cols = [c for c in df.columns if c.startswith(MULTIHOT_PREFIXES["ipd"])]
        multihot_cols.extend(ipd_cols)
    
    return multihot_cols


def get_intervention_number_columns(df: pd.DataFrame) -> List[str]:
    """
    获取所有包含 'Number' 的干预相关列
    """
    return [c for c in df.columns if "Number" in c]


# ==================== 主编码函数 ====================

def encode_single_dataframe(
    df: pd.DataFrame,
    fitted_encoder: Optional[LeaveOneOutEncoder] = None,
    mean_values: Optional[Dict[str, float]] = None,
    mode_values: Optional[Dict[str, any]] = None,
    feature_names: Optional[List[str]] = None,
    verbose: bool = True
) -> Tuple[np.ndarray, List[str]]:
    """
    编码单个 DataFrame
    使用全局配置 TABULAR_CONFIG 来控制特征选择
    
    Args:
        df: 输入 DataFrame
        fitted_encoder: 已拟合的 LeaveOneOutEncoder（如果为 None，将使用 LabelEncoder）
        mean_values: 用于填充缺失值的均值字典
        mode_values: 用于填充分类特征缺失值的众数字典
        feature_names: 预期的特征名称列表（用于对齐）
        verbose: 是否显示详细信息
    
    Returns:
        Tuple[np.ndarray, List[str]]: 特征矩阵和特征名称
    """
    if verbose:
        print(f"\n[Tabular Feature Encoding]")
        print(f"  Configuration:")
        print(f"    - Enable tabular: {TABULAR_CONFIG.ENABLE_TABULAR}")
        print(f"    - Include MaskingType: {TABULAR_CONFIG.INCLUDE_MASKING}")
        print(f"    - Include ipd_info_type: {TABULAR_CONFIG.INCLUDE_IPD}")
    
    if not TABULAR_CONFIG.ENABLE_TABULAR:
        if verbose:
            print(f"  [INFO] Tabular encoding is disabled")
        return np.array([]), []
    
    X = df.copy()
    
    # ===== Step 1: 处理年龄特征 =====
    age_features_present = []
    for c in AGE_FEATURES:
        if c in X.columns:
            age_features_present.append(c)
            X[c] = X[c].apply(refine_year)
    
    if verbose and len(age_features_present) > 0:
        print(f"  [✓] Processed {len(age_features_present)} age features")
    
    # ===== Step 2: 处理分类特征 =====
    cat_features_present = []
    for c in CATEGORY_FEATURES:
        if c in X.columns:
            cat_features_present.append(c)
            # 填充缺失值
            if mode_values and c in mode_values:
                X[c].fillna(mode_values[c], inplace=True)
            else:
                mode_val = X[c].mode()
                if len(mode_val) > 0:
                    X[c].fillna(mode_val[0], inplace=True)
                else:
                    X[c].fillna("Unknown", inplace=True)
    
    # 应用编码器或使用简单编码
    if fitted_encoder is not None and len(cat_features_present) > 0:
        X[cat_features_present] = fitted_encoder.transform(X[cat_features_present])
        if verbose:
            print(f"  [✓] Encoded {len(cat_features_present)} categorical features (LeaveOneOut)")
    elif len(cat_features_present) > 0:
        # 如果没有编码器，使用 label encoding
        from sklearn.preprocessing import LabelEncoder
        if verbose:
            print(f"  [✓] Encoded {len(cat_features_present)} categorical features (LabelEncoder)")
        for c in cat_features_present:
            le = LabelEncoder()
            X[c] = le.fit_transform(X[c].astype(str))
    
    # ===== Step 3: 处理整数特征 =====
    intervention_number_cols = get_intervention_number_columns(X)
    int_features = BASE_INT_FEATURES + intervention_number_cols
    int_features_present = [c for c in int_features if c in X.columns]
    
    if verbose and len(int_features_present) > 0:
        print(f"  [✓] Found {len(int_features_present)} integer features")
    
    # ===== Step 4: 处理 Multi-hot 特征 =====
    multihot_features = get_multihot_columns(X)
    
    if verbose and len(multihot_features) > 0:
        print(f"  [✓] Found {len(multihot_features)} multi-hot features")
        if TABULAR_CONFIG.INCLUDE_MASKING:
            masking_count = len([c for c in multihot_features if c.startswith(MULTIHOT_PREFIXES["masking"])])
            if masking_count > 0:
                print(f"      - MaskingType: {masking_count}")
        if TABULAR_CONFIG.INCLUDE_IPD:
            ipd_count = len([c for c in multihot_features if c.startswith(MULTIHOT_PREFIXES["ipd"])])
            if ipd_count > 0:
                print(f"      - ipd_info_type: {ipd_count}")
    
    # ===== Step 5: 组合数值特征并填充缺失值 =====
    numerical_features = (
        cat_features_present + 
        int_features_present + 
        age_features_present
    )
    
    # 填充缺失值
    for c in numerical_features:
        if mean_values and c in mean_values:
            X[c].fillna(mean_values[c], inplace=True)
        else:
            mean_val = X[c].mean()
            if pd.isna(mean_val):
                mean_val = 0
            X[c].fillna(mean_val, inplace=True)
    
    # 最终特征
    final_feature_names = numerical_features + multihot_features
    
    # 如果提供了预期的特征名称，进行对齐
    if feature_names is not None:
        missing_features = set(feature_names) - set(final_feature_names)
        if missing_features and verbose:
            print(f"  [WARNING] Missing expected features: {len(missing_features)}")
        
        # 只使用预期的特征
        final_feature_names = [f for f in feature_names if f in X.columns]
    
    # 确保所有特征都存在
    final_feature_names = [c for c in final_feature_names if c in X.columns]
    
    if len(final_feature_names) == 0:
        if verbose:
            print(f"  [WARNING] No valid tabular features found!")
        return np.array([]).reshape(len(df), 0), []
    
    features = X[final_feature_names].values
    
    if verbose:
        print(f"  [✓] Final tabular feature matrix: {features.shape}")
        print(f"      Total features: {len(final_feature_names)}")
    
    return features, final_feature_names


# ==================== 使用示例 ====================

# if __name__ == "__main__":
    # """
    # 使用示例：直接修改 TABULAR_CONFIG 来控制编码行为
    # """
    # print("="*80)
    # print("Tabular Encoder Configuration")
    # print("="*80)
    # print(TABULAR_CONFIG)
    # print("\n要修改配置，请编辑 tabular_encode.py 文件中的 TabularConfig 类")
    # print("="*80)