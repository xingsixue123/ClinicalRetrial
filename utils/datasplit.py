import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

def split_csv(input_path, output_dir, test_size=0.2, random_state=0):
    """
    随机划分 CSV 文件为 train.csv 和 test.csv
    
    【注意】此函数用于需要重新划分的场景，如果想保留原始 train/test 划分，请使用 merge_train_test()

    参数:
    ----------
    input_path : str
        输入 CSV 文件路径
    output_dir : str
        输出目录路径
    test_size : float, optional
        测试集占比，默认 0.2 (20%)
    random_state : int, optional
        随机种子，默认 0
    """
    # 检查输入文件是否存在
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"[ERROR] 输入文件不存在: {input_path}")

    # 读取 CSV
    df = pd.read_csv(input_path)
    print(f"[INFO] Loaded dataset from {input_path}, total rows: {len(df)}")

    # 划分数据集
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, shuffle=True)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 保存结果
    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"[✓] Train set saved to {train_path} ({len(train_df)} rows)")
    print(f"[✓] Test set saved to {test_path} ({len(test_df)} rows)")

    return train_df, test_df


def merge_train_test(train_df, test_df, output_dir, save_debug=True):
    """
    直接保存已经划分好的 train 和 test 数据集，不进行重新划分
    
    【新增函数】用于保留原始 train/test 划分
    
    参数:
    ----------
    train_df : pandas.DataFrame
        训练集 DataFrame
    test_df : pandas.DataFrame
        测试集 DataFrame
    output_dir : str
        输出目录路径
    save_debug : bool, optional
        是否输出调试信息，默认 True
    
    返回:
    ----------
    train_df, test_df : 原样返回输入的 DataFrame
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存结果
    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    if save_debug:
        print(f"[INFO] Using original train/test split (no re-splitting)")
        print(f"[✓] Train set saved to {train_path} ({len(train_df)} rows)")
        print(f"[✓] Test set saved to {test_path} ({len(test_df)} rows)")
    
    return train_df, test_df


def expand_by_label(df, labels, save_debug=True):
    """
    根据 failure_reason 对数据集进行标签展开：
      - others → 属于所有 labels，failure_reason=1
      - 含具体关键字 → 属于对应 label，failure_reason=0
    参数:
      df : pandas.DataFrame
      labels : list[str]   要分类的标签列表，如 ["enroll", "safety", "efficacy"]
      save_debug : bool    是否输出中间调试信息和保存调试文件
    返回:
      df_expanded : DataFrame，带临时列 label_type
    """
    expanded_records = []

    for _, row in df.iterrows():
        fr = str(row["failure_reason"]).lower().strip()

        if fr == "others":
            # 属于全部标签
            for key in labels:
                new_row = row.copy()
                new_row["label_type"] = key
                new_row["failure_reason"] = 1
                expanded_records.append(new_row)
        else:
            # 属于具体单标签
            for key in labels:
                if key in fr or (key == "enroll" and "enrollment" in fr):
                    new_row = row.copy()
                    new_row["label_type"] = key
                    new_row["failure_reason"] = 0
                    expanded_records.append(new_row)
                    break  # 防止重复匹配

    df_expanded = pd.DataFrame(expanded_records)
    print(f"[INFO] Expanded dataset size: {len(df_expanded)}")

    # === 调试信息输出 ===
    if save_debug and not df_expanded.empty:
        print("\n[DEBUG] 分类统计结果：")
        stats = (
            df_expanded.groupby(["label_type", "failure_reason"])
            .size()
            .reset_index(name="count")
        )
        for _, row in stats.iterrows():
            label = row["label_type"]
            fr_value = row["failure_reason"]
            count = row["count"]
            print(f"  - {label:<8} | failure_reason={fr_value} → {count} 条")

        # 保存调试用 CSV
        os.makedirs("debug", exist_ok=True)
        debug_path = "debug/expanded_all.csv"
        df_expanded.to_csv(debug_path, index=False)
        print(f"[DEBUG] Full expanded dataset saved to {debug_path}\n")

    return df_expanded
