import os
import sys
import torch
import numpy as np
import warnings

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(os.path.dirname(os.path.dirname(cwd_path)))
# print(project_root)
# csv_fallback_path = os.path.abspath(os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/merge/all_phases_merged.csv"))
# print(csv_fallback_path)

warnings.filterwarnings('ignore')

# === 路径配置 ===
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from utils.preprocess_encoder.icd_encoder.icd_encoder import GRAM
from utils.preprocess_encoder.icd_encoder.icd_trainer import (
    train_icd_encoder,
    read_icd_set,
    load_icd_data_from_csv
)



def check_or_train_icd():
    """
    检查或训练 ICD encoder 模型。
    如果模型或数据不存在，会自动构建 ICD 数据集并训练模型。
    """
    # === 路径设置 ===
    base_dir = os.path.dirname(__file__)  # 当前路径: utils/preprocess_encoder/icd_encoder
    checkpoint_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    icd_data_dir = os.path.join(base_dir, "icd_data")
    os.makedirs(icd_data_dir, exist_ok=True)
    icd_pkl_path = os.path.join(icd_data_dir, "icd_code_lists.pkl")

    #model_filename = "icd_encoder_dim=100_lr=1e-3.pt"
    model_filename = "icd_encoder_dim=768_lr=3e-05.pt"
    model_path = os.path.join(checkpoint_dir, model_filename)

    # === 环境设置 ===
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    np.random.seed(0)

    # === Step 0: 检查 ICD 数据文件 ===
    print("========================")
    print("\n📖 正在加载 ICD code 列表...")

    if not os.path.exists(icd_pkl_path):
        print(f"[WARN] 未找到 ICD 预处理文件: {icd_pkl_path}")
        print("⚙️ 正在从 CSV 构建 ICD code 列表...")

        #csv_fallback_path = "/mnt/d/fr_dataset/data/clinicaltrial/csv/trial-failure-reason-identification/merge/Phase4_test_merged.csv"
        
        #csv_fallback_path = "/home/sxing/project/fr_dataset_xuanye/data/clinicaltrial/csv/trial-failure-reason-identification/merge/all_phases_merged.csv"
        # use root+data path
        csv_fallback_path = os.path.abspath(os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/merge/all_phases_merged.csv"))
        
        if not os.path.exists(csv_fallback_path):
            print(f"[ERROR] 未找到默认 ICD CSV 文件，请检查路径: {csv_fallback_path}")
            print("❌ 无法继续执行，请提供正确的 CSV 数据路径。")
            raise FileNotFoundError(csv_fallback_path)

        icd_code_lists = load_icd_data_from_csv(
            csv_path=csv_fallback_path,
            icd_column='icdcode'
        )
        print(f"✅ ICD code 列表构建完成，共 {len(icd_code_lists)} 条。")
    else:
        try:
            icd_code_lists = read_icd_set()
            print(f"✅ 已加载 ICD code 列表，共 {len(icd_code_lists)} 条。")
        except Exception as e:
            print(f"[ERROR] 读取 ICD code 列表失败: {e}")
            raise e

    # === Step 1: 检查模型是否存在 ===
    if os.path.exists(model_path):
        print(f"✅ 已检测到已保存的 ICD 模型: {model_path}")
        print("正在加载模型...")
        gram_model = GRAM.load(model_path, device=device)
        print("✅ 模型加载成功！")
        print(f"   Embedding dim: {gram_model.embedding_dim}")
        print(f"   Vocabulary size: {gram_model.code_num}")
        return model_path, gram_model

    # === Step 2: 如果模型不存在，则训练 ===
    print(f"⚙️ 未检测到已训练模型，将开始训练新的 ICD Encoder")
    print(f"模型将保存到: {model_path}")


    trained_gram = train_icd_encoder(
        icd_code_lists=icd_code_lists,
        embedding_dim=768,
        epochs=100,
        lr=1e-3,
        device='cuda',
        save_path=model_path,
        patience=3,
        min_delta=3e-05,
        batch_size=64,           # Process 64 pairs at once
        max_pairs_per_trial=20,   # Limit pairs per trial
        accumulation_steps=4      # Accumulate gradients over 4 batches
    )


    print(f"\n✅ ICD 模型训练完成并保存至: {model_path}")
    print("正在加载保存后的模型...")
    gram_model = GRAM.load(model_path, device=device)
    print("✅ 模型加载成功！")
    print(f"   Embedding dim: {gram_model.embedding_dim}")
    print(f"   Vocabulary size: {gram_model.code_num}")

    return model_path, gram_model


if __name__ == "__main__":
    model_path, gram_model = check_or_train_icd()
    print(f"\n📦 最终模型路径: {model_path}")
