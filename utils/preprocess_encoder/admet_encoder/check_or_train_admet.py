import os
import torch
import numpy as np
import warnings
import sys
warnings.filterwarnings('ignore')

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from utils.preprocess_encoder.admet_encoder.admet_encoder import SMILES_to_ADMET_Encoder
from utils.preprocess_encoder.admet_encoder.admet_trainer import train_admet_encoder


def check_or_train_admet():
    """
    检查或训练 ADMET encoder 模型。
    """
    # === 路径配置 ===
    base_dir = os.path.dirname(__file__)  # 当前目录: utils/preprocess_encoder/admet_encoder
    checkpoint_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    model_filename = "admet_encoder_dim=768_p=all_lr=1e-4.pt"
    model_path = os.path.join(checkpoint_dir, model_filename)

    data_dir = os.path.join(base_dir, "admet_cooked")

    # === 环境设置 ===
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    np.random.seed(0)

    # === Step 1: 如果模型已存在 ===
    if os.path.exists(model_path):
        print(f"✅ 已检测到已保存的 ADMET 模型: {model_path}")
        print("正在加载模型...")
        encoder = SMILES_to_ADMET_Encoder.load(model_path, device=device)
        print("✅ 模型加载成功！")
        return model_path, encoder

    # === Step 2: 如果模型不存在，进行训练 ===
    print(f"⚙️ 未检测到已训练模型，将开始训练新的 ADMET Encoder")
    print(f"模型将保存到: {model_path}")
    print("\n=== ADMET Config #7 ===")
    print("Learning Rate = 0.0001")
    print("Batch Size    = 128")
    print("MPNN Hidden   = 100")
    print("MPNN Depth    = 5")
    print("Embed Dim     = 768")
    print("Properties    = all")
    print("========================\n")

    print(f"🔍 ADMET 数据路径: {data_dir}")

    trained_model = train_admet_encoder(
        admet_data_dir=data_dir,
        properties=['absorption'],
        mpnn_hidden_size=100,
        mpnn_depth=5,
        global_embed_size=768,
        highway_num=2,
        batch_size=128,
        epoch=100,
        lr=1e-4,
        patience=3,
        min_delta=1e-4,
        device=device,
        save_path=model_path   # ✅ 注意：这是一个干净的路径，不包含额外文件夹
    )

    print(f"\n✅ ADMET 模型训练完成并保存至: {model_path}")
    print("正在加载保存后的模型...")
    encoder = SMILES_to_ADMET_Encoder.load(model_path, device=device)
    print("✅ 模型加载成功！")

    return model_path, encoder


if __name__ == "__main__":
    model_path, encoder = check_or_train_admet()
    print(f"\n📦 最终模型路径: {model_path}")
