# 文件: test_autoregressive.py

import os
from datetime import datetime

import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
# [核心改动] 导入新的自回归模型
from models.mamba_autoregressive import AutoregressiveValvePredictor


def predict_and_plot_autoregressive(
        workspace_dir: str,
        settings_data: np.ndarray,
        true_valve_opening: np.ndarray = None,
        output_filename: str = "prediction_comparison_autoregressive.png"
):
    """
    加载自回归模型，对单一样本进行生成，并绘制对比图。
    """
    print(f"--- [自回归模式] 正在从工作区加载资源: {workspace_dir} ---")

    # --- 1. 定义模型和设备 ---
    # !!! 警告: 这里的参数必须与训练时使用的参数严格一致 !!!
    MAX_SEQ_LEN = 300
    SETTINGS_DIM = 21
    SEQ_OUTPUT_DIM = 1
    D_MODEL = 256
    NUM_MAMBA_LAYERS = 4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- 使用设备: {device} ---")

    # --- 2. 加载模型 ---
    # [修正] 模型文件名应与训练脚本中保存的一致
    model_path = os.path.join(workspace_dir, "valve_predictor_autoregressive.pth")
    if not os.path.exists(model_path):
        print(f"错误: 在 '{workspace_dir}' 中找不到模型文件 'valve_predictor_autoregressive.pth'")
        # 提供一个备用检查，以防用户使用了旧的文件名
        model_path_alt = os.path.join(workspace_dir, "valve_predictor_mamba.pth")
        if not os.path.exists(model_path_alt):
            print(f"错误: 同时也在 '{workspace_dir}' 中找不到备用模型文件 'valve_predictor_mamba.pth'")
            return
        model_path = model_path_alt

    model = AutoregressiveValvePredictor(
        settings_dim=SETTINGS_DIM,
        seq_output_dim=SEQ_OUTPUT_DIM,
        max_seq_len=MAX_SEQ_LEN,
        d_model=D_MODEL,
        num_layers=NUM_MAMBA_LAYERS
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("--- 模型加载成功 ---")

    # --- 3. 加载 Scalers ---
    try:
        scalers = {
            'settings': joblib.load(os.path.join(workspace_dir, 'scaler_settings.gz')),
            'len': joblib.load(os.path.join(workspace_dir, 'scaler_len.gz')),
            'target_seq': joblib.load(os.path.join(workspace_dir, 'scaler_target_seq.gz')),
        }
        print("--- Scalers 加载成功 ---")
    except FileNotFoundError:
        print(f"错误: 在 '{workspace_dir}' 中找不到一个或多个scaler文件(.gz)")
        return

    # --- 4. 预处理输入数据 ---
    # 这是test脚本的核心部分，确保与训练时一致
    settings_data_scaled = scalers['settings'].transform(settings_data.reshape(1, -1))
    settings_tensor = torch.from_numpy(settings_data_scaled).float().to(device)
    print("--- 输入数据预处理完成 ---")

    # --- 5. 执行自回归生成 ---
    with torch.no_grad():
        pred_len_s, pred_seq_s = model.generate(settings_tensor, device)
    print("--- 模型预测完成 ---")

    # --- 6. 反归一化预测结果 ---
    pred_len_unscaled = scalers['len'].inverse_transform(pred_len_s.cpu().numpy())
    predicted_length = int(np.round(pred_len_unscaled[0, 0]))

    pred_seq_unscaled = scalers['target_seq'].inverse_transform(pred_seq_s.squeeze(0).cpu().numpy())
    predicted_sequence = pred_seq_unscaled[:predicted_length].flatten()

    print("--- 预测结果后处理完成 ---")
    print(f"    预测的序列长度: {predicted_length}")
    if true_valve_opening is not None:
        print(f"    真实的序列长度: {len(true_valve_opening)}")

    # --- 7. 绘制对比图 ---
    plt.figure(figsize=(15, 7))
    if true_valve_opening is not None:
        plt.plot(true_valve_opening, label=f'Actual (len={len(true_valve_opening)})', color='blue', linestyle='-',
                 marker='.')

    plt.plot(predicted_sequence, label=f'Predicted (len={predicted_length})', color='red', linestyle='--')

    plt.title('Autoregressive Prediction vs. Actual Comparison')
    plt.xlabel('Time Step')
    plt.ylabel('Valve Opening')
    plt.legend()
    plt.grid(True)

    # 确保保存图片的目录存在
    output_dir = os.path.dirname(output_filename)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    plt.savefig(output_filename)
    print(f"\n--- 对比分析图已成功保存至: {output_filename} ---")
    plt.close()


if __name__ == '__main__':
    # ============================ 用户需要修改的区域 ============================

    # 1. 设置包含模型和scalers的训练工作区路径
    #    请将其修改为您实际的训练工作区文件夹路径
    TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')

    # WORKSPACE_PATH = f"./workspace/train/{TIMESTAMP}"  # <--- 修改这里
    WORKSPACE_PATH = "/workspace/autoregressive/20250813_152223"

    # 2. 提供一个用于预测的原始数据样本
    #    请用您自己的真实数据替换下面的示例数据

    # 2. [核心改动] 提供与dataloader.py输入格式一致的原始数据

    # 2.1 提供原始的10段速度和10段位置
    example_speeds = [0.00, 0.30, 0.40, 4.50, 3.00, 3.00, 3.00, 3.00, 0.00, 0.00]
    example_positions = [7.36, 50.00, 100.00, 150.00, 180.00, 190.00, 200.00, 250.00, 0.00, 0.00]

    # 2.2 提供原始的油温列表 (即使只有一个值，也应是列表)
    example_oil_temps = [34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50,
                         34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50, 34.50]

    # 2.3 (可选) 提供真实的快排阀开度序列用于对比
    example_true_output = [0.133673, 0.132358, 0.131652, 0.134954, 0.135416, 0.142731, 0.141208, 0.143011, 0.142353,
                           0.144989, 0.148080, 0.145766, 0.149647, 0.148100, 0.152360, 0.154106, 0.153724, 0.153575,
                           0.151179, 0.156839, 0.155507, 0.161714, 0.163290, 0.161064, 0.169337, 0.169695, 0.168260,
                           0.173104, 0.174127, 0.173408, 0.176775, 0.180335, 0.180229, 0.180207, 0.186427, 0.186786,
                           0.187183, 0.193293, 0.190370, 0.190967, 0.195163, 0.194159, 0.196741, 0.199271, 0.196736,
                           0.201166, 0.203916, 0.204888, 0.205959, 0.210498, 0.212769, 0.215115, 0.218945, 0.218171,
                           0.218971, 0.220963, 0.221313, 0.222910, 0.225990, 0.226071, 0.231974, 0.233353, 0.234910,
                           0.239589, 0.237176, 0.240853, 0.241208, 0.245169, 0.249405, 0.250592, 0.254653, 0.252720,
                           0.256712, 0.259473, 0.260502, 0.262635, 0.264874, 0.264529, 0.267276, 0.269439, 0.271161,
                           0.272899, 0.272084, 0.275951, 0.276904, 0.280072, 0.280892, 0.279081, 0.277975, 0.277328,
                           0.275196, 0.274804, 0.273139, 0.274489, 0.275372, 0.272143, 0.271250, 0.267842, 0.267156,
                           0.267547, 0.268494, 0.268639, 0.267708, 0.263977, 0.262942, 0.260169, 0.259196, 0.257853,
                           0.255754, 0.254055, 0.250268, 0.252662, 0.250545, 0.252292, 0.252449, 0.253065, 0.252301,
                           0.255081, 0.255404, 0.255743, 0.256245, 0.252242, 0.252838, 0.251118, 0.251836, 0.251452,
                           0.249998, 0.248662, 0.248982, 0.246666, 0.250713, 0.249129, 0.248809, 0.250802, 0.247115,
                           0.246011, 0.244511, 0.244511, 0.245614, 0.245614, 0.244511, 0.246715, 0.244381, 0.245745,
                           0.244641, 0.241054, 0.242294, 0.242421, 0.245167, 0.243067, 0.240564, 0.240819, 0.234591,
                           0.239926, 0.240072, 0.239098, 0.243273, 0.237580, 0.239441, 0.239788, 0.236562, 0.241391,
                           0.241391, 0.240507, 0.241938, 0.242216
                           ]

    # ========================================================================
    OUTPUT_FILENAME = f"./workspace/test/test_prediction_{TIMESTAMP}.png"

    # --- [核心改动] 在这里执行与dataloader.py完全相同的预处理 ---
    print("--- 正在手动预处理测试数据 ---")
    avg_oil_temp = np.mean(example_oil_temps)
    settings_vector = np.array(example_speeds + example_positions + [avg_oil_temp])
    print(f"最终生成的 settings_vector (前5个值): {settings_vector[:5]}...")
    print(f"最终生成的 settings_vector 的油温部分: {settings_vector[-1]}")

    # --- 执行预测 ---
    if not os.path.isdir(WORKSPACE_PATH):
        print(f"\n错误: 无法找到指定的工作区路径。")
        print(f"请确保 '{WORKSPACE_PATH}' 是一个包含模型和scaler文件的有效路径。")
    else:
        predict_and_plot_autoregressive(
            workspace_dir=WORKSPACE_PATH,
            settings_data=settings_vector,
            true_valve_opening=np.array(example_true_output),
            output_filename=OUTPUT_FILENAME
        )
