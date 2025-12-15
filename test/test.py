# 文件: test.py

import os
from datetime import datetime

import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
from models import ValveOpeningPredictor  # 确保可以从models文件夹导入模型


def predict_and_plot(
        workspace_dir: str,
        settings_data: np.ndarray,
        input_sequence_data: np.ndarray,
        true_valve_opening: np.ndarray,
        output_filename: str = "prediction_comparison.png"
):
    """
    加载已训练的模型和scalers，对单一样本进行预测，并绘制与真实值的对比图。

    参数:
    - workspace_dir (str): 包含模型(.pth)和scalers(.gz)的训练工作区路径。
    - settings_data (np.ndarray): 形状为 (21,) 的静态设置数据 (10速+10位+1油温)。
    - input_sequence_data (np.ndarray): 形状为 (N, 4) 的输入序列数据，N为实际长度。
    - true_valve_opening (np.ndarray): 形状为 (M,) 的真实快排阀开度序列，M为实际长度。
    - output_filename (str): 输出对比图的文件名。
    """
    print(f"--- 正在从工作区加载资源: {workspace_dir} ---")

    # --- 1. 定义模型和设备 ---
    # !!! 警告: 这里的参数必须与训练时使用的参数严格一致 !!!
    # 您需要根据您训练时使用的 main.py 文件来设置这些值。
    MAX_SEQ_LEN = 300
    SETTINGS_DIM = 21
    SEQ_INPUT_DIM = 4
    SEQ_OUTPUT_DIM = 1
    D_MODEL = 1024  # <--- 请确保这个值与训练时一致
    NUM_MAMBA_LAYERS = 16  # <--- 请确保这个值与训练时一致

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- 使用设备: {device} ---")

    # --- 2. 加载模型 ---
    model_path = os.path.join(workspace_dir, "valve_predictor_mamba.pth")
    if not os.path.exists(model_path):
        print(f"错误: 在 '{workspace_dir}' 中找不到模型文件 'valve_predictor_mamba.pth'")
        return

    model = ValveOpeningPredictor(
        settings_dim=SETTINGS_DIM,
        seq_input_dim=SEQ_INPUT_DIM,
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
            'input_seq': joblib.load(os.path.join(workspace_dir, 'scaler_input_seq.gz')),
            'target_seq': joblib.load(os.path.join(workspace_dir, 'scaler_target_seq.gz')),
        }
        print("--- Scalers 加载成功 ---")
    except FileNotFoundError:
        print(f"错误: 在 '{workspace_dir}' 中找不到一个或多个scaler文件(.gz)")
        return

    # --- 4. 预处理输入数据 ---
    # a) 处理静态设置数据
    settings_data_scaled = scalers['settings'].transform(settings_data.reshape(1, -1))

    # b) 处理输入序列数据 (填充/截断)
    # 创建一个全零的模板
    padded_input_seq = np.zeros((MAX_SEQ_LEN, SEQ_INPUT_DIM))
    # 将输入序列数据填充进去
    seq_len = min(len(input_sequence_data), MAX_SEQ_LEN)
    padded_input_seq[:seq_len] = input_sequence_data[:seq_len]

    # 对填充后的序列进行归一化
    input_sequence_scaled = scalers['input_seq'].transform(padded_input_seq)

    # c) 转换为 PyTorch Tensors
    settings_tensor = torch.from_numpy(settings_data_scaled).float().to(device)
    # 增加 batch 维度
    sequence_tensor = torch.from_numpy(input_sequence_scaled).float().unsqueeze(0).to(device)
    print("--- 输入数据预处理完成 ---")

    # --- 5. 执行预测 ---
    with torch.no_grad():
        pred_len_s, pred_seq_s = model(settings_tensor, sequence_tensor)
    print("--- 模型预测完成 ---")

    # --- 6. 反归一化预测结果 ---
    # a) 反归一化长度
    pred_len_unscaled = scalers['len'].inverse_transform(pred_len_s.cpu().numpy())
    predicted_length = int(np.round(pred_len_unscaled[0, 0]))

    # b) 反归一化序列
    pred_seq_s_reshaped = pred_seq_s.squeeze(0).cpu().numpy()
    pred_seq_unscaled = scalers['target_seq'].inverse_transform(pred_seq_s_reshaped)

    # 根据预测的长度截取最终的序列
    predicted_sequence = pred_seq_unscaled[:predicted_length].flatten()
    print("--- 预测结果后处理完成 ---")
    print(f"    预测的序列长度: {predicted_length}")
    print(f"    真实的序列长度: {len(true_valve_opening)}")

    # --- 7. 绘制对比图 ---
    plt.figure(figsize=(15, 7))
    plt.plot(true_valve_opening, label=f'Actual (len={len(true_valve_opening)})', color='blue', linestyle='-',
             marker='.')
    plt.plot(predicted_sequence, label=f'Predicted (len={predicted_length})', color='red', linestyle='--')

    plt.title('Prediction vs. Actual Comparison')
    plt.xlabel('Time Step')
    plt.ylabel('Valve Opening')
    plt.legend()
    plt.grid(True)

    plt.savefig(output_filename)
    print(f"\n--- 对比分析图已成功保存至: {output_filename} ---")
    plt.close()


if __name__ == '__main__':
    # ============================ 用户需要修改的区域 ============================

    # 1. 设置包含模型和scalers的训练工作区路径
    #    请将其修改为您实际的训练工作区文件夹路径
    TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')

    WORKSPACE_PATH = f"./workspace/test/{TIMESTAMP}"  # <--- 修改这里

    # 2. 提供一个用于预测的原始数据样本
    #    请用您自己的真实数据替换下面的示例数据

    # 示例: 静态设置数据 (10速+10位+1油温)
    example_settings = np.array([
        100, 110, 120, 130, 140, 150, 160, 170, 180, 190,  # 10个速度
        5, 10, 15, 20, 25, 30, 35, 40, 45, 50,  # 10个位置
        85.5  # 1个油温
    ])

    # 示例: 输入序列数据 (假设长度为210, 特征维度为4)
    # 这里的 N (210) 可以是任意长度
    example_input_seq = np.random.rand(210, 4) * 100

    # 示例: 真实的快排阀开度序列 (用于对比)
    # 这里的 M (215) 可以是任意长度，通常与输入序列长度相关但不一定相等
    example_true_output = np.sin(np.linspace(0, 6 * np.pi, 215)) * 0.12 + 0.18

    # ========================================================================

    # 检查工作区路径是否存在
    if not os.path.isdir(WORKSPACE_PATH):
        print("\n错误: 无法找到指定的工作区路径。")
        print(f"请确保 '{WORKSPACE_PATH}' 是一个包含模型和scaler文件的有效路径。")
    else:
        # 调用主函数执行预测和绘图
        predict_and_plot(
            workspace_dir=WORKSPACE_PATH,
            settings_data=example_settings,
            input_sequence_data=example_input_seq,
            true_valve_opening=example_true_output,
            output_filename="test_prediction_comparison.png"
        )