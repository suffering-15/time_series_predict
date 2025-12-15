# 文件: test_autoregressive.py (适配Transformer版本)

import os
from datetime import datetime
import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt

# [核心改动] 导入新的Transformer生成模型
from models.decoder import EnhancedDecoder as TransformerGenerator


def predict_and_plot_autoregressive(
        workspace_dir: str,
        settings_data: np.ndarray,
        true_valve_opening: np.ndarray = None,
        output_filename: str = "prediction_comparison_autoregressive.png"
):
    """
    加载自回归模型，对单一样本进行生成，并绘制对比图。
    """
    print(f"--- [Transformer自回归模式] 正在从工作区加载资源: {workspace_dir} ---")

    # --- 1. [核心改动] 定义Transformer模型和设备 ---
    # !!! 警告: 这里的参数必须与训练时使用的参数严格一致 !!!
    MAX_SEQ_LEN = 500
    SETTINGS_DIM = 21
    SEQ_OUTPUT_DIM = 1
    D_MODEL = 512
    NHEAD = 8
    NUM_DECODER_LAYERS = 8
    DIM_FEEDFORWARD = 2048
    DROPOUT = 0.25

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- 使用设备: {device} ---")

    # --- 2. [核心改动] 加载Transformer模型 ---
    model_to_load = os.path.join(workspace_dir, "best_model.pth")
    if not os.path.exists(model_to_load):
        model_to_load = os.path.join(workspace_dir, "valve_predictor_transformer.pth")
    if not os.path.exists(model_to_load):
        print(f"错误: 在 '{workspace_dir}' 中找不到模型文件 f'{model_to_load}'")
        return

    model = TransformerGenerator(
        settings_dim=SETTINGS_DIM,
        seq_output_dim=SEQ_OUTPUT_DIM,
        max_seq_len=MAX_SEQ_LEN,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT
    ).to(device)

    model.load_state_dict(torch.load(model_to_load, map_location=device))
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
    settings_data_scaled = scalers['settings'].transform(settings_data.reshape(1, -1))
    settings_tensor = torch.from_numpy(settings_data_scaled).float().to(device)
    print("--- 输入数据预处理完成 ---")

    # --- 5. 执行自回归生成 (generate接口是兼容的，无需改动) ---
    with torch.no_grad():
        pred_len_s, pred_seq_s = model.generate(settings_tensor, device)
    print("--- 模型预测完成 ---")

    # --- 6. 反归一化预测结果 (无需改动) ---
    pred_len_unscaled = scalers['len'].inverse_transform(pred_len_s.cpu().numpy())
    predicted_length = int(np.round(pred_len_unscaled[0, 0]))

    pred_seq_unscaled = scalers['target_seq'].inverse_transform(pred_seq_s.squeeze(0).cpu().numpy())
    predicted_sequence = pred_seq_unscaled[:predicted_length].flatten()

    print("--- 预测结果后处理完成 ---")
    print(f"    预测的序列长度: {predicted_length}")
    if true_valve_opening is not None:
        print(f"    真实的序列长度: {len(true_valve_opening)}")

    # --- 7. 绘制对比图 (无需改动) ---
    plt.figure(figsize=(15, 7))
    if true_valve_opening is not None:
        plt.plot(true_valve_opening, label=f'Actual (len={len(true_valve_opening)})', color='blue', linestyle='-',
                 marker='.')
    plt.plot(predicted_sequence, label=f'Predicted (len={predicted_length})', color='red', linestyle='--')
    plt.title('Transformer Autoregressive Prediction vs. Actual Comparison')
    plt.xlabel('Time Step')
    plt.ylabel('Valve Opening')
    plt.legend()
    plt.grid(True)
    output_dir = os.path.dirname(output_filename)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    plt.savefig(output_filename)
    print(f"\n--- 对比分析图已成功保存至: {output_filename} ---")
    plt.close()


if __name__ == '__main__':
    # ============================ 用户需要修改的区域 ============================

    # 1. 设置包含Transformer模型和scalers的训练工作区路径
    #    请将其修改为您实际的Transformer训练工作区文件夹路径
    WORKSPACE_PATH = "./workspace/decoder/20250820_204809"  # <--- 修改这里

    # 2. 提供一个用于预测的原始数据样本
    example_speeds = [0.00, 0.30, 0.30, 3.00, 3.00, 3.00, 3.00, 1.00, 0.00, 0.00]
    example_positions = [6.01, 50.00, 70.00, 115.00, 180.00, 190.00, 220.00, 250.00, 0.00, 0.00]
    example_oil_temps = [37.60]  # 简单示例

    # 3. (可选) 提供真实的快排阀开度序列用于对比
    example_true_output = [0.138129, 0.138129, 0.138129, 0.138129, 0.138129, 0.138129, 0.138129, 0.138129, 0.138129,
                           0.138129, 0.138129, 0.138129, 0.138129, 0.138129, 0.138129, 0.138129, 0.138129, 0.138129,
                           0.138129, 0.138129, 0.138092, 0.138129, 0.138092, 0.138175, 0.138519, 0.138943, 0.139443,
                           0.140017, 0.140575, 0.141195, 0.141914, 0.142657, 0.143458, 0.144317, 0.145232, 0.146202,
                           0.147226, 0.148352, 0.149481, 0.150572, 0.151637, 0.152793, 0.153888, 0.155128, 0.156352,
                           0.157614, 0.158911, 0.160197, 0.161306, 0.162497, 0.163602, 0.164848, 0.166058, 0.167292,
                           0.168548, 0.169824, 0.171066, 0.172247, 0.173513, 0.174722, 0.176018, 0.177329, 0.178573,
                           0.179826, 0.181131, 0.182451, 0.183686, 0.185109, 0.186350, 0.187786, 0.189229, 0.190573,
                           0.191803, 0.193221, 0.194556, 0.195900, 0.197350, 0.198709, 0.200074, 0.201587, 0.202995,
                           0.204406, 0.205820, 0.207235, 0.208525, 0.209938, 0.211135, 0.212321, 0.213505, 0.214687,
                           0.215866, 0.217165, 0.218466, 0.219768, 0.220809, 0.222051, 0.223299, 0.224299, 0.225164,
                           0.226147, 0.227121, 0.228222, 0.229179, 0.229847, 0.230993, 0.231984, 0.233139, 0.234090,
                           0.235018, 0.236115, 0.237193, 0.238449, 0.239287, 0.239897, 0.240668, 0.241239, 0.241633,
                           0.242160, 0.242196, 0.242988, 0.243444, 0.243717, 0.243650, 0.243872, 0.244859, 0.244081,
                           0.244378, 0.244492, 0.244579, 0.245103, 0.245131, 0.245130, 0.244937, 0.244937, 0.244783,
                           0.244937, 0.244631, 0.244784, 0.244328, 0.244479, 0.244178, 0.244028, 0.243880, 0.243880,
                           0.243732, 0.243585, 0.243585, 0.243439, 0.243294, 0.243585, 0.243439, 0.243585, 0.243585,
                           0.243585, 0.243439, 0.243439, 0.243732, 0.243585, 0.243294, 0.243294, 0.243439, 0.243294,
                           0.243150, 0.243150, 0.243150, 0.243294, 0.243439, 0.243294, 0.243585, 0.243585, 0.243732,
                           0.243732, 0.243732, 0.244028, 0.243880, 0.243880, 0.243880, 0.243732, 0.243880, 0.243880,
                           0.243880, 0.243880, 0.244028, 0.244028, 0.244178, 0.244328, 0.244328, 0.244328, 0.244479,
                           0.244479, 0.244631, 0.244479, 0.244631, 0.244479, 0.244479, 0.244479, 0.244479, 0.244479,
                           0.244631, 0.244479, 0.244479, 0.244631, 0.244479, 0.244784, 0.244631, 0.244783, 0.244784,
                           0.244631, 0.244631, 0.244783, 0.244783, 0.244631, 0.244783, 0.244631, 0.244784, 0.244479,
                           0.244479, 0.244479, 0.244631, 0.244631, 0.244631, 0.244479, 0.244784, 0.244783, 0.244783,
                           0.244783, 0.244783, 0.244631, 0.244631, 0.244631, 0.244783, 0.244783, 0.244479, 0.244479,
                           0.244631, 0.244631, 0.244631, 0.244479, 0.244784, 0.244631, 0.244783, 0.244783, 0.244783,
                           0.244937, 0.244783, 0.244783, 0.244784, 0.244937, 0.244937, 0.244784, 0.244783, 0.244783,
                           0.244937, 0.244783, 0.244784, 0.244937, 0.244937, 0.244937, 0.244783, 0.244784, 0.244937,
                           0.244937, 0.245092, 0.245092, 0.245092, 0.245092, 0.245092, 0.245247, 0.245092, 0.245092,
                           0.245247, 0.244937, 0.244928, 0.244892, 0.244629, 0.244297, 0.243746, 0.243586, 0.243060,
                           0.242473, 0.241830, 0.241280, 0.240382, 0.239446, 0.238324, 0.237142, 0.235905, 0.234616,
                           0.233276, 0.231891, 0.230464, 0.229080, 0.228036, 0.226703, 0.225479, 0.224235, 0.222972,
                           0.221695, 0.220404, 0.218963, 0.217319, 0.215802, 0.214160, 0.212643, 0.210898, 0.209281,
                           0.207374, 0.205615, 0.203629, 0.201916, 0.200112, 0.198491, 0.196692, 0.195144, 0.193535,
                           0.191878, 0.190462, 0.188716, 0.187060, 0.185475, 0.183964, 0.182437, 0.181086, 0.179826,
                           0.178694, 0.177648, 0.176694, 0.175833, 0.175070, 0.174407, 0.173848, 0.173396, 0.173137,
                           0.173067, 0.172998, 0.172998, 0.172929, 0.172929, 0.172929, 0.172998, 0.172929, 0.172929,
                           0.172929, 0.172929, 0.173067, 0.173067, 0.173067, 0.173137, 0.173206, 0.173347, 0.173347,
                           0.173489, 0.173633, 0.173705, 0.173778, 0.173924, 0.173998, 0.174147, 0.174298, 0.174374,
                           0.174760, 0.174839, 0.174918, 0.175077, 0.175238, 0.175319, 0.175401, 0.175566, 0.175733,
                           0.175901, 0.175901, 0.175986, 0.176158, 0.176245, 0.176245, 0.176245, 0.176420, 0.176508,
                           0.176420, 0.176420, 0.176420, 0.176420, 0.176332, 0.176332, 0.176245, 0.176158, 0.175986,
                           0.175901, 0.175901, 0.175817, 0.175733, 0.175566, 0.175483, 0.175401, 0.175238, 0.175157,
                           0.175077, 0.174997, 0.174760, 0.174682, 0.174604, 0.174527, 0.174450, 0.174298, 0.174222,
                           0.174222, 0.174147, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073,
                           0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073,
                           0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073,
                           0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073, 0.174073,
                           0.174073, 0.174073, 0.174073, 0.174073, 0.174073]  # 截断部分用于示例

    # ========================================================================

    TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
    OUTPUT_FILENAME = f"./workspace/test/test_prediction_{TIMESTAMP}.png"

    # --- 手动预处理测试数据 ---
    print("--- 正在手动预处理测试数据 ---")
    avg_oil_temp = np.mean(example_oil_temps)
    settings_vector = np.array(example_speeds + example_positions + [avg_oil_temp])

    # --- 执行预测 ---
    if not os.path.isdir(WORKSPACE_PATH):
        print(f"\n错误: 无法找到指定的工作区路径。")
        print(f"请确保 '{WORKSPACE_PATH}' 是一个包含Transformer模型和scaler文件的有效路径。")
    else:
        predict_and_plot_autoregressive(
            workspace_dir=WORKSPACE_PATH,
            settings_data=settings_vector,
            true_valve_opening=np.array(example_true_output) if example_true_output else None,
            output_filename=OUTPUT_FILENAME
        )
