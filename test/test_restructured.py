# 文件: test_restructured.py
from datetime import datetime
import os
import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt

from models import LengthPredictor, SequenceGenerator


def predict_and_plot_restructured(
        base_workspace_dir: str,
        settings_timed: np.ndarray,  # (10, 2)
        settings_flat: np.ndarray,  # (21,)
        true_main_output_seq: np.ndarray = None,
        output_filename: str = "prediction_comparison_restructured.png"
):
    print(f"--- [重构版] 正在从工作区加载资源: {base_workspace_dir} ---")
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 1. 加载阶段一模型和Scalers ---
    len_pred_dir = os.path.join(base_workspace_dir, 'length_predictor')
    try:
        scaler_settings = joblib.load(os.path.join(len_pred_dir, 'scaler_settings.gz'))
        scaler_len = joblib.load(os.path.join(len_pred_dir, 'scaler_len.gz'))

        len_model = LengthPredictor(input_dim=len(settings_flat)).to(DEVICE)
        len_model.load_state_dict(torch.load(os.path.join(len_pred_dir, 'length_predictor.pth'), map_location=DEVICE))
        len_model.eval()
        print("--- 长度预测器加载成功 ---")
    except FileNotFoundError as e:
        print(f"错误: 加载长度预测器资源失败: {e}")
        return

    # --- 2. 加载阶段二模型和Scalers ---
    seq_gen_dir = os.path.join(base_workspace_dir, 'sequence_generator')
    try:
        scaler_target_seq = joblib.load(os.path.join(seq_gen_dir, 'scaler_target_seq.gz'))

        # 重新定义模型参数 (必须与训练时一致)
        seq_model = SequenceGenerator(
            timed_input_dim=2, static_input_dim=2, seq_output_dim=5, max_seq_len=512,
            d_model=128, nhead=8, num_encoder_layers=2, num_decoder_layers=2,
            dim_feedforward=512, dropout=0.2
        ).to(DEVICE)
        seq_model.load_state_dict(torch.load(os.path.join(seq_gen_dir, 'sequence_generator.pth'), map_location=DEVICE))
        seq_model.eval()
        print("--- 序列生成器加载成功 ---")
    except FileNotFoundError as e:
        print(f"错误: 加载序列生成器资源失败: {e}")
        return

    # --- 3. 执行两阶段预测 ---
    with torch.no_grad():
        # 阶段一：预测长度
        settings_flat_scaled = scaler_settings.transform(settings_flat.reshape(1, -1))
        settings_flat_tensor = torch.from_numpy(settings_flat_scaled).float().to(DEVICE)
        pred_len_scaled = len_model(settings_flat_tensor)
        pred_len_unscaled = scaler_len.inverse_transform(pred_len_scaled.cpu().numpy())
        predicted_length = int(np.round(pred_len_unscaled[0, 0]))
        print(f"--- 预测的序列长度: {predicted_length} ---")

        # 阶段二：生成序列
        # 准备输入
        x_timed_tensor = torch.from_numpy(settings_timed).float().unsqueeze(0).to(DEVICE)  # (1, 10, 2)

        # 静态输入 = 油温 + 预测出的长度
        oil_temp = settings_flat[-1]
        x_static_tensor = torch.tensor([[oil_temp, float(predicted_length)]], dtype=torch.float32).to(DEVICE)

        pred_seq_scaled = seq_model.generate(x_timed_tensor, x_static_tensor, predicted_length, DEVICE)

        # 反归一化
        pred_seq_unscaled = scaler_target_seq.inverse_transform(pred_seq_scaled.squeeze(0).cpu().numpy())
        predicted_main_output_seq = pred_seq_unscaled[:, 0].flatten()  # 只取第一个主通道

    # --- 4. 绘图 ---
    plt.figure(figsize=(15, 7))
    if true_main_output_seq is not None:
        plt.plot(true_main_output_seq, label=f'Actual (len={len(true_main_output_seq)})', color='blue', linestyle='-')
    plt.plot(predicted_main_output_seq, label=f'Predicted (len={len(predicted_main_output_seq)})', color='red',
             linestyle='--')
    plt.title('Restructured Model Prediction vs. Actual (Main Output)')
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
    # 1. 设置包含两个模型的训练工作区的基础路径
    #    修改为您通过 `main_restructured.py` 训练后生成的文件夹路径
    BASE_WORKSPACE_PATH = "../workspace/restructured/20250821_125735"  # <--- 修改这里

    # 2. 提供一个用于预测的原始数据样本
    example_speeds = [0.00, 0.30, 0.30, 3.00, 3.00, 3.00, 3.00, 1.00, 0.00, 0.00]
    example_positions = [8.26, 50.00, 115.00, 150.00, 180.00, 190.00, 220.00, 250.00, 0.00, 0.00]
    example_oil_temp = [35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90,
                        35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90,
                        35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90,
                        35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90,
                        35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90,
                        35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90,
                        35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90,
                        35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90,
                        35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.90, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80, 35.80,
                        35.80, 35.80]

    # 3. (可选) 提供真实的快排阀开度序列用于对比
    example_true_output_main = [0.138592, 0.138552, 0.138473, 0.138434, 0.138395, 0.138280, 0.138242, 0.138166,
                                0.138129, 0.138055, 0.137981, 0.137945, 0.137872, 0.137801, 0.137695, 0.137625,
                                0.137590, 0.137522, 0.137453, 0.137386, 0.137353, 0.137319, 0.137286, 0.137299,
                                0.137615, 0.138151, 0.138874, 0.139644, 0.140483, 0.141331, 0.142340, 0.143368,
                                0.144518, 0.145793, 0.147198, 0.148692, 0.150195, 0.151550, 0.153061, 0.154693,
                                0.156348, 0.158071, 0.159921, 0.161445, 0.163007, 0.164677, 0.166342, 0.168055,
                                0.169883, 0.171609, 0.173371, 0.175098, 0.177016, 0.178896, 0.180756, 0.182784,
                                0.184848, 0.186945, 0.188966, 0.191045, 0.192997, 0.194877, 0.196559, 0.198359,
                                0.200175, 0.202039, 0.204039, 0.205657, 0.207535, 0.209417, 0.211091, 0.212548,
                                0.213996, 0.215565, 0.217128, 0.218548, 0.219954, 0.221161, 0.222348, 0.223518,
                                0.224671, 0.225673, 0.226786, 0.227877, 0.228808, 0.229712, 0.230751, 0.232013,
                                0.233241, 0.234247, 0.235211, 0.236321, 0.237390, 0.238034, 0.238631, 0.239560,
                                0.240334, 0.240964, 0.241261, 0.241812, 0.242323, 0.242793, 0.242922, 0.243605,
                                0.243643, 0.244086, 0.244030, 0.244530, 0.244631, 0.244631, 0.244479, 0.244178,
                                0.244631, 0.244784, 0.244631, 0.244784, 0.244479, 0.244937, 0.244784, 0.244479,
                                0.244631, 0.245092, 0.244937, 0.244783, 0.245092, 0.244783, 0.245092, 0.244783,
                                0.244783, 0.244937, 0.244783, 0.244783, 0.244784, 0.244783, 0.244937, 0.244937,
                                0.244783, 0.244783, 0.244783, 0.244783, 0.244631, 0.244631, 0.244479, 0.244631,
                                0.244328, 0.244178, 0.244328, 0.244178, 0.244328, 0.244178, 0.244178, 0.244028,
                                0.244178, 0.244028, 0.244028, 0.244028, 0.244028, 0.244028, 0.243880, 0.243880,
                                0.243880, 0.244028, 0.243880, 0.243880, 0.244028, 0.243880, 0.243880, 0.244028,
                                0.244028, 0.244178, 0.244178, 0.244328, 0.244328, 0.244328, 0.244328, 0.244479,
                                0.244328, 0.244479, 0.244631, 0.244631, 0.244631, 0.244784, 0.244784, 0.244937,
                                0.244937, 0.244937, 0.244783, 0.244937, 0.244937, 0.244784, 0.245092, 0.244937,
                                0.245092, 0.245092, 0.245092, 0.245247, 0.244937, 0.245092, 0.245247, 0.245092,
                                0.245403, 0.245243, 0.245054, 0.244794, 0.244463, 0.244065, 0.243756, 0.243078,
                                0.242645, 0.241853, 0.241156, 0.240408, 0.239483, 0.238553, 0.237371, 0.235948,
                                0.234660, 0.233503, 0.232117, 0.230688, 0.229388, 0.228076, 0.226874, 0.225648,
                                0.224277, 0.223015, 0.221858, 0.220448, 0.219013, 0.217370, 0.215853, 0.214334,
                                0.212814, 0.211181, 0.209611, 0.207695, 0.205929, 0.204181, 0.202212, 0.200516,
                                0.198764, 0.197062, 0.195401, 0.193784, 0.192311, 0.190789, 0.189195, 0.187524,
                                0.185923, 0.184495, 0.182948, 0.181673, 0.180298, 0.179139, 0.178080, 0.177112,
                                0.176240, 0.175389, 0.174791, 0.174223, 0.173762, 0.173489, 0.173418, 0.173418,
                                0.173347, 0.173347, 0.173276, 0.173206, 0.173276, 0.173276, 0.173276, 0.173347,
                                0.173347, 0.173418, 0.173489, 0.173489, 0.173633, 0.173633, 0.173705, 0.173851,
                                0.173924, 0.174073, 0.174147, 0.174374, 0.174450, 0.174604, 0.174760, 0.174839,
                                0.174997, 0.175157, 0.175319, 0.175401, 0.175566, 0.175733, 0.175901, 0.176072,
                                0.176158, 0.176245, 0.176420, 0.176508, 0.176597, 0.176686, 0.176776, 0.176866,
                                0.176866, 0.176866, 0.176866, 0.176866, 0.176866, 0.176866, 0.176866, 0.176866,
                                0.176866, 0.176866, 0.176866, 0.176866, 0.176866, 0.176866, 0.176866, 0.176866,
                                0.176866, 0.176866, 0.176866, 0.176866, 0.176866, 0.176866, 0.176866]

    # ========================================================================
    example_oil_temp = np.mean(example_oil_temp)
    # 准备测试数据
    settings_flat_test = np.array(example_speeds + example_positions + [example_oil_temp])
    settings_timed_test = np.stack([example_speeds, example_positions], axis=1)

    OUTPUT_FILENAME = f"../workspace/test/test_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"

    if not os.path.isdir(BASE_WORKSPACE_PATH):
        print(f"\n错误: 无法找到指定的工作区路径 '{BASE_WORKSPACE_PATH}'。")
        print("请先运行 main_restructured.py 进行训练，然后将此处的路径修改为正确的训练产物路径。")
    else:
        predict_and_plot_restructured(
            base_workspace_dir=BASE_WORKSPACE_PATH,
            settings_timed=settings_timed_test,
            settings_flat=settings_flat_test,
            true_main_output_seq=np.array(example_true_output_main) if example_true_output_main else None,
            output_filename=OUTPUT_FILENAME
        )
