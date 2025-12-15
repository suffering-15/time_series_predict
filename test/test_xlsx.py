# 文件: test_main.py

from datetime import datetime
import os
import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, interp1d
import sys
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tqdm import tqdm
import random

# 确保项目根目录在sys.path中，以便正确导入模型
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 导入所有需要的模型类
from models import LengthPredictor
from models import MLPHeadGenerator
from models import MainSequenceGenerator


def parse_str_to_list(s):
    """将逗号分隔的字符串解析为浮点数列表。"""
    if not isinstance(s, str):
        return []
    return [float(x) for x in s.split(',') if x.strip()]


def predict_single_instance(
        models: dict,
        scalers: dict,
        # 原始输入数据
        raw_speeds: list,
        raw_positions: list,
        raw_oil_temps: list,
        raw_reservoir_pressures: list,
        # 模型超参数
        max_seq_len: int,
        aux_seq_output_dim_for_aux_model: int,
        aux_output_channel_names_for_aux_model: list,
        device: torch.device
):
    """对单个样本进行完整的预测链。"""
    with torch.no_grad():
        # --- 1. 插值原始时序输入 (速度和位置) ---
        original_indices = np.arange(len(raw_speeds))
        target_indices = np.linspace(0, len(raw_speeds) - 1, max_seq_len)

        speeds_np = np.array(raw_speeds)
        positions_np = np.array(raw_positions)

        if max_seq_len < 4 or len(speeds_np) < 4:
            interp_func_s = interp1d(original_indices, speeds_np, kind='linear', fill_value='extrapolate')
            interp_func_p = interp1d(original_indices, positions_np, kind='linear', fill_value='extrapolate')
        else:
            interp_func_s = CubicSpline(original_indices, speeds_np, bc_type='natural', extrapolate=True)
            interp_func_p = CubicSpline(original_indices, positions_np, bc_type='natural', extrapolate=True)

        interp_speed_raw = interp_func_s(target_indices)
        interp_position_raw = interp_func_p(target_indices)

        # --- 2. 静态设置输入 (油温和储能器压力) ---
        avg_oil_temp_raw = np.mean(raw_oil_temps)
        avg_reservoir_pressure_raw = np.mean(raw_reservoir_pressures)

        # --- 3. 长度预测 ---
        flat_settings_vector_for_len = np.array(raw_speeds + raw_positions + [avg_oil_temp_raw])
        flat_settings_vector_for_len_scaled = scalers['len_settings_flat'].transform(
            flat_settings_vector_for_len.reshape(1, -1))
        pred_len_scaled_by_len_model = models['len_model'](
            torch.from_numpy(flat_settings_vector_for_len_scaled).float().to(device))
        pred_len_unscaled = scalers['len'].inverse_transform(pred_len_scaled_by_len_model.cpu().numpy())
        predicted_length_by_len_model = int(np.round(pred_len_unscaled[0, 0]))
        predicted_length_by_len_model = max(1, predicted_length_by_len_model)

        # --- 4. 辅助序列预测 ---
        aux_timed_input_raw = np.stack([interp_speed_raw, interp_position_raw], axis=1)
        aux_timed_input_scaled = scalers['aux_timed_settings'].transform(
            aux_timed_input_raw.reshape(-1, aux_timed_input_raw.shape[1])).reshape(aux_timed_input_raw.shape)
        aux_timed_input_tensor = torch.from_numpy(aux_timed_input_scaled).float().unsqueeze(0).to(device)

        aux_static_input_raw = np.array([avg_oil_temp_raw, avg_reservoir_pressure_raw]).reshape(1, -1)
        aux_static_input_scaled = scalers['aux_static_settings'].transform(aux_static_input_raw)
        predicted_length_for_aux_input_scaled = scalers['len'].transform(np.array([[predicted_length_by_len_model]]))[
            0, 0]
        aux_static_input_tensor = torch.cat([
            torch.from_numpy(aux_static_input_scaled).float().to(device),
            torch.tensor([[predicted_length_for_aux_input_scaled]], dtype=torch.float32).to(device)
        ], dim=1)

        aux_pred_scaled_tensor = models['aux_model'].generate(
            aux_timed_input_tensor,
            aux_static_input_tensor,
            predicted_length_by_len_model
        )
        aux_pred_scaled_np = aux_pred_scaled_tensor.cpu().numpy()
        aux_pred_unscaled_np = np.zeros_like(aux_pred_scaled_np)

        if isinstance(scalers['aux_targets'], dict):
            for c, name in enumerate(aux_output_channel_names_for_aux_model):
                scaler = scalers['aux_targets'].get(name)
                if scaler:
                    channel_data_scaled = aux_pred_scaled_np[:, :, c].reshape(-1, 1)
                    aux_pred_unscaled_np[:, :, c] = scaler.inverse_transform(channel_data_scaled).reshape(
                        aux_pred_unscaled_np.shape[0], aux_pred_unscaled_np.shape[1], 1
                    )
        else:
            aux_pred_unscaled_np = scalers['aux_targets'].inverse_transform(
                aux_pred_scaled_np.reshape(-1, aux_seq_output_dim_for_aux_model)).reshape(aux_pred_scaled_np.shape)

        aux_pred_unscaled = np.squeeze(aux_pred_unscaled_np, axis=0)
        if aux_pred_unscaled.shape[0] != max_seq_len:
            temp_aux_pred = np.zeros((max_seq_len, aux_seq_output_dim_for_aux_model), dtype=np.float32)
            copy_len = min(aux_pred_unscaled.shape[0], max_seq_len)
            temp_aux_pred[:copy_len, :] = aux_pred_unscaled[:copy_len, :]
            aux_pred_unscaled = temp_aux_pred

        # --- 5. 主序列预测 ---
        combined_timed_input_raw = np.concatenate([
            interp_speed_raw[:, np.newaxis],
            interp_position_raw[:, np.newaxis],
            aux_pred_unscaled # 使用预测的辅助序列
        ], axis=1)

        combined_static_input_raw = np.array([
            avg_oil_temp_raw,
            avg_reservoir_pressure_raw,
            float(predicted_length_by_len_model) # 使用预测的长度
        ])
        x_timed_main_scaled = scalers['main_timed'].transform(combined_timed_input_raw)
        x_static_main_scaled = scalers['main_static'].transform(combined_static_input_raw.reshape(1, -1))

        x_timed_main_scaled_tensor = torch.from_numpy(x_timed_main_scaled).float().unsqueeze(0).to(device)
        x_static_main_scaled_tensor = torch.from_numpy(x_static_main_scaled).float().to(device)

        main_pred_scaled_tensor = models['main_model'].generate(
            x_timed_main_scaled_tensor,
            x_static_main_scaled_tensor,
            predicted_length_by_len_model
        )
        pred_unscaled_log_space = scalers['main_target'].inverse_transform(
            main_pred_scaled_tensor.squeeze(0).cpu().numpy()
        )
        predicted_main_output_seq = np.expm1(pred_unscaled_log_space).flatten()

        predicted_main_output_seq = np.maximum(0, predicted_main_output_seq)

        return predicted_main_output_seq, predicted_length_by_len_model


def plot_comparison(pred_seq, true_seq, pred_len, true_len, output_filename, sample_index):
    """为单个样本绘制预测与真实的对比图。"""
    plt.figure(figsize=(15, 7))

    # 确定绘图长度，以较短的为准
    plot_len = min(len(pred_seq), len(true_seq))

    plt.plot(true_seq[:plot_len], label=f'Actual result_values (len={true_len})', color='blue', linestyle='-')
    plt.plot(pred_seq[:plot_len], label=f'Predicted result_values (pred_len={pred_len})', color='red', linestyle='--')

    plt.title(f'Main Model Prediction vs. Actual (Test Sample Index: {sample_index})')
    plt.xlabel('Time Step')
    plt.ylabel('Result Values (Valve Opening)')
    plt.legend()
    plt.grid(True)

    output_dir = os.path.dirname(output_filename)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    plt.savefig(output_filename)
    print(f"--- 对比分析图已成功保存至: {output_filename} ---")
    plt.close()


def main():
    # ============================ 用户需要修改的区域 ============================
    # 1. 设置包含主模型训练产物的工作区路径
    MAIN_PREDICTOR_WORKSPACE = "../workspace/main_predictor/20250827_112136"  # <--- 修改为您最新的训练产物路径

    # 2. 设置长度预测模型和辅助序列预测模型的工作区路径 (与 train_main_seq.py 中保持一致)
    LENGTH_PREDICTOR_WORKSPACE = '../workspace/length_predictor/20250827_093230'
    AUX_PREDICTOR_WORKSPACE = '../workspace/auxiliary_predictor/20250827_105950'

    # 3. 设置测试数据集路径
    TEST_DATA_PATH = '../dataset/data_late.xlsx'

    # 4. 设置要绘制对比图的样本数量
    NUM_SAMPLES_TO_PLOT = 10

    # 模型超参数 (必须和训练时保持一致)
    MAX_SEQ_LEN = 384
    # 主模型
    D_MODEL = 1024
    NHEAD = 8
    NUM_ENCODER_LAYERS = 4
    DIM_FEEDFORWARD = D_MODEL * 4
    DROPOUT = 0.2
    # 辅助模型
    AUX_MODEL_D_MODEL = 512
    AUX_MODEL_NHEAD = 8
    AUX_MODEL_NUM_ENCODER_LAYERS = 4
    AUX_MODEL_DIM_FEEDFORWARD = AUX_MODEL_D_MODEL * 4
    AUX_MODEL_DROPOUT = 0.2
    AUX_SEQ_OUTPUT_DIM_FOR_AUX_MODEL = 5
    AUX_OUTPUT_CHANNEL_NAMES_FOR_AUX_MODEL = [
        'Rod Pressure', 'Quick Release Feedback', 'Accumulator Pressure', 'Inject Velocity',
        'Setting Velocity Control'
    ]
    # ========================================================================

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- 使用设备: {DEVICE} ---")

    # --- 加载所有模型和 Scalers ---
    try:
        # 长度预测器
        scaler_settings_flat_len_model = joblib.load(
            os.path.join(LENGTH_PREDICTOR_WORKSPACE, 'scaler_settings_flat.gz'))
        scaler_len_model = joblib.load(os.path.join(LENGTH_PREDICTOR_WORKSPACE, 'scaler_len.gz'))
        len_model_input_dim = scaler_settings_flat_len_model.n_features_in_
        loaded_len_model = LengthPredictor(input_dim=len_model_input_dim).to(DEVICE)
        loaded_len_model.load_state_dict(
            torch.load(os.path.join(LENGTH_PREDICTOR_WORKSPACE, 'length_predictor.pth'), map_location=DEVICE))
        loaded_len_model.eval()

        # 辅助序列生成器
        scaler_timed_settings_aux = joblib.load(os.path.join(AUX_PREDICTOR_WORKSPACE, 'scaler_timed_settings_aux.gz'))
        scaler_static_settings_aux = joblib.load(os.path.join(AUX_PREDICTOR_WORKSPACE, 'scaler_static_settings_aux.gz'))
        scaler_aux_seq_targets = joblib.load(os.path.join(AUX_PREDICTOR_WORKSPACE, 'scaler_aux_seq_targets.gz'))
        aux_model_static_input_dim_eval = scaler_static_settings_aux.n_features_in_ + 1
        loaded_aux_model = MLPHeadGenerator(
            timed_input_dim=scaler_timed_settings_aux.n_features_in_,
            static_input_dim=aux_model_static_input_dim_eval,
            seq_output_dim=AUX_SEQ_OUTPUT_DIM_FOR_AUX_MODEL,
            channel_names=AUX_OUTPUT_CHANNEL_NAMES_FOR_AUX_MODEL,
            max_seq_len=MAX_SEQ_LEN,
            d_model=AUX_MODEL_D_MODEL, nhead=AUX_MODEL_NHEAD, num_encoder_layers=AUX_MODEL_NUM_ENCODER_LAYERS,
            dim_feedforward=AUX_MODEL_DIM_FEEDFORWARD, dropout=AUX_MODEL_DROPOUT
        ).to(DEVICE)
        loaded_aux_model.load_state_dict(
            torch.load(os.path.join(AUX_PREDICTOR_WORKSPACE, 'aux_sequence_generator.pth'), map_location=DEVICE))
        loaded_aux_model.eval()

        # 主序列生成器
        scaler_timed_main = joblib.load(os.path.join(MAIN_PREDICTOR_WORKSPACE, 'scaler_timed_main.gz'))
        scaler_static_main = joblib.load(os.path.join(MAIN_PREDICTOR_WORKSPACE, 'scaler_static_main.gz'))
        scaler_main_seq_target = joblib.load(os.path.join(MAIN_PREDICTOR_WORKSPACE, 'scaler_main_seq_target.gz'))
        main_timed_input_dim_eval = 2 + AUX_SEQ_OUTPUT_DIM_FOR_AUX_MODEL
        main_static_input_dim_eval = 2 + 1
        loaded_main_model = MainSequenceGenerator(
            timed_input_dim=main_timed_input_dim_eval,
            static_input_dim=main_static_input_dim_eval,
            max_seq_len=MAX_SEQ_LEN,
            d_model=D_MODEL, nhead=NHEAD, num_encoder_layers=NUM_ENCODER_LAYERS,
            dim_feedforward=DIM_FEEDFORWARD, dropout=DROPOUT
        ).to(DEVICE)
        loaded_main_model.load_state_dict(
            torch.load(os.path.join(MAIN_PREDICTOR_WORKSPACE, 'main_sequence_generator.pth'), map_location=DEVICE))
        loaded_main_model.eval()

        print("\n--- 所有模型和 Scalers 加载成功 ---\n")

    except FileNotFoundError as e:
        print(f"错误: 加载模型或 Scaler 失败: {e}")
        print("请确保所有工作区路径正确，并且训练已完成。")
        return

    models = {
        'len_model': loaded_len_model,
        'aux_model': loaded_aux_model,
        'main_model': loaded_main_model
    }
    scalers = {
        'len': scaler_len_model,
        'len_settings_flat': scaler_settings_flat_len_model,
        'aux_timed_settings': scaler_timed_settings_aux,
        'aux_static_settings': scaler_static_settings_aux,
        'aux_targets': scaler_aux_seq_targets,
        'main_timed': scaler_timed_main,
        'main_static': scaler_static_main,
        'main_target': scaler_main_seq_target
    }

    # --- 加载并处理测试数据集 ---
    try:
        df_test = pd.read_excel(TEST_DATA_PATH)
        # 根据 'ai_out_self_end_sign' 筛选有效数据
        if 'ai_out_self_end_sign' in df_test.columns:
            df_test = df_test[pd.to_numeric(df_test['ai_out_self_end_sign'], errors='coerce') == 1].reset_index(
                drop=True)
    except FileNotFoundError:
        print(f"错误: 测试数据文件未找到: {TEST_DATA_PATH}")
        return

    all_maes = []
    all_mses = []
    results = []

    print(f"--- 开始在测试集 ({len(df_test)}条样本) 上进行预测和评估 ---")
    for index, row in tqdm(df_test.iterrows(), total=len(df_test), desc="[测试集评估]"):
        try:
            # 解析输入数据
            speeds = parse_str_to_list(row['speed_values'])
            positions = parse_str_to_list(row['position_values'])
            oil_temps = parse_str_to_list(row['oil_temp_values'])
            reservoir_pressures = parse_str_to_list(row['reservoir_pressure_values'])
            true_result_values = parse_str_to_list(row['result_values'])

            if len(speeds) != 10 or len(
                    positions) != 10 or not oil_temps or not reservoir_pressures or not true_result_values:
                print(f"警告: 跳过第 {index + 2} 行，数据格式不完整。")
                continue

            # 进行预测
            pred_seq, pred_len = predict_single_instance(
                models=models,
                scalers=scalers,
                raw_speeds=speeds,
                raw_positions=positions,
                raw_oil_temps=oil_temps,
                raw_reservoir_pressures=reservoir_pressures,
                max_seq_len=MAX_SEQ_LEN,
                aux_seq_output_dim_for_aux_model=AUX_SEQ_OUTPUT_DIM_FOR_AUX_MODEL,
                aux_output_channel_names_for_aux_model=AUX_OUTPUT_CHANNEL_NAMES_FOR_AUX_MODEL,
                device=DEVICE
            )

            true_seq = np.array(true_result_values, dtype=float)

            # 计算误差
            comparison_len = min(len(pred_seq), len(true_seq))
            mae = mean_absolute_error(true_seq[:comparison_len], pred_seq[:comparison_len])
            mse = mean_squared_error(true_seq[:comparison_len], pred_seq[:comparison_len])

            all_maes.append(mae)
            all_mses.append(mse)

            # 保存结果用于后续绘图
            results.append({
                'index': index,
                'pred_seq': pred_seq,
                'true_seq': true_seq,
                'pred_len': pred_len,
                'true_len': len(true_seq)
            })

        except Exception as e:
            print(f"错误: 处理第 {index + 2} 行时发生异常: {e}")
            continue

    # --- 打印总体评估结果 ---
    if all_maes and all_mses:
        overall_mae = np.mean(all_maes)
        overall_mse = np.mean(all_mses)
        print("\n" + "=" * 50)
        print(" 全测试集评估结果 ".center(50, '='))
        print(f"  测试样本总数: {len(all_maes)}")
        print(f"  总体平均绝对误差 (Overall MAE): {overall_mae:.6f}")
        print(f"  总体均方误差 (Overall MSE): {overall_mse:.6f}")
        print("=" * 50 + "\n")
    else:
        print("未能成功评估任何样本。")

    # --- 随机抽取样本进行绘图 ---
    if results:
        num_to_plot = min(NUM_SAMPLES_TO_PLOT, len(results))
        samples_to_plot = random.sample(results, num_to_plot)

        print(f"--- 正在为 {num_to_plot} 个随机样本生成对比图 ---")
        for sample in samples_to_plot:
            output_filename = f"../workspace/test/test_comparison_sample_{sample['index']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plot_comparison(
                pred_seq=sample['pred_seq'],
                true_seq=sample['true_seq'],
                pred_len=sample['pred_len'],
                true_len=sample['true_len'],
                output_filename=output_filename,
                sample_index=sample['index']
            )


if __name__ == '__main__':
    main()