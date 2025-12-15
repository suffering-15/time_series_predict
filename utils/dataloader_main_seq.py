# 文件: utils/dataloader_main_seq.py

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import CubicSpline, interp1d
import joblib
import torch
import sys

# 确保项目根目录在sys.path中，以便正确导入模型和dataloader
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if project_root not in sys.path:
    sys.path.append(project_root)

from models import MLPHeadGenerator  # 导入辅助序列模型
from models import LengthPredictor  # 导入长度预测模型


def parse_str_to_list(s):
    """将逗号分隔的字符串解析为浮点数列表。"""
    if not isinstance(s, str):
        return []
    return [float(x) for x in s.split(',') if x.strip()]


def load_and_preprocess_main_data(filepath, max_seq_len,
                                  len_predictor_workspace, aux_predictor_workspace,
                                  device,
                                  # *** 新增辅助模型超参数 ***
                                  aux_model_d_model, aux_model_nhead, aux_model_num_encoder_layers,
                                  aux_model_dim_feedforward, aux_model_dropout,
                                  aux_seq_output_dim_for_aux_model, aux_output_channel_names_for_aux_model):
    """
    为主要序列模型加载和预处理数据，并集成长度预测模型和辅助序列预测模型的输出作为特征。

    输入:
    - filepath: 原始数据文件路径 (包含 position_values, speed_values, oil_temp_values,
                                reservoir_pressure_values, result_values, 以及辅助模型输出列)
    - max_seq_len: 插值和填充的目标序列长度
    - len_predictor_workspace: 长度预测模型的工作区路径
    - aux_predictor_workspace: 辅助序列预测模型的工作区路径
    - device: PyTorch 设备 ('cuda' 或 'cpu')
    - aux_model_d_model, ..._dropout: 辅助模型训练时使用的超参数，用于正确加载模型。
    - aux_seq_output_dim_for_aux_model: 辅助模型的输出维度。
    - aux_output_channel_names_for_aux_model: 辅助模型的输出通道名称。

    返回:
    - X_timed_scaled (缩放后的插值时序输入，包含速度、位置和辅助模型预测)
    - X_static_scaled (缩放后的静态输入，包含油温、储能器压力和长度模型预测)
    - Y_main_seq_target_scaled (缩放后的 result_values 序列输出)
    - Y_seq_lengths_np (原始序列长度)
    - scaler_timed_main (时序输入的scaler)
    - scaler_static_main (静态输入的scaler)
    - scaler_main_seq_target (主序列输出的scaler)
    - X_settings_flat_raw_for_len_model (用于长度预测模型的原始扁平输入，未缩放)
    """
    print(f"--- [主序列模型] 正在从 {filepath} 加载和预处理数据 ---")
    if not os.path.exists(filepath):
        print(f"错误: 文件未找到 {filepath}")
        return None

    df = pd.read_excel(filepath)
    print(f"原始数据共 {len(df)} 条。")

    if 'ai_out_self_end_sign' in df.columns:
        df = df[pd.to_numeric(df['ai_out_self_end_sign'], errors='coerce') == 1]
        print(f"根据 'ai_out_self_end_sign == 1' 筛选后，剩余 {len(df)} 条有效数据。")
    else:
        print("警告: 数据中未找到 'ai_out_self_end_sign' 列，将使用所有数据。")

    # --- 加载长度预测模型及其 Scalers ---
    len_model_path = os.path.join(len_predictor_workspace, 'length_predictor.pth')
    scaler_settings_flat_path = os.path.join(len_predictor_workspace, 'scaler_settings_flat.gz')
    scaler_len_path = os.path.join(len_predictor_workspace, 'scaler_len.gz')

    try:
        scaler_settings_flat_len_model = joblib.load(scaler_settings_flat_path)
        scaler_len_model = joblib.load(scaler_len_path)
        len_model_input_dim = scaler_settings_flat_len_model.n_features_in_
        loaded_len_model = LengthPredictor(input_dim=len_model_input_dim).to(device)
        loaded_len_model.load_state_dict(torch.load(len_model_path, map_location=device))
        loaded_len_model.eval()
        print(f"--- 成功加载长度预测模型: {len_model_path} ---")
    except Exception as e:
        print(f"错误: 无法加载长度预测模型或其scalers: {e}")
        print("请检查 LENGTH_PREDICTOR_WORKSPACE 路径是否正确，以及文件是否存在。")
        return None

    # --- 加载辅助序列预测模型及其 Scalers ---
    aux_model_path = os.path.join(aux_predictor_workspace, 'aux_sequence_generator.pth')  # 这里假设保存的文件名是这个
    # 辅助模型所需的 scaler
    scaler_timed_settings_aux_path = os.path.join(aux_predictor_workspace, 'scaler_timed_settings_aux.gz')
    scaler_static_settings_aux_path = os.path.join(aux_predictor_workspace, 'scaler_static_settings_aux.gz')

    # 辅助模型的输出 scaler 可能是字典
    scaler_aux_seq_targets_path = os.path.join(aux_predictor_workspace, 'scaler_aux_seq_targets.gz')

    try:
        scaler_timed_settings_aux = joblib.load(scaler_timed_settings_aux_path)
        scaler_static_settings_aux = joblib.load(scaler_static_settings_aux_path)
        scaler_aux_seq_targets = joblib.load(scaler_aux_seq_targets_path)  # 这可能是字典或单个scaler

        AUX_MODEL_STATIC_INPUT_DIM_EVAL = scaler_static_settings_aux.n_features_in_ + 1  # 2 (油温, 储能器压力) + 1 (预测长度)
        loaded_aux_model = MLPHeadGenerator(  # 辅助模型现在是 MLPHeadGenerator
            timed_input_dim=scaler_timed_settings_aux.n_features_in_,  # 通常是2 (速度, 位置)
            static_input_dim=AUX_MODEL_STATIC_INPUT_DIM_EVAL,
            seq_output_dim=aux_seq_output_dim_for_aux_model,  # 使用传入的参数
            channel_names=aux_output_channel_names_for_aux_model,  # 使用传入的参数
            max_seq_len=max_seq_len,
            # 以下超参数现在从 train_main_seq.py 传入
            d_model=aux_model_d_model,
            nhead=aux_model_nhead,
            num_encoder_layers=aux_model_num_encoder_layers,
            dim_feedforward=aux_model_dim_feedforward,
            dropout=aux_model_dropout
        ).to(device)
        loaded_aux_model.load_state_dict(torch.load(aux_model_path, map_location=device))
        loaded_aux_model.eval()
        print(f"--- 成功加载辅助序列预测模型: {aux_model_path} ---")
    except Exception as e:
        print(f"错误: 无法加载辅助序列预测模型或其scalers: {e}")
        print("请检查 AUX_PREDICTOR_WORKSPACE 路径、文件名以及辅助模型超参数是否正确。")
        return None

    X_timed_main_raw = []  # (n_samples, max_seq_len, 2 + AUX_SEQ_OUTPUT_DIM) for speed/position + aux_preds
    X_static_main_raw = []  # (n_samples, 2 + 1) for avg_oil_temp, avg_reservoir_pressure + len_pred
    Y_main_seq_target = []  # (n_samples, max_seq_len, 1) for result_values
    Y_seq_lengths = []  # 实际序列长度

    # 用于长度预测模型的原始扁平输入
    X_settings_flat_raw_for_len_model_list = []  # 将其命名为 list，明确其类型

    # 用于收集 result_values 原始数据，以便分析其统计特性
    all_raw_result_values = []

    for index, row in df.iterrows():
        try:
            speeds = parse_str_to_list(row['speed_values'])
            positions = parse_str_to_list(row['position_values'])
            oil_temps = parse_str_to_list(row['oil_temp_values'])
            reservoir_pressures = parse_str_to_list(row['reservoir_pressure_values'])
            result_values = parse_str_to_list(row['result_values'])

            if len(speeds) != 10 or len(
                    positions) != 10 or not oil_temps or not reservoir_pressures or not result_values:
                continue

            # --- 1. 原始时序输入 (速度和位置) - 三次样条插值到 max_seq_len ---
            original_indices = np.arange(10)
            target_indices = np.linspace(0, 9, max_seq_len)

            speeds_np = np.array(speeds)
            positions_np = np.array(positions)

            if max_seq_len < 4 or len(speeds_np) < 4:
                interp_func_s = interp1d(original_indices, speeds_np, kind='linear', fill_value='extrapolate')
                interp_func_p = interp1d(original_indices, positions_np, kind='linear', fill_value='extrapolate')
            else:
                interp_func_s = CubicSpline(original_indices, speeds_np, bc_type='natural', extrapolate=True)
                interp_func_p = CubicSpline(original_indices, positions_np, bc_type='natural', extrapolate=True)

            interp_speed_raw = interp_func_s(target_indices)
            interp_position_raw = interp_func_p(target_indices)

            # --- 2. 静态设置输入 (油温和储能器压力) ---
            avg_oil_temp_raw = np.mean(oil_temps)
            avg_reservoir_pressure_raw = np.mean(reservoir_pressures)

            # --- 3. 为长度预测模型准备扁平输入 (原始的，未缩放) ---
            flat_settings_vector_for_len = np.array(speeds + positions + [avg_oil_temp_raw])
            X_settings_flat_raw_for_len_model_list.append(flat_settings_vector_for_len)  # 追加到列表

            # --- 4. 使用长度预测模型预测长度 (在原始尺度上) ---
            # 需要先缩放长度模型的输入
            flat_settings_vector_for_len_scaled = scaler_settings_flat_len_model.transform(
                flat_settings_vector_for_len.reshape(1, -1))
            with torch.no_grad():
                pred_len_scaled_by_len_model = loaded_len_model(
                    torch.from_numpy(flat_settings_vector_for_len_scaled).float().to(device))
                pred_len_unscaled = scaler_len_model.inverse_transform(pred_len_scaled_by_len_model.cpu().numpy())
                predicted_length_by_len_model = int(np.round(pred_len_unscaled[0, 0]))
                # *** 关键修复：确保预测长度至少为 1 ***
                predicted_length_by_len_model = max(1, predicted_length_by_len_model)

            # --- 5. 使用辅助序列预测模型预测辅助序列 ---
            # 辅助模型输入的时序部分 (速度/位置)
            aux_timed_input_raw = np.stack([interp_speed_raw, interp_position_raw], axis=1)  # (max_seq_len, 2)
            aux_timed_input_scaled = scaler_timed_settings_aux.transform(
                aux_timed_input_raw.reshape(-1, aux_timed_input_raw.shape[1])).reshape(aux_timed_input_raw.shape)
            aux_timed_input_tensor = torch.from_numpy(aux_timed_input_scaled).float().unsqueeze(0).to(
                device)  # (1, max_seq_len, 2)

            # 辅助模型的静态输入 (油温, 储能器压力, 预测长度)
            aux_static_input_raw = np.array([avg_oil_temp_raw, avg_reservoir_pressure_raw]).reshape(1, -1)
            aux_static_input_scaled = scaler_static_settings_aux.transform(aux_static_input_raw)
            predicted_length_for_aux_input_scaled = \
            scaler_len_model.transform(np.array([[predicted_length_by_len_model]]))[0, 0]
            aux_static_input_tensor = torch.cat([
                torch.from_numpy(aux_static_input_scaled).float().to(device),
                torch.tensor([[predicted_length_for_aux_input_scaled]], dtype=torch.float32).to(device)
            ], dim=1)  # (1, 3)

            with torch.no_grad():
                aux_pred_scaled_tensor = loaded_aux_model.generate(
                    aux_timed_input_tensor,
                    aux_static_input_tensor,
                    predicted_length_by_len_model  # 辅助模型也需要这个长度来裁剪输出
                )

            # --- 更安全地处理反归一化和 squeeze ---
            aux_pred_scaled_np = aux_pred_scaled_tensor.cpu().numpy()  # (1, max_seq_len, aux_seq_output_dim_for_aux_model)

            # 初始化一个与 scaled_np 形状相同，但用于存储 unscaled 数据的数组
            aux_pred_unscaled_np = np.zeros_like(aux_pred_scaled_np)

            if isinstance(scaler_aux_seq_targets, dict):
                for c, name in enumerate(aux_output_channel_names_for_aux_model):
                    scaler = scaler_aux_seq_targets.get(name)
                    if scaler:
                        channel_data_scaled = aux_pred_scaled_np[:, :, c].reshape(-1, 1)
                        aux_pred_unscaled_np[:, :, c] = scaler.inverse_transform(channel_data_scaled).reshape(
                            aux_pred_unscaled_np.shape[0], aux_pred_unscaled_np.shape[1], 1
                        )
            else:  # 兼容旧的单个 scaler 的情况
                aux_pred_unscaled_np = scaler_aux_seq_targets.inverse_transform(
                    aux_pred_scaled_np.reshape(-1, aux_seq_output_dim_for_aux_model)).reshape(aux_pred_scaled_np.shape)

            aux_pred_unscaled = np.squeeze(aux_pred_unscaled_np, axis=0)
            # -----------------------------------------------------------------

            # --- 6. 组合新模型的时序输入 (速度, 位置, 辅助模型预测) ---
            # 确保 aux_pred_unscaled 的长度与 interp_speed_raw 匹配
            # 如果不匹配，需要对 aux_pred_unscaled 进行插值或裁剪
            if aux_pred_unscaled.shape[0] != max_seq_len:
                # 简单处理：如果辅助模型输出长度不等于max_seq_len，通常是predicted_length_by_len_model导致的
                # 这里假设 aux_pred_unscaled 是 (generated_len, AUX_SEQ_OUTPUT_DIM)，需要填充或裁剪
                temp_aux_pred = np.zeros((max_seq_len, aux_seq_output_dim_for_aux_model), dtype=np.float32)
                copy_len = min(aux_pred_unscaled.shape[0], max_seq_len)
                temp_aux_pred[:copy_len, :] = aux_pred_unscaled[:copy_len, :]
                aux_pred_unscaled = temp_aux_pred

            combined_timed_input = np.concatenate([
                interp_speed_raw[:, np.newaxis],  # (max_seq_len, 1)
                interp_position_raw[:, np.newaxis],  # (max_seq_len, 1)
                aux_pred_unscaled  # (max_seq_len, AUX_SEQ_OUTPUT_DIM)
            ], axis=1)  # Shape: (max_seq_len, 2 + AUX_SEQ_OUTPUT_DIM_FOR_AUX_MODEL)

            # --- 7. 组合新模型的静态输入 (油温, 储能器压力, 长度模型预测) ---
            combined_static_input = np.array([
                avg_oil_temp_raw,
                avg_reservoir_pressure_raw,
                float(predicted_length_by_len_model)  # 将预测长度作为新模型的静态输入
            ])  # Shape: (3,)

            # --- 8. 处理主序列目标 result_values ---
            target_sequence_length = len(result_values)
            main_target_seq = np.array(result_values).reshape(-1, 1)  # (seq_len, 1)
            all_raw_result_values.extend(main_target_seq.flatten().tolist())  # 收集原始数据

            # *** 关键修复：对目标序列进行 np.log1p 变换 ***
            main_target_seq_transformed = np.log1p(np.maximum(0, main_target_seq))  # 确保非负后进行log1p

            padded_main_target_seq = np.zeros((max_seq_len, 1))
            len_target_clipped = min(target_sequence_length, max_seq_len)
            padded_main_target_seq[:len_target_clipped, :] = main_target_seq_transformed[:len_target_clipped,
                                                             :]  # 使用变换后的目标

            # 添加到列表中
            X_timed_main_raw.append(combined_timed_input)
            X_static_main_raw.append(combined_static_input)
            Y_main_seq_target.append(padded_main_target_seq)
            Y_seq_lengths.append(float(target_sequence_length))

        except (ValueError, TypeError, KeyError) as e:
            print(f"跳过第 {index + 2} 行，数据解析或处理时发生错误: {e}")
            continue

    if not X_timed_main_raw:
        print("错误: 未能成功处理任何数据行。")
        return None

    print(f"--- 主序列数据预处理完成，成功处理 {len(X_timed_main_raw)} 条样本 ---")

    X_timed_main_np = np.array(X_timed_main_raw, dtype=np.float32)
    X_static_main_np = np.array(X_static_main_raw, dtype=np.float32)
    Y_main_seq_target_np = np.array(Y_main_seq_target, dtype=np.float32)  # 现在这个 Y_main_seq_target_np 包含了 log1p 变换
    Y_seq_lengths_np = np.array(Y_seq_lengths, dtype=np.float32)[..., np.newaxis]

    # *** 关键修复：将列表 X_settings_flat_raw_for_len_model_list 转换为 NumPy 数组 ***
    X_settings_flat_raw_for_len_model_np = np.array(X_settings_flat_raw_for_len_model_list, dtype=np.float32)

    # *** 新增：打印 result_values 的原始统计信息 ***
    if all_raw_result_values:
        all_raw_result_values_np = np.array(all_raw_result_values)
        print("\n--- 原始 result_values 统计信息 ---")
        print(f"  Min: {np.min(all_raw_result_values_np):.6f}")
        print(f"  Max: {np.max(all_raw_result_values_np):.6f}")
        print(f"  Mean: {np.mean(all_raw_result_values_np):.6f}")
        print(f"  Std Dev: {np.std(all_raw_result_values_np):.6f}")
        print("------------------------------")

    # --- 归一化所有输入和输出 ---
    scaler_timed_main = StandardScaler().fit(X_timed_main_np.reshape(-1, X_timed_main_np.shape[2]))
    X_timed_main_scaled = scaler_timed_main.transform(X_timed_main_np.reshape(-1, X_timed_main_np.shape[2])).reshape(
        X_timed_main_np.shape)

    scaler_static_main = StandardScaler().fit(X_static_main_np)
    X_static_main_scaled = scaler_static_main.transform(X_static_main_np)

    valid_y_list = []
    for i in range(Y_main_seq_target_np.shape[0]):
        L = int(Y_seq_lengths_np[i, 0])  # 每个样本的真实长度
        if L > 0:
            valid_y_list.append(Y_main_seq_target_np[i, :L, :])
    valid_y = np.concatenate(valid_y_list, axis=0)

    scaler_main_seq_target = StandardScaler().fit(valid_y)

    # 变换时，对每个样本仅对前 L 位做 transform，后面 padding 保持 0（或 transform 后再置回 0）
    Y_main_seq_target_scaled = np.zeros_like(Y_main_seq_target_np, dtype=np.float32)
    for i in range(Y_main_seq_target_np.shape[0]):
        L = int(Y_seq_lengths_np[i, 0])
        if L > 0:
            Y_main_seq_target_scaled[i, :L, :] = scaler_main_seq_target.transform(
                Y_main_seq_target_np[i, :L, :]
            )

    return (
        X_timed_main_scaled,
        X_static_main_scaled,
        Y_main_seq_target_scaled,
        Y_seq_lengths_np,
        scaler_timed_main,
        scaler_static_main,
        scaler_main_seq_target,
        X_settings_flat_raw_for_len_model_np  # 返回 NumPy 数组
    )