# 文件: utils/dataloader_auxiliary_seq.py

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import CubicSpline, interp1d  # 新增导入


def parse_str_to_list(s):
    """将逗号分隔的字符串解析为浮点数列表。"""
    if not isinstance(s, str):
        return []
    return [float(x) for x in s.split(',') if x.strip()]


def load_and_preprocess_auxiliary_data(filepath, max_seq_len):
    """
    为辅助序列模型加载和预处理数据。
    输入:
    - 10段时序相关的位置position_values (通过三次样条插值到max_seq_len)
    - 10段时序相关的速度speed_values (通过三次样条插值到max_seq_len)
    - 常量油温oil_temp_values (取平均值)
    - 常量储能器压力数组reservoir_pressure_values (取平均值)

    输出:
    - rod_pressure_values
    - quick_release_feedback_values
    - accumulator_pressure_values
    - inject_velocity_values
    - setting_velocity_control_values (新增)

    返回:
    - X_timed_settings_scaled (缩放后的插值时序输入)
    - X_static_settings_scaled (缩放后的静态输入)
    - Y_aux_seq_targets_scaled (缩放后的辅助序列输出)
    - Y_seq_lengths_np (原始序列长度)
    - scaler_timed_settings (时序输入的scaler)
    - scaler_static_settings (静态输入的scaler)
    - scaler_aux_seq_targets (辅助序列输出的scaler)
    - X_settings_flat_raw_np (用于长度预测模型的原始扁平输入)
    """
    print(f"--- [辅助序列模型] 正在从 {filepath} 加载和预处理数据 ---")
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

    X_timed_settings_raw = []  # (n_samples, max_seq_len, 2) for speed/position after interpolation
    X_static_settings_raw = []  # (n_samples, 2) for avg_oil_temp, avg_reservoir_pressure
    Y_aux_seq_targets = []  # (n_samples, max_seq_len, num_outputs)
    Y_seq_lengths = []  # 实际序列长度
    X_settings_flat_raw = []  # 用于长度预测模型的原始扁平输入

    # *** 修改：新增 'setting_velocity_control_values' 作为输出 ***
    output_cols = [
        'rod_pressure_values',
        'quick_release_feedback_values',
        'accumulator_pressure_values',
        'inject_velocity_values',
        'setting_velocity_control_values'  # 新增
    ]

    for index, row in df.iterrows():
        try:
            speeds = parse_str_to_list(row['speed_values'])
            positions = parse_str_to_list(row['position_values'])
            oil_temps = parse_str_to_list(row['oil_temp_values'])
            reservoir_pressures = parse_str_to_list(row['reservoir_pressure_values'])

            if len(speeds) != 10 or len(positions) != 10 or not oil_temps or not reservoir_pressures:
                continue

            # --- 1. 时序设置输入 (速度和位置) - 三次样条插值到 max_seq_len ---
            original_indices = np.arange(10)  # 原始数据的索引点 (0到9)
            target_indices = np.linspace(0, 9, max_seq_len)  # 目标插值点

            speeds_np = np.array(speeds)
            positions_np = np.array(positions)

            # 根据目标长度判断使用哪种插值
            if max_seq_len < 4 or len(speeds_np) < 4:  # 如果目标长度或原始数据点不足4个，退化为线性插值
                interp_func_s = interp1d(original_indices, speeds_np, kind='linear', fill_value='extrapolate')
                interp_func_p = interp1d(original_indices, positions_np, kind='linear', fill_value='extrapolate')
            else:
                interp_func_s = CubicSpline(original_indices, speeds_np, bc_type='natural', extrapolate=True)
                interp_func_p = CubicSpline(original_indices, positions_np, bc_type='natural', extrapolate=True)

            interp_speed = interp_func_s(target_indices)
            interp_position = interp_func_p(target_indices)

            timed_settings = np.stack([interp_speed, interp_position], axis=1)  # Shape: (max_seq_len, 2)
            # --- 插值结束 ---

            # 2. 静态设置输入 (油温和储能器压力)
            avg_oil_temp = np.mean(oil_temps)
            avg_reservoir_pressure = np.mean(reservoir_pressures)
            static_settings = np.array([avg_oil_temp, avg_reservoir_pressure])

            # 3. 用于长度预测模型的原始扁平输入 (保持不变)
            flat_settings_vector = np.array(speeds + positions + [avg_oil_temp])
            X_settings_flat_raw.append(flat_settings_vector)

            # 4. 解析目标序列 (包括新增的输出)
            # 使用第一个输出序列的长度作为基准长度
            first_output_seq = parse_str_to_list(row[output_cols[0]])
            if not first_output_seq:
                continue

            target_sequence_length = len(first_output_seq)

            current_output_channels = []
            for col in output_cols:
                output_seq = parse_str_to_list(row[col])
                if not output_seq:
                    current_output_channels.append([0.0] * target_sequence_length)
                    continue

                if len(output_seq) != target_sequence_length:
                    xp = np.linspace(0, 1, len(output_seq))
                    fp = output_seq
                    x_new = np.linspace(0, 1, target_sequence_length)
                    output_seq_resampled = np.interp(x_new, xp, fp)
                    current_output_channels.append(output_seq_resampled.tolist())
                else:
                    current_output_channels.append(output_seq)

            multi_channel_output_target = np.array(current_output_channels).T  # (seq_len, num_outputs)

            padded_target_seq = np.zeros((max_seq_len, multi_channel_output_target.shape[1]))
            len_target_clipped = min(target_sequence_length, max_seq_len)
            padded_target_seq[:len_target_clipped, :] = multi_channel_output_target[:len_target_clipped, :]

            # 添加到列表中
            X_timed_settings_raw.append(timed_settings)
            X_static_settings_raw.append(static_settings)
            Y_aux_seq_targets.append(padded_target_seq)
            Y_seq_lengths.append(float(target_sequence_length))

        except (ValueError, TypeError) as e:
            print(f"跳过第 {index + 2} 行，数据解析或处理时发生错误: {e}")
            continue

    if not X_timed_settings_raw:
        print("错误: 未能成功处理任何数据行。")
        return None

    print(f"--- 数据预处理完成，成功处理 {len(X_timed_settings_raw)} 条样本 ---")

    X_timed_settings_np = np.array(X_timed_settings_raw, dtype=np.float32)
    X_static_settings_np = np.array(X_static_settings_raw, dtype=np.float32)
    Y_aux_seq_targets_np = np.array(Y_aux_seq_targets, dtype=np.float32)
    Y_seq_lengths_np = np.array(Y_seq_lengths, dtype=np.float32)[..., np.newaxis]
    X_settings_flat_raw_np = np.array(X_settings_flat_raw, dtype=np.float32)

    # *** 注意：scaler_timed_settings 现在将在插值后的 MAX_SEQ_LEN 长度数据上进行拟合 ***
    scaler_timed_settings = StandardScaler().fit(X_timed_settings_np.reshape(-1, X_timed_settings_np.shape[2]))
    X_timed_settings_scaled = scaler_timed_settings.transform(
        X_timed_settings_np.reshape(-1, X_timed_settings_np.shape[2])).reshape(X_timed_settings_np.shape)

    scaler_static_settings = StandardScaler().fit(X_static_settings_np)
    X_static_settings_scaled = scaler_static_settings.transform(X_static_settings_np)

    scaler_aux_seq_targets = StandardScaler().fit(Y_aux_seq_targets_np.reshape(-1, Y_aux_seq_targets_np.shape[2]))
    Y_aux_seq_targets_scaled = scaler_aux_seq_targets.transform(
        Y_aux_seq_targets_np.reshape(-1, Y_aux_seq_targets_np.shape[2])).reshape(Y_aux_seq_targets_np.shape)

    return (
        X_timed_settings_scaled,
        X_static_settings_scaled,
        Y_aux_seq_targets_scaled,
        Y_seq_lengths_np,
        scaler_timed_settings,
        scaler_static_settings,
        scaler_aux_seq_targets,
        X_settings_flat_raw_np
    )