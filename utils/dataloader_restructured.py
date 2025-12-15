# 文件: utils/dataloader_restructured.py

import pandas as pd
import numpy as np
import os


def parse_str_to_list(s):
    """将逗号分隔的字符串解析为浮点数列表。"""
    if not isinstance(s, str):
        return []
    return [float(x) for x in s.split(',') if x.strip()]


def load_and_preprocess_data_restructured(filepath, max_seq_len):
    """
    为两阶段模型加载和预处理数据。
    """
    print(f"--- [重构版] 正在从 {filepath} 加载和预处理数据 ---")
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
    # 用于阶段一（长度预测）的输入
    X_settings_flat = []

    # 用于阶段二（序列生成）的输入
    X_settings_timed = []  # (n_samples, 10, 2) for speed/position
    X_settings_static = []  # (n_samples, 1) for oil_temp

    # 两个阶段共用的目标
    Y_seq_targets = []
    Y_len_target = []

    decoder_output_cols = [
        'result_values', 'quick_release_feedback_values', 'reservoir_pressure_values',
        'inject_velocity_values', 'setting_velocity_control_values'
    ]

    for index, row in df.iterrows():
        try:
            # 1. 解析设置输入
            speeds = parse_str_to_list(row['speed_values'])
            positions = parse_str_to_list(row['position_values'])
            oil_temps = parse_str_to_list(row['oil_temp_values'])

            if len(speeds) != 10 or len(positions) != 10 or not oil_temps:
                continue

            avg_oil_temp = np.mean(oil_temps)

            # 准备阶段一的输入：扁平化的设置向量
            flat_settings_vector = np.array(speeds + positions + [avg_oil_temp])

            # 准备阶段二的输入：时序化和静态设置
            timed_settings = np.stack([speeds, positions], axis=1)  # Shape: (10, 2)
            static_settings = np.array([avg_oil_temp])  # Shape: (1,)

            # 2. 解析目标序列
            result_seq = parse_str_to_list(row['result_values'])
            if not result_seq:
                continue

            target_sequence_length = len(result_seq)

            current_decoder_target_channels = []
            for col in decoder_output_cols:
                output_seq = parse_str_to_list(row[col])
                if output_seq:
                    if len(output_seq) != target_sequence_length:
                        xp = np.linspace(0, 1, len(output_seq))
                        fp = output_seq
                        x_new = np.linspace(0, 1, target_sequence_length)
                        output_seq_resampled = np.interp(x_new, xp, fp)
                        current_decoder_target_channels.append(output_seq_resampled.tolist())
                    else:
                        current_decoder_target_channels.append(output_seq)
                else:
                    current_decoder_target_channels.append([0.0] * target_sequence_length)

            multi_channel_decoder_target = np.array(current_decoder_target_channels).T

            padded_target_seq = np.zeros((max_seq_len, multi_channel_decoder_target.shape[1]))
            len_target_clipped = min(target_sequence_length, max_seq_len)
            padded_target_seq[:len_target_clipped, :] = multi_channel_decoder_target[:len_target_clipped, :]

            # 添加到各自的列表中
            X_settings_flat.append(flat_settings_vector)
            X_settings_timed.append(timed_settings)
            X_settings_static.append(static_settings)
            Y_seq_targets.append(padded_target_seq)
            Y_len_target.append(float(target_sequence_length))

        except (ValueError, TypeError) as e:
            print(f"跳过第 {index + 2} 行，数据解析或处理时发生错误: {e}")
            continue

    if not X_settings_flat:
        print("错误: 未能成功处理任何数据行。")
        return None

    print(f"--- 数据预处理完成，成功处理 {len(X_settings_flat)} 条样本 ---")

    return (
        np.array(X_settings_flat, dtype=np.float32),
        np.array(X_settings_timed, dtype=np.float32),
        np.array(X_settings_static, dtype=np.float32),
        np.array(Y_seq_targets, dtype=np.float32),
        np.array(Y_len_target, dtype=np.float32)[..., np.newaxis]
    )