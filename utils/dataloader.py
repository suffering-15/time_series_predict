# 文件: utils/dataloader.py

import pandas as pd
import numpy as np
import os


def parse_str_to_list(s):
    """将逗号分隔的字符串解析为浮点数列表。"""
    if not isinstance(s, str):
        return []
    return [float(x) for x in s.split(',') if x.strip()]


def load_and_preprocess_data(filepath, max_seq_len):
    """
    从指定的Excel文件加载并预处理数据。

    Args:
        filepath (str): Excel数据文件的路径。
        max_seq_len (int): 序列数据的最大长度，用于填充。

    Returns:
        tuple: 包含四个numpy数组的元组:
               (X_settings, X_seq_input, Y_seq_target, Y_len_target)
               如果数据无法处理，则返回 None。
    """
    print(f"--- 正在从 {filepath} 加载和预处理数据 ---")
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
    X_settings, X_seq_input_channels, Y_seq_targets, Y_len_target = [], [], [], []

    # 定义用于Encoder输入的辅助序列列 (这些是模型输入，预测时可获取)
    encoder_aux_input_cols = [
        'rod_pressure_values',
        'accumulator_pressure_values',
        'inject_velocity_n4_values'  # 实际速度-平滑
    ]

    # 定义需要Decoder预测的所有输出序列列 (这些是模型输出，预测时不可获取)
    # result_values 是主输出，其他是辅助输出
    decoder_output_cols = [
        'result_values',  # 主输出，索引0
        'quick_release_feedback_values',
        'reservoir_pressure_values',
        'inject_velocity_values',
        'setting_velocity_control_values'
    ]

    for index, row in df.iterrows():
        try:
            # 1. 解析静态设置输入
            speeds = parse_str_to_list(row['speed_values'])
            positions = parse_str_to_list(row['position_values'])
            oil_temps = parse_str_to_list(row['oil_temp_values'])

            if len(speeds) != 10 or len(positions) != 10 or not oil_temps:
                # print(f"跳过第 {index + 2} 行: 静态输入格式错误 (速度/位置/油温)。")
                continue

            avg_oil_temp = np.mean(oil_temps)
            settings_vector = np.array(speeds + positions + [avg_oil_temp])

            # 2. 解析主输入序列 (setting_velocity_plan_values)
            main_encoder_input_seq = parse_str_to_list(row['setting_velocity_plan_values'])
            if not main_encoder_input_seq:
                # print(f"跳过第 {index + 2} 行: 主输入序列 'setting_velocity_plan_values' 为空。")
                continue

            # 3. 解析并整合Encoder辅助特征序列 (rod_pressure_values, accumulator_pressure_values, inject_velocity_n4_values)
            current_encoder_input_channels = [main_encoder_input_seq]
            for col in encoder_aux_input_cols:
                aux_seq = parse_str_to_list(row[col])
                if aux_seq:
                    # 为保证长度一致，将所有辅助序列重采样到与主输入序列相同的长度
                    if len(aux_seq) != len(main_encoder_input_seq):
                        xp = np.linspace(0, 1, len(aux_seq))
                        fp = aux_seq
                        x_new = np.linspace(0, 1, len(main_encoder_input_seq))
                        aux_seq_resampled = np.interp(x_new, xp, fp)
                        current_encoder_input_channels.append(aux_seq_resampled.tolist())
                    else:
                        current_encoder_input_channels.append(aux_seq)
                else:  # 如果辅助序列为空，用0填充
                    current_encoder_input_channels.append([0.0] * len(main_encoder_input_seq))

            # 将Encoder的多个通道合并成 (seq_len, num_encoder_channels) 的形状
            multi_channel_encoder_input = np.array(current_encoder_input_channels).T
            len_encoder_input = min(len(main_encoder_input_seq), max_seq_len)
            padded_encoder_input_seq = np.zeros((max_seq_len, multi_channel_encoder_input.shape[1]))
            padded_encoder_input_seq[:len_encoder_input, :] = multi_channel_encoder_input[:len_encoder_input, :]

            # 4. 解析并整合Decoder的所有目标序列 (result_values + 新增的辅助输出)
            current_decoder_target_channels = []
            target_sequence_length = len(parse_str_to_list(row['result_values']))  # 以result_values的长度为基准
            if target_sequence_length == 0:
                # print(f"跳过第 {index + 2} 行: 主目标序列 'result_values' 为空。")
                continue

            for col in decoder_output_cols:
                output_seq = parse_str_to_list(row[col])
                if output_seq:
                    # 将所有输出序列重采样到与主输出序列相同的长度
                    if len(output_seq) != target_sequence_length:
                        xp = np.linspace(0, 1, len(output_seq))
                        fp = output_seq
                        x_new = np.linspace(0, 1, target_sequence_length)
                        output_seq_resampled = np.interp(x_new, xp, fp)
                        current_decoder_target_channels.append(output_seq_resampled.tolist())
                    else:
                        current_decoder_target_channels.append(output_seq)
                else:  # 如果辅助输出序列为空，用0填充
                    current_decoder_target_channels.append([0.0] * target_sequence_length)

            multi_channel_decoder_target = np.array(
                current_decoder_target_channels).T  # (target_seq_len, num_output_channels)

            padded_target_seq = np.zeros((max_seq_len, multi_channel_decoder_target.shape[1]))
            len_target = min(target_sequence_length, max_seq_len)
            padded_target_seq[:len_target, :] = multi_channel_decoder_target[:len_target, :]

            X_settings.append(settings_vector)
            X_seq_input_channels.append(padded_encoder_input_seq)  # Encoder的输入序列 (目前在main中未直接使用)
            Y_seq_targets.append(padded_target_seq)  # Decoder的输出序列 (多通道)
            Y_len_target.append(float(target_sequence_length))  # 目标序列的真实长度

        except (ValueError, TypeError) as e:
            print(f"跳过第 {index + 2} 行，数据解析或处理时发生错误: {e}")
            continue

    if not X_settings:
        print("错误: 未能成功处理任何数据行。")
        return None

    print(f"--- 数据预处理完成，成功处理 {len(X_settings)} 条样本 ---")
    print(f"--- Encoder输入序列现在有 {X_seq_input_channels[0].shape[1]} 个通道 ---")
    print(f"--- Decoder输出序列现在有 {Y_seq_targets[0].shape[1]} 个通道 ---")

    return (
        np.array(X_settings, dtype=np.float32),
        np.array(X_seq_input_channels, dtype=np.float32),  # 形状: (n_samples, max_seq_len, n_encoder_channels)
        np.array(Y_seq_targets, dtype=np.float32),  # 形状: (n_samples, max_seq_len, n_decoder_channels)
        np.array(Y_len_target, dtype=np.float32)[..., np.newaxis]
    )