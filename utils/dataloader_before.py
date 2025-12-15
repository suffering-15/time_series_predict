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
    # 初始化列表以存储处理后的数据
    X_settings, X_seq_input, Y_seq_target, Y_len_target = [], [], [], []
    aux_feature_cols = [
        'rod_pressure_values',
        'accumulator_pressure_values',
        'inject_velocity_n4_values' # 实际速度-平滑
    ]
    for index, row in df.iterrows():
        try:
            # 1. 解析静态设置输入
            speeds = parse_str_to_list(row['speed_values'])
            positions = parse_str_to_list(row['position_values'])
            # if positions:  # 确保列表不为空
            #     positions[0] = 0.0
            oil_temps = parse_str_to_list(row['oil_temp_values'])

            # 校验核心输入
            if len(speeds) != 10 or len(positions) != 10 or not oil_temps:
                print(f"跳过第 {index + 2} 行: 静态输入格式错误 (速度/位置/油温)。")
                continue

            # 组合成21维向量: 10速 + 10位 + 1平均油温
            avg_oil_temp = np.mean(oil_temps)
            settings_vector = np.array(speeds + positions + [avg_oil_temp])

            # 2. 解析主输入序列和目标序列
            main_input_seq = parse_str_to_list(row['setting_velocity_plan_values'])
            target_seq = parse_str_to_list(row['result_values'])

            if not main_input_seq or not target_seq:
                continue

            # 3. [核心改动] 解析并整合辅助特征序列
            all_input_channels = [main_input_seq]
            for col in aux_feature_cols:
                aux_seq = parse_str_to_list(row[col])
                if aux_seq:
                    # 为保证长度一致，将所有辅助序列重采样到与主输入序列相同的长度
                    if len(aux_seq) != len(main_input_seq):
                        # 使用线性插值进行重采样
                        xp = np.linspace(0, 1, len(aux_seq))
                        fp = aux_seq
                        x_new = np.linspace(0, 1, len(main_input_seq))
                        aux_seq_resampled = np.interp(x_new, xp, fp)
                        all_input_channels.append(aux_seq_resampled.tolist())
                    else:
                        all_input_channels.append(aux_seq)
                else:  # 如果辅助序列为空，用0填充
                    all_input_channels.append([0.0] * len(main_input_seq))

            # 将多个通道合并成 (seq_len, num_channels) 的形状
            multi_channel_input = np.array(all_input_channels).T

            # 4. 对多通道输入和目标进行填充
            num_channels = multi_channel_input.shape[1]
            padded_input_seq = np.zeros((max_seq_len, num_channels))
            len_input = min(len(main_input_seq), max_seq_len)
            padded_input_seq[:len_input, :] = multi_channel_input[:len_input, :]

            padded_target_seq = np.zeros(max_seq_len)
            len_target = min(len(target_seq), max_seq_len)
            padded_target_seq[:len_target] = target_seq[:len_target]

            X_settings.append(settings_vector)
            X_seq_input.append(padded_input_seq)
            Y_seq_target.append(padded_target_seq)
            Y_len_target.append(float(len(target_seq)))
        except (ValueError, TypeError) as e:
            print(f"跳过第 {index + 2} 行，数据解析或处理时发生错误: {e}")
        continue


    if not X_settings:
        print("错误: 未能成功处理任何数据行。")
        return None

    print(f"--- 数据预处理完成，成功处理 {len(X_settings)} 条样本 ---")
    print(f"--- 输入序列现在有 {X_seq_input[0].shape[1]} 个通道 ---")

    return (
        np.array(X_settings, dtype=np.float32),
        np.array(X_seq_input, dtype=np.float32),  # 形状: (n_samples, max_seq_len, n_channels)
        np.array(Y_seq_target, dtype=np.float32)[..., np.newaxis],
        np.array(Y_len_target, dtype=np.float32)[..., np.newaxis]
    )