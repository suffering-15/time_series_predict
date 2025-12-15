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
import csv
import time

# 确保项目根目录在sys.path中，以便正确导入模型
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../'))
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


def predict_and_plot_main(
        main_predictor_workspace: str,
        len_predictor_workspace: str,
        aux_predictor_workspace: str,
        # 原始输入数据 (与数据加载器类似)
        raw_speeds: list,
        raw_positions: list,
        raw_oil_temps: list,
        raw_reservoir_pressures: list,
        true_result_values_seq: list = None,  # 真实的 result_values 序列用于对比
        output_filename: str = "main_prediction_comparison.png",
        # 主模型超参数 (必须和 train_main_seq.py 中保持一致)
        max_seq_len: int = 384,
        d_model: int = 1024,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        dim_feedforward: int = 1024 * 4,
        dropout: float = 0.2,
        # 辅助模型超参数 (必须和 train_main_seq.py 中保持一致)
        aux_model_d_model: int = 512,
        aux_model_nhead: int = 8,
        aux_model_num_encoder_layers: int = 4,
        aux_model_dim_feedforward: int = 512 * 4,
        aux_model_dropout: float = 0.2,
        aux_seq_output_dim_for_aux_model: int = 5,
        aux_output_channel_names_for_aux_model: list = [
            'Rod Pressure', 'Quick Release Feedback', 'Accumulator Pressure', 'Inject Velocity',
            'Setting Velocity Control'
        ]
):
    print(f"--- [主模型] 正在从工作区加载资源: {main_predictor_workspace} ---")
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 1. 加载长度预测模型和Scalers ---
    try:
        scaler_settings_flat_len_model = joblib.load(os.path.join(len_predictor_workspace, 'scaler_settings_flat.gz'))
        scaler_len_model = joblib.load(os.path.join(len_predictor_workspace, 'scaler_len.gz'))

        len_model_input_dim = scaler_settings_flat_len_model.n_features_in_
        loaded_len_model = LengthPredictor(input_dim=len_model_input_dim).to(DEVICE)
        len_model_path = os.path.join(len_predictor_workspace, 'length_predictor.pth')
        loaded_len_model.load_state_dict(torch.load(len_model_path, map_location=DEVICE))
        loaded_len_model.eval()
        print(f"--- 长度预测器加载成功: {len_model_path} ---")
    except FileNotFoundError as e:
        print(f"错误: 加载长度预测器资源失败: {e}")
        return

    # --- 2. 加载辅助序列预测模型和Scalers ---
    try:
        scaler_timed_settings_aux = joblib.load(os.path.join(aux_predictor_workspace, 'scaler_timed_settings_aux.gz'))
        scaler_static_settings_aux = joblib.load(os.path.join(aux_predictor_workspace, 'scaler_static_settings_aux.gz'))
        scaler_aux_seq_targets = joblib.load(os.path.join(aux_predictor_workspace, 'scaler_aux_seq_targets.gz'))

        aux_model_static_input_dim_eval = scaler_static_settings_aux.n_features_in_ + 1  # 原始静态输入维度 + 1 (预测长度)
        loaded_aux_model = MLPHeadGenerator(
            timed_input_dim=scaler_timed_settings_aux.n_features_in_,
            static_input_dim=aux_model_static_input_dim_eval,
            seq_output_dim=aux_seq_output_dim_for_aux_model,
            channel_names=aux_output_channel_names_for_aux_model,
            max_seq_len=max_seq_len,
            d_model=aux_model_d_model,
            nhead=aux_model_nhead,
            num_encoder_layers=aux_model_num_encoder_layers,
            dim_feedforward=aux_model_dim_feedforward,
            dropout=aux_model_dropout
        ).to(DEVICE)
        aux_model_path = os.path.join(aux_predictor_workspace, 'aux_sequence_generator.pth')
        loaded_aux_model.load_state_dict(torch.load(aux_model_path, map_location=DEVICE))
        loaded_aux_model.eval()
        print(f"--- 辅助序列生成器加载成功: {aux_model_path} ---")
    except FileNotFoundError as e:
        print(f"错误: 加载辅助序列生成器资源失败: {e}")
        return

    # --- 3. 加载主序列预测模型和Scalers ---
    try:
        scaler_timed_main = joblib.load(os.path.join(main_predictor_workspace, 'scaler_timed_main.gz'))
        scaler_static_main = joblib.load(os.path.join(main_predictor_workspace, 'scaler_static_main.gz'))
        scaler_main_seq_target = joblib.load(os.path.join(main_predictor_workspace, 'scaler_main_seq_target.gz'))

        main_timed_input_dim_eval = 2 + aux_seq_output_dim_for_aux_model  # 速度+位置+辅助模型输出维度
        main_static_input_dim_eval = 2 + 1  # 油温+储能器压力+长度预测

        loaded_main_model = MainSequenceGenerator(
            timed_input_dim=main_timed_input_dim_eval,
            static_input_dim=main_static_input_dim_eval,
            max_seq_len=max_seq_len,
            d_model=d_model, nhead=nhead, num_encoder_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward, dropout=dropout
        ).to(DEVICE)
        main_model_path = os.path.join(main_predictor_workspace, 'main_sequence_generator.pth')
        loaded_main_model.load_state_dict(torch.load(main_model_path, map_location=DEVICE))
        loaded_main_model.eval()
        print(f"--- 主序列生成器加载成功: {main_model_path} ---")
    except FileNotFoundError as e:
        print(f"错误: 加载主序列生成器资源失败: {e}")
        return

    # --- 4. 准备单个样本数据进行预测 ---
    with torch.no_grad():
        # --- 4.1. 插值原始时序输入 (速度和位置) ---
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

        # --- 4.2. 静态设置输入 (油温和储能器压力) ---
        avg_oil_temp_raw = np.mean(raw_oil_temps)
        avg_reservoir_pressure_raw = np.mean(raw_reservoir_pressures)

        # --- 4.3. 长度预测模型输入 (扁平原始设置) ---
        # 长度模型输入需要 raw_speeds + raw_positions + avg_oil_temp_raw
        flat_settings_vector_for_len = np.array(raw_speeds + raw_positions + [avg_oil_temp_raw])
        flat_settings_vector_for_len_scaled = scaler_settings_flat_len_model.transform(
            flat_settings_vector_for_len.reshape(1, -1))


            
        start_time = datetime.now()
        # --- 4.4. 预测长度 ---
        pred_len_scaled_by_len_model = loaded_len_model(
            torch.from_numpy(flat_settings_vector_for_len_scaled).float().to(DEVICE))
        pred_len_unscaled = scaler_len_model.inverse_transform(pred_len_scaled_by_len_model.cpu().numpy())
        predicted_length_by_len_model = int(np.round(pred_len_unscaled[0, 0]))
        predicted_length_by_len_model = max(1, predicted_length_by_len_model)  # 确保长度至少为1
        print(f"--- 预测的序列长度: {predicted_length_by_len_model} ---")

        # --- 4.5. 辅助序列模型预测 ---
        # 辅助模型时序输入 (速度/位置)
        aux_timed_input_raw = np.stack([interp_speed_raw, interp_position_raw], axis=1)  # (max_seq_len, 2)
        aux_timed_input_scaled = scaler_timed_settings_aux.transform(
            aux_timed_input_raw.reshape(-1, aux_timed_input_raw.shape[1])).reshape(aux_timed_input_raw.shape)
        aux_timed_input_tensor = torch.from_numpy(aux_timed_input_scaled).float().unsqueeze(0).to(
            DEVICE)  # (1, max_seq_len, 2)

        # 辅助模型静态输入 (油温, 储能器压力, 预测长度)
        aux_static_input_raw = np.array([avg_oil_temp_raw, avg_reservoir_pressure_raw]).reshape(1, -1)
        aux_static_input_scaled = scaler_static_settings_aux.transform(aux_static_input_raw)
        predicted_length_for_aux_input_scaled = scaler_len_model.transform(np.array([[predicted_length_by_len_model]]))[
            0, 0]
        aux_static_input_tensor = torch.cat([
            torch.from_numpy(aux_static_input_scaled).float().to(DEVICE),
            torch.tensor([[predicted_length_for_aux_input_scaled]], dtype=torch.float32).to(DEVICE)
        ], dim=1)  # (1, 3)

        aux_pred_scaled_tensor = loaded_aux_model.generate(
            aux_timed_input_tensor,
            aux_static_input_tensor,
            predicted_length_by_len_model
        )
        aux_pred_scaled_np = aux_pred_scaled_tensor.cpu().numpy()
        aux_pred_unscaled_np = np.zeros_like(aux_pred_scaled_np)

        if isinstance(scaler_aux_seq_targets, dict):
            for c, name in enumerate(aux_output_channel_names_for_aux_model):
                scaler = scaler_aux_seq_targets.get(name)
                if scaler:
                    channel_data_scaled = aux_pred_scaled_np[:, :, c].reshape(-1, 1)
                    aux_pred_unscaled_np[:, :, c] = scaler.inverse_transform(channel_data_scaled).reshape(
                        aux_pred_unscaled_np.shape[0], aux_pred_unscaled_np.shape[1], 1
                    )
        else:
            aux_pred_unscaled_np = scaler_aux_seq_targets.inverse_transform(
                aux_pred_scaled_np.reshape(-1, aux_seq_output_dim_for_aux_model)).reshape(aux_pred_scaled_np.shape)

        aux_pred_unscaled = np.squeeze(aux_pred_unscaled_np, axis=0)
        # 如果辅助模型输出长度不等于max_seq_len，通常是predicted_length_by_len_model导致的
        # 这里需要填充或裁剪，确保与主模型timed input 匹配
        if aux_pred_unscaled.shape[0] != max_seq_len:
            temp_aux_pred = np.zeros((max_seq_len, aux_seq_output_dim_for_aux_model), dtype=np.float32)
            copy_len = min(aux_pred_unscaled.shape[0], max_seq_len)
            temp_aux_pred[:copy_len, :] = aux_pred_unscaled[:copy_len, :]
            aux_pred_unscaled = temp_aux_pred

        
        # --- 4.6. 准备主序列模型输入 ---
        # 组合时序输入 (速度, 位置, 辅助模型预测)
        combined_timed_input_raw = np.concatenate([
            interp_speed_raw[:, np.newaxis],
            interp_position_raw[:, np.newaxis],
            aux_pred_unscaled
        ], axis=1)  # Shape: (max_seq_len, 2 + AUX_SEQ_OUTPUT_DIM_FOR_AUX_MODEL)

        # 组合静态输入 (油温, 储能器压力, 长度模型预测)
        combined_static_input_raw = np.array([
            avg_oil_temp_raw,
            avg_reservoir_pressure_raw,
            float(predicted_length_by_len_model)
        ])  # Shape: (3,)

        # 归一化主模型输入
        x_timed_main_scaled_single = scaler_timed_main.transform(
            combined_timed_input_raw.reshape(-1, combined_timed_input_raw.shape[1])).reshape(1, max_seq_len,
                                                                                             combined_timed_input_raw.shape[
                                                                                                 1])
        x_static_main_scaled_single = scaler_static_main.transform(combined_static_input_raw.reshape(1, -1))

        # 转换为 Tensor
        x_timed_main_scaled_tensor = torch.from_numpy(x_timed_main_scaled_single).float().to(DEVICE)
        x_static_main_scaled_tensor = torch.from_numpy(x_static_main_scaled_single).float().to(DEVICE)

        # --- 4.7. 主序列模型预测 ---
        main_pred_scaled_tensor = loaded_main_model.generate(
            x_timed_main_scaled_tensor,
            x_static_main_scaled_tensor,
            predicted_length_by_len_model
        )

        # 反归一化和反变换
        main_pred_unscaled_after_scaler = scaler_main_seq_target.inverse_transform(
            main_pred_scaled_tensor.squeeze(0).cpu().numpy())
        predicted_main_output_seq = np.expm1(main_pred_unscaled_after_scaler).flatten()
        predicted_main_output_seq = np.maximum(0, predicted_main_output_seq)  # 确保非负

        end_time = datetime.now()
        elapsed = (end_time - start_time).total_seconds()
        print(f"\n--- 总预测与绘图耗时: {elapsed:.2f} 秒 ---")


        # ...在模型加载成功后添加...
        print(f"主模型参数量: {sum(p.numel() for p in loaded_main_model.parameters()):,}")
        print(f"辅助模型参数量: {sum(p.numel() for p in loaded_aux_model.parameters()):,}")
        print(f"长度预测器参数量: {sum(p.numel() for p in loaded_len_model.parameters()):,}")
        # ...existing code...
        #return predicted_main_output_seq, predicted_length_by_len_model


    ## --- 5. 准备真实值 (如果提供) ---
    actual_main_output_seq = None
    if true_result_values_seq is not None and len(true_result_values_seq) > 0:
        actual_main_output_seq = np.array(true_result_values_seq, dtype=float)

    ##--- 6. 绘图 ---
    plt.figure(figsize=(15, 7))

    plot_len = min(predicted_main_output_seq.shape[0], predicted_length_by_len_model)  # 绘制到预测长度
    if actual_main_output_seq is not None:
        plot_len = min(plot_len, len(actual_main_output_seq))
        plt.plot(actual_main_output_seq[:plot_len], label=f'Actual result_values (len={len(actual_main_output_seq)})',
                 color='blue', linestyle='-')

    plt.plot(predicted_main_output_seq[:plot_len],
             label=f'Predicted result_values (len={predicted_main_output_seq.shape[0]})', color='red', linestyle='--')

    plt.title('Main Model Prediction vs. Actual (Result Values)')
    plt.xlabel('Time Step')
    plt.ylabel('Result Values (Valve Opening)')
    plt.legend()
    plt.grid(True)

    output_dir = os.path.dirname(output_filename)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    plt.savefig(output_filename)
    print(f"\n--- 对比分析图已成功保存至: {output_filename} ---")
    plt.close()

def run_batch_test_from_file(dataset_path: str,
                             main_workspace: str,
                             len_workspace: str,
                             aux_workspace: str,
                             output_dir: str = "./workspace/test/batch_results",
                             max_rows: int = None):
    """
    从 Excel/CSV 加载数据集并逐行调用 predict_and_plot_main。
    只预测 ai_out_self_end_sign == 1 的数据，并保存真实长度。
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_excel(dataset_path) if dataset_path.lower().endswith(('.xls', '.xlsx')) else pd.read_csv(dataset_path)
    # 只保留 ai_out_self_end_sign == 1 的行
    if 'ai_out_self_end_sign' in df.columns:
        df = df[df['ai_out_self_end_sign'] == 1]
    else:
        print("警告：数据集中未找到 'ai_out_self_end_sign' 列，未做筛选。")

    if len(df) == 0:
        print("没有满足条件的数据可供预测。")
        return

    # 取第一个样本用于初始化（仅用于模型加载，不做预测）
    first_row = df.iloc[0]
    speeds = parse_str_to_list(first_row['speed_values']) if 'speed_values' in first_row and isinstance(first_row['speed_values'], str) else list(first_row['speed_values'])
    positions = parse_str_to_list(first_row['position_values']) if 'position_values' in first_row and isinstance(first_row['position_values'], str) else list(first_row['position_values'])
    oil_temps = parse_str_to_list(first_row['oil_temp_values']) if 'oil_temp_values' in first_row and isinstance(first_row['oil_temp_values'], str) else list(first_row['oil_temp_values'])
    reservoir_pressures = parse_str_to_list(first_row['reservoir_pressure_values']) if 'reservoir_pressure_values' in first_row and isinstance(first_row['reservoir_pressure_values'], str) else list(first_row['reservoir_pressure_values'])

    print("正在初始化模型，仅加载一次...")
    _ = predict_and_plot_main(
        main_predictor_workspace=main_workspace,
        len_predictor_workspace=len_workspace,
        aux_predictor_workspace=aux_workspace,
        raw_speeds=speeds,
        raw_positions=positions,
        raw_oil_temps=oil_temps,
        raw_reservoir_pressures=reservoir_pressures,
        true_result_values_seq=None,
        output_filename=os.path.join(output_dir, f"sample_init.png")
    )

    results_csv = os.path.join(output_dir, "batch_summary.csv")
    with open(results_csv, 'w', newline='', encoding='utf-8') as fout:
        writer = csv.writer(fout)
        # 新增 true_length 列
        writer.writerow(['row_index', 'predicted_length', 'true_length', 'mae_if_true_exists', 'mse_if_true_exists', 'elapsed_seconds', 'pred_csv'])

        for idx, row in df.iterrows():
            if max_rows is not None and idx >= max_rows:
                break
            try:
                speeds = parse_str_to_list(row['speed_values']) if 'speed_values' in row and isinstance(row['speed_values'], str) else list(row['speed_values'])
                positions = parse_str_to_list(row['position_values']) if 'position_values' in row and isinstance(row['position_values'], str) else list(row['position_values'])
                oil_temps = parse_str_to_list(row['oil_temp_values']) if 'oil_temp_values' in row and isinstance(row['oil_temp_values'], str) else list(row['oil_temp_values'])
                reservoir_pressures = parse_str_to_list(row['reservoir_pressure_values']) if 'reservoir_pressure_values' in row and isinstance(row['reservoir_pressure_values'], str) else list(row['reservoir_pressure_values'])
            except Exception as e:
                print(f"跳过行 {idx}，解析输入失败: {e}")
                continue

            true_seq = None
            true_length = ''
            if 'result_values' in row and isinstance(row['result_values'], str):
                true_seq = parse_str_to_list(row['result_values'])
                true_length = len(true_seq)
            elif 'result_values' in row and isinstance(row['result_values'], list):
                true_seq = row['result_values']
                true_length = len(true_seq)

            t0 = time.time()
            pred_seq, pred_len = predict_and_plot_main(
                main_predictor_workspace=main_workspace,
                len_predictor_workspace=len_workspace,
                aux_predictor_workspace=aux_workspace,
                raw_speeds=speeds,
                raw_positions=positions,
                raw_oil_temps=oil_temps,
                raw_reservoir_pressures=reservoir_pressures,
                true_result_values_seq=true_seq,
                output_filename=os.path.join(output_dir, f"sample_{idx}_comparison.png")
            )
            elapsed = time.time() - t0

            pred_csv_path = os.path.join(output_dir, f"sample_{idx}_pred.csv")
            np.savetxt(pred_csv_path, pred_seq, delimiter=',', header='predicted', comments='')

            mae_val = ''
            mse_val = ''
            if true_seq is not None and len(true_seq) > 0:
                from sklearn.metrics import mean_absolute_error, mean_squared_error
                comp_len = min(len(true_seq), len(pred_seq))
                mae_val = mean_absolute_error(np.array(true_seq)[:comp_len], np.array(pred_seq)[:comp_len])
                mse_val = mean_squared_error(np.array(true_seq)[:comp_len], np.array(pred_seq)[:comp_len])

            # 新增 true_length 列
            writer.writerow([idx, pred_len, true_length, mae_val, mse_val, f"{elapsed:.4f}", pred_csv_path])
            print(f"[ROW {idx}] done. len={pred_len}, true_len={true_length}, mae={mae_val}, time={elapsed:.3f}s")

    print(f"批量测试完成，汇总保存在: {results_csv}")

# 替换或扩展 __main__ 中逻辑：如果指定 DATASET_PATH 则运行批量测试
if __name__ == '__main__':
    # ============================ 用户需要修改的区域 ============================
    # 1. 设置包含主模型训练产物的工作区路径
    #    修改为您通过 `train_main_seq.py` 训练后生成的文件夹路径
    MAIN_PREDICTOR_WORKSPACE = "../workspace/main_predictor/20251008_224536"  # <--- 修改这里

    # 2. 设置长度预测模型和辅助序列预测模型的工作区路径 (与 train_main_seq.py 中保持一致)
    LENGTH_PREDICTOR_WORKSPACE = '../workspace/length_predictor/20251008_213634'
    AUX_PREDICTOR_WORKSPACE = '../workspace/auxiliary_predictor/20251008_213837'

    # 3. 提供一个用于预测的原始数据样本
    #    这些数据应该与您训练数据中的原始格式和数量匹配 (例如，speed_values 和 position_values 10个点)
    example_speeds = [0.00,0.30,0.60,6.00,6.00,6.00,6.00,1.00,0.00,0.00]
    example_positions = [6.06,50.00,82.00,127.00,180.00,190.00,220.00,250.00,0.00,0.00]
    # 注意：oil_temp 和 reservoir_pressure 在原始数据中是序列，但在数据预处理时取了平均值
    # 这里我们提供一个列表，脚本会取平均值
    example_oil_temps = [41.00] * 10
    example_reservoir_pressures = [190.0] * 10  # 假设一个示例值
    # 4. (可选) 提供真实的快排阀开度序列 (result_values) 用于对比
    #    这应该是原始的、未缩放、未log1p变换的真实序列
    # example_true_result_values = [0.070848, 0.115985, 0.114192, 0.125286, 0.131637, 0.133355, 0.135615, 0.141748,
                                #   0.134839, 0.138843, 0.139841, 0.141170, 0.145961, 0.145138, 0.147685, 0.147638,
                                #   0.150933, 0.151559, 0.155145, 0.156396, 0.157943, 0.161965, 0.161584, 0.163812,
                                #   0.164287, 0.167359, 0.166455, 0.172143, 0.173842, 0.175888, 0.180179, 0.182761,
                                #   0.185687, 0.184477, 0.187770, 0.189137, 0.188667, 0.193984, 0.197433, 0.197502,
                                #   0.201258, 0.203456, 0.201932, 0.204353, 0.206877, 0.211037, 0.216450, 0.217211,
                                #   0.219726, 0.218996, 0.220007, 0.225043, 0.225850, 0.229430, 0.230486, 0.233473,
                                #   0.236272, 0.239238, 0.244363, 0.245210, 0.248585, 0.250454, 0.250898, 0.254549,
                                #   0.258453, 0.260620, 0.262324, 0.263250, 0.264697, 0.264642, 0.266916, 0.267418,
                                #   0.270561, 0.272327, 0.272908, 0.275865, 0.275296, 0.278969, 0.283229, 0.287060,
                                #   0.290878, 0.293342, 0.294197, 0.294218, 0.292588, 0.290418, 0.297384, 0.304346,
                                #   0.307477, 0.313736, 0.311982, 0.308946, 0.309885, 0.304936, 0.307841, 0.304766,
                                #   0.309620, 0.312942, 0.313563, 0.317522, 0.314473, 0.314259, 0.314252, 0.316519,
                                #   0.317991, 0.318118, 0.320023, 0.317981, 0.317457, 0.318310, 0.319119, 0.319618,
                                #   0.319020, 0.320459, 0.318583, 0.319402, 0.321478, 0.320344, 0.318240, 0.316665,
                                #   0.320725, 0.316805, 0.325383, 0.329880, 0.323296, 0.328455, 0.322762, 0.324032,
                                #   0.324032, 0.324663, 0.328248, 0.330040, 0.332116, 0.335417, 0.338403, 0.339299,
                                #   0.341976, 0.347013, 0.348793, 0.349048, 0.355734, 0.351276, 0.350832, 0.349223,
                                #   0.346304, 0.345689, 0.342815, 0.340086, 0.316574, 0.316574, 0.316816, 0.317305,
                                #   0.317552, 0.318052, 0.318052, 0.318559, 0.318815, 0.319333, 0.319073, 0.319858,
                                #   0.319333, 0.318305, 0.320123, 0.319063, 0.318169, 0.317171, 0.315834, 0.313692,
                                #   0.311992, 0.310250, 0.307087, 0.304184, 0.301518, 0.296809, 0.291581, 0.284599,
                                #   0.278573, 0.274683, 0.270543, 0.266537, 0.262591, 0.258385, 0.253315, 0.247977,
                                #   0.242086, 0.234970, 0.228169, 0.222821, 0.217077, 0.211275, 0.204560, 0.199024,
                                #   0.193676, 0.189265, 0.184910, 0.181340, 0.178666, 0.176909
                                #   ]
    example_true_result_values = [0.179341,0.178636,0.179348,0.088293,0.106535,0.121274,0.120757,0.121893,0.133633,0.136323,0.142966,0.140729,0.139107,0.141497,0.144492,0.151005,0.154695,0.156273,0.153071,0.158278,0.158719,0.159536,0.164923,0.165035,0.167801,0.173199,0.174902,0.179435,0.184516,0.190108,0.197057,0.202637,0.212185,0.215962,0.218432,0.222319,0.224822,0.227602,0.233948,0.239380,0.245166,0.249584,0.253373,0.256041,0.256834,0.262189,0.264414,0.265565,0.270983,0.273508,0.276909,0.281983,0.284130,0.289502,0.294196,0.300051,0.302917,0.307879,0.310320,0.314384,0.319210,0.317333,0.320107,0.321619,0.323533,0.326463,0.326619,0.332350,0.333732,0.340378,0.343907,0.341427,0.345157,0.342532,0.343659,0.346790,0.343602,0.345277,0.348696,0.344222,0.345426,0.344620,0.341971,0.339937,0.338674,0.338287,0.336887,0.337267,0.339796,0.337146,0.334673,0.334599,0.331676,0.330981,0.331930,0.332872,0.332838,0.332837,0.329929,0.329287,0.326165,0.327451,0.326907,0.323837,0.325405,0.323733,0.322395,0.322133,0.321872,0.320849,0.319366,0.319042,0.319125,0.317141,0.317542,0.315121,0.316212,0.315758,0.311664,0.316796,0.314864,0.317158,0.320765,0.320537,0.323681,0.311631,0.310804,0.310197,0.310399,0.309601,0.310804,0.310804,0.309998,0.311009,0.311215,0.310804,0.311009,0.311841,0.311215,0.310937,0.310916,0.310145,0.309056,0.307465,0.305602,0.303293,0.301141,0.297997,0.294403,0.289574,0.284845,0.279522,0.275640,0.272187,0.268753,0.265154,0.261802,0.257347,0.252148,0.246983,0.241460,0.234362,0.227696,0.222358,0.216417,0.210915,0.204709,0.198911,0.194032,0.189692,0.185364,0.181844,0.179222,0.177560]  # <--- 如果没有真实值可对比，留空即可
    # ========================================================================
    OUTPUT_FILENAME = f"../workspace/test/test_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"

    if not os.path.isdir(MAIN_PREDICTOR_WORKSPACE):
        print(f"\n错误: 无法找到指定的主模型工作区路径 '{MAIN_PREDICTOR_WORKSPACE}'。")
        print("请先运行 train_main_seq.py 进行训练，然后将此处的路径修改为正确的训练产物路径。")
    elif not os.path.isdir(LENGTH_PREDICTOR_WORKSPACE):
        print(f"\n错误: 无法找到指定的长度预测器工作区路径 '{LENGTH_PREDICTOR_WORKSPACE}'。")
    elif not os.path.isdir(AUX_PREDICTOR_WORKSPACE):
        print(f"\n错误: 无法找到指定的辅助预测器工作区路径 '{AUX_PREDICTOR_WORKSPACE}'。")
    else:
        # 如果你希望用数据集批量测试，修改下面路径并取消注释
        #  "../dataset/lk_bases1013.xlsx"  # 或 .csv
        # DATASET_PATH = ""
        # print("————————————————————————开始——————————————————")
        # if os.path.exists(DATASET_PATH):
            # run_batch_test_from_file(
                # dataset_path=DATASET_PATH,
                # main_workspace=MAIN_PREDICTOR_WORKSPACE,
                # len_workspace=LENGTH_PREDICTOR_WORKSPACE,
                # aux_workspace=AUX_PREDICTOR_WORKSPACE,
                # output_dir=f"../workspace/test/batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                # max_rows=None  # 设置上限行数以便调试
            # )
        # else:
            # 原有单样本测试调用（保持不变）
            print("单例测试")
            predict_and_plot_main(
                main_predictor_workspace=MAIN_PREDICTOR_WORKSPACE,
                len_predictor_workspace=LENGTH_PREDICTOR_WORKSPACE,
                aux_predictor_workspace=AUX_PREDICTOR_WORKSPACE,
                raw_speeds=example_speeds,
                raw_positions=example_positions,
                raw_oil_temps=example_oil_temps,
                raw_reservoir_pressures=example_reservoir_pressures,
                true_result_values_seq=example_true_result_values,
                output_filename=OUTPUT_FILENAME
            )



