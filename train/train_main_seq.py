# 文件: train/train_main_seq.py

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
from tqdm import tqdm
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import random
import sys

# 确保项目根目录在 sys.path 中（使得 from utils... 等导入可用）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 导入主模型和主数据加载器
from utils.dataloader_main_seq import load_and_preprocess_main_data
from models import MainSequenceGenerator

# 导入辅助模型和长度预测模型（虽然这里不直接实例化，但用于加载预训练模型的类型提示）
from models import MLPHeadGenerator
from models import LengthPredictor
from utils import SpectralLoss
# 全局设置
TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
BASE_WORKSPACE = f'./workspace/main_predictor/{TIMESTAMP}'  # 新的工作区路径
FILE_PATH = './dataset/com.xlsx'  # 您的数据文件路径

# 预训练模型的工作区路径
LENGTH_PREDICTOR_WORKSPACE = './workspace/length_predictor/20251008_213634'  # 请替换为实际路径
AUX_PREDICTOR_WORKSPACE = './workspace/auxiliary_predictor/20251008_213837'  # 请替换为实际路径

MAX_SEQ_LEN = 384  # 与辅助模型保持一致
MAIN_SEQ_OUTPUT_DIM = 1  # 主模型的输出维度，只预测 result_values
MAIN_OUTPUT_CHANNEL_NAME = 'result_values'  # 主模型输出通道的名称

USE_MIXUP = True  # 是否启用 Mixup 数据增强
MIXUP_ALPHA = 0.3   # Mixup 的 Beta 分布参数，建议在 0.2 到 0.5 之间
USE_SPECTRAL_LOSS = True # 是否启用频域损失
SPECTRAL_LOSS_BETA = 0.2 # 频域损失的权重

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 辅助模型训练时的参数 (必须与 AUX_PREDICTOR_WORKSPACE 路径下的模型训练参数严格一致) ---
# 这些参数用于在 load_and_preprocess_main_data 中正确加载辅助模型
AUX_MODEL_D_MODEL = 512
AUX_MODEL_NHEAD = 8
AUX_MODEL_NUM_ENCODER_LAYERS = 4
AUX_MODEL_DIM_FEEDFORWARD = AUX_MODEL_D_MODEL * 4
AUX_MODEL_DROPOUT = 0.2
AUX_SEQ_OUTPUT_DIM_FOR_AUX_MODEL = 5  # 辅助模型本身的输出维度
AUX_OUTPUT_CHANNEL_NAMES_FOR_AUX_MODEL = [  # 辅助模型本身的输出通道名
    'Rod Pressure', 'Quick Release Feedback', 'Accumulator Pressure', 'Inject Velocity', 'Setting Velocity Control'

]
# --- 主模型参数 (MainSequenceGenerator) ---
D_MODEL = 1024
NHEAD = 8
NUM_ENCODER_LAYERS = 4
DIM_FEEDFORWARD = D_MODEL * 4
DROPOUT = 0.2
# 训练超参数
EPOCHS = 200
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP_VALUE = 1.0
SCHEDULER_PATIENCE = 10
EARLY_STOP_PATIENCE = 50
BATCH_SIZE = 64


# ==============================================================================
#  主序列模型的评估与绘图函数
# ==============================================================================

def plot_main_analysis(history, eval_results, workspace_dir):
    """
    为主要序列模型生成分析图表。
    """
    print("\n--- 正在生成主序列模型分析图表 ---")
    os.makedirs(workspace_dir, exist_ok=True)

    # 1. 学习曲线
    plt.figure(figsize=(12, 5))
    plt.plot(history['epoch'], history['train_loss'], label='Training Loss', marker='o')
    plt.plot(history['epoch'], history['val_loss'], label='Validation Loss', marker='o')
    plt.title('Main Sequence Generator Learning Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    plt.savefig(os.path.join(workspace_dir, "main_learning_curve.png"))
    plt.close()

    # 2. 样本分析图表（随机选择几个验证集样本进行可视化）
    num_samples_to_plot = min(5, len(eval_results['true_seq_raw']))
    if num_samples_to_plot > 0:
        random_indices = random.sample(range(len(eval_results['true_seq_raw'])), num_samples_to_plot)
    else:
        random_indices = []

    for idx_to_plot in random_indices:
        true_len = eval_results['true_len'][idx_to_plot]

        true_seq_full = eval_results['true_seq_raw'][idx_to_plot]
        pred_seq_full = eval_results['pred_seq_raw'][idx_to_plot]

        plot_len = min(int(true_len), pred_seq_full.shape[0])

        true_seq_truncated = true_seq_full[:plot_len, :].flatten()
        pred_seq_truncated = pred_seq_full[:plot_len, :].flatten()

        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(3, 1, figure=fig, hspace=0.6)
        fig.suptitle(
            f'Main Model Analysis (Validation Sample {idx_to_plot}, True Length={int(true_len)}, Generated Length={pred_seq_full.shape[0]})',
            fontsize=16)

        # 子图1: 预测 vs 真实
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(true_seq_truncated, label=f'Actual {MAIN_OUTPUT_CHANNEL_NAME}', color='blue', linestyle='-')
        ax1.plot(pred_seq_truncated, label=f'Predicted {MAIN_OUTPUT_CHANNEL_NAME}', color='red', linestyle='--')
        ax1.set_title(f'{MAIN_OUTPUT_CHANNEL_NAME}: Prediction vs. Actual')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Value')
        ax1.legend()
        ax1.grid(True)

        # 子图2: 残差分析
        ax2 = fig.add_subplot(gs[1, 0])
        if len(true_seq_truncated) > 0 and len(pred_seq_truncated) > 0:
            residuals = true_seq_truncated - pred_seq_truncated
            ax2.plot(np.arange(len(residuals)), residuals, 'o-', label=f'Residuals {MAIN_OUTPUT_CHANNEL_NAME}',
                     color='green',
                     alpha=0.7)
        else:
            ax2.text(0.5, 0.5, 'No data for residuals', ha='center', va='center')
        ax2.axhline(0, color='black', linestyle='--')
        ax2.set_title(f'{MAIN_OUTPUT_CHANNEL_NAME}: Residual Analysis')
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Error')
        ax2.legend()
        ax2.grid(True)

        # 子图3: 频域分析 (PSD)
        ax3 = fig.add_subplot(gs[2, 0])
        if len(true_seq_truncated) > 1:
            try:
                nfft_val = min(256, len(true_seq_truncated))
                ax3.psd(true_seq_truncated, Fs=1, NFFT=nfft_val, scale_by_freq=True, color='blue', label='Actual PSD')
                ax3.psd(pred_seq_truncated, Fs=1, NFFT=nfft_val, scale_by_freq=True, color='red', label='Predicted PSD')
                ax3.legend()
            except Exception as e:
                ax3.text(0.5, 0.5, f'PSD analysis failed: {e}', ha='center', va='center')
        else:
            ax3.text(0.5, 0.5, 'Sequence too short for PSD analysis', ha='center', va='center')
        ax3.set_title(f'{MAIN_OUTPUT_CHANNEL_NAME}: Power Spectral Density (PSD)')

        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        plt.savefig(os.path.join(workspace_dir, f"main_sample_dashboard_{idx_to_plot}.png"))
        plt.close()

    print("--- 所有分析图表已成功保存! ---")


def evaluate_main_model(model, val_loader, scalers, history, workspace_dir, loaded_len_model, loaded_aux_model,
                        aux_output_channel_names_for_aux_model):
    """
    在验证集上对主序列模型进行完整评估。
    """
    print("\n--- [主序列模型评估] 开始在验证集上进行最终评估 ---")
    model.eval()
    loaded_len_model.eval()
    loaded_aux_model.eval()

    # 从 scalers 字典中获取所有需要的 scaler
    scaler_timed_main = scalers['timed_main']
    scaler_static_main = scalers['static_main']
    scaler_main_seq_target = scalers['main_seq_target']
    print("scaler_main_seq_target.mean_:", scalers['main_seq_target'].mean_)
    # scaler_len = scalers['len']  # 长度预测模型的 scaler
    # scaler_settings_flat_len_model = scalers['settings_flat_len_model']  # 长度预测模型的输入 scaler

    # 辅助模型相关的 scalers (可能是一个字典)
    scaler_timed_settings_aux = scalers['timed_settings_aux']
    scaler_static_settings_aux = scalers['static_settings_aux']
    scaler_aux_seq_targets = scalers['aux_seq_targets']  # 辅助模型输出 scaler (可能是字典)
    # AUX_OUTPUT_CHANNEL_NAMES = scalers['aux_output_channel_names'] # 从参数中获取
    all_pred_seq_raw, all_true_seq_raw, all_true_lengths = [], [], []


    maes, mses, norm_maes, norm_mses = [], [], [], []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(val_loader, desc="[主序列模型评估]")):
            x_timed_main_scaled_batch, x_static_main_scaled_batch, y_main_seq_scaled_batch, y_len_batch, x_flat_for_len_batch = [
                b.to(DEVICE) for b in batch
            ]

            for i in range(x_timed_main_scaled_batch.shape[0]):
                # 提取单个样本
                x_timed_main_scaled_single = x_timed_main_scaled_batch[i:i+1]
                x_static_main_scaled_single = x_static_main_scaled_batch[i:i+1]
                y_main_seq_scaled_single = y_main_seq_scaled_batch[i:i+1]
                true_length_original = int(y_len_batch[i].item())

                # A. 使用静态特征反归一化拿到当时用于融合的“预测长度” —— 与 dataloader 完全一致
                x_static_unscaled = scaler_static_main.inverse_transform(
                    x_static_main_scaled_single.detach().cpu().numpy()
                )
                predicted_length_by_len_model = int(np.round(x_static_unscaled[0, 2]))
                predicted_length_by_len_model = max(1, predicted_length_by_len_model)
                # --- 由于 main_dataloader 已经集成了辅助模型预测，这里不再需要重新运行辅助模型 ---
                main_pred_scaled_tensor = model.generate(
                    x_timed_main_scaled_single,  # 已经包含辅助模型预测并缩放
                    x_static_main_scaled_single,  # 已经包含长度预测并缩放
                    predicted_length_by_len_model
                )

                # *** 关键修复：添加 np.expm1 反变换 ***
                # 步骤 1: 反归一化，得到 log 空间的值
                pred_unscaled_log_space = scaler_main_seq_target.inverse_transform(
                    main_pred_scaled_tensor.squeeze(0).cpu().numpy()
                )
                true_unscaled_log_space = scaler_main_seq_target.inverse_transform(
                    y_main_seq_scaled_single.squeeze(0).cpu().numpy()
                )

                # 步骤 2: 应用 expm1，还原到原始物理尺度
                main_pred_unscaled = np.expm1(pred_unscaled_log_space)
                main_true_unscaled = np.expm1(true_unscaled_log_space)

                main_pred_unscaled = np.maximum(0, main_pred_unscaled)
                main_true_unscaled = np.maximum(0, main_true_unscaled)

                all_pred_seq_raw.append(main_pred_unscaled)
                all_true_seq_raw.append(main_true_unscaled)
                all_true_lengths.append(true_length_original)
                # # --- 2. 反归一化主模型预测结果和真实值 ---
                # main_pred_unscaled = scaler_main_seq_target.inverse_transform(
                #     main_pred_scaled_tensor.squeeze(0).cpu().numpy()
                # )
                # main_true_unscaled = scaler_main_seq_target.inverse_transform(
                #     y_main_seq_scaled_single.squeeze(0).cpu().numpy()
                # )
                #
                # # 确保结果非负
                # main_pred_unscaled = np.maximum(0, main_pred_unscaled)
                # main_true_unscaled = np.maximum(0, main_true_unscaled)
                #
                # all_pred_seq_raw.append(main_pred_unscaled)
                # all_true_seq_raw.append(main_true_unscaled)
                # all_true_lengths.append(true_length_original)

    # --- 计算评估指标 (针对主序列) ---
    for i in range(len(all_true_lengths)):
        true_len_original = all_true_lengths[i]
        generated_seq_len = all_pred_seq_raw[i].shape[0]

        effective_true_data_len = min(true_len_original, MAX_SEQ_LEN)
        comparison_len = min(effective_true_data_len, generated_seq_len)

        if comparison_len <= 0:
            print(f"警告: 样本 {i} 的有效比较长度为0或负数，跳过指标计算。")
            continue

        true_channel = all_true_seq_raw[i][:comparison_len, 0]  # 只有一个通道
        pred_channel = all_pred_seq_raw[i][:comparison_len, 0]

        # 检查真实通道数据是否全为常数，如果标准差接近于0，则避免计算归一化误差
        std_dev_true = np.std(true_channel)
        epsilon = 1e-6  # 防止除以零

        if std_dev_true < 1e-5:  # 如果标准差极小，认为数据几乎是常数
            # 报告绝对误差，但归一化误差设置为一个特殊值或 Infinity
            mae = mean_absolute_error(true_channel, pred_channel)
            mse = mean_squared_error(true_channel, pred_channel)
            norm_mae = np.inf  # 无穷大
            norm_mse = np.inf  # 无穷大
        else:
            mae = mean_absolute_error(true_channel, pred_channel)
            mse = mean_squared_error(true_channel, pred_channel)
            norm_mae = mae / (std_dev_true + epsilon)
            norm_mse = mse / (std_dev_true ** 2 + epsilon)

        maes.append(mae)
        mses.append(mse)
        norm_maes.append(norm_mae)
        norm_mses.append(norm_mse)

    overall_mae = np.mean(maes) if maes else -1.0
    overall_mse = np.mean(mses) if mses else -1.0

    # 对无穷大值进行处理，在计算平均时忽略
    finite_norm_maes = [x for x in norm_maes if np.isfinite(x)]
    finite_norm_mses = [x for x in norm_mses if np.isfinite(x)]

    overall_norm_mae = np.mean(finite_norm_maes) if finite_norm_maes else -1.0
    overall_norm_mse = np.mean(finite_norm_mses) if finite_norm_mses else -1.0

    print("\n--- 主序列模型预测评估结果 ---")
    print(f"  总体平均绝对误差 (Overall MAE - {MAIN_OUTPUT_CHANNEL_NAME}): {overall_mae:.6f}")
    print(f"  总体均方误差 (Overall MSE - {MAIN_OUTPUT_CHANNEL_NAME}): {overall_mse:.6f}")
    print(
        f"  总体归一化平均绝对误差 (Overall Normalized MAE - {MAIN_OUTPUT_CHANNEL_NAME}): {overall_norm_mae:.6f} (不含极低方差样本)")
    print(
        f"  总体归一化均方误差 (Overall Normalized MSE - {MAIN_OUTPUT_CHANNEL_NAME}): {overall_norm_mse:.6f} (不含极低方差样本)")

    max_len_for_padding = MAX_SEQ_LEN
    if all_true_lengths:
        max_len_for_padding = max(MAX_SEQ_LEN, int(np.max(all_true_lengths)))

    padded_pred_seqs = np.array([
        np.pad(s, ((0, max_len_for_padding - s.shape[0]), (0, 0)), 'constant')
        for s in all_pred_seq_raw
    ])
    padded_true_seqs = np.array([
        np.pad(s, ((0, max_len_for_padding - s.shape[0]), (0, 0)), 'constant')
        for s in all_true_seq_raw
    ])

    eval_results_for_plot = {
        'true_len': np.array(all_true_lengths),
        'pred_len': np.array([s.shape[0] for s in all_pred_seq_raw]),
        'true_seq_raw': padded_true_seqs,
        'pred_seq_raw': padded_pred_seqs
    }

    plot_main_analysis(history, eval_results_for_plot, workspace_dir)

    results_path = os.path.join(workspace_dir, "main_evaluation_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("========== 主序列模型最终评估结果 ==========\n\n")
        f.write(f"总体平均绝对误差 (Overall MAE - {MAIN_OUTPUT_CHANNEL_NAME}): {overall_mae:.6f}\n")
        f.write(f"总体均方误差 (Overall MSE - {MAIN_OUTPUT_CHANNEL_NAME}): {overall_mse:.6f}\n")
        f.write(
            f"总体归一化平均绝对误差 (Overall Normalized MAE - {MAIN_OUTPUT_CHANNEL_NAME}): {overall_norm_mae:.6f} (不含极低方差样本)\n")
        f.write(
            f"总体归一化均方误差 (Overall Normalized MSE - {MAIN_OUTPUT_CHANNEL_NAME}): {overall_norm_mse:.6f} (不含极低方差样本)\n")
        f.write("\n========================================\n")
    print(f"--- 主序列评估结果已保存至: {results_path} ---")

# ==============================================================================
#  主序列模型的训练函数
# ==============================================================================

def train_main_sequence_model():
    """
    独立训练主序列模型的主函数。
    """
    print("\n" + "=" * 50)
    print(" TRAINING MAIN SEQUENCE GENERATOR ".center(50, '='))
    print("=" * 50 + "\n")

    WORKSPACE_DIR = BASE_WORKSPACE
    os.makedirs(WORKSPACE_DIR, exist_ok=True)

    # --- 加载和预处理数据 (集成前置模型预测作为特征) ---
    processed_data_tuple = load_and_preprocess_main_data(
        FILE_PATH, MAX_SEQ_LEN,
        LENGTH_PREDICTOR_WORKSPACE, AUX_PREDICTOR_WORKSPACE,
        DEVICE,
        AUX_MODEL_D_MODEL, AUX_MODEL_NHEAD, AUX_MODEL_NUM_ENCODER_LAYERS,
        AUX_MODEL_DIM_FEEDFORWARD, AUX_MODEL_DROPOUT,
        AUX_SEQ_OUTPUT_DIM_FOR_AUX_MODEL, AUX_OUTPUT_CHANNEL_NAMES_FOR_AUX_MODEL
    )
    if processed_data_tuple is None:
        print("主序列数据加载失败，程序终止。")
        # 返回 None 的数量需要匹配解包的数量，即 8 个
        return None, None, None, None, None, None, None, None

    X_timed_scaled, X_static_scaled, Y_main_seq_scaled, Y_seq_lengths, \
        scaler_timed_main, scaler_static_main, scaler_main_seq_target, \
        X_settings_flat_raw_for_len_model = processed_data_tuple

    # 保存主模型的 scalers
    scalers = {
        'timed_main': scaler_timed_main,
        'static_main': scaler_static_main,
        'main_seq_target': scaler_main_seq_target,
        # 还需要原始数据的长度和辅助模型的scalers，用于评估阶段的反归一化
        'len': joblib.load(os.path.join(LENGTH_PREDICTOR_WORKSPACE, 'scaler_len.gz')),
        'settings_flat_len_model': joblib.load(os.path.join(LENGTH_PREDICTOR_WORKSPACE, 'scaler_settings_flat.gz')),
        'timed_settings_aux': joblib.load(os.path.join(AUX_PREDICTOR_WORKSPACE, 'scaler_timed_settings_aux.gz')),
        'static_settings_aux': joblib.load(os.path.join(AUX_PREDICTOR_WORKSPACE, 'scaler_static_settings_aux.gz')),
        'aux_seq_targets': joblib.load(os.path.join(AUX_PREDICTOR_WORKSPACE, 'scaler_aux_seq_targets.gz')),
        'aux_output_channel_names': AUX_OUTPUT_CHANNEL_NAMES_FOR_AUX_MODEL  # 传递辅助模型输出通道名称
    }

    joblib.dump(scalers['timed_main'], os.path.join(WORKSPACE_DIR, 'scaler_timed_main.gz'))
    joblib.dump(scalers['static_main'], os.path.join(WORKSPACE_DIR, 'scaler_static_main.gz'))
    joblib.dump(scalers['main_seq_target'], os.path.join(WORKSPACE_DIR, 'scaler_main_seq_target.gz'))

    indices = np.arange(X_timed_scaled.shape[0])
    train_indices, val_indices = train_test_split(indices, test_size=0.1, random_state=42)  # 随机种子保持一致

    dataset = TensorDataset(
        torch.from_numpy(X_timed_scaled).float(),
        torch.from_numpy(X_static_scaled).float(),
        torch.from_numpy(Y_main_seq_scaled).float(),
        torch.from_numpy(Y_seq_lengths).float(),
        torch.from_numpy(X_settings_flat_raw_for_len_model).float()  # 原始扁平输入，用于在评估时加载长度模型
    )
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=BATCH_SIZE)

    # --- 实例化 MainSequenceGenerator 模型 ---
    # 计算实际的输入维度
    MAIN_TIMED_INPUT_DIM = X_timed_scaled.shape[2]  # 2 (速度, 位置) + 5 (辅助模型输出) = 7
    MAIN_STATIC_INPUT_DIM = X_static_scaled.shape[1]  # 2 (油温, 储能器压力) + 1 (长度预测) = 3

    model = MainSequenceGenerator(
        timed_input_dim=MAIN_TIMED_INPUT_DIM,
        static_input_dim=MAIN_STATIC_INPUT_DIM,
        max_seq_len=MAX_SEQ_LEN,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT
    ).to(DEVICE)

    print(
        f"--- Main Sequence Generator 总参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} ---")

    if USE_SPECTRAL_LOSS:
        loss_fn = SpectralLoss(alpha=1.0, beta=SPECTRAL_LOSS_BETA).to(DEVICE)
        print(f"--- 使用混合损失函数 (时域MSE + 频域STFT L1 Loss), Beta={SPECTRAL_LOSS_BETA} ---")
    else:
        # 如果不使用频域损失，则退回到普通的 MSE
        loss_fn = nn.MSELoss(reduction='none')
        print("--- 使用标准MSE损失函数 ---")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=SCHEDULER_PATIENCE,
                                                           verbose=True)

    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'lr': []}
    best_val_loss = float('inf')
    epochs_no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [训练中]")
        for x_timed_b, x_static_b, y_main_seq_b, y_len_b, _ in pbar:  # _ 接收 x_flat_for_len_model 但训练时不用
            x_timed_b, x_static_b, y_main_seq_b, y_len_b = [b.to(DEVICE) for b in
                                                            (x_timed_b, x_static_b, y_main_seq_b, y_len_b)]

            # 主模型直接接收预处理好的输入
            if USE_MIXUP and model.training:
                # 生成 mixup 比例
                lam = np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA)
                # 生成乱序索引
                rand_index = torch.randperm(x_timed_b.size(0)).to(DEVICE)

                # 混合输入
                mixed_x_timed = lam * x_timed_b + (1 - lam) * x_timed_b[rand_index, :]
                mixed_x_static = lam * x_static_b + (1 - lam) * x_static_b[rand_index, :]

                # 混合目标
                y_a, y_b = y_main_seq_b, y_main_seq_b[rand_index, :]
                len_a, len_b = y_len_b, y_len_b[rand_index]

                # 预测混合输入
                pred_seq = model(mixed_x_timed, mixed_x_static)

                # 计算混合目标的损失
                mask_a = (torch.arange(MAX_SEQ_LEN, device=DEVICE)[None, :] < len_a).unsqueeze(-1).expand_as(pred_seq)
                mask_b = (torch.arange(MAX_SEQ_LEN, device=DEVICE)[None, :] < len_b).unsqueeze(-1).expand_as(pred_seq)

                if USE_SPECTRAL_LOSS:
                    loss_a = loss_fn(pred_seq, y_a, mask_a)
                    loss_b = loss_fn(pred_seq, y_b, mask_b)
                else:  # 标准 MSE
                    loss_a = (nn.MSELoss(reduction='none')(pred_seq, y_a) * mask_a).sum() / mask_a.sum().clamp(min=1)
                    loss_b = (nn.MSELoss(reduction='none')(pred_seq, y_b) * mask_b).sum() / mask_b.sum().clamp(min=1)

                loss = lam * loss_a + (1 - lam) * loss_b

            else:  # 不使用 Mixup
                pred_seq = model(x_timed_b, x_static_b)
                mask = (torch.arange(MAX_SEQ_LEN, device=DEVICE)[None, :] < y_len_b).unsqueeze(-1).expand_as(pred_seq)

                if USE_SPECTRAL_LOSS:
                    loss = loss_fn(pred_seq, y_main_seq_b, mask)
                else:  # 标准 MSE
                    unreduced_loss = loss_fn(pred_seq, y_main_seq_b)
                    masked_loss = torch.where(mask, unreduced_loss, torch.tensor(0.0, device=DEVICE))
                    loss = masked_loss.sum() / mask.sum().clamp(min=1)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_VALUE)
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x_timed_b, x_static_b, y_main_seq_b, y_len_b, _ in val_loader:  # _ 接收 x_flat_for_len_model 但验证时不用
                x_timed_b, x_static_b, y_main_seq_b, y_len_b = [b.to(DEVICE) for b in
                                                                (x_timed_b, x_static_b, y_main_seq_b, y_len_b)]

                pred_seq = model(x_timed_b, x_static_b)

                mask = (torch.arange(MAX_SEQ_LEN, device=DEVICE)[None, :] < y_len_b).unsqueeze(-1).expand_as(pred_seq)
                unreduced_loss = nn.MSELoss(reduction='none')(pred_seq, y_main_seq_b)
                masked_loss = torch.where(mask, unreduced_loss, torch.tensor(0.0, device=DEVICE))
                loss = masked_loss.sum() / mask.sum().clamp(min=1)
                val_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        current_lr = optimizer.param_groups[0]['lr']

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['lr'].append(current_lr)

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, LR: {current_lr:.1e}")

        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(WORKSPACE_DIR, 'main_sequence_generator.pth'))
            print(f"  -> Best main sequence model saved with val_loss: {best_val_loss:.6f}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= EARLY_STOP_PATIENCE:
            print(f"--- Early stopping triggered after {EARLY_STOP_PATIENCE} epochs with no improvement. ---")
            break

    print("\n--- 主序列生成模型训练完成 ---")

    # 在函数末尾加载并返回已训练的长度预测模型和辅助序列预测模型
    # 这样在 evaluate_main_model 中可以直接使用它们进行评估
    # 加载长度预测模型
    len_model_path = os.path.join(LENGTH_PREDICTOR_WORKSPACE, 'length_predictor.pth')
    scaler_settings_flat_path = os.path.join(LENGTH_PREDICTOR_WORKSPACE, 'scaler_settings_flat.gz')
    scaler_settings_flat_len_model_loaded = joblib.load(scaler_settings_flat_path)
    len_model_input_dim = scaler_settings_flat_len_model_loaded.n_features_in_
    loaded_len_model_for_eval = LengthPredictor(input_dim=len_model_input_dim).to(DEVICE)
    loaded_len_model_for_eval.load_state_dict(torch.load(len_model_path, map_location=DEVICE))
    loaded_len_model_for_eval.eval()

    # 加载辅助序列预测模型
    aux_model_path = os.path.join(AUX_PREDICTOR_WORKSPACE, 'aux_sequence_generator.pth')
    scaler_static_settings_aux_path = os.path.join(AUX_PREDICTOR_WORKSPACE, 'scaler_static_settings_aux.gz')
    scaler_static_settings_aux_loaded = joblib.load(scaler_static_settings_aux_path)
    AUX_MODEL_STATIC_INPUT_DIM_EVAL = scaler_static_settings_aux_loaded.n_features_in_ + 1
    scaler_timed_settings_aux_path = os.path.join(AUX_PREDICTOR_WORKSPACE, 'scaler_timed_settings_aux.gz')
    scaler_timed_settings_aux_loaded = joblib.load(scaler_timed_settings_aux_path)

    loaded_aux_model_for_eval = MLPHeadGenerator(
        timed_input_dim=scaler_timed_settings_aux_loaded.n_features_in_,
        static_input_dim=AUX_MODEL_STATIC_INPUT_DIM_EVAL,
        seq_output_dim=AUX_SEQ_OUTPUT_DIM_FOR_AUX_MODEL,
        channel_names=AUX_OUTPUT_CHANNEL_NAMES_FOR_AUX_MODEL,
        max_seq_len=MAX_SEQ_LEN,
        d_model=AUX_MODEL_D_MODEL,
        nhead=AUX_MODEL_NHEAD,
        num_encoder_layers=AUX_MODEL_NUM_ENCODER_LAYERS,
        dim_feedforward=AUX_MODEL_DIM_FEEDFORWARD,
        dropout=AUX_MODEL_DROPOUT
    ).to(DEVICE)
    loaded_aux_model_for_eval.load_state_dict(torch.load(aux_model_path, map_location=DEVICE))
    loaded_aux_model_for_eval.eval()

    return model, val_loader, scalers, history, loaded_len_model_for_eval, loaded_aux_model_for_eval


if __name__ == '__main__':
    print(f"--- 使用设备: {DEVICE} ---")
    print(f"--- 主序列模型所有产物将保存至: {BASE_WORKSPACE} ---")

    # 训练主模型
    trained_model, val_loader, trained_scalers, train_history, \
        loaded_len_model_for_eval, loaded_aux_model_for_eval = train_main_sequence_model()

    if trained_model and val_loader:
        model_path = os.path.join(BASE_WORKSPACE, 'main_sequence_generator.pth')

        # 重新加载模型进行评估，确保使用训练时的参数
        MAIN_TIMED_INPUT_DIM_EVAL = 2 + AUX_SEQ_OUTPUT_DIM_FOR_AUX_MODEL  # 2 (速度, 位置) + 5 (辅助模型输出) = 7
        MAIN_STATIC_INPUT_DIM_EVAL = 2 + 1  # 2 (油温, 储能器压力) + 1 (长度预测) = 3

        loaded_main_model_for_eval = MainSequenceGenerator(
            timed_input_dim=MAIN_TIMED_INPUT_DIM_EVAL,
            static_input_dim=MAIN_STATIC_INPUT_DIM_EVAL,
            max_seq_len=MAX_SEQ_LEN,
            d_model=D_MODEL, nhead=NHEAD, num_encoder_layers=NUM_ENCODER_LAYERS,
            dim_feedforward=D_MODEL * 4,  # *** 修复: dim_feedforward 应基于 D_MODEL ***
            dropout=DROPOUT
        ).to(DEVICE)

        loaded_main_model_for_eval.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"\n已加载用于评估的最佳主序列模型: {model_path}")

        evaluate_main_model(
            loaded_main_model_for_eval,
            val_loader,
            trained_scalers,
            train_history,
            BASE_WORKSPACE,
            loaded_len_model_for_eval,  # 传入已加载的长度模型
            loaded_aux_model_for_eval,  # 传入已加载的辅助模型
            AUX_OUTPUT_CHANNEL_NAMES_FOR_AUX_MODEL  # 传入辅助模型输出通道名称给评估函数
        )
    else:
        print("主序列模型训练失败或未返回所需对象，无法进行评估。")

    print(f"\n主序列模型训练与评估全部完成！所有产物保存在: {BASE_WORKSPACE}")