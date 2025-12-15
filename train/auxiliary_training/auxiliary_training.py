# 文件: train_auxiliary_seq.py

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
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


from utils import SpectralLoss
# 导入新的辅助数据加载器和辅助模型
from utils.dataloader_auxiliary_seq import load_and_preprocess_auxiliary_data
from models import MLPHeadGenerator
from models import LengthPredictor  # 导入长度预测模型

# 全局设置
TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
BASE_WORKSPACE = f'./workspace/auxiliary_predictor/{TIMESTAMP}'
FILE_PATH = './dataset/com.xlsx'
# *** 新增：Mixup 和 Spectral Loss 参数 ***
USE_MIXUP = True  # 是否启用 Mixup 数据增强
MIXUP_ALPHA = 0.3   # Mixup 的 Beta 分布参数
USE_SPECTRAL_LOSS = True # 是否启用频域损失
SPECTRAL_LOSS_BETA = 0.1 # 频域损失的权重
# 长度预测模型的工作区路径
# *** 请根据您实际的长度预测模型训练产物路径进行修改！***
LENGTH_PREDICTOR_WORKSPACE = './workspace/length_predictor/20251008_213634'
# ******************************************************

MAX_SEQ_LEN = 384
AUX_SEQ_OUTPUT_DIM = 5
AUX_OUTPUT_CHANNEL_NAMES = [ # *** 修改：新增 'Setting Velocity Control' ***
    'Rod Pressure', 'Quick Release Feedback', 'Accumulator Pressure', 'Inject Velocity', 'Setting Velocity Control'
]


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 模型参数 (可根据实际情况调整)
# --- *** 关键修改：为新的 MLPHeadGenerator 模型设置合理参数 *** ---
# 这是一个更稳定、更合理的起点
D_MODEL = 512
NHEAD = 8  # 保证每个头的维度 d_k = 256/8 = 32，这是一个合理的值
NUM_ENCODER_LAYERS = 4 # Encoder 是核心，可以适当加深
DIM_FEEDFORWARD = D_MODEL * 4 # 1024
DROPOUT = 0.2

# 训练超参数
EPOCHS = 300 # 可以适当增加训练轮次
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-3
GRAD_CLIP_VALUE = 1.0
SCHEDULER_PATIENCE = 10
EARLY_STOP_PATIENCE = 30
BATCH_SIZE = 128
# ==============================================================================
#  辅助序列模型的评估与绘图函数
# ==============================================================================

def plot_auxiliary_analysis(history, eval_results, workspace_dir):
    """
    为辅助序列模型生成高级分析图表。
    """
    print("\n--- 正在生成辅助序列模型分析图表 ---")
    os.makedirs(workspace_dir, exist_ok=True)

    # 1. 学习曲线
    plt.figure(figsize=(12, 5))
    plt.plot(history['epoch'], history['train_loss'], label='Training Loss', marker='o')
    plt.plot(history['epoch'], history['val_loss'], label='Validation Loss', marker='o')
    plt.title('Auxiliary Sequence Generator Learning Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    plt.savefig(os.path.join(workspace_dir, "aux_learning_curve.png"))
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

        # 裁剪到真实长度进行绘图和残差分析
        # 注意：这里 pred_seq_full 已经是 model.generate 输出的长度
        # 绘图时按照原始的 true_len 和 model.generate 的实际输出长度来裁剪
        # 这样确保 plotted_true_seq_truncated 和 plotted_pred_seq_truncated 长度一致
        plot_len = min(int(true_len), pred_seq_full.shape[0])

        true_seq_truncated = true_seq_full[:plot_len, :]
        pred_seq_truncated = pred_seq_full[:plot_len, :]

        fig = plt.figure(figsize=(18, 4 * AUX_SEQ_OUTPUT_DIM))
        gs = GridSpec(AUX_SEQ_OUTPUT_DIM * 3, 1, figure=fig, hspace=0.6)
        fig.suptitle(
            f'Auxiliary Model Analysis (Validation Sample {idx_to_plot}, True Length={int(true_len)}, Generated Length={pred_seq_full.shape[0]})',
            fontsize=16)

        for i in range(AUX_SEQ_OUTPUT_DIM):
            channel_name = AUX_OUTPUT_CHANNEL_NAMES[i]

            true_channel = true_seq_truncated[:, i].flatten()
            pred_channel = pred_seq_truncated[:, i].flatten()

            # 子图1: 预测 vs 真实
            ax1 = fig.add_subplot(gs[i * 3, 0])
            ax1.plot(true_channel, label=f'Actual {channel_name}', color='blue', linestyle='-')
            ax1.plot(pred_channel, label=f'Predicted {channel_name}', color='red', linestyle='--')
            ax1.set_title(f'{channel_name}: Prediction vs. Actual')
            ax1.set_xlabel('Time Step')
            ax1.set_ylabel('Value')
            ax1.legend()
            ax1.grid(True)

            # 子图2: 残差分析
            ax2 = fig.add_subplot(gs[i * 3 + 1, 0])
            if len(true_channel) > 0 and len(pred_channel) > 0:
                residuals = true_channel - pred_channel
                ax2.plot(np.arange(len(residuals)), residuals, 'o-', label=f'Residuals {channel_name}', color='green',
                         alpha=0.7)
            else:
                ax2.text(0.5, 0.5, 'No data for residuals', ha='center', va='center')
            ax2.axhline(0, color='black', linestyle='--')
            ax2.set_title(f'{channel_name}: Residual Analysis')
            ax2.set_xlabel('Time Step')
            ax2.set_ylabel('Error')
            ax2.legend()
            ax2.grid(True)

            # 子图3: 频域分析 (PSD)
            ax3 = fig.add_subplot(gs[i * 3 + 2, 0])
            if len(true_channel) > 1:
                try:
                    nfft_val = min(256, len(true_channel))
                    ax3.psd(true_channel, Fs=1, NFFT=nfft_val, scale_by_freq=True, color='blue', label='Actual PSD')
                    ax3.psd(pred_channel, Fs=1, NFFT=nfft_val, scale_by_freq=True, color='red', label='Predicted PSD')
                    ax3.legend()
                except Exception as e:
                    ax3.text(0.5, 0.5, f'PSD analysis failed: {e}', ha='center', va='center')
            else:
                ax3.text(0.5, 0.5, 'Sequence too short for PSD analysis', ha='center', va='center')
            ax3.set_title(f'{channel_name}: Power Spectral Density (PSD)')

        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        plt.savefig(os.path.join(workspace_dir, f"aux_sample_dashboard_{idx_to_plot}.png"))
        plt.close()

    print("--- 所有分析图表已成功保存! ---")


def evaluate_auxiliary_model(model, val_loader, scalers, history, workspace_dir, len_model, len_scalers):
    """
    在验证集上对辅助序列模型进行完整评估。
    """
    print("\n--- [辅助序列模型评估] 开始在验证集上进行最终评估 ---")
    model.eval()
    len_model.eval()

    scaler_aux_seq_targets = scalers['aux_seq_targets']
    scaler_len = len_scalers['len']
    scaler_settings_flat = len_scalers['settings_flat']

    all_pred_seq_raw, all_true_seq_raw = [], []
    all_true_lengths = []  # 存储原始真实长度

    channel_maes = {name: [] for name in AUX_OUTPUT_CHANNEL_NAMES}
    channel_mses = {name: [] for name in AUX_OUTPUT_CHANNEL_NAMES}
    channel_norm_maes = {name: [] for name in AUX_OUTPUT_CHANNEL_NAMES}
    channel_norm_mses = {name: [] for name in AUX_OUTPUT_CHANNEL_NAMES}

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(val_loader, desc="[辅助序列模型评估]")):
            x_timed_b_scaled, x_static_b_scaled, y_aux_seq_b_scaled, y_len_b, x_flat_b_for_len_model = [b.to(DEVICE) for
                                                                                                        b in batch]

            for i in range(x_timed_b_scaled.shape[0]):
                x_timed_single = x_timed_b_scaled[i:i + 1]  # Shape (1, MAX_SEQ_LEN, 2)
                x_static_single = x_static_b_scaled[i:i + 1]  # Shape (1, 2)
                y_aux_seq_single = y_aux_seq_b_scaled[i:i + 1]  # Shape (1, MAX_SEQ_LEN, 5)
                true_length_original = int(y_len_b[i].item())  # 原始真实长度

                # --- 阶段一: 预测长度 (使用长度模型) ---
                pred_len_scaled_by_len_model = len_model(x_flat_b_for_len_model[i:i + 1])
                pred_len_unscaled = scaler_len.inverse_transform(pred_len_scaled_by_len_model.cpu().numpy())
                predicted_length_by_len_model = int(np.round(pred_len_unscaled[0, 0]))

                # --- 阶段二: 准备辅助模型的静态输入 ---
                predicted_length_for_aux_input_scaled = \
                scaler_len.transform(np.array([[predicted_length_by_len_model]]))[0, 0]
                x_static_for_aux_model = torch.cat([x_static_single,
                                                    torch.tensor([[predicted_length_for_aux_input_scaled]],
                                                                 dtype=torch.float32).to(DEVICE)], dim=1)

                # --- 阶段三: 生成辅助序列 ---
                pred_seq_s_scaled = model.generate(
                    x_timed_single,
                    x_static_for_aux_model,
                    predicted_length_by_len_model  # 使用长度预测模型的输出长度
                )

                # 反归一化得到原始尺度序列
                pred_seq_unscaled = scaler_aux_seq_targets.inverse_transform(pred_seq_s_scaled.squeeze(0).cpu().numpy())
                true_seq_unscaled = scaler_aux_seq_targets.inverse_transform(y_aux_seq_single.squeeze(0).cpu().numpy())

                all_pred_seq_raw.append(pred_seq_unscaled)
                all_true_seq_raw.append(true_seq_unscaled)
                all_true_lengths.append(true_length_original)  # 存储原始真实长度

    # --- 计算评估指标 ---
    for i in range(len(all_true_lengths)):
        true_len_original = all_true_lengths[i]

        # 获取模型实际生成的序列长度
        generated_seq_len = all_pred_seq_raw[i].shape[0]

        # 真实数据从dataloader出来时已经填充到 MAX_SEQ_LEN。
        # 因此，用于比较的真实数据长度不能超过 MAX_SEQ_LEN。
        # 实际用于评估的真实序列长度是原始真实长度与 MAX_SEQ_LEN 的最小值。
        effective_true_data_len = min(true_len_original, MAX_SEQ_LEN)

        # 确定用于计算指标的公共长度：取真实有效长度与模型生成长度中的最小值
        comparison_len = min(effective_true_data_len, generated_seq_len)

        # 确保 comparison_len 大于 0，否则跳过该样本的指标计算
        if comparison_len <= 0:
            print(f"警告: 样本 {i} 的有效比较长度为0或负数，跳过指标计算。")
            continue

        for c in range(AUX_SEQ_OUTPUT_DIM):
            channel_name = AUX_OUTPUT_CHANNEL_NAMES[c]

            # 使用公共长度进行裁剪，确保两者长度一致
            true_channel = all_true_seq_raw[i][:comparison_len, c]
            pred_channel = all_pred_seq_raw[i][:comparison_len, c]

            mae = mean_absolute_error(true_channel, pred_channel)
            mse = mean_squared_error(true_channel, pred_channel)

            channel_maes[channel_name].append(mae)
            channel_mses[channel_name].append(mse)

            # *** 归一化指标计算 ***
            std_dev_true = np.std(true_channel)
            mean_true = np.mean(true_channel)
            epsilon = 1e-6  # 防止除以零

            # Normalized MAE (MAE / StdDev) - 类似变异系数
            # 这种归一化方式更适合波动性数据，如果数据接近常数，std_dev会很小
            norm_mae = mae / (std_dev_true + epsilon)
            channel_norm_maes[channel_name].append(norm_mae)

            # Normalized MSE (MSE / Variance)
            norm_mse = mse / (std_dev_true ** 2 + epsilon)
            channel_norm_mses[channel_name].append(norm_mse)

    # 计算所有样本的平均指标
    avg_channel_maes = {name: np.mean(maes) if maes else -1.0 for name, maes in channel_maes.items()}
    avg_channel_mses = {name: np.mean(mses) if mses else -1.0 for name, mses in channel_mses.items()}
    avg_channel_norm_maes = {name: np.mean(maes) if maes else -1.0 for name, maes in channel_norm_maes.items()}
    avg_channel_norm_mses = {name: np.mean(mses) if mses else -1.0 for name, mses in channel_norm_mses.items()}

    overall_mae = np.mean(list(avg_channel_maes.values())) if avg_channel_maes else -1.0
    overall_mse = np.mean(list(avg_channel_mses.values())) if avg_channel_mses else -1.0
    overall_norm_mae = np.mean(list(avg_channel_norm_maes.values())) if avg_channel_norm_maes else -1.0
    overall_norm_mse = np.mean(list(avg_channel_norm_mses.values())) if avg_channel_norm_mses else -1.0

    print("\n--- 辅助序列模型预测评估结果 ---")
    print(f"  总体平均绝对误差 (Overall MAE): {overall_mae:.6f}")
    print(f"  总体均方误差 (Overall MSE): {overall_mse:.6f}")
    print(f"  总体归一化平均绝对误差 (Overall Normalized MAE): {overall_norm_mae:.6f}")
    print(f"  总体归一化均方误差 (Overall Normalized MSE): {overall_norm_mse:.6f}")
    for name in AUX_OUTPUT_CHANNEL_NAMES:
        print(
            f"    {name} - MAE: {avg_channel_maes[name]:.6f}, MSE: {avg_channel_mses[name]:.6f}, Norm. MAE: {avg_channel_norm_maes[name]:.6f}, Norm. MSE: {avg_channel_norm_mses[name]:.6f}")

    # --- 修复 ValueError: index can't contain negative values ---
    max_len_for_padding = MAX_SEQ_LEN
    if all_true_lengths:
        # 确保 max_len_for_padding 能够容纳最长真实序列（虽然生成时会截断到 MAX_SEQ_LEN）
        # 但在plot_auxiliary_analysis函数中，true_seq_full会根据这个max_len_for_padding来pad
        # 所以这里取 MAX_SEQ_LEN 和所有原始 true_length 的最大值
        max_len_for_padding = max(MAX_SEQ_LEN, int(np.max(all_true_lengths)))

    # 注意：all_pred_seq_raw 和 all_true_seq_raw 里的每个序列长度都已经限定在 MAX_SEQ_LEN 范围内
    # all_pred_seq_raw[i].shape[0] <= MAX_SEQ_LEN
    # all_true_seq_raw[i].shape[0] == MAX_SEQ_LEN
    # 所以这里的 pad 长度不会是负数
    padded_pred_seqs = np.array([
        np.pad(s, ((0, max_len_for_padding - s.shape[0]), (0, 0)), 'constant')
        for s in all_pred_seq_raw
    ])
    padded_true_seqs = np.array([
        np.pad(s, ((0, max_len_for_padding - s.shape[0]), (0, 0)), 'constant')
        for s in all_true_seq_raw
    ])

    eval_results_for_plot = {
        'true_len': np.array(all_true_lengths),  # 原始真实长度
        'pred_len': np.array([s.shape[0] for s in all_pred_seq_raw]),  # 模型实际生成长度
        'true_seq_raw': padded_true_seqs,
        'pred_seq_raw': padded_pred_seqs
    }

    plot_auxiliary_analysis(history, eval_results_for_plot, workspace_dir)

    results_path = os.path.join(workspace_dir, "aux_evaluation_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("========== 辅助序列模型最终评估结果 ==========\n\n")
        f.write(f"总体平均绝对误差 (Overall MAE): {overall_mae:.6f}\n")
        f.write(f"总体均方误差 (Overall MSE): {overall_mse:.6f}\n")
        f.write(f"总体归一化平均绝对误差 (Overall Normalized MAE): {overall_norm_mae:.6f}\n")
        f.write(f"总体归一化均方误差 (Overall Normalized MSE): {overall_norm_mse:.6f}\n\n")
        for name in AUX_OUTPUT_CHANNEL_NAMES:
            f.write(
                f"{name} - MAE: {avg_channel_maes[name]:.6f}, MSE: {avg_channel_mses[name]:.6f}, Norm. MAE: {avg_channel_norm_maes[name]:.6f}, Norm. MSE: {avg_channel_norm_mses[name]:.6f}\n")
        f.write("\n========================================\n")
    print(f"--- 辅助序列评估结果已保存至: {results_path} ---")


# ==============================================================================
#  辅助序列模型的训练函数
# ==============================================================================


def train_auxiliary_sequence_model_only():
    """
    独立训练辅助序列模型的主函数。
    """
    print("\n" + "=" * 50)
    print(" TRAINING AUXILIARY SEQUENCE GENERATOR ".center(50, '='))
    print("=" * 50 + "\n")

    WORKSPACE_DIR = BASE_WORKSPACE
    os.makedirs(WORKSPACE_DIR, exist_ok=True)

    # --- 加载长度预测模型和其scalers ---
    len_model_path = os.path.join(LENGTH_PREDICTOR_WORKSPACE, 'length_predictor.pth')
    scaler_settings_flat_path = os.path.join(LENGTH_PREDICTOR_WORKSPACE, 'scaler_settings_flat.gz')
    scaler_len_path = os.path.join(LENGTH_PREDICTOR_WORKSPACE, 'scaler_len.gz')

    try:
        scaler_settings_flat_len_model = joblib.load(scaler_settings_flat_path)
        scaler_len_model = joblib.load(scaler_len_path)

        len_model_input_dim = scaler_settings_flat_len_model.n_features_in_
        loaded_len_model = LengthPredictor(input_dim=len_model_input_dim).to(DEVICE)
        loaded_len_model.load_state_dict(torch.load(len_model_path, map_location=DEVICE))
        loaded_len_model.eval()

        print(f"--- 成功加载长度预测模型: {len_model_path} ---")
    except Exception as e:
        print(f"错误: 无法加载长度预测模型或其scalers: {e}")
        print("请检查 LENGTH_PREDICTOR_WORKSPACE 路径是否正确，以及文件是否存在。")
        return None, None, None, None, None, None, None

    # --- 加载和预处理辅助模型所需的数据 ---
    processed_data_tuple = load_and_preprocess_auxiliary_data(FILE_PATH, max_seq_len=MAX_SEQ_LEN)
    if processed_data_tuple is None:
        print("数据加载失败，程序终止。")
        return None, None, None, None, None, None, None

    # *** 修复：解包语句更新为接收 8 个值 ***
    X_timed_scaled, X_static_scaled, Y_aux_seq_scaled, Y_seq_lengths, \
        scaler_timed_settings, scaler_static_settings, scaler_aux_seq_targets, \
        X_settings_flat_raw_np = processed_data_tuple

    scalers = {
        'timed_settings': scaler_timed_settings,
        'static_settings_aux': scaler_static_settings,
        'aux_seq_targets': scaler_aux_seq_targets,
        'len': scaler_len_model,
        'settings_flat': scaler_settings_flat_len_model
    }

    # 保存 scalers
    joblib.dump(scalers['timed_settings'], os.path.join(WORKSPACE_DIR, 'scaler_timed_settings_aux.gz'))
    joblib.dump(scalers['static_settings_aux'], os.path.join(WORKSPACE_DIR, 'scaler_static_settings_aux.gz'))
    joblib.dump(scalers['aux_seq_targets'], os.path.join(WORKSPACE_DIR, 'scaler_aux_seq_targets.gz'))

    indices = np.arange(X_timed_scaled.shape[0])
    train_indices, val_indices = train_test_split(indices, test_size=0.5, random_state=1)

    # 长度预测模型的输入需要先进行归一化
    X_settings_flat_scaled_for_len_model = scaler_settings_flat_len_model.transform(X_settings_flat_raw_np)

    dataset = TensorDataset(
        torch.from_numpy(X_timed_scaled).float(),
        torch.from_numpy(X_static_scaled).float(),
        torch.from_numpy(Y_aux_seq_scaled).float(), # 真实标签仍然需要，用于计算损失
        torch.from_numpy(Y_seq_lengths).float(),
        torch.from_numpy(X_settings_flat_scaled_for_len_model).float()
    )
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True,drop_last=True)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=BATCH_SIZE)


    # AuxiliarySequenceGenerator 的 static_input_dim 现在是 3
    # (油温, 储能器压力, 预测长度)
    AUX_MODEL_STATIC_INPUT_DIM = X_static_scaled.shape[1] + 1  # 2 + 1 = 3
    model = MLPHeadGenerator(
        timed_input_dim=X_timed_scaled.shape[2],
        static_input_dim=X_static_scaled.shape[1] + 1, # 静态输入维度 + 预测长度
        seq_output_dim=AUX_SEQ_OUTPUT_DIM,
        channel_names=AUX_OUTPUT_CHANNEL_NAMES,
        max_seq_len=MAX_SEQ_LEN,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT
    ).to(DEVICE)

    print(
        f"--- Split Decoder Generator 总参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} ---")

    if USE_SPECTRAL_LOSS:
        # 辅助模型有5个通道，频域损失会更重要，可以给一个稍高的beta
        loss_fn = SpectralLoss(alpha=1.0, beta=SPECTRAL_LOSS_BETA).to(DEVICE)
        print(f"--- 使用混合损失函数 (时域MSE + 频域STFT L1 Loss), Beta={SPECTRAL_LOSS_BETA} ---")
    else:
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
        for x_timed_b, x_static_b, y_aux_seq_b, y_len_b, x_flat_b_for_len_model in pbar:
            x_timed_b, x_static_b, y_aux_seq_b, y_len_b, x_flat_b_for_len_model = [b.to(DEVICE) for b in (
                x_timed_b, x_static_b, y_aux_seq_b, y_len_b, x_flat_b_for_len_model)]

            with torch.no_grad():
                pred_len_scaled_by_len_model = loaded_len_model(x_flat_b_for_len_model)
                pred_len_unscaled = scaler_len_model.inverse_transform(pred_len_scaled_by_len_model.cpu().numpy())
                predicted_length_for_aux_input_scaled = scaler_len_model.transform(np.array(pred_len_unscaled).reshape(-1, 1))
                predicted_length_for_aux_input_scaled = torch.from_numpy(predicted_length_for_aux_input_scaled).float().to(DEVICE)

            x_static_for_aux_model = torch.cat([x_static_b, predicted_length_for_aux_input_scaled], dim=1)
            if USE_MIXUP and model.training:
                lam = np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA)
                rand_index = torch.randperm(x_timed_b.size(0)).to(DEVICE)

                mixed_x_timed = lam * x_timed_b + (1 - lam) * x_timed_b[rand_index, :]
                mixed_x_static_for_aux = lam * x_static_for_aux_model + (1 - lam) * x_static_for_aux_model[rand_index,
                                                                                    :]

                y_a, y_b = y_aux_seq_b, y_aux_seq_b[rand_index, :]
                len_a, len_b = y_len_b, y_len_b[rand_index]

                pred_seq = model(mixed_x_timed, mixed_x_static_for_aux)

                mask_a = (torch.arange(MAX_SEQ_LEN, device=DEVICE)[None, :] < len_a).unsqueeze(-1).expand_as(pred_seq)
                mask_b = (torch.arange(MAX_SEQ_LEN, device=DEVICE)[None, :] < len_b).unsqueeze(-1).expand_as(pred_seq)

                if USE_SPECTRAL_LOSS:
                    loss_a = loss_fn(pred_seq, y_a, mask_a)
                    loss_b = loss_fn(pred_seq, y_b, mask_b)
                else:
                    loss_a = (nn.MSELoss(reduction='none')(pred_seq, y_a) * mask_a).sum() / mask_a.sum().clamp(min=1)
                    loss_b = (nn.MSELoss(reduction='none')(pred_seq, y_b) * mask_b).sum() / mask_b.sum().clamp(min=1)

                loss = lam * loss_a + (1 - lam) * loss_b

            else:  # 不使用 Mixup
                pred_seq = model(x_timed_b, x_static_for_aux_model)
                mask = (torch.arange(MAX_SEQ_LEN, device=DEVICE)[None, :] < y_len_b).unsqueeze(-1).expand_as(pred_seq)

                if USE_SPECTRAL_LOSS:
                    loss = loss_fn(pred_seq, y_aux_seq_b, mask)
                else:
                    unreduced_loss = loss_fn(pred_seq, y_aux_seq_b)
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
            for x_timed_b, x_static_b, y_aux_seq_b, y_len_b, x_flat_b_for_len_model in val_loader:
                x_timed_b, x_static_b, y_aux_seq_b, y_len_b, x_flat_b_for_len_model = [b.to(DEVICE) for b in (
                x_timed_b, x_static_b, y_aux_seq_b, y_len_b, x_flat_b_for_len_model)]

                pred_len_scaled_by_len_model = loaded_len_model(x_flat_b_for_len_model)
                pred_len_unscaled = scaler_len_model.inverse_transform(pred_len_scaled_by_len_model.cpu().numpy())
                predicted_length_for_aux_input_scaled = scaler_len_model.transform(
                    np.array(pred_len_unscaled).reshape(-1, 1))
                predicted_length_for_aux_input_scaled = torch.from_numpy(
                    predicted_length_for_aux_input_scaled).float().to(DEVICE)

                x_static_for_aux_model = torch.cat([x_static_b, predicted_length_for_aux_input_scaled], dim=1)


                pred_seq = model(x_timed_b, x_static_for_aux_model)

                mask = (torch.arange(MAX_SEQ_LEN, device=DEVICE)[None, :] < y_len_b).unsqueeze(-1).expand_as(pred_seq)
                unreduced_loss = nn.MSELoss(reduction='none')(pred_seq, y_aux_seq_b)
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
            torch.save(model.state_dict(), os.path.join(WORKSPACE_DIR, 'aux_sequence_generator.pth'))
            print(f"  -> Best auxiliary sequence model saved with val_loss: {best_val_loss:.6f}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= EARLY_STOP_PATIENCE:
            print(f"--- Early stopping triggered after {EARLY_STOP_PATIENCE} epochs with no improvement. ---")
            break

    print("\n--- 辅助序列生成模型训练完成 ---")
    return model, val_loader, scalers, history, loaded_len_model, scaler_len_model, scaler_settings_flat_len_model


if __name__ == '__main__':
    print(f"--- 使用设备: {DEVICE} ---")
    print(f"--- 辅助序列模型所有产物将保存至: {BASE_WORKSPACE} ---")

    trained_model, val_loader, trained_scalers, train_history, \
        loaded_len_model, scaler_len_model, scaler_settings_flat_len_model = train_auxiliary_sequence_model_only()

    if trained_model and val_loader:
        model_path = os.path.join(BASE_WORKSPACE, 'aux_sequence_generator.pth')

        AUX_MODEL_STATIC_INPUT_DIM_EVAL = 2 + 1
        model = MLPHeadGenerator(
            timed_input_dim=2,
            static_input_dim=AUX_MODEL_STATIC_INPUT_DIM_EVAL,  # 静态输入维度 + 预测长度
            seq_output_dim=AUX_SEQ_OUTPUT_DIM,
            channel_names=AUX_OUTPUT_CHANNEL_NAMES,
            max_seq_len=MAX_SEQ_LEN,
            d_model=D_MODEL,
            nhead=NHEAD,
            num_encoder_layers=NUM_ENCODER_LAYERS,
            dim_feedforward=DIM_FEEDFORWARD,
            dropout=DROPOUT
        ).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"\n已加载用于评估的最佳辅助序列模型: {model_path}")

        evaluate_auxiliary_model(
            model,
            val_loader,
            trained_scalers,
            train_history,
            BASE_WORKSPACE,
            loaded_len_model,
            {'len': scaler_len_model, 'settings_flat': scaler_settings_flat_len_model,
             'static_settings_aux': trained_scalers['static_settings_aux']}
        )
    else:
        print("辅助序列模型训练失败或未返回所需对象，无法进行评估。")

    print(f"\n辅助序列模型训练与评估全部完成！所有产物保存在: {BASE_WORKSPACE}")