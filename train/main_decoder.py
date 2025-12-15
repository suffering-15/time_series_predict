# 文件: main_improved.py
# 描述: 使用EnhancedDecoder模型并激活FFT Loss进行训练。

import os
import random

import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from tqdm import tqdm
from datetime import datetime
import numpy as np
from torch.optim.lr_scheduler import ReduceLROnPlateau

# 假设您的工具函数和数据加载器在以下位置
from utils import FFTLoss
from utils.dataloader import load_and_preprocess_data
# [核心改动] 导入新的增强型解码器模型
from models.decoder import EnhancedDecoder


# (plot_advanced_analysis 和 evaluate_and_plot 函数与您提供的版本完全相同，此处省略以保持简洁)
# 您可以将原文件中的这两个函数直接复制过来使用。
def plot_advanced_analysis(history, final_results, workspace_dir):
    print("\n--- 正在生成所有高级分析图表 ---")

    # 学习曲线
    plt.figure(figsize=(12, 5))
    plt.plot(history['epoch'], history['train_total_loss'], label='Training Total Loss', marker='o')
    plt.plot(history['epoch'], history['val_total_loss'], label='Validation Total Loss', marker='o')
    plt.title('Learning Curve: Total Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(workspace_dir, "analysis_learning_curve.png"))
    plt.close()

    # 各项损失曲线
    plt.figure(figsize=(15, 8))
    plt.subplot(2, 2, 1)
    plt.plot(history['epoch'], history['train_loss_len'], label='Train Length Loss')
    plt.plot(history['epoch'], history['val_loss_len'], label='Val Length Loss')
    plt.title('Length Loss')
    plt.yscale('log')  # 对数坐标
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.plot(history['epoch'], history['train_loss_seq'], label='Train Sequence Loss')
    plt.plot(history['epoch'], history['val_loss_seq'], label='Val Sequence Loss')
    plt.title('Sequence Loss')
    plt.yscale('log')  # 对数坐标
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 3)
    plt.plot(history['epoch'], history['train_loss_derivative'], label='Train Derivative Loss')
    plt.plot(history['epoch'], history['val_loss_derivative'], label='Val Derivative Loss')
    plt.title('Derivative Loss')
    plt.yscale('log')  # 对数坐标
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 4)
    plt.plot(history['epoch'], history['train_loss_fft'], label='Train FFT Loss')
    plt.plot(history['epoch'], history['val_loss_fft'], label='Val FFT Loss')
    plt.title('FFT Loss')
    plt.yscale('log')  # 对数坐标
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(workspace_dir, "analysis_individual_losses.png"))
    plt.close()

    # 样本分析图表（随机选择一个样本进行可视化）
    # 确保 final_results 中至少有一个样本
    if len(final_results['true_len']) > 0:
        idx_to_plot = random.randint(0, len(final_results['true_len']) - 1)

        true_len = final_results['true_len'][idx_to_plot]
        pred_len = final_results['pred_len'][idx_to_plot]

        # [核心改动] 仅绘制第一个输出通道 (主输出，即 result_values)
        true_seq = final_results['true_seq_raw'][idx_to_plot, :true_len, 0]  # 取第一个通道
        pred_seq_truncated = final_results['pred_seq_raw'][idx_to_plot, :pred_len, 0]  # 取第一个通道

        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(3, 1, figure=fig, hspace=0.4)
        fig.suptitle(f'Advanced Model Analysis (Sample {idx_to_plot}) - Generate Mode (Main Output)', fontsize=16)

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(true_seq.flatten(), label=f'Actual (len={true_len})', color='blue', linestyle='-')
        ax1.plot(pred_seq_truncated.flatten(), label=f'Predicted (len={pred_len})', color='red', linestyle='--')
        ax1.set_title('Prediction vs. Actual (Truncated)')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Valve Opening')
        ax1.legend()
        ax1.grid(True)

        compare_len = min(true_len, pred_len)
        true_prefix = final_results['true_seq_raw'][idx_to_plot, :compare_len, 0].flatten()
        pred_prefix = final_results['pred_seq_raw'][idx_to_plot, :compare_len, 0].flatten()
        residuals = true_prefix - pred_prefix

        ax2 = fig.add_subplot(gs[1, 0])
        if len(residuals) > 0:
            ax2.plot(np.arange(len(residuals)), residuals, 'o-', label='Residuals (Actual - Predicted)', color='green',
                     alpha=0.7)
        else:
            ax2.text(0.5, 0.5, 'No common prefix for residual analysis', ha='center', va='center')
        ax2.axhline(0, color='black', linestyle='--')
        ax2.set_title('Residual Analysis (on common prefix)')
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Residual Error')
        ax2.legend()
        ax2.grid(True)

        ax3 = fig.add_subplot(gs[2, 0])
        if compare_len > 1:
            fs = 1 / 0.00025  # 假设采样频率
            try:
                ax3.psd(true_prefix, Fs=fs, NFFT=compare_len, scale_by_freq=True, color='blue', label='Actual PSD')
                ax3.psd(pred_prefix, Fs=fs, NFFT=compare_len, scale_by_freq=True, color='red', label='Predicted PSD')
                ax3.legend()
            except Exception as e:
                ax3.text(0.5, 0.5, f'PSD analysis failed: {e}', ha='center', va='center')
        else:
            ax3.text(0.5, 0.5, 'Sequence too short for PSD analysis', ha='center', va='center')
        ax3.set_title('Frequency Analysis: Power Spectral Density (PSD)')
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(workspace_dir, "analysis_sample_dashboard.png"))
        plt.close()
    else:
        print("警告: 无可用样本进行高级分析图表绘制。")
    print("--- 所有分析图表已成功保存! ---")


def evaluate_and_plot(model, history, loader, scalers, device, workspace_dir):
    print("\n--- [自回归] 开始在验证集上进行最终评估 ---")
    model.eval()
    scaler_len = scalers['len']
    scaler_target_seq = scalers['target_seq']

    all_pred_len, all_true_len = [], []
    all_pred_seq_raw, all_true_seq_raw = [], []  # 存储反归一化的原始序列 (多通道)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="[自回归评估]")):
            # x_settings, x_seq_input, y_seq_s, y_len_original = [b.to(device) for b in batch]
            # [核心改动] 仅使用x_settings和y_seq_s (目标序列)
            x_settings, y_seq_s, y_len_original = [b.to(device) for b in
                                                   batch]  # x_seq_input is not used by model directly

            # 对每个样本单独进行自回归生成
            for i in range(x_settings.shape[0]):
                single_x_settings = x_settings[i:i + 1]  # 确保是 batch_size=1

                pred_len_s, pred_seq_s_scaled = model.generate(single_x_settings, device)

                # 反归一化长度
                pred_len_unscaled = scaler_len.inverse_transform(pred_len_s.cpu().numpy())
                predicted_length = int(np.round(pred_len_unscaled[0, 0]))

                # 反归一化预测序列 (pred_seq_s_scaled 已经是 [seq_len, num_output_channels] )
                pred_seq_unscaled = scaler_target_seq.inverse_transform(pred_seq_s_scaled.squeeze(0).cpu().numpy())

                # 真实序列的长度和反归一化 (y_seq_s 是 [batch_size, seq_len, num_output_channels] )
                true_length = int(y_len_original[i].item())
                true_seq_unscaled = scaler_target_seq.inverse_transform(y_seq_s[i].cpu().numpy())

                all_pred_len.append(predicted_length)
                all_true_len.append(true_length)
                all_pred_seq_raw.append(pred_seq_unscaled)
                all_true_seq_raw.append(true_seq_unscaled)

    final_pred_len = np.array(all_pred_len).clip(0, model.max_seq_len)
    final_true_len = np.array(all_true_len)

    # 确保序列数据转换为numpy数组，并处理长度不一致的问题
    # 找到最长的实际序列长度
    max_actual_len = max([len(seq) for seq in all_true_seq_raw])
    # 找到最长的预测序列长度
    max_predicted_len = max([len(seq) for seq in all_pred_seq_raw])

    # Pad序列到最大长度，以便堆叠成一个统一的numpy数组
    # [核心改动] 填充时要考虑多通道维度
    padded_true_seqs = np.array(
        [np.pad(seq, ((0, max_actual_len - len(seq)), (0, 0)), 'constant') for seq in all_true_seq_raw])
    padded_pred_seqs = np.array(
        [np.pad(seq, ((0, max_predicted_len - len(seq)), (0, 0)), 'constant') for seq in all_pred_seq_raw])

    final_pred_seq_raw = padded_pred_seqs
    final_true_seq_raw = padded_true_seqs

    # 评估长度预测
    len_mae = mean_absolute_error(final_true_len, final_pred_len)
    len_mse = mean_squared_error(final_true_len, final_pred_len)
    len_r2 = r2_score(final_true_len, final_pred_len)
    print("\n--- 任务1: 序列长度预测评估 ---")
    print(f"  平均绝对误差 (MAE): {len_mae:.2f}")
    print(f"  均方误差 (MSE): {len_mse:.2f}")
    print(f"  R方 (R-squared): {len_r2:.4f}")

    # 评估序列预测 (基于共同前缀) - 仅针对主输出通道 (result_values, 索引为0)
    seq_maes, seq_mses = [], []
    for i in range(len(final_true_len)):
        compare_len = min(final_true_len[i], final_pred_len[i])
        if compare_len > 0:
            # [核心改动] 仅取第一个通道进行评估
            true_prefix = final_true_seq_raw[i, :compare_len, 0]
            pred_prefix = final_pred_seq_raw[i, :compare_len, 0]
            if true_prefix.size > 0 and pred_prefix.size > 0:
                seq_maes.append(mean_absolute_error(true_prefix, pred_prefix))
                seq_mses.append(mean_squared_error(true_prefix, pred_prefix))

    avg_seq_mae = np.mean(seq_maes) if seq_maes else -1.0
    avg_seq_mse = np.mean(seq_mses) if seq_mses else -1.0
    print("\n--- 任务2: 控制序列预测评估 (基于共同前缀) ---")
    print(f"  平均绝对误差 (MAE): {avg_seq_mae:.6f}")
    print(f"  均方误差 (MSE): {avg_seq_mse:.6f}")

    final_results_for_plot = {
        'true_len': final_true_len,
        'pred_len': final_pred_len,
        'true_seq_raw': final_true_seq_raw,  # full multi-channel data
        'pred_seq_raw': final_pred_seq_raw  # full multi-channel data
    }
    plot_advanced_analysis(history, final_results_for_plot, workspace_dir)

    results_path = os.path.join(workspace_dir, "result.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("========== 模型评估结果 ==========\n\n")
        f.write("--- 任务1: 序列长度预测评估 ---\n")
        f.write(f"平均绝对误差 (MAE): {len_mae:.4f}\n")
        f.write(f"均方误差 (MSE): {len_mse:.4f}\n")
        f.write(f"R方 (R-squared): {len_r2:.4f}\n\n")
        f.write("--- 任务2: 控制序列预测评估 (基于共同前缀) ---\n")
        f.write(f"平均绝对误差 (MAE): {avg_seq_mae:.6f}\n")
        f.write(f"均方误差 (MSE): {avg_seq_mse:.6f}\n\n")
        f.write("===================================\n")


def main():
    # --- 1. 超参数和路径设置 ---
    TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
    WORKSPACE_DIR = f'./workspace/decoder/{TIMESTAMP}'
    FILE_PATH = '../dataset/data.xlsx'
    os.makedirs(WORKSPACE_DIR, exist_ok=True)
    print(f"--- [增强型解码器模式] 所有输出将保存至: {WORKSPACE_DIR} ---")

    # --- 2. 通用超参数 ---
    MAX_SEQ_LEN = 500 # 从300增加到500
    SETTINGS_DIM = 21 # 10 speed + 10 position + 1 oil temp
    SEQ_OUTPUT_DIM = 5 # [核心改动] result_values + 4辅助输出
    BATCH_SIZE = 16 # 从8增加到16，利用更多显存
    EPOCHS = 200 # 保持200
    LEARNING_RATE = 1e-4 # 保持不变
    WEIGHT_DECAY = 1e-2 # 保持L2正则化
    GRAD_CLIP_VALUE = 1.0

    # --- 3. Transformer专属超参数 ---
    D_MODEL = 1024 # 从512增加到768，大幅增加模型容量
    NHEAD = 8 # 保持不变，必须能被D_MODEL整除 (768/8=96)
    NUM_DECODER_LAYERS = 12 # 从8增加到12，大幅增加模型容量
    DIM_FEEDFORWARD = 4096 # 从2048增加到3072 (4 * D_MODEL)
    DROPOUT = 0.3 # 保持0.3，以应对模型容量增加带来的过拟合风险

    # --- 4. [核心改动] 损失权重，重新平衡，提高长度损失权重 ---
    LOSS_WEIGHT_LEN = 10.0 # 保持10
    LOSS_WEIGHT_SEQ = 15.0 # 保持15
    LOSS_WEIGHT_DERIVATIVE = 8.0 # 保持10
    LOSS_WEIGHT_FFT = 8.0 # 保持10

    EARLY_STOP_PATIENCE = 30 # 早停耐心值，从20增加到30

    # --- 5. 数据加载与预处理 ---
    # [核心改动] load_and_preprocess_data 现在返回 X_seq_input_channels 和 Y_seq_targets
    # 但 EnhancedDecoder 仍只接受 x_settings 作为 memory 的来源。
    # Y_seq_targets 将作为 model 的 y_true_shifted
    processed_data = load_and_preprocess_data(FILE_PATH, MAX_SEQ_LEN)
    if processed_data is None: return
    # [核心改动] 接收新的返回参数
    X_settings, X_seq_input_channels_unused, Y_seq_target, Y_len_target = processed_data

    scaler_settings = StandardScaler().fit(X_settings)
    scaler_len = StandardScaler().fit(Y_len_target)
    # [核心改动] scaler_target_seq 需要对多通道数据进行fit
    scaler_target_seq = StandardScaler().fit(Y_seq_target.reshape(-1, SEQ_OUTPUT_DIM))
    scalers = {
        'settings': scaler_settings, 'len': scaler_len, 'target_seq': scaler_target_seq
    }
    for name, scaler in scalers.items():
        joblib.dump(scaler, os.path.join(WORKSPACE_DIR, f'scaler_{name}.gz'))
    X_settings_scaled = scalers['settings'].transform(X_settings)

    # [核心改动] 转换多通道目标序列
    Y_seq_target_scaled = scalers['target_seq'].transform(Y_seq_target.reshape(-1, SEQ_OUTPUT_DIM)).reshape(
        Y_seq_target.shape[0], Y_seq_target.shape[1], SEQ_OUTPUT_DIM)

    indices = np.arange(X_settings.shape[0])
    train_indices, val_indices = train_test_split(indices, test_size=0.1, random_state=1)

    def create_dataset(idx):
        return TensorDataset(
            torch.from_numpy(X_settings_scaled[idx]).float(),
            # torch.from_numpy(X_seq_input_channels_unused[idx]).float(), # 此处不传入Encoder_input_seq，因为模型架构不支持
            torch.from_numpy(Y_seq_target_scaled[idx]).float(),
            torch.from_numpy(Y_len_target[idx]).float()
        )

    # [核心改动] val_loader 传入的参数数量减少，因为X_seq_input_channels_unused未被使用
    train_loader = DataLoader(create_dataset(train_indices), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(create_dataset(val_indices), batch_size=BATCH_SIZE)
    # --- 6. 模型初始化 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- 使用设备: {device} ---")

    model = EnhancedDecoder(
        settings_dim=SETTINGS_DIM,
        seq_output_dim=SEQ_OUTPUT_DIM,  # [核心改动] 传入新的输出维度
        max_seq_len=MAX_SEQ_LEN,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT
    ).to(device)

    print(f"--- 模型总参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} ---")

    # --- 7. 优化器和损失函数 ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=25, verbose=True)  # 增加patience

    loss_fn_len = nn.MSELoss()
    loss_fn_seq = nn.MSELoss(reduction='none')  # 保持reduction='none'以便mask
    fft_loss_fn = FFTLoss(loss_type='l2').to(device)

    # --- 8. 训练和验证循环 (增加早停) ---
    print(f"--- [增强型解码器 V5] 开始训练模型 ---")
    history = {
        'epoch': [],
        'train_total_loss': [], 'val_total_loss': [],
        'train_loss_len': [], 'val_loss_len': [],
        'train_loss_seq': [], 'val_loss_seq': [],
        'train_loss_derivative': [], 'val_loss_derivative': [],
        'train_loss_fft': [], 'val_loss_fft': []
    }

    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None  # 用于存储最佳模型的state_dict

    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0
        train_loss_len_epoch, train_loss_seq_epoch, train_loss_derivative_epoch, train_loss_fft_epoch = 0, 0, 0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [训练中]")
        for batch in pbar:
            # x_settings, x_seq_input, y_seq_s, y_len_original = [b.to(device) for b in batch]
            # [核心改动] 仅使用x_settings和y_seq_s
            x_settings, y_seq_s, y_len_original = [b.to(device) for b in batch]
            y_len_s = torch.from_numpy(scaler_len.transform(y_len_original.cpu().numpy())).to(device).float()

            # [核心改动] y_true_shifted 现在是多通道，zeros_like也要匹配多通道
            y_true_shifted = torch.cat([torch.zeros_like(y_seq_s[:, :1, :]), y_seq_s[:, :-1, :]], dim=1)

            pred_len_s, pred_seq_s = model(x_settings, y_true_shifted)  # pred_seq_s 和 y_seq_s 都是多通道

            loss_len = loss_fn_len(pred_len_s.squeeze(-1), y_len_s.squeeze(-1))

            # [核心改动] mask保持不变，因为它基于长度，但应用于多通道损失
            mask = torch.arange(MAX_SEQ_LEN, device=device)[None, :] < y_len_original
            mask = mask.unsqueeze(-1).expand_as(pred_seq_s)  # Expand mask to cover all output channels

            unreduced_seq_loss = loss_fn_seq(pred_seq_s, y_seq_s)
            masked_seq_loss = torch.where(mask, unreduced_seq_loss, torch.tensor(0.0, device=device))
            loss_seq = masked_seq_loss.sum() / mask.sum().clamp(min=1)

            loss_derivative = torch.tensor(0.0, device=device)
            if MAX_SEQ_LEN > 1:
                # [核心改动] 导数计算也要在多通道上进行
                pred_seq_diff = pred_seq_s[:, 1:] - pred_seq_s[:, :-1]
                y_seq_diff = y_seq_s[:, 1:] - y_seq_s[:, :-1]
                mask_diff = mask[:, 1:, :]  # mask_diff 也要是多通道的
                unreduced_diff_loss = loss_fn_seq(pred_seq_diff, y_seq_diff)
                masked_diff_loss = torch.where(mask_diff, unreduced_diff_loss, torch.tensor(0.0, device=device))
                loss_derivative = masked_diff_loss.sum() / mask_diff.sum().clamp(min=1)

            # [核心改动] FFT损失也需要处理多通道 (FFTLoss应该能处理多通道)
            loss_fft = fft_loss_fn(pred_seq_s, y_seq_s, mask)  # mask 已经是多通道的了

            loss = (LOSS_WEIGHT_LEN * loss_len +
                    LOSS_WEIGHT_SEQ * loss_seq +
                    LOSS_WEIGHT_DERIVATIVE * loss_derivative +
                    LOSS_WEIGHT_FFT * loss_fft)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_VALUE)
            optimizer.step()

            total_train_loss += loss.item()
            train_loss_len_epoch += loss_len.item()
            train_loss_seq_epoch += loss_seq.item()
            train_loss_derivative_epoch += loss_derivative.item()
            train_loss_fft_epoch += loss_fft.item()

            pbar.set_postfix(total_loss=loss.item(), L_len=loss_len.item(), L_seq=loss_seq.item(),
                             L_deriv=loss_derivative.item(), L_fft=loss_fft.item())

        model.eval()
        total_val_loss = 0
        val_loss_len_epoch, val_loss_seq_epoch, val_loss_derivative_epoch, val_loss_fft_epoch = 0, 0, 0, 0

        with torch.no_grad():
            for batch in val_loader:
                # x_settings, x_seq_input, y_seq_s, y_len_original = [b.to(device) for b in batch]
                # [核心改动] 仅使用x_settings和y_seq_s
                x_settings, y_seq_s, y_len_original = [b.to(device) for b in batch]
                y_len_s = torch.from_numpy(scaler_len.transform(y_len_original.cpu().numpy())).to(device).float()
                y_true_shifted = torch.cat([torch.zeros_like(y_seq_s[:, :1, :]), y_seq_s[:, :-1, :]], dim=1)

                pred_len_s, pred_seq_s = model(x_settings, y_true_shifted)

                loss_len = loss_fn_len(pred_len_s.squeeze(-1), y_len_s.squeeze(-1))
                mask = torch.arange(MAX_SEQ_LEN, device=device)[None, :] < y_len_original
                mask = mask.unsqueeze(-1).expand_as(pred_seq_s)  # Expand mask

                unreduced_seq_loss = loss_fn_seq(pred_seq_s, y_seq_s)
                masked_seq_loss = torch.where(mask, unreduced_seq_loss, torch.tensor(0.0, device=device))
                loss_seq = masked_seq_loss.sum() / mask.sum().clamp(min=1)

                loss_derivative = torch.tensor(0.0, device=device)
                if MAX_SEQ_LEN > 1:
                    pred_seq_diff = pred_seq_s[:, 1:] - pred_seq_s[:, :-1]
                    y_seq_diff = y_seq_s[:, 1:] - y_seq_s[:, :-1]
                    mask_diff = mask[:, 1:, :]
                    unreduced_diff_loss = loss_fn_seq(pred_seq_diff, y_seq_diff)
                    masked_diff_loss = torch.where(mask_diff, unreduced_diff_loss, torch.tensor(0.0, device=device))
                    loss_derivative = masked_diff_loss.sum() / mask_diff.sum().clamp(min=1)

                loss_fft = fft_loss_fn(pred_seq_s, y_seq_s, mask)

                loss = (LOSS_WEIGHT_LEN * loss_len +
                        LOSS_WEIGHT_SEQ * loss_seq +
                        LOSS_WEIGHT_DERIVATIVE * loss_derivative +
                        LOSS_WEIGHT_FFT * loss_fft)
                total_val_loss += loss.item()
                val_loss_len_epoch += loss_len.item()
                val_loss_seq_epoch += loss_seq.item()
                val_loss_derivative_epoch += loss_derivative.item()
                val_loss_fft_epoch += loss_fft.item()

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader) if len(val_loader) > 0 else 0
        current_lr = optimizer.param_groups[0]['lr']

        # 记录各项损失的平均值
        history['epoch'].append(epoch + 1)
        history['train_total_loss'].append(avg_train_loss)
        history['val_total_loss'].append(avg_val_loss)
        history['train_loss_len'].append(train_loss_len_epoch / len(train_loader))
        history['val_loss_len'].append(val_loss_len_epoch / len(val_loader))
        history['train_loss_seq'].append(train_loss_seq_epoch / len(train_loader))
        history['val_loss_seq'].append(val_loss_seq_epoch / len(val_loader))
        history['train_loss_derivative'].append(train_loss_derivative_epoch / len(train_loader))
        history['val_loss_derivative'].append(val_loss_derivative_epoch / len(val_loader))
        history['train_loss_fft'].append(train_loss_fft_epoch / len(train_loader))
        history['val_loss_fft'].append(val_loss_fft_epoch / len(val_loader))

        tqdm.write(
            f"Epoch {epoch + 1:03d} | Avg Train Loss: {avg_train_loss:.6f} | Avg Val Loss: {avg_val_loss:.6f} | Current LR: {current_lr:.6f}"
            f" (L_len: {history['train_loss_len'][-1]:.4f}/{history['val_loss_len'][-1]:.4f}"
            f" L_seq: {history['train_loss_seq'][-1]:.4f}/{history['val_loss_seq'][-1]:.4f}"
            f" L_deriv: {history['train_loss_derivative'][-1]:.4f}/{history['val_loss_derivative'][-1]:.4f}"
            f" L_fft: {history['train_loss_fft'][-1]:.4f}/{history['val_loss_fft'][-1]:.4f})"
        )

        scheduler.step(avg_val_loss)

        # --- 早停逻辑 (优化模型保存) ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_model_state = model.state_dict()  # 仅保存状态字典到内存，不写入磁盘
            print(f"--- 验证损失降低，更新最佳模型状态 @Epoch {epoch + 1}, Loss: {best_val_loss:.6f} ---")
        else:
            epochs_no_improve += 1
            if epochs_no_improve == EARLY_STOP_PATIENCE:
                print(f"--- 验证损失连续 {EARLY_STOP_PATIENCE} 轮没有改善，停止训练。 ---")
                break

    # --- 9. 训练完成，保存最佳模型 ---
    model_path = os.path.join(WORKSPACE_DIR, "best_model.pth")
    if best_model_state is not None:
        torch.save(best_model_state, model_path)
        print(f"\n--- 最佳模型已保存至: {model_path} ---")
        # 重新加载最佳模型进行最终评估 (如果训练不是因为 early_stop 而结束，best_model_state可能不是最好的，但通常会是)
        model.load_state_dict(best_model_state)
        print("--- 已加载最佳模型进行最终评估 ---")
    else:
        # 如果从未有过改进 (这应该很少发生)，则保存最终模型的state
        torch.save(model.state_dict(), os.path.join(WORKSPACE_DIR, "final_model.pth"))
        print(f"\n--- 未找到最佳模型，保存最终模型至: {os.path.join(WORKSPACE_DIR, 'final_model.pth')} ---")

    # --- 10. 调用最终评估和可视化 ---
    evaluate_and_plot(model, history, val_loader, scalers, device, WORKSPACE_DIR)


if __name__ == '__main__':
    main()