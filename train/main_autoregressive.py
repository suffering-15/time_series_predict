# 文件: train_autoregressive.py

import os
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

# 从新位置导入模型
from utils.dataloader import load_and_preprocess_data
# [核心改动] 导入新的自回归模型
from models.mamba_autoregressive import AutoregressiveValvePredictor

def plot_advanced_analysis(history, final_results, workspace_dir):
    """
    绘制所有高级分析图表: 学习曲线, 预测对比, 残差分析, 频域分析
    """
    print("\n--- 正在生成所有高级分析图表 ---")
    # --- 1. 绘制学习曲线 (损失 vs. Epoch) ---
    plt.figure(figsize=(12, 5))
    plt.plot(history['epoch'], history['train_loss'], label='Training Loss', marker='o')
    plt.plot(history['epoch'], history['val_loss'], label='Validation Loss', marker='o')
    plt.title('Learning Curve: Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(workspace_dir, "analysis_learning_curve.png"))
    plt.close()

    # --- 2. 准备单个样本用于后续分析 ---
    idx = 0
    true_len = final_results['true_len'][idx]
    pred_len = final_results['pred_len'][idx]
    true_seq = final_results['true_seq_raw'][idx, :true_len]
    pred_seq_truncated = final_results['pred_seq_raw'][idx, :pred_len]

    # --- 3. 创建一个大的画布，包含3个子图 ---
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 1, figure=fig, hspace=0.4)  # 增加垂直间距
    fig.suptitle('Advanced Model Analysis (Sample 0)', fontsize=16)

    # a) 预测 vs. 真实对比图
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(true_seq.flatten(), label=f'Actual (len={true_len})', color='blue', linestyle='-')
    ax1.plot(pred_seq_truncated.flatten(), label=f'Predicted (len={pred_len})', color='red', linestyle='--')
    ax1.set_title('Prediction vs. Actual (Truncated)')
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('Valve Opening')
    ax1.legend()
    ax1.grid(True)

    # 为了计算残差和FFT，我们需要等长的序列
    compare_len = min(true_len, pred_len)

    # [BUG修复点 1] 使用 .flatten() 确保输入为1D数组
    true_prefix = final_results['true_seq_raw'][idx, :compare_len].flatten()
    pred_prefix = final_results['pred_seq_raw'][idx, :compare_len].flatten()

    # b) 残差图
    residuals = true_prefix - pred_prefix
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(residuals, 'o-', label='Residuals (Actual - Predicted)', color='green', alpha=0.7)
    ax2.axhline(0, color='black', linestyle='--')
    ax2.set_title('Residual Analysis (on common prefix)')
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Residual Error')
    ax2.legend()
    ax2.grid(True)

    # c) 频域分析 - 功率谱密度
    ax3 = fig.add_subplot(gs[2, 0])
    if compare_len > 1:
        fs = 1 / 0.00025  # 采样率 (1 / 0.25ms)

        # [BUG修复点 2] 使用 ax3.psd() 并删除 plt.clf()
        try:
            # 直接在子图ax3上绘制PSD，它会自动处理绘图
            ax3.psd(true_prefix, Fs=fs, NFFT=compare_len, scale_by_freq=True, color='blue', label='Actual PSD')
            ax3.psd(pred_prefix, Fs=fs, NFFT=compare_len, scale_by_freq=True, color='red', label='Predicted PSD')
            ax3.legend()  # 为这个子图单独生成图例
        except Exception as e:
            # 增加一个更健壮的错误捕获
            ax3.text(0.5, 0.5, f'PSD analysis failed: {e}', ha='center', va='center')

    else:
        ax3.text(0.5, 0.5, 'Sequence too short for PSD analysis', ha='center', va='center')

    ax3.set_title('Frequency Analysis: Power Spectral Density (PSD)')

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(workspace_dir, "analysis_sample_dashboard.png"))
    plt.close()
    print("--- 所有分析图表已成功保存! ---")


def evaluate_and_plot(model, history, loader, scalers, device, workspace_dir):
    """
    使用自回归生成的方式，在验证集上进行最终评估和绘图。
    """
    print("\n--- [自回归] 开始在验证集上进行最终评估 ---")
    model.eval()
    scaler_len = scalers['len']
    scaler_target_seq = scalers['target_seq']

    all_pred_len, all_true_len = [], []
    all_pred_seq_raw, all_true_seq_raw = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="[自回归评估]"):
            x_settings, y_seq_s, y_len_original = [b.to(device) for b in batch]

            # 模型的generate方法一次处理一个样本，所以我们需要在batch内部循环
            for i in range(x_settings.shape[0]):
                single_x_settings = x_settings[i:i + 1]  # 保持 (1, dim) 的形状

                # 调用模型的generate方法
                pred_len_s, pred_seq_s = model.generate(single_x_settings, device)

                # --- Post-processing ---
                pred_len_unscaled = scaler_len.inverse_transform(pred_len_s.cpu().numpy())
                predicted_length = int(np.round(pred_len_unscaled[0, 0]))

                pred_seq_unscaled = scaler_target_seq.inverse_transform(pred_seq_s.squeeze(0).cpu().numpy())

                true_length = int(y_len_original[i].item())
                true_seq_unscaled = scaler_target_seq.inverse_transform(y_seq_s[i].cpu().numpy())

                # --- 收集结果 ---
                all_pred_len.append(predicted_length)
                all_true_len.append(true_length)
                # 存储完整的、未裁剪的序列，用于后续绘图和分析
                all_pred_seq_raw.append(pred_seq_unscaled)
                all_true_seq_raw.append(true_seq_unscaled)

    # --- 聚合所有结果 ---
    final_pred_len = np.array(all_pred_len).clip(0, model.max_seq_len)
    final_true_len = np.array(all_true_len)
    # 使用 np.stack 将列表中的多个 (max_len, 1) 数组堆叠成 (N, max_len, 1)
    final_pred_seq_raw = np.stack(all_pred_seq_raw, axis=0)
    final_true_seq_raw = np.stack(all_true_seq_raw, axis=0)

    # --- 计算指标 (与之前完全相同) ---
    len_mae = mean_absolute_error(final_true_len, final_pred_len)
    len_mse = mean_squared_error(final_true_len, final_pred_len)
    len_r2 = r2_score(final_true_len, final_pred_len)
    print("\n--- 任务1: 序列长度预测评估 ---")
    print(f"  平均绝对误差 (MAE): {len_mae:.2f}")
    print(f"  均方误差 (MSE): {len_mse:.2f}")
    print(f"  R方 (R-squared): {len_r2:.4f}")

    seq_maes, seq_mses = [], []
    for i in range(len(final_true_len)):
        compare_len = min(final_true_len[i], final_pred_len[i])
        if compare_len > 0:
            true_prefix = final_true_seq_raw[i, :compare_len]
            pred_prefix = final_pred_seq_raw[i, :compare_len]
            seq_maes.append(mean_absolute_error(true_prefix, pred_prefix))
            seq_mses.append(mean_squared_error(true_prefix, pred_prefix))

    avg_seq_mae = np.mean(seq_maes) if seq_maes else -1.0
    avg_seq_mse = np.mean(seq_mses) if seq_mses else -1.0
    print("\n--- 任务2: 控制序列预测评估 (基于共同前缀) ---")
    print(f"  平均绝对误差 (MAE): {avg_seq_mae:.6f}")
    print(f"  均方误差 (MSE): {avg_seq_mse:.6f}")

    # --- 准备绘图数据并调用绘图函数 ---
    final_results = {
        'true_len': final_true_len,
        'pred_len': final_pred_len,
        'true_seq_raw': final_true_seq_raw,
        'pred_seq_raw': final_pred_seq_raw
    }
    plot_advanced_analysis(history, final_results, workspace_dir)

    # ... (保存 result.txt 的代码与之前相同) ...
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
    WORKSPACE_DIR = f'./workspace/autoregressive/{TIMESTAMP}'
    FILE_PATH = '../dataset/data.xlsx'
    os.makedirs(WORKSPACE_DIR, exist_ok=True)
    print(f"--- [自回归模式] 所有输出将保存至: {WORKSPACE_DIR} ---")

    # ... (超参数设置与之前类似) ...
    MAX_SEQ_LEN = 300
    SETTINGS_DIM = 21
    SEQ_OUTPUT_DIM = 1
    D_MODEL = 256
    NUM_MAMBA_LAYERS = 4
    BATCH_SIZE = 8
    EPOCHS = 150
    LEARNING_RATE = 1e-3
    LOSS_WEIGHT_LEN = 2.0
    LOSS_WEIGHT_SEQ = 1.0
    LOSS_WEIGHT_DERIVATIVE = 5.0
    GRAD_CLIP_VALUE = 1.0
    DROPOUT = 0.1
    WEIGHT_DECAY = 1e-4

    # 加载数据, 注意我们不再需要 X_seq_input
    processed_data = load_and_preprocess_data(FILE_PATH, MAX_SEQ_LEN)
    if processed_data is None: return
    X_settings, _, Y_seq_target, Y_len_target = processed_data

    # ... (数据归一化部分类似，但我们不再需要 scaler_input_seq) ...
    scaler_settings = StandardScaler().fit(X_settings)
    scaler_len = StandardScaler().fit(Y_len_target)
    scaler_target_seq = StandardScaler().fit(Y_seq_target.reshape(-1, SEQ_OUTPUT_DIM))
    scalers = {
        'settings': scaler_settings, 'len': scaler_len, 'target_seq': scaler_target_seq
    }
    # ... (数据集划分和创建 DataLoader, 注意不再传入 X_seq_input_scaled) ...
    for name, scaler in scalers.items():
        joblib.dump(scaler, os.path.join(WORKSPACE_DIR, f'scaler_{name}.gz'))
    X_settings_scaled = scalers['settings'].transform(X_settings)
    Y_seq_target_scaled = scalers['target_seq'].transform(Y_seq_target.reshape(-1, SEQ_OUTPUT_DIM)).reshape(Y_seq_target.shape)

    # 划分数据集
    indices = np.arange(X_settings.shape[0])
    train_indices, val_indices = train_test_split(indices, test_size=0.1, random_state=1)

    def create_dataset(idx):
        return TensorDataset(
            torch.from_numpy(X_settings_scaled[idx]),
            torch.from_numpy(Y_seq_target_scaled[idx]),
            torch.from_numpy(Y_len_target[idx])
        )

    train_loader = DataLoader(create_dataset(train_indices), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(create_dataset(val_indices), batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- 使用设备: {device} ---")
    # [核心改动] 初始化新的自回归模型
    model = AutoregressiveValvePredictor(
        settings_dim=SETTINGS_DIM,
        seq_output_dim=SEQ_OUTPUT_DIM,
        max_seq_len=MAX_SEQ_LEN,
        d_model=D_MODEL,
        num_layers=NUM_MAMBA_LAYERS,
        dropout=DROPOUT
    ).to(device)

    # ... (优化器和损失函数定义) ...
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.7, patience=5, verbose=True)
    loss_fn_len = nn.MSELoss()
    loss_fn_seq = nn.MSELoss(reduction='none')

    history = {'epoch': [], 'train_loss': [], 'val_loss': []}
    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [训练中]"):
            # [BUG修复点 2] 将解包变量从5个改为3个
            x_settings, y_seq_s, y_len_original = [b.to(device) for b in batch]

            # [BUG修复点 3] 手动计算 y_len_s
            y_len_s = torch.from_numpy(scaler_len.transform(y_len_original.cpu().numpy())).to(device)

            # 创建 Teacher Forcing 的输入
            y_true_shifted = torch.cat([torch.zeros_like(y_seq_s[:, :1, :]), y_seq_s[:, :-1, :]], dim=1)

            pred_len_s, pred_seq_s = model(x_settings, y_true_shifted)

            # --- 损失计算 ---
            loss_len = loss_fn_len(pred_len_s, y_len_s)

            mask = torch.arange(MAX_SEQ_LEN, device=device)[None, :] < y_len_original
            mask = mask.unsqueeze(-1)

            unreduced_seq_loss = loss_fn_seq(pred_seq_s, y_seq_s)
            masked_seq_loss = torch.where(mask, unreduced_seq_loss, torch.tensor(0.0, device=device))
            loss_seq = masked_seq_loss.sum() / mask.sum() if mask.sum() > 0 else torch.tensor(0.0, device=device)

            loss_derivative = torch.tensor(0.0, device=device)
            if MAX_SEQ_LEN > 1:
                pred_seq_diff = pred_seq_s[:, 1:] - pred_seq_s[:, :-1]
                y_seq_diff = y_seq_s[:, 1:] - y_seq_s[:, :-1]
                mask_diff = mask[:, 1:, :]
                unreduced_diff_loss = loss_fn_seq(pred_seq_diff, y_seq_diff)
                masked_diff_loss = torch.where(mask_diff, unreduced_diff_loss, torch.tensor(0.0, device=device))
                loss_derivative = masked_diff_loss.sum() / mask_diff.sum() if mask_diff.sum() > 0 else torch.tensor(0.0,
                                                                                                                    device=device)

            loss = LOSS_WEIGHT_LEN * loss_len + LOSS_WEIGHT_SEQ * loss_seq + LOSS_WEIGHT_DERIVATIVE * loss_derivative

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_VALUE)
            optimizer.step()
            total_train_loss += loss.item()

        # --- 验证循环 ---
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                # [BUG修复点 2] 将解包变量从5个改为3个
                x_settings, y_seq_s, y_len_original = [b.to(device) for b in batch]

                # [BUG修复点 3] 手动计算 y_len_s
                y_len_s = torch.from_numpy(scaler_len.transform(y_len_original.cpu().numpy())).to(device)
                y_true_shifted = torch.cat([torch.zeros_like(y_seq_s[:, :1, :]), y_seq_s[:, :-1, :]], dim=1)
                pred_len_s, pred_seq_s = model(x_settings, y_true_shifted)

                loss_len = loss_fn_len(pred_len_s, y_len_s)
                mask = torch.arange(MAX_SEQ_LEN, device=device)[None, :] < y_len_original
                mask = mask.unsqueeze(-1)
                unreduced_seq_loss = loss_fn_seq(pred_seq_s, y_seq_s)
                masked_seq_loss = torch.where(mask, unreduced_seq_loss, torch.tensor(0.0, device=device))

                loss_seq = masked_seq_loss.sum() / mask.sum() if mask.sum() > 0 else torch.tensor(0.0, device=device)

                if MAX_SEQ_LEN > 1:
                    pred_seq_diff = pred_seq_s[:, 1:] - pred_seq_s[:, :-1]
                    y_seq_diff = y_seq_s[:, 1:] - y_seq_s[:, :-1]
                    mask_diff = mask[:, 1:, :]
                    unreduced_diff_loss = loss_fn_seq(pred_seq_diff, y_seq_diff)
                    masked_diff_loss = torch.where(mask_diff, unreduced_diff_loss, torch.tensor(0.0, device=device))
                    loss_derivative = masked_diff_loss.sum() / mask_diff.sum() if mask_diff.sum() > 0 else torch.tensor(
                        0.0, device=device)
                else:
                    loss_derivative = torch.tensor(0.0, device=device)

                loss = LOSS_WEIGHT_LEN * loss_len + \
                       LOSS_WEIGHT_SEQ * loss_seq + \
                       LOSS_WEIGHT_DERIVATIVE * loss_derivative  # <--- 添加导数损失
                total_val_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader) if len(val_loader) > 0 else 0
        current_lr = optimizer.param_groups[0]['lr']
        tqdm.write(
            f"Epoch {epoch + 1:03d} | Avg Train Loss: {avg_train_loss:.6f} | Avg Val Loss: {avg_val_loss:.6f} | Current LR: {current_lr:.6f}")

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        scheduler.step(avg_val_loss)

    # --- 7. 保存模型 ---
    model_path = os.path.join(WORKSPACE_DIR, "valve_predictor_mamba.pth")
    print(f"\n--- 训练完成，正在保存模型至: {model_path} ---")
    torch.save(model.state_dict(), model_path)

    # --- 8. 调用最终评估和可视化 ---
    evaluate_and_plot(model, history, val_loader, scalers, device, WORKSPACE_DIR)


if __name__ == '__main__':
    main()