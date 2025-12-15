import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from tqdm import tqdm
from datetime import datetime
import numpy as np
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR

# 从新位置导入模型
from utils import load_and_preprocess_data
from models import ValveOpeningPredictor

# --- 依赖项检查 ---
try:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
except ImportError:
    print("错误: 可视化库 'matplotlib' 未安装。请运行: pip install matplotlib")
    exit()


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
    最终评估函数
    """
    print("\n--- 开始在验证集上进行最终评估 ---")
    model.eval()
    scaler_len = scalers['len']
    scaler_target_seq = scalers['target_seq']
    all_pred_len, all_true_len, all_pred_seq, all_true_seq = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x_settings, x_seq, y_len_s, y_seq_s, y_len_original = [b.to(device) for b in batch]
            pred_len_s, pred_seq_s = model(x_settings, x_seq)

            # [BUG修复点] 必须先对长度进行反归一化，然后再收集
            pred_len_unscaled = scaler_len.inverse_transform(pred_len_s.cpu().numpy())

            pred_seq_unscaled = scaler_target_seq.inverse_transform(
                pred_seq_s.cpu().numpy().reshape(-1, 1)
            ).reshape(pred_seq_s.shape)

            true_seq_unscaled = scaler_target_seq.inverse_transform(
                y_seq_s.cpu().numpy().reshape(-1, 1)
            ).reshape(y_seq_s.shape)

            # [BUG修复点] 使用反归一化后的长度 'pred_len_unscaled'
            all_pred_len.extend(pred_len_unscaled.flatten())
            all_true_len.extend(y_len_original.cpu().numpy().flatten())
            all_pred_seq.append(pred_seq_unscaled)
            all_true_seq.append(true_seq_unscaled)

    final_pred_len = np.round(np.array(all_pred_len)).astype(int).clip(0, model.max_seq_len)
    final_true_len = np.array(all_true_len).astype(int)
    final_pred_seq_raw = np.concatenate(all_pred_seq, axis=0)
    final_true_seq_raw = np.concatenate(all_true_seq, axis=0)

    # --- 计算指标 ---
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

    final_results = {
        'true_len': final_true_len,
        'pred_len': final_pred_len,
        'true_seq_raw': final_true_seq_raw,
        'pred_seq_raw': final_pred_seq_raw
    }

    plot_advanced_analysis(history, final_results, workspace_dir)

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
    WORKSPACE_DIR = f'./workspace/train/{TIMESTAMP}'
    FILE_PATH = '../dataset/data.xlsx'

    # 创建工作区目录
    os.makedirs(WORKSPACE_DIR, exist_ok=True)
    print(f"--- 所有输出将保存至: {WORKSPACE_DIR} ---")

    MAX_SEQ_LEN = 300  # 序列最大长度，与dataloader中一致
    SETTINGS_DIM = 21  # 10速 + 10位 + 1油温
    SEQ_INPUT_DIM = 4  # 输入序列特征维度 (规划速度)
    SEQ_OUTPUT_DIM = 1  # 输出序列特征维度 (阀门开度)
    D_MODEL = 1024 # Mamba模型内部维度
    BATCH_SIZE = 8
    EPOCHS = 1500
    LEARNING_RATE = 1e-3
    LOSS_WEIGHT_SEQ = 1.0  # 序列损失的权重
    LOSS_WEIGHT_LEN = 2.0
    LOSS_WEIGHT_DERIVATIVE = 5.0
    NUM_MAMBA_LAYERS = 16 # Mamba层数


    # --- 2. 加载数据 (现在会加载多通道数据) ---
    processed_data = load_and_preprocess_data(FILE_PATH, MAX_SEQ_LEN)
    if processed_data is None: return
    X_settings, X_seq_input, Y_seq_target, Y_len_target = processed_data

    # --- 3. 数据归一化 ---
    print("--- 正在进行数据归一化并保存 Scalers ---")
    # 注意: scaler_input_seq 现在处理的是多通道数据
    scaler_input_seq = StandardScaler().fit(X_seq_input.reshape(-1, SEQ_INPUT_DIM))
    X_seq_input_scaled = scaler_input_seq.transform(X_seq_input.reshape(-1, SEQ_INPUT_DIM)).reshape(X_seq_input.shape)
    scaler_settings = StandardScaler().fit(X_settings)
    scaler_len = StandardScaler().fit(Y_len_target)
    # scaler_input_seq = StandardScaler().fit(X_seq_input.reshape(-1, SEQ_INPUT_DIM))
    scaler_target_seq = StandardScaler().fit(Y_seq_target.reshape(-1, SEQ_OUTPUT_DIM))

    scalers = {
        'settings': scaler_settings, 'len': scaler_len,
        'input_seq': scaler_input_seq, 'target_seq': scaler_target_seq
    }
    for name, scaler in scalers.items():
        joblib.dump(scaler, os.path.join(WORKSPACE_DIR, f'scaler_{name}.gz'))

    X_settings_scaled = scalers['settings'].transform(X_settings)
    Y_len_target_scaled = scalers['len'].transform(Y_len_target)
    Y_seq_target_scaled = scalers['target_seq'].transform(Y_seq_target.reshape(-1, SEQ_OUTPUT_DIM)).reshape(Y_seq_target.shape)

    # --- 4. 划分数据集 ---
    indices = np.arange(X_settings.shape[0])
    train_indices, val_indices = train_test_split(indices, test_size=0.3, random_state=2)

    def create_dataset(idx):
        return TensorDataset(
            torch.from_numpy(X_settings_scaled[idx]), torch.from_numpy(X_seq_input_scaled[idx]),
            torch.from_numpy(Y_len_target_scaled[idx]), torch.from_numpy(Y_seq_target_scaled[idx]),
            torch.from_numpy(Y_len_target[idx])
        )

    train_loader = DataLoader(create_dataset(train_indices), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(create_dataset(val_indices), batch_size=BATCH_SIZE)

    # --- 5. 初始化模型与优化器 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- 使用设备: {device} ---")
    model = ValveOpeningPredictor(SETTINGS_DIM, SEQ_INPUT_DIM, SEQ_OUTPUT_DIM, MAX_SEQ_LEN, D_MODEL, num_layers=NUM_MAMBA_LAYERS).to(device)
    loss_fn_len = nn.MSELoss()
    loss_fn_seq = nn.MSELoss(reduction='none')
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)

    # --- 6. 训练循环 ---
    print("--- 开始训练模型 ---")
    history = {'epoch': [], 'train_loss': [], 'val_loss': []}
    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [训练中]"):
            x_settings, x_seq, y_len_s, y_seq_s, y_len_original = [b.to(device) for b in batch]
            pred_len_s, pred_seq_s = model(x_settings, x_seq)

            loss_len = loss_fn_len(pred_len_s, y_len_s)
            mask = torch.arange(MAX_SEQ_LEN, device=device)[None, :] < y_len_original
            mask = mask.unsqueeze(-1)
            unreduced_seq_loss = loss_fn_seq(pred_seq_s, y_seq_s)
            masked_seq_loss = torch.where(mask, unreduced_seq_loss, torch.tensor(0.0, device=device))
            loss_seq = masked_seq_loss.sum() / mask.sum() if mask.sum() > 0 else torch.tensor(0.0, device=device)

            if MAX_SEQ_LEN > 1:  # 确保序列长度足够计算差分
                pred_seq_diff = pred_seq_s[:, 1:] - pred_seq_s[:, :-1]
                y_seq_diff = y_seq_s[:, 1:] - y_seq_s[:, :-1]

                # 导数损失的掩码：从第二个时间步开始，到原序列结束
                mask_diff = mask[:, 1:, :]

                unreduced_diff_loss = loss_fn_seq(pred_seq_diff, y_seq_diff)
                masked_diff_loss = torch.where(mask_diff, unreduced_diff_loss, torch.tensor(0.0, device=device))
                loss_derivative = masked_diff_loss.sum() / mask_diff.sum() if mask_diff.sum() > 0 else torch.tensor(0.0,
                                                                                                                    device=device)
            else:
                loss_derivative = torch.tensor(0.0, device=device)  # 序列太短则没有导数损失

            loss = LOSS_WEIGHT_LEN * loss_len + \
                   LOSS_WEIGHT_SEQ * loss_seq + \
                   LOSS_WEIGHT_DERIVATIVE * loss_derivative

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                x_settings, x_seq, y_len_s, y_seq_s, y_len_original = [b.to(device) for b in batch]
                pred_len_s, pred_seq_s = model(x_settings, x_seq)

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
                    loss_derivative = masked_diff_loss.sum() / mask_diff.sum() if mask_diff.sum() > 0 else torch.tensor(0.0, device=device)
                else:
                    loss_derivative = torch.tensor(0.0, device=device)

                loss = LOSS_WEIGHT_LEN * loss_len + \
                       LOSS_WEIGHT_SEQ * loss_seq + \
                       LOSS_WEIGHT_DERIVATIVE * loss_derivative # <--- 添加导数损失
                total_val_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader) if len(val_loader) > 0 else 0
        tqdm.write(f"Epoch {epoch+1:03d} | Avg Train Loss: {avg_train_loss:.6f} | Avg Val Loss: {avg_val_loss:.6f}")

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
