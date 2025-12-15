# 文件: main_restructured.py

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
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

# 确保导入的是新模型和新数据加载器
from utils.dataloader_restructured import load_and_preprocess_data_restructured
from models import LengthPredictor, SequenceGenerator

# 全局设置
TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
BASE_WORKSPACE = f'./workspace/restructured/{TIMESTAMP}'
FILE_PATH = './dataset/com.xlsx'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_SEQ_LEN = 512
SEQ_OUTPUT_DIM = 5


# ==============================================================================
#  新的评估与绘图函数
# ==============================================================================

def plot_advanced_analysis_restructured(history, final_results, workspace_dir):
    """
    为重构后的两阶段模型生成高级分析图表。
    """
    print("\n--- 正在生成高级分析图表 ---")

    # 1. 学习曲线 (仅针对序列生成器)
    plt.figure(figsize=(12, 5))
    plt.plot(history['epoch'], history['train_seq_loss'], label='Training Sequence Loss', marker='o')
    plt.plot(history['epoch'], history['val_seq_loss'], label='Validation Sequence Loss', marker='o')
    plt.title('Sequence Generator Learning Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    plt.savefig(os.path.join(workspace_dir, "analysis_sequence_learning_curve.png"))
    plt.close()

    # 2. 样本分析图表（随机选择一个验证集样本进行可视化）
    if final_results and len(final_results['true_len']) > 0:
        idx_to_plot = random.randint(0, len(final_results['true_len']) - 1)

        true_len = final_results['true_len'][idx_to_plot]
        pred_len = final_results['pred_len'][idx_to_plot]

        # 仅绘制第一个输出通道 (主输出，即 result_values)
        true_seq = final_results['true_seq_raw'][idx_to_plot, :true_len, 0]
        # 裁剪预测序列至其预测长度
        pred_seq_truncated = final_results['pred_seq_raw'][idx_to_plot, :pred_len, 0]

        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(3, 1, figure=fig, hspace=0.4)
        fig.suptitle(f'Advanced Model Analysis (Validation Sample {idx_to_plot}) - Main Output', fontsize=16)

        # 图1: 预测 vs 真实
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(true_seq.flatten(), label=f'Actual (len={true_len})', color='blue', linestyle='-')
        ax1.plot(pred_seq_truncated.flatten(), label=f'Predicted (len={pred_len})', color='red', linestyle='--')
        ax1.set_title('Prediction vs. Actual (Truncated to Predicted Length)')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Valve Opening')
        ax1.legend()
        ax1.grid(True)

        # 图2: 残差分析
        compare_len = min(true_len, pred_len)
        residuals = np.array([])
        if compare_len > 0:
            true_prefix = final_results['true_seq_raw'][idx_to_plot, :compare_len, 0].flatten()
            pred_prefix = final_results['pred_seq_raw'][idx_to_plot, :compare_len, 0].flatten()
            residuals = true_prefix - pred_prefix

        ax2 = fig.add_subplot(gs[1, 0])
        if residuals.size > 0:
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

        # 图3: 频域分析
        ax3 = fig.add_subplot(gs[2, 0])
        if compare_len > 1:
            try:
                ax3.psd(true_prefix, Fs=1, NFFT=compare_len, scale_by_freq=True, color='blue', label='Actual PSD')
                ax3.psd(pred_prefix, Fs=1, NFFT=compare_len, scale_by_freq=True, color='red', label='Predicted PSD')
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
        print("警告: 无可用验证集样本进行高级分析图表绘制。")
    print("--- 所有分析图表已成功保存! ---")


def evaluate_and_plot_restructured(len_model, seq_model, val_loader, scalers, history, base_workspace_dir):
    """
    在验证集上对两阶段模型进行完整评估并绘图。
    """
    print("\n--- [两阶段评估] 开始在验证集上进行最终评估 ---")
    len_model.eval()
    seq_model.eval()

    # 从字典中获取所有需要的scalers
    scaler_settings_flat = scalers['settings_flat']
    scaler_len = scalers['len']
    scaler_target_seq = scalers['target_seq']

    all_pred_len, all_true_len = [], []
    all_pred_seq_raw, all_true_seq_raw = [], []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="[两阶段评估]"):
            x_timed_b, x_static_combined_b, y_seq_s_b, y_len_b, x_flat_b = [b.to(DEVICE) for b in batch]

            for i in range(x_timed_b.shape[0]):
                # 提取单个样本
                x_timed = x_timed_b[i:i + 1]
                x_flat_scaled = x_flat_b[i:i + 1]  # 已经是归一化后的
                y_seq_s = y_seq_s_b[i:i + 1]
                true_length = int(y_len_b[i].item())

                # ------ 阶段一: 预测长度 ------
                pred_len_s = len_model(x_flat_scaled)
                pred_len_unscaled = scaler_len.inverse_transform(pred_len_s.cpu().numpy())
                predicted_length = int(np.round(pred_len_unscaled[0, 0]))

                # ------ 阶段二: 生成序列 ------
                # 准备静态输入: [油温, 预测出的长度]
                oil_temp = x_flat_scaled[0, -1].item()  # 扁平输入的最后一个是油温
                # 注意: 这里需要将预测的长度也传入，如果模型训练时用了归一化的长度，这里也应该传入归一化的
                # 但我们的新模型设计是在原始尺度上接收长度，所以直接传入
                x_static_for_gen = torch.tensor([[oil_temp, float(predicted_length)]], dtype=torch.float32).to(DEVICE)

                # 生成归一化的序列
                pred_seq_s_scaled = seq_model.generate(x_timed, x_static_for_gen, predicted_length, DEVICE)

                # 反归一化
                pred_seq_unscaled = scaler_target_seq.inverse_transform(pred_seq_s_scaled.squeeze(0).cpu().numpy())
                true_seq_unscaled = scaler_target_seq.inverse_transform(y_seq_s.squeeze(0).cpu().numpy())

                # 收集结果
                all_pred_len.append(predicted_length)
                all_true_len.append(true_length)
                all_pred_seq_raw.append(pred_seq_unscaled)
                all_true_seq_raw.append(true_seq_unscaled)

    # --- 计算评估指标 ---
    final_pred_len = np.array(all_pred_len).clip(0, MAX_SEQ_LEN)
    final_true_len = np.array(all_true_len)

    len_mae = mean_absolute_error(final_true_len, final_pred_len)
    len_mse = mean_squared_error(final_true_len, final_pred_len)
    len_r2 = r2_score(final_true_len, final_pred_len)
    print("\n--- 任务1: 序列长度预测评估 (端到端) ---")
    print(f"  平均绝对误差 (MAE): {len_mae:.2f}")
    print(f"  均方误差 (MSE): {len_mse:.2f}")
    print(f"  R方 (R-squared): {len_r2:.4f}")

    seq_maes, seq_mses = [], []
    for i in range(len(final_true_len)):
        compare_len = min(final_true_len[i], final_pred_len[i])
        if compare_len > 0:
            true_prefix = np.array(all_true_seq_raw[i])[:compare_len, 0]
            pred_prefix = np.array(all_pred_seq_raw[i])[:compare_len, 0]
            if true_prefix.size > 0 and pred_prefix.size > 0:
                seq_maes.append(mean_absolute_error(true_prefix, pred_prefix))
                seq_mses.append(mean_squared_error(true_prefix, pred_prefix))

    avg_seq_mae = np.mean(seq_maes) if seq_maes else -1.0
    avg_seq_mse = np.mean(seq_mses) if seq_mses else -1.0
    print("\n--- 任务2: 控制序列预测评估 (基于共同前缀) ---")
    print(f"  平均绝对误差 (MAE): {avg_seq_mae:.6f}")
    print(f"  均方误差 (MSE): {avg_seq_mse:.6f}")

    # --- 整理结果并绘图 ---
    max_len_in_batch = max(max(len(s) for s in all_pred_seq_raw),
                           max(len(s) for s in all_true_seq_raw)) if all_pred_seq_raw and all_true_seq_raw else 0
    padded_pred_seqs = np.array(
        [np.pad(s, ((0, max_len_in_batch - len(s)), (0, 0)), 'constant') for s in all_pred_seq_raw])
    padded_true_seqs = np.array(
        [np.pad(s, ((0, max_len_in_batch - len(s)), (0, 0)), 'constant') for s in all_true_seq_raw])

    final_results_for_plot = {
        'true_len': final_true_len, 'pred_len': final_pred_len,
        'true_seq_raw': padded_true_seqs, 'pred_seq_raw': padded_pred_seqs
    }

    # 将图表保存在序列生成器的工作区内
    seq_gen_workspace = os.path.join(base_workspace_dir, 'sequence_generator')
    plot_advanced_analysis_restructured(history, final_results_for_plot, seq_gen_workspace)

    # 保存文本结果
    results_path = os.path.join(seq_gen_workspace, "final_evaluation_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("========== 两阶段模型最终评估结果 ==========\n\n")
        f.write("--- 任务1: 序列长度预测评估 (端到端) ---\n")
        f.write(f"平均绝对误差 (MAE): {len_mae:.4f}\n")
        f.write(f"均方误差 (MSE): {len_mse:.4f}\n")
        f.write(f"R方 (R-squared): {len_r2:.4f}\n\n")
        f.write("--- 任务2: 控制序列预测评估 (基于共同前缀) ---\n")
        f.write(f"平均绝对误差 (MAE): {avg_seq_mae:.6f}\n")
        f.write(f"均方误差 (MSE): {avg_seq_mse:.6f}\n\n")
        f.write("========================================\n")


# ==============================================================================
#  训练函数
# ==============================================================================

def train_length_model(processed_data, scalers):
    print("\n" + "=" * 50)
    print(" STAGE 1: TRAINING LENGTH PREDICTOR ".center(50, '='))
    print("=" * 50 + "\n")

    WORKSPACE_DIR = os.path.join(BASE_WORKSPACE, 'length_predictor')
    os.makedirs(WORKSPACE_DIR, exist_ok=True)

    # *** 核心修改: 调整超参数并增加调度器和早停 ***
    EPOCHS = 300
    BATCH_SIZE = 32
    LEARNING_RATE = 5e-4  # 降低学习率
    WEIGHT_DECAY = 1e-3
    SCHEDULER_PATIENCE = 5  # 学习率调度器耐心
    EARLY_STOP_PATIENCE = 100  # 早停耐心

    X_settings_flat, _, _, _, Y_len_target = processed_data

    scalers['settings_flat'] = StandardScaler().fit(X_settings_flat)
    scalers['len'] = StandardScaler().fit(Y_len_target)
    joblib.dump(scalers['settings_flat'], os.path.join(WORKSPACE_DIR, 'scaler_settings.gz'))
    joblib.dump(scalers['len'], os.path.join(WORKSPACE_DIR, 'scaler_len.gz'))

    X_scaled = scalers['settings_flat'].transform(X_settings_flat)
    Y_scaled = scalers['len'].transform(Y_len_target)

    indices = np.arange(X_scaled.shape[0])
    train_indices, val_indices = train_test_split(indices, test_size=0.1, random_state=42)

    dataset = TensorDataset(torch.from_numpy(X_scaled).float(), torch.from_numpy(Y_scaled).float())
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=BATCH_SIZE)

    # 使用增强后的模型
    model = LengthPredictor(input_dim=X_scaled.shape[1]).to(DEVICE)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    # 新增学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=SCHEDULER_PATIENCE,
                                                           verbose=True)

    best_val_loss = float('inf')
    epochs_no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                val_loss += loss_fn(model(x), y).item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, Len Train Loss: {avg_train_loss:.6f}, Len Val Loss: {avg_val_loss:.6f}, LR: {optimizer.param_groups[0]['lr']:.1e}")

        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(WORKSPACE_DIR, 'length_predictor.pth'))
            print(f"  -> Best length model saved with val_loss: {best_val_loss:.6f}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= EARLY_STOP_PATIENCE:
            print(f"--- Early stopping triggered after {EARLY_STOP_PATIENCE} epochs with no improvement. ---")
            break

    print("\n--- 长度预测模型训练完成 ---")
    return True


EPOCHS, BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY, GRAD_CLIP_VALUE = 100, 64, 5e-4, 1e-2, 1.0
D_MODEL, NHEAD, NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, DIM_FEEDFORWARD, DROPOUT = 256, 8, 2, 2, 512, 0.2


def train_sequence_model(processed_data, scalers):
    print("\n" + "=" * 50)
    print(" STAGE 2: TRAINING SEQUENCE GENERATOR ".center(50, '='))
    print("=" * 50 + "\n")

    WORKSPACE_DIR = os.path.join(BASE_WORKSPACE, 'sequence_generator')
    os.makedirs(WORKSPACE_DIR, exist_ok=True)

    X_settings_flat, X_settings_timed, X_settings_static, Y_seq_target, Y_len_target = processed_data

    scalers['target_seq'] = StandardScaler().fit(Y_seq_target.reshape(-1, SEQ_OUTPUT_DIM))
    joblib.dump(scalers['target_seq'], os.path.join(WORKSPACE_DIR, 'scaler_target_seq.gz'))
    Y_seq_scaled = scalers['target_seq'].transform(Y_seq_target.reshape(-1, SEQ_OUTPUT_DIM)).reshape(Y_seq_target.shape)

    X_static_combined = np.concatenate([X_settings_static, Y_len_target], axis=1)
    X_settings_flat_scaled = scalers['settings_flat'].transform(X_settings_flat)

    indices = np.arange(X_settings_timed.shape[0])
    train_indices, val_indices = train_test_split(indices, test_size=0.1, random_state=42)

    # *** 关键修改：让DataLoader也吐出用于评估的flat_settings ***
    dataset = TensorDataset(
        torch.from_numpy(X_settings_timed).float(),
        torch.from_numpy(X_static_combined).float(),
        torch.from_numpy(Y_seq_scaled).float(),
        torch.from_numpy(Y_len_target).float(),
        torch.from_numpy(X_settings_flat_scaled).float()  # 新增
    )
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=BATCH_SIZE)

    model = SequenceGenerator(
        timed_input_dim=X_settings_timed.shape[2], static_input_dim=X_static_combined.shape[1],
        seq_output_dim=SEQ_OUTPUT_DIM, max_seq_len=MAX_SEQ_LEN, d_model=D_MODEL, nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS, num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD, dropout=DROPOUT
    ).to(DEVICE)
    print(f"--- 序列生成器总参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} ---")

    loss_fn_seq = nn.MSELoss(reduction='none')
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=15, factor=0.5, verbose=True)

    history = {'epoch': [], 'train_seq_loss': [], 'val_seq_loss': []}
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [训练中]")
        for x_timed_b, x_static_b, y_seq_b, y_len_b, _ in pbar:  # _ 忽略flat_settings
            x_timed_b, x_static_b, y_seq_b, y_len_b = [b.to(DEVICE) for b in (x_timed_b, x_static_b, y_seq_b, y_len_b)]
            y_true_shifted = torch.cat([torch.zeros_like(y_seq_b[:, :1, :]), y_seq_b[:, :-1, :]], dim=1)
            pred_seq = model(x_timed_b, x_static_b, y_true_shifted)

            mask = (torch.arange(MAX_SEQ_LEN, device=DEVICE)[None, :] < y_len_b).unsqueeze(-1).expand_as(pred_seq)
            loss = (torch.where(mask, loss_fn_seq(pred_seq, y_seq_b), 0.0).sum() / mask.sum().clamp(min=1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_VALUE)
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x_timed_b, x_static_b, y_seq_b, y_len_b, _ in val_loader:
                x_timed_b, x_static_b, y_seq_b, y_len_b = [b.to(DEVICE) for b in
                                                           (x_timed_b, x_static_b, y_seq_b, y_len_b)]
                y_true_shifted = torch.cat([torch.zeros_like(y_seq_b[:, :1, :]), y_seq_b[:, :-1, :]], dim=1)
                pred_seq = model(x_timed_b, x_static_b, y_true_shifted)
                mask = (torch.arange(MAX_SEQ_LEN, device=DEVICE)[None, :] < y_len_b).unsqueeze(-1).expand_as(pred_seq)
                loss = (torch.where(mask, loss_fn_seq(pred_seq, y_seq_b), 0.0).sum() / mask.sum().clamp(min=1))
                val_loss += loss.item()

        avg_train_loss, avg_val_loss = train_loss / len(train_loader), val_loss / len(val_loader)
        scheduler.step(avg_val_loss)

        history['epoch'].append(epoch + 1)
        history['train_seq_loss'].append(avg_train_loss)
        history['val_seq_loss'].append(avg_val_loss)

        print(f"Epoch {epoch + 1}/{EPOCHS}, Seq Train Loss: {avg_train_loss:.6f}, Seq Val Loss: {avg_val_loss:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(WORKSPACE_DIR, 'sequence_generator.pth'))
            print(f"  -> Best sequence model saved with val_loss: {best_val_loss:.6f}")

    print("\n--- 序列生成模型训练完成 ---")
    # 将 val_loader 和 history 返回给主函数用于最终评估
    return val_loader, history


def main():
    print(f"--- 使用设备: {DEVICE} ---")
    print(f"--- 所有产物将保存至: {BASE_WORKSPACE} ---")

    # 1. 统一加载和预处理数据
    processed_data = load_and_preprocess_data_restructured(FILE_PATH, max_seq_len=MAX_SEQ_LEN)
    if processed_data is None:
        print("数据加载失败，程序终止。")
        return

    scalers = {}  # 创建一个字典来统一管理所有scalers

    # 2. 训练阶段一
    if not train_length_model(processed_data, scalers):
        print("长度模型训练失败，程序终止。")
        return

    # 3. 训练阶段二
    val_loader, history = train_sequence_model(processed_data, scalers)
    if not val_loader:
        print("序列模型训练失败，程序终止。")
        return

    # 4. 加载最佳模型并进行最终评估
    print("\n" + "=" * 50)
    print(" FINAL EVALUATION STAGE ".center(50, '='))
    print("=" * 50 + "\n")

    # 加载最佳的长度模型
    len_model_path = os.path.join(BASE_WORKSPACE, 'length_predictor', 'length_predictor.pth')
    len_model = LengthPredictor(input_dim=processed_data[0].shape[1]).to(DEVICE)
    len_model.load_state_dict(torch.load(len_model_path, map_location=DEVICE))
    print(f"已加载最佳长度模型: {len_model_path}")

    # 加载最佳的序列模型
    seq_model_path = os.path.join(BASE_WORKSPACE, 'sequence_generator', 'sequence_generator.pth')
    seq_model = SequenceGenerator(
        timed_input_dim=processed_data[1].shape[2], static_input_dim=processed_data[2].shape[1] + 1,
        seq_output_dim=SEQ_OUTPUT_DIM, max_seq_len=MAX_SEQ_LEN, d_model=D_MODEL, nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS, num_decoder_layers=NUM_DECODER_LAYERS, dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT
    ).to(DEVICE)
    seq_model.load_state_dict(torch.load(seq_model_path, map_location=DEVICE))
    print(f"已加载最佳序列模型: {seq_model_path}")

    # 调用评估函数
    evaluate_and_plot_restructured(len_model, seq_model, val_loader, scalers, history, BASE_WORKSPACE)

    print(f"\n两阶段训练与评估全部完成！所有产物保存在: {BASE_WORKSPACE}")


if __name__ == '__main__':
    main()
