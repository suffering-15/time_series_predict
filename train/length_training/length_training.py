# 文件: train_length_predictor.py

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
import random
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 确保导入的是新模型和新数据加载器
# 假设 models/models_restructured.py 包含 LengthPredictor 类
# 假设 utils/dataloader_restructured.py 包含 load_and_preprocess_data_restructured 函数
from utils.dataloader_restructured import load_and_preprocess_data_restructured
from models import LengthPredictor  # 明确导入 LengthPredictor

# 全局设置
TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
# 为长度预测模型创建独立的工作区子目录
BASE_WORKSPACE = f'./workspace/length_predictor/{TIMESTAMP}'
FILE_PATH = './dataset/com.xlsx'  # 请确保您的数据文件名为 data.xlsx 且位于 dataset 目录下
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 由于只训练长度模型，MAX_SEQ_LEN 和 SEQ_OUTPUT_DIM 在此脚本中不直接用于模型定义，
# 但 load_and_preprocess_data_restructured 需要 max_seq_len 参数，可以给一个较大的默认值。
DUMMY_MAX_SEQ_LEN = 512


# ==============================================================================
#  长度预测模型的评估与绘图函数
# ==============================================================================

def plot_length_analysis(history, eval_results, workspace_dir):
    """
    为长度预测模型生成学习曲线和评估结果图表。
    """
    print("\n--- 正在生成长度预测模型分析图表 ---")
    os.makedirs(workspace_dir, exist_ok=True)

    # 1. 学习曲线
    plt.figure(figsize=(10, 6))
    plt.plot(history['epoch'], history['train_loss'], label='Training Loss', marker='o')
    plt.plot(history['epoch'], history['val_loss'], label='Validation Loss', marker='o')
    plt.title('Length Predictor Learning Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')  # 损失通常在训练初期下降很快，使用对数Y轴便于观察
    plt.savefig(os.path.join(workspace_dir, "length_learning_curve.png"))
    plt.close()

    # 2. 真实长度 vs 预测长度散点图
    if eval_results and len(eval_results['true_len']) > 0:
        plt.figure(figsize=(8, 8))
        plt.scatter(eval_results['true_len'], eval_results['pred_len'], alpha=0.6)
        plt.plot([min(eval_results['true_len']), max(eval_results['true_len'])],
                 [min(eval_results['true_len']), max(eval_results['true_len'])],
                 color='red', linestyle='--', label='Perfect Prediction')
        plt.title(f'True Length vs. Predicted Length (R2: {eval_results["r2"]:.4f})')
        plt.xlabel('True Length')
        plt.ylabel('Predicted Length')
        plt.legend()
        plt.grid(True)
        plt.axis('equal')  # 确保X Y轴比例一致
        plt.savefig(os.path.join(workspace_dir, "length_prediction_scatter.png"))
        plt.close()
    else:
        print("警告: 无可用长度预测结果进行散点图绘制。")
    print("--- 长度预测模型分析图表已成功保存! ---")


def evaluate_length_model(model, val_loader, scalers, history, workspace_dir):
    """
    在验证集上评估长度预测模型。
    """
    print("\n--- [长度模型评估] 开始在验证集上进行最终评估 ---")
    model.eval()

    scaler_settings_flat = scalers['settings_flat']
    scaler_len = scalers['len']

    all_pred_len, all_true_len = [], []

    with torch.no_grad():
        for x_batch, y_batch in tqdm(val_loader, desc="[长度模型评估]"):
            x_batch = x_batch.to(DEVICE)

            # 模型输出的是归一化后的长度
            pred_len_scaled = model(x_batch)

            # 反归一化得到原始长度
            pred_len_unscaled = scaler_len.inverse_transform(pred_len_scaled.cpu().numpy())
            true_len_unscaled = scaler_len.inverse_transform(y_batch.cpu().numpy())

            all_pred_len.extend(pred_len_unscaled.flatten())
            all_true_len.extend(true_len_unscaled.flatten())

    final_pred_len = np.array(all_pred_len)
    final_true_len = np.array(all_true_len)

    len_mae = mean_absolute_error(final_true_len, final_pred_len)
    len_mse = mean_squared_error(final_true_len, final_pred_len)
    len_r2 = r2_score(final_true_len, final_pred_len)

    print("\n--- 序列长度预测评估结果 ---")
    print(f"  平均绝对误差 (MAE): {len_mae:.4f}")
    print(f"  均方误差 (MSE): {len_mse:.4f}")
    print(f"  R方 (R-squared): {len_r2:.4f}")

    eval_results = {
        'true_len': final_true_len,
        'pred_len': final_pred_len,
        'mae': len_mae,
        'mse': len_mse,
        'r2': len_r2
    }

    # 绘图
    plot_length_analysis(history, eval_results, workspace_dir)

    # 保存文本结果
    results_path = os.path.join(workspace_dir, "length_evaluation_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("========== 长度预测模型评估结果 ==========\n\n")
        f.write(f"平均绝对误差 (MAE): {len_mae:.4f}\n")
        f.write(f"均方误差 (MSE): {len_mse:.4f}\n")
        f.write(f"R方 (R-squared): {len_r2:.4f}\n\n")
        f.write("========================================\n")
    print(f"--- 长度预测评估结果已保存至: {results_path} ---")
    return model  # 返回加载的模型，以便在后续阶段使用


# ==============================================================================
#  长度预测模型的训练函数
# ==============================================================================

def train_length_model_only():
    """
    独立训练长度预测模型的主函数。
    """
    print("\n" + "=" * 50)
    print(" STAGE 1: TRAINING LENGTH PREDICTOR ".center(50, '='))
    print("=" * 50 + "\n")

    # 模型参数和训练超参数
    EPOCHS = 300
    BATCH_SIZE = 128
    LEARNING_RATE = 5e-4  # 降低学习率
    WEIGHT_DECAY = 1e-3
    SCHEDULER_PATIENCE = 10  # 学习率调度器耐心
    EARLY_STOP_PATIENCE = 100  # 早停耐心

    WORKSPACE_DIR = BASE_WORKSPACE
    os.makedirs(WORKSPACE_DIR, exist_ok=True)

    # 加载和预处理数据，只取长度模型需要的 X_settings_flat 和 Y_len_target
    # load_and_preprocess_data_restructured 返回多个值，我们只取前两个和倒数第二个
    processed_data_tuple = load_and_preprocess_data_restructured(FILE_PATH, max_seq_len=DUMMY_MAX_SEQ_LEN)
    if processed_data_tuple is None:
        print("数据加载失败，程序终止。")
        return None, None, None, None  # 返回None表示失败

    X_settings_flat = processed_data_tuple[0]
    Y_len_target = processed_data_tuple[4]

    scalers = {}  # 统一管理所有scalers

    scalers['settings_flat'] = StandardScaler().fit(X_settings_flat)
    scalers['len'] = StandardScaler().fit(Y_len_target)

    # 保存scalers
    joblib.dump(scalers['settings_flat'], os.path.join(WORKSPACE_DIR, 'scaler_settings_flat.gz'))
    joblib.dump(scalers['len'], os.path.join(WORKSPACE_DIR, 'scaler_len.gz'))

    X_scaled = scalers['settings_flat'].transform(X_settings_flat)
    Y_scaled = scalers['len'].transform(Y_len_target)

    indices = np.arange(X_scaled.shape[0])
    train_indices, val_indices = train_test_split(indices, test_size=0.1, random_state=42)  # 使用 15% 作为验证集

    dataset = TensorDataset(torch.from_numpy(X_scaled).float(), torch.from_numpy(Y_scaled).float())
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=BATCH_SIZE)

    model = LengthPredictor(input_dim=X_scaled.shape[1]).to(DEVICE)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.2, patience=SCHEDULER_PATIENCE,
                                                           verbose=True)

    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'lr': []}
    best_val_loss = float('inf')
    epochs_no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [训练中]")
        for x, y in pbar:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                val_loss += loss_fn(model(x), y).item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        current_lr = optimizer.param_groups[0]['lr']

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, LR: {current_lr:.1e}")

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['lr'].append(current_lr)

        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # 确保保存路径正确
            torch.save(model.state_dict(), os.path.join(WORKSPACE_DIR, 'length_predictor.pth'))
            print(f"  -> Best length model saved with val_loss: {best_val_loss:.6f}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= EARLY_STOP_PATIENCE:
            print(f"--- Early stopping triggered after {EARLY_STOP_PATIENCE} epochs with no improvement. ---")
            break

    print("\n--- 长度预测模型训练完成 ---")
    return model, val_loader, scalers, history  # 返回训练好的模型、验证集加载器、scalers和训练历史


if __name__ == '__main__':
    print(f"--- 使用设备: {DEVICE} ---")
    print(f"--- 长度预测模型所有产物将保存至: {BASE_WORKSPACE} ---")

    # 训练长度预测模型
    trained_model, val_loader, trained_scalers, train_history = train_length_model_only()

    if trained_model and val_loader:
        # 加载最佳模型进行评估 (确保评估的是训练过程中保存的最佳模型)
        model_path = os.path.join(BASE_WORKSPACE, 'length_predictor.pth')
        loaded_model = LengthPredictor(input_dim=trained_scalers['settings_flat'].n_features_in_).to(DEVICE)
        loaded_model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"\n已加载用于评估的最佳长度模型: {model_path}")

        # 评估并绘图
        evaluate_length_model(loaded_model, val_loader, trained_scalers, train_history, BASE_WORKSPACE)
    else:
        print("长度预测模型训练失败或未返回所需对象，无法进行评估。")

    print(f"\n长度预测模型训练与评估全部完成！所有产物保存在: {BASE_WORKSPACE}")