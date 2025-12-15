# 文件: utils/losses.py

import torch
import torch.nn as nn


class SpectralLoss(nn.Module):
    """
    计算时域和频域混合损失的模块。
    现在支持多通道输入。
    """

    def __init__(self, alpha=1.0, beta=0.5, fft_size=512, hop_size=128, win_size=512):
        """
        初始化混合损失函数。
        :param alpha: float, 时域损失 (MSE) 的权重。
        :param beta: float, 频域损失 (STFT Magnitude L1 Loss) 的权重。
        :param fft_size: int, FFT 的大小。
        :param hop_size: int, 窗口跳跃的长度。
        :param win_size: int, 窗口的长度。
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.win_size = win_size
        self.mse_loss = nn.MSELoss(reduction='none')
        self.l1_loss = nn.L1Loss(reduction='none')

    def stft_magnitude_loss(self, pred_wav, true_wav):
        """
        计算 STFT 频谱幅度损失。
        支持单通道 (B, T, 1) 或多通道 (B, T, C) 输入。
        """
        # (B, T, C) -> (B, C, T)
        # 将通道维度移到前面，以便我们可以进行迭代
        pred_wav_permuted = pred_wav.permute(0, 2, 1)
        true_wav_permuted = true_wav.permute(0, 2, 1)

        total_stft_loss = 0.0
        num_channels = pred_wav_permuted.size(1)

        # *** 关键修复：逐通道计算 STFT 损失 ***
        for i in range(num_channels):
            pred_channel = pred_wav_permuted[:, i, :]  # (B, T)
            true_channel = true_wav_permuted[:, i, :]  # (B, T)

            # 计算 STFT
            window = torch.hann_window(self.win_size).to(pred_channel.device)

            stft_true = torch.stft(true_channel, n_fft=self.fft_size, hop_length=self.hop_size,
                                   win_length=self.win_size, window=window, return_complex=True)
            stft_pred = torch.stft(pred_channel, n_fft=self.fft_size, hop_length=self.hop_size,
                                   win_length=self.win_size, window=window, return_complex=True)

            # 计算幅度
            mag_true = torch.abs(stft_true)
            mag_pred = torch.abs(stft_pred)

            # 在每个通道的频谱图上计算 L1 损失并累加
            total_stft_loss += self.l1_loss(mag_pred, mag_true)

        # 返回所有通道的平均频谱损失
        return total_stft_loss / num_channels

    def forward(self, pred_seq, true_seq, mask):
        """
        计算总的混合损失。
        :param pred_seq: torch.Tensor, 模型的预测序列, shape (batch_size, seq_len, num_channels)。
        :param true_seq: torch.Tensor, 真实的序列, shape (batch_size, seq_len, num_channels)。
        :param mask: torch.Tensor, 掩码, shape (batch_size, seq_len, num_channels), 用于忽略填充部分。
        :return: torch.Tensor, 一个标量损失值。
        """
        # 1. 计算时域 MSE 损失
        mse_unreduced = self.mse_loss(pred_seq, true_seq)
        time_loss = torch.sum(mse_unreduced * mask) / torch.sum(mask).clamp(min=1)

        # 2. 计算频域 STFT 损失
        # 注意：STFT 损失的 mask 需要是 2D 的
        spec_loss_unreduced = self.stft_magnitude_loss(pred_seq, true_seq)

        # 由于 STFT 输出的维度与原始序列不同，我们不能直接使用原始 mask。
        # 一个简单的处理方式是直接在整个频谱图上计算平均损失，因为填充部分的能量很小。
        # 或者，更精确的方式是计算未填充序列的 STFT，但这会使批处理复杂化。
        # 这里我们采用简单的方式：对所有样本的频谱图损失求平均。
        spec_loss = torch.mean(spec_loss_unreduced)

        # 3. 组合损失
        total_loss = self.alpha * time_loss + self.beta * spec_loss

        return total_loss