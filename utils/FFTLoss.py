# 文件: utils/FFTLoss.py

import torch
import torch.nn as nn
import torch.fft


class FFTLoss(nn.Module):
    def __init__(self, loss_type='l2'):
        super().__init__()
        self.loss_type = loss_type

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
        # pred: (batch_size, seq_len, num_channels)
        # target: (batch_size, seq_len, num_channels)
        # mask: (batch_size, seq_len, num_channels) - True for valid, False for padded

        batch_size, seq_len, num_channels = pred.shape
        total_loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)  # 初始化为张量
        num_valid_samples = 0

        # 遍历批次中的每个样本
        for i in range(batch_size):
            # 获取当前样本的掩码
            current_mask = mask[i]  # 形状: (seq_len, num_channels)

            # 确定当前样本进行FFT的有效序列长度。
            # 我们假设对于给定样本，所有通道的有效长度是一致的。
            # 因此，我们可以检查任一通道（例如，索引为0的第一个通道）的掩码，
            # 并计算其中有多少个时间步是激活的（True）。
            # 这将为FFT提供一个单一的标量长度。
            # 这一行是先前第53行出现问题的地方，现在确保fft_len是一个标量。
            fft_len_tensor = (current_mask[:, 0] > 0).sum()  # 对第一个通道的掩码进行求和，得到有效长度的标量张量
            fft_len = fft_len_tensor.item()  # 将标量张量转换为Python整数

            if fft_len > 0:  # 检查是否有有效数据进行FFT
                # 提取未填充部分的序列数据
                p_unpadded = pred[i, :fft_len, :]
                t_unpadded = target[i, :fft_len, :]

                # 对每个通道执行FFT
                # dim=0 表示沿着时间维度（序列长度维度）进行FFT
                fft_pred = torch.fft.fft(p_unpadded, dim=0)
                fft_target = torch.fft.fft(t_unpadded, dim=0)

                # 计算幅值谱损失
                magnitude_pred = torch.abs(fft_pred)
                magnitude_target = torch.abs(fft_target)

                if self.loss_type == 'l2':
                    loss_magnitude = torch.mean((magnitude_pred - magnitude_target) ** 2)
                elif self.loss_type == 'l1':
                    loss_magnitude = torch.mean(torch.abs(magnitude_pred - magnitude_target))
                else:
                    raise ValueError(f"Unknown loss_type: {self.loss_type}")

                total_loss += loss_magnitude
                num_valid_samples += 1

        if num_valid_samples == 0:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        return total_loss / num_valid_samples