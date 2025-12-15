# 文件: models_auxiliary.py

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    # (保持不变)
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(1)].transpose(0, 1)
        return self.dropout(x)


# --- 新的、更简单的 MLP 头模型 ---
class MLPHeadGenerator(nn.Module):
    """
    一个非自回归模型，包含一个共享的 Encoder 和多个独立的 MLP 输出头。
    这种架构更简单、更稳定，专注于让 Encoder 学习强大的通用表示。
    """

    def __init__(self, timed_input_dim: int, static_input_dim: int, seq_output_dim: int,
                 channel_names: list, max_seq_len: int, d_model: int, nhead: int,
                 num_encoder_layers: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.seq_output_dim = seq_output_dim
        self.channel_names = channel_names

        # --- 1. 输入嵌入层 ---
        self.timed_input_embedding = nn.Linear(timed_input_dim, d_model)
        self.static_input_embedding = nn.Linear(static_input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_seq_len)
        self.encoder_input_norm = nn.LayerNorm(d_model)

        # --- 2. 共享 Encoder (这是模型的核心) ---
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                       dropout=dropout, activation='gelu', batch_first=True),
            num_layers=num_encoder_layers
        )

        # --- 3. 独立 MLP 输出头 ---
        self.output_heads = nn.ModuleDict()
        for name in self.channel_names:
            # 每个头是一个简单的两层 MLP，用于将 Encoder 的高维表示投影到单通道输出
            self.output_heads[name] = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),  # 使用 GELU 激活函数，与 Transformer 内部保持一致
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1)  # 输出维度为1
            )

    def forward(self, x_timed: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        # Encoder 阶段
        src = self.timed_input_embedding(x_timed) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        src = self.encoder_input_norm(src)
        memory = self.transformer_encoder(src)

        # 将静态信息添加到 Encoder 的输出中
        static_context = self.static_input_embedding(x_static).unsqueeze(1)
        static_context_expanded = static_context.expand(-1, memory.size(1), -1)
        encoder_output = memory + static_context_expanded

        # 并行的 MLP 头阶段
        channel_outputs = []
        for name in self.channel_names:
            # 将 Encoder 的输出直接送入每个独立的 MLP 头
            channel_prediction = self.output_heads[name](encoder_output)
            channel_outputs.append(channel_prediction)

        # 拼接所有通道的输出
        return torch.cat(channel_outputs, dim=-1)

    @torch.no_grad()
    def generate(self, x_timed: torch.Tensor, x_static: torch.Tensor, predicted_length: int) -> torch.Tensor:
        self.eval()
        # 由于这是非自回归模型，generate 和 forward 的逻辑是一样的
        # 我们一次性生成整个序列
        full_sequence = self.forward(x_timed, x_static)

        # 根据预测的长度裁剪序列
        gen_len = min(predicted_length, self.max_seq_len)
        return full_sequence[:, :gen_len, :]