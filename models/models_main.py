# 文件: models/models_main.py

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    # (与 models_auxiliary.py 中的 PositionalEncoding 保持一致)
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


class MainSequenceGenerator(nn.Module):
    """
    预测主序列 (result_values) 的 Encoder-Only 模型，带有 MLP 输出头。
    输入包括原始时序数据、静态数据以及长度预测模型和辅助序列预测模型的输出。
    """

    def __init__(self, timed_input_dim: int, static_input_dim: int,
                 max_seq_len: int, d_model: int, nhead: int,
                 num_encoder_layers: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        # 主模型只输出一个通道 (result_values)
        self.seq_output_dim = 1

        # --- 1. 输入嵌入层 ---
        # timed_input_dim 现在会更大 (速度+位置+5个辅助预测通道)
        self.timed_input_embedding = nn.Linear(timed_input_dim, d_model)
        # static_input_dim 现在会更大 (油温+储能器压力+长度预测)
        self.static_input_embedding = nn.Linear(static_input_dim, d_model)

        self.pos_encoder = PositionalEncoding(d_model, dropout, max_seq_len)
        self.encoder_input_norm = nn.LayerNorm(d_model)

        # --- 2. 共享 Encoder (这是模型的核心) ---
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                       dropout=dropout, activation='gelu', batch_first=True),
            num_layers=num_encoder_layers
        )

        # --- 3. 单一 MLP 输出头 (因为只有一个输出通道) ---
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, self.seq_output_dim)  # 输出维度为1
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

        # MLP 头阶段
        main_prediction = self.output_head(encoder_output)

        return main_prediction

    @torch.no_grad()
    def generate(self, x_timed: torch.Tensor, x_static: torch.Tensor, predicted_length: int) -> torch.Tensor:
        self.eval()
        # 由于这是非自回归模型，generate 和 forward 的逻辑是一样的
        full_sequence = self.forward(x_timed, x_static)

        # 根据预测的长度裁剪序列
        gen_len = min(predicted_length, self.max_seq_len)
        return full_sequence[:, :gen_len, :]