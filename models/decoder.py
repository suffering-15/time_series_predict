# 文件: models/improved_decoder.py
# 描述: 改进版的Transformer解码器模型。支持多通道序列输出。
# 调整：
# - 适配多通道序列输出，更新input_embedding和output_layer。

import torch
import torch.nn as nn
import math


class FourierFeatures(nn.Module):
    def __init__(self, input_dim: int, mapping_size: int, scale: float = 10.0):
        super().__init__()
        self.input_dim = input_dim
        self.mapping_size = mapping_size
        self.B = nn.Parameter(torch.randn((input_dim, mapping_size)) * scale, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = x @ self.B
        return torch.cat([torch.sin(v), torch.cos(v)], dim=-1)


class PositionalEncoding(nn.Module):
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
        # x 预期形状: (batch_size, seq_len, d_model)
        # pe 形状: (max_len, 1, d_model)
        # 广播 pe[:x.size(1)] (形状: (seq_len, 1, d_model)) 到 (1, seq_len, d_model) 然后加到 x
        x = x + self.pe[:x.size(1)].transpose(0, 1)
        return self.dropout(x)


class EnhancedDecoder(nn.Module):
    def __init__(self, settings_dim: int, seq_output_dim: int, max_seq_len: int,
                 d_model: int = 256, nhead: int = 8, num_decoder_layers: int = 6,
                 dim_feedforward: int = 512, dropout: float = 0.1,
                 fourier_mapping_size: int = 64):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.seq_output_dim = seq_output_dim  # 存储输出维度

        self.fourier_mapper = FourierFeatures(settings_dim, fourier_mapping_size)

        # Encoder for static settings (produces memory for the decoder)
        encoder_static_input_dim = 2 * fourier_mapping_size
        self.settings_encoder = nn.Sequential(
            nn.Linear(encoder_static_input_dim, d_model * 2),
            nn.LeakyReLU(0.01),
            nn.Linear(d_model * 2, d_model * 2),
            nn.LeakyReLU(0.01),
            nn.Linear(d_model * 2, d_model)
        )

        self.length_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.LeakyReLU(0.01),
            nn.Linear(d_model // 4, 1)  # 长度始终是单值
        )

        # Input embedding for the target sequence (y_true_shifted), 现为多通道
        self.input_embedding = nn.Linear(seq_output_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_seq_len)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # Output layer produces a sequence with multiple channels
        self.output_layer = nn.Linear(d_model, seq_output_dim)

    def _generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        # 返回一个 (sz, sz) 的掩码，其中上三角形为 -inf
        return torch.triu(torch.full((sz, sz), float('-inf'), device=device), diagonal=1)

    def forward(self, x_settings: torch.Tensor, y_true_shifted: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_settings: (batch_size, settings_dim)
        # y_true_shifted: (batch_size, seq_len, seq_output_dim) - 这是移位的目标序列

        memory = self.settings_encoder(self.fourier_mapper(x_settings))  # (batch_size, d_model)
        predicted_length = self.length_head(memory)  # (batch_size, 1)

        # 嵌入输入目标序列
        tgt = self.input_embedding(y_true_shifted) * math.sqrt(self.d_model)  # (batch_size, seq_len, d_model)
        tgt = self.pos_encoder(tgt)  # (batch_size, seq_len, d_model)

        # 为解码器生成注意力掩码（防止关注未来tokens）
        tgt_mask = self._generate_square_subsequent_mask(tgt.size(1), tgt.device)

        # 解码器期望 memory 形状为 (batch_size, memory_seq_len, d_model)
        # 这里，memory_seq_len 为 1，因为它来自静态设置
        output = self.transformer_decoder(
            tgt=tgt,
            memory=memory.unsqueeze(1),  # 给 memory 添加序列长度维度 (1)
            tgt_mask=tgt_mask
        )  # (batch_size, seq_len, d_model)

        # 将输出投影到期望的输出通道数
        predicted_sequence = self.output_layer(output)  # (batch_size, seq_len, seq_output_dim)

        return predicted_length, predicted_sequence

    @torch.no_grad()
    def generate(self, x_settings: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        assert x_settings.shape[0] == 1, "自回归生成当前只支持 batch_size=1"

        memory = self.settings_encoder(self.fourier_mapper(x_settings))  # (1, d_model)
        predicted_length_scaled = self.length_head(memory)  # (1, 1)

        # 多通道输出的初始token：一个全零的张量，具有 seq_output_dim 个通道
        initial_token = torch.full((1, 1, self.seq_output_dim), 0.0, device=device)
        generated_sequence = initial_token

        for _ in range(self.max_seq_len - 1):  # 迭代至最大序列长度，每次生成一个token
            tgt = self.input_embedding(generated_sequence) * math.sqrt(self.d_model)
            tgt = self.pos_encoder(tgt)

            mask = self._generate_square_subsequent_mask(tgt.size(1), device)

            output = self.transformer_decoder(
                tgt=tgt,
                memory=memory.unsqueeze(1),
                tgt_mask=mask
            )

            last_step_output = output[:, -1:, :]  # 获取上一个生成的token的表示
            next_token = self.output_layer(last_step_output)  # (1, 1, seq_output_dim)

            generated_sequence = torch.cat([generated_sequence, next_token], dim=1)  # 追加到序列

        return predicted_length_scaled, generated_sequence