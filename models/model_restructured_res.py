# 文件: models/models_restructured.py
# (只展示修改后的 LengthPredictor，SequenceGenerator保持不变)

import torch
import torch.nn as nn
import math

from scipy.signal import max_len_seq


class PositionalEncoding(nn.Module):
    # ... (保持不变) ...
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


# --- 模型一：长度预测器 (增强版) ---
class LengthPredictor(nn.Module):
    def __init__(self, input_dim=21, hidden_dims=[512, 512, 256, 128], dropout_rate=0.2):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(dropout_rate))
            in_dim = h_dim
        self.feature_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(hidden_dims[-1], 1)

    def forward(self, x_settings_flat: torch.Tensor) -> torch.Tensor:
        x = x_settings_flat
        residual = x
        for layer in self.feature_layers:
            x = layer(x)
            # 残差连接（每两层加一次）
            if isinstance(layer, nn.Dropout):
                x = x + residual if residual.shape == x.shape else x
                residual = x
                
        return self.output_layer(x)


class SequenceGenerator(nn.Module):
    def __init__(self, timed_input_dim: int, static_input_dim: int, seq_output_dim: int,
                 max_seq_len: int, d_model: int, nhead: int, num_encoder_layers: int,
                 num_decoder_layers: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.seq_output_dim = seq_output_dim

        # 1. 输入嵌入层
        self.timed_input_embedding = nn.Linear(timed_input_dim, d_model)
        self.static_input_embedding = nn.Linear(static_input_dim, d_model)
        self.decoder_input_embedding = nn.Linear(seq_output_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_seq_len)

        # 在嵌入层后，Transformer块前添加 Layer Normalization
        # 这有助于稳定输入到Transformer块的特征分布
        self.encoder_input_norm = nn.LayerNorm(d_model)
        self.decoder_input_norm = nn.LayerNorm(d_model)

        # 2. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # 3. Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # 4. 输出层
        self.output_layer = nn.Linear(d_model, seq_output_dim)

    def _generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.full((sz, sz), float('-inf'), device=device), diagonal=1)

    def forward(self, x_timed: torch.Tensor, x_static: torch.Tensor, y_true_shifted: torch.Tensor) -> torch.Tensor:
        # x_timed: (batch_size, 10, timed_input_dim)
        # x_static: (batch_size, static_input_dim)
        # y_true_shifted: (batch_size, seq_len, seq_output_dim)

        # 1. 编码时序化输入
        src = self.timed_input_embedding(x_timed) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        src = self.encoder_input_norm(src)  # 应用 LayerNorm

        # memory 是Encoder的输出，形状为 (batch_size, sequence_length_of_encoder_input, d_model)
        # 这里的 sequence_length_of_encoder_input 是 10 (对于速度/位置对)
        memory = self.transformer_encoder(src)

        # 2. 编码静态输入并与memory融合
        # 静态输入（油温+长度）嵌入后，unsqueeze(1)使其形状为 (batch_size, 1, d_model)
        static_context = self.static_input_embedding(x_static).unsqueeze(1)
        # 将静态信息广播并加到encoder的每个输出上，注入全局信息
        memory = memory + static_context

        # 3. 解码
        tgt = self.decoder_input_embedding(y_true_shifted) * math.sqrt(self.d_model)
        tgt = self.pos_encoder(tgt)
        tgt = self.decoder_input_norm(tgt)  # 应用 LayerNorm

        tgt_mask = self._generate_square_subsequent_mask(tgt.size(1), tgt.device)

        output = self.transformer_decoder(tgt=tgt, memory=memory, tgt_mask=tgt_mask)
        predicted_sequence = self.output_layer(output)

        return predicted_sequence

    @torch.no_grad()
    def generate(self, x_timed: torch.Tensor, x_static: torch.Tensor, predicted_length: int,
                 device: torch.device) -> torch.Tensor:
        self.eval()
        assert x_timed.shape[0] == 1, "自回归生成当前只支持 batch_size=1"

        src = self.timed_input_embedding(x_timed) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        src = self.encoder_input_norm(src)  # 应用 LayerNorm

        memory = self.transformer_encoder(src)
        static_context = self.static_input_embedding(x_static).unsqueeze(1)
        memory = memory + static_context

        # 多通道输出的初始token：一个全零的张量，具有 seq_output_dim 个通道
        generated_sequence = torch.full((1, 1, self.seq_output_dim), 0.0, device=device)

        # 根据预测的长度来决定生成多少个token
        gen_len = min(predicted_length, self.max_seq_len)

        for _ in range(gen_len - 1):
            tgt_embed = self.decoder_input_embedding(generated_sequence) * math.sqrt(self.d_model)
            tgt_embed = self.pos_encoder(tgt_embed)
            tgt_embed = self.decoder_input_norm(tgt_embed)  # 应用 LayerNorm

            mask = self._generate_square_subsequent_mask(tgt_embed.size(1), device)

            output = self.transformer_decoder(tgt=tgt_embed, memory=memory, tgt_mask=mask)

            # 只取最后一个时间步的输出用于预测下一个token
            last_step_output = output[:, -1:, :]
            next_token = self.output_layer(last_step_output)

            generated_sequence = torch.cat([generated_sequence, next_token], dim=1)

        return generated_sequence