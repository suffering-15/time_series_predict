# 文件: models/transformer_autoregressive.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """位置编码模块"""
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # 添加batch维度: (1, max_len, d_model)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class AutoregressiveValvePredictor(nn.Module):
    def __init__(self, settings_dim, seq_output_dim, max_seq_len, d_model=256, num_layers=4, dropout=0.1, num_heads=8):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.seq_output_dim = seq_output_dim
        self.num_heads = num_heads

        # 设置编码器
        self.settings_encoder = nn.Sequential(
            nn.Linear(settings_dim, 128),
            nn.ReLU(),
            nn.Linear(128, d_model)
        )

        # 长度预测头
        self.length_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # Dropout层
        self.dropout = nn.Dropout(dropout)

        # 输入层：将序列输入和上下文结合
        self.input_layer = nn.Linear(self.seq_output_dim + d_model, d_model)

        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_seq_len, dropout=dropout)

        # Transformer解码器层
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True  # 使用batch_first格式
        )
        
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # 输出层
        self.output_layer = nn.Linear(d_model, self.seq_output_dim)

    def _generate_square_subsequent_mask(self, sz):
        """生成因果注意力掩码"""
        mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()
        return mask

    def forward(self, x_settings, y_true_shifted):
        """
        训练时的前向传播
        :param x_settings: (batch_size, settings_dim) 静态设置
        :param y_true_shifted: (batch_size, max_seq_len, seq_output_dim) 目标序列（右移一位）
        """
        batch_size, seq_len = y_true_shifted.shape[:2]
        
        # 1. 编码设置并预测长度
        context_vector = self.settings_encoder(x_settings)  # (batch_size, d_model)
        predicted_length = self.length_head(context_vector)  # (batch_size, 1)
        
        # 2. 扩展上下文向量到序列长度
        context_expanded = context_vector.unsqueeze(1).repeat(1, seq_len, 1)  # (batch_size, seq_len, d_model)
        
        # 3. 合并输入序列和上下文
        combined_input = torch.cat([y_true_shifted, context_expanded], dim=-1)  # (batch_size, seq_len, seq_output_dim + d_model)
        
        # 4. 通过输入层映射到模型维度
        hidden = self.input_layer(combined_input)  # (batch_size, seq_len, d_model)
        hidden = self.dropout(hidden)
        
        # 5. 添加位置编码
        hidden = self.pos_encoding(hidden)  # (batch_size, seq_len, d_model)
        
        # 6. 生成因果掩码（下三角矩阵）
        tgt_mask = self._generate_square_subsequent_mask(seq_len).to(hidden.device)
        
        # 7. 创建memory（上下文作为encoder输出）
        # 这里我们使用上下文向量作为memory，重复到序列长度
        memory = context_expanded  # (batch_size, seq_len, d_model)
        
        # 8. 通过Transformer解码器
        # 注意：TransformerDecoder期望 (tgt, memory) 都是相同的序列长度
        transformer_output = self.transformer_decoder(
            tgt=hidden,
            memory=memory,
            tgt_mask=tgt_mask
        )  # (batch_size, seq_len, d_model)
        
        # 9. 输出预测
        predicted_sequence = self.output_layer(transformer_output)  # (batch_size, seq_len, seq_output_dim)
        
        return predicted_length, predicted_sequence

    @torch.no_grad()
    def generate(self, x_settings, device):
        """
        推理时的自回归生成
        :param x_settings: (1, settings_dim) 单个样本的静态设置
        :param device: 计算设备
        :return: (预测长度, 预测序列)
        """
        self.eval()
        batch_size = x_settings.shape[0]
        assert batch_size == 1, "自回归生成当前只支持 batch_size=1"

        # 1. 生成上下文并预测长度
        context_vector = self.settings_encoder(x_settings)  # (1, d_model)
        predicted_length_scaled = self.length_head(context_vector)  # (1, 1)

        # 2. 初始化序列生成
        # 初始输入：零向量
        current_sequence = torch.zeros(batch_size, 1, self.seq_output_dim, device=device)  # (1, 1, seq_output_dim)
        generated_sequence = []

        # 3. 自回归循环生成
        for step in range(self.max_seq_len):
            # 当前序列长度
            current_len = current_sequence.shape[1]
            
            # 扩展上下文向量到当前序列长度
            context_expanded = context_vector.unsqueeze(1).repeat(1, current_len, 1)  # (1, current_len, d_model)
            
            # 合并输入
            combined_input = torch.cat([current_sequence, context_expanded], dim=-1)  # (1, current_len, seq_output_dim + d_model)
            
            # 通过输入层
            hidden = self.input_layer(combined_input)  # (1, current_len, d_model)
            
            # 添加位置编码
            hidden = self.pos_encoding(hidden)  # (1, current_len, d_model)
            
            # 生成因果掩码
            tgt_mask = self._generate_square_subsequent_mask(current_len).to(device)
            
            # 创建memory（上下文）
            memory = context_expanded  # (1, current_len, d_model)
            
            # 通过Transformer解码器
            transformer_output = self.transformer_decoder(
                tgt=hidden,
                memory=memory,
                tgt_mask=tgt_mask
            )  # (1, current_len, d_model)
            
            # 只取最后一个位置的输出
            last_hidden = transformer_output[:, -1:, :]  # (1, 1, d_model)
            
            # 生成下一个token
            next_token = self.output_layer(last_hidden)  # (1, 1, seq_output_dim)
            
            # 保存生成的token
            generated_sequence.append(next_token)
            
            # 更新当前序列（用于下一步的输入）
            current_sequence = torch.cat([current_sequence, next_token], dim=1)  # (1, current_len+1, seq_output_dim)

        # 4. 拼接所有生成的序列
        # generated_sequence中每个元素形状为(1, 1, seq_output_dim)
        full_sequence = torch.cat(generated_sequence, dim=1)  # (1, max_seq_len, seq_output_dim)

        return predicted_length_scaled, full_sequence