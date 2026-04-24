"""
Transformer 块 (Transformer Block)
=====================================

【原理】
一个 Transformer 块 = 注意力层 + 前馈网络层 + 残差连接 + 层归一化

这是 GPT 的基本构建单元，多个块堆叠在一起就形成了深层网络。

结构（从下到上）：
  输入 x
    ↓
  LayerNorm → Multi-Head Attention → 残差连接 (+x)    ← 第一个子层
    ↓
  LayerNorm → Feed-Forward Network → 残差连接 (+x)    ← 第二个子层
    ↓
  输出

关键设计：
1. 残差连接 (Residual Connection)：x + sublayer(x)
   - 解决深层网络梯度消失问题
   - 让梯度可以"跳过"某些层直接回传

2. 层归一化 (Layer Normalization)：
   - 对每个样本的特征维度做归一化（均值0，方差1）
   - 稳定训练，加速收敛
   - Pre-Norm（先归一化再做子层）是 GPT-2 及之后的常用方式

3. 前馈网络 (Feed-Forward Network)：
   - 两层线性变换 + ReLU 激活
   - FFN(x) = ReLU(x·W1 + b1)·W2 + b2
   - 注意力层负责"位置间交互"，FFN 负责"特征变换"
   - 中间维度通常是 d_model 的 4 倍，增加表达能力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.attention import MultiHeadAttention


class FeedForward(nn.Module):
    """
    前馈网络 (Position-wise Feed-Forward Network)

    对每个位置独立地做两次线性变换 + 激活函数
    注意力层让不同位置交互，FFN 则对每个位置独立做非线性变换

    FFN(x) = ReLU(x · W1 + b1) · W2 + b2

    中间维度 d_ff = 4 * d_model，是经验设定，增加模型容量
    """

    def __init__(self, d_model: int, d_ff: int = None):
        """
        Args:
            d_model: 输入/输出维度
            d_ff:    中间维度，默认 4 * d_model
        """
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model  # 经验值：中间维度是输入的 4 倍

        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),  # 升维：d_model → d_ff
            nn.ReLU(),                  # 激活函数：引入非线性
            nn.Linear(d_ff, d_model),   # 降维：d_ff → d_model
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    Transformer 块

    结构：
      x → LayerNorm → MultiHeadAttention → +x → LayerNorm → FFN → +x → 输出

    这就是 GPT-2 使用的 "Pre-LN"（预归一化）结构：
    先做 LayerNorm，再做子层计算，最后加残差
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        Args:
            d_model: 模型嵌入维度
            num_heads: 注意力头数
            dropout: Dropout 比率（训练时随机丢弃部分神经元，防止过拟合）
        """
        super().__init__()

        # 注意力子层
        self.ln1 = nn.LayerNorm(d_model)             # 第一个层归一化
        self.attn = MultiHeadAttention(d_model, num_heads)  # 多头注意力
        self.attn_dropout = nn.Dropout(dropout)        # 注意力的 Dropout

        # 前馈网络子层
        self.ln2 = nn.LayerNorm(d_model)              # 第二个层归一化
        self.ffn = FeedForward(d_model)                # 前馈网络
        self.ffn_dropout = nn.Dropout(dropout)          # FFN 的 Dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: (batch_size, seq_len, d_model)
        Returns:
            (batch_size, seq_len, d_model)
        """
        # ---- 第一个子层：注意力 + 残差 ----
        # Pre-Norm：先归一化，再计算注意力，最后加残差
        # 残差连接：output = x + sublayer(norm(x))
        # 这样梯度可以直接通过 x 回传，不会因为子层太深而消失
        x = x + self.attn_dropout(self.attn(self.ln1(x)))

        # ---- 第二个子层：前馈网络 + 残差 ----
        x = x + self.ffn_dropout(self.ffn(self.ln2(x)))

        return x
