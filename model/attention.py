"""
多头自注意力机制 (Multi-Head Self-Attention)
=============================================

【这是 Transformer 的核心！】

一、为什么需要注意力机制？
--------------------------
处理序列数据（如文本）时，每个位置的信息需要和其他位置交互：
- "猫坐在垫子上，它很开心" → "它"指的是"猫"，模型需要"关注到"猫

RNN 按顺序处理，远距离依赖传递困难；
注意力机制让每个位置可以 **直接** 关注到任意其他位置！

二、自注意力 (Self-Attention) 的计算过程
----------------------------------------
1. 每个位置的嵌入向量 x，通过三个线性变换得到：
   - Q (Query 查询): "我在找什么？"
   - K (Key 键):     "我有什么特征？"
   - V (Value 值):   "我的实际内容是什么？"

2. 计算注意力权重：Q 和 K 的点积，衡量"查询"和"键"的匹配程度
   attention_score = Q · K^T / sqrt(d_k)
   除以 sqrt(d_k) 是为了防止点积值过大导致 softmax 梯度消失

3. Softmax 归一化：把分数变成概率分布（所有权重之和=1）
   attention_weights = softmax(attention_score)

4. 加权求和：用注意力权重对 V 加权求和，得到输出
   output = attention_weights · V

三、因果掩码 (Causal Mask)
---------------------------
GPT 是 **自回归** 模型：生成第 t 个 token 时，只能看到 1..t-1 的 token
不能"偷看"未来的信息。所以用一个上三角掩码把未来位置的注意力分数设为 -inf，
softmax 后这些位置的权重就变成 0。

四、多头 (Multi-Head)
----------------------
把 d_model 维的 Q/K/V 拆成 num_heads 组，每组独立计算注意力，
最后拼接起来。这样不同头可以关注不同的模式（语法、语义、位置等）。

五、公式总结
-------------
Attention(Q, K, V) = softmax(Q·K^T / √d_k + mask) · V
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_o
    其中 head_i = Attention(Q·W_q_i, K·W_k_i, V·W_v_i)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SingleHeadAttention(nn.Module):
    """
    单头自注意力 —— 先理解这个，多头只是并行多个单头
    """

    def __init__(self, d_model: int):
        """
        Args:
            d_model: 模型的嵌入维度（如 64）
        """
        super().__init__()
        # d_k = d_model，单头时不拆分
        self.d_k = d_model

        # 三个线性变换层：把输入映射为 Q、K、V
        # nn.Linear(d_model, d_model) 就是一个简单的 y = x·W + b
        self.W_q = nn.Linear(d_model, d_model)  # 查询变换
        self.W_k = nn.Linear(d_model, d_model)  # 键变换
        self.W_v = nn.Linear(d_model, d_model)  # 值变换

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量，形状 (batch_size, seq_len, d_model)
               batch_size = 批量大小（一次处理多少个序列）
               seq_len    = 序列长度（序列有几个 token）
               d_model    = 嵌入维度（每个 token 用多少维向量表示）

        Returns:
            输出张量，形状与输入相同 (batch_size, seq_len, d_model)
        """
        B, T, C = x.shape  # B=batch, T=time(seq_len), C=channels(d_model)

        # ---- 第 1 步：计算 Q、K、V ----
        # 线性变换：(B, T, C) → (B, T, C)
        Q = self.W_q(x)  # 查询："我在找什么？"
        K = self.W_k(x)  # 键："我有什么特征？"
        V = self.W_v(x)  # 值："我的实际内容是什么？"

        # ---- 第 2 步：计算注意力分数 ----
        # Q·K^T → (B, T, C) @ (B, C, T) = (B, T, T)
        # 每个位置和所有位置计算相似度
        score = Q @ K.transpose(-2, -1)

        # 缩放：除以 √d_k，防止点积值过大
        score = score / math.sqrt(self.d_k)

        # ---- 第 3 步：因果掩码 ----
        # 创建上三角掩码（对角线以上为 True）
        # 例如 T=4 时：
        #   [[False, True,  True,  True ],
        #    [False, False, True,  True ],
        #    [False, False, False, True ],
        #    [False, False, False, False]]
        # True 的位置表示"未来"，需要被遮住
        mask = torch.tril(torch.ones(T, T, device=x.device)) == 0  # 下三角取反=上三角
        score = score.masked_fill(mask, float("-inf"))  # 未来位置设为 -inf

        # ---- 第 4 步：Softmax 归一化 ----
        # -inf 经过 softmax 后变成 0，实现了"看不到未来"
        # 每一行的权重之和 = 1
        attn_weight = F.softmax(score, dim=-1)  # (B, T, T)

        # ---- 第 5 步：加权求和 ----
        # 用注意力权重对 V 加权求和
        # (B, T, T) @ (B, T, C) = (B, T, C)
        output = attn_weight @ V

        return output


class MultiHeadAttention(nn.Module):
    """
    多头自注意力 —— Transformer 实际使用的

    核心思想：把 d_model 维度拆成 num_heads 个子空间，
    每个子空间独立做注意力计算，最后拼接。
    这样不同头可以学到不同类型的关联关系。
    """

    def __init__(self, d_model: int, num_heads: int):
        """
        Args:
            d_model: 模型嵌入维度
            num_heads: 注意力头数（如 4）
                       要求 d_model 能被 num_heads 整除
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度，如 64/4=16

        # 用一个大的线性层同时生成所有头的 Q/K/V，然后拆分
        # 这比创建 num_heads 个小层更高效
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # 输出投影：把多头拼接的结果映射回 d_model 维
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: (batch_size, seq_len, d_model)
        Returns:
            (batch_size, seq_len, d_model)
        """
        B, T, C = x.shape

        # ---- 第 1 步：计算 Q、K、V 并拆分多头 ----
        # (B, T, C) → (B, T, C) → (B, T, num_heads, d_k) → (B, num_heads, T, d_k)
        # view + transpose 把 d_model 维拆成 num_heads × d_k，方便并行计算
        Q = self.W_q(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        # ---- 第 2 步：计算注意力分数 ----
        # (B, num_heads, T, d_k) @ (B, num_heads, d_k, T) = (B, num_heads, T, T)
        score = Q @ K.transpose(-2, -1)
        score = score / math.sqrt(self.d_k)

        # ---- 第 3 步：因果掩码 ----
        mask = torch.tril(torch.ones(T, T, device=x.device)) == 0
        score = score.masked_fill(mask, float("-inf"))

        # ---- 第 4 步：Softmax ----
        attn_weight = F.softmax(score, dim=-1)  # (B, num_heads, T, T)

        # ---- 第 5 步：加权求和 ----
        # (B, num_heads, T, T) @ (B, num_heads, T, d_k) = (B, num_heads, T, d_k)
        out = attn_weight @ V

        # ---- 第 6 步：多头拼接 ----
        # (B, num_heads, T, d_k) → (B, T, num_heads, d_k) → (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # ---- 第 7 步：输出投影 ----
        out = self.W_o(out)  # (B, T, C)

        return out
