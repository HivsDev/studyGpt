"""
GPT 模型 (Generative Pre-trained Transformer)
================================================

【原理】
GPT 的目标非常简单：给定前面的 token，预测下一个 token

    输入:  "今天天气"  →  模型  →  输出: "真"
    输入:  "今天天气真" →  模型  →  输出: "好"

这是一个 **语言模型** (Language Model)，通过大量文本训练，
模型学会了语言的统计规律，从而能够"续写"文本。

完整 GPT 的结构：
  1. Token Embedding（词嵌入）：把 token ID 变成向量
  2. Position Embedding（位置嵌入）：告诉模型每个 token 的位置
  3. N 个 Transformer Block：核心计算
  4. LayerNorm + 输出头：把最终隐藏状态映射回词表大小的概率分布

【关键概念】
  - Token Embedding：离散的 token ID → 连续的向量表示
    例如：token_id=5 → 一个 64 维的浮点向量
    这让模型可以用连续空间来表示离散的符号

  - Position Embedding：Transformer 本身没有顺序概念！
    同一句话打乱顺序，注意力机制看到的是相同的集合。
    所以需要额外加入位置信息，告诉模型"第几个 token"。
    GPT 使用可学习的位置嵌入（每个位置有一个可训练的向量）。

  - 输出头：把 d_model 维的隐藏状态映射成 vocab_size 维的 logits
    然后用 softmax 转成概率分布，选择概率最高的 token 作为预测

【训练 vs 推理】
  训练时：输入整段文本，每个位置同时预测下一个 token（并行高效）
  推理时：自回归生成，每次根据已生成的 token 预测下一个，逐步追加
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.transformer import TransformerBlock


class GPT(nn.Module):
    """
    最小化 GPT 模型

    结构：
      Token Embedding
        + Position Embedding
        → N × TransformerBlock
        → LayerNorm
        → Linear (输出头)
    """

    def __init__(
        self,
        vocab_size: int,    # 词表大小（分词器决定）
        d_model: int = 64,  # 嵌入维度（模型有多"宽"）
        num_heads: int = 4, # 注意力头数
        n_layers: int = 4,  # Transformer 块数（模型有多"深"）
        max_seq_len: int = 256,  # 最大序列长度
        dropout: float = 0.1,    # Dropout 比率
    ):
        """
        Args:
            vocab_size:  词表大小，由分词器决定
            d_model:     嵌入维度，模型的"宽度"
                         越大模型容量越大，但计算量也越大
            num_heads:   注意力头数
                         d_model 必须能被 num_heads 整除
            n_layers:    Transformer 块的层数
                         越深模型越强，但越难训练
            max_seq_len: 最大支持的序列长度
                         超过这个长度的输入会被截断
            dropout:     Dropout 比率，防止过拟合
        """
        super().__init__()

        # 保存配置，推理时需要
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len

        # ---- 1. Token Embedding（词嵌入）----
        # nn.Embedding(vocab_size, d_model) 创建一个查找表
        # 输入 token ID，输出对应的 d_model 维向量
        # 例如：token_id=5 → embedding_table[5]（一个 64 维向量）
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # ---- 2. Position Embedding（位置嵌入）----
        # 每个位置（0, 1, 2, ...）有一个可学习的 d_model 维向量
        # 让模型知道"这是第几个 token"
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        # Dropout：嵌入后随机丢弃部分值
        self.embed_dropout = nn.Dropout(dropout)

        # ---- 3. Transformer 块 ----
        # 多层 Transformer 块堆叠
        # 每层做：注意力 → FFN，带残差连接和层归一化
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, dropout)
            for _ in range(n_layers)
        ])

        # ---- 4. 最终的 LayerNorm ----
        self.ln_f = nn.LayerNorm(d_model)

        # ---- 5. 输出头 ----
        # 把 d_model 维的隐藏状态映射成 vocab_size 维的 logits
        # logits[i] 表示"下一个 token 是 i"的原始分数
        # softmax 后变成概率分布
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # ---- 权重初始化 ----
        # 好的初始化可以加速训练收敛
        self._init_weights()

    def _init_weights(self):
        """
        权重初始化

        使用正态分布 N(0, 0.02) 初始化线性层和嵌入层
        这是 GPT-2 论文中使用的初始化方式
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """
        前向传播

        Args:
            idx:     输入 token ID，形状 (batch_size, seq_len)
            targets: 目标 token ID，形状 (batch_size, seq_len)
                     训练时提供，用于计算损失
                     推理时为 None

        Returns:
            如果提供 targets: (logits, loss)
            否则: logits
                logits 形状: (batch_size, seq_len, vocab_size)
        """
        B, T = idx.shape  # B=batch_size, T=seq_len

        # 确保序列长度不超过最大值
        assert T <= self.max_seq_len, f"序列长度 {T} 超过最大值 {self.max_seq_len}"

        # ---- 1. Token Embedding ----
        # (B, T) → (B, T, d_model)
        # 把每个 token ID 变成 d_model 维的向量
        tok_emb = self.token_embedding(idx)

        # ---- 2. Position Embedding ----
        # 生成位置索引 [0, 1, 2, ..., T-1]
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)  # (T,)
        # (T,) → (T, d_model) → 广播到 (B, T, d_model)
        pos_emb = self.position_embedding(pos)

        # ---- 3. 嵌入相加 + Dropout ----
        # Token 嵌入 + 位置嵌入 = 包含语义和位置信息的表示
        x = self.embed_dropout(tok_emb + pos_emb)

        # ---- 4. 通过 Transformer 块 ----
        for block in self.blocks:
            x = block(x)

        # ---- 5. 最终 LayerNorm ----
        x = self.ln_f(x)

        # ---- 6. 输出头：映射到词表大小 ----
        # (B, T, d_model) → (B, T, vocab_size)
        logits = self.lm_head(x)

        # ---- 7. 计算损失（训练时）----
        if targets is not None:
            # 交叉熵损失：衡量预测概率分布和真实 token 的差距
            # reshape 是因为 cross_entropy 需要 (N, C) 的输入
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),  # (B*T, vocab_size)
                targets.view(-1),                    # (B*T,)
            )
            return logits, loss

        return logits

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int = None):
        """
        自回归生成文本

        原理：
          1. 给定当前序列 idx，模型预测下一个 token 的概率分布
          2. 从概率分布中采样一个 token
          3. 把新 token 追加到序列末尾
          4. 重复 max_new_tokens 次

        Args:
            idx:              初始 token 序列，形状 (batch_size, cur_seq_len)
            max_new_tokens:   要生成的新 token 数量
            temperature:      温度参数，控制随机性
                              temperature → 0: 几乎确定性（总选概率最高的）
                              temperature = 1: 正常采样
                              temperature → ∞: 越随机（趋向均匀分布）
            top_k:            Top-K 采样，只从概率最高的 K 个 token 中采样
                              设为 None 则不限制

        Returns:
            生成的完整序列，形状 (batch_size, cur_seq_len + max_new_tokens)
        """
        # 设置为评估模式（关闭 Dropout 等）
        self.eval()

        for _ in range(max_new_tokens):
            # 如果序列太长，截断到最大长度
            # 这是 GPT 的一个限制：不能处理超过 max_seq_len 的序列
            idx_cond = idx if idx.size(1) <= self.max_seq_len else idx[:, -self.max_seq_len:]

            # 前向传播，获取最后一个位置的 logits
            logits = self(idx_cond)  # (B, T, vocab_size)
            logits = logits[:, -1, :]  # 只取最后一个位置: (B, vocab_size)

            # 温度缩放
            # logits / temperature → 改变概率分布的"尖锐程度"
            # temperature < 1: 让高概率的更高（更确定）
            # temperature > 1: 让分布更平坦（更随机）
            logits = logits / temperature

            # Top-K 采样
            if top_k is not None:
                # 只保留概率最高的 K 个 token，其余设为 -inf
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Softmax 转成概率分布
            probs = F.softmax(logits, dim=-1)  # (B, vocab_size)

            # 从概率分布中采样一个 token
            # torch.multinomial 按概率随机采样
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # 追加到序列末尾
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)

        return idx
