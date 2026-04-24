# 04 GPT 模型架构

GPT（Generative Pre-trained Transformer）是 Decoder-Only Transformer 的代表。本章讲解如何把前面的组件组装成完整的 GPT。

---

## 1. GPT 的目标

GPT 的目标非常简单：**给定前面的 token，预测下一个 token**。

```
输入: "今天天气"     → 预测: "真"
输入: "今天天气真"   → 预测: "好"
输入: "今天天气真好"  → 预测: "！"（或结束符）
```

这就是**语言模型**的核心任务。通过预测下一个 token，模型学会了语言的统计规律。

---

## 2. GPT 的完整结构

```
                输入 token IDs: [5, 12, 3, 8]
                       │
                ┌──────┴──────┐
                │ Token       │  把每个 ID 映射为 d_model 维向量
                │ Embedding   │  (离散符号 → 连续向量)
                └──────┬──────┘
                       │
                ┌──────┴──────┐
                │ Position    │  加入位置信息
                │ Embedding   │  "这是第几个 token"
                └──────┬──────┘
                       │  相加
                  Dropout
                       │
            ┌──────────┼──────────┐
            │   Transformer Block 1  │
            │   (Attention + FFN)    │
            └──────────┬──────────┘
                       │
            ┌──────────┼──────────┐
            │   Transformer Block 2  │
            │   (Attention + FFN)    │
            └──────────┬──────────┘
                       │
                      ...
                       │
            ┌──────────┼──────────┐
            │   Transformer Block N  │
            │   (Attention + FFN)    │
            └──────────┬──────────┘
                       │
                LayerNorm
                       │
                ┌──────┴──────┐
                │ Linear      │  映射回词表大小
                │ (lm_head)   │  d_model → vocab_size
                └──────┬──────┘
                       │
                   Logits           每个位置产生 vocab_size 个分数
                       │
                   Softmax          转成概率分布
                       │
                预测下一个 token
```

---

## 3. Token 嵌入（Token Embedding）

### 为什么需要嵌入

模型处理的是数字（token ID），但直接用数字有几个问题：
- ID 的大小没有语义（ID=5 不比 ID=3 "更大"）
- 每个位置只有一个标量，信息量太少
- 无法表示 token 间的相似度

嵌入层把每个 ID 映射为一个 d_model 维的向量：

```
ID 5 → [0.12, -0.34, 0.56, ..., 0.78]    (64维)
ID 12 → [0.91, 0.23, -0.45, ..., 0.67]   (64维)
```

本质是一个查找表（lookup table）：

```python
# model/gpt.py 第 82 行
self.token_embedding = nn.Embedding(vocab_size, d_model)
```

- 参数量：`vocab_size × d_model` = 393 × 64 = 25,152
- 这些参数在训练中不断更新，让相似的 token 有相似的向量

### 直觉

嵌入让每个 token 在高维空间中有一个位置。训练后：
- "猫"和"狗"的向量会比较近（都是动物）
- "猫"和"跑"的向量会比较远（语义不同）

这种相似性是模型自动学到的，不需要人工编码。

---

## 4. 位置嵌入（Position Embedding）

### 为什么需要位置信息

注意力机制本身是**位置无关的**！

考虑两个序列：
```
序列A: "猫 追 老鼠"
序列B: "老鼠 追 猫"
```

对注意力机制来说，如果不加位置信息，这两个序列看起来完全一样——
都是"猫""追""老鼠"三个词，只是排列不同。但语义截然相反！

**必须告诉模型"每个 token 在序列的哪个位置"。**

### GPT 的方案：可学习的位置嵌入

每个位置有一个可学习的 d_model 维向量：

```python
# model/gpt.py 第 87 行
self.position_embedding = nn.Embedding(max_seq_len, d_model)
```

- 位置 0 → 向量 p0
- 位置 1 → 向量 p1
- ...
- 位置 T-1 → 向量 p(T-1)

这些向量在训练中自动学习，不需要手动设计。

### 与 Token 嵌入相加

```python
# model/gpt.py 第 127 行
x = self.embed_dropout(tok_emb + pos_emb)
```

Token 嵌入 + 位置嵌入 = 同时包含语义和位置信息的表示。

> **为什么是相加而不是拼接？** 相加更节省参数，且实验效果相当。直观上，token 嵌入和位置嵌入在不同的"方向"上编码信息，相加后模型可以通过线性变换把它们分离开来。

### 原始 Transformer 的方案：正弦位置编码

原始论文使用固定的正弦/余弦函数生成位置编码，不需要学习。GPT-2 之后普遍使用可学习的位置嵌入，更灵活。

### 位置嵌入的限制

GPT 的位置嵌入有一个硬限制：`max_seq_len`。

- 训练时只学了位置 0 到 max_seq_len-1 的嵌入
- 推理时如果序列超过 max_seq_len，模型就不知道怎么编码了
- 这就是 GPT 的**上下文窗口限制**（如 GPT-4 的 128K token）

本项目 max_seq_len=64，所以最多处理 64 个字符。

---

## 5. 输出头（Language Model Head）

### 是什么

把 Transformer 块的输出（d_model 维）映射回词表大小的 logits：

```python
# model/gpt.py 第 101 行
self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
```

### Logits 和概率

```
logits = lm_head(hidden_state)    # (batch, seq_len, vocab_size)
probs = softmax(logits)            # 转成概率分布
```

- logits 是未归一化的分数
- softmax 把分数变成概率（每个值在 0~1 之间，所有值之和为 1）
- `probs[i]` = 预测下一个 token 是第 i 个 token 的概率

### 权重共享（可选优化）

本项目没有使用，但值得一提：

一些实现让 `lm_head` 和 `token_embedding` 共享权重（因为都是 d_model × vocab_size 的矩阵），可以减少参数量。GPT-2 使用了这种做法。

---

## 6. 前向传播的完整流程

```python
# model/gpt.py forward() 方法

def forward(self, idx, targets=None):
    B, T = idx.shape                    # batch_size, seq_len

    # 1. Token 嵌入
    tok_emb = self.token_embedding(idx)  # (B, T, d_model)

    # 2. 位置嵌入
    pos = torch.arange(0, T)             # [0, 1, 2, ..., T-1]
    pos_emb = self.position_embedding(pos)  # (T, d_model)

    # 3. 相加 + Dropout
    x = self.embed_dropout(tok_emb + pos_emb)  # (B, T, d_model)

    # 4. N 个 Transformer 块
    for block in self.blocks:
        x = block(x)                     # (B, T, d_model)

    # 5. 最终 LayerNorm
    x = self.ln_f(x)                     # (B, T, d_model)

    # 6. 输出头
    logits = self.lm_head(x)             # (B, T, vocab_size)

    # 7. 计算损失（训练时）
    if targets is not None:
        loss = cross_entropy(logits, targets)
        return logits, loss
    return logits
```

### 训练时的数据对齐

训练数据的关键设计——**输入和目标错开一位**：

```
原始文本: "今天天气真好"
输入 x:   "今天天气真"     （位置 0~4）
目标 y:   "天天气真好"     （位置 1~5）
```

这样，模型在每个位置 i 的预测目标就是位置 i+1 的 token：

| 位置 | 模型看到的输入 | 预测目标 |
|------|--------------|---------|
| 0 | 今 | 天 |
| 1 | 今,天 | 天 |
| 2 | 今,天,天 | 气 |
| 3 | 今,天,天,气 | 真 |
| 4 | 今,天,天,气,真 | 好 |

**一次前向传播，所有位置同时训练**——这就是 Transformer 的并行训练优势。

---

## 7. 模型规模对比

| 模型 | d_model | heads | layers | 参数量 |
|------|---------|-------|--------|--------|
| **本项目** | 64 | 4 | 4 | ~254K |
| GPT-2 Small | 768 | 12 | 12 | 117M |
| GPT-2 Medium | 1024 | 16 | 24 | 345M |
| GPT-3 | 12288 | 96 | 96 | 175B |

本项目的模型大约是 GPT-2 Small 的 1/460，但结构和原理完全相同。

---

## 下一步

👉 [05 训练原理](05_训练原理.md) — 模型建好了，怎么让它学会语言？
