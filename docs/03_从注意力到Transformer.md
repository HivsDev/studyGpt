# 03 从注意力到 Transformer

注意力机制是核心零件，但一个完整的 Transformer 块还需要：残差连接、层归一化、前馈网络。本章解释为什么需要它们，以及它们如何配合。

---

## 1. Transformer 块的结构

一个 Transformer 块（也叫 Transformer Layer）的结构如下：

```
输入 x
  │
  ├──→ LayerNorm → Multi-Head Attention → Dropout → (+x) ← 残差连接
  │                                              │
  │                                              ↓
  ├──→ LayerNorm → Feed-Forward Network → Dropout → (+x) ← 残差连接
  │                                              │
  ↓                                              ↓
输出                                             输出
```

用公式表示：

```
x = x + Dropout(Attention(LayerNorm(x)))     ← 第一个子层
x = x + Dropout(FFN(LayerNorm(x)))           ← 第二个子层
```

对应代码（`model/transformer.py` 第 91-93 行）：

```python
x = x + self.attn_dropout(self.attn(self.ln1(x)))  # 注意力子层
x = x + self.ffn_dropout(self.ffn(self.ln2(x)))    # FFN 子层
```

---

## 2. 残差连接（Residual Connection）

### 是什么

残差连接就是把子层的输入直接加到输出上：

```
output = x + sublayer(x)
```

而不是：

```
output = sublayer(x)    ← 没有残差连接
```

### 为什么需要

**问题**：深层网络中，梯度需要经过很多层才能回传到前面的层。每一层都可能让梯度变小（消失）或变大（爆炸），导致前面的层几乎无法更新。

**解决**：残差连接提供了一条"捷径"，梯度可以直接跳过子层回传：

```
梯度回传路径：
  Loss → ... → x_out → (∂/∂x)(x + sublayer(x)) = 1 + ∂sublayer/∂x
                                  ↑
                            至少有一个 1，梯度不会完全消失！
```

### 直觉理解

想象一条路：
- 没有残差连接：必须经过每一层，像走迷宫
- 有残差连接：每层旁边有一条直通的路，如果某层没用，信息可以绕过它

这让模型更容易学习"恒等映射"——如果某一层不需要变换，它可以学会让 `sublayer(x) ≈ 0`，则 `output = x + 0 = x`。

### 在本项目中的体现

每个 Transformer 块有两个残差连接：

```python
# model/transformer.py
x = x + self.attn_dropout(self.attn(self.ln1(x)))  # 第一个残差
x = x + self.ffn_dropout(self.ffn(self.ln2(x)))    # 第二个残差
```

---

## 3. 层归一化（Layer Normalization）

### 是什么

对每个样本的特征维度做归一化，使其均值为 0、方差为 1：

```
LayerNorm(x) = (x - mean) / std × γ + β
```

其中 `mean` 和 `std` 是该样本在特征维度上的均值和标准差，`γ` 和 `β` 是可学习参数。

### 为什么需要

**问题**：训练过程中，每一层的输入分布会随着前面层的参数更新而变化（Internal Covariate Shift），导致训练不稳定。

**解决**：LayerNorm 稳定了每一层的输入分布，让训练更稳定、收敛更快。

### LayerNorm vs BatchNorm

| 特性 | Batch Norm | Layer Norm |
|------|-----------|-----------|
| 归一化维度 | 在 batch 维度上 | 在特征维度上 |
| 依赖 batch 大小 | 是（小 batch 效果差） | 否 |
| 适合序列模型 | 否（序列长度不同） | 是 |
| 推理时行为 | 需要保存训练统计量 | 不需要 |

Transformer 使用 LayerNorm，因为它不依赖 batch 大小，且适合变长序列。

### Pre-Norm vs Post-Norm

| 方式 | 公式 | 特点 |
|------|------|------|
| Post-Norm（原始论文） | `output = LayerNorm(x + sublayer(x))` | 训练不稳定，需要 warmup |
| Pre-Norm（GPT-2 及之后） | `output = x + sublayer(LayerNorm(x))` | 训练更稳定 |

**本项目使用 Pre-Norm**，这是当前主流做法。

---

## 4. 前馈网络（Feed-Forward Network）

### 是什么

对每个位置独立地做两次线性变换 + 激活函数：

```
FFN(x) = ReLU(x · W1 + b1) · W2 + b2
```

对应代码（`model/transformer.py` 第 58-65 行）：

```python
self.net = nn.Sequential(
    nn.Linear(d_model, d_ff),  # 升维：64 → 256
    nn.ReLU(),                  # 激活：引入非线性
    nn.Linear(d_ff, d_model),  # 降维：256 → 64
)
```

### 注意力和 FFN 的分工

| 组件 | 负责什么 | 操作范围 |
|------|---------|---------|
| 注意力 | **位置间交互**——让不同位置的信息流动 | 跨位置 |
| FFN | **特征变换**——对每个位置独立做非线性变换 | 单个位置 |

**类比**：
- 注意力 = "通信"：各个位置交换信息
- FFN = "思考"：每个位置根据收到的信息独立处理

### 为什么中间维度是 4 倍？

```
d_ff = 4 × d_model    (64 → 256 → 64)
```

这是经验设定。升维到 4 倍增加了中间表示的容量，让模型有更多"思考空间"。降维回原尺寸是为了和残差连接匹配（`x + FFN(x)` 要求维度相同）。

### 为什么用 ReLU？

ReLU（Rectified Linear Unit）是最简单的激活函数：

```
ReLU(x) = max(0, x)
```

- 非线性：没有激活函数，多层线性变换等价于一层
- 稀疏性：负值变 0，减少参数间耦合
- 简单高效：计算量极小

> 注：现代大模型（如 GPT-4、LLaMA）多使用 GELU 或 SwiGLU 激活函数，本项目用 ReLU 是为了简单。

---

## 5. Dropout

### 是什么

训练时随机将一部分神经元的输出设为 0：

```
Dropout(0.1) 表示每个输出有 10% 的概率被设为 0
其余输出乘以 1/(1-0.1) ≈ 1.11 以保持期望值不变
```

### 为什么需要

防止过拟合——模型不能过度依赖任何一个神经元，必须学到更鲁棒的特征。

### 在本项目中的位置

```python
# model/transformer.py
self.attn_dropout = nn.Dropout(dropout)   # 注意力输出后
self.ffn_dropout = nn.Dropout(dropout)     # FFN 输出后

# model/gpt.py
self.embed_dropout = nn.Dropout(dropout)   # 嵌入后
```

**注意**：推理时 Dropout 自动关闭（`model.eval()` 时）。

---

## 6. 完整数据流

假设输入是一个 4 token 的序列，d_model=64，num_heads=4：

```
输入: [token_id=5, token_id=12, token_id=3, token_id=8]
      形状: (1, 4)

Step 1: Token Embedding
      (1, 4) → (1, 4, 64)     每个token变成64维向量

Step 2: + Position Embedding
      (1, 4, 64) + (4, 64) → (1, 4, 64)    加入位置信息

Step 3: Transformer Block × 4（重复4次）
  ┌─────────────────────────────────────────┐
  │ LayerNorm: (1,4,64) → (1,4,64)         │
  │ MultiHeadAttention:                      │
  │   Q,K,V: (1,4,64) → (1,4,4,16)         │
  │   Q·K^T: (1,4,4,16)×(1,4,4,16)         │
  │         → (1,4,4,4)  ← 4×4注意力矩阵    │
  │   softmax → weights                     │
  │   weights·V → (1,4,4,16)               │
  │   concat → (1,4,64)                     │
  │   output projection → (1,4,64)          │
  │ + 残差连接                               │
  │                                          │
  │ LayerNorm → FFN(64→256→64) → + 残差连接  │
  └─────────────────────────────────────────┘

Step 4: 最终 LayerNorm
      (1, 4, 64) → (1, 4, 64)

Step 5: 输出头（Linear 64→vocab_size）
      (1, 4, 64) → (1, 4, vocab_size)     每个位置预测下一个token
```

---

## 7. 为什么要堆叠多层？

单层 Transformer 只能捕获"局部"和"一阶"的关联关系。堆叠多层后：
- 浅层：学习局部模式（相邻词的搭配）
- 深层：学习全局模式（长距离依赖、复杂语义）

每一层都在前一层的输出上进一步提炼信息，逐层抽象。

本项目使用 4 层（`n_layers=4`），GPT-2 小模型 12 层，GPT-3 96 层。

---

## 下一步

👉 [04 GPT 模型架构](04_GPT模型架构.md) — 把 Transformer 块组装成完整的 GPT
