# mini-gpt 🤖

从零手写一个最小化的 GPT，帮你理解 Transformer 和注意力机制的核心原理。

> **核心理念**：用最少的代码说清楚原理，每一行都有详细中文注释，CPU 即可运行。

## ✨ 特性

- **纯手写实现**：不依赖任何高层框架，从分词器到生成全部自己写
- **逐行中文注释**：每个模块都有原理讲解 + 公式推导 + 代码对应
- **CPU 即可训练**：~254K 参数，200 轮训练约 20 秒
- **配套学习文档**：10 篇从零到一的教程 + 9 个动手实验
- **完整训练流程**：数据准备 → 训练 → 保存 → 加载 → 生成，开箱即用

## 🚀 快速开始

### 安装依赖

```bash
pip install torch
```

### 运行测试

```bash
python test_model.py
```

### 训练模型

```bash
# 使用内置中文 AI 文本训练
python train.py --epochs 200 --lr 1e-3

# 使用英文莎士比亚文本训练
python train.py --english --epochs 100
```

### 生成文本

```bash
python generate.py --prompt "人工智能" --max-tokens 200 --temperature 0.5
```

<details>
<summary>Windows 用户注意</summary>

Windows 终端可能出现编码错误，需加 `-X utf8` 参数：

```bash
python -X utf8 train.py --epochs 200
python -X utf8 generate.py --prompt "人工智能"
python -X utf8 test_model.py
```

</details>

## 📐 模型架构

```
输入 token IDs
      │
 Token Embedding (词嵌入：ID → 向量)
 + Position Embedding (位置嵌入：加入位置信息)
      │
 ┌────────────────────────┐
 │   Transformer Block    │  × N 层
 │  ┌──────────────────┐  │
 │  │ LayerNorm        │  │
 │  │ Multi-Head Attn  │  │  ← 核心注意力机制
 │  │ + Residual       │  │  ← 残差连接
 │  ├──────────────────┤  │
 │  │ LayerNorm        │  │
 │  │ Feed-Forward     │  │  ← 前馈网络 (64→256→64)
 │  │ + Residual       │  │
 │  └──────────────────┘  │
 └────────────────────────┘
      │
 LayerNorm → Linear (输出头)
      │
   Logits (预测下一个 token 的概率)
```

| 组件 | 文件 | 做什么 |
|------|------|--------|
| CharTokenizer | `model/tokenizer.py` | 文本 ↔ 数字 ID |
| MultiHeadAttention | `model/attention.py` | Q·K^T/√d + 因果掩码 → 加权 V |
| TransformerBlock | `model/transformer.py` | 注意力 + FFN + 残差 + LayerNorm |
| GPT | `model/gpt.py` | 嵌入 + N 层 Transformer + 输出头 |

**注意力机制核心公式**：

```
Attention(Q, K, V) = softmax(Q·K^T / √d_k + Mask) · V
```

## 📁 项目结构

```
├── model/                    # 模型核心代码
│   ├── tokenizer.py          #   字符级分词器
│   ├── attention.py          #   注意力机制（单头 + 多头）
│   ├── transformer.py        #   Transformer 块
│   └── gpt.py                #   完整 GPT 模型
├── data/
│   └── prepare_data.py       #   数据准备（内置中文 / 可选下载莎士比亚）
├── docs/                     # 学习文档（10 篇教程）
├── train.py                  # 训练脚本
├── generate.py               # 推理/生成脚本
├── test_model.py             # 9 项组件测试
└── checkpoints/              # 训练保存的模型权重
```

## 📚 学习文档

`docs/` 目录下有完整的中文学习教程，建议按顺序阅读：

| 序号 | 文档 | 内容 |
|:----:|------|------|
| 00 | [学习指南](docs/00_学习指南.md) | 阅读顺序、学习方法、术语表 |
| 01 | [什么是Transformer](docs/01_什么是Transformer.md) | 背景、动机、核心思想 |
| 02 | [注意力机制详解](docs/02_注意力机制详解.md) | Q/K/V、6步计算、因果掩码、多头 |
| 03 | [从注意力到Transformer](docs/03_从注意力到Transformer.md) | 残差连接、LayerNorm、FFN |
| 04 | [GPT模型架构](docs/04_GPT模型架构.md) | 嵌入层、位置编码、输出头 |
| 05 | [训练原理](docs/05_训练原理.md) | 交叉熵、AdamW、学习率调度 |
| 06 | [推理与生成](docs/06_推理与生成.md) | 自回归生成、温度、Top-K |
| 07 | [分词器原理](docs/07_分词器原理.md) | 字符级/词级/子词级对比 |
| 08 | [项目使用说明](docs/08_项目使用说明.md) | 完整使用指南 |
| 09 | [动手实验](docs/09_动手实验.md) | 9 个实验，从手算注意力到从零实现 |

**如果时间有限，重点读 02（注意力机制）**——这是理解 Transformer 最重要的部分。

## 🧪 动手实验

`docs/09_动手实验.md` 提供了 9 个由浅入深的实验：

1. 观察分词器行为
2. 手动计算注意力权重
3. 验证因果掩码的效果
4. 观察残差连接
5. 观察学习率调度曲线
6. 调整温度和 Top-K 生成文本
7. 扩大数据集和模型
8. 可视化注意力权重矩阵
9. 从零实现一个更小的 GPT（约 80 行代码）

## ⚙️ 参数说明

### 训练参数

```bash
python train.py \
    --epochs 200 \        # 训练轮数
    --batch-size 32 \     # 批量大小
    --lr 1e-3 \           # 最大学习率
    --d-model 64 \        # 嵌入维度
    --heads 4 \           # 注意力头数
    --layers 4 \          # Transformer 层数
    --seq-len 64 \        # 序列长度
    --english             # 使用英文数据
```

### 生成参数

```bash
python generate.py \
    --prompt "人工智能" \  # 起始文本
    --max-tokens 200 \    # 生成 token 数
    --temperature 0.5 \   # 温度（越高越随机）
    --top-k 40            # Top-K 采样
```

## 🔧 扩展建议

| 想要... | 做法 |
|---------|------|
| 更好的生成质量 | 准备 10MB+ 文本数据，增大模型 |
| 更大的模型 | `--d-model 256 --heads 8 --layers 8` |
| GPU 训练 | 安装 CUDA 版 PyTorch，代码自动检测 |
| 学习 BPE 分词 | 尝试 [tiktoken](https://github.com/openai/tiktoken) |
| 更完整的实现 | 参考 [nanoGPT](https://github.com/karpathy/nanoGPT) |

## 🙏 致谢

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Transformer 原始论文
- [nanoGPT](https://github.com/karpathy/nanoGPT) — Andrej Karpathy 的最小 GPT 实现
- [Let's build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) — Karpathy 的视频教程

## 📄 License

MIT
