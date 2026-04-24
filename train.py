"""
训练脚本 (Training Script)
============================

【原理】
训练语言模型的过程：
1. 准备数据：把文本编码成数字序列，按固定长度切分成训练样本
2. 前向传播：输入 x → 模型 → 预测 logits → 计算损失
3. 反向传播：计算损失对每个参数的梯度
4. 参数更新：用优化器（如 AdamW）沿梯度方向更新参数
5. 重复 2-4 直到损失收敛

【关键概念】
- 损失函数：交叉熵损失 (Cross-Entropy Loss)
  衡量模型预测的概率分布和真实 token 之间的差距
  损失越小 → 模型预测越准

- 优化器：AdamW
  Adam 的改进版，加入权重衰减（L2 正则化）
  自适应学习率 + 动量，是训练 Transformer 的标准选择

- 学习率调度：Warmup + Cosine Decay
  前 warmup_steps 步学习率从 0 线性增到 max_lr（热身）
  之后按余弦曲线衰减到 min_lr（冷却）
  这种策略让训练更稳定

- 梯度裁剪 (Gradient Clipping)
  把梯度的范数限制在 max_norm 以内
  防止梯度爆炸导致训练不稳定
"""

import os
import sys
import time
import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.gpt import GPT
from model.tokenizer import CharTokenizer
from data.prepare_data import prepare_data


# ============================================================
# 数据集类
# ============================================================

class TextDataset(Dataset):
    """
    文本数据集：把长文本切分成固定长度的训练样本

    例如文本 "今天天气真好" ，seq_len=4：
    样本 0: x="今天天气", y="天天气真"
    样本 1: x="天天气真", y="天气真好"
    ...

    每个样本：
      x = text[i : i+seq_len]       （输入：前 seq_len 个 token）
      y = text[i+1 : i+seq_len+1]   （目标：向后偏移一位的 token）
    """

    def __init__(self, data: list[int], seq_len: int):
        """
        Args:
            data:    编码后的完整文本（token ID 列表）
            seq_len: 每个训练样本的序列长度
        """
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        # 能切出多少个不重叠的样本
        # 也可以用滑动窗口（重叠），但这里简单起见用不重叠
        return max(0, (len(self.data) - 1) // self.seq_len)

    def __getitem__(self, idx):
        """
        获取一个训练样本

        Args:
            idx: 样本索引
        Returns:
            x: 输入序列 (seq_len,)
            y: 目标序列 (seq_len,)
        """
        start = idx * self.seq_len
        end = start + self.seq_len

        x = torch.tensor(self.data[start:end], dtype=torch.long)
        y = torch.tensor(self.data[start + 1:end + 1], dtype=torch.long)

        return x, y


# ============================================================
# 学习率调度器
# ============================================================

def get_lr(it: int, warmup_steps: int, max_lr: float, min_lr: float, decay_steps: int) -> float:
    """
    计算当前步数的学习率

    策略：Warmup + Cosine Decay
    - 0 ~ warmup_steps: 线性从 0 增加到 max_lr（热身阶段）
    - warmup_steps ~ decay_steps: 余弦衰减到 min_lr
    - decay_steps 之后: 保持 min_lr

    Args:
        it:          当前训练步数
        warmup_steps: 热身步数
        max_lr:      最大学习率
        min_lr:      最小学习率
        decay_steps: 衰减总步数
    """
    # 热身阶段：线性增长
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps

    # 衰减完毕：保持最小学习率
    if it > decay_steps:
        return min_lr

    # 余弦衰减阶段
    decay_ratio = (it - warmup_steps) / (decay_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


# ============================================================
# 主训练函数
# ============================================================

def train(
    # 数据参数
    use_builtin: bool = True,       # True=中文内置文本, False=尝试下载莎士比亚
    seq_len: int = 64,              # 训练序列长度

    # 模型参数
    d_model: int = 64,              # 嵌入维度
    num_heads: int = 4,             # 注意力头数
    n_layers: int = 4,              # Transformer 层数
    dropout: float = 0.1,           # Dropout

    # 训练参数
    max_epochs: int = 50,           # 最大训练轮数
    batch_size: int = 32,           # 批量大小
    max_lr: float = 3e-4,           # 最大学习率
    min_lr: float = 1e-5,           # 最小学习率
    warmup_steps: int = 100,        # 学习率热身步数
    weight_decay: float = 0.1,      # 权重衰减（L2 正则化）
    max_grad_norm: float = 1.0,     # 梯度裁剪的最大范数

    # 保存参数
    save_dir: str = "checkpoints",  # 模型保存目录
    save_every: int = 10,           # 每隔多少轮保存一次
):
    """
    训练 GPT 模型
    """
    # ---- 设备选择 ----
    # 优先使用 GPU（CUDA），没有则用 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ---- 1. 准备数据 ----
    print("\n===== 准备数据 =====")
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    text = prepare_data(data_dir, use_builtin=use_builtin)
    print(f"文本总长度: {len(text)} 字符")
    print(f"文本前 100 字符: {text[:100]}...")

    # ---- 2. 构建分词器 ----
    print("\n===== 构建分词器 =====")
    tokenizer = CharTokenizer()
    tokenizer.train(text)
    print(f"词表大小: {tokenizer.vocab_size}")
    print(f"词表内容: {''.join(tokenizer.id_to_char[i] for i in range(tokenizer.vocab_size))}")

    # 编码整个文本
    encoded_data = tokenizer.encode(text)
    print(f"编码后长度: {len(encoded_data)} 个 token")

    # ---- 3. 划分训练集和验证集 ----
    # 90% 训练，10% 验证
    split = int(0.9 * len(encoded_data))
    train_data = encoded_data[:split]
    val_data = encoded_data[split:]
    print(f"训练集: {len(train_data)} token, 验证集: {len(val_data)} token")

    # 创建数据集和数据加载器
    train_dataset = TextDataset(train_data, seq_len)
    val_dataset = TextDataset(val_data, seq_len)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    print(f"训练批次数: {len(train_loader)}, 验证批次数: {len(val_loader)}")

    # ---- 4. 创建模型 ----
    print("\n===== 创建模型 =====")
    model = GPT(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        n_layers=n_layers,
        max_seq_len=seq_len,
        dropout=dropout,
    ).to(device)

    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")
    print(f"模型结构:\n{model}")

    # ---- 5. 配置优化器 ----
    # AdamW: Adam + 权重衰减，是训练 Transformer 的标准优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=max_lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.95),  # GPT 论文推荐的 beta 值
    )

    # ---- 6. 训练循环 ----
    print("\n===== 开始训练 =====")
    os.makedirs(save_dir, exist_ok=True)

    # 计算总训练步数（用于学习率调度）
    total_steps = max_epochs * len(train_loader)
    decay_steps = total_steps

    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(device)  # (batch_size, seq_len)
            y = y.to(device)

            # ---- 学习率调度 ----
            lr = get_lr(global_step, warmup_steps, max_lr, min_lr, decay_steps)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            # ---- 前向传播 ----
            logits, loss = model(x, targets=y)

            # ---- 反向传播 ----
            optimizer.zero_grad()     # 清空之前的梯度
            loss.backward()           # 计算梯度

            # ---- 梯度裁剪 ----
            # 防止梯度爆炸：把梯度的 L2 范数限制在 max_grad_norm 以内
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            # ---- 参数更新 ----
            optimizer.step()

            epoch_loss += loss.item()
            global_step += 1

        # 计算平均训练损失
        avg_train_loss = epoch_loss / len(train_loader)

        # ---- 验证 ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                _, loss = model(x, targets=y)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_loader)

        # 计算困惑度 (Perplexity)
        # 困惑度 = exp(交叉熵损失)，表示模型平均在每个位置有多少个"等价选择"
        # 困惑度越低越好（最低为 1，即模型完全确定下一个 token）
        train_ppl = math.exp(avg_train_loss)
        val_ppl = math.exp(avg_val_loss)

        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch+1:3d}/{max_epochs} | "
            f"训练损失: {avg_train_loss:.4f} (困惑度: {train_ppl:.2f}) | "
            f"验证损失: {avg_val_loss:.4f} (困惑度: {val_ppl:.2f}) | "
            f"学习率: {lr:.6f} | "
            f"耗时: {elapsed:.1f}s"
        )

        # ---- 保存最佳模型 ----
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(save_dir, "best_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val_loss,
            }, save_path)
            print(f"  → 保存最佳模型 (验证损失: {avg_val_loss:.4f})")

        # ---- 定期保存检查点 ----
        if (epoch + 1) % save_every == 0:
            save_path = os.path.join(save_dir, f"checkpoint_epoch{epoch+1}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val_loss,
            }, save_path)
            print(f"  → 保存检查点: {save_path}")

    # ---- 训练结束，保存分词器 ----
    tokenizer_path = os.path.join(save_dir, "tokenizer.json")
    tokenizer.save(tokenizer_path)
    print(f"\n训练完成！分词器保存到: {tokenizer_path}")

    # ---- 保存模型配置 ----
    config_path = os.path.join(save_dir, "config.json")
    import json
    config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": d_model,
        "num_heads": num_heads,
        "n_layers": n_layers,
        "max_seq_len": seq_len,
        "dropout": dropout,
    }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"模型配置保存到: {config_path}")

    return model, tokenizer


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="训练最小化 GPT 模型")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=32, help="批量大小")
    parser.add_argument("--lr", type=float, default=3e-4, help="最大学习率")
    parser.add_argument("--d-model", type=int, default=64, help="嵌入维度")
    parser.add_argument("--heads", type=int, default=4, help="注意力头数")
    parser.add_argument("--layers", type=int, default=4, help="Transformer 层数")
    parser.add_argument("--seq-len", type=int, default=64, help="序列长度")
    parser.add_argument("--english", action="store_true", help="使用英文数据（莎士比亚）")
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="保存目录")

    args = parser.parse_args()

    train(
        use_builtin=not args.english,
        seq_len=args.seq_len,
        d_model=args.d_model,
        num_heads=args.heads,
        n_layers=args.layers,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        max_lr=args.lr,
        save_dir=args.save_dir,
    )
