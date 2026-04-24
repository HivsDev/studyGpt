"""
推理/生成脚本 (Generation Script)
====================================

【原理】
GPT 推理（生成文本）的过程是自回归的：
1. 给模型一个起始文本（prompt）
2. 模型预测下一个 token 的概率分布
3. 从概率分布中采样一个 token
4. 把新 token 追加到已有文本末尾
5. 重复 2-4 直到达到最大长度或遇到结束符

【生成参数】
- temperature: 控制随机性
  - 低（如 0.5）: 更确定、更保守，适合需要准确性的场景
  - 高（如 1.5）: 更随机、更有创意，适合需要多样性的场景

- top_k: 只从概率最高的 K 个 token 中采样
  - 减少低概率 token 被选中的机会
  - 常用值：40, 50, 100
"""

import os
import sys
import json
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.gpt import GPT
from model.tokenizer import CharTokenizer


def load_model(checkpoint_dir: str, device: torch.device = None):
    """
    加载训练好的模型和分词器

    Args:
        checkpoint_dir: 检查点目录
        device: 计算设备
    Returns:
        model, tokenizer
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载配置
    config_path = os.path.join(checkpoint_dir, "config.json")
    with open(config_path, "r") as f:
        config = json.load(f)

    # 加载分词器
    tokenizer = CharTokenizer()
    tokenizer.load(os.path.join(checkpoint_dir, "tokenizer.json"))

    # 创建模型
    model = GPT(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        n_layers=config["n_layers"],
        max_seq_len=config["max_seq_len"],
        dropout=config.get("dropout", 0.1),
    ).to(device)

    # 加载权重
    checkpoint_path = os.path.join(checkpoint_dir, "best_model.pt")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"模型加载成功！")
    print(f"  验证损失: {checkpoint['val_loss']:.4f}")
    print(f"  词表大小: {tokenizer.vocab_size}")
    print(f"  设备: {device}")

    return model, tokenizer


def generate_text(
    model: GPT,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
    device: torch.device = None,
) -> str:
    """
    生成文本

    Args:
        model: 训练好的 GPT 模型
        tokenizer: 分词器
        prompt: 起始文本
        max_new_tokens: 最大生成 token 数
        temperature: 温度参数
        top_k: Top-K 采样
        device: 计算设备
    Returns:
        生成的完整文本
    """
    if device is None:
        device = next(model.parameters()).device

    # 编码 prompt
    idx = torch.tensor(
        [tokenizer.encode(prompt)], dtype=torch.long, device=device
    )

    # 生成
    output_idx = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )

    # 解码
    output_text = tokenizer.decode(output_idx[0].tolist())
    return output_text


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GPT 文本生成")
    parser.add_argument("--checkpoint", type=str, default="checkpoints", help="检查点目录")
    parser.add_argument("--prompt", type=str, default="人工智能", help="起始文本")
    parser.add_argument("--max-tokens", type=int, default=200, help="最大生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.8, help="温度参数")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K 采样")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(args.checkpoint, device)

    print(f"\n起始文本: '{args.prompt}'")
    print("-" * 60)

    result = generate_text(
        model, tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )

    print(result)
    print("-" * 60)
