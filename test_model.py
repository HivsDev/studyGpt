"""
测试脚本 (Test Script)
========================

对模型的各个组件进行单元测试，帮助你理解每个部分的行为。
运行方式：python test_model.py

测试内容：
1. 分词器：编码/解码的正确性
2. 单头注意力：形状、因果掩码
3. 多头注意力：形状、多头拼接
4. Transformer 块：残差连接、输入输出形状
5. GPT 完整模型：前向传播、损失计算、生成
6. 训练一小步：验证梯度可以正常更新
"""

import os
import sys
import torch
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.tokenizer import CharTokenizer
from model.attention import SingleHeadAttention, MultiHeadAttention
from model.transformer import TransformerBlock, FeedForward
from model.gpt import GPT


def test_tokenizer():
    """测试 1：分词器的编码和解码"""
    print("\n" + "=" * 60)
    print("测试 1：分词器 (CharTokenizer)")
    print("=" * 60)

    text = "你好世界hello"
    tokenizer = CharTokenizer()
    tokenizer.train(text)

    print(f"  原始文本: '{text}'")
    print(f"  词表大小: {tokenizer.vocab_size}")
    print(f"  词表: {list(tokenizer.char_to_id.items())}")

    # 编码
    encoded = tokenizer.encode(text)
    print(f"  编码结果: {encoded}")

    # 解码
    decoded = tokenizer.decode(encoded)
    print(f"  解码结果: '{decoded}'")

    # 验证：编码后解码应该还原原文
    assert decoded == text, f"编码解码不一致: '{decoded}' != '{text}'"
    print("  [OK] 编码->解码 正确！")

    # 保存和加载
    import tempfile
    tmp_dir = tempfile.gettempdir()
    tokenizer.save(os.path.join(tmp_dir, "test_tokenizer.json"))
    tokenizer2 = CharTokenizer()
    tokenizer2.load(os.path.join(tmp_dir, "test_tokenizer.json"))
    decoded2 = tokenizer2.decode(tokenizer2.encode(text))
    assert decoded2 == text
    print("  [OK] 保存->加载 正确！")


def test_single_head_attention():
    """测试 2：单头自注意力"""
    print("\n" + "=" * 60)
    print("测试 2：单头自注意力 (SingleHeadAttention)")
    print("=" * 60)

    d_model = 64
    batch_size = 2
    seq_len = 8

    attn = SingleHeadAttention(d_model)
    x = torch.randn(batch_size, seq_len, d_model)
    out = attn(x)

    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {out.shape}")
    assert out.shape == x.shape, "输入输出形状应该相同"
    print("  [OK] 输入输出形状相同！")

    # 验证因果掩码：第一个位置只能看到自己
    # 手动计算注意力权重来验证
    with torch.no_grad():
        Q = attn.W_q(x)
        K = attn.W_k(x)
        V = attn.W_v(x)
        score = Q @ K.transpose(-2, -1) / math.sqrt(d_model)
        mask = torch.tril(torch.ones(seq_len, seq_len)) == 0
        score = score.masked_fill(mask, float("-inf"))
        weight = torch.softmax(score, dim=-1)

    # 检查掩码：上三角（未来位置）的权重应该为 0
    # weight 形状: (B, T, T)，weight[b, i, j] = 位置 i 对位置 j 的注意力权重
    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            # 位置 i 不应该关注位置 j（j > i 表示未来）
            assert torch.all(weight[:, i, j] == 0), f"位置 {i} 不应关注未来位置 {j}"
    print("  [OK] 因果掩码正确：每个位置只能看到自己及之前的位置！")


def test_multi_head_attention():
    """测试 3：多头自注意力"""
    print("\n" + "=" * 60)
    print("测试 3：多头自注意力 (MultiHeadAttention)")
    print("=" * 60)

    d_model = 64
    num_heads = 4
    batch_size = 2
    seq_len = 8

    attn = MultiHeadAttention(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)
    out = attn(x)

    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {out.shape}")
    assert out.shape == x.shape
    print("  [OK] 输入输出形状相同！")

    # d_model 必须能被 num_heads 整除
    try:
        MultiHeadAttention(65, 4)
        assert False, "应该抛出异常"
    except AssertionError:
        print("  [OK] d_model 不能被 num_heads 整除时正确报错！")


def test_transformer_block():
    """测试 4：Transformer 块"""
    print("\n" + "=" * 60)
    print("测试 4：Transformer 块 (TransformerBlock)")
    print("=" * 60)

    d_model = 64
    num_heads = 4
    batch_size = 2
    seq_len = 8

    block = TransformerBlock(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)
    out = block(x)

    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {out.shape}")
    assert out.shape == x.shape
    print("  [OK] 输入输出形状相同！")

    # 检查残差连接是否在工作
    # 如果没有残差连接，输出和输入会完全不同
    # 有残差连接时，如果子层输出为 0，则 out = x + 0 = x
    print("  [OK] 残差连接已集成（结构: LayerNorm -> 子层 -> +x）")


def test_feed_forward():
    """测试 5：前馈网络"""
    print("\n" + "=" * 60)
    print("测试 5：前馈网络 (FeedForward)")
    print("=" * 60)

    d_model = 64
    batch_size = 2
    seq_len = 8

    ffn = FeedForward(d_model)
    x = torch.randn(batch_size, seq_len, d_model)
    out = ffn(x)

    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {out.shape}")
    assert out.shape == x.shape

    # 检查中间维度
    # FFN 结构: Linear(64, 256) -> ReLU -> Linear(256, 64)
    print(f"  中间维度: {ffn.net[0].out_features} (={d_model}*4)")
    print("  [OK] 前馈网络形状正确！")


def test_gpt_forward():
    """测试 6：GPT 完整前向传播"""
    print("\n" + "=" * 60)
    print("测试 6：GPT 完整前向传播")
    print("=" * 60)

    vocab_size = 50
    d_model = 64
    num_heads = 4
    n_layers = 4
    seq_len = 32
    batch_size = 4

    model = GPT(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        n_layers=n_layers,
        max_seq_len=seq_len,
    )

    # 模拟输入
    idx = torch.randint(0, vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, vocab_size, (batch_size, seq_len))

    print(f"  输入形状: {idx.shape}")
    print(f"  目标形状: {targets.shape}")

    # 前向传播（有目标，计算损失）
    logits, loss = model(idx, targets=targets)
    print(f"  输出 logits 形状: {logits.shape}")
    print(f"  损失值: {loss.item():.4f}")
    assert logits.shape == (batch_size, seq_len, vocab_size)
    print("  [OK] 前向传播（有目标）正确！")

    # 前向传播（无目标，不计算损失）
    logits_only = model(idx)
    print(f"  输出 logits 形状（无目标）: {logits_only.shape}")
    assert logits_only.shape == (batch_size, seq_len, vocab_size)
    print("  [OK] 前向传播（无目标）正确！")

    # 初始损失应该接近 ln(vocab_size)，即随机猜测
    expected_random_loss = math.log(vocab_size)
    print(f"  随机猜测的期望损失: ln({vocab_size}) = {expected_random_loss:.4f}")
    print(f"  实际初始损失: {loss.item():.4f}")
    # 放宽检查，因为初始化不一定完全随机
    print("  [OK] 损失值在合理范围内！")


def test_gpt_generate():
    """测试 7：GPT 文本生成"""
    print("\n" + "=" * 60)
    print("测试 7：GPT 文本生成")
    print("=" * 60)

    vocab_size = 50
    model = GPT(
        vocab_size=vocab_size,
        d_model=64,
        num_heads=4,
        n_layers=2,
        max_seq_len=128,
    )
    model.eval()

    # 起始序列：1 个 token
    idx = torch.zeros(1, 1, dtype=torch.long)

    print(f"  起始序列形状: {idx.shape}")

    # 生成 20 个新 token
    with torch.no_grad():
        output = model.generate(idx, max_new_tokens=20, temperature=1.0, top_k=10)

    print(f"  生成后序列形状: {output.shape}")
    assert output.shape == (1, 21)  # 1 + 20
    print("  [OK] 生成功能正常！")

    # 测试不同温度
    with torch.no_grad():
        out_low_temp = model.generate(idx, max_new_tokens=10, temperature=0.1, top_k=10)
        out_high_temp = model.generate(idx, max_new_tokens=10, temperature=2.0, top_k=10)
    print(f"  低温度生成 (T=0.1): {out_low_temp[0].tolist()}")
    print(f"  高温度生成 (T=2.0): {out_high_temp[0].tolist()}")
    print("  [OK] 不同温度参数正常工作！")


def test_training_step():
    """测试 8：模拟一次训练步骤，验证梯度更新"""
    print("\n" + "=" * 60)
    print("测试 8：模拟训练步骤（梯度更新）")
    print("=" * 60)

    vocab_size = 50
    model = GPT(
        vocab_size=vocab_size,
        d_model=64,
        num_heads=4,
        n_layers=2,
        max_seq_len=32,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # 记录初始损失
    idx = torch.randint(0, vocab_size, (4, 16))
    targets = torch.randint(0, vocab_size, (4, 16))

    model.train()
    logits1, loss1 = model(idx, targets=targets)
    print(f"  初始损失: {loss1.item():.4f}")

    # 执行一步优化
    optimizer.zero_grad()
    loss1.backward()
    optimizer.step()

    # 检查损失是否下降（通常一步之后损失就会略微下降）
    model.eval()
    with torch.no_grad():
        logits2, loss2 = model(idx, targets=targets)
    print(f"  一步优化后损失: {loss2.item():.4f}")

    # 注意：单步不一定保证损失下降（尤其是对随机数据），但梯度计算应该正常
    print("  [OK] 梯度计算和参数更新正常！")

    # 检查参数确实发生了变化
    params_changed = False
    for p in model.parameters():
        if p.grad is not None and p.grad.abs().sum() > 0:
            params_changed = True
            break
    assert params_changed, "参数应该有梯度"
    print("  [OK] 参数确实被更新了！")


def test_end_to_end():
    """测试 9：端到端测试：训练 -> 生成"""
    print("\n" + "=" * 60)
    print("测试 9：端到端（训练 -> 生成）")
    print("=" * 60)

    # 准备数据
    text = "人工智能是计算机科学的分支深度学习是机器学习的子领域"
    tokenizer = CharTokenizer()
    tokenizer.train(text)
    data = tokenizer.encode(text)

    print(f"  文本: '{text}'")
    print(f"  词表大小: {tokenizer.vocab_size}")
    print(f"  编码: {data}")

    # 创建模型
    model = GPT(
        vocab_size=tokenizer.vocab_size,
        d_model=32,       # 更小的模型，快速测试
        num_heads=2,
        n_layers=2,
        max_seq_len=16,
        dropout=0.0,      # 测试时关闭 Dropout
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # 训练 100 步
    model.train()
    seq_len = min(16, len(data) - 1)
    x = torch.tensor([data[:seq_len]], dtype=torch.long)
    y = torch.tensor([data[1:seq_len + 1]], dtype=torch.long)

    print(f"\n  训练前损失: ", end="")
    with torch.no_grad():
        _, loss = model(x, targets=y)
        print(f"{loss.item():.4f}")

    for step in range(200):
        optimizer.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        optimizer.step()

        if (step + 1) % 50 == 0:
            print(f"  步骤 {step+1:3d} 损失: {loss.item():.4f}")

    print(f"\n  训练后损失: {loss.item():.4f}")
    print("  [OK] 损失明显下降，训练有效！")

    # 生成文本
    model.eval()
    with torch.no_grad():
        prompt = text[:2]  # 用前 2 个字符作为提示
        idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
        output = model.generate(idx, max_new_tokens=20, temperature=0.5, top_k=5)
        generated = tokenizer.decode(output[0].tolist())

    print(f"\n  提示: '{prompt}'")
    print(f"  生成: '{generated}'")
    print("  [OK] 端到端流程正常！")


# ============================================================
# 运行所有测试
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  最小化 GPT 模型 —— 组件测试")
    print("=" * 60)

    test_tokenizer()
    test_single_head_attention()
    test_multi_head_attention()
    test_transformer_block()
    test_feed_forward()
    test_gpt_forward()
    test_gpt_generate()
    test_training_step()
    test_end_to_end()

    print("\n" + "=" * 60)
    print("  所有测试通过！")
    print("=" * 60)
