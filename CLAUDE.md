# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A minimal GPT implementation from scratch, designed as an educational project for learning Transformer and attention mechanisms. All code has detailed Chinese comments explaining the principles. The model is small enough (~254K params) to train on CPU in seconds.

## Commands

```bash
# Run all component tests (9 tests covering tokenizer through end-to-end)
python -X utf8 test_model.py

# Train the model (default: 50 epochs, Chinese builtin text)
python -X utf8 train.py --epochs 200 --lr 1e-3

# Generate text from a trained checkpoint
python -X utf8 generate.py --prompt "人工智能" --max-tokens 200 --temperature 0.5

# Train with English data (Shakespeare)
python -X utf8 train.py --english --epochs 100
```

The `-X utf8` flag is required on Windows to avoid GBK encoding errors with Chinese characters and Unicode symbols.

## Architecture

Data flows bottom-up through these layers, each in its own file:

```
model/tokenizer.py  →  model/attention.py  →  model/transformer.py  →  model/gpt.py
   CharTokenizer        MultiHeadAttention     TransformerBlock          GPT
   (text ↔ ids)         (Q·K^T/√d + mask)     (attn + FFN + residual)   (embed + N blocks + lm_head)
```

- **CharTokenizer**: Character-level tokenizer. `train()` builds vocab from text, `encode()`/`decode()` convert between strings and integer lists.
- **MultiHeadAttention**: Scaled dot-product attention with causal mask. `SingleHeadAttention` is also provided for learning purposes.
- **TransformerBlock**: Pre-LN (LayerNorm before sublayer) with residual connections. Two sublayers: attention and feed-forward network (d_model → 4×d_model → d_model).
- **GPT**: Token embedding + positional embedding (learned, summed) → N×TransformerBlock → final LayerNorm → linear lm_head. `forward()` takes `idx` and optional `targets` (returns logits + cross-entropy loss). `generate()` does autoregressive sampling with temperature and top-k.

Key design choice: **Pre-Norm** (LayerNorm before sublayer, not after), matching GPT-2 and later models.

## Training Pipeline

`train.py` orchestrates: `data/prepare_data.py` (builtin Chinese AI text or optional Shakespeare download) → `CharTokenizer.train()` → `TextDataset` (sliding window, x/targets offset by 1) → training loop with AdamW, warmup+cosine LR schedule, gradient clipping.

Checkpoints, tokenizer, and config are saved to `checkpoints/` directory. `generate.py` loads from this directory.

## Docs

`docs/` contains 10 markdown files (00–09) forming a learning curriculum: Transformer basics → attention math → Transformer block → GPT architecture → training → generation → tokenization → usage guide → hands-on experiments.
