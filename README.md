# MiniLLaMA from Scratch

[![CI](https://github.com/xierhk/mini-llama-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/xierhk/mini-llama-from-scratch/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

一个**完全基于底层 `torch.nn.Parameter` 与 `torch.optim.Optimizer` 从零手写实现**的现代 LLaMA 风格大语言模型预训练与推理解码框架——不调用 `nn.Linear`、`nn.LayerNorm`、`nn.MultiheadAttention`、`F.cross_entropy` 或现成 `torch.optim.AdamW` 黑盒算子，打通从**原始文本多进程 BPE 分词训练 → 高速编码 → 零拷贝 `memmap` 数据流 → 单卡/多卡 DDP 预训练 → Top-p 自回归生成**的完整全栈链路。

> **A clean, hackable, zero-black-box PyTorch implementation of a modern LLaMA-style Decoder-Only Transformer LM** — covering Byte-Level BPE training & 11.4x accelerated tokenization, Pre-RMSNorm, RoPE, SwiGLU, decoupled AdamW, `torchrun` DDP pretraining, and Nucleus (Top-p) decoding.

---

## 核心亮点 (Key Highlights)

- **零黑盒手写现代 LLaMA 架构 (`minillama/model/`)**
  - **Pre-RMSNorm**：FP32 均方根累加防半精度溢出，保持残差主干梯度直通。
  - **RoPE 旋转位置编码**：仅作用于多头注意力的 $Q, K$（不污染 $V$），使用非持久化缓存 Buffer（不冗余写入 Checkpoint）。
  - **SwiGLU 门控前馈网络**：无偏置三矩阵门控结构 $W_2(\text{SiLU}(W_1 x) \odot W_3 x)$，自动按 $\approx \frac{8}{3} d_{\text{model}}$ 对齐 64 倍数以贴合 GPU Tensor Core。
  - **数值安全算子**：基于 Max-Shift 的 `safe_softmax` 与基于 LogSumExp 恒等式的防溢出 `cross_entropy`。
- **11.4x 提速纯 Python 字节级 BPE 分词系统 (`minillama/tokenizer/`)**
  - **训练端 (`bpe_trainer.py`)**：跨文档边界对齐的多进程并行预分词 + **反向索引（Inverted Index）增量频次更新**，无需每轮全量扫描词表。
  - **编码端 (`bpe_tokenizer.py`)**：预编译特殊词元正则 + 全程整数 ID 合并 + 实例级有界 **LRU 缓存（自然语言命中率 ~98.9%）** + **短词紧循环 / 超长词双向链表与最小堆 $O(N \log N)$ 自适应分流** + $O(1)$ 内存开销的流式 `encode_iterable`。
- **从零手写优化与分布式训练系统 (`minillama/optim/` & `train.py`)**
  - **解耦权重衰减 `AdamW`**（与 `torch.optim.AdamW` 逐步数值对齐 < `1e-6`）、线性 Warmup + 余弦退火学习率调度、全局 L2 梯度裁剪。
  - **零拷贝数据管线**：流式将海量语料编码为 `uint16` 二进制 `.bin`，训练时通过 `np.memmap` 按需分页读取，内存占用恒定。
  - **无缝单机 / 多卡 DDP**：同一套 `train.py` 自动探测 `torchrun` 分布式环境（按 rank 错开随机种子、全卡同步验证防 NCCL 死锁、剥离 DDP 外壳保存 `latest/best` 双保险 Checkpoint）。

---

## 架构概览与经典 Transformer 演进对照

```mermaid
flowchart BT
    ids["Input Token IDs (B, S)"] --> emb["Token Embedding (V, D)<br/>No Positional Encoding Added Here"]
    emb --> n1["RMSNorm (FP32-safe)"]
    n1 --> mha["Causal Multi-Head Self-Attention<br/>QKV Linear (No Bias) + RoPE on Q, K + Causal Mask"]
    emb -- "Clean Residual Stream" --> add1(("⊕"))
    mha --> add1
    add1 --> n2["RMSNorm (FP32-safe)"]
    n2 --> ffn["SwiGLU Feed-Forward<br/>W2(SiLU(W1 x) ⊙ W3 x), d_ff ≈ 8/3 D"]
    add1 -- "Clean Residual Stream" --> add2(("⊕"))
    ffn --> add2
    add2 -- "× L Layers" --> lnf["Final RMSNorm"]
    lnf --> head["LM Head Linear (D → V, No Bias)"]
    head --> logits["Logits (B, S, V)"]
    logits --> train["Training: LogSumExp Cross-Entropy → Grad Clip → AdamW"]
    logits --> gen["Inference: Sliding Window + Temperature + Top-p Sampling"]
```

| 架构维度 | 2017 经典 Transformer | MiniLLaMA（现代主流 LLM 架构） |
|---|---|---|
| **宏观结构** | Encoder-Decoder + Cross-Attention | **纯 Decoder-Only**（自回归因果掩码） |
| **归一化位置** | Post-LN：`LN(x + SubLayer(x))` | **Pre-LN**：`x + SubLayer(RMSNorm(x))` + 顶层 `Final RMSNorm` |
| **归一化算子** | LayerNorm（减均值 + 除标准差 + $\gamma, \beta$） | **RMSNorm**（省去均值计算与偏置 $\beta$，降低访存开销） |
| **位置编码** | 正弦/可学习绝对编码，直接加在 Embedding 输出上 | **RoPE 旋转位置编码**，仅在注意力层内旋转 $Q, K$ |
| **前馈网络 (FFN)** | 两层线性 + ReLU（$d_{ff} = 4D$） | **三矩阵门控 SwiGLU**（$d_{ff} \approx \frac{8}{3}D$，64 对齐） |
| **线性层偏置** | 全部带 `bias` | **全去 `bias`**（提高算术强度，减少显存带宽占用） |

---

## BPE 分词器性能优化基准 (Tokenizer Benchmark)

在 5MB TinyStories 语料样本（约 **132.9 万 Tokens**）上的纯 Python 单线程编码实测：

| 实现版本 | 耗时 | 相对提速 | 内存与准确性保障 |
|---|---|---|---|
| 朴素字节拼接版 BPE | `9.576 s` | `1.0x` | 每次重编译正则、反复创建与哈希 `bytes` |
| **MiniLLaMA 优化版 BPE** | **`0.840 s`** | **`11.4x`** | 与 `tiktoken` 100% 一致；LRU 命中率 **98.9%**；通过 `< 1 MB` 流式内存上限测试 |

---

## 目录结构 (Project Layout)

```text
mini-llama-from-scratch/
├── minillama/
│   ├── model/
│   │   ├── layers.py          # Linear, Embedding, RMSNorm, SwiGLU, RoPE, safe_softmax, cross_entropy
│   │   ├── attention.py       # scaled_dot_product_attention, Causal MHA (with & without RoPE)
│   │   └── transformer.py     # ModelConfig, Pre-Norm TransformerBlock, TransformerLM
│   ├── tokenizer/
│   │   ├── bpe_trainer.py     # 多进程分块预分词 + 反向索引增量更新 BPE 训练器
│   │   └── bpe_tokenizer.py   # 11.4x 高性能 BPE 分词器（有界 LRU + 短词紧循环 / 长词最小堆）
│   ├── optim/
│   │   └── adamw.py           # 手写解耦 AdamW、Warmup + 余弦退火调度、全局梯度裁剪
│   ├── data/
│   │   ├── prepare.py         # 流式文本 -> uint16/uint32 .bin 二进制语料构建工具
│   │   └── dataset.py         # 基于 np.memmap 的零拷贝随机批次采样器
│   ├── utils/
│   │   ├── checkpoint.py      # 跨设备 Checkpoint 保存/恢复（含模型配置元数据）
│   │   └── logger.py          # 挂钟时间与可选 WandB 实验追踪器
│   ├── train.py               # 单机 (CPU/GPU) 与多卡 DDP (torchrun) 统一预训练入口
│   └── generate.py            # 支持滑窗截断、Temperature 与 Top-p 核采样的文本生成入口
├── examples/
│   └── quickstart_demo.py     # 无需下载大数据集，30 秒跑通“训分词器 -> 训模型 -> 生成文本”全流程
└── tests/                     # 自包含单元测试（算子数值对齐、RoPE 正交平移不变性、因果掩码、优化器与分词器）
```

---

## 快速上手 (Quickstart)

### 1. 安装环境

支持标准 `pip` 或 [`uv`](https://github.com/astral-sh/uv)：

```bash
git clone https://github.com/xierhk/mini-llama-from-scratch.git
cd mini-llama-from-scratch

# 使用 pip
pip install -e ".[dev]"

# 或使用 uv
uv pip install -e ".[dev]"
```

### 2. 30 秒端到端体验（无需下载外部数据）

```bash
python examples/quickstart_demo.py
```

该脚本会在临时目录中自动完成：**BPE 词表训练 → `.bin` 语料序列化 → MiniLLaMA 模型收敛训练 → Top-p 文本续写**。

### 3. 在真实语料（如 TinyStories / OpenWebText）上完整训练

```bash
# Step 1: 从原始 UTF-8 语料训练 BPE 分词器（产出 vocab.json 与 merges.json）
minillama-train-bpe \
  --input data/raw_train.txt \
  --output_dir data/tokenizer \
  --vocab_size 10000

# Step 2: 流式编码训练集与验证集为紧凑二进制文件（train.bin / valid.bin）
minillama-prepare-data \
  --train_input data/raw_train.txt \
  --val_input data/raw_valid.txt \
  --vocab_file data/tokenizer/vocab.json \
  --merges_file data/tokenizer/merges.json \
  --output_dir data

# Step 3A: 单卡 / CPU 预训练（自动保存 model_latest.pt 与最优 model_best.pt）
minillama-train \
  --train_data data/train.bin \
  --val_data data/valid.bin \
  --d_model 512 --num_layers 4 --num_heads 8 --context_length 256 \
  --batch_size 32 --max_iters 5000 --max_lr 6e-4

# Step 3B: 多卡 DDP 分布式训练（以双卡为例，代码自动启用 NCCL 进程组）
torchrun --standalone --nproc_per_node=2 -m minillama.train \
  --train_data data/train.bin \
  --val_data data/valid.bin \
  --batch_size 32 --max_iters 5000

# Step 4: 加载最优 Checkpoint 进行 Temperature + Top-p 文本生成
minillama-generate \
  --checkpoint checkpoints/model_best.pt \
  --vocab_file data/tokenizer/vocab.json \
  --merges_file data/tokenizer/merges.json \
  --prompt "Once upon a time" \
  --temperature 0.8 --top_p 0.9 --max_new_tokens 128
```

---

## Python API 调用示例

```python
import torch
from minillama import ModelConfig, TransformerLM, generate

config = ModelConfig(
    vocab_size=10000,
    context_length=256,
    d_model=512,
    num_layers=4,
    num_heads=8,      # SwiGLU d_ff 自动按 ~8/3 * d_model 对齐至 1344
    rope_theta=10000.0,
)
model = TransformerLM.from_config(config)
print(f"Total parameters: {model.num_parameters() / 1e6:.2f}M")

prompt_ids = torch.randint(0, config.vocab_size, (1, 16))
out_ids = generate(model, prompt_ids, max_new_tokens=32, temperature=0.8, top_p=0.9)
```

---

## 运行单元测试与代码检查

```bash
pytest -v
ruff check .
```

---

## License

Released under the [MIT License](./LICENSE).
