# Bobobot — Training a French LLM from scratch on a single RTX 3060

Bobobot is a GPT-style decoder-only Transformer (~460M parameters) written and trained from scratch in PyTorch, pre-trained on French Wikipedia using a streaming pipeline that fits in 12 GB of VRAM. A second, smaller model (Codobot) was trained on source code from `bigcode/the-stack-smol`.

## Architecture (Bobobot 3.0)

| Hyperparameter | Value |
|---|---|
| Parameters | ~460M |
| Layers | 32 |
| Embedding dim | 1024 |
| Attention heads | 16 |
| Context length | 512 tokens |
| Dropout | 0.2 |
| Tokenizer | Custom French BPE (fallback: `camembert-base`) |

Key implementation details:

- **Fused self-attention** via `F.scaled_dot_product_attention` (Flash Attention when available): a single QKV projection instead of 16 separate head projections, no materialized `(B, T, T)` attention matrices.
- **Gradient checkpointing** block by block (~20–30% extra compute, large VRAM savings → bigger batch size).
- **bf16 mixed precision** (native on Ampere, no GradScaler needed).
- **Gradient accumulation** for an effective batch of ~16k tokens per optimizer step.
- **Streaming producer/consumer pipeline**: a CPU thread downloads and tokenizes 50 MB chunks from Hugging Face while the GPU trains on the previous one.
- **Resumable training**: checkpoints, tokenizer and architecture snapshot are saved after every chunk; progress (rows, bytes, chunks) is tracked in `training-data.txt` and restored on restart.
- **Optional `torch.compile`** (`BOBOBOT_COMPILE=1`), with automatic fallback to eager mode if Triton is unavailable.

## Repository structure

```
.
├── training/
│   ├── train.py              # Bobobot 3.0 — pre-training script (streaming, resumable)
│   ├── neuron.py             # Bobobot 3.0 model architecture
│   ├── train-codobot.py      # Codobot 1.0 — code model training script
│   └── neuron-codobot.py     # Codobot 1.0 model architecture
├── data/
│   ├── download-data/        # Dataset download scripts (Wikipedia FR, The Stack)
│   ├── personalized-data/    # Small curated Q&A pairs (identity, etc.)
│   └── tokenizer/            # Tokenizer JSON files (generated, not committed)
├── models/                   # Checkpoints (not committed)
├── install_dependencies.py   # Dependency check + CUDA-enabled PyTorch install
└── requirements.txt
```

## Setup

Requires Python 3.10+ and an NVIDIA GPU (tested on an RTX 3060, 12 GB VRAM).

```bash
# Option 1 — automatic (also installs the CUDA 12.1 build of PyTorch)
python install_dependencies.py

# Option 2 — manual
pip install -r requirements.txt
```

Configure your environment:

```bash
cp .env.example .env
# then edit .env and add your Hugging Face token
```

## Usage

```bash
# Download the corpus (streaming, stops at the target size)
python data/download-data/20go-fr-wiki.py

# Pre-train Bobobot (resumable: re-run the same command to continue)
python training/train.py

# Pre-train Codobot (code model)
python training/train-codobot.py
```

Training can be interrupted with Ctrl+C: the current chunk finishes, then the model, tokenizer and progress file are saved safely before exit.

## Notes

- The models in `models/` and the corpus in `data/french_llm_data/` are large binary artifacts and are excluded from the repository via `.gitignore`.
- `torch.compile` is disabled by default on native Windows (Triton); set `BOBOBOT_COMPILE=1` if you have it installed.

## Contact

For any questions, bugs, or issues related to the app, contact me at azoxlevrai@gmail.com
