# llm-lab

Experiments in LLM inference and LoRA fine-tuning run on a single **RTX 3060 Laptop (6 GB VRAM)**, AMD Ryzen 7 5800H, and 16 GB DDR4 RAM.

Two self-contained pieces live here:

1. **`myengine/`** — a hand-written PyTorch forward pass, KV cache, and sampler for **Qwen2.5-0.5B-Instruct** that reads raw `model.safetensors` bytes directly (no `transformers`, no `safetensors`).
2. **`results/`** — **51 LoRA fine-tuning runs** across 4 multi-seed studies (`study01`–`study04`) on AG News (3 seeds per setting, evaluated on 500 unseen test articles).

**Author:** Sameer Shaw · [Case study](https://shawsam37.github.io/work/llm-lab/) · [Portfolio](https://shawsam37.github.io) · [GitHub](https://github.com/ShawSAM37)

---

## 1. `myengine/` — from-scratch Qwen2.5-0.5B inference (v0.2)

Implements every layer directly in PyTorch without `transformers` or `safetensors`:

- **`weights.py`** — parses the `model.safetensors` header (`<Q` length + JSON metadata + raw BF16 tensor slices).
- **`layers.py`** — RMSNorm, RoPE (rotated on `q` and `k` only), grouped-query attention (14 query heads / 2 KV heads) with float32 attention scores, causal mask, SwiGLU MLP, and residual blocks.
- **`model.py`** — embedding lookup, 24 transformer blocks, tied output projection, up-front pre-allocated KV cache (`make_cache`), and prefill/decode loop.
- **`sampler.py`** — repetition penalty, greedy decoding, or temperature → top-k → top-p sampling.
- **`run.py` / `engine.toml`** — TOML-configured CLI with streaming output, first-token probabilities, timing, and peak VRAM reporting.

Only the tokenizer uses the external `tokenizers` library to read Qwen's `tokenizer.json`.

### Measured checks (against Hugging Face `transformers`, 2026-11-04)

| Check | Result |
|---|---|
| `float32` logits vs official model | within **0.0005%**; word-for-word identical greedy text (raw & chat, with/without repetition penalty) |
| `bfloat16` accuracy vs official `bfloat16` | KL **0.0011** vs **0.0011** (attention scores kept in `float32` to avoid softmax rounding loss) |
| KV cache vs full re-read (`float32`) | logits match to **3e-6**; identical generated text and fixed-seed samples |
| KV cache speedup (300 tokens) | **14.1 s vs 29.3 s (2.1×)**, widening with sequence length |
| KV cache footprint | **12 KB/token** in `bfloat16` (48 MB for 4,096 tokens; 24 KB/token in `float32`) |
| Decode throughput (v0.1 baseline) | **~20 tok/s** (~45 ms/step in v0.2), Python-overhead bound — matches eager `transformers` |

*Caveat:* in `bfloat16`, cached and uncached generations drift after a few sentences due to floating-point accumulation order (the official model exhibits the same behavior).

### Quick start (`myengine/`)

Requires Python 3.10+, PyTorch (CUDA or CPU), and `tokenizers`.

```bash
pip install torch tokenizers huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/qwen2.5-0.5b-instruct')"
python myengine/run.py
```

Edit `myengine/engine.toml` to toggle `precision` (`"float32"` / `"bfloat16"`), `device`, `kv_cache`, `context`, or sampling parameters.

---

## 2. `results/` — 51 LoRA runs across 4 multi-seed studies (AG News)

Task: 4-way news classification (`World` / `Sports` / `Business` / `Sci/Tech`), **3 seeds per setting**, scored on **500 unseen test articles** (base `Qwen2.5-0.5B-Instruct` bf16 = **62.8%** before training; 4-bit = **61.4%**, `Qwen2.5-1.5B` 4-bit = **73.6%**).

| Study | Question | Headline measured result | Report |
|---|---|---|---|
| **01** (15 runs) | Rank & target layers (`r=4..256`, attn vs all) | `r=4` → `r=256` (64× more params) adds **+3.5 pts** (83.5% → 87.0%); `r=16` all-layers (8.8M) ≈ `r=64` attn-only (8.7M) | [study01/report.md](results/study01/report.md) |
| **02** (18 runs) | Learning rate × rank (`r∈{16,256}` × `lr∈{1e-4,3e-4,1e-3}`) | Larger adapters need smaller lr; at its own best lr (`3e-4`), **`r=16` (86.9%) ties `r=256` at `1e-4` (87.0%)** with 16× fewer params | [study02_lr_x_rank/report.md](results/study02_lr_x_rank/report.md) |
| **03** (12 runs) | Training set size (50–2,400 articles, fixed 300×4 steps) | **50 examples reach 83.7% ± 0.1** (+20.9 pts over 62.8%); fewer examples overfit held-out loss sooner (~step 92 vs ~233) | [study03_data_size/report.md](results/study03_data_size/report.md) |
| **04** (6 runs) | Model scale (0.5B vs 1.5B, both 4-bit) | 1.5B leads **+12.2 pts before** training (73.6% vs 61.4%), **0 pts after** (both **85.3%**) | [study04_model_size/report.md](results/study04_model_size/report.md) |

Full synthesis: [results/FINDINGS.md](results/FINDINGS.md). Each study folder contains `report.md`, `table.md`, `results.json`, `chart.png`, and the runner script used to launch it.

### Honest limits & caveats

- Single narrow task (AG News) and 3 seeds per setting — spread is roughly ±1–3 points, so smaller differences are within noise.
- Study 01 used one shared learning rate and predated best-step held-out loss logging (`nan%` appears in the raw `exact format` column of `study01/table.md`).
- Study 03 held step budget constant (300 × 4), so 2,400 articles saw only 0.5 epochs; Study 04 reused the 0.5B learning rate for 1.5B.
- Study runner scripts (`study_lib.py`, `run.py`, `run_study.py`) are archived as exact experimental provenance — they invoke the local training harness (`train.py` + `settings.toml` + pre-downloaded AG News), which is intentionally not bundled with this slim repo, and trained checkpoints (~1.15 GB) are excluded.

---

## License

MIT License — see [LICENSE](LICENSE).
