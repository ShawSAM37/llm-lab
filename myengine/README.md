# myengine — my own inference engine (v0.2: KV cache)

Qwen2.5-0.5B running on **our own code**. We read the weights from the raw file and do every step of the maths by hand: no `transformers`, no `safetensors`. PyTorch is only used as a calculator.
The one borrowed part is the tokenizer (the small `tokenizers` library reads Qwen's `tokenizer.json`). Writing our own is a later version.

## Run it
Edit **`myengine/engine.toml`** (the knobs), then:
```
python myengine/run.py
python myengine/run.py some_other_knobs.toml
```

| Knob | Section | What it does |
|---|---|---|
| `user`, `system` | prompt | your question, and the hidden instruction block |
| `chat_template` | prompt | `true` = Qwen's chat format (`<\|im_start\|>…`), `false` = raw text the model just continues |
| `max_new_tokens` | generation | answer length cap |
| `do_sample` | generation | `false` = greedy, `true` = random pick using the next 4 knobs |
| `temperature`, `top_k`, `top_p` | generation | Lessons 3–4 |
| `repetition_penalty` | generation | Lesson 5 (1.0 = off; Qwen's own default is 1.1) |
| `seed` | generation | same seed = same random choices; -1 = new every run |
| `precision` | engine | `"float32"` (exact) or `"bfloat16"` (half the memory) |
| `device` | engine | `"cuda"` or `"cpu"` |
| `kv_cache` | engine | `true` = store every token's keys/values (prefill once, then one token per step) · `false` = re-read the whole text every token |
| `context` | engine | how many tokens the cache is reserved for, **up front** (like llama.cpp). Prompt + answer must fit |
| `prompt`, `first_token_odds`, `speed` | show | what to print |

## What's in each file
| File | What it does |
|---|---|
| `weights.py` | reads `model.safetensors` byte by byte: header length → JSON header → the numbers (Lesson 14) |
| `layers.py` | RMSNorm · RoPE (rotates q and k, never v) · attention (grouped heads, causal mask, writes into and reads from the KV cache) · SwiGLU MLP · one block with its two residual connections |
| `model.py` | embedding lookup → 24 blocks → final norm → tied word-picker; `make_cache` (2 kv heads × context × 64 per layer); generation: prefill once, then decode one token at a time |
| `sampler.py` | repetition penalty → greedy, or temperature → top-k → top-p → random pick |
| `run.py` | reads the knobs, builds the chat text, streams the answer, reports speed and memory |

## How we know it's right (checked 2026-11-04 against the official model)
- **float32:** every next-token score within 0.0005% of the official model. **Word-for-word identical text**, raw and chat, with and without the repetition penalty. The chat format is identical to Qwen's.
- **bfloat16:** as close to the exact answer as the official bfloat16 (KL 0.0011 vs 0.0011). The attention scores are deliberately kept in float32. In bfloat16 they lost accuracy before the softmax and doubled the error.
- **Speed (v0.1):** ~20 tokens/s, the same as `transformers`. Both are held back by Python overhead (Lesson 16).

**v0.2, KV cache** (checked 2026-11-04):
- Cached step-by-step scores equal one full re-read to 3 millionths.
- **float32 text is identical** with and without the cache, and identical to the official model (repetition penalty 1.0 and 1.1). Sampling with a fixed seed is identical too.
- In bfloat16, cache vs no-cache texts drift apart after a few sentences. The cache does the maths one row at a time, so it rounds in a different order (the official model does the same, Lesson 16).
- 300 tokens: **14.1 s with the cache vs 29.3 s without (2.1×)**, and the gap grows with length. The cache is only 12 KB per token in bfloat16 (24 KB in float32): 48 MB for 4,096 tokens.
- Each decode step still takes ~45 ms, which is Python overhead, not maths. That's the next target, and it needs Stage 4.

## Next versions
- **after Stage 4:** v0.3 speed (one fused step per token with CUDA graphs, then our own Triton/CUDA kernels)
- **after Stage 5:** v0.4 our own int8/int4
- **later:** batching several prompts, our own tokenizer
