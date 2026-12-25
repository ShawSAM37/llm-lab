# Study 04 — Does a 3× bigger model do better?

**Question.** Qwen2.5-1.5B vs Qwen2.5-0.5B: how much better is the bigger model before training, and after the same fine-tune?

**Setup.** Both models in **4-bit** (so precision is equal). Same recipe: r=16, alpha=8, lr 1e-4, 1,500 articles, 300 steps × 4, 500 test articles, seeds 1-2-3. 6 runs.
(The 1.5B model has a wider inside, so the same r=16 makes a bigger adapter: 4.4 M vs 2.2 M numbers.)

![chart](chart.png)

| model | before training | after (mean ± spread) | each seed | World | Sports | Business | Sci/Tech | time per run |
|---|---|---|---|---|---|---|---|---|
| Qwen 0.5B (4-bit) | 61.4% | **85.3% ± 1.9** | 84.4, 87.4, 84.0 | 85.8 | 98.2 | 78.9 | 77.9 | ~2 min |
| Qwen 1.5B (4-bit) | **73.6%** | **85.3% ± 2.7** | 82.2, 87.0, 86.8 | 87.5 | 96.1 | 85.0 | 72.2 | 3–12 min |

## Findings

1. **The bigger model knows more out of the box: +12 points before training** (73.6% vs 61.4%), and its held-out loss started much lower (0.269 vs 0.446).
2. **After fine-tuning, the gap vanished: both 85.3%.** For a narrow task with plenty of examples, a small fine-tuned model matches a bigger one. That's a real, widely seen pattern, and why small fine-tuned models are popular.
3. **Both hit the same wall: Business vs Sci/Tech.** Many AG News articles are honestly both (tech-company earnings). Even the bigger model splits them roughly 85/72. Part of that wall is the *data*, not the model.
4. **The 1.5B model is near this laptop's limit.** Its runs slowed from 193 s to 339 s to 751 s. That's most likely GPU memory spilling into system RAM (not measured here). The 1.5B model works for play in `lab.py`; heavy training on it is slow.

## Limits

- Same learning rate for both; the 1.5B model might prefer a different one (Study 02 showed lr matters a lot).
- 3 seeds with a ±2–3 spread can't detect differences under ~3 points.
