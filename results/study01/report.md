# Study 01 — Does LoRA rank (and which layers) matter?

**Question.** On 4-way news labelling, does a bigger adapter (higher rank `r`) learn better? Is adapting all layers better than attention only?

**Setup.** Qwen2.5-0.5B-Instruct, bf16. 1,500 training articles, 300 steps × 4, lr 1e-4, `alpha = r/2` (same strength for all), dropout 0.05.
Scored on **500 unseen test articles**. **3 seeds per setting** (1, 2, 3). 15 runs, ~28 min.
Before training, the plain model scores **62.8%**.

![chart](chart.png)

| setting | adapter numbers | accuracy (mean ± spread) | each seed | World | Sports | Business | Sci/Tech |
|---|---|---|---|---|---|---|---|
| r=4 | 0.5 M | **83.5% ± 1.9** | 81.6, 85.4, 83.6 | 86.0 | 97.1 | 77.7 | 73.0 |
| r=16 | 2.2 M | **85.1% ± 1.5** | 83.8, 86.8, 84.8 | 87.2 | 97.9 | 80.0 | 75.2 |
| r=64 | 8.7 M | **86.3% ± 0.3** | 86.2, 86.6, 86.0 | 87.7 | 98.4 | 81.7 | 76.9 |
| r=256 | 34.6 M | **87.0% ± 0.9** | 88.0, 86.8, 86.2 | 87.5 | 97.1 | 83.7 | 79.3 |
| r=16, all layers | 8.8 M | **86.9% ± 1.0** | 85.8, 87.6, 87.4 | 88.0 | 98.4 | 82.2 | 78.8 |

## Findings

1. **Every setting more than fixes the model**: +20 to +24 points over the plain model's 62.8%.
2. **Bigger rank helps a little, with diminishing returns.** r=4 → 256 is a **64× bigger adapter for +3.5 points**. Each ×4 in size buys less: +1.6, +1.2, +0.7.
3. **Neighbouring ranks overlap within the seed spread.** r=64 vs r=256 (86.3 vs 87.0) is *not* a reliable difference with 3 seeds. Only r=4 vs r=256 is clearly apart (the seed dots don't overlap).
4. **Bigger adapters are also more *consistent*.** The spread shrinks from ±1.9 (r=4) to ±0.3–0.9.
5. **Where the numbers go doesn't seem to matter, only how many.** r=16 on all 7 layer types (8.8 M numbers) ≈ r=64 on attention only (8.7 M numbers): 86.9 vs 86.3, within noise.
6. **Business and Sci/Tech are the hard pair in every setting** (73–84%); Sports is near-perfect everywhere (97–98%). Most of the gain from bigger adapters comes from separating Business and Sci/Tech.

## Limits

- One task, one model, one learning rate. Study 02 checks whether the rank result changes with learning rate.
- 3 seeds is the minimum for a spread; the error bars themselves are rough.
- The held-out "best step" wasn't recorded in this study (the runner was upgraded afterwards).
