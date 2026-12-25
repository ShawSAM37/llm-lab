# Study 03 — How much data does it need? When does it memorise?

**Question.** With a fixed budget of 300 steps × 4 = 1,200 article-looks, how does the number of *different* training articles change the result?

**Setup.** Qwen 0.5B bf16, r=16, alpha=8, lr 1e-4, held-out loss checked every 25 steps, 500 test articles, seeds 1-2-3. 12 runs. Before training: 62.8%.

| articles | times each is seen (epochs) |
|---|---|
| 50 | 24 |
| 150 | 8 |
| 600 | 2 |
| 2,400 | 0.5 (half never seen) |

![chart](chart.png)

| setting | accuracy (mean ± spread) | each seed | held-out best → end | best at step |
|---|---|---|---|---|
| 50 articles | 83.7% ± 0.1 | 83.6, 83.8, 83.6 | 0.157 → 0.181 | ~92 |
| 150 articles | 84.7% ± 0.6 | 85.2, 84.0, 85.0 | 0.139 → 0.187 | ~167 |
| 600 articles | **86.4% ± 1.0** | 86.4, 87.4, 85.4 | 0.116 → 0.126 | ~233 |
| 2,400 articles | 85.1% ± 3.6 | 87.4, 87.0, **81.0** | 0.118 → 0.137 | ~258 |

## Findings

1. **50 examples already get most of the way.** 62.8% → 83.7% from 50 articles. The biggest gain isn't knowledge; it's **learning the answer format and the four categories**, and a few examples teach that.
2. **Fewer articles means memorising earlier.** The held-out loss bottoms out and then rises: at step ~92 with 50 articles (24 epochs), ~167 with 150, ~233 with 600. That rise is overfitting, visible in the numbers.
3. **Memorising cost loss more than accuracy.** 50 articles overfitted clearly (held-out loss +15% from its best), yet accuracy stayed at 83.7% and was extremely consistent (±0.1). Overfitting here makes the model *over-confident*, not mostly *wrong*.
4. **More data stopped helping at this budget.** 600 → 2,400 didn't improve (86.4 vs 85.1, within noise). With only 300 steps, half of the 2,400 articles were never seen, so the step count, not the data, was the bottleneck.
5. **Last-step luck again.** 2,400-article seed 3 was on track (best loss 0.121), then the final steps knocked it to 0.177 and 81.0%. The last checkpoint isn't always the best one.

## Limits

- The step budget was fixed; a fair "more data" test would also give it more steps.
- Next tool improvement worth having: **keep the best checkpoint** (lowest held-out loss) instead of the last one.
