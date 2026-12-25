# Study 02 — Learning rate × adapter rank

**Question.** Training run 9 (r=512, lr 6e-4) crashed, though a smaller adapter survived a similar "push". Does a bigger adapter need a smaller learning rate? Where is the safe zone?

**Setup.** Same as Study 01 (Qwen 0.5B bf16, 1,500 articles, 300 steps × 4, `alpha = r/2`, 500 test articles, seeds 1-2-3).
Grid: rank r ∈ {16, 256} × learning rate ∈ {1e-4, 3e-4, 1e-3}. 18 runs. Before training: 62.8%.

![chart](chart.png)

| setting | accuracy (mean ± spread) | each seed | held-out loss at end (best) |
|---|---|---|---|
| r=16, lr 1e-4 | 85.1% ± 1.5 | 83.8, 86.8, 84.8 | 0.127 (0.117) |
| r=256, lr 1e-4 | **87.0% ± 0.9** | 88.0, 86.8, 86.2 | 0.089 (0.088) |
| r=16, lr 3e-4 | **86.9% ± 0.8** | 86.0, 87.4, 87.2 | 0.094 (0.093) |
| r=256, lr 3e-4 | 85.2% ± 2.6 | 87.2, **82.2**, 86.2 | 0.118 (0.098) |
| r=16, lr 1e-3 | 78.9% ± 12.6 | 87.0, 85.2, **64.4** | 0.289 (0.090) |
| r=256, lr 1e-3 | **16.2% ± 14.1** | 23.4, 25.2, **0.0** | 1.637 (0.377 = never improved) |

## Findings

1. **Exactly reproducible.** The two lr 1e-4 settings repeat Study 01 with the same seeds and gave **identical scores to the decimal**. Same seed + same settings = same result on this machine.
2. **A bigger adapter needs a smaller learning rate.** As lr rises, r=256 gets worse first: best at 1e-4, wobbly at 3e-4 (one seed fell to 82.2), dead at 1e-3 (all 3 seeds collapsed; one scored 0%). r=16 is best at 3e-4 and only starts failing at 1e-3.
3. **Study 01's "bigger rank is better" was partly a learning-rate effect.** At lr 1e-4, r=16 was simply under-pushed. Given its own good lr (3e-4), **r=16 (86.9%) ties r=256 (87.0%)** with 16× fewer numbers. Lesson: compare settings at *their own* best learning rate, not one shared one.
4. **Too-high lr shows up as huge spread before it shows up as a low average.** r=16 at 1e-3: two seeds fine, one crashed. A single lucky run would have hidden the danger.
5. **The held-out "best" vs "end" gap is an alarm bell.** r=16 at 1e-3 reached 0.090 (as good as anything) at some point, then ended at 0.289. It was fine, then fell off a cliff.

## Limits

- Only 3 learning rates; the true optimum for each rank lies somewhere in between.
- Only 300 steps. Small learning rates might catch up with more steps.
