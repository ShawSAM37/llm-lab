# What 51 Training Runs Taught Us (Studies 01–04)

Task: teach Qwen to label news articles (World / Sports / Business / Sci/Tech). Every setting got 3 seeds and was scored on 500 articles the model never trained on.
Each study folder has the full report, a chart, and the raw `results.json`. Re-run any study with `python results/<study>/run.py`.

| # | Question | Answer in one line | Report |
|---|---|---|---|
| 01 | Does adapter rank matter? | A little: r=4 → r=256 is 64× bigger for +3.5 points, with diminishing returns | [study01](study01/report.md) |
| 02 | Learning rate × rank? | Big adapters need small lr. At its own best lr, **r=16 ties r=256** | [study02](study02_lr_x_rank/report.md) |
| 03 | How much data? | **50 examples get you 83.7%** (from 62.8%). Fewer examples → memorises sooner | [study03](study03_data_size/report.md) |
| 04 | Does a 3× bigger model help? | +12 points *before* training, **0 points after**. Both end at 85.3% | [study04](study04_model_size/report.md) |

## The 7 lessons

1. **Same seed + same settings = same result, to the decimal.** Experiments here are exactly repeatable (Study 02 repeated 6 runs of Study 01 and matched them all).
2. **Different seeds swing results by 1–5 points.** Any difference smaller than that is noise. One run proves nothing.
3. **Learning rate is the most dangerous knob, and its safe value depends on adapter size.** Too high doesn't just lower the average; it makes *some* seeds crash (one scored 0%).
4. **Compare settings at their own best learning rate.** Study 01 alone suggested "bigger rank wins"; Study 02 showed that was mostly the small adapter being under-pushed.
5. **Most of the gain is learning the format, and a few examples teach it.** 50 articles: +21 points. 600 more articles on top: about +3.
6. **Fine-tuning closes the size gap on a narrow task.** A 0.5B model fine-tuned = a 1.5B model fine-tuned, here. Size buys general knowledge; fine-tuning buys the specific skill.
7. **The last checkpoint isn't always the best.** Several runs were at their best mid-training and got knocked off in the final steps. The held-out loss line shows it.

## The wall every setting hit

**Business vs Sci/Tech.** Sports is ~97–98% everywhere; Business and Sci/Tech stay around 75–85%, whatever the rank, data, lr or model size. Many articles are honestly both ("tech company reports profits"). When every knob hits the same ceiling, look at the **data**, not the knobs.

## Best recipe found (0.5B model, this laptop)

`r = 16, alpha = 8, learning_rate = 3e-4, train_examples = 600–1500, steps = 300, batch_size = 4` → **~87%**, 2 MB adapter, ~100 s.

## Ideas for next studies

- **Keep the best checkpoint** (lowest held-out loss) instead of the last one. Would fix lesson 7.
- **Look at the Business/Sci/Tech mistakes** with `lab.py`: are they real model errors, or ambiguous articles?
- **More steps with more data** (Study 03 gave 2,400 articles only enough steps to see half of them).
- **Tune the 1.5B model's learning rate** separately (Study 04 reused the 0.5B one).
