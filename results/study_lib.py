# Shared machinery for multi-seed studies. Each study folder has a run.py that defines its
# settings and calls run_study(); results land in <study>/results.json, chart.png and report.md.
# Every run is a normal train.py run, so it also appears in results/train_log.md.

import json
import os
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ATTN = '["q_proj", "k_proj", "v_proj", "o_proj"]'
ALL = '["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]'
CLASSES = ["World", "Sports", "Business", "Sci/Tech"]
BASE = {("model", "name"): '"qwen-0.5b"', ("model", "precision"): '"bf16"',
        ("lora", "r"): "16", ("lora", "alpha"): "8", ("lora", "dropout"): "0.05", ("lora", "targets"): ATTN,
        ("lora", "load"): '""',
        ("train", "train_examples"): "1500", ("train", "steps"): "300", ("train", "batch_size"): "4",
        ("train", "learning_rate"): "1e-4", ("train", "eval_examples"): "500", ("train", "eval_every"): "50",
        ("train", "save_adapter"): "false"}


def build(values):
    out, section = [], None
    for line in (ROOT / "settings.toml").read_text(encoding="utf-8").split("\n"):
        if m := re.match(r"\[(\w+)\]", line):
            section = m.group(1)
        if (k := re.match(r"(\w+)\s*=", line)) and (section, k.group(1)) in values:
            comment = line[line.index("#"):] if "#" in line else ""
            line = f"{k.group(1)} = {values[(section, k.group(1))]}".ljust(28) + comment
        out.append(line)
    return "\n".join(out)


def parse(out):
    get = lambda pat: re.search(pat, out)
    acc = get(r"accuracy \(right label\)\s+([\d.]+)%\s+([\d.]+)%")
    if not acc:
        return None
    held = get(r"held-out: ([\d.]+) at start -> ([\d.]+) at end \(lowest ([\d.]+) at step (\d+)")
    return dict(run=int(get(r"## Training run (\d+)").group(1)),
                params=int(get(r"-> ([\d,]+) trainable").group(1).replace(",", "")),
                before=float(acc.group(1)), after=float(acc.group(2)),
                exact_after=float(get(r"exact format \(label only\)\s+[\d.]+%\s+([\d.]+)%").group(1)),
                per_class={c: float(get(rf"\n\s+{re.escape(c)}\s+[\d.]+%\s+([\d.]+)%").group(1)) for c in CLASSES},
                heldout_start=float(held.group(1)), heldout_end=float(held.group(2)),
                heldout_best=float(held.group(3)), heldout_best_step=int(held.group(4)),
                seconds=int(get(r"Took (\d+)s").group(1)))


def run_study(here, settings, seeds=(1, 2, 3)):
    """settings: list of (name, group, overrides-dict). Resumable: finished runs are skipped."""
    here = Path(here)
    results_file = here / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else []
    done = {(r["setting"], r["seed"]) for r in results}
    for name, group, overrides in settings:
        for seed in seeds:
            if (name, seed) in done:
                continue
            cfg = here / f"{name}_seed{seed}.toml"
            cfg.write_text(build({**BASE, **overrides, ("train", "seed"): str(seed)}), encoding="utf-8")
            print(f"=== {name} seed {seed}", flush=True)
            out = subprocess.run([sys.executable, "train.py", str(cfg)], cwd=ROOT, capture_output=True, text=True,
                                 encoding="utf-8", errors="replace",
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8"}).stdout
            parsed = parse(out)
            if not parsed:
                print(out[-3000:])
                sys.exit(f"run {name} seed {seed} failed")
            results.append(dict(setting=name, group=group, seed=seed, **parsed))
            results_file.write_text(json.dumps(results, indent=1))
            print(f"    accuracy {parsed['after']}%  ({parsed['seconds']}s)", flush=True)
    analyze(here, [s[0] for s in settings])


def analyze(here, order, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    here = Path(here)
    results = json.loads((here / "results.json").read_text())
    mean_sd = lambda xs: (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0)
    rows = []
    for name in order:
        rs = [r for r in results if r["setting"] == name]
        if rs:
            rows.append(dict(name=name, group=rs[0]["group"], params=rs[0]["params"], accs=[r["after"] for r in rs],
                             acc=mean_sd([r["after"] for r in rs]), before=st.mean(r["before"] for r in rs),
                             exact=st.mean(r["exact_after"] for r in rs),
                             per={c: st.mean(r["per_class"][c] for r in rs) for c in CLASSES},
                             held_end=st.mean(r["heldout_end"] for r in rs),
                             held_best=st.mean(r["heldout_best"] for r in rs),
                             best_step=st.mean(r["heldout_best_step"] for r in rs),
                             secs=st.mean(r["seconds"] for r in rs), n=len(rs)))
    head = (f"| setting | adapter numbers | before | after (mean ± spread) | each seed | exact format | "
            + " | ".join(CLASSES) + " | held-out loss end (best @ step) | time |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        lines.append(f"| {r['name']} | {r['params']:,} | {r['before']:.1f}% | **{r['acc'][0]:.1f}% ± {r['acc'][1]:.1f}** | "
                     f"{', '.join(f'{a:.1f}' for a in r['accs'])} | {r['exact']:.1f}% | "
                     + " | ".join(f"{r['per'][c]:.1f}%" for c in CLASSES)
                     + f" | {r['held_end']:.3f} ({r['held_best']:.3f} @ {r['best_step']:.0f}) | {r['secs']:.0f}s |")
    groups = list(dict.fromkeys(r["group"] for r in rows))
    colors = dict(zip(groups, ["#3182bd", "#e6550d", "#31a354", "#756bb1", "#636363"]))
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(rows)), 4.8))
    for i, r in enumerate(rows):
        c = colors[r["group"]]
        ax.scatter([i] * len(r["accs"]), r["accs"], color=c, alpha=0.45, s=40, zorder=2)
        ax.errorbar(i, r["acc"][0], yerr=r["acc"][1], fmt="o", color=c, markersize=10, capsize=8, linewidth=2, zorder=3,
                    label=r["group"] if r["group"] not in [x["group"] for x in rows[:i]] else None)
        ax.plot(i, r["before"], "_", color="gray", markersize=22, zorder=1)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["name"] for r in rows], fontsize=8, rotation=20 if len(rows) > 6 else 0)
    ax.set_ylabel("accuracy on 500 unseen articles (%)")
    ax.set_title((title or here.name) + "\nbig dot = mean ± spread over seeds, small dots = each seed, grey dash = before training",
                 fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    if len(groups) > 1:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(here / "chart.png", dpi=120)
    plt.close(fig)
    (here / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return rows
