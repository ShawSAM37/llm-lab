# Study 01 — does LoRA rank / target layers matter? 5 settings x 3 seeds.
# Re-run the whole study:  python results/study01/run_study.py
# Each run is a normal train.py run (it also lands in results/train_log.md).

import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ATTN = '["q_proj", "k_proj", "v_proj", "o_proj"]'
ALL = '["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]'
BASE = {("model", "precision"): '"bf16"', ("lora", "dropout"): "0.05", ("lora", "load"): '""',
        ("train", "train_examples"): "1500", ("train", "steps"): "300", ("train", "batch_size"): "4",
        ("train", "learning_rate"): "1e-4", ("train", "eval_examples"): "500", ("train", "eval_every"): "50",
        ("train", "save_adapter"): "false"}
SETTINGS = {"r4": ("4", "2", ATTN), "r16": ("16", "8", ATTN), "r64": ("64", "32", ATTN),
            "r256": ("256", "128", ATTN), "r16_all_layers": ("16", "8", ALL)}
SEEDS = [1, 2, 3]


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


def main():
    results_file = HERE / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else []
    done = {(r["setting"], r["seed"]) for r in results}
    for name, (r, alpha, targets) in SETTINGS.items():
        for seed in SEEDS:
            if (name, seed) in done:
                continue
            cfg = HERE / f"{name}_seed{seed}.toml"
            cfg.write_text(build({**BASE, ("lora", "r"): r, ("lora", "alpha"): alpha, ("lora", "targets"): targets,
                                  ("train", "seed"): str(seed)}), encoding="utf-8")
            print(f"=== {name} seed {seed}", flush=True)
            out = subprocess.run([sys.executable, "train.py", str(cfg)], cwd=ROOT, capture_output=True,
                                 text=True, encoding="utf-8", errors="replace",
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8"}).stdout
            get = lambda pat: re.search(pat, out)
            acc = get(r"accuracy \(right label\)\s+([\d.]+)%\s+([\d.]+)%")
            if not acc:
                print(out[-2000:])
                sys.exit("run failed")
            per = {c: float(get(rf"\n\s+{re.escape(c)}\s+[\d.]+%\s+([\d.]+)%").group(1))
                   for c in ["World", "Sports", "Business", "Sci/Tech"]}
            held = get(r"held-out: ([\d.]+) at start -> ([\d.]+) at end \(lowest ([\d.]+)")
            results.append(dict(setting=name, seed=seed, r=int(r), targets="all" if targets == ALL else "attention",
                                run=int(get(r"## Training run (\d+)").group(1)),
                                params=int(get(r"-> ([\d,]+) trainable").group(1).replace(",", "")),
                                before=float(acc.group(1)), after=float(acc.group(2)), per_class=per,
                                heldout_end=float(held.group(2)), heldout_best=float(held.group(3)),
                                seconds=int(get(r"Took (\d+)s").group(1))))
            results_file.write_text(json.dumps(results, indent=1))
            print(f"    accuracy {acc.group(2)}%  ({results[-1]['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
