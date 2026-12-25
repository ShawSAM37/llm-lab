# Study 02 — learning rate x adapter rank. Does a bigger adapter need a smaller learning rate?
# Re-run (resumes if interrupted):  python results/study02_lr_x_rank/run.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from study_lib import run_study  # noqa: E402

settings = []
for lr in ["1e-4", "3e-4", "1e-3"]:
    settings.append((f"r16_lr{lr}", "r=16 (2.2M numbers)", {("lora", "r"): "16", ("lora", "alpha"): "8",
                                                          ("train", "learning_rate"): lr}))
    settings.append((f"r256_lr{lr}", "r=256 (35M numbers)", {("lora", "r"): "256", ("lora", "alpha"): "128",
                                                           ("train", "learning_rate"): lr}))

if __name__ == "__main__":
    run_study(Path(__file__).resolve().parent, settings)
