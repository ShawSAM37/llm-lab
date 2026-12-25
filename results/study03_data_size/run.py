# Study 03 — how many training articles are needed, and when does it start memorising?
# Same 300 steps x 4 = 1200 article-looks every time, so fewer articles = more repeats (epochs).
# Re-run (resumes if interrupted):  python results/study03_data_size/run.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from study_lib import run_study  # noqa: E402

settings = [(f"{n}_articles", f"{n} articles", {("train", "train_examples"): str(n), ("train", "eval_every"): "25"})
            for n in [50, 150, 600, 2400]]

if __name__ == "__main__":
    run_study(Path(__file__).resolve().parent, settings)
