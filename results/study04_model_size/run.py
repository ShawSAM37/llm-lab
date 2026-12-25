# Study 04 — does a 3x bigger model (Qwen 1.5B) do better, before and after training?
# Both in 4-bit so precision is the same; same adapter recipe for both.
# Re-run (resumes if interrupted):  python results/study04_model_size/run.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from study_lib import run_study  # noqa: E402

settings = [("qwen-0.5b_4bit", "Qwen 0.5B", {("model", "name"): '"qwen-0.5b"', ("model", "precision"): '"4bit"'}),
            ("qwen-1.5b_4bit", "Qwen 1.5B", {("model", "name"): '"qwen-1.5b"', ("model", "precision"): '"4bit"'})]

if __name__ == "__main__":
    run_study(Path(__file__).resolve().parent, settings)
