# Run my engine. Edit myengine/engine.toml, then:   python myengine/run.py   (or: python myengine/run.py other.toml)
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402  (the one borrowed part: our own tokenizer is a later version)

from myengine.model import cache_bytes, forward, generate, make_cache  # noqa: E402
from myengine.sampler import make_picker  # noqa: E402
from myengine.weights import MODEL_DIR, load_config, load_weights  # noqa: E402

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def check(k):
    g, problems = k["generation"], []
    if k["engine"]["precision"] not in DTYPES:
        problems.append('precision must be "float32" or "bfloat16"')
    if k["engine"]["device"] not in ("cuda", "cpu"):
        problems.append('device must be "cuda" or "cpu"')
    if g["temperature"] <= 0:
        problems.append("temperature must be above 0 (use do_sample = false for 'temperature 0')")
    if not 0 < g["top_p"] <= 1:
        problems.append("top_p must be between 0 and 1")
    if g["top_k"] < 0 or g["repetition_penalty"] <= 0 or not 1 <= g["max_new_tokens"] <= 32000:
        problems.append("top_k >= 0, repetition_penalty > 0, max_new_tokens 1-32000")
    if not 256 <= k["engine"]["context"] <= 32768:
        problems.append("context must be 256-32768 (Qwen 0.5B was built for up to 32768)")
    if problems:
        sys.exit("Fix myengine/engine.toml:\n  - " + "\n  - ".join(problems))


def build_text(p):
    if not p["chat_template"]:
        return p["user"]
    system = f"<|im_start|>system\n{p['system']}<|im_end|>\n" if p["system"].strip() else ""
    return f"{system}<|im_start|>user\n{p['user']}<|im_end|>\n<|im_start|>assistant\n"


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("engine.toml")
    k = tomllib.loads(path.read_text(encoding="utf-8"))
    for name in ("temperature", "top_p", "repetition_penalty"):
        k["generation"][name] = float(k["generation"][name])
    check(k)
    g, show, device = k["generation"], k["show"], k["engine"]["device"]
    sys.stdout.reconfigure(errors="replace")

    t0 = time.perf_counter()
    config = load_config()
    weights = load_weights(device=device, dtype=DTYPES[k["engine"]["precision"]])
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    load_s = time.perf_counter() - t0
    text = build_text(k["prompt"])
    ids = torch.tensor(tok.encode(text, add_special_tokens=False).ids, device=device)
    print(f"Loaded {len(weights)} tensors ({k['engine']['precision']}, {device}) in {load_s:.1f}s | prompt: {len(ids)} tokens")
    if show["prompt"]:
        print(f"\n--- exact text the model receives ---\n{text}\n-------------------------------------")

    if show["first_token_odds"]:
        with torch.no_grad():
            probs = forward(ids, weights, config)[-1].softmax(-1)
        top = probs.topk(show["first_token_odds"])
        print("\nMost likely first tokens (the model's own odds, before any knobs):")
        for p, i in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {100 * p:6.2f}%  {tok.decode([i])!r}")

    pick = make_picker(g["do_sample"], g["temperature"], g["top_k"], g["top_p"], g["repetition_penalty"], g["seed"],
                       device)
    cache = None
    if k["engine"]["kv_cache"]:
        if len(ids) + g["max_new_tokens"] > k["engine"]["context"]:
            sys.exit(f"Fix myengine/engine.toml: prompt ({len(ids)}) + max_new_tokens ({g['max_new_tokens']}) is more "
                     f"than context ({k['engine']['context']}). Raise context or lower max_new_tokens.")
        cache = make_cache(config, k["engine"]["context"], weights["model.norm.weight"].dtype, device)
        print(f"\nKV cache: reserved {cache_bytes(cache) / 2**20:,.1f} MB up front for {k['engine']['context']:,} tokens "
              f"({cache_bytes(cache) // k['engine']['context']:,} bytes per token)")
    print("\n--- answer ---")
    new, printed, first_token_at = [], "", None

    def stream(token_id):  # print text as it arrives (wait if a character is only half-written)
        nonlocal printed, first_token_at
        if first_token_at is None:
            first_token_at = time.perf_counter()
        new.append(token_id)
        full = tok.decode(new)
        if not full.endswith("�"):
            print(full[len(printed):], end="", flush=True)
            printed = full

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    out = generate(ids, weights, config, g["max_new_tokens"], pick, on_token=stream, cache=cache)
    if device == "cuda":
        torch.cuda.synchronize()
    end = time.perf_counter()
    print(tok.decode(new)[len(printed):])
    print("--------------")
    stopped = "the model stopped itself" if len(out) < g["max_new_tokens"] else "hit max_new_tokens"
    print(f"{len(out)} tokens, {stopped}")
    if show["speed"] and first_token_at:
        mode = "KV cache ON" if cache is not None else "KV cache OFF: every token re-reads the whole text"
        decode = (len(out) - 1) / (end - first_token_at) if len(out) > 1 else 0
        print(f"time to first token {1000 * (first_token_at - t1):,.0f} ms | then {decode:.1f} tokens/s "
              f"| total {end - t1:.1f}s ({mode})")
        if device == "cuda":
            print(f"peak graphics memory {torch.cuda.max_memory_allocated() / 2**20:,.0f} MB")


if __name__ == "__main__":
    main()
