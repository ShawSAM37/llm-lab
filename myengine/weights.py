# Getting the numbers off the disk.
import json
import struct
from pathlib import Path

import torch

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "qwen2.5-0.5b-instruct"
_loaded = {}


def load_config():
    """The blueprint (config.json) as a dict. e.g. load_config()["num_hidden_layers"] == 24."""
    return json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))


def load_weights(path=MODEL_DIR / "model.safetensors", device="cuda", dtype=torch.float32):
    """Read model.safetensors ourselves and return {tensor name: tensor}, converted to `dtype` on `device`.

    The file (Lesson 14, run E1): 8 bytes = header length N, then N bytes of JSON header, then all the numbers.
    Each header entry: {"dtype": "BF16", "shape": [rows, cols], "data_offsets": [start, end]},
    where start/end count from the beginning of the NUMBERS part (not the file).
    """
    key = (str(path), device, dtype)
    if key in _loaded:  # read the 1 GB file only once
        return _loaded[key]
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]  # "<Q" = little-endian unsigned 64-bit number
        header = json.loads(f.read(n))
        data = bytearray(f.read())  # all the numbers (bytearray: torch wants a writable buffer)
    header.pop("__metadata__", None)
    weights = {}
    for name, info in header.items():
        a, b = info["data_offsets"]
        t = torch.frombuffer(data[a:b], dtype=torch.bfloat16).reshape(info["shape"])  # 2 bytes per number
        weights[name] = t.to(device=device, dtype=dtype)
    _loaded[key] = weights
    return weights


def layer_weights(weights, i):
    """The weights of layer i with the prefix removed:
    layer_weights(w, 0)["self_attn.q_proj.weight"] is w["model.layers.0.self_attn.q_proj.weight"]."""
    prefix = f"model.layers.{i}."
    return {name[len(prefix):]: t for name, t in weights.items() if name.startswith(prefix)}
