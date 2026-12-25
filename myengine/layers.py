# The maths inside one layer.
# Shapes are for Qwen2.5-0.5B with a prompt of T tokens (one sequence, no batch dimension).
# Everything runs in the dtype the weights were loaded in (float32 or bfloat16, the `precision` knob).
# The two touchy steps (the norm's average and the softmax) are always done in float32, like the official model.

import math

import torch
import torch.nn.functional as F

N_HEADS, N_KV_HEADS, HEAD_DIM = 14, 2, 64  # from config.json: 896 / 14 = 64; grouped-query attention


def rms_norm(x, weight, eps=1e-6):
    """x: [T, 896] -> [T, 896]. Each token's 896 notes divided by their root-mean-square, times weight."""
    x32 = x.float()
    rms = torch.sqrt(x32.pow(2).mean(-1, keepdim=True) + eps)  # [T, 1]: one number per token
    return (x32 / rms).to(x.dtype) * weight


def rope_tables(T, head_dim=HEAD_DIM, theta=1_000_000.0, device="cuda"):
    """The rotation angles for positions 0..T-1, as (cos, sin), each [T, 64] float32."""
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)  # [32] spin speeds
    angles = torch.arange(T, device=device).float()[:, None] * inv_freq[None, :]  # [T, 32]: position x speed
    angles = torch.cat([angles, angles], dim=-1)  # [T, 64]: number i and number i+32 share an angle
    return angles.cos(), angles.sin()


def rotate_half(x):
    """(first half, second half) -> (-second half, first half). The 'other coordinate' of each pair."""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x, cos, sin):
    """x: [heads, T, 64] -> same, each (i, i+32) pair rotated by its angle.
    Rotating the point (a, b) by angle t: (a cos t - b sin t,  b cos t + a sin t)."""
    return x * cos.to(x.dtype) + rotate_half(x) * sin.to(x.dtype)


def attention(x, w, cos, sin, cache=None, pos=0):
    """x: [T, 896] (already normed), w: this layer's weights, cos/sin: [T, 64] for positions pos..pos+T-1
    -> [T, 896].
    cache: None, or this layer's (k_cache, v_cache), each [2, context, 64]: the keys and values of every earlier
    token. The new tokens' k/v are written in at pos..pos+T-1, then attention looks at everything up to there.
    pos: the position of x's first token (0 for the prompt; then 1 more for every token written)."""
    T = x.shape[0]

    def project(name, bias=True):  # x @ W.T (+ b)
        out = x @ w[f"self_attn.{name}.weight"].T
        return out + w[f"self_attn.{name}.bias"] if bias else out

    q = project("q_proj").view(T, N_HEADS, HEAD_DIM).transpose(0, 1)     # [14, T, 64]
    k = project("k_proj").view(T, N_KV_HEADS, HEAD_DIM).transpose(0, 1)  # [ 2, T, 64]
    v = project("v_proj").view(T, N_KV_HEADS, HEAD_DIM).transpose(0, 1)  # [ 2, T, 64]

    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)  # positions go into q and k only - never v

    if cache is not None:  # KV cache: store the new keys/values, then use ALL of them (earlier tokens' too)
        k_cache, v_cache = cache
        k_cache[:, pos:pos + T] = k  # stored already rotated, so they never need rotating again
        v_cache[:, pos:pos + T] = v
        k, v = k_cache[:, :pos + T], v_cache[:, :pos + T]  # [2, S, 64], S = every token so far
    S = k.shape[1]

    # grouped-query attention: query heads 0-6 share k/v head 0, heads 7-13 share k/v head 1.
    # (the cache keeps only the 2 real k/v heads - that's GQA's memory saving - and repeats them here)
    group = N_HEADS // N_KV_HEADS
    k, v = k.repeat_interleave(group, dim=0), v.repeat_interleave(group, dim=0)  # [14, S, 64]

    # every new query against every key -> [14, T, S]. Scores stay float32: in bfloat16 a score of 20 could only
    # move in steps of 0.125, and softmax magnifies those steps (measured: 2.6x further from the exact answer)
    scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(HEAD_DIM)
    # causal mask: the new token at position pos+i may only look at keys at positions 0..pos+i
    future = torch.arange(S, device=x.device)[None, :] > (pos + torch.arange(T, device=x.device))[:, None]
    scores = scores.masked_fill(future, float("-inf"))

    out = scores.softmax(dim=-1).to(v.dtype) @ v               # [14, T, 64]: each head's weighted mix of values
    out = out.transpose(0, 1).reshape(T, N_HEADS * HEAD_DIM)  # heads side by side again: [T, 896]
    return out @ w["self_attn.o_proj.weight"].T                # o_proj has no bias


def mlp(x, w):
    """x: [T, 896] (already normed) -> [T, 896]. SwiGLU: down( silu(gate(x)) * up(x) )."""
    gate = x @ w["mlp.gate_proj.weight"].T  # [T, 4864]
    up = x @ w["mlp.up_proj.weight"].T      # [T, 4864]
    return (F.silu(gate) * up) @ w["mlp.down_proj.weight"].T  # [T, 896]


def block(x, w, cos, sin, eps=1e-6, cache=None, pos=0):
    """x: [T, 896] notes coming INTO this layer -> [T, 896] notes going out. Two residual connections."""
    x = x + attention(rms_norm(x, w["input_layernorm.weight"], eps), w, cos, sin, cache, pos)
    x = x + mlp(rms_norm(x, w["post_attention_layernorm.weight"], eps), w)
    return x
