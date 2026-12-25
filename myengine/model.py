# The whole model, and writing text with it.
import torch

from myengine.layers import HEAD_DIM, N_KV_HEADS, block, rms_norm, rope_tables
from myengine.weights import layer_weights

STOP = (151645, 151643)  # <|im_end|> and <|endoftext|>


def make_cache(config, context, dtype, device="cuda"):
    """The KV cache, reserved UP FRONT for the whole context window (like llama.cpp, Lesson 19):
    for every layer, (keys, values), each [2 kv heads, context, 64], filled in as tokens arrive."""
    shape = (N_KV_HEADS, context, HEAD_DIM)
    return [(torch.zeros(shape, dtype=dtype, device=device), torch.zeros(shape, dtype=dtype, device=device))
            for _ in range(config["num_hidden_layers"])]


def cache_bytes(cache):
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in cache)


def forward(token_ids, weights, config, cache=None, pos=0):
    """token_ids: LongTensor [T] -> next-token scores (logits) [T, 151936], float32.
    Row t = the odds for the token that comes AFTER token t.
    Without a cache, token_ids must be the WHOLE text. With a cache, only the NEW tokens, starting at position pos."""
    embed = weights["model.embed_tokens.weight"]  # [151936, 896]: one row of notes per token
    x = embed[token_ids]                          # [T, 896]: look up each token's row
    T = len(token_ids)
    cos, sin = rope_tables(pos + T, theta=config["rope_theta"], device=token_ids.device)
    cos, sin = cos[pos:], sin[pos:]  # the angles for these tokens' real positions
    for i in range(config["num_hidden_layers"]):
        x = block(x, layer_weights(weights, i), cos, sin, config["rms_norm_eps"],
                  cache[i] if cache is not None else None, pos)
    x = rms_norm(x, weights["model.norm.weight"], config["rms_norm_eps"])
    return (x @ embed.T).float()  # tied embeddings: the same table turns notes back into scores


@torch.no_grad()
def generate(token_ids, weights, config, n_new, pick, on_token=None, cache=None):
    """Write up to n_new tokens. pick(scores, tokens_so_far) chooses each one (see sampler.py);
    on_token(id) is called after each new token (used for live printing). Returns the list of new ids.

    cache=None: every step re-reads the WHOLE text (simple, but step 1000 does 1000 tokens of work).
    cache=make_cache(...): PREFILL reads the prompt once and stores its keys/values; then every DECODE step
    feeds just the one new token (Lesson 16: prefill vs decode)."""
    new = []
    if cache is not None:
        scores = forward(token_ids, weights, config, cache, pos=0)[-1]  # prefill
    for _ in range(n_new):
        if cache is None:
            scores = forward(token_ids, weights, config)[-1]  # last row = the odds after the last token
        next_id = pick(scores, token_ids)
        if next_id in STOP:
            break
        new.append(next_id)
        if on_token:
            on_token(next_id)
        step = torch.tensor([next_id], device=token_ids.device)
        if cache is not None and len(new) < n_new:  # decode: one token in, at the next position
            scores = forward(step, weights, config, cache, pos=len(token_ids))[-1]
        token_ids = torch.cat([token_ids, step])  # the full text (the repetition penalty needs it)
    return new
