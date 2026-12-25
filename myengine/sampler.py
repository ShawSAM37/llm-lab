# Choosing the next token from the scores (Lessons 2-5), in the same order the official library applies them:
# repetition penalty -> (greedy stops here) -> temperature -> top-k -> top-p -> random pick.
import torch


def make_picker(do_sample=False, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0, seed=-1,
                device="cuda"):
    """Returns pick(scores, tokens_so_far) -> next token id, with these knobs baked in."""
    rng = torch.Generator(device=device)
    if seed >= 0:
        rng.manual_seed(seed)  # same seed = same random choices
    else:
        rng.seed()             # a fresh random seed every run

    def pick(scores, tokens_so_far):
        s = scores.float().clone()  # [151936] raw scores for every token
        if repetition_penalty != 1.0:  # make every token already in the text less attractive
            seen = torch.unique(tokens_so_far)
            old = s[seen]
            s[seen] = torch.where(old > 0, old / repetition_penalty, old * repetition_penalty)
        if not do_sample:
            return int(s.argmax())  # greedy: always the single best
        s = s / temperature  # < 1 sharpens the odds, > 1 flattens them
        if top_k > 0:  # keep only the k best
            kth_best = torch.topk(s, min(top_k, s.numel())).values[-1]
            s = s.masked_fill(s < kth_best, float("-inf"))
        if top_p < 1.0:  # keep the smallest set of best tokens whose odds add up to top_p
            order = torch.argsort(s, descending=True)
            probs = s[order].softmax(-1)
            before = probs.cumsum(-1) - probs  # odds of all the tokens ranked above this one
            s[order[before > top_p]] = float("-inf")  # the best token always survives (before = 0)
        return int(torch.multinomial(s.softmax(-1), 1, generator=rng))

    return pick
