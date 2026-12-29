"""Mean ablation: replace chosen heads' outputs at the reply positions with their mean on no-crowd boards
(averaged over boards and reply positions) and measure P(C's hour) and P(a digit is written first)."""
import math

from .model import hour_metric


def head_means(M, boards, hh):
    M.saved, sums, n = {}, None, 0
    for b in boards:
        p = M.prepare(b["system"], b["user"], b["prefix"], hh)
        M.k = p["k"]
        M.logprobs(p["ids"], len(p["hour"]))
        sums = {li: M.saved[li][0].mean(0) + (sums[li] if sums else 0) for li in M.saved}
        n += 1
    M.saved = None
    return {li: s / n for li, s in sums.items()}


def set_ablation(M, means, heads):
    by = {}
    for li, h in heads:
        by.setdefault(li, []).append(h)

    def mk(li, hs):
        def f(x):
            for h in hs:
                x[:, -M.k:, M.head_slice(h)] = means[li][M.head_slice(h)].to(x.device)
            return x
        return f
    M.patch = {li: mk(li, hs) for li, hs in by.items()}


def evaluate(M, means, boards, head_sets, c):
    """head_sets: {name: [(attention layer position, head), ...]}. Returns {name: mean P(hour)} and
    {name: mean P(the reply's next token starts with a digit)}."""
    hh = c[:2]
    p, pd = {k: [] for k in head_sets}, {k: [] for k in head_sets}
    for b in boards:
        q = M.prepare(b["system"], b["user"], b["prefix"], hh)
        M.k = q["k"]
        for name, heads in head_sets.items():
            set_ablation(M, means, heads)
            lp = M.logprobs(q["ids"], len(q["hour"]))
            p[name].append(math.exp(hour_metric(lp, q["hour"]).item()))
            mask = M.digit_first.to(lp.device)
            pd[name].append(lp[0, 0, :len(mask)][mask].exp().sum().item())  # logits may be padded past the vocab
        M.patch = {}
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    return {k: mean(v) for k, v in p.items()}, {k: mean(v) for k, v in pd.items()}
