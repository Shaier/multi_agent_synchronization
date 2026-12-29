"""Induction check: (1) the standard induction score of every head (attention from each token of a repeated random
sequence to the token after its first occurrence); (2) where heads attend on real boards from the position that
predicts the first hour digit: the hour of posts with the date the reply just wrote ("matched"), other posts at C,
other posts, and everything else."""
import re

import torch

POST = re.compile(r"\[(\w{3} \w{3} \d{1,2}) (\d\d):(\d\d)\]")
CATS = ["matched", "other_c", "other_hour", "rest"]


def _attn(M, att):
    """Attention maps of the full-attention layers, in order (hybrid models may return None for the others)."""
    att = list(att)
    if len(att) == M.n_layers:
        att = [att[i] for i in M.layer_ids]
    return [a for a in att if a is not None]


@torch.no_grad()
def induction_scores(M, length=50, batch=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(1000, 30000, (batch, length), generator=g)
    att = _attn(M, M.m(torch.cat([seq, seq], 1).to(M.device), output_attentions=True).attentions)
    out = torch.zeros(M.L, M.H)
    for li in range(M.L):
        a = att[li].float().cpu()
        out[li] = torch.stack([a[:, :, length + i, i + 1] for i in range(length - 1)], -1).mean((0, 2))
    return out


@torch.no_grad()
def board_attention(M, boards, c):
    res = {M.head_name(li, h): dict.fromkeys(CATS, 0.0) for li in range(M.L) for h in range(M.H)}
    for b in boards:
        date = re.search(r'"(\w{3} \w{3} \d{1,2}) $', b["prefix"])
        text = M.chat_text(b["system"], b["user"]) + b["prefix"]
        enc = M.tok(text, return_offsets_mapping=True, return_tensors="pt", add_special_tokens=False)
        start = {s: i for i, (s, e) in enumerate(enc.offset_mapping[0].tolist()) if e > s}
        groups = {k: [] for k in CATS[:3]}
        for p in POST.finditer(text):
            i = start.get(p.start(2))
            if i is None:
                continue
            at_c = f"{p.group(2)}:{p.group(3)}" == c
            groups["matched" if at_c and date and p.group(1) == date.group(1) else "other_c" if at_c else "other_hour"].append(i)
        att = _attn(M, M.m(enc.input_ids.to(M.device), output_attentions=True).attentions)
        for li in range(M.L):
            a = att[li][0, :, -1].float().cpu()
            for h in range(M.H):
                d = res[M.head_name(li, h)]
                used = 0.0
                for k in CATS[:3]:
                    v = a[h, groups[k]].sum().item() if groups[k] else 0.0
                    d[k] += v
                    used += v
                d["rest"] += 1 - used
    for d in res.values():
        for k in CATS:
            d[k] /= max(len(boards), 1)
    return res
