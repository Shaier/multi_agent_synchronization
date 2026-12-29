"""Activation patching: which heads carry the crowd's hour into the answer?

For each board: a "shifted" copy moves every post at C to another time. Run the shifted board and, for one head at a
time (a chunk of a layer's heads in one batch), overwrite that head's output at the reply positions with its output on
the real board. recovery = (m_patched - m_shifted) / (m_real - m_shifted) on m = log P(C's hour); 1 = that head alone
restores the following. Averaged over boards.
"""
import math
import random

import torch

from .model import hour_metric, shift_board_text


def patch_heads(M, boards, c, log=print, head_batch=None):
    hh = c[:2]
    rng = random.Random(0)
    rec, pairs = torch.zeros(M.L, M.H), []
    hb = head_batch or M.H
    for b in boards:
        real = M.prepare(b["system"], b["user"], b["prefix"], hh)
        shifted = M.prepare(b["system"], shift_board_text(b["user"], c, rng), b["prefix"], hh)
        assert real["k"] == shifted["k"] and real["hour"] == shifted["hour"], (real["k"], shifted["k"])
        hour, n = real["hour"], len(real["hour"])
        M.k, M.saved = real["k"], {}
        m_real = hour_metric(M.logprobs(real["ids"], n), hour).item()
        clean, M.saved = M.saved, None
        m_shift = hour_metric(M.logprobs(shifted["ids"], n), hour).item()
        for li in range(M.L):
            for h0 in range(0, M.H, hb):
                hs = list(range(h0, min(h0 + hb, M.H)))

                def f(x, li=li, hs=hs):
                    for row, h in enumerate(hs):
                        x[row, -M.k:, M.head_slice(h)] = clean[li][0, :, M.head_slice(h)].to(x.device)
                    return x
                M.patch = {li: f}
                m = hour_metric(M.logprobs(shifted["ids"], n, batch=len(hs)), hour)
                rec[li, hs] += ((m - m_shift) / (m_real - m_shift)).cpu()
        M.patch = {}
        pairs.append({"p_real": math.exp(m_real), "p_shifted": math.exp(m_shift), "hour_tokens": n})
        log(f"board {len(pairs)}: P({hh}) real {math.exp(m_real):.3f}, shifted {math.exp(m_shift):.4f}")
    rec /= max(len(pairs), 1)
    order = sorted(((rec[li, h].item(), li, h) for li in range(M.L) for h in range(M.H)), reverse=True)
    return rec, order, pairs
