"""The token-probability measure gives the same distribution whatever the tokenizer does with digits."""
import unittest

from firefly.scoring import FORMAT_START, time_distribution

TIMES = {"15:00": 0.5, "15:30": 0.2, "09:00": 0.2, "1:30": 0.05}  # plus 0.05 on a non-time reply ("Mon")


def qwen(t):  # one token per character
    return list(t) + ['"}']


def llama(t):  # digit runs are one token
    h, m = t.split(":")
    return [h, ":", m, '"}']


def merged(t):  # ":MM" is one token
    h, m = t.split(":")
    return [h, ":" + m, '"}']


class FakeServer:
    """next_token_probs from a fixed distribution over replies, each split into tokens by `tok`."""

    def __init__(self, tok):
        self.seqs = [(tok(t), p) for t, p in TIMES.items()] + [(["Mon", " 15", '"}'], 0.05)]

    def chat_prompt(self, system, user):
        return "<prompt>"

    def greedy(self, prompt):
        return FORMAT_START + "15:00\"}"

    def next_token_probs(self, prompt, top=100):
        rest = prompt[len("<prompt>" + FORMAT_START):]
        out = {}
        for toks, p in self.seqs:
            acc, i = "", 0
            while len(acc) < len(rest) and i < len(toks):
                acc += toks[i]
                i += 1
            if acc == rest and i < len(toks):
                out[toks[i]] = out.get(toks[i], 0) + p
        z = sum(out.values())
        return {k: v / z for k, v in out.items()}


class TestTokenizers(unittest.TestCase):
    def check(self, tok):
        d = time_distribution(FakeServer(tok), "s", "u", target="15:30")
        self.assertAlmostEqual(d["hour"][15], 0.7, places=5)
        self.assertAlmostEqual(d["hour"][9], 0.2, places=5)
        self.assertAlmostEqual(d["hour"][1], 0.05, places=5)
        self.assertAlmostEqual(sum(d["hour"]), 0.95, places=5)
        self.assertAlmostEqual(d["minutes"]["15"]["minutes"]["30"], 0.2 / 0.7, places=5)
        self.assertAlmostEqual(d["p_target_norm"], 0.2 / 0.95, places=5)

    def test_one_digit_per_token(self):
        self.check(qwen)

    def test_two_digit_tokens(self):
        self.check(llama)

    def test_colon_merged_with_minutes(self):
        self.check(merged)


if __name__ == "__main__":
    unittest.main()
