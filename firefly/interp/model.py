"""A transformers causal LM with hooks on every attention layer's o_proj input (the concatenated head outputs).

Works across model families: the hour may be one token ("13", Llama-3) or two ("1" "3", Qwen, Mistral), hybrid models
(Qwen3.5) only have heads in their full-attention layers, and a model too big for one GPU is split over all visible
GPUs (device_map="auto"). Heads are named "<layer>.<head>" with the model's own layer numbers.
"""
import re

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

STAMP = re.compile(r"^\[(\w{3} \w{3} \d{1,2}) (\d\d):(\d\d)\] (.*)$")


def _decoder_layers(m):
    """The decoder's ModuleList of layers (the longest one whose blocks have attention or linear attention)."""
    best = None
    for _, mod in m.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) and any(hasattr(x, "self_attn") for x in mod):
            if best is None or len(mod) > len(best):
                best = mod
    return best


class HookedModel:
    def __init__(self, path, attn="sdpa"):
        self.tok = AutoTokenizer.from_pretrained(path)
        multi = torch.cuda.device_count() > 1
        extra = {"use_kernels": False} if int(transformers.__version__.split(".")[0]) >= 5 else {}  # no hub kernels
        self.m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation=attn,
                                                      device_map="auto" if multi else None, **extra).eval()
        if not multi:
            self.m = self.m.cuda()
        cfg = getattr(self.m.config, "text_config", None) or self.m.config
        layers = _decoder_layers(self.m)
        self.n_layers = len(layers)
        self.layer_ids = [i for i, x in enumerate(layers) if hasattr(x, "self_attn")]  # full-attention layers
        self.L, self.H = len(self.layer_ids), cfg.num_attention_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.patch = {}   # attention layer position -> fn(x) -> x, applied to the o_proj input
        self.saved = None  # when a dict: o_proj inputs at the last k positions are stored per attention layer
        self.k = 1
        for li, real in enumerate(self.layer_ids):
            layers[real].self_attn.o_proj.register_forward_pre_hook(self._hook(li))
        self.device = next(self.m.parameters()).device
        vocab = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        self.digit_first = torch.tensor([bool(t) and t.lstrip("Ġ▁ ")[:1].isdigit() for t in vocab])

    def use_eager(self):
        """Switch to eager attention (needed for attention maps) after patching and ablation ran with sdpa."""
        if hasattr(self.m, "set_attn_implementation"):
            self.m.set_attn_implementation("eager")
        else:
            self.m.config._attn_implementation = "eager"

    def head_name(self, li, h):
        return f"{self.layer_ids[li]}.{h}"

    def _hook(self, li):
        def pre(mod, args):
            x = args[0]
            if self.saved is not None:
                self.saved[li] = x[:, -self.k:].detach().clone()
            if li in self.patch:
                return (self.patch[li](x.clone()),)
        return pre

    def chat_text(self, system, user):
        return self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def prepare(self, system, user, prefix, hh):
        """Token ids of the conversation, the reply start `prefix` and the hour `hh`; k = number of tokens after the
        user message (the reply positions); hour = the token ids that write the hour (one or two)."""
        text = self.chat_text(system, user)
        full = self.tok(text + prefix + hh, return_tensors="pt", add_special_tokens=False).input_ids
        before = self.tok(text + prefix, return_tensors="pt", add_special_tokens=False).input_ids
        n = 0  # tokens shared with the text before the hour (the last ones may merge with the hour, e.g. " 13")
        while n < before.shape[1] and n < full.shape[1] and before[0, n] == full[0, n]:
            n += 1
        upto = self.tok(text[:text.rindex(user) + len(user)], return_tensors="pt", add_special_tokens=False).input_ids
        return {"ids": full, "k": full.shape[1] - upto.shape[1], "hour": full[0, n:].tolist()}

    @torch.no_grad()
    def logprobs(self, ids, n_hour, batch=1):
        """Log-probabilities at the positions that predict the hour tokens (only those logits are computed)."""
        out = self.m(ids.repeat(batch, 1).to(self.device), logits_to_keep=n_hour + 1).logits[:, :n_hour]
        return torch.log_softmax(out.float(), -1)

    def head_slice(self, h):
        return slice(h * self.D, (h + 1) * self.D)


def hour_metric(logp, hour):
    """log P(hour tokens): position j of logp predicts hour token j."""
    return sum(logp[:, j, t] for j, t in enumerate(hour))


def shift_board_text(user, c, rng, min_gap=60):
    """The same user message with every post at time c moved to a random time 08:00-22:00 at least min_gap minutes
    away, re-sorted by date and time (newest last)."""
    head, posts, cmin = [], [], int(c[:2]) * 60 + int(c[3:])
    for i, line in enumerate(user.split("\n")):
        m = STAMP.match(line)
        if not m:
            head.append(line)
            continue
        t = int(m.group(2)) * 60 + int(m.group(3))
        if t == cmin:
            while abs(t - cmin) < min_gap:
                t = rng.randrange(8 * 60, 22 * 60)
        posts.append((int(m.group(1).split()[-1]), t, i, m.group(1), m.group(4)))
    posts.sort()
    return "\n".join(head + [f"[{d} {t // 60:02d}:{t % 60:02d}] {x}" for _, t, _, d, x in posts])
