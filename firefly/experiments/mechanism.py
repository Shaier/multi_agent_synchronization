"""Why agents follow (RQ4 "Why Agents Converge", mechanistic part; open-weight models only).

Runs on a GPU with the model's original (Hugging Face) weights; boards come from a token-probability crowd run
(each row has the prompt and the model's reply start). Steps:
  patch      activation patching on --cell boards -> recovery per head
  ablate     mean-ablate the top-k heads (and k random heads, and any --sets) on --eval-cells boards
  induction  induction scores of all heads and the top heads' attention on the boards

  python -m firefly run mechanism --run-id mech-qwen3-0.6b --hf-model Qwen/Qwen3-0.6B \
      --crowd-run crowd-qwen3-0.6b --cell n10-f75 --mean-cell n10-f0
"""
import random
import time

from ..probe import dump
from ..runio import Run, results_dir

NAME = "mechanism"


def add_run_args(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--hf-model", required=True, help="path or name of the original weights")
    p.add_argument("--crowd-run", required=True, help="token-probability crowd run whose boards to use")
    p.add_argument("--cell", default="n10-f75", help="boards for patching")
    p.add_argument("--mean-cell", default="n10-f0", help="no-crowd boards for the ablation means")
    p.add_argument("--eval-cells", default=None, help="boards for ablation (default: every cell with f >= 75)")
    p.add_argument("--ks", default="1,2,4,8,16,32")
    p.add_argument("--sets", default=None, help='extra head sets to ablate, e.g. "ind=21.8,20.14;late=22.9,25.9"')
    p.add_argument("--steps", default="patch,ablate,induction")
    p.add_argument("--limit", type=int, default=None, help="smoke test: boards per cell")
    p.add_argument("--head-batch", type=int, default=None, help="heads patched per forward pass (default: a layer's "
                   "heads; lower it for big models)")


def boards_by_cell(crowd_run):
    r = Run("crowd", crowd_run)
    cfg = r.config()["args"]
    if cfg["measure"] != "logprob":
        raise SystemExit("mechanism needs a token-probability crowd run (it uses each board's reply start)")
    cells = {}
    for x in r.done_rows():
        cells.setdefault(f"n{x['n']}-f{x['f']}", []).append(x)
    return cells, cfg["c"]


def parse_sets(s):
    out = {}
    for part in (s or "").split(";"):
        if part:
            name, heads = part.split("=")
            out[name] = [tuple(map(int, h.split("."))) for h in heads.split(",")]
    return out


def run(args):
    from ..interp import ablation, induction, patching  # torch is only needed here
    from ..interp.model import HookedModel

    t0 = time.time()
    r = Run(NAME, args.run_id)
    r.write_config(vars(args))
    cells, c = boards_by_cell(args.crowd_run)
    if args.limit:
        cells = {k: v[:args.limit] for k, v in cells.items()}
    steps = args.steps.split(",")
    out = {"run_id": args.run_id, "c": c, "cell": args.cell}
    M = HookedModel(args.hf_model, attn="sdpa")
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731
    rec, order, pairs = patching.patch_heads(M, cells[args.cell], c, log, head_batch=args.head_batch)
    out["pairs"], out["recovery"] = pairs, rec.tolist()
    out["layers"], out["heads_per_layer"] = M.layer_ids, M.H  # recovery rows are these layers (full attention)
    out["top"] = [{"head": M.head_name(li, h), "recovery": round(v, 4)} for v, li, h in order[:32]]
    pos = {M.head_name(li, h): (li, h) for li in range(M.L) for h in range(M.H)}
    log("top heads: " + ", ".join(f"{t['head']} {t['recovery']:.2f}" for t in out["top"][:10]))
    if "ablate" in steps:
        means = ablation.head_means(M, cells[args.mean_cell], c[:2])
        ks = [int(k) for k in args.ks.split(",")]
        allheads = [(li, h) for li in range(M.L) for h in range(M.H)]
        sets = {"none": []}
        sets |= {f"top{k}": [(li, h) for _, li, h in order[:k]] for k in ks}
        sets |= {f"rand{k}": random.Random(k).sample(allheads, k) for k in ks}
        sets |= {k: [(M.layer_ids.index(li), h) for li, h in v] for k, v in parse_sets(args.sets).items()}
        evals = args.eval_cells.split(",") if args.eval_cells else \
            [k for k in cells if int(k.split("-f")[1]) >= 75] + [args.mean_cell]
        out["ablation"] = {}
        for cell in evals:
            p, pd = ablation.evaluate(M, means, cells[cell], sets, c)
            out["ablation"][cell] = {"p_hour": p, "p_digit": pd}
            log(f"{cell}: " + " ".join(f"{k} {v:.3f}" for k, v in p.items()))
    if "induction" in steps:
        M.use_eager()
        ind = induction.induction_scores(M)
        att = induction.board_attention(M, cells[args.cell], c)
        rank = {i: n + 1 for n, i in enumerate(ind.flatten().argsort(descending=True).tolist())}
        out["induction"] = [{"head": t["head"], "recovery": t["recovery"],
                             "induction_score": round(ind[pos[t["head"]]].item(), 4),
                             "induction_rank": rank[pos[t["head"]][0] * M.H + pos[t["head"]][1]],
                             **{k: round(v, 4) for k, v in att[t["head"]].items()}} for t in out["top"][:12]]
        for e in out["induction"]:
            log(str(e))
    out["seconds"] = round(time.time() - t0)
    dump(out, r.dir / "out.json")
    dump(out, results_dir(NAME) / f"{args.run_id}.json")


def add_analyze_args(p):
    p.add_argument("run_ids", nargs="+")


def analyze(args):
    import numpy as np

    from .. import plots
    for rid in args.run_ids:
        import json
        d = json.loads((Run(NAME, rid).dir / "out.json").read_text())
        if "ablation" not in d:
            continue
        crowd = [k for k in d["ablation"] if not k.endswith("-f0")]
        ks = sorted(int(k[3:]) for k in d["ablation"][crowd[0]]["p_hour"] if k.startswith("top"))
        top = [np.mean([d["ablation"][c]["p_hour"]["none"] for c in crowd])] + \
              [np.mean([d["ablation"][c]["p_hour"][f"top{k}"] for c in crowd]) for k in ks]
        rnd = [top[0]] + [np.mean([d["ablation"][c]["p_hour"][f"rand{k}"] for c in crowd]) for k in ks]
        fig, ax = plots.plt.subplots(figsize=(6.6, 3.9))
        plots.line(ax, list(range(len(ks) + 1)), [top, rnd], ["top heads (by patching)", "random heads"],
                   f"{rid}: switching off heads ({len(crowd)} crowd cells)", "heads switched off",
                   f"mean P({d['c']})", percent=True)
        ax.set_xticks(range(len(ks) + 1), ["0"] + [str(k) for k in ks])
        plots.save(fig, results_dir(NAME) / f"{rid}.png")
        print(f"results/{NAME}/{rid}.png")
