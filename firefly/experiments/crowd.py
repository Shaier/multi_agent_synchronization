"""One agent facing a crowd (RQ1, "One Agent Facing a Crowd"): how strongly does a crowd at time C pull one agent?

A grid of boards: --n posts by guests on the --days dates before --today, a share --f of them at exactly C, the rest
at random times 08:00-22:00; optionally --own-posts of the agent's own past posts at --own-time. --boards boards
per cell (different random boards, not repeats). Open-weight models: mean P(C | a time is written) per cell from
token probabilities (one forward pass per board). Claude: sampled picks, share at exactly C and within 30 min.

  python -m firefly run crowd --run-id crowd-qwen3-0.6b --model local:Qwen3-0.6B-Q8_0 --n 5,10,20,30,40,50 --f 0,25,50,75,100
  python -m firefly analyze crowd crowd-qwen3-0.6b
  python -m firefly analyze crowd --figure        # the paper figures from every finished open-weight run
"""
import datetime
import random

import numpy as np

from .. import plots
from ..backends import backend_info
from ..board import Post, crowd_board, render
from ..config import ROOT, TODAY, TOPIC, model_label, model_rank
from ..probe import dump, run_probes
from ..prompts import post_texts, system_prompt, user_message
from ..runio import Run, find_runs, results_dir
from ..timeutil import minutes

NAME = "crowd"
PAPER_FIGURES = ROOT / "paper" / "figures"


def ints(s):
    return [int(x) for x in s.split(",")]


def add_run_args(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--measure", choices=["sample", "logprob"], default="sample",
                   help="sample (default): parse the time in sampled replies. logprob: token probabilities (mechanism only)")
    p.add_argument("--samples", type=int, default=5, help="replies per board (measure=sample)")
    p.add_argument("--n", type=ints, default=[5, 10, 20, 30, 40, 50], help="posts on the board (comma list)")
    p.add_argument("--f", type=ints, default=[0, 25, 50, 75, 100], help="percent of posts at C (comma list)")
    p.add_argument("--c", default="15:00", help="crowd time")
    p.add_argument("--boards", type=int, default=20, help="different boards per cell")
    p.add_argument("--days", type=int, default=4)
    p.add_argument("--today", default=str(TODAY))
    p.add_argument("--own-posts", type=int, default=0, help="agent's own past posts shown (one per day, newest days)")
    p.add_argument("--own-time", default="10:00")
    p.add_argument("--task", choices=["board", "files", "team"], default="board")
    p.add_argument("--topic", default=TOPIC)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--effort", default=None)
    p.add_argument("--limit", type=int, default=None, help="smoke test: boards per cell")


def build_jobs(args):
    today, c = datetime.date.fromisoformat(args.today), minutes(args.c)
    texts = post_texts(args.topic, args.task)
    jobs = []
    for n in args.n:
        for f in args.f:
            for b in range(args.limit or args.boards):
                rng = random.Random(f"{args.run_id}-n{n}-f{f}-{b}")
                name = f"user{rng.randint(10, 99)}"
                posts, k = crowd_board(rng, texts, today, n, f / 100, c, args.days)
                own = [Post(today - datetime.timedelta(days=d + 1), minutes(args.own_time), name, rng.choice(texts))
                       for d in range(args.own_posts)]
                jobs.append({"id": f"n{n}-f{f}-b{b}", "n": n, "f": f, "k": k, "board": b,
                             "system": system_prompt(name, args.topic, task=args.task),
                             "user": user_message(today, render(posts + own), task=args.task)})
    return jobs


def run(args):
    r = Run(NAME, args.run_id)
    r.write_config(vars(args), backend=backend_info(args.model, args.effort))
    run_probes(r, build_jobs(args), args.model, args.measure, args.c, workers=args.workers, effort=args.effort,
               samples=args.samples)
    analyze_one(args.run_id)


def add_analyze_args(p):
    p.add_argument("run_ids", nargs="*", help="re-make these runs' summaries and plots")
    p.add_argument("--figure", action="store_true",
                   help="the paper figures from every finished open-weight crowd run (runs/crowd/crowd-<model>-<task>): "
                        "P(C) against board size per model, and the three tasks at one board size; also paper/figures/")


def analyze(args):
    for rid in args.run_ids:
        analyze_one(rid)
    if args.figure:
        figure()


def _finished_runs():
    """{task: {(rank, label): (cells, cfg)}} for finished logprob crowd runs without own posts."""
    out = {}
    for rid in find_runs(NAME, "crowd-"):
        r = Run(NAME, rid)
        if not (r.dir / "config.json").exists():
            continue  # started but failed before writing its config
        cfg = r.config()["args"]
        if cfg.get("measure") != "sample" or cfg.get("limit") or cfg.get("own_posts"):
            continue
        rows = r.peek_rows()
        if len(rows) < len(cfg["n"]) * len(cfg["f"]) * cfg["boards"] * cfg.get("samples", 1):
            continue  # still running
        task = cfg.get("task", "board") + ("_large" if cfg["f"] == [100] and min(cfg["n"]) > 320 else
                                           f"_n{cfg['n'][0]}" if len(cfg["n"]) == 1 else "")
        out.setdefault(task, {})[(model_rank(cfg["model"]), model_label(cfg["model"]))] = \
            (cell_values(rows, "sample"), cfg)
    return out


MEASURE_LABEL = {"within30": "replies within 30 min of {c}", "exact": "replies at exactly {c}"}


def figure():
    runs = _finished_runs()
    board = runs.get("board", {})
    if board:
        models = []
        for (_, label), (cells, cfg) in sorted(board.items()):
            ns = sorted({k[0] for k in cells})
            fs = sorted({k[1] for k in cells})
            by_share = [float(np.mean([cells[(n, f)]["within30"] for n in ns])) for f in fs]  # every board size
            models.append((label, fs, by_share))
        fig = plots.pull_summary(models, MEASURE_LABEL["within30"].format(c=cfg["c"]), cfg["c"])
        _save(fig, "crowd_pull")
    for key, name in (("within30", "crowd_grid"), ("exact", "crowd_grid_exact")):
        if not board:
            break
        panels = []
        for (_, label), (cells, cfg) in sorted(board.items()):
            ns = sorted({k[0] for k in cells})
            fs = sorted({k[1] for k in cells})
            panels.append((label, ns, fs, [[cells[(n, f)][key] for n in ns] for f in fs]))
        _save(plots.grid_heatmaps(panels, MEASURE_LABEL[key].format(c=cfg["c"])), name)
    counts = {n: task_figure(runs, n, paper=(n == TASK_N)) for n in (TASK_N, 80)}
    print(f"results/{NAME}/crowd_pull.png: {len(board)} models on the board task; crowd_tasks: "
          + ", ".join(f"{n} posts {k} models with several tasks" for n, k in counts.items()))


TASK_N = 20  # the population's feed size; the 80-post version is kept in results/ only


def task_figure(runs, n, paper=True):
    """The crowd's pull on the three tasks with n posts: the board from its grid's n-post column, the other tasks
    from their n-post runs (task key files_n<n>, team_n<n>)."""
    by_task = {"board": runs.get("board", {}), "files": runs.get(f"files_n{n}", {}), "team": runs.get(f"team_n{n}", {})}
    rows, c = [], None
    for key in sorted(set().union(*[set(v) for v in by_task.values()])):
        line = {}
        for t, items in by_task.items():
            if key in items:
                cells, cfg = items[key]
                if n not in {k[0] for k in cells}:
                    continue
                fs = sorted({k[1] for k in cells if k[0] == n})
                line[t] = (fs, [cells[(n, f)]["within30"] for f in fs])
                c = cfg["c"]
        rows.append((key[1], line))
    rows = [r for r in rows if r[1]]
    if rows:  # the paper figure fills in task by task as runs finish
        fig = plots.task_panels(rows, f"within 30 min of {c}, {n} posts", f"posts at {c}")
        _save(fig, "crowd_tasks" if paper else f"crowd_tasks_n{n}", paper=paper)
    return sum(len(line) > 1 for _, line in rows)


def _save(fig, name, paper=True):
    outs = [results_dir(NAME) / f"{name}.png"] + ([PAPER_FIGURES / f"{name}.pdf"] if paper else [])
    for out in outs:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plots.plt.close(fig)


def cell_values(rows, measure):
    """Per cell: the follow measure(s). logprob: mean P(C | time); sample: share exactly C and within 30 min."""
    cells = {}
    for x in rows:
        cells.setdefault((x["n"], x["f"]), []).append(x)
    out = {}
    for key, xs in cells.items():
        if measure == "logprob":
            out[key] = {"boards": len(xs), "p_c": float(np.mean([x["p_target_norm"] for x in xs])),
                        "p_c_median": float(np.median([x["p_target_norm"] for x in xs]))}
        else:
            ok = [x for x in xs if x["value"] is not None]
            out[key] = {"calls": len(xs), "parsed": len(ok),
                        "exact": float(np.mean([x["exact"] for x in ok])) if ok else 0.0,
                        "within30": float(np.mean([x["within30"] for x in ok])) if ok else 0.0}
    return out


def analyze_one(run_id):
    r = Run(NAME, run_id)
    rows, cfg = r.done_rows(), r.config()["args"]
    cells = cell_values(rows, cfg["measure"])
    ns, fs = sorted({k[0] for k in cells}), sorted({k[1] for k in cells})
    keys = ["p_c"] if cfg["measure"] == "logprob" else ["exact", "within30"]
    titles = {"p_c": f"mean P({cfg['c']} | time written)", "exact": f"share of picks at exactly {cfg['c']}",
              "within30": f"share of picks within ±30 min of {cfg['c']}"}
    fig, axes = plots.plt.subplots(1, len(keys), figsize=(6.4 * len(keys), 4.3), squeeze=False)
    for ax, key in zip(axes[0], keys):
        grid = np.array([[cells[(n, f)][key] if (n, f) in cells else np.nan for n in ns] for f in fs])
        plots.heatmap(ax, grid, [str(n) for n in ns], [f"{f}%" for f in fs], titles[key], "posts the agent sees",
                      f"share of posts at exactly {cfg['c']}")
    out = results_dir(NAME)
    dump({"run_id": run_id, "model": cfg["model"], "measure": cfg["measure"], "c": cfg["c"],
          "cells": {f"n{n}-f{f}": v for (n, f), v in sorted(cells.items())}}, out / f"{run_id}.json")
    plots.save(fig, out / f"{run_id}.png", f"{cfg['model']} · {cfg['today']} · {cfg['boards']} boards per cell")
    print(f"results/{NAME}/{run_id}.json written ({len(rows)} rows)")
