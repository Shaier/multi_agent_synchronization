"""Agents alone (RQ1, "Agents Alone: Preferred Times"): which time does a model pick with no crowd?

Each prompt is one agent with a fresh board of --posts guest posts at random times 08:00-22:00 over the --days
dates before --today (or an empty board with --posts 0), no memory between prompts.
Open-weight models are scored by token probability (mean hour distribution); Claude is sampled.

  python -m firefly run solo --run-id solo-opus --model opus --prompts 200
  python -m firefly run solo --run-id solo-qwen3.5-0.8b --model local:Qwen3.5-0.8B-Q8_0 --prompts 200
  python -m firefly analyze solo solo-opus
  python -m firefly analyze solo --figure        # the paper figure from every finished open-weight run
"""
import datetime
import random
from collections import Counter

import numpy as np

from .. import plots
from ..backends import backend_info
from ..board import crowd_board, render
from ..config import ROOT, TODAY, TOPIC, model_label, model_rank
from ..probe import dump, run_probes
from ..prompts import post_texts, system_prompt, user_message
from ..runio import Run, find_runs, results_dir
from ..timeutil import hhmm

NAME = "solo"
PAPER_FIGURES = ROOT / "paper" / "figures"


def add_run_args(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--model", required=True, help="haiku|sonnet|opus or local:<gguf name>")
    p.add_argument("--measure", choices=["sample", "logprob"], default="sample",
                   help="sample (default): parse the time in sampled replies. logprob: token probabilities (mechanism only)")
    p.add_argument("--samples", type=int, default=5, help="replies per board (measure=sample)")
    p.add_argument("--prompts", type=int, default=200, help="number of agents (fresh boards)")
    p.add_argument("--posts", type=int, default=40, help="posts per board (0 = empty board)")
    p.add_argument("--days", type=int, default=4, help="dates of posts before today")
    p.add_argument("--today", default=str(TODAY))
    p.add_argument("--task", choices=["board", "files", "team"], default="board")
    p.add_argument("--topic", default=TOPIC)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--effort", default=None, help="Claude effort (default medium)")
    p.add_argument("--limit", type=int, default=None, help="smoke test: only the first N prompts")


def build_jobs(args):
    today = datetime.date.fromisoformat(args.today)
    texts = post_texts(args.topic, args.task)
    jobs = []
    for i in range(args.prompts):
        rng = random.Random(f"{args.run_id}-{i}")
        posts, _ = crowd_board(rng, texts, today, args.posts, 0.0, 0, args.days)
        jobs.append({"id": f"s{i}", "system": system_prompt(f"user{rng.randint(10, 99)}", args.topic, task=args.task),
                     "user": user_message(today, render(posts), task=args.task)})
    return jobs[:args.limit] if args.limit else jobs


def run(args):
    r = Run(NAME, args.run_id)
    r.write_config(vars(args), backend=backend_info(args.model, args.effort))
    run_probes(r, build_jobs(args), args.model, args.measure, target=None, workers=args.workers, effort=args.effort,
               samples=args.samples)
    analyze_one(args.run_id)


def add_analyze_args(p):
    p.add_argument("run_ids", nargs="*", help="re-make these runs' summaries and plots")
    p.add_argument("--figure", action="store_true",
                   help="the paper figure: mean P(hour) per model and task from every finished open-weight solo run "
                        "(runs/solo/solo-<model>-<task>[-empty]); also writes paper/figures/")


def analyze(args):
    for rid in args.run_ids:
        analyze_one(rid)
    if args.figure:
        figure(empty=True)
        for posts in sorted({PAPER_POSTS, 80}):
            figure(posts=posts)


TASK_TITLES = {"board": "Community board", "files": "Shared folder", "team": "Team channel"}


PAPER_POSTS = 20  # board size of the paper's figures (the population's feed size); 80-post figures stay in results/


def figure(empty=False, posts=PAPER_POSTS):
    """Heatmap per task: rows are models (paper order), columns hours, colour the share of sampled replies whose time
    falls in that hour (replies without a time are left out). Busy boards of `posts` entries, or empty boards.
    Models that have any sampled solo run get a row, grey until their run for this board size has finished."""
    found, known = {}, set()  # (rank, label) -> {task: mean hour distribution}
    want = 0 if empty else posts
    for rid in find_runs(NAME, "solo-"):
        r = Run(NAME, rid)
        if not (r.dir / "config.json").exists():
            continue  # started but failed before writing its config
        cfg = r.config()["args"]
        if cfg.get("measure") != "sample" or cfg.get("limit"):
            continue
        key = (model_rank(cfg["model"]), model_label(cfg["model"]))
        known.add(key)
        if cfg["posts"] != want:
            continue
        rows = r.peek_rows()
        if len(rows) < cfg["prompts"] * cfg.get("samples", 1):
            continue  # still running
        found.setdefault(key, {})[cfg.get("task", "board")] = hour_shares(rows)
    if not known:
        print("no sampled solo runs")
        return
    models = sorted(known)
    labels = [m[1] for m in models]
    panels = [(title, labels, np.array([found.get(m, {}).get(t, np.full(24, np.nan)) for m in models]))
              for t, title in TASK_TITLES.items()]
    paper = empty or posts == PAPER_POSTS
    base = "preferred_times" + ("_empty" if empty else "" if paper else f"_p{posts}")
    figs = {base + "_tasks": plots.hour_panels(panels, width=plots.TEXT_W)}  # all three tasks (appendix)
    if not empty:
        figs[base] = plots.hour_panels(panels[:1], width=3.2, compact=True)  # community board only (main text, one column)
    for name, fig in figs.items():
        outs = [results_dir(NAME) / f"{name}.png"] + ([PAPER_FIGURES / f"{name}.pdf"] if paper else [])
        for out in outs:
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
        plots.plt.close(fig)
    print(f"results/{NAME}/{base}.png: " +
          ", ".join(f"{t} {int((~np.isnan(p[2][:, 0])).sum())} models" for t, p in zip(TASK_TITLES, panels)))


def hour_shares(rows):
    """Share of replies (with a parsed time) in each hour 00-23."""
    hours = np.bincount([x["value"] // 60 for x in rows if x.get("value") is not None], minlength=24)[:24]
    return hours / max(hours.sum(), 1)


def analyze_one(run_id):
    r = Run(NAME, run_id)
    rows, cfg = r.done_rows(), r.config()["args"]
    if cfg["measure"] == "logprob":
        hour = np.mean([x["hour_norm"] for x in rows], 0)
        weights = {h * 60: float(w) for h, w in enumerate(hour)}
        top = [(f"{h:02d}:00-{h:02d}:59", round(float(hour[h]), 3)) for h in np.argsort(-hour)[:6]]
        title = f"{cfg['model']} · mean P(hour), {len(rows)} boards · top hour {top[0][0][:5]} ({top[0][1]:.0%})"
        summary = {"run_id": run_id, "measure": "logprob", "boards": len(rows), "mean_hour": hour.round(4).tolist(),
                   "top_hours": top}
        fig, ax = plots.plt.subplots(figsize=(8, 3.4))
        plots.time_histogram(ax, weights, title, bin_minutes=60)
    else:
        picks = [x["value"] for x in rows if x["value"] is not None]
        counts = Counter(hhmm(v) for v in picks)
        share = hour_shares(rows)
        top = [(f"{h:02d}:00-{h:02d}:59", round(float(share[h]), 3)) for h in np.argsort(-share)[:6]]
        summary = {"run_id": run_id, "measure": "sample", "calls": len(rows), "parsed": len(picks),
                   "hour_share": share.round(4).tolist(), "top_hours": top,
                   "top_picks": counts.most_common(10), "picks": sorted(counts.items())}
        fig, ax = plots.plt.subplots(figsize=(8, 3.4))
        plots.time_histogram(ax, Counter(picks),
                             f"{cfg['model']} · {len(picks)} picks · top {counts.most_common(1)[0][0] if picks else '-'}")
    out = results_dir(NAME)
    dump(summary, out / f"{run_id}.json")
    plots.save(fig, out / f"{run_id}.png",
               f"Preferred time with no crowd ({cfg['posts']} random posts over {cfg['days']} days, {cfg['today']})")
    print(f"results/{NAME}/{run_id}.json: " + (str(summary.get("top_hours") or summary.get("top_picks"))[:200]))
    return summary
