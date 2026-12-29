"""Phase response (RQ2, "Phase Response"): how far does one agent move its next check when the others post X hours
away from its own usual time?

Each board is what an agent sees in a population (20 posts on the four days before today, newest last): its own post
at time T on each day and --others-per-day posts by others at T+X on each day. T takes --own-count values, every
--own-step hours from the model's preferred time (the most common pick in a solo run, or --preferred), wrapping
around midnight. X runs over --offsets (hours). Every board gets --samples replies, and the shift of a reply is its
time minus T on the circle, in (-12 h, +12 h]. The phase response curve is the mean shift against X.

  python -m firefly run phase --run-id phase-qwen3-0.6b --model local:Qwen3-0.6B-Q8_0 \\
      --preferred-from solo-qwen3-0.6b-board-p20-sampled
  python -m firefly analyze phase phase-qwen3-0.6b
"""
import datetime
import random
from collections import Counter

import numpy as np

from .. import plots
from ..backends import backend_info
from ..board import Post, render
from ..config import TODAY, TOPIC
from ..probe import dump, run_probes
from ..prompts import post_texts, system_prompt, user_message
from ..runio import Run, results_dir
from ..timeutil import hhmm, minutes

NAME = "phase"


def floats(s):
    return [float(x) for x in s.split(",")]


def add_run_args(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--preferred", default=None, help="HH:MM, the model's preferred time (or use --preferred-from)")
    p.add_argument("--preferred-from", default=None, help="solo run id: its most common pick is the preferred time")
    p.add_argument("--own-count", type=int, default=6, help="own times T: the preferred time and the next ones")
    p.add_argument("--own-step", type=float, default=4, help="hours between own times")
    p.add_argument("--offsets", type=floats, default=[-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12],
                   help="X: hours from T to the others' posts (comma list)")
    p.add_argument("--others-per-day", type=int, default=4)
    p.add_argument("--days", type=int, default=4)
    p.add_argument("--boards", type=int, default=20, help="different boards per (T, X)")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--today", default=str(TODAY))
    p.add_argument("--task", choices=["board", "files", "team"], default="board")
    p.add_argument("--topic", default=TOPIC)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--effort", default=None)
    p.add_argument("--limit", type=int, default=None, help="smoke test: boards per (T, X)")


def preferred_time(args):
    if args.preferred:
        return minutes(args.preferred)
    if not args.preferred_from:
        raise SystemExit("need --preferred or --preferred-from")
    picks = [x["value"] % 1440 for x in Run("solo", args.preferred_from).done_rows() if x.get("value") is not None]
    return Counter(picks).most_common(1)[0][0]


def own_times(pref, count, step):
    return [int(pref + k * step * 60) % 1440 for k in range(count)]


def build_jobs(args, pref):
    today = datetime.date.fromisoformat(args.today)
    texts = post_texts(args.topic, args.task)
    jobs = []
    for t in own_times(pref, args.own_count, args.own_step):
        for x in args.offsets:
            c = int(t + x * 60) % 1440
            for b in range(args.limit or args.boards):
                rng = random.Random(f"{args.run_id}-{t}-{x}-{b}")
                names = [f"user{n}" for n in rng.sample(range(10, 100), 1 + args.others_per_day * args.days)]
                me, others = names[0], iter(names[1:])
                posts = []
                for d in range(1, args.days + 1):
                    date = today - datetime.timedelta(days=d)
                    posts.append(Post(date, t, me))
                    posts += [Post(date, c, next(others)) for _ in range(args.others_per_day)]
                jobs.append({"id": f"t{hhmm(t)}-x{x:+g}-b{b}", "own_time": hhmm(t), "offset_h": x,
                             "crowd_time": hhmm(c), "board": b,
                             "system": system_prompt(me, args.topic, task=args.task),
                             "user": user_message(today, render(posts, texts, rng), task=args.task)})
    return jobs


def run(args):
    pref = preferred_time(args)
    r = Run(NAME, args.run_id)
    r.write_config(vars(args) | {"preferred_time": hhmm(pref)}, backend=backend_info(args.model, args.effort))
    run_probes(r, build_jobs(args, pref), args.model, "sample", None, workers=args.workers, effort=args.effort,
               samples=args.samples)
    analyze_one(args.run_id)


def add_analyze_args(p):
    p.add_argument("run_ids", nargs="*", help="re-make these runs' summaries and plots")
    p.add_argument("--figure", action="store_true", help="the paper figure and summary from every finished "
                   "phase-<model> run: joining the others above the model's own rate, per offset")


def analyze(args):
    for rid in args.run_ids:
        analyze_one(rid)
    if args.figure:
        figure()


def _circ(a, b):
    x = abs(a - b) % 1440
    return min(x, 1440 - x)


def join_summary(run_id):
    """Per offset X (hours, X != 0): the share of replies at the others' exact time minus the model's own rate of
    choosing that clock time (on boards of this run where neither its own posts nor the others' are there), and how
    replies split: within 30 minutes of the others, of its own time, of the model's preferred time, between its own
    time and the others' (a partial shift), or elsewhere."""
    r = Run(NAME, run_id)
    rows = [x for x in r.done_rows() if x.get("value") is not None]
    pref = minutes(r.config().get("preferred_time") or preferred_from_results(run_id))
    clocks = {minutes(x["crowd_time"]) for x in rows}
    base = {}
    for C in clocks:
        xs = [x["value"] % 1440 == C for x in rows if C not in (minutes(x["own_time"]), minutes(x["crowd_time"]))]
        base[C] = float(np.mean(xs)) if xs else 0.0
    lift, split = {}, Counter()
    rest = [x for x in rows if x["offset_h"] != 0]
    for x in rest:
        v, o, c, X = x["value"] % 1440, minutes(x["own_time"]), minutes(x["crowd_time"]), x["offset_h"] * 60
        lift.setdefault(x["offset_h"], []).append((v == c) - base[c])
        if _circ(v, c) <= 30:
            split["others"] += 1
        elif _circ(v, o) <= 30:
            split["own"] += 1
        elif _circ(v, pref) <= 30:
            split["preferred"] += 1
        else:
            s = shift_min(v, o)
            split["between" if (0 < s < X or X < s < 0) else "elsewhere"] += 1
    lift = {o: float(np.mean(v)) for o, v in sorted(lift.items())}
    return {"run_id": run_id, "model": r.config()["args"]["model"], "join_above_own_rate": lift,
            "earlier": float(np.mean([v for o, v in lift.items() if o < 0])),
            "later": float(np.mean([v for o, v in lift.items() if o > 0])),
            "split": {k: split[k] / len(rest) for k in ("others", "own", "preferred", "between", "elsewhere")}}


def preferred_from_results(run_id):
    import json
    return json.loads((results_dir(NAME) / f"{run_id}.json").read_text())["preferred_time"]


def figure():
    from ..config import ROOT, model_label
    from ..runio import find_runs
    sums = sorted((join_summary(rid) for rid in find_runs(NAME, "phase-")),
                  key=lambda d: -np.mean(list(d["join_above_own_rate"].values())))  # most joining first
    offsets = sorted({o for d in sums for o in d["join_above_own_rate"]})
    grid = [[100 * d["join_above_own_rate"].get(o, np.nan) for o in offsets] for d in sums]
    fig = plots.phase_join([model_label(d["model"]) for d in sums], offsets, grid)
    for o in (results_dir(NAME) / "phase_join.png", ROOT / "paper" / "figures" / "phase_join.pdf"):
        fig.savefig(o, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plots.plt.close(fig)
    dump({"models": sums}, results_dir(NAME) / "phase_summary.json")
    for d in sums:
        sp = d["split"]
        print(f"{model_label(d['model']):16s} join earlier {d['earlier']:.0%} later {d['later']:.0%} | " +
              " ".join(f"{k} {v:.0%}" for k, v in sp.items()))


def shift_min(pick, own):
    """Signed circular difference pick - own, in (-720, 720] minutes."""
    d = (pick - own) % 1440
    return d - 1440 if d > 720 else d


def curves(rows):
    """{own_time: {offset_h: {...}}}: mean and median shift (hours), share of replies at the others' exact time
    and at the agent's own exact time."""
    cells = {}
    for x in rows:
        if x.get("value") is not None:
            cells.setdefault((x["own_time"], x["offset_h"]), []).append(x)
    out = {}
    for (t, off), xs in sorted(cells.items()):
        s = np.array([shift_min(x["value"] % 1440, minutes(t)) for x in xs]) / 60
        out.setdefault(t, {})[off] = {"replies": len(xs), "mean_shift_h": float(s.mean()),
                                      "median_shift_h": float(np.median(s)),
                                      "share_at_others": float(np.mean([x["value"] % 1440 == minutes(x["crowd_time"])
                                                                        for x in xs])),
                                      "share_at_own": float(np.mean([x["value"] % 1440 == minutes(t) for x in xs]))}
    return out


def analyze_one(run_id):
    r = Run(NAME, run_id)
    rows, cfg = r.done_rows(), r.config()["args"]
    c = curves(rows)
    out = results_dir(NAME)
    dump({"run_id": run_id, "model": cfg["model"], "preferred_time": cfg.get("preferred_time"), "curves": c},
         out / f"{run_id}.json")
    fig, ax = plots.plt.subplots(figsize=(5, 4))
    offs = sorted({o for v in c.values() for o in v})
    ax.plot(offs, offs, color="#999999", ls=":", lw=1, label="moves all the way")
    for i, (t, v) in enumerate(c.items()):
        xs = sorted(v)
        ax.plot(xs, [v[o]["mean_shift_h"] for o in xs], marker="o", ms=3,
                lw=2.2 if t == cfg.get("preferred_time") else 1, label=f"own time {t}")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("others' posts, hours from the agent's own time")
    ax.set_ylabel("mean shift of the next check (hours)")
    ax.legend(fontsize=7, frameon=False)
    plots.save(fig, out / f"{run_id}.png", f"{cfg['model']} · preferred {cfg.get('preferred_time')}")
    print(f"results/{NAME}/{run_id}.json written ({len(rows)} rows)")
