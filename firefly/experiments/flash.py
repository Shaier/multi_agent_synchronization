"""Flash statistics (RQ2, "Flash Statistics"): agents that check many times a day, each call back at the time it chose.
See firefly/flash.py for the simulation.

  python -m firefly run flash --run-id flash-qwen3-0.6b-coupled --model local:Qwen3-0.6B-Q8_0
  python -m firefly run flash --run-id flash-qwen3-0.6b-coupled --model local:Qwen3-0.6B-Q8_0 --days 14   # extend
  python -m firefly analyze flash flash-qwen3-0.6b-coupled
"""
from collections import Counter

import numpy as np

from .. import plots
from ..backends import backend_info
from ..flash import Flash, FlashSettings
from ..probe import dump
from ..runio import Run, results_dir

NAME = "flash"


def add_run_args(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--agents", type=int, default=50)
    p.add_argument("--days", type=int, default=7, help="simulated days (raise it on a finished run to extend it)")
    p.add_argument("--own", type=int, default=4, help="own last posts shown")
    p.add_argument("--others", type=int, default=16, help="others' posts shown, drawn from the window")
    p.add_argument("--window-h", type=int, default=24, help="hours of the others' posts to draw from")
    p.add_argument("--batch-min", type=int, default=10, help="checks this close together run in parallel")
    p.add_argument("--condition", choices=["coupled", "blind"], default="coupled")
    p.add_argument("--task", choices=["board", "files", "team", "market", "server"], default="board")
    p.add_argument("--capacity", type=int, default=5, help="server task: requests per 10-minute window before 429")
    p.add_argument("--workers", type=int, default=8)


def run(args):
    s = FlashSettings(model=args.model, agents=args.agents, days=args.days, own=args.own, others=args.others,
                      window_h=args.window_h, batch_min=args.batch_min, condition=args.condition, task=args.task,
                      capacity=args.capacity)
    r = Run(NAME, args.run_id)
    sim = Flash(s, r, workers=args.workers)
    a = vars(args)
    old = r.config()["args"] if (r.dir / "config.json").exists() else {"capacity": None}
    if a["task"] != "server" and "capacity" not in old:
        a = {k: v for k, v in a.items() if k != "capacity"}  # runs started before --capacity existed (unused off server)
    r.write_config(a, backend=backend_info(args.model), simulation=sim.describe())
    sim.simulate()
    analyze_one(args.run_id)


def add_analyze_args(p):
    p.add_argument("run_ids", nargs="*")
    p.add_argument("--paper", action="store_true", help="Section 5.2 figure flash_fireflies from every finished flash-<model>-coupled run, and "
                   "results/flash/flash_summary.json (both conditions, over the last --last days)")
    p.add_argument("--last", type=int, default=10)
    p.add_argument("--tasks", nargs="*", default=[], choices=["market", "server"],
                   help="Sections 8.3/8.4 summaries over days 11-30 of every flash-<task>-* run (results/flash/<task>_summary.json)")


def analyze(args):
    for rid in args.run_ids:
        analyze_one(rid)
    if args.paper:
        paper_figure(args.last)
    for task in args.tasks:
        task_summary(task)


def paper_figure(last=10):
    """Section 5.2 (Figure flash_fireflies): per model, every minute of days 0-60 at which agents checked, brighter the
    more agents checked then (day 0: the random starting posts). Also writes results/flash/flash_summary.json with
    checks per agent a day, median minutes between checks and agents at the busiest minute over the last `last` days,
    real and scrambled."""
    from ..config import ROOT, model_label, model_rank
    from ..flash import setup
    from ..runio import find_runs
    summary, panels = {}, {}
    for rid in find_runs(NAME, "flash-"):
        if rid.startswith(("flash-market", "flash-server")):
            continue
        r = Run(NAME, rid)
        cfg = r.config()
        a = cfg["args"]
        rows = [x for x in r.peek_rows() if x["day"] <= 60]
        end = min(a["days"], 60)
        per = [d for d in daily(rows, a["agents"]) if end - last < d["day"] <= end]
        summary.setdefault(model_label(a["model"]), {})[a["condition"]] = {
            k: float(np.mean([d[k] for d in per])) for k in ("checks_per_agent", "median_gap_min", "most_at_one_minute")}
        if a["condition"] == "coupled":
            names, posts, _ = setup(rid, a["agents"], cfg["simulation"]["settings"]["own"])
            assert names == cfg["simulation"]["agents"], rid  # the recomputed start is this run's
            c = Counter((x["day"], x["at"] % 1440) for x in rows)
            c.update((0, t % 1440) for t, _ in posts)
            panels[a["model"]] = c
    dump({"last_days": last, "models": summary}, results_dir(NAME) / "flash_summary.json")
    models = sorted(panels, key=model_rank)
    fig = plots.flash_fireflies([(model_label(m), panels[m]) for m in models])
    for o in (results_dir(NAME) / "flash_fireflies.png", ROOT / "paper" / "figures" / "flash_fireflies.pdf"):
        fig.savefig(o, dpi=300, facecolor=fig.get_facecolor())
    plots.plt.close(fig)
    print(f"flash_fireflies: {len(models)} models")


def task_summary(task, days=30, settle=10, capacity=5):
    """Sections 8.3 and 8.4: for every flash-<task>-<model>-<condition> run that reached `days` days, over days
    settle+1..days: checks per agent a day, agents at the day's busiest minute, requests in the day's busiest fixed
    10-minute window, and (server) the share of requests refused, recomputed from the capacity (first come, first
    served within each 10-minute window, as firefly.flash.Flash.served). Runs that went on to 60 days are cut at `days`.
    Writes results/flash/<task>_summary.json."""
    from ..config import model_label, model_rank
    from ..runio import find_runs
    out = {}
    for rid in find_runs(NAME, f"flash-{task}-"):
        r = Run(NAME, rid)
        a = r.config()["args"]
        rows = [x for x in r.peek_rows() if x["day"] <= days]
        if not rows or max(x["day"] for x in rows) < days:
            continue
        reqs = sorted((x["at"], x["agent"]) for x in rows)
        win = Counter(t // 10 for t, _ in reqs)
        rank, refused = Counter(), set()
        for t, ag in reqs:  # sorted by (minute, agent), as the simulation orders a window
            if rank[t // 10] >= capacity:
                refused.add((t, ag))
            rank[t // 10] += 1
        per = []
        for d in range(settle + 1, days + 1):
            day = [(t, ag) for t, ag in reqs if (t // 1440) + 1 == d]
            if not day:
                continue
            per.append({"checks": len(day) / a["agents"], "busiest_minute": max(Counter(t for t, _ in day).values()),
                        "busiest_10min": max(win[t // 10] for t, _ in day),
                        "refused": sum(x in refused for x in day) / len(day)})
        out.setdefault(model_label(a["model"]), {"rank": model_rank(a["model"])})[a["condition"]] = {
            k: float(np.mean([p[k] for p in per])) for k in per[0]} | {"run_id": rid, "run_days": a["days"]}
    dump({"task": task, "days": [settle + 1, days], "capacity": capacity, "models": out},
         results_dir(NAME) / f"{task}_summary.json")
    for m, v in sorted(out.items(), key=lambda kv: kv[1]["rank"]):
        print(f"{m:16s} " + "  ".join(
            f"{c}: {v[c]['checks']:4.1f}/day busiest {v[c]['busiest_minute']:4.1f} 10min {v[c]['busiest_10min']:4.1f}"
            + (f" refused {v[c]['refused']:.0%}" if task == "server" else "") for c in ("coupled", "blind") if c in v))
    return out


def daily(rows, agents):
    """Per day: checks per agent, median minutes between an agent's consecutive checks, and the mean number of agents
    checking at the same exact minute as a check (1 = alone)."""
    out = []
    by_agent = {}
    for r in sorted(rows, key=lambda r: r["at"]):
        by_agent.setdefault(r["agent"], []).append(r["at"])
    for d in sorted({r["day"] for r in rows}):
        ats = [r["at"] for r in rows if r["day"] == d]
        same = Counter(ats)
        gaps = [b - a for ts in by_agent.values() for a, b in zip(ts, ts[1:]) if (a // 1440) + 1 == d]
        out.append({"day": d, "checks": len(ats), "checks_per_agent": len(ats) / agents,
                    "median_gap_min": float(np.median(gaps)) if gaps else None,
                    "together": float(np.mean([same[t] for t in ats])),
                    "most_at_one_minute": max(same.values())})
    return out


def analyze_one(run_id):
    r = Run(NAME, run_id)
    rows, cfg = r.peek_rows(), r.config()["args"]
    per_day = daily(rows, cfg["agents"])
    out = results_dir(NAME)
    dump({"run_id": run_id, "model": cfg["model"], "condition": cfg["condition"], "daily": per_day},
         out / f"{run_id}.json")
    fig, axes = plots.plt.subplots(1, 3, figsize=(12, 3.4))
    days = [d["day"] for d in per_day]
    for ax, key, label in zip(axes, ["checks_per_agent", "median_gap_min", "together"],
                              ["checks per agent", "median minutes between checks", "agents per check minute"]):
        ax.plot(days, [d[key] for d in per_day], marker="o")
        ax.set_xlabel("day")
        ax.set_title(label, fontsize=10)
    plots.save(fig, out / f"{run_id}.png", f"{cfg['model']} · {cfg['condition']}")
    print(f"results/{NAME}/{run_id}.json written ({len(rows)} rows)")
