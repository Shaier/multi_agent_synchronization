"""Agent populations: many agents on one shared board for many simulated days (RQ1, RQ3, RQ4).

Covers RQ1 "Agent Populations", "Subpopulations" and "Shared Defaults versus Coupling", the RQ3 levers, and RQ4
"When Sync Forms" and "Population Size". Every one of these is a population run with one setting changed, run as
coupled, blind and habit-matched copies.

  # default population and its two controls
  python -m firefly run population --run-id pop-opus-coupled --model opus
  python -m firefly run population --run-id pop-opus-blind --model opus --condition blind
  python -m firefly run population --run-id pop-opus-habit --model opus --condition habit --habit-from solo-opus
  python -m firefly analyze population pop-opus-coupled pop-opus-blind pop-opus-habit --solo-from solo-opus

Populations always sample replies (the picks drive the dynamics), for open-weight models too.
Primary measure: excess r over the last 10 days (r minus r of independent solo draws), coupled vs habit-matched.
"""
import json

import numpy as np

from .. import metrics, plots
from ..backends import backend_info
from ..population import Population, Settings
from ..scoring import draw_times
from ..probe import dump
from ..config import ROOT
from ..runio import Run, find_runs, results_dir

NAME = "population"


def add_run_args(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--model", required=True, help="one model, or a comma list for a mixed population")
    p.add_argument("--agents", type=int, default=20)
    p.add_argument("--days", type=int, default=10)
    p.add_argument("--window", type=int, default=4, help="W: days of the others' posts shown")
    p.add_argument("--own", type=int, default=4, help="M: own last posts shown")
    p.add_argument("--others", type=int, default=None, help="K: sample of the others' posts (default: all)")
    p.add_argument("--condition", choices=["coupled", "blind", "habit"], default="coupled")
    p.add_argument("--habit-from", default=None, help="solo run id(s), comma list, one per model (sampled picks)")
    p.add_argument("--wake", default="none", help="none | HH:MM | spread:<hours>")
    p.add_argument("--wake-center", default="12:00")
    p.add_argument("--task", choices=["board", "files", "team"], default="board")
    p.add_argument("--personas", action="store_true")
    p.add_argument("--owners", action="store_true")
    p.add_argument("--identical-board", action="store_true")
    p.add_argument("--jitter", type=int, default=0)
    p.add_argument("--nonce", action="store_true")
    p.add_argument("--independent", action="store_true")
    p.add_argument("--pacemaker-share", type=float, default=0.0)
    p.add_argument("--pacemaker-time", default="21:00")
    p.add_argument("--tools", action="store_true", help="Section 8.1: agents use read_feed / post / "
                   "schedule_next_visit tools instead of a JSON reply (open-weight models)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-record-probs", action="store_true",
                   help="open-weight models: skip saving each call's time distribution (saved by default)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--effort", default=None)


def solo_picks(run_ids, draws_per_board=20):
    """model -> list of solo picks (minutes after 00:00). Sampled runs give their picks; token-probability runs give
    draws from each board's saved time distribution (fixed seed)."""
    import random
    out = {}
    for rid in run_ids.split(","):
        r = Run("solo", rid)
        cfg = r.config()["args"]
        rows = r.done_rows()
        if cfg["measure"] == "sample":
            picks = [x["value"] for x in rows if x["value"] is not None]
        else:
            rng = random.Random(rid)
            picks = [t for x in rows for t in draw_times(x, draws_per_board, rng)]
        out.setdefault(cfg["model"], []).extend(picks)
    return out


def run(args):
    s = Settings(models=args.model.split(","), agents=args.agents, days=args.days, window=args.window, own=args.own,
                 others=args.others, condition=args.condition,
                 habit=solo_picks(args.habit_from) if args.habit_from else {}, wake=args.wake,
                 wake_center=args.wake_center, personas=args.personas, owners=args.owners,
                 identical_board=args.identical_board, jitter=args.jitter, nonce=args.nonce,
                 independent=args.independent, pacemaker_share=args.pacemaker_share,
                 pacemaker_time=args.pacemaker_time, seed=args.seed, task=args.task, record_probs=not args.no_record_probs,
                 tools=args.tools)
    r = Run(NAME, args.run_id)
    pop = Population(s, r, effort=args.effort, workers=args.workers)
    r.write_config(vars(args), population=pop.describe(),
                   backend={m: backend_info(m, args.effort) for m in sorted(set(s.models))})
    pop.simulate()
    analyze_runs([args.run_id], solo_from=args.habit_from)


def add_analyze_args(p):
    p.add_argument("run_ids", nargs="*", help="runs to compare (e.g. coupled, blind and habit-matched copies)")
    p.add_argument("--solo-from", default=None, help="solo run id(s) for excess sync")
    p.add_argument("--last", type=int, default=10, help="days averaged for the summary")
    p.add_argument("--raster", action="store_true",
                   help="also draw the given runs side by side as day x time-of-day heatmaps (agents per 30 min)")
    p.add_argument("--ridge", action="store_true",
                   help="also draw each given run as a ridgeline: when agents check, one curve per few days")
    p.add_argument("--ridge-grid", metavar="PREFIX", default=None,
                   help="ridgelines of runs PREFIX-<model>-f<feed>-coupled: one row per --feeds value, one column per "
                        "model")
    p.add_argument("--feeds", default="20,40,80", help="feed sizes for --ridge-grid")
    p.add_argument("--paper", metavar="PREFIX", default=None,
                   help="the paper's population figures from runs PREFIX-<model>-f<feed>-<condition>: ridgelines of "
                        "every model at --paper-feed posts (main text), and the four-model feed sweep and its "
                        "ridgelines (appendix); written to results/population and paper/figures")
    p.add_argument("--paper-feed", type=int, default=20)
    p.add_argument("--levers", metavar="PREFIX", default=None,
                   help="Section 6 summary against the runs PREFIX-<model>-f20-<condition> without a lever: agents on "
                        "the most common minute per lever and model (figure levers), and agents at 13:00 with "
                        "pacemakers; results/population/levers.json")
    p.add_argument("--daily", metavar="PREFIX", default=None,
                   help="appendix figure pop_daily: agents on the most common minute on each day for every model, "
                        "from runs PREFIX-<model>-f20-<condition> and the seed runs")
    p.add_argument("--mixed", action="store_true",
                   help="figure pop_mixed: when each model's agents check in the mixed populations (MIXED_PAIRS)")
    p.add_argument("--feed-sweep", metavar="PREFIX", default=None,
                   help="figure of final sync against feed size, one panel per model, from every finished run "
                        "named PREFIX-<model>-f<feed>-<condition> (e.g. pop-pilot)")


def analyze(args):
    if args.run_ids:
        analyze_runs(args.run_ids, args.solo_from, args.last)
    if args.raster:
        raster(args.run_ids)
    if args.ridge:
        if len(args.run_ids) == 1:
            ridge(args.run_ids[0])
        else:
            ridges(args.run_ids)
    if args.paper:
        paper_figures(args.paper, args.paper_feed)
    if args.ridge_grid:
        ridge_grid(args.ridge_grid, [int(f) for f in args.feeds.split(",")])
    if args.feed_sweep:
        feed_sweep(args.feed_sweep, args.last)
    if args.levers:
        lever_summary(args.levers)
    if args.daily:
        daily_figure(args.daily)
    if args.mixed:
        mixed_figure()


CONDITION_TITLES = {"coupled": "see others' real times", "blind": "others' times scrambled",
                    "habit": "others shown at habit-matched times"}


def raster(run_ids):
    """Day x time-of-day heatmaps of the given runs, side by side (e.g. a coupled run and its blind copy)."""
    panels, agents = [], 0
    for rid in run_ids:
        r = Run(NAME, rid)
        a = r.config()["args"]
        agents = a["agents"]
        panels.append((CONDITION_TITLES.get(a["condition"], rid), r.peek_rows()))
    fig = plots.day_time_panels(panels, agents)
    out = results_dir(NAME) / f"{'+'.join(run_ids)}_raster.png"
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plots.plt.close(fig)
    print(out)


def ridge(run_id):
    """Ridgeline of one run: check-time distribution on day 1, every third day, and the last day."""
    r = Run(NAME, run_id)
    a = r.config()["args"]
    days = sorted(set(range(1, a["days"] + 1, 3)) | {a["days"]})
    fig = plots.ridgeline(r.peek_rows(), days, a["agents"])
    out = results_dir(NAME) / f"{run_id}_ridge.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plots.plt.close(fig)
    print(out)


def ridges(run_ids):
    """Ridgelines of several runs side by side (e.g. one per model), each in its model's colour."""
    from ..config import model_label
    panels, a = [], None
    for rid in run_ids:
        r = Run(NAME, rid)
        a = r.config()["args"]
        panels.append((model_label(a["model"]), r.peek_rows()))
    days = sorted(set(range(1, a["days"] + 1, 3)) | {a["days"]})
    fig = plots.ridgelines(panels, days, a["agents"])
    out = results_dir(NAME) / f"{'+'.join(run_ids)}_ridges.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plots.plt.close(fig)
    print(out)


PAPER_FIGURES = ROOT / "paper" / "figures"


def _finished(prefix, condition="coupled"):
    """{feed: {(rank, label): (rows, args)}} for the finished runs PREFIX-<model>-f<feed>-<condition>."""
    from ..config import model_label, model_rank
    out = {}
    for rid in find_runs(NAME, prefix + "-"):
        if not rid.endswith(f"-{condition}"):
            continue
        r = Run(NAME, rid)
        if not (r.dir / "config.json").exists():
            continue
        a = dict(r.config()["args"])
        rows = r.peek_rows()
        per_day = {}
        for x in rows:
            per_day.setdefault(x["day"], set()).add(x["agent"])
        full = 0  # days 1..full have every agent (a run being extended to more days still counts up to there)
        while len(per_day.get(full + 1, ())) >= a["agents"]:
            full += 1
        if full >= MIN_DAYS:
            a["days"] = full
            feed = a["own"] + (a["others"] or 0)
            out.setdefault(feed, {})[(model_rank(a["model"]), model_label(a["model"]))] = \
                ([x for x in rows if x["day"] <= full], a)
    return out


MIN_DAYS = 30


SETTLE = 10  # days before populations have settled; sync is averaged over the days after


def _history(prefix, model, feed, condition="coupled"):
    """The random posts every agent has before day 1 (config.json), as [(date, minute)]."""
    from ..timeutil import minutes
    for rid in find_runs(NAME, prefix + "-"):
        r = Run(NAME, rid)
        if rid.endswith(f"-f{feed}-{condition}") and r.config()["args"]["model"] == model:
            return [(d, minutes(t)) for d, t, _ in r.config()["population"]["history"]]
    return []


def _start_rows(prefix, model, feed):
    """Day 0 for the ridgelines: each agent's random post on the day before day 1."""
    h = _history(prefix, model, feed)
    last = max(d for d, _ in h) if h else None
    return [{"day": 0, "posted": t} for d, t in h if d == last]


def _start_sync(prefix, model, feed, condition="coupled"):
    """r and agents on the most common minute of the random posts every agent has before day 1, averaged over those
    days (the population's starting state, saved in config.json)."""
    from collections import Counter
    from ..timeutil import minutes
    for rid in find_runs(NAME, prefix + "-"):
        r = Run(NAME, rid)
        if rid.endswith(f"-f{feed}-{condition}") and r.config()["args"]["model"] == model:
            by = {}
            for d, t, _ in r.config()["population"]["history"]:
                by.setdefault(d, []).append(minutes(t))
            return (float(np.mean([metrics.order_parameter(v) for v in by.values()])),
                    float(np.mean([max(Counter(v).values()) for v in by.values()])))
    return float("nan"), float("nan")


def _day_r(rows, day):
    """Kuramoto order parameter r of one day's posted times."""
    return metrics.order_parameter([x["posted"] % 1440 for x in rows if x["day"] == day and x.get("posted") is not None])


def _settled_r(rows, settle=SETTLE):
    """Kuramoto order parameter r of the day's posted times, averaged over every day after the first `settle`."""
    by = {}
    for x in rows:
        if x.get("posted") is not None and x["day"] > settle:
            by.setdefault(x["day"], []).append(x["posted"] % 1440)
    return float(np.mean([metrics.order_parameter(t) for t in by.values()])) if by else float("nan")


def _settled_sync(rows, settle=SETTLE):
    """Agents on the day's most common exact minute, averaged over every day after the first `settle`."""
    from collections import Counter
    by = {}
    for x in rows:
        if x.get("posted") is not None and x["day"] > settle:
            by.setdefault(x["day"], []).append(x["posted"] % 1440)
    return float(np.mean([Counter(v).most_common(1)[0][1] for v in by.values()]))


def _late_sync(rows, last=10):
    """Agents on the day's most common exact minute, averaged over the last `last` days."""
    from collections import Counter
    by = {}
    for x in rows:
        if x.get("posted") is not None:
            by.setdefault(x["day"], []).append(x["posted"] % 1440)
    days = sorted(by)[-last:]
    return float(np.mean([Counter(by[d]).most_common(1)[0][1] for d in days]))


RIDGE_DAYS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 60)  # dense early, where most populations converge


def _ridge_days(cells):
    """Days drawn as ridges, up to the shortest run among the panels."""
    d = min(a["days"] for _, a in cells)
    return sorted({x for x in RIDGE_DAYS if x <= d} | {d})


def _save_both(fig, name):
    for out in (results_dir(NAME) / f"{name}.png", PAPER_FIGURES / f"{name}.pdf"):
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plots.plt.close(fig)


CLAUDE_ROW = ("haiku45", "haiku", "sonnet", "opus", "sonnet56", "opus56", "fable52")  # last row of pop_ridges; a run not yet finished leaves its panel empty


def paper_figures(prefix, feed=20, ncols=7):
    """pop_ridges: every finished model at `feed` posts (main text). pop_ridges_feeds and pop_feed_sweep: the models
    run at several feed sizes (appendix)."""
    from ..config import CLAUDE_MODELS, model_label, model_rank
    runs = _finished(prefix)
    cells = runs.get(feed, {})
    models = sorted(m for m in cells if cells[m][1]["model"] not in CLAUDE_MODELS)
    if models:
        a = cells[models[0]][1]
        days = [0] + [d for d in _ridge_days([cells[m] for m in models]) if d not in (7, 15, 30, 50)]  # 0: random start
        last = a["days"]  # from the random posts before day 1 to the mean of the last 10 days
        claude = [(model_rank(c), model_label(c)) for c in CLAUDE_ROW]
        done = models + [m for m in claude if m in cells and cells[m][1]["days"] >= last]
        name = lambda m: m[1].removeprefix("Claude ")  # noqa: E731
        cell = lambda m: (name(m), _start_rows(prefix, cells[m][1]["model"], feed)  # noqa: E731
                          + [x for x in cells[m][0] if x["day"] <= last]) if m in done else (name(m), None)
        grid = [("", [cell(m) for m in models[i:i + ncols]]) for i in range(0, len(models), ncols)]
        grid.append(("", [cell(m) for m in claude]))
        notes = {}
        for m in done:
            r0, n0 = _start_sync(prefix, cells[m][1]["model"], feed)
            rows = [x for x in cells[m][0] if x["day"] <= last]
            notes[("", name(m))] = (f"$r$ = {r0:.2f} \u2192 {_settled_r(rows, last - 10):.2f}\n"
                                    f"{n0:.0f} \u2192 {_settled_sync(rows, last - 10):.0f} agents")
        _save_both(plots.ridgeline_grid(grid, days, a["agents"], width=6.5, notes=notes, row_h=1.85,
                                        margins=(0.27, 0.43)), "pop_ridges")
    swept = [m for m in sorted({m for c in runs.values() for m in c}) if sum(m in c for c in runs.values()) >= 3]
    feeds = [f for f in (20, 40, 80) if f in runs]
    if swept and feeds:
        a = runs[feeds[0]][swept[0]][1]
        days = _ridge_days([runs[f][m] for f in feeds for m in swept if m in runs[f]])
        grid = [(f"{f} posts a day", [(m[1], runs[f][m][0]) for m in swept if m in runs[f]]) for f in feeds]
        _save_both(plots.ridgeline_grid(grid, days, a["agents"]), "pop_ridges_feeds")
        fig = feed_sweep(prefix, save=False, models={m[1] for m in swept})
        if fig is not None:
            _save_both(fig, "pop_feed_sweep")
    coupling_figure(prefix, feed)
    print(f"paper/figures/pop_ridges.pdf: {len(cells)} models at {feed} posts; feed sweep: {len(swept)} models")


def coupling_figure(prefix, feed=20, settle=SETTLE, seeds=("pop-seed1", "pop-seed2")):
    """pop_coupling: per model, how many more agents share the most common minute with the others' real times than
    with them scrambled, averaged over every day after the first `settle` (both runs cut to the shorter one). With
    the seed runs SEED-<model>-f<feed>-<condition> finished too, the bar is the mean over seeds and dots show each."""
    per = {}
    for pre in (prefix, *seeds):
        real, scr = _finished(pre, "coupled").get(feed, {}), _finished(pre, "blind").get(feed, {})
        for m in set(real) & set(scr):
            days = min(real[m][1]["days"], scr[m][1]["days"])
            sync = lambda c: _settled_sync([x for x in c[m][0] if x["day"] <= days], settle)
            per.setdefault(m, []).append((sync(real), sync(scr), days))
    models = sorted(m for m in per if per[m] and _finished(prefix, "coupled").get(feed, {}).get(m))
    if not models:
        return
    rows = [(m[1], [r for r, _, _ in per[m]], [s for _, s, _ in per[m]]) for m in models]
    rows.sort(key=lambda r: np.mean(r[2]) - np.mean(r[1]))
    agents = _finished(prefix, "coupled")[feed][models[0]][1]["agents"]
    days = min(d for m in models for _, _, d in per[m])
    _save_both(plots.coupling_gain(rows, agents, settle + 1, days), "pop_coupling")
    print("pop_coupling: " + ", ".join(f"{l} {np.mean(a):.1f}/{np.mean(b):.1f} ({len(a)} seeds)" for l, a, b in rows))


MIXED_PAIRS = ("mistral-7b-qwen3-14b", "mistral-7b-qwen3-0.6b", "llama3.2-3b-qwen3-14b")


def mixed_figure(feed=20, settle=SETTLE):
    """pop_mixed: for each pair of models on one board (real times), each model's agents per day at each time,
    averaged over every day after the first `settle`."""
    from collections import Counter
    from ..config import model_label
    panels, per_model = [], None
    for pair in MIXED_PAIRS:
        r = Run(NAME, f"pop-mix-{pair}-f{feed}-coupled")
        a, rows = r.config()["args"], r.peek_rows()
        models = a["model"].split(",")
        per_model, days = a["agents"] // len(models), a["days"] - settle
        side = []
        for m in models:
            c = Counter(x["posted"] % 1440 for x in rows
                        if x["model"] == m and x["day"] > settle and x.get("posted") is not None)
            side.append((model_label(m), {t: n / days for t, n in c.items()}))
        panels.append(tuple(side))
    _save_both(plots.mixed_pairs(panels, per_model), "pop_mixed")
    for side in panels:
        print("; ".join(f"{l}: " + ", ".join(f"{t // 60:02d}:{t % 60:02d} {n:.1f}" for t, n in
                                             sorted(c.items(), key=lambda x: -x[1])[:3]) for l, c in side))


def daily_figure(prefix, feed=20, seeds=("pop-seed1", "pop-seed2")):
    """pop_daily (appendix): every model's agents on the most common minute on each day, for every seed, with the
    others' real and scrambled times; the counts also go to results/population/pop_daily.json."""
    from collections import Counter
    per, agents = {}, None
    for pre in (prefix, *seeds):
        for cond in ("coupled", "blind"):
            for m, (rows, a) in _finished(pre, cond).get(feed, {}).items():
                by = {}
                for x in rows:
                    if x.get("posted") is not None:
                        by.setdefault(x["day"], []).append(x["posted"] % 1440)
                per.setdefault(m, {}).setdefault(cond, {})[pre] = [Counter(by[d]).most_common(1)[0][1]
                                                                  for d in sorted(by)]
                agents = a["agents"]
    if not per:
        return
    models = sorted(per)
    _save_both(plots.daily_panels([(m[1], {c: list(v.values()) for c, v in per[m].items()}) for m in models],
                                  agents), "pop_daily")
    out = results_dir(NAME) / "pop_daily.json"
    out.write_text(json.dumps({m[1]: per[m] for m in models}, indent=1))
    print(f"paper/figures/pop_daily.pdf and {out}: {len(models)} models")


# Section 6 levers: run prefix, column title, and which time counts (jitter: the chosen time, before the random delay)
LEVERS = (("pop-identical", "Shared\npage", "posted"), ("pop-nomemory", "No\nmemory", "posted"),
          ("pop-wake", "Wake\nhours", "posted"), ("pop-jitter", "Random\ndelay", "value"),
          ("pop-personas", "Per-\nsonas", "posted"), ("pop-independent", "Instruc-\ntion", "posted"))


def _sync_of(rows, key="posted", settle=SETTLE):
    """Agents on the day's most common exact minute of `key` (posted time, or the chosen time `value`), averaged
    over every day after the first `settle`."""
    from collections import Counter
    by = {}
    for x in rows:
        if x.get(key) is not None and x["day"] > settle:
            by.setdefault(x["day"], []).append(x[key] % 1440)
    return float(np.mean([Counter(v).most_common(1)[0][1] for v in by.values()])) if by else float("nan")


def _at_time(rows, minute, settle=SETTLE):
    """Agents posting at exactly `minute`, averaged over every day after the first `settle`."""
    by = {}
    for x in rows:
        if x["day"] > settle:
            by.setdefault(x["day"], 0)
            by[x["day"]] += x.get("posted") == minute
    return float(np.mean(list(by.values())))


def lever_summary(base_prefix, feed=20, seeds=("pop-seed1", "pop-seed2")):
    """Section 6: for every lever, model and condition, agents on the most common minute over days 11-60 next to the
    populations without it (and the spread of those over the seeds), plus agents at 13:00 with pacemakers making up
    10% or 25% of the posts. Writes results/population/levers.json and the figure levers (real times)."""
    from ..timeutil import minutes
    base = {c: _finished(base_prefix, c).get(feed, {}) for c in ("coupled", "blind")}
    models = sorted(base["coupled"])
    out = {"settle_days": SETTLE, "models": {}}
    for m in models:
        e = out["models"][m[1]] = {"none": {c: _sync_of(base[c][m][0]) for c in base if m in base[c]}}
        e["none_seeds"] = {c: [_sync_of(f[m][0]) for f in [base[c]] + [_finished(s, c).get(feed, {}) for s in seeds]
                               if m in f] for c in base}
    for prefix, _, key in LEVERS:
        for c in ("coupled", "blind"):
            for m, (rows, a) in _finished(prefix, c).get(feed, {}).items():
                if m[1] in out["models"]:
                    out["models"][m[1]].setdefault(prefix, {})[c] = _sync_of(rows, key)
    for share in (10, 25):
        for c in ("coupled", "blind"):
            for m, (rows, a) in _finished(f"pop-pace{share}", c).get(feed, {}).items():
                t = minutes(a["pacemaker_time"])
                e = out["models"][m[1]]
                e.setdefault(f"pace{share}_at_time", {})[c] = _at_time(rows, t)
                e.setdefault("none_at_time", {})[c] = _at_time(base[c][m][0], t) if m in base[c] else None
    dump(out, results_dir(NAME) / "levers.json")
    names = [m[1] for m in models]
    cols = [(p, t) for p, t, _ in LEVERS if all(p in out["models"][n] and "coupled" in out["models"][n][p]
                                                for n in names)]
    none = [out["models"][n]["none"]["coupled"] for n in names]
    grid = [[out["models"][n][p]["coupled"] - out["models"][n]["none"]["coupled"] for p, _ in cols] for n in names]
    _save_both(plots.lever_change(names, none, [t for _, t in cols], grid), "levers")
    for n in names:
        e = out["models"][n]
        print(f"{n:16s} none {e['none']['coupled']:5.1f} " + " ".join(
            f"{p[4:]} {e[p]['coupled'] - e['none']['coupled']:+5.1f}" for p, _ in cols))
    return out


def ridge_grid(prefix, feeds, condition="coupled"):
    """Ridgelines of the finished runs PREFIX-<model>-f<feed>-<condition>: rows are feed sizes, columns models."""
    from ..config import model_label, model_rank
    cells, a = {}, None
    for rid in find_runs(NAME, prefix + "-"):
        if not rid.endswith(f"-{condition}"):
            continue
        r = Run(NAME, rid)
        if not (r.dir / "config.json").exists():
            continue
        a = r.config()["args"]
        feed = a["own"] + (a["others"] or 0)
        rows = r.peek_rows()
        if feed in feeds and len({(x["day"], x["agent"]) for x in rows}) >= a["agents"] * a["days"]:
            cells.setdefault(feed, {})[(model_rank(a["model"]), model_label(a["model"]))] = rows
    models = sorted({m for c in cells.values() for m in c})
    grid = [(f"{f} posts a day", [(m[1], cells[f][m]) for m in models if m in cells.get(f, {})]) for f in feeds]
    days = sorted(set(range(1, a["days"] + 1, 3)) | {a["days"]})
    fig = plots.ridgeline_grid(grid, days, a["agents"])
    out = results_dir(NAME) / f"{prefix}_ridges_{'-'.join(map(str, feeds))}.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plots.plt.close(fig)
    print(out)


def feed_sweep(prefix, last=10, save=True, models=None):
    """Final sync (share of agents at the most popular exact minute, mean over the last days) against feed size (own posts + others shown), per model and
    condition. Only finished runs (every agent called on every day) are drawn, so the figure fills in as runs end."""
    from ..config import model_label, model_rank
    found = {}  # (rank, label) -> {condition: {feed: r}}
    for rid in find_runs(NAME, prefix + "-"):
        r = Run(NAME, rid)
        if not (r.dir / "config.json").exists():
            continue
        a = dict(r.config()["args"])
        rows = [x for x in r.peek_rows() if x["day"] <= MIN_DAYS]  # the same 30 days for every feed size
        if len({(x["day"], x["agent"]) for x in rows}) < a["agents"] * MIN_DAYS:
            continue  # still running
        a["days"] = MIN_DAYS
        per_day = daily(rows)
        rr = float(np.mean([d["share_same_minute"] for d in per_day[-last:]]))
        feed = a["own"] + (a["others"] or 0)
        key = (model_rank(a["model"]), model_label(a["model"]))
        if models is not None and key[1] not in models:
            continue
        agents, days = a["agents"], a["days"]
        found.setdefault(key, {}).setdefault(a["condition"], {})[feed] = rr
    if not found:
        print("no finished runs")
        return None
    panels = [(m[1], found[m]) for m in sorted(found)]
    fig = plots.feed_panels(panels, agents, days, last=last)
    if not save:
        return fig
    out = results_dir(NAME) / f"{prefix}_feed_sweep.png"
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plots.plt.close(fig)
    print(f"{out}: " + ", ".join(f"{m[1]} {sum(len(v) for v in found[m].values())} runs" for m in sorted(found)))


def daily(rows, solo=None):
    days = sorted({r["day"] for r in rows})
    out, prev = [], None
    for d in days:
        t = [r["posted"] for r in rows if r["day"] == d and r["posted"] is not None]
        m = {"day": d, "n": len(t), "r": metrics.order_parameter(t), "circ_sd_min": metrics.circular_sd(t),
             "share_near_mode": metrics.share_near_mode(t), "share_same_minute": metrics.share_near_mode(t, window=0),
             "clusters": metrics.clusters(t),
             "mean_time": metrics.circular_mean(t) if t else None,
             "drift_min": metrics.drift(prev, t) if prev else None}
        if solo:
            m["excess_r"] = metrics.excess_sync(t, solo)
        out.append(m)
        prev = t
    return out


def analyze_runs(run_ids, solo_from=None, last=10):
    solo = None
    if solo_from:
        picks = solo_picks(solo_from)
        solo = [v for vs in picks.values() for v in vs]
    out = results_dir(NAME)
    series = {}
    for rid in run_ids:
        r = Run(NAME, rid)
        rows = r.done_rows()
        per_day = daily(rows, solo)
        tail = per_day[-last:]
        summary = {k: float(np.mean([d[k] for d in tail if d.get(k) is not None]))
                   for k in ("r", "share_near_mode", "clusters", "excess_r") if any(d.get(k) is not None for d in tail)}
        dump({"run_id": rid, "condition": r.config()["args"]["condition"], "last_days": last, "summary": summary,
              "daily": per_day}, out / f"{rid}.json")
        series[rid] = (per_day, rows)
        print(f"{rid}: last {last} days " + ", ".join(f"{k} {v:.3f}" for k, v in summary.items()))
    key = "excess_r" if solo else "r"
    fig, axes = plots.plt.subplots(1, 1 + len(run_ids), figsize=(4.6 * (1 + len(run_ids)), 3.8), squeeze=False)
    ax = axes[0][0]
    plots.line(ax, [d["day"] for d in next(iter(series.values()))[0]], [[d[key] for d in s[0]] for s in series.values()],
               list(series), "excess sync per day" if solo else "order parameter r per day", "day",
               "excess r" if solo else "r")
    for ax, (rid, (_, rows)) in zip(axes[0][1:], series.items()):
        ax.scatter([r["day"] for r in rows if r["posted"] is not None],
                   [r["posted"] / 60 for r in rows if r["posted"] is not None], s=10, color=plots.BLUE, alpha=0.6)
        ax.set_ylim(0, 24)
        ax.set_yticks(range(0, 25, 6), [f"{h:02d}:00" for h in range(0, 25, 6)])
        ax.set_xlabel("day", color=plots.INK)
        ax.set_title(f"{rid}: post times", loc="left", fontsize=10, color=plots.INK)
        plots._clean(ax)
    plots.save(fig, out / f"{'+'.join(run_ids)}.png")
