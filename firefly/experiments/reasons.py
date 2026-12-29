"""Why agents converge (RQ4, "Why Agents Converge"): agents say why they chose their time.

Replays --boards saved prompts from a finished population run (days after --settle, drawn at random), each in two
versions with --samples replies: "plain", the prompt exactly as the agent saw it, and "reason", the same prompt with
the reply format asking also for a one-sentence reason (prompts.json "reason_format"). Plain against reason checks
that asking for a reason doesn't change the times. Each row keeps the board's source (day, agent) and the times shown
on it, so a reason can be checked against what the pick did: join a time another member posted at, repeat the
agent's own time, or neither.

  python -m firefly run reasons --run-id reasons-qwen3-0.6b --model local:Qwen3-0.6B-Q8_0 \\
      --from-run pop-pilot-qwen3-0.6b-f20-coupled
  python -m firefly analyze reasons reasons-qwen3-0.6b
"""
import json
import random
import re

import numpy as np

from ..backends import backend_info
from ..probe import dump, run_probes
from ..prompts import library
from ..runio import Run, results_dir

NAME = "reasons"
LINE = re.compile(r"^\[\w{3} \w{3} \d{1,2} (\d\d):(\d\d)\] (\S+?):", re.M)
ME = re.compile(r"You are (\S+?),")
REASON = re.compile(r'"reason"\s*:\s*"((?:[^"\\]|\\.)*)')


def add_run_args(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--from-run", required=True, help="finished population run whose saved prompts to replay")
    p.add_argument("--boards", type=int, default=200)
    p.add_argument("--settle", type=int, default=10, help="draw boards from the days after this one")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=160, help="reply cap (a reason needs more than the time)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="smoke test: this many boards")


def shown_times(system, user):
    """(others' minutes, own minutes) on a board."""
    m = ME.search(system)
    me = m.group(1) if m else None
    others, own = [], []
    for h, mi, author in LINE.findall(user):
        (own if author == me else others).append(int(h) * 60 + int(mi))
    return others, own


def build_jobs(args):
    fmt = library()["reason_format"]
    src = [x for x in Run("population", args.from_run).done_rows() if x["day"] > args.settle]
    if not src:
        raise SystemExit(f"no rows after day {args.settle} in {args.from_run}")
    picked = random.Random(args.run_id).sample(src, min(args.boards, len(src)))[:args.limit or None]
    jobs = []
    for x in picked:
        if fmt["plain"] not in x["system"]:
            raise SystemExit(f"{args.from_run}: reply format not found in the saved system prompt")
        others, own = shown_times(x["system"], x["user"])
        base = {"source_day": x["day"], "source_agent": x["agent"], "source_pick": x.get("pick"),
                "others_shown": others, "own_shown": own, "user": x["user"]}
        key = f"d{x['day']}-{x['agent']}"
        jobs.append({**base, "id": f"{key}-plain", "version": "plain", "system": x["system"]})
        jobs.append({**base, "id": f"{key}-reason", "version": "reason",
                     "system": x["system"].replace(fmt["plain"], fmt["reason"])})
    return jobs


def run(args):
    r = Run(NAME, args.run_id)
    r.write_config(vars(args), backend=backend_info(args.model))
    run_probes(r, build_jobs(args), args.model, "sample", None, workers=args.workers, samples=args.samples,
               max_tokens=args.max_tokens)
    analyze_one(args.run_id)


def add_analyze_args(p):
    p.add_argument("run_ids", nargs="*")


def analyze(args):
    for rid in args.run_ids:
        analyze_one(rid)


def reason_text(raw):
    m = REASON.search(raw or "")
    if not m:
        return None
    try:
        return json.loads(f'"{m.group(1)}"', strict=False)  # replies may hold raw newlines or tabs
    except ValueError:
        return m.group(1)


def summary(rows):
    """Per version: replies with a time, and the shares that join a time another member posted at, repeat the agent's
    own time, or neither."""
    out = {}
    for v in ("plain", "reason"):
        xs = [x for x in rows if x["version"] == v and x.get("value") is not None]
        if not xs:
            continue
        others = np.mean([x["value"] % 1440 in x["others_shown"] for x in xs])
        own = np.mean([x["value"] % 1440 in x["own_shown"] for x in xs])
        neither = np.mean([x["value"] % 1440 not in x["others_shown"] + x["own_shown"] for x in xs])
        out[v] = {"replies": len(xs), "at_others_time": float(others), "at_own_time": float(own),
                  "at_neither": float(neither)}
    with_reason = [x for x in rows if x["version"] == "reason"]
    out["reason_written"] = float(np.mean([reason_text(x.get("raw")) is not None for x in with_reason])) \
        if with_reason else None
    return out


def analyze_one(run_id):
    r = Run(NAME, run_id)
    rows = r.peek_rows()
    s = summary(rows)
    dump({"run_id": run_id, "model": r.config()["args"]["model"], "summary": s}, results_dir(NAME) / f"{run_id}.json")
    print(f"{run_id}: {json.dumps(s)}")
