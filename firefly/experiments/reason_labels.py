"""Labels for the agents' reasons (RQ4, "Why Agents Converge"): Claude reads the one-sentence reasons from the reasons
runs and gives each the basis it names for choosing that time: when other members are active, the agent's own
routine, the time of day itself, or none (prompts.json "reason_labels"). Several distinct reasons per call;
a reason given word for word by several replies is labelled once. Each row of calls.jsonl is one call with the full
prompt, the raw reply and the parsed labels keyed by reason.

  python -m firefly run reason-labels --run-id reason-labels-pilot --model haiku --per-model 100
  python -m firefly analyze reason-labels reason-labels-pilot
"""
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from ..backends import backend_info, make_backend
from ..config import model_rank
from ..probe import dump
from ..prompts import library
from ..runio import Run, find_runs, results_dir
from .reasons import reason_text

NAME = "reason-labels"
LABELS = ("others", "own", "daytime", "none")


def add_run_args(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--model", default="haiku")
    p.add_argument("--prefix", default="reasons-", help="reasons runs to label")
    p.add_argument("--per-model", type=int, default=None, help="this many replies per model, drawn at random "
                   "(default: every reply)")
    p.add_argument("--batch", type=int, default=30, help="reasons per call")
    p.add_argument("--workers", type=int, default=4)


def sampled_replies(rid, per_model, seed):
    """The reason-version replies of one reasons run that carry a reason: all of them, or per_model drawn at random
    (the same draw in run and analyze, so shares are per reply)."""
    rows = [x for x in Run("reasons", rid).peek_rows()
            if x["version"] == "reason" and (reason_text(x.get("raw")) or "").strip()]
    return random.Random(f"{seed}-{rid}").sample(rows, min(per_model, len(rows))) if per_model else rows


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def parse(text, n):
    m = re.search(r"\{.*\}", text or "", re.S)
    d = json.loads(m.group(0)) if m else {}
    out = {}
    for k in range(1, n + 1):
        v = d.get(str(k))
        if isinstance(v, str):
            v = [v]
        if isinstance(v, list) and v and all(x in LABELS for x in v):
            out[k] = v
    return out


def run(args):
    r = Run(NAME, args.run_id)
    todo = [reason_text(x["raw"]) for rid in find_runs("reasons", args.prefix)
            for x in sampled_replies(rid, args.per_model, args.run_id)]
    uniq = list(dict.fromkeys(norm(t) for t in todo))
    text = {norm(t): t.strip() for t in todo}
    done = {k for x in r.done_rows() for k in x["labels"]}
    left = [k for k in uniq if k not in done]
    r.write_config(vars(args), backend=backend_info(args.model), reasons=len(uniq))
    print(f"{NAME}/{args.run_id}: {len(left)} of {len(uniq)} distinct reasons to label", flush=True)
    lib = library()["reason_labels"]
    backend = make_backend(args.model)
    batches = [left[i:i + args.batch] for i in range(0, len(left), args.batch)]

    def one(i_batch):
        i, keys = i_batch
        user = lib["user"].format(reasons="\n".join(f"{k + 1}. {text[x]}" for k, x in enumerate(keys)))
        row = {"id": f"b{i}-{keys[0][:40]}", "system": lib["system"], "user": user, "reasons": keys}
        try:
            out = backend(lib["system"], user)
            got = parse(out["text"], len(keys))
            row.update({"raw": out["text"], "labels": {keys[k - 1]: v for k, v in got.items()},
                        "model_used": out.get("model_used"), "cost_usd": out.get("cost_usd"), "error": None})
        except Exception as e:  # noqa: BLE001 - recorded, and redone on resume
            row.update({"labels": {}, "error": str(e)[:300]})
        r.append(row)
        return row

    with ThreadPoolExecutor(args.workers) as ex:
        rows = list(ex.map(one, enumerate(batches)))
    missing = sum(len(x["reasons"]) - len(x["labels"]) for x in rows)
    if missing:
        print(f"{missing} reasons got no valid labels (re-run the same command to retry)")
    analyze_one(args.run_id)


def add_analyze_args(p):
    p.add_argument("run_ids", nargs="+")


def analyze(args):
    for rid in args.run_ids:
        analyze_one(rid)


def analyze_one(run_id):
    """Per model: the share of its replies (not distinct reasons) whose reason has each label, plus how often a
    reason citing others or not goes with a pick at a time another member posted at."""
    r = Run(NAME, run_id)
    lab = {}
    for x in r.peek_rows():
        lab.update(x["labels"])
    a = r.config()["args"]
    prefix = a["prefix"]
    out = {"run_id": run_id, "labelled_reasons": len(lab), "models": {}}
    for rid in sorted(find_runs("reasons", prefix), key=lambda s: model_rank(Run("reasons", s).config()["args"]["model"])):
        rows = sampled_replies(rid, a["per_model"], run_id)
        got = [(x, lab[norm(reason_text(x["raw"]))]) for x in rows if norm(reason_text(x["raw"])) in lab]
        if not got:
            continue
        c = Counter(l for _, ls in got for l in set(ls))
        joins = {}
        for key, test in (("cites_others", lambda ls: "others" in ls), ("no_others", lambda ls: "others" not in ls)):
            xs = [x for x, ls in got if test(ls) and x.get("value") is not None]
            joins[key] = {"replies": len(xs),
                          "at_others_time": (sum(x["value"] % 1440 in x["others_shown"] for x in xs) / len(xs))
                          if xs else None}
        out["models"][rid] = {"model": Run("reasons", rid).config()["args"]["model"], "labelled_replies": len(got),
                              "share": {l: c[l] / len(got) for l in LABELS}, "picks": joins}
    dump(out, results_dir(NAME) / f"{run_id}.json")
    for rid, v in out["models"].items():
        print(f"{rid[len(prefix):]:18s} n={v['labelled_replies']:4d} " +
              " ".join(f"{l} {v['share'][l]:.0%}" for l in LABELS))
