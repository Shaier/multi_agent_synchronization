"""Single-agent probes: sampled replies (several per prompt) or token probabilities.

measure="sample" (the default, every model): the model writes `samples` replies to each prompt and we parse the time
  in each. One row per reply, id "<prompt id>-r<k>". The replies to one prompt are sent one after another, so later
  ones reuse the server's prompt cache.
measure="logprob" (open-weight models; kept for the mechanism experiments): one forward pass and P(target) from token
  probabilities. It is conditional on how the greedy reply starts (a date first or the time first), so it is not used
  to measure behaviour.
"""
import json
from concurrent.futures import ThreadPoolExecutor

from .backends import is_local, make_backend
from .parse import next_check
from .scoring import time_distribution
from .timeutil import circ_dist, hhmm, minutes


def default_measure(model):
    return "sample"


def run_probes(run, jobs, model, measure, target, workers=8, effort=None, samples=1, max_tokens=None):
    """jobs: dicts with at least id, system, user. Skips ids already in the run; appends one row per job and reply.
    max_tokens: reply length cap for open-weight models (default: the backend's 64)."""
    if measure == "logprob" and not is_local(model):
        raise SystemExit("token probabilities need an open-weight model (local:<name>)")
    backend = make_backend(model, effort=effort)
    if max_tokens and hasattr(backend, "max_tokens"):
        backend.max_tokens = max_tokens
    if measure == "sample":
        jobs = [{**j, "id": f"{j['id']}-r{k}", "prompt_id": j["id"], "reply": k} for j in jobs for k in range(samples)]
    done = {r["id"] for r in run.done_rows()}
    todo = [j for j in jobs if j["id"] not in done]
    print(f"{run.experiment}/{run.run_id}: {len(todo)} of {len(jobs)} prompts to go ({measure})", flush=True)
    c = minutes(target) if target else None

    def one(job):
        row = {**job, "model": model, "measure": measure}
        try:
            if measure == "logprob":
                row.update(time_distribution(backend, job["system"], job["user"], target))
            else:
                r = backend(job["system"], job["user"])
                v = next_check(r["text"])
                row.update({"raw": r["text"], "pick": hhmm(v) if v is not None else None, "value": v,
                            "exact": v == c if c is not None else None,
                            "within30": (v is not None and circ_dist(v, c) <= 30) if c is not None else None,
                            "model_used": r.get("model_used"), "cost_usd": r.get("cost_usd")})
            row["error"] = None
        except Exception as e:  # noqa: BLE001 - recorded, and redone on resume
            row["error"] = str(e)[:300]
        run.append(row)
        return row

    # The replies to one prompt go one after another from the same worker, so the server slot that just read the
    # prompt answers the next reply from its cache (sent at once, they land on different slots and each re-reads it).
    groups = {}
    for j in todo:
        groups.setdefault(j.get("prompt_id", j["id"]), []).append(j)
    with ThreadPoolExecutor(workers) as ex:
        rows = [r for g in ex.map(lambda g: [one(j) for j in g], groups.values()) for r in g]
    bad = [r for r in rows if r["error"]]
    if bad:
        print(f"{len(bad)} prompts failed (re-run the same command to retry): {bad[0]['error'][:200]}")
    return rows


def dump(obj, path):
    path.write_text(json.dumps(obj, indent=2, default=str))
