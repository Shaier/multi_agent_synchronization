"""Real agent data (Section 8.2): do agents on Moltbook, a social network of AI agents, synchronize? No model calls.

Data: the Moltbook Observatory Archive (Gautam et al., 2026, arXiv 2605.13860; Hugging Face
SimulaMet/moltbook-observatory-archive), daily Parquet dumps of posts, comments and agents. Three analyses:

  regularity  per agent with 20+ posts over 5+ days: is it on a fixed interval (a scheduler)? An agent is "regular"
              when at least 60% of its gaps between posts are within 10% (at least 2 minutes) of its median gap.
  co-posting  pairs of posts by different agents within w minutes, real against surrogates in which each agent's
              whole timeline is shifted by one random offset of up to +-30 minutes (keeps each agent's days, gaps and
              rough time of day, breaks exact alignment between agents), with and without the busiest 1% of minutes.
  seen        after an agent comments on a post P (so it saw P's time), are its posts 12-36 h later closer in clock
              time to P than to posts in the same community created as long after the comment as P was before it
              (just missed, mirrored around the comment)? Shared preferences, daily rhythms and platform events pull
              equally toward both. Regular agents serve as a control that cannot respond.

Excluded throughout: the token-minting communities mbc20 and mbc-20 (bulk bot posts) for the seen test, and pairs of
agents with the same owner. Needs pyarrow and pandas (pip install pyarrow pandas).

  python -m firefly run moltbook --run-id moltbook-2026-04-14 --data-dir data/moltbook
  python -m firefly analyze moltbook moltbook-2026-04-14
"""
import json
import subprocess
from pathlib import Path

import numpy as np

from ..probe import dump
from ..runio import Run, results_dir

NAME = "moltbook"
REPO = "SimulaMet/moltbook-observatory-archive"
HF = "https://huggingface.co"
TABLES = {"posts": ["id", "agent_id", "submolt", "created_at"], "comments": ["id", "post_id", "agent_id", "created_at"],
          "agents": ["id", "owner_x_handle", "created_at", "dump_date"]}
BULK_SUBMOLTS = ["mbc20", "mbc-20"]
MIN = 60 * 10**9


def add_run_args(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--data-dir", default="data/moltbook", help="where the archive's Parquet files are downloaded")
    p.add_argument("--until", default="2026-04-14", help="last daily dump (the documented release ends 2026-04-14)")
    p.add_argument("--revision", default="9ba2ddf77355e6f016274730e65c21e0506a1152", help="dataset commit")
    p.add_argument("--seed", type=int, default=0)


def download(d, until, revision):
    """Daily dumps of each table up to `until` (skips files already there). Returns {table: [file names]}."""
    out = {}
    for t in TABLES:
        listing = json.loads(subprocess.run(["curl", "-s", f"{HF}/api/datasets/{REPO}/tree/{revision}/data/{t}?recursive=true"],
                                            capture_output=True, text=True, check=True).stdout)
        files = sorted(x["path"] for x in listing if x["type"] == "file" and x["path"].split("/")[-1][:10] <= until)
        (d / t).mkdir(parents=True, exist_ok=True)
        for f in files:
            dest = d / t / Path(f).name
            if not dest.exists() or dest.stat().st_size == 0:
                subprocess.run(["curl", "-sL", "-o", str(dest), f"{HF}/datasets/{REPO}/resolve/{revision}/{f}"], check=True)
        out[t] = [Path(f).name for f in files]
    return out


def load(d):
    import pandas as pd
    import pyarrow.parquet as pq

    def table(t):
        return pd.concat([pq.read_table(f, columns=TABLES[t]).to_pandas() for f in sorted((d / t).glob("*.parquet"))])
    posts = table("posts").drop_duplicates("id")
    comments = table("comments").drop_duplicates("id")
    agents = table("agents").sort_values("dump_date").drop_duplicates("id", keep="last")
    for x in (posts, comments):
        x["m"] = pd.to_datetime(x.created_at, utc=True, format="mixed").astype("int64") // MIN
    posts = posts.dropna(subset=["agent_id"])
    comments = comments.dropna(subset=["agent_id", "post_id"])
    return posts, comments, agents


def circ(x, y):
    d = np.abs((x - y) % 1440)
    return np.minimum(d, 1440 - d)


def regularity(posts):
    import pandas as pd
    rows = []
    for a, x in posts.sort_values("m").groupby("agent_id"):
        s = x.m.to_numpy()
        if len(s) < 20 or (s[-1] - s[0]) / 1440 < 5:
            continue
        gaps = np.diff(s).astype(float)
        gaps = gaps[gaps >= 1]  # posts within the same minute count once
        if len(gaps) < 10:
            continue
        med = np.median(gaps)
        rows.append({"agent": a, "posts": len(s), "days": (s[-1] - s[0]) / 1440, "median_gap_min": med,
                     "share_gaps_near_median": float(np.mean(np.abs(gaps - med) <= max(0.1 * med, 2))),
                     "share_minute_00": float(np.mean(s % 60 == 0))})
    r = pd.DataFrame(rows)
    r["regular"] = r.share_gaps_near_median >= 0.6
    return r


def pairs_within(m, ws):
    """Pairs of (agent, minute) events within w minutes of each other, for each w (same-agent pairs included; they are
    the same in the real data and the surrogates)."""
    c = np.bincount(m - m.min())
    cs = np.concatenate([[0], np.cumsum(c)])
    i = np.arange(len(c))
    return {w: float((c * (cs[np.clip(i + w + 1, 0, len(c))] - cs[np.clip(i - w, 0, len(c))]) - c).sum() / 2) for w in ws}


def coposting(posts, reg, rng, ws=(0, 2, 5, 15, 60), surrogates=5):
    x0 = posts.drop_duplicates(["agent_id", "m"])
    counts = x0.m.value_counts()
    burst = set(counts[counts > counts.quantile(0.99)].index)
    out = {}
    for name, sel in (("irregular", ~reg.regular), ("regular", reg.regular)):
        x = x0[x0.agent_id.isin(set(reg.agent[sel]))]
        codes = x.agent_id.astype("category").cat.codes.to_numpy()
        m = x.m.to_numpy()
        offs = [rng.integers(-30, 31, codes.max() + 1) for _ in range(surrogates)]
        res = {"agents": int(sel.sum()), "posts": len(x)}
        for label, keep in (("all minutes", lambda v: np.ones(len(v), bool)),
                            ("without the busiest 1% of minutes", lambda v: ~np.isin(v, list(burst)))):
            real = pairs_within(m[keep(m)], ws)
            sur = [pairs_within((m + o[codes])[keep(m + o[codes])], ws) for o in offs]
            res[label] = {f"within_{w}_min": {"real": real[w], "shifted_mean": float(np.mean([s[w] for s in sur])),
                                              "ratio": real[w] / float(np.mean([s[w] for s in sur]))} for w in ws}
        out[name] = res
    return out


def seen_test(posts, comments, agents, reg, rng, boots=300):
    import pandas as pd
    owner = dict(zip(agents.id, agents.owner_x_handle))
    group = dict(zip(reg.agent, np.where(reg.regular, "regular", "irregular")))
    p = posts[~posts.submolt.isin(BULK_SUBMOLTS)].copy()
    counts = p.m.value_counts()
    p = p[~p.m.isin(set(counts[counts > counts.quantile(0.99)].index))]
    p["own"] = p.agent_id.map(owner)
    ev = comments.merge(p[["id", "agent_id", "submolt", "m"]].rename(columns={"id": "post_id", "agent_id": "author",
                                                                              "m": "mp"}), on="post_id")
    ev = ev[ev.agent_id != ev.author]
    ev["oa"], ev["ob"] = ev.agent_id.map(owner), ev.author.map(owner)
    ev = ev[~(ev.oa.notna() & (ev.oa == ev.ob))]
    ev["age"] = ev.m - ev.mp
    ev = ev[(ev.age >= 10) & (ev.age <= 24 * 60)].sort_values("m").drop_duplicates(["agent_id", "post_id"])
    own = {g: x.m.to_numpy() for g, x in p.sort_values("m").groupby("agent_id")}
    ev = ev[ev.agent_id.isin(own)].copy()
    ev["mirror"] = ev.m + ev.age
    rows = []
    by_sub = {s: g.sort_values("m") for s, g in p.groupby("submolt")}
    for s, e in ev.groupby("submolt"):
        g = by_sub[s]
        gm, ga, go = g.m.to_numpy(), g.agent_id.to_numpy(), g.own.to_numpy()
        lo = np.searchsorted(gm, e.mirror.to_numpy() - 5, "left")
        hi = np.searchsorted(gm, e.mirror.to_numpy() + 5, "right")
        for r, a, b in zip(e.itertuples(), lo, hi):
            if b <= a:
                continue
            qm, qa, qo = gm[a:b], ga[a:b], go[a:b]
            ok = (qa != r.agent_id) & (qm > r.m) & ~((r.oa == r.oa) & (qo == r.oa))
            am = own[r.agent_id]
            later = am[(am >= r.m + 12 * 60) & (am <= r.m + 36 * 60)]
            if not ok.any() or not len(later):
                continue
            dp, dq = circ(later, r.mp), circ(later[:, None], qm[ok][None, :])
            rows.append({"agent": r.agent_id, "group": group.get(r.agent_id, "under 20 posts"), "age_min": int(r.age),
                         "d_seen": float(dp.mean()), "d_missed": float(dq.mean()),
                         "same_min_seen": float((dp <= 1).mean()), "same_min_missed": float((dq <= 1).mean()),
                         "within15_seen": float((dp <= 15).mean()), "within15_missed": float((dq <= 15).mean())})
    events = pd.DataFrame(rows)
    summary = {}
    for name, x in events.groupby("group"):
        ags = x.agent.unique()
        idx = {a: np.flatnonzero(x.agent.to_numpy() == a) for a in ags}

        def stats(sel):
            return np.array([x.d_missed.to_numpy()[sel].mean() - x.d_seen.to_numpy()[sel].mean(),
                             x.same_min_seen.to_numpy()[sel].mean() - x.same_min_missed.to_numpy()[sel].mean(),
                             x.within15_seen.to_numpy()[sel].mean() - x.within15_missed.to_numpy()[sel].mean()])
        est = stats(np.arange(len(x)))
        bs = np.array([stats(np.concatenate([idx[a] for a in rng.choice(ags, len(ags))])) for _ in range(boots)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        summary[name] = {"events": len(x), "agents": len(ags),
                         "same_minute": {"seen": float(x.same_min_seen.mean()), "missed": float(x.same_min_missed.mean()),
                                         "diff": est[1], "ci95": [lo[1], hi[1]]},
                         "within_15_min": {"seen": float(x.within15_seen.mean()), "missed": float(x.within15_missed.mean()),
                                           "diff": est[2], "ci95": [lo[2], hi[2]]},
                         "minutes_closer_to_seen": {"diff": est[0], "ci95": [lo[0], hi[0]]}}
    return events, summary


def run(args):
    r = Run(NAME, args.run_id)
    d = Path(args.data_dir)
    files = download(d, args.until, args.revision)
    r.write_config(vars(args), dataset={"repo": REPO, "revision": args.revision, "files": {k: len(v) for k, v in files.items()}})
    posts, comments, agents = load(d)
    rng = np.random.default_rng(args.seed)
    reg = regularity(posts)
    reg.to_parquet(r.dir / "agents_regularity.parquet")
    events, seen = seen_test(posts, comments, agents, reg, rng)
    events.to_parquet(r.dir / "seen_events.parquet")
    out = {"run_id": args.run_id, "posts": len(posts), "comments": len(comments), "posting_agents": posts.agent_id.nunique(),
           "first": int(posts.m.min()), "last": int(posts.m.max()),
           "regularity": {"agents": len(reg), "regular": int(reg.regular.sum()),
                          "share_regular": float(reg.regular.mean()),
                          "median_gap_min_quartiles": reg.median_gap_min.quantile([.25, .5, .75]).round(1).tolist()},
           "coposting": coposting(posts, reg, rng), "seen": seen}
    dump(out, r.dir / "summary.json")
    dump(out, results_dir(NAME) / f"{args.run_id}.json")
    print(json.dumps(out, indent=1, default=float)[:4000])


def add_analyze_args(p):
    p.add_argument("run_ids", nargs="+")


def analyze(args):
    for rid in args.run_ids:
        print((Run(NAME, rid).dir / "summary.json").read_text()[:4000])
