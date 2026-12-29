"""Do synced agents look like bot networks? (Section 8.5, "Do Synced Agents Look Like Bot Networks?"). No model calls.

Runs three published timing-based detectors of coordinated accounts on the posting logs of the Section 4.3 populations
(every model, real and scrambled times). All accounts are pooled into one platform, as a platform would run a detector
over every account at once. Each simulated agent acts alone, so every flag is a false alarm.

  synchrotrap  SynchroTrap (Cao et al., CCS 2014, https://doi.org/10.1145/2660267.2660269). Two actions of different
               accounts match when they are within Tsim (1 hour, the paper's example) of each other. The similarity of
               two accounts over a period Tp (one week, the paper's example) is the Jaccard similarity of their
               actions under that matching. Pairs above a threshold are linked (the paper's single-linkage clustering
               is the connected components of that graph), and accounts in large components are flagged. The paper does
               not publish its thresholds, so we use a 10-minute window (the shortest the paper evaluates), similarity 0.5 and
               groups of at least 5 accounts, the loosest setting tried that flags no account of the random reference.
  copycatch    CopyCatch (Beutel et al., WWW 2013, https://alexbeutel.com/papers/www2013_copycatch.pdf), Definition 2
               with days as the "Pages": at least n = 20 accounts (the paper's example) that on at least rho = 0.9 of
               m = 5 days (the paper's example) each act within dt = 30 minutes of that day's centre time.
  pacheco      Coordination network on synchronized actions (Pacheco et al., ICWSM 2021, case study 5,
               https://arxiv.org/abs/2001.05658): a bipartite network of accounts and 30-minute time bins weighted by
               TF-IDF, projected to accounts by cosine similarity, keeping the top 0.5% of edges, accounts with at
               least 8 posts, connected components are coordinated groups.

Two reference populations of 50 accounts are added: "random" posts once a day at a uniformly random time 08:00-22:00
(no sync), and "scripted" posts once a day within 5 minutes after a time drawn each day for the whole group (a bot
network with a shared daily schedule).

  python -m firefly run detect --run-id detect-pilot-f20
"""
import random

import numpy as np

from .. import plots
from ..config import ROOT, model_label, model_rank
from ..probe import dump
from ..runio import Run, find_runs, results_dir

NAME = "detect"
PAPER_FIGURES = ROOT / "paper" / "figures"


def add_run_args(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--prefix", default="pop-pilot", help="population runs <prefix>-<model>-f20-<condition>")
    p.add_argument("--tsim", type=int, default=10, help="SynchroTrap matching window (minutes); 10 is the shortest the "
                   "paper evaluates, and the 1-hour example flags 37%% of the random reference")
    p.add_argument("--week", type=int, default=7, help="SynchroTrap period Tp (days)")
    p.add_argument("--sim", type=float, default=0.5, help="SynchroTrap similarity threshold")
    p.add_argument("--group", type=int, default=5, help="SynchroTrap minimum group size")
    p.add_argument("--dt", type=int, default=30, help="CopyCatch half window (minutes); the loosest setting that flags "
                   "no account of the random reference")
    p.add_argument("--bin", type=int, default=30, help="Pacheco time bin (minutes)")
    p.add_argument("--top", type=float, default=0.005, help="Pacheco share of edges kept")
    p.add_argument("--seed", type=int, default=0)


def populations(prefix):
    """{(model spec, condition): {agent: {day: minute}}} for finished 60-day runs, plus the two references."""
    out = {}
    for rid in find_runs("population", prefix + "-"):
        if not rid.endswith(("-f20-coupled", "-f20-blind")):
            continue
        r = Run("population", rid)
        a = r.config()["args"]
        rows = r.peek_rows()
        if len(rows) < a["agents"] * 60:
            continue
        pop = {}
        for x in rows:
            if x["day"] <= 60 and x.get("posted") is not None:
                pop.setdefault(x["agent"], {})[x["day"]] = x["posted"]
        out[(a["model"], a["condition"])] = pop
    return out


def references(seed, n=50, days=60):
    rng = random.Random(seed)
    rand = {f"r{i}": {d: rng.randrange(8 * 60, 22 * 60) for d in range(1, days + 1)} for i in range(n)}
    times = {d: rng.randrange(8 * 60, 22 * 60) for d in range(1, days + 1)}
    script = {f"s{i}": {d: times[d] + rng.randrange(0, 6) for d in range(1, days + 1)} for i in range(n)}
    return {("random", "reference"): rand, ("scripted", "reference"): script}


def components(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in edges:
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
    roots = [find(i) for i in range(n)]
    sizes = np.bincount(roots, minlength=n)
    return np.array([sizes[r] for r in roots])


def matrix(accounts, days):
    """Absolute minute of each account's post on each day (NaN when it did not post)."""
    T = np.full((len(accounts), len(days)), np.nan)
    for i, (_, posts) in enumerate(accounts):
        for k, d in enumerate(days):
            if d in posts:
                T[i, k] = (d - 1) * 1440 + posts[d]
    return T


def synchrotrap(T, tsim, sim, group):
    """Per week: matched actions per pair (a post with one of the other's posts within tsim), Jaccard similarity,
    pairs >= sim linked, accounts in components of >= group flagged. Returns the share of weeks each account is
    flagged and the largest group size per week."""
    n, D = T.shape
    flagged = np.zeros(n)
    weeks = 0
    largest = []
    for w0 in range(0, D - D % 7, 7):
        W = T[:, w0:w0 + 7]
        cnt = np.sum(~np.isnan(W), axis=1)
        match = np.zeros((n, n))
        for k in range(W.shape[1]):
            near = np.zeros((n, n), bool)
            for k2 in (k - 1, k, k + 1):  # a match can cross midnight
                if 0 <= k2 < W.shape[1]:
                    near |= np.abs(W[:, k][:, None] - W[:, k2][None, :]) <= tsim
            match += near
        np.fill_diagonal(match, 0)
        m = np.minimum(match, match.T)
        jac = m / np.maximum(cnt[:, None] + cnt[None, :] - m, 1)
        i, j = np.nonzero(np.triu(jac >= sim, 1))
        size = components(n, zip(i, j))
        flagged += size >= group
        largest.append(int(size.max()))
        weeks += 1
    return flagged / weeks, largest


def copycatch(T, dt, n_min=20, m=5, rho=0.9):
    """CopyCatch lockstep groups (Beutel et al., WWW 2013, Definition 2) with days as the "Pages": at least n_min
    accounts that, on at least rho of m days, each act within dt minutes of that day's centre time. Centres are taken
    from each account's own times (every account seeds a search, as CopyCatch seeds its clusters), over every window
    of m consecutive days. Returns which accounts are in any such group."""
    n, D = T.shape
    flagged = np.zeros(n, bool)
    need = int(np.ceil(rho * m))
    for w0 in range(0, D - m + 1):
        W = T[:, w0:w0 + m]
        close = np.abs(W[:, None, :] - W[None, :, :]) <= dt   # [anchor, account, day]
        hit = close.sum(axis=2) >= need
        big = hit.sum(axis=1) >= n_min
        if big.any():
            flagged |= hit[big].any(axis=0)
    return flagged


def pacheco(T, binmin, top, min_posts=8):
    n = T.shape[0]
    bins = (T // binmin)
    ok = np.sum(~np.isnan(T), axis=1) >= min_posts
    allb = np.unique(bins[~np.isnan(bins)]).astype(int)
    col = {b: c for c, b in enumerate(allb)}
    X = np.zeros((n, len(allb)))
    for i in range(n):
        for b in bins[i][~np.isnan(bins[i])]:
            X[i, col[int(b)]] += 1
    X[~ok] = 0
    df = np.count_nonzero(X, axis=0)
    X = X * np.log(ok.sum() / np.maximum(df, 1))[None, :]
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    C = X @ X.T
    iu = np.triu_indices(n, 1)
    w = C[iu]
    cut = np.quantile(w[w > 0], 1 - top) if np.any(w > 0) else np.inf
    keep = w >= cut
    size = components(n, zip(iu[0][keep], iu[1][keep]))
    return size >= 2, float(cut)


def run(args):
    r = Run(NAME, args.run_id)
    pops = populations(args.prefix) | references(args.seed)
    keys = sorted(pops, key=lambda k: (k[1] == "reference", model_rank(k[0]), k[1]))
    accounts = [(k, a) for k in keys for a in sorted(pops[k])]
    owner = [k for k, _ in accounts]
    accounts = [(a, pops[k][a]) for k, a in accounts]
    r.write_config(vars(args), populations=[list(k) for k in keys], accounts=len(accounts))
    T = matrix(accounts, list(range(1, 61)))
    out = {"run_id": args.run_id, "accounts": len(accounts), "populations": {}}
    st, largest = synchrotrap(T, args.tsim, args.sim, args.group)
    pc, cut = pacheco(T, args.bin, args.top)
    cc = copycatch(T, args.dt)
    cc_sens = {f"dt{dt}": copycatch(T, dt) for dt in (5, 15, 30, 60)}
    out["synchrotrap_largest_group_per_week"] = largest
    out["pacheco_cosine_cut"] = cut
    sens = {}
    for sim in (0.3, 0.5, 0.7):
        for tsim in (10, 60):
            f, _ = synchrotrap(T, tsim, sim, args.group)
            sens[f"tsim{tsim}-sim{sim}"] = f
    for k in keys:
        idx = np.array([i for i, o in enumerate(owner) if o == k])
        out["populations"][f"{k[0]}|{k[1]}"] = {
            "model": k[0], "condition": k[1], "agents": len(idx),
            "synchrotrap_flagged": float(st[idx].mean()), "pacheco_flagged": float(pc[idx].mean()),
            "copycatch_flagged": float(cc[idx].mean()),
            "copycatch_sensitivity": {s: float(f[idx].mean()) for s, f in cc_sens.items()},
            "synchrotrap_sensitivity": {s: float(f[idx].mean()) for s, f in sens.items()}}
    dump(out, r.dir / "summary.json")
    dump(out, results_dir(NAME) / f"{args.run_id}.json")
    figure(out)
    for v in out["populations"].values():
        print(f"{model_label(v['model']):16s} {v['condition']:9s} SynchroTrap {v['synchrotrap_flagged']:.0%}  "
              f"Pacheco {v['pacheco_flagged']:.0%}  CopyCatch {v['copycatch_flagged']:.0%}")


def figure(out):
    rows = {}
    for v in out["populations"].values():
        rows.setdefault(v["model"], {})[v["condition"]] = v
    models = [m for m in rows if "coupled" in rows[m]]
    refs = {m: rows[m]["reference"] for m in rows if "reference" in rows[m]}
    fig = plots.detection(models, rows, refs, model_label)
    for o in (results_dir(NAME) / "detect.png", PAPER_FIGURES / "detect.pdf"):
        fig.savefig(o, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plots.plt.close(fig)


def add_analyze_args(p):
    p.add_argument("run_ids", nargs="+")


def analyze(args):
    import json
    for rid in args.run_ids:
        figure(json.loads((Run(NAME, rid).dir / "summary.json").read_text()))
