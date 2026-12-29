"""Run directories: runs/<experiment>/<run_id>/ with config.json and calls.jsonl (one JSON row per call).

Rows are appended as they finish, so an interrupted run resumes: rows without an error are kept and only the
missing work is redone. Raw outputs are never edited by hand.
"""
import datetime
import gzip
import json
import subprocess
import threading

from .config import RESULTS, ROOT, RUNS

RESUMABLE = {"workers"}  # arguments that may change when a run is resumed
EXTENDABLE = {"days"}  # arguments that may change when a run is resumed (more simulated days, or fewer to stop early)


def git_commit():
    stamp = ROOT / ".git_commit"  # a copy without .git (for example on a cluster) records the commit here
    if not (ROOT / ".git").exists() and stamp.exists():
        return stamp.read_text().strip()
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return r.stdout.strip() + ("+dirty" if dirty else "")


class Run:
    def __init__(self, experiment, run_id):
        self.experiment, self.run_id = experiment, run_id
        self.dir = RUNS / experiment / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.calls = self.dir / "calls.jsonl"
        self._lock = threading.Lock()

    def write_config(self, args, **extra):
        cfg = {"experiment": self.experiment, "run_id": self.run_id, "args": args, "git_commit": git_commit(),
               "started": datetime.datetime.now().isoformat(timespec="seconds"), **extra}
        path = self.dir / "config.json"
        if path.exists():  # resuming: keep the original config, record the resume
            old = json.loads(path.read_text())
            prev = old.get("args", {})
            # an option added to the code after the run started counts as unchanged when it is off (None, False, 0)
            strip = lambda a: {k: v for k, v in a.items() if k not in RESUMABLE | EXTENDABLE  # noqa: E731
                               and not (k not in prev and v in (None, False, 0, "", []))}
            if strip(prev) != strip(args):  # days may also shrink: the run stops there and keeps any later rows
                raise SystemExit(f"{path} exists with different arguments; use a new --run-id")
            for k in EXTENDABLE:
                if k in args and args[k] != prev.get(k):
                    old.setdefault("extended", []).append({"at": cfg["started"], k: [prev.get(k), args[k]]})
                    old["args"][k] = args[k]
            old.setdefault("resumed", []).append(cfg["started"])
            cfg = old
        path.write_text(json.dumps(cfg, indent=2, default=str))
        return cfg

    def done_rows(self):
        """Finished rows (no error); rewrites calls.jsonl without the failed ones."""
        if not self.calls.exists():
            return [r for r in self.rows() if not r.get("error")]
        rows = [json.loads(x) for x in self.calls.read_text().splitlines() if x.strip()]
        ok = [r for r in rows if not r.get("error")]
        if len(ok) != len(rows):
            self.calls.write_text("".join(json.dumps(r) + "\n" for r in ok))
        return ok

    def peek_rows(self):
        """Finished rows without touching the file (safe while the run is still writing); skips a half-written
        last line."""
        out = []
        for x in (self.calls.read_text().splitlines() if self.calls.exists() else []):
            try:
                r = json.loads(x)
            except json.JSONDecodeError:
                continue
            if not r.get("error"):
                out.append(r)
        return out or [r for r in self.rows() if not r.get("error")]

    def append(self, row):
        with self._lock, open(self.calls, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def rows(self):
        """All rows, also from calls.jsonl.gz (big finished runs are gzipped before committing)."""
        gz = self.calls.with_suffix(".jsonl.gz")
        if gz.exists() and not self.calls.exists():
            return [json.loads(x) for x in gzip.open(gz, "rt") if x.strip()]
        return [json.loads(x) for x in self.calls.read_text().splitlines() if x.strip()] if self.calls.exists() else []

    def config(self):
        return json.loads((self.dir / "config.json").read_text())


def results_dir(experiment):
    d = RESULTS / experiment
    d.mkdir(parents=True, exist_ok=True)
    return d


def find_runs(experiment, prefix):
    """Run ids under runs/<experiment>/ that start with prefix."""
    base = RUNS / experiment
    return sorted(p.name for p in base.iterdir() if p.is_dir() and p.name.startswith(prefix)) if base.exists() else []
