"""Claude through the Claude Code CLI: each call is a fresh `claude -p` with no tools, no memory and our own system
prompt. `--output-format json` records which model answered and the reported cost."""
import json
import subprocess
import time

from ..config import CLAUDE_EFFORT, CLAUDE_MODELS


class ClaudeCLI:
    def __init__(self, model, effort=None):
        self.name = model
        self.model = CLAUDE_MODELS.get(model, model)
        self.effort = effort or CLAUDE_EFFORT

    def __call__(self, system, user):
        cmd = ["claude", "-p", "--model", self.model, "--no-session-persistence", "--tools", "",
               "--system-prompt", system, "--output-format", "json", "--effort", self.effort]
        err = ""
        for attempt in range(4):
            r = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=300)
            if r.returncode == 0 and r.stdout.strip():
                try:
                    d = json.loads(r.stdout[r.stdout.index("{"):])
                except ValueError as e:
                    err = f"bad JSON from CLI: {e}"
                else:
                    if not d.get("is_error"):
                        return {"text": d.get("result", ""), "model_used": list(d.get("modelUsage", {})),
                                "cost_usd": d.get("total_cost_usd"), "usage": d.get("usage")}
                    err = str(d.get("result"))[:300]
            else:
                err = f"rc={r.returncode} stdout={r.stdout[:300]!r} stderr={r.stderr[-300:]!r}"
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"claude CLI failed for {self.model}: {err}")
