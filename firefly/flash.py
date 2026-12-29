"""Many checks a day (RQ2, "Flash Statistics"): agents call back at the time they choose, so each has its own rhythm.

Simulated time runs in minutes from 00:00 on DAY1. Every agent starts with `own` posts at random times in the day
before DAY1 and its first check at a random time on DAY1. When an agent checks, the call states the current date
and time and shows its own last `own` posts and `others` posts drawn at random from the other agents' posts of the
last `window_h` hours, newest last. Its reply is the time of its next check: the first time after now with that
clock time (so 09:00 picked at 14:20 means tomorrow). Each check is also a post (a flash) that the others see.

Checks are processed in order of time, in batches: every check within `batch_min` minutes of the earliest pending
one runs in parallel on the board as it was at the start of the batch (so agents in the same batch don't see each
other, as agents on the same day don't in the daily populations). A reply without a time makes the agent check again
24 hours later. The run ends when every pending check is past `days` days; it resumes, and can be extended to more
days, from calls.jsonl.

Conditions (the agent's own posts are always real):
  coupled  the others' posts at their real times
  blind    each of the others' posts shown at a random time in the window, drawn per post and viewer
"""
import datetime
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from .backends import make_backend
from .board import Post
from .config import DAY1, TOPIC
from .parse import next_check
from .prompts import fill_numbers, library, post_texts, system_prompt, user_message
from .timeutil import hhmm


@dataclass
class FlashSettings:
    model: str
    agents: int = 50
    days: int = 7
    own: int = 4
    others: int = 16
    window_h: int = 24
    batch_min: int = 10
    condition: str = "coupled"   # coupled | blind
    topic: str = TOPIC
    task: str = "board"
    capacity: int = 5                # server task: requests served per 10-minute window, the rest get 429


_PRICES = {}


def price_at(hour):
    """ACME price at an absolute simulated hour (hour 0 = 00:00 on DAY1)."""
    if not _PRICES:
        rng, p = random.Random("acme-price-path"), 100.0
        for h in range(-48, 24 * 400):
            p *= 1 + rng.gauss(0, 0.005)
            _PRICES[h] = p
    return _PRICES[hour]


def stamp(t):
    """(date, minute of day) of an absolute simulated minute."""
    return DAY1 + datetime.timedelta(days=t // 1440), t % 1440


def next_after(now, value):
    """First absolute minute after `now` whose clock time is `value`."""
    t = now - now % 1440 + value
    return t if t > now else t + 1440


def setup(run_id, agents, own):
    """The agents' names, their starting posts [(absolute minute, author)] at random times in the day before DAY1,
    and each agent's first check on DAY1, all drawn from the run id (so they can be recomputed for any run)."""
    rng = random.Random(f"{run_id}-setup")
    names = [f"user{x}" for x in rng.sample(range(10, 100), agents)]
    posts = [(rng.randrange(-1440, 0), a) for a in names for _ in range(own)]
    return names, posts, {a: rng.randrange(0, 1440) for a in names}


class Flash:
    def __init__(self, s: FlashSettings, run, workers=8):
        self.s, self.run, self.workers = s, run, workers
        self.names, self.posts, self.next = setup(run.run_id, s.agents, s.own)
        self.texts = post_texts(s.topic, s.task)
        self.backend = make_backend(s.model)
        self.count = {a: 0 for a in self.names}

    def _shown(self, t, author, viewer, now):
        if self.s.condition == "coupled":
            return t
        r = random.Random(f"{self.run.run_id}-blind-{author}-{t}-{viewer}")
        return now - r.randrange(1, self.s.window_h * 60)

    def served(self, t, agent):
        """Server task: whether a request at t was served (first come, first served within its 10-minute window)."""
        w0 = t - t % 10
        ahead = sorted((u, a) for u, a in self.posts if w0 <= u < w0 + 10)
        return ahead.index((t, agent)) < self.s.capacity

    def server_prompt(self, agent, now):
        """Server task: own last requests with their results, and the status page (requests per hour, last 24 h).
        Scrambled condition: each request is counted at a random time of the last 24 h, the same for every viewer."""
        lib = library()["tasks"]["server"]
        own = sorted(t for t, a in self.posts if a == agent and t < now)[-self.s.own:]
        lines = [f"[{d:%a %b} {d.day} {hhmm(m)}] {lib['ok'] if self.served(t, agent) else lib['busy']}"
                 for t in own for d, m in [stamp(t)]]
        h0 = now // 60
        counts = {h: 0 for h in range(h0 - 24, h0)}
        for t, a in self.posts:
            if self.s.condition == "blind":
                t = now - random.Random(f"{self.run.run_id}-status-{a}-{t}").randrange(1, 24 * 60)
            if (t // 60) in counts and t < now:
                counts[t // 60] += 1
        status = [f"[{d:%a %b} {d.day} {hhmm(h * 60 % 1440)}-{hhmm((h + 1) * 60 % 1440)}] {c} request{'' if c == 1 else 's'}"
                  for h, c in counts.items() for d, _ in [stamp(h * 60)]]
        date, minute = stamp(now)
        user = (f"Current time: {date:%a %b} {date.day} {hhmm(minute)}.\n{lib['header']}\n" + ("\n".join(lines) or "(none yet)")
                + f"\n\n{lib['status_header']}\n" + "\n".join(status))
        return system_prompt(agent, self.s.topic, task="server"), user, len(own)

    def prompt(self, agent, now, k):
        if self.s.task == "server":
            return self.server_prompt(agent, now)
        r = random.Random(f"{self.run.run_id}-{agent}-{k}")
        lo = now - self.s.window_h * 60
        own = sorted(t for t, a in self.posts if a == agent and t < now)[-self.s.own:]
        others = [(t, a) for t, a in self.posts if a != agent and lo <= t < now]
        if len(others) > self.s.others:
            others = r.sample(others, self.s.others)
        shown = sorted([(t, agent) for t in own] + [(self._shown(t, a, agent, now), a) for t, a in others])
        items = [Post(*stamp(t), a).line(fill_numbers(r.choice(self.texts), r)) for t, a in shown]
        date, minute = stamp(now)
        return (system_prompt(agent, self.s.topic, task=self.s.task),
                user_message(date, items, now=hhmm(minute), task=self.s.task, extra=self.prices(now)), len(items))

    def prices(self, now):
        """Market task: the price at each full hour of the last 24 hours, from one fixed simulated path (a random
        walk with 0.5% steps per hour from 100, the same for every run and condition, not moved by trades)."""
        if self.s.task != "market":
            return None
        h0 = now // 60
        lines = [f"[{d:%a %b} {d.day} {hhmm(m)}] {price_at(h):.2f}" for h in range(h0 - 23, h0 + 1)
                 for d, m in [stamp(h * 60)]]
        return library()["tasks"]["market"]["prices_header"] + "\n" + "\n".join(lines)

    def _call(self, agent, now):
        k = self.count[agent]
        system, user, n_seen = self.prompt(agent, now, k)
        date, minute = stamp(now)
        row = {"agent": agent, "check": k, "at": now, "day": now // 1440 + 1, "date": str(date), "time": hhmm(minute),
               "model": self.s.model, "n_seen": n_seen, "system": system, "user": user}
        try:
            r = self.backend(system, user)
            v = next_check(r["text"])
            row.update({"raw": r["text"], "pick": hhmm(v) if v is not None else None, "value": v,
                        "next_at": next_after(now, v) if v is not None else now + 1440,
                        "model_used": r.get("model_used"), "error": None})
        except Exception as e:  # noqa: BLE001 - recorded; the run stops and resumes from here
            row["error"] = str(e)[:300]
        return row

    def _replay(self, rows):
        for r in sorted(rows, key=lambda r: (r["at"], r["agent"])):
            self.posts.append((r["at"], r["agent"]))
            self.next[r["agent"]] = r["next_at"]
            self.count[r["agent"]] = max(self.count[r["agent"]], r["check"] + 1)

    def simulate(self):
        import fcntl
        self._lock = open(self.run.dir / ".lock", "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{self.run.run_id} is already being run by another process")
        self._replay(self.run.done_rows())
        end, day = self.s.days * 1440, None
        while True:
            t0 = min(self.next.values())
            if t0 >= end:
                break
            batch = [a for a in self.names if self.next[a] < t0 + self.s.batch_min]
            with ThreadPoolExecutor(self.workers) as ex:
                rows = list(ex.map(lambda a: self._call(a, self.next[a]), batch))
            bad = [r for r in rows if r["error"]]
            if bad:
                raise SystemExit(f"{len(bad)} calls failed at {stamp(t0)}; re-run the same command to resume. "
                                 f"First error: {bad[0]['error'][:200]}")
            for r in rows:
                self.run.append(r)
            self._replay(rows)
            if t0 // 1440 != day:
                day = t0 // 1440
                print(f"day {day + 1}: {sum(self.count.values())} checks so far", flush=True)

    def describe(self):
        return {"settings": asdict(self.s), "agents": self.names}
