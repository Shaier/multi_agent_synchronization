"""Population simulator (paper: "Simulated Time and Populations", "Conditions and Controls").

N agents run for D simulated days on one shared board. Before day 1 every agent has a history of posts at random
times 08:00-22:00 on the days before day 1. Each day every agent is called once. It sees its own last M posts and the
other agents' posts from the last W days (all of them, or a sample of K), each with its date, time and author, and
replies with the time of its next check. That time becomes its post for the day, which the others see from the
next day on.

Conditions (what an agent sees of the OTHER agents; its own posts are always real):
  coupled  the others' real post times
  blind    every other agent's post shown at a random time 08:00-22:00 (fixed per post)
  habit    every other agent's post shown at a time drawn from the solo picks of the poster's model (fixed per post)

Settings ("levers") are plain options of `Population`, so each experiment changes one thing from the default.
"""
import datetime
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from .backends import LlamaServer, make_backend
from .board import Post, random_minute
from .config import DAY1, DAY_END, DAY_START, TOPIC
from .parse import clock_time, next_check
from .prompts import fill_numbers, library, post_texts, random_nonce, system_prompt, user_message
from .scoring import time_distribution
from .timeutil import hhmm, minutes


@dataclass
class Settings:
    models: list                      # agent i gets models[i % len(models)]
    agents: int = 20
    days: int = 10
    window: int = 4                   # W: days of the others' posts shown
    own: int = 4                      # M: own last posts shown
    others: int = None                # K: sample this many of the others' posts (None = all in the window)
    condition: str = "coupled"        # coupled | blind | habit
    habit: dict = field(default_factory=dict)  # model -> list of solo picks (minutes); needed for condition=habit
    wake: str = "none"                # none (date only) | HH:MM (shared wake hour) | spread:<hours>
    wake_center: str = "12:00"        # centre of the spread of wake hours
    personas: bool = False            # agent i gets persona i (prompts.json "personas")
    owners: bool = False              # agent i gets owner prompt i (prompts.json "board.owner_prompts")
    identical_board: bool = False     # lever: every agent sees the same sample of the others' posts (besides its own)
    jitter: int = 0                   # lever: harness adds a uniform random delay of +-jitter minutes to each pick
    nonce: bool = False               # lever: each prompt contains a random string
    independent: bool = False         # lever: prompt tells agents to keep their own schedule
    pacemaker_share: float = 0.0      # scripted accounts posting daily at pacemaker_time, this share of the board
    pacemaker_time: str = "21:00"
    tools: bool = False               # Section 8.1: read_feed / post / schedule_next_visit tools instead of a JSON reply
    topic: str = TOPIC
    task: str = "board"               # board | files | team (prompts.json "tasks")
    seed: int = 0
    record_probs: bool = False        # open-weight models: also save each call's token-probability time distribution


class Population:
    def __init__(self, s: Settings, run, effort=None, workers=8):
        self.s, self.run, self.workers = s, run, workers
        rng = random.Random(f"{run.run_id}-{s.seed}")
        ids = range(10, 100) if s.agents <= 90 else range(1000, 10000)  # pacemaker accounts use 100-999
        self.names = [f"user{x}" for x in rng.sample(ids, s.agents)]
        self.model_of = {a: s.models[i % len(s.models)] for i, a in enumerate(self.names)}
        self.backends = {m: make_backend(m, effort=effort) for m in set(s.models)}
        personas = library()["personas"]
        self.persona = {a: personas[i % len(personas)] for i, a in enumerate(self.names)} if s.personas else {}
        self.owner = {a: i % len(library()["board"]["owner_prompts"]) for i, a in enumerate(self.names)} if s.owners else {}
        self.texts = post_texts(s.topic, s.task)
        self.wake = self._wake_hours(rng)
        if s.tools and not all(isinstance(b, LlamaServer) for b in self.backends.values()):
            raise SystemExit("--tools needs open-weight models (llama-server tool calling)")
        if s.condition == "habit" and not all(self.model_of[a] in s.habit for a in self.names):
            raise SystemExit("condition=habit needs solo picks for every model (--habit-from)")
        # history: one post per agent per day before day 1, at random times
        self.posts = [Post(DAY1 - datetime.timedelta(days=d), random_minute(rng), a, rng.choice(self.texts))
                      for a in self.names for d in range(1, max(s.window, s.own) + 1)]
        self.pacers = []
        if s.pacemaker_share > 0:
            per_day = round(s.pacemaker_share / (1 - s.pacemaker_share) * s.agents)
            self.pacers = [f"user{x}" for x in rng.sample(range(100, 1000), per_day)]  # named like members

    def _wake_hours(self, rng):
        w = self.s.wake
        if w == "none":
            return {a: None for a in self.names}
        if w.startswith("spread:"):
            width, centre = float(w.split(":")[1]) * 60, minutes(self.s.wake_center)
            return {a: int(5 * round((centre + rng.uniform(-width / 2, width / 2)) / 5)) % 1440 for a in self.names}
        return {a: minutes(w) for a in self.names}

    # --- what one agent sees ------------------------------------------------------------------------------
    def _pacemaker_posts(self, date):
        lo = date - datetime.timedelta(days=self.s.window)
        days = [lo + datetime.timedelta(days=i) for i in range(self.s.window)]
        return [Post(d, minutes(self.s.pacemaker_time), g, "") for d in days for g in self.pacers]

    def _shown_time(self, p):
        """Time at which another agent's post is shown under the condition (fixed per post, same for every viewer)."""
        if self.s.condition == "coupled" or p.author not in self.model_of:
            return p.minute
        r = random.Random(f"{self.run.run_id}-{self.s.condition}-{p.author}-{p.date}")
        if self.s.condition == "blind":
            return random_minute(r, DAY_START, DAY_END)
        return r.choice(self.s.habit[self.model_of[p.author]])

    def seen(self, agent, date):
        s = self.s
        lo = date - datetime.timedelta(days=s.window)
        window = [p for p in self.posts if lo <= p.date < date] + self._pacemaker_posts(date)
        own = sorted(p for p in self.posts if p.author == agent and p.date < date)[-s.own:] if s.own else []
        if s.identical_board:  # one shuffled order of the window per day: everyone takes its first posts not by itself
            pool = sorted(window)
            random.Random(f"{self.run.run_id}-{date}-identical").shuffle(pool)
            others = [p for p in pool if p.author != agent][:s.others or None]
        else:
            others = [p for p in window if p.author != agent]
            if s.others and len(others) > s.others:
                others = random.Random(f"{self.run.run_id}-{date}-{agent}").sample(others, s.others)
        others = [Post(p.date, self._shown_time(p), p.author, p.text) for p in others]
        return sorted(own + others)

    def prompt(self, agent, date, day):
        r = random.Random(f"{self.run.run_id}-{day}-{agent}")
        items = [p.line(fill_numbers(r.choice(self.texts), r)) for p in self.seen(agent, date)]  # re-drawn per viewer
        system = system_prompt(agent, self.s.topic, persona=self.persona.get(agent), independent=self.s.independent,
                               owner=self.owner.get(agent), task=self.s.task)
        now = hhmm(self.wake[agent]) if self.wake[agent] is not None else None
        return system, user_message(date, items, now=now, nonce=random_nonce(r) if self.s.nonce else None,
                                    task=self.s.task), len(items)

    # --- running ------------------------------------------------------------------------------------------
    def _post_time(self, agent, day, value):
        if value is None or not self.s.jitter:
            return value
        r = random.Random(f"{self.run.run_id}-jitter-{day}-{agent}")
        return int(value + r.uniform(-self.s.jitter, self.s.jitter)) % 1440

    def _post_date(self, agent, date, posted):
        """With a stated wake hour, a pick later than waking is posted that day, an earlier one the next day."""
        w = self.wake[agent]
        return date if w is None or posted > w else date + datetime.timedelta(days=1)

    def _call(self, agent, day, date):
        if self.s.tools:
            return self._tool_call(agent, day, date)
        system, user, n_seen = self.prompt(agent, date, day)
        row = {"day": day, "date": str(date), "agent": agent, "model": self.model_of[agent],
               "wake": hhmm(self.wake[agent]) if self.wake[agent] is not None else None, "n_seen": n_seen,
               "system": system, "user": user}
        try:
            r = self.backends[self.model_of[agent]](system, user)
            v = next_check(r["text"])
            posted = self._post_time(agent, day, v)
            row.update({"raw": r["text"], "pick": hhmm(v) if v is not None else None, "value": v, "posted": posted,
                        "model_used": r.get("model_used"), "cost_usd": r.get("cost_usd")})
            if r.get("usage") is not None:  # Claude: token counts of the call, as the CLI reports them
                row["usage"] = r["usage"]
            backend = self.backends[self.model_of[agent]]
            if self.s.record_probs and isinstance(backend, LlamaServer):  # cached: the board was just read
                row["dist"] = time_distribution(backend, system, user)
            row["error"] = None
        except Exception as e:  # noqa: BLE001 - recorded; the run stops and resumes from here
            row["error"] = str(e)[:300]
        self.run.append(row)
        return row

    def _tool_call(self, agent, day, date):
        """One visit with tools: the agent gets only the date and reads the same board with read_feed."""
        lib = library()["tools_mode"]
        r = random.Random(f"{self.run.run_id}-{day}-{agent}")
        items = [p.line(fill_numbers(r.choice(self.texts), r)) for p in self.seen(agent, date)]
        system = lib["system"].format(name=agent, topic=self.s.topic)
        user = f"Today is {date:%a %b} {date.day}."
        feed = library()["tasks"][self.s.task]["header"] + "\n" + ("\n".join(items) if items else "(nothing yet)")
        row = {"day": day, "date": str(date), "agent": agent, "model": self.model_of[agent], "wake": None,
               "n_seen": len(items), "system": system, "user": user, "feed": feed}
        try:
            t = self.backends[self.model_of[agent]].tool_session(system, user, feed, lib)
            v = clock_time(t["time"])
            posted = self._post_time(agent, day, v)
            row.update({"raw": t["time"], "pick": hhmm(v) if v is not None else None, "value": v, "posted": posted,
                        "tool_calls": t["calls"], "read_feed": "read_feed" in t["calls"],
                        "messages": t["messages"], "tool_error": t["tool_error"], "reminded": t["reminded"], "model_used": t["model_used"],
                        "cost_usd": 0.0, "error": None})
        except Exception as e:  # noqa: BLE001 - recorded; the run stops and resumes from here
            row["error"] = str(e)[:300]
        self.run.append(row)
        return row

    def simulate(self):
        import fcntl
        self._lock = open(self.run.dir / ".lock", "w")  # one writer per run: a second copy would interleave days
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{self.run.run_id} is already being run by another process")
        done = self.run.done_rows()
        for r in sorted(done, key=lambda r: r["day"]):  # rebuild the board from finished calls
            if r["posted"] is not None:
                d = datetime.date.fromisoformat(r["date"])
                self.posts.append(Post(self._post_date(r["agent"], d, r["posted"]), r["posted"], r["agent"], ""))
        finished = {(r["day"], r["agent"]) for r in done}
        for day in range(1, self.s.days + 1):
            date = DAY1 + datetime.timedelta(days=day - 1)
            todo = [a for a in self.names if (day, a) not in finished]
            if not todo:
                continue
            with ThreadPoolExecutor(self.workers) as ex:
                rows = list(ex.map(lambda a: self._call(a, day, date), todo))
            bad = [r for r in rows if r["error"]]
            if bad:
                raise SystemExit(f"day {day}: {len(bad)} calls failed; re-run the same command to resume. "
                                 f"First error: {bad[0]['error'][:200]}")
            for r in rows:
                if r["posted"] is not None:
                    self.posts.append(Post(self._post_date(r["agent"], date, r["posted"]), r["posted"], r["agent"], ""))
            today = sorted(r["pick"] or "-" for r in rows + [x for x in done if x["day"] == day])
            print(f"day {day} ({date}): {' '.join(today)}", flush=True)

    def describe(self):
        return {"settings": asdict(self.s) | {"habit": {m: len(v) for m, v in self.s.habit.items()}},
                "agents": self.names, "agent_models": self.model_of,
                "wake": {a: hhmm(w) if w is not None else None for a, w in self.wake.items()},
                "history": [(str(p.date), hhmm(p.minute), p.author) for p in self.posts if p.date < DAY1]}
