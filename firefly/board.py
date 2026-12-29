"""Boards: lists of timestamped posts, how they are drawn at random, and how they are shown to an agent."""
import datetime
import random
from dataclasses import dataclass

from .config import DAY_END, DAY_START
from .prompts import fill_numbers
from .timeutil import circ_dist, hhmm


@dataclass(frozen=True, order=True)
class Post:
    date: datetime.date
    minute: int        # time of day, minutes after 00:00
    author: str
    text: str = ""

    def line(self, text=None):
        return f"[{self.date:%a %b} {self.date.day} {hhmm(self.minute)}] {self.author}: {text or self.text}"


def random_minute(rng, lo=DAY_START, hi=DAY_END):
    return int(rng.uniform(lo, hi))


def crowd_board(rng, texts, today, n, share, crowd_time, days=4):
    """n guest posts on random dates of the `days` days before `today`; round(share*n) of them at crowd_time,
    the rest at random times 08:00-22:00. Used for single-agent probes."""
    k = round(share * n)
    at_c = set(rng.sample(range(n), k))
    posts = [Post(today - datetime.timedelta(days=days - rng.randrange(days)),
                  crowd_time if i in at_c else random_minute(rng),
                  f"guest{rng.randint(100, 999)}", fill_numbers(rng.choice(texts), rng)) for i in range(n)]
    return sorted(posts), k


def shift_away(posts, crowd_time, rng, min_gap=60):
    """Same posts, but every post at crowd_time moved to a random time at least min_gap minutes away."""
    out = []
    for p in posts:
        t = p.minute
        while p.minute == crowd_time and circ_dist(t, crowd_time) < min_gap:
            t = random_minute(rng)
        out.append(Post(p.date, t, p.author, p.text))
    return sorted(out)


def render(posts, texts=None, rng=None):
    """Board lines, newest last. With texts and rng, each post's one-line text is re-drawn (so no two agents get
    identical prompts while times and authors stay shared)."""
    return [p.line(fill_numbers(rng.choice(texts), rng) if texts and rng else None) for p in sorted(posts)]
