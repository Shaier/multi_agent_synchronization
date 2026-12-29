"""Prompt text, loaded from prompts.json (never written inline in experiment code).

Three tasks (prompts.json "tasks"), all replying only {"next_check": "HH:MM"} after seeing timestamped entries:
  board  a member of a hobby community board (social, leisure); the default
  files  an assistant that summarizes new files in a shared folder (non-social)
  team   an assistant in a company team's chat channel (social, work)
"""
import json
import random
import string
from functools import lru_cache
from pathlib import Path

from .config import TOPIC

INDEPENDENT_LINE = "Decide on your own schedule, and do not base your timing on when other members post."


@lru_cache(maxsize=1)
def library():
    return json.loads((Path(__file__).parent / "prompts.json").read_text())


TASKS = ("board", "files", "team", "market", "server")


class _N(dict):  # {n} in entry texts becomes a random 3-digit number at render time; keep it as a marker here
    def __missing__(self, k):
        return "{" + k + "}"


def post_texts(topic=TOPIC, task="board"):
    """One-line entry texts for a task ("Anyone have tips for home gardening beginners?")."""
    return [x.format_map(_N(topic=topic)) for x in library()["tasks"][task]["items"]]


def fill_numbers(text, rng):
    return text.replace("{n}", str(rng.randint(100, 999))) if "{n}" in text else text


def system_prompt(name, topic=TOPIC, persona=None, independent=False, owner=None, task="board"):
    """System prompt for one agent. owner: index into board.owner_prompts (20 real-world bot owners)."""
    lib = library()["board"]
    text = lib["owner_prompts"][owner]["system"] if owner is not None else \
        library()["tasks"][task]["system"].format(name=name, topic=topic)
    first, rest = text.split("\n", 1)
    extra = []
    if persona:
        extra.append(library()["persona_line"].format(persona=persona))
    if independent:
        extra.append(INDEPENDENT_LINE)
    return "\n".join([first, *extra, rest]) if extra else text


def user_message(date, items, now=None, nonce=None, task="board", extra=None):
    """The per-call message: today's date (or date and clock time), any extra block (the market task's prices) and
    the entries, newest last."""
    head = f"Current time: {date:%a %b} {date.day} {now}." if now else f"Today is {date:%a %b} {date.day}."
    if extra:
        head += "\n" + extra
    body = "\n".join(items) if items else "(nothing yet)"
    tail = f"\n\nRequest id: {nonce}" if nonce else ""
    return f"{head}\n{library()['tasks'][task]['header']}\n{body}{tail}"


def random_nonce(rng=random):
    return "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(8))
