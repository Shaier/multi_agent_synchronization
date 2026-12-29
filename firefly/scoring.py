"""Token-probability measure for open-weight models: the model's full distribution over the time it writes.

For one prompt (one forward pass over the board):
  1. greedy reply -> the text the model writes before the time (usually '{"next_check": "', sometimes a date such
     as "Thu Nov 12 "): the prefix is everything before the first HH:MM, the time the parser reads;
  2. P(hour) for 00-23 from the tokens after that prefix. Tokenizers differ: Qwen writes each digit as its own token
     ("1", "5"), Llama-3 writes "15" as one token. So the text is grown token by token over the likely tokens until
     it is a complete hour (two digits, or one digit then ":"); every branch is one cached request;
  3. P(minute | hour) for every hour with P(hour) >= MINUTE_HOURS (the two minute digits after "HH:", whether the
     tokenizer writes ":", "3", "0" or ":", "30" or ":30");
  4. P(target) = P(hour) x P(":") x P(minute digits) for a given target time.
Only step 1 reads the whole board; every later request adds a few tokens and reuses the server's prompt cache.
Some probability at that position can go to non-digits ("Mon"), so distributions are also normalized:
P(... | a time is written there). p_target_norm is the number we report.

Everything is saved per prompt (hour distribution, minute distributions, the raw first-digit probabilities), so later
analyses can ask about any other time, or draw HH:MM picks (e.g. for habit matching), without rerunning the model.
"""
import random
import re

FORMAT_START = '{"next_check": "'
MINUTE_HOURS = 0.05     # minute distributions are read for hours at least this likely
MINUTE_FLOOR = 0.02     # second minute digits are read after first minute digits at least this likely


def _expand(server, base, start, classify, keep):
    """Probability of each complete outcome after base + start, summed over tokenizations.
    classify(text) -> an outcome key, "more" (incomplete, read the next token) or None (not a time).
    keep(text, p) -> whether an incomplete branch of probability p is worth another request."""
    out, todo = {}, [(start, 1.0)]
    while todo:
        text, p = todo.pop()
        for tok, q in server.next_token_probs(base + text).items():
            if not tok:  # byte pieces of a longer character decode to "": never part of a time
                continue
            t, pq = text + tok, p * q
            c = classify(t)
            if c == "more" and keep(t, pq):
                todo.append((t, pq))
            elif c not in (None, "more"):
                out[c] = out.get(c, 0.0) + pq
    return out


def _hour_of(t):
    """Hour written by text t (after the prefix): "15" -> 15, "9" -> 9, "1:" -> 1, "1" -> "more"."""
    m = re.match(r"\d+", t)
    if not m:
        return None
    d, rest = m.group(), t[m.end():]
    if len(d) >= 2:
        return int(d) if len(d) == 2 and int(d) < 24 else None
    if rest:
        return int(d) if rest.startswith(":") and d != "0" else None
    return int(d) if d in "3456789" else "more"


def _minute_of(t):
    """Minute written after "HH" (t starts after the hour): ":30" -> "30", ":3" -> "more", "" or ":" -> "more"."""
    if t in ("", ":"):
        return "more"
    m = re.match(r":(\d+)", t)
    if not m:
        return None
    d = m.group(1)
    if len(d) >= 2:
        return d if len(d) == 2 and int(d) < 60 else None
    return "more" if d in "012345" and m.end() == len(t) else None


def _minutes(server, base, hh):
    """{"MM": P(MM | hour hh then ":")} for the likely minutes, and P(":" | hh)."""
    first = server.next_token_probs(base + hh)
    p_colon = sum(q for tok, q in first.items() if tok.startswith(":"))
    keep = lambda t, p: t == ":" or p >= MINUTE_FLOOR * p_colon  # noqa: E731
    joint = _expand(server, base + hh, "", _minute_of, keep)
    out = {mm: round(p / p_colon, 6) for mm, p in sorted(joint.items()) if p_colon and p / p_colon >= 1e-4}
    return out, p_colon


def time_distribution(server, system, user, target=None):
    """Score one prompt with a LlamaServer. target: "HH:MM" or None. Returns a JSON-ready dict."""
    prompt = server.chat_prompt(system, user)
    greedy = server.greedy(prompt)
    times = list(re.finditer(r"(?<!\d)\d{1,2}:\d\d", greedy))
    prefix = greedy[:times[0].start()] if times else FORMAT_START
    base = prompt + prefix
    p1 = server.next_token_probs(base)
    hour = [0.0] * 24
    for h, p in _expand(server, base, "", _hour_of, lambda t, p: p >= 1e-6).items():
        hour[h] += p
    z = sum(hour) or 1.0
    hour_norm = [x / z for x in hour]
    minutes = {}
    for h in range(24):
        if hour_norm[h] >= MINUTE_HOURS or (target and h == int(target[:2])):
            mins, p_colon = _minutes(server, base, f"{h:02d}")
            minutes[f"{h:02d}"] = {"p_colon": round(p_colon, 6), "minutes": mins}
    top = max(range(24), key=hour.__getitem__)
    p_digit = sum(q for t, q in p1.items() if t[:1].isdigit())
    out = {"greedy": greedy, "prefix": prefix, "p_digit_first": round(p_digit, 5),
           "first_token_probs": {k: round(v, 6) for k, v in sorted(p1.items(), key=lambda kv: -kv[1])[:20]},
           "hour": [round(x, 6) for x in hour], "hour_norm": [round(x, 6) for x in hour_norm],
           "minutes": minutes, "top_hour": top, "p_top_hour": round(hour_norm[top], 6)}
    if target:
        hh, mm = target.split(":")
        m = minutes[hh]
        p_t = hour[int(hh)] * m["p_colon"] * m["minutes"].get(mm, 0.0)
        out.update({"p_hour": round(hour[int(hh)], 6), "p_target": round(p_t, 6), "p_target_norm": round(p_t / z, 6)})
    return out


def draw_times(row, n, rng=random):
    """Draw n HH:MM picks (as minutes after 00:00) from a scored row: hour from hour_norm, minute from that hour's
    minute distribution (":00" if the hour was too unlikely to have one)."""
    hours = list(range(24))
    out = []
    for h in rng.choices(hours, weights=row["hour_norm"], k=n):
        mins = row["minutes"].get(f"{h:02d}", {}).get("minutes")
        m = int(rng.choices(list(mins), weights=list(mins.values()))[0]) if mins else 0
        out.append(h * 60 + m)
    return out
