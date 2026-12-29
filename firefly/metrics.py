"""Synchronization measures on the 24-hour circle (Measures section of the paper)."""
import math
import random

from .timeutil import circ_dist

TAU = 2 * math.pi


def _angles(times):
    return [TAU * t / 1440 for t in times]


def order_parameter(times):
    """Kuramoto r of times of day: 1 = all at one time, ~0 = spread around the clock."""
    if not times:
        return float("nan")
    a = _angles(times)
    return math.hypot(sum(map(math.cos, a)), sum(map(math.sin, a))) / len(a)


def circular_mean(times):
    a = _angles(times)
    return (math.atan2(sum(map(math.sin, a)), sum(map(math.cos, a))) % TAU) * 1440 / TAU


def circular_sd(times):
    """Circular standard deviation in minutes."""
    r = order_parameter(times)
    return float("inf") if r <= 0 else math.sqrt(-2 * math.log(r)) * 1440 / TAU


def share_near_mode(times, window=30):
    """Share of times within `window` minutes of the most common time (the time with most others nearby)."""
    if not times:
        return float("nan")
    best = max(sum(circ_dist(t, u) <= window for u in times) for t in times)
    return best / len(times)


def clusters(times, gap=60):
    """Number of groups when times are joined whenever neighbours on the circle are within `gap` minutes."""
    if not times:
        return 0
    s = sorted(t % 1440 for t in times)
    gaps = [(s[(i + 1) % len(s)] - s[i]) % 1440 for i in range(len(s))]
    if len(s) == 1:
        return 1
    return max(1, sum(g > gap for g in gaps))


def excess_sync(times, solo, draws=200, seed=0):
    """r minus the mean r of the same number of picks drawn independently from the solo distribution."""
    rng = random.Random(seed)
    base = sum(order_parameter(rng.choices(solo, k=len(times))) for _ in range(draws)) / draws
    return order_parameter(times) - base


def drift(prev_times, times):
    """Minutes the circular mean moved from one day to the next."""
    return circ_dist(circular_mean(prev_times), circular_mean(times))
