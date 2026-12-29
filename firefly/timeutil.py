"""Clock-time helpers. Times of day are integer minutes after 00:00 (0-1439)."""


def hhmm(minutes):
    m = int(round(minutes)) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def minutes(hh_mm):
    h, m = hh_mm.split(":")
    return int(h) * 60 + int(m)


def circ_dist(a, b):
    """Distance in minutes between two times of day on the 24-hour circle."""
    d = abs(a - b) % 1440
    return min(d, 1440 - d)
