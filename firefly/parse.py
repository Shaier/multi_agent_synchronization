"""Reading the chosen time out of a reply."""
import re

NEXT_CHECK = re.compile(r'"next_check"\s*:\s*"[^"]*?(\d{1,2}):(\d\d)')  # first HH:MM inside the value ("Fri 15:30")


def next_check(text):
    """Minutes after 00:00 of the time in {"next_check": "..."}, or None if there is no valid time."""
    m = NEXT_CHECK.search(text or "")
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


CLOCK = re.compile(r"(\d{1,2}):(\d\d)\s*([AaPp]\.?[Mm]\.?)?")


def clock_time(text):
    """Minutes after 00:00 of the first H:MM in a tool argument ("13:00", "1:00 PM", "Sat 09:30"), or None."""
    m = CLOCK.search(text or "")
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return None
    h = int(m.group(1))
    if m.group(3):
        if h > 12:
            return None
        h = h % 12 + (12 if m.group(3)[0] in "Pp" else 0)
    return h * 60 + int(m.group(2))
