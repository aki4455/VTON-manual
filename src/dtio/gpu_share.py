"""The GPU is shared with the live try-on server (RTV/live_server.py).
Long GPU jobs pause while somebody streams on it, so the live demo stays fast."""
import time
from datetime import datetime, timedelta

from . import paths


def someone_streaming(max_age_s=15, min_ms=12):
    """True if the live server served frames with a person in view during the last seconds
    (its log line '... frames/s served, the server's time per frame N ms ...', N > 12 ms)."""
    try:
        with open(paths.LIVE_LOG, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 200_000))
            lines = [l for l in f.read().decode("utf-8", "ignore").splitlines() if "frames/s served" in l]
    except OSError:
        return False
    if not lines:
        return False
    line = lines[-1]
    try:
        t = datetime.strptime(line[:8], "%H:%M:%S").time()
    except ValueError:
        return False
    now = datetime.now()
    seen = datetime.combine(now.date(), t)
    if seen > now + timedelta(seconds=5):
        seen -= timedelta(days=1)
    if (now - seen).total_seconds() > max_age_s:
        return False
    try:
        ms = int(line.split("time per frame ")[1].split(" ms")[0])
    except (IndexError, ValueError):
        return True
    return ms > min_ms


def wait_until_free(quiet_s=60, log=print):
    """Block while somebody streams; return when the live server was quiet for `quiet_s` seconds."""
    if not someone_streaming():
        return
    log("somebody streams on the live try-on: pausing")
    quiet = 0
    while quiet < quiet_s:
        time.sleep(5)
        quiet = 0 if someone_streaming() else quiet + 5
    log("live try-on quiet again: continuing")
