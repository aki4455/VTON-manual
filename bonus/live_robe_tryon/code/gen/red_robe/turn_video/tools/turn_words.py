"""The timed lines of the video prompt ("[1.0s-4.0s] She slowly turns to her right ..."), made from the turn and the
arms of every frame (turn_pose.py's turn.json). Standard library only.

TURN: 0 = she faces the camera; positive = her left side comes to the front (she turns to her right and looks
towards the left edge of the picture); 180 = the back.
"""


def facing_words(turn):
    t = (turn + 180) % 360 - 180
    if abs(t) < 30:
        return "facing the camera"
    if abs(t) > 150:
        return "with her back to the camera"
    side = "left" if t > 0 else "right"
    if 60 <= abs(t) <= 120:
        return f"in profile, facing the {side} side of the frame, her {side} side to the camera"
    return f"half-turned towards the {side} side of the frame"


def segments(turn, arms, first, last):
    """Runs of frames first..last that are 'stop', 'turn' or 'arms': [kind, first, last]."""
    runs = []
    for i in range(first, last + 1):
        if i == 0:
            kind = "stop"
        elif abs(turn[i] - turn[i - 1]) > 1e-6:
            kind = "turn"
        elif abs(arms[i] - arms[i - 1]) > 1e-6:
            kind = "arms"
        else:
            kind = "stop"
        if runs and runs[-1][0] == kind:
            runs[-1][2] = i
        else:
            runs.append([kind, i, i])
    merged = []
    for run in runs:   # a run of one or two frames (the first frame of a turn) joins the run before
        if merged and run[2] - run[1] < 2:
            merged[-1][2] = run[2]
        else:
            merged.append(run)
    if len(merged) > 1 and merged[0][2] - merged[0][1] < 2:   # ... or, at the very start, the run after it
        merged[1][1] = merged[0][1]
        merged.pop(0)
    return merged


def timed_lines(turn, arms, first, last, fps=24):
    """Lines for the frames first..last, with times counted from `first`."""
    lines = []
    for kind, a, b in segments(turn, arms, first, last):
        t0, t1 = (a - first) / fps, (b + 1 - first) / fps
        end = turn[b]
        if kind == "stop":
            text = f"She stands still, {facing_words(end)}."
        elif kind == "arms":
            text = ("She slowly lowers her arms until they hang beside her body." if arms[b] > arms[a - 1 if a else 0]
                    else "She slowly moves her arms a little away from her body.") + f" She stays {facing_words(end)}."
        else:
            way = "right" if turn[b] > turn[max(a - 1, 0)] else "left"
            amount = abs(turn[b] - turn[max(a - 1, 0)])
            size = "a quarter turn" if amount <= 100 else "a half turn" if amount <= 190 else "a full turn"
            goal = facing_words(end)
            goal = "her back is to the camera" if goal.startswith("with her back") else "she is " + goal
            text = f"She slowly turns to her {way}, {size}, until {goal}."
        lines.append(f"[{t0:.1f}s-{t1:.1f}s] {text}")
    return lines
