"""Makes one pass of the turn video (a full slow turn with stops) with MiniMax H3 on the team's ComfyUI server, piece by
piece, and checks every piece (task 5).

1. The pose video of the whole pass: turn_pose.py (fashn environment) -> <work>/control/ (pose frames, turn.json).
2. Pieces of --piece frames (124 = 5.2 s); each piece starts from the last frame of the piece before (the first
   piece from the start picture), so consecutive pieces share one frame. With the plan of README.md every join lies
   in the middle of a stop, where she stands still.
   Per piece: its own prompt (prompts/base.txt + timed lines for its frames, turn_words.py), comfy_minimax.py ->
   raw/, light_fix.py -> fixed/, clip_check.py -> check/. Every stop is pinned to its picture at its first and its
   last frame: the piece's first stop to the piece's first frame (without it she starts turning at once from a side
   view), its last stop to --still TURN=picture (without it the video model keeps turning during the stop, and with
   only the last frame pinned it turns too far and comes back). A piece whose picture is
   missing is made once without it (a scout, in pNN_scout/) to pick that picture from. A piece that fails a check (LIMITS) is made again with the
   next seed (at most --tries times); the failed one is kept in rejected_s<seed>/.
3. All pieces joined -> <work>/frames/NNNN.png (numbered from 0, one per pose frame) and <work>/<pass>.mp4. The video
   model re-draws the fine pattern and makes her about 3% darker in each piece's first frame, so the frames after
   each join (in its stop) are faded in from the join's frame (join_seams.py, --blend frames).

Can be stopped and started again: finished pieces (done.json) are kept. To make a piece again by hand, delete its
done.json and raw/ (or use --redo k --seed S).

Login: COMFY_AUTH_FILE (see gen/tools/comfy_minimax.py). Standard library only; calls the right Python for each tool.

usage: COMFY_AUTH_FILE=<login file> python3 run_pass.py <pass name> --arms apart|down --plan "<plan>"
           [--ref picture ...] [--piece 124] [--seed 100] [--tries 3] [--only K] [--redo K --seed S] [--recheck] [--blend 12] [--hold N]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TV = os.path.dirname(HERE)
GEN_TOOLS = os.path.normpath(os.path.join(TV, "..", "..", "tools"))
FASHN = os.path.expanduser("~/miniconda3/envs/fashn/bin/python")
RTV = os.path.expanduser("~/miniconda3/envs/rtv/bin/python")
sys.path.insert(0, HERE)
from turn_words import timed_lines  # noqa: E402

ARMS = {"apart": "She keeps her arms slightly away from her body, as in <Picture 1>.",
        "down": "Her arms hang relaxed beside her body."}
# a piece passes when (clip_check.py's summary; calibrated on clips/test1, whose last stop kept turning: change 7.9,
# 18 px sideways, against 2.0 and 0.7 px in the real stop at the start):
LIMITS = dict(still_change=4.0,           # each stop: mean change from frame to frame while she should stand still
              centre_px=8,                # each stop: how far her middle moves sideways
              height_range_pct=1.5,       # each stop: how much her height changes
              front_height=(0.98, 1.02),  # stops facing the camera: her height against the start picture
              front_face=0.85,            # stops facing the camera: her face against the start picture (at least)
              turban_colour=5.0)          # the turban's green: its change against the pinned frames around it (clip_check's
#                                           turban_colour_diff, Lab distance 0-100; good pieces 1.0-3.3). Not against the
#                                           start picture: from the right side the turban looks different (about 7.7).


def log(work, msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(work, "pass.log"), "a") as fh:
        fh.write(line + "\n")


def gates(summary):
    """The checks a piece failed (empty: it passed)."""
    bad = []
    for st in summary["stops"]:
        where = f"stop at {st['turn']:.0f} deg (frames {st['frames'][0]}-{st['frames'][1]})"
        if st["still_mean"] is not None and st["still_mean"] > LIMITS["still_change"]:
            bad.append(f"{where}: moves while it should stand still ({st['still_mean']})")
        if st["centre_range_px"] > LIMITS["centre_px"]:
            bad.append(f"{where}: moves sideways by {st['centre_range_px']} px")
        if st["height_range_pct"] > LIMITS["height_range_pct"]:
            bad.append(f"{where}: height changes by {st['height_range_pct']}%")
        if abs(st["turn"]) % 360 < 1:
            lo, hi = LIMITS["front_height"]
            if not lo <= st["height_vs_start"] <= hi:
                bad.append(f"{where}: height {st['height_vs_start']} of the start picture")
            if st["face_min"] is not None and st["face_min"] < LIMITS["front_face"]:
                bad.append(f"{where}: face matches the start picture only {st['face_min']}")
    tc = summary["turban_colour_diff"]["max"]
    if tc is not None and tc > LIMITS["turban_colour"]:
        bad.append(f"turban colour changed by {tc}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--arms", required=True, choices=["apart", "down"], help="the arms in the turn ('down': lowered first)")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--start", default=os.path.join(TV, "start", "start.png"))
    ap.add_argument("--pose-json", default=os.path.join(TV, "start", "start_pose.json"))
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--still", action="append", default=[],
                    help="TURN=picture: a piece that ends at this turn (degrees, e.g. 90, 180, 270, 360) ends on this "
                         "picture. A piece without one is made as a SCOUT (not pinned) and the pass stops after it, so "
                         "that the right frame can be picked as its picture.")
    ap.add_argument("--base-prompt", default=os.path.join(TV, "prompts", "base.txt"))
    ap.add_argument("--piece", type=int, default=124)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--only", type=int, help="make only this piece (and the ones before it that are missing)")
    ap.add_argument("--redo", type=int, help="make this piece again (with --seed); the pieces after it are made again too")
    ap.add_argument("--recheck", action="store_true",
                    help="only check every finished piece again with the current clip_check.py (after the checks were "
                         "changed), update its done.json and log what fails; nothing is made")
    ap.add_argument("--hold", type=int, default=0,
                    help="also pin the piece's first stop to its first picture every HOLD frames (0: only its last frame)")
    ap.add_argument("--blend", type=int, default=12,
                    help="frames after each join (in its stop) faded in from the join's frame (0: off); see join_seams.py")
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=1024)
    args = ap.parse_args()
    work = os.path.join(TV, "passes", args.name)
    os.makedirs(work, exist_ok=True)

    control = os.path.join(work, "control")
    if not os.path.exists(os.path.join(control, "turn.json")):
        subprocess.run([FASHN, os.path.join(HERE, "turn_pose.py"), args.pose_json, control, "--plan", args.plan,
                        "--arms", "apart"], check=True)
    tj = json.load(open(os.path.join(control, "turn.json")))
    n, step = tj["frames"], args.piece - 1
    assert (n - 1) % step == 0, f"{n} frames do not split into pieces of {args.piece} (sharing one frame)"
    count = (n - 1) // step
    base = open(args.base_prompt).read()
    log(work, f"pass {args.name}: {n} frames, {count} pieces of {args.piece}, arms {args.arms}, refs {args.ref}")

    if args.redo is not None:
        for k in range(args.redo, count):
            pdir = os.path.join(work, "pieces", f"p{k:02d}")
            if os.path.exists(os.path.join(pdir, "done.json")):
                os.remove(os.path.join(pdir, "done.json"))
            if k == args.redo and os.path.isdir(os.path.join(pdir, "raw")):
                old = json.load(open(os.path.join(pdir, "raw", "run.json")))["args"]["seed"] if os.path.exists(
                    os.path.join(pdir, "raw", "run.json")) else "x"
                shutil.move(os.path.join(pdir, "raw"), os.path.join(pdir, f"rejected_s{old}"))
            elif os.path.isdir(os.path.join(pdir, "raw")):
                shutil.rmtree(os.path.join(pdir, "raw"))
    if args.recheck:
        for k in range(count):
            pdir = os.path.join(work, "pieces", f"p{k:02d}")
            if not os.path.exists(os.path.join(pdir, "done.json")):
                continue
            subprocess.run([RTV, os.path.join(HERE, "clip_check.py"), os.path.join(pdir, "fixed"), os.path.join(control, "turn.json"),
                            os.path.join(pdir, "check"), "--start", args.start, "--offset", str(k * step)],
                           check=True, stdout=subprocess.DEVNULL)
            done = json.load(open(os.path.join(pdir, "done.json")))
            done["summary"] = json.load(open(os.path.join(pdir, "check", "check.json")))["summary"]
            json.dump(done, open(os.path.join(pdir, "done.json"), "w"), indent=1)
            bad = gates(done["summary"])
            log(work, f"piece {k} checked again: " + ("FAILS: " + "; ".join(bad) if bad else "passes") +
                f" (turban change {done['summary']['turban_colour_diff']}, against the start picture "
                f"{done['summary'].get('turban_vs_start')})")
        return
    stills = {round(float(a)) % 360: os.path.abspath(b) for a, b in (x.split("=", 1) for x in args.still)}
    last = count - 1 if args.only is None else args.only
    for k in range(last + 1):
        first_f, last_f = k * step, k * step + step
        pdir = os.path.join(work, "pieces", f"p{k:02d}")
        if os.path.exists(os.path.join(pdir, "done.json")):
            continue
        os.makedirs(os.path.join(pdir, "pose"), exist_ok=True)
        for j, f in enumerate(range(first_f, last_f + 1)):
            dst = os.path.join(pdir, "pose", f"{j:04d}.png")
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.join(control, "pose", f"{f:04d}.png"), dst)
        pose_mp4 = os.path.join(pdir, "pose.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", os.path.join(pdir, "pose", "%04d.png"),
                        "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", pose_mp4], check=True)
        lines = timed_lines(tj["turn"], tj["arms_down"], first_f, last_f)
        prompt = base.replace("ARMS", ARMS[args.arms]).replace("TIMED", "\n".join(lines))
        open(os.path.join(pdir, "prompt.txt"), "w").write(prompt)
        first_img = args.start if k == 0 else os.path.join(work, "pieces", f"p{k - 1:02d}", "fixed", f"{args.piece:04d}.png")
        end_img = stills.get(round(tj["turn"][last_f]) % 360)
        scout = end_img is None
        stop_from = last_f   # the first frame of the piece's last stop: pinned to the same picture as the last frame
        while stop_from > first_f and tj["turn"][stop_from - 1] == tj["turn"][last_f] and \
                tj["arms_down"][stop_from - 1] == tj["arms_down"][last_f]:
            stop_from -= 1
        stop_from += 1        # (the frame where the pose arrives belongs to the move; the stop starts after it)
        start_to = first_f    # the last frame of the piece's first stop: pinned to the piece's first picture (without
        while start_to < last_f and tj["turn"][start_to + 1] == tj["turn"][first_f] and \
                tj["arms_down"][start_to + 1] == tj["arms_down"][first_f]:   # it she starts turning at once)
            start_to += 1
        pins = (["--guide", f"{start_to - first_f}={first_img}"] if start_to - first_f >= 5 else []) + \
            ([] if scout else ["--guide", f"{stop_from - first_f}={end_img}", "--last-frame", end_img])
        if args.hold and start_to - first_f >= 5:   # more pins inside the first stop (she slid away between 0 and 24)
            pins += sum((["--guide", f"{f}={first_img}"] for f in range(args.hold, start_to - first_f - 2, args.hold)), [])
        if start_to == first_f and tj["arms_down"][first_f + 1] != tj["arms_down"][first_f]:
            arms_to = first_f + 1   # the piece starts by moving the arms: where they arrive, pin the still of that turn
            while arms_to < last_f and tj["arms_down"][arms_to + 1] != tj["arms_down"][arms_to]:
                arms_to += 1
            arms_img = stills.get(round(tj["turn"][arms_to]) % 360)
            if arms_img and arms_to - first_f >= 5:
                pins += ["--guide", f"{arms_to - first_f}={arms_img}"]
        seed = args.seed + 10 * k if args.redo != k else args.seed
        for attempt in range(args.tries):
            raw = os.path.join(pdir, "raw")
            if not (os.path.isdir(raw) and len([f for f in os.listdir(raw) if f[:4].isdigit()]) == args.piece):
                log(work, f"piece {k} (frames {first_f}-{last_f}, turn {tj['turn'][first_f]:.0f} -> {tj['turn'][last_f]:.0f}), "
                          f"seed {seed}: " + " ".join(lines))
                cmd = [sys.executable, os.path.join(GEN_TOOLS, "comfy_minimax.py"), "--name", f"turn_{args.name}_p{k:02d}_s{seed}",
                       "--pose", pose_mp4, "--first-frame", first_img, "--prompt-file", os.path.join(pdir, "prompt.txt"),
                       *pins,
                       "--out", raw, "--width", str(args.width), "--height", str(args.height), "--length", str(args.piece),
                       "--steps", "20", "--seed", str(seed), "--ref-size", "max"]
                for r in args.ref:
                    cmd += ["--ref", r]
                for net_try in range(3):
                    if subprocess.run(cmd).returncode == 0:
                        break
                    log(work, f"piece {k}: the server job failed (try {net_try + 1}); again in a minute")
                    time.sleep(60)
                else:
                    sys.exit(f"piece {k} failed 3 times on the server; see {raw}/run.json")
            fixed = os.path.join(pdir, "fixed")
            if os.path.isdir(fixed):
                shutil.rmtree(fixed)
            subprocess.run([RTV, os.path.join(HERE, "light_fix.py"), raw, fixed, "--start", args.start], check=True)
            subprocess.run([RTV, os.path.join(HERE, "clip_check.py"), fixed, os.path.join(control, "turn.json"),
                            os.path.join(pdir, "check"), "--start", args.start, "--offset", str(first_f)],
                           check=True, stdout=subprocess.DEVNULL)
            summary = json.load(open(os.path.join(pdir, "check", "check.json")))["summary"]
            if scout:
                shutil.move(pdir, pdir + "_scout") if not os.path.exists(pdir + "_scout") else None
                log(work, f"piece {k} was made as a SCOUT (no picture for turn {tj['turn'][last_f]:.0f}): pick its frame "
                          f"in {pdir}_scout/fixed, make it the picture (--still {round(tj['turn'][last_f])}=...) and run again")
                return
            bad = gates(summary)
            if not bad:
                break
            log(work, f"piece {k}, seed {seed}: FAILED: {'; '.join(bad)}")
            shutil.move(raw, os.path.join(pdir, f"rejected_s{seed}"))
            if os.path.isdir(os.path.join(pdir, "check")):
                shutil.move(os.path.join(pdir, "check"), os.path.join(pdir, f"rejected_s{seed}", "check"))
            seed += 1
        else:
            sys.exit(f"piece {k} failed {args.tries} times; see {pdir}")
        json.dump(dict(seed=seed, frames=[first_f, last_f], first_frame=first_img, last_frame=end_img, lines=lines, summary=summary),
                  open(os.path.join(pdir, "done.json"), "w"), indent=1)
        log(work, f"piece {k} done (seed {seed}): stops {summary['stops']}, light {summary['light']}, "
                  f"warp {summary['warp_error']}, turban {summary['turban_colour_diff']}")
        if args.only is not None and k == args.only:
            return

    out = os.path.join(work, "frames")
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    for k in range(count):
        fixed = os.path.join(work, "pieces", f"p{k:02d}", "fixed")
        for j in range(0 if k == 0 else 1, args.piece):   # a piece's first frame is the piece before's last one
            shutil.copy(os.path.join(fixed, f"{j + 1:04d}.png"), os.path.join(out, f"{k * step + j:04d}.png"))
    if args.blend:   # the joins: the frames after each are faded in from it (join_seams.py)
        r = subprocess.run([RTV, os.path.join(HERE, "join_seams.py"), work, "--piece", str(args.piece), "--blend", str(args.blend)],
                           check=True, capture_output=True, text=True)
        for line in r.stdout.splitlines():
            log(work, line)
    video = os.path.join(work, f"{args.name}.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", os.path.join(out, "%04d.png"),
                    "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", video], check=True)
    log(work, f"pass {args.name} finished: {n} frames in {out}, {video}")


if __name__ == "__main__":
    main()
