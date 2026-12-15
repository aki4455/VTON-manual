# Key 10: "red robe + turban (AI, 3D)"

The manager's feedback on key 9 (Dec 7, 2026):
1. From the side, when the person turns, the garment "gets destructed".
2. The garment looks flat. They want depth, like RTV's built-in garments.

Key 10 is key 9 (key 8's robe + the turban) with the fixes below. Key 8 and key 9 are not changed. With the options
off, the code gives the same pixels as before (checked on test frames).

## What was wrong (found on test clips, Dec 7)

Test: a close crop of the turning dancer (`turning_dancer`, box 270,40,540,960), key 8 step by step
(`depth_debug.py`).

1. **Raised arms, seen from the side: the sleeves vanished.**
   - Key 7's layers had sleeves on the raised arms.
   - The network (key 8) left them out. It learnt from photos where raised arms are rare.
   - Then the real arms were hidden, and a blurred guess of the background showed: the "broken" look.
2. **Turned to the side: the robe was cut off at the hips, and it blinked.**
   - The rule for "a person standing behind a table" fired by mistake.
   - Seen from the side, the joint detector guesses the legs on the wall beside the person. The rule took that for a
     table edge.
3. **Bare arms that the robe does not reach were hidden** and painted with the guessed background.
4. **Flat:** key 8 bends flat pictures (the photo and the AI video's views). Their light never changes when the person
   turns. The AI teacher (FASHN) also draws the robe quite flat. RTV's own garments learnt real light and folds from real
   videos.

## What key 10 does

- **Sleeves stay on the arms** (`live_shade.arm_zone`, `live_ai.Robe._depth`).
  - Near the person's arm lines (shoulder–elbow–wrist), on the person, key 7's sleeve is kept where the network left it
    out.
- **No "behind a table" guess while the person is turned** more than 40° (`live_puppet.cut_at_desk`, `side_fixes`).
- **Bare arms more than 0.06 torso lengths from the robe stay visible** (`live_puppet.RobePlacer.bare_arms`).
- **3D light** (`live_shade.Shader`).
  - The trunk and the sleeves are seen as rounded shapes. Their sides turn darker.
  - The light comes from the camera's side and a little from above, as a webcam user is mostly lit.
  - The sleeves cast a soft shadow on the trunk.
  - Only the brightness changes. The pattern stays sharp.
- All of it runs on the GPU inside key 8's CUDA graph.

## Measured (Dec 7, 2026)

- **26 test clips** (`k10_clips.py`, 100 frames each, key 8 → key 10):
  - Blurred background where the robe does not cover (share of the person): 2.21% → 2.03%.
  - Worst tenth of the frames: 3.14% → 2.89%.
  - Own clothes still seen: 2.75% → 2.69%.
  - Steadiness (robe area change within 0.2 s): 2.79% → 2.77%.
  - No clip got clearly worse. One clip (`woman_hoodie_behind_head`) is a little less steady (1.39% → 1.66%).
    The robe is at most 4% larger (sleeves kept).
- **Speed** (test server, 2 frames in flight; key 9 → key 10):
  - Dancer: 20.8 → 20.4 frames per second.
  - Line-dance man: 21.6 → 21.1 frames per second.
  - Webcam man: 17.5 → 17.3 frames per second.
  - About 2–3 ms more per frame.

## Files

- `live_shade.py`: the new GPU steps (light, arm zone). Copied to `RTV/`.
- `depth_code_patch.py <folder>`: adds the options to `live_ai.py` and `live_puppet.py`. A second run changes nothing.
- `depth_patch.py <live_server.py>`: adds `robe10` (needs `robe8h` there).
- `depth_live.sh [--restart]`: backup, patch, copy to `RTV/` and to the staging copy (`gen/out/garments/live_next`).
  It restarts only if nobody has a window open.
- Tests:
  - `depth_debug.py`: one clip in-process, with the insides of chosen frames.
  - `k10_clips.py`: key 8 against key 10 on all 26 clips.
  - `light_tune.py`: light settings on recorded frames.
  - `turn_client.py`: speed and pictures through a (test) server.

```bash
D=/home/user/projects/VTON-advanced/gen/tools/depth
cd /home/user/projects/VTON-advanced/RTV
~/miniconda3/envs/rtv/bin/python $D/k10_clips.py /tmp/k10 --max 100      # key 8 vs key 10, 26 clips (~15 min)
DEPTH=1 GRAPH=1 BOX=270,40,540,960 ~/miniconda3/envs/rtv/bin/python $D/depth_debug.py turning_dancer /tmp/dbg 156,160,188
bash $D/depth_live.sh             # files only: key 10 appears at the next start
bash $D/depth_live.sh --restart   # and restart, if nobody has a window open
```

**Undo:** copy `live_ai.py`, `live_puppet.py` and `live_server.py` back from the `deployed_before_<date_time>` folder
that the deploy printed, then restart the live server. `live_shade.py` can stay; it is only used by key 10.

## Limits (what key 10 does not solve)

- It is still flat pictures, bent in 2D. Folds do not move. The sides and the back are softer than the front.
- The light makes the robe rounder, but it does not add folds.
- Very fast turns and arms crossing in front of the body are still its weak points.
- Next step for both complaints: a real 3D robe that moves with the body model (like the turban). Key 8's network would
  still decide the size and outline. Not started; the user decides.
