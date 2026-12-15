# Turn video: the robe with the turban, a slow full turn with stops (task 5, 2026-12-11)

The turning plan's task 5. A new AI video that shows the robe and the turban from all sides, for task 6 (new side and
back robe pictures, twice as dense) and task 8 (a 3D turban from several views). The old video (keys 10-14) turns
fast, once, and its woman has no turban.

Page: `gen/pages/turn_video/` (http://127.0.0.1:8780/turn_video/), made by `tools/turn_video_page.py`.

## What is in it

- Two passes of 493 frames (20.5 s, 24 per second), 832 x 1024, plain grey studio wall:
  - `passes/apart/` - arms a little apart (as in the start picture),
  - `passes/down/` - she first lowers her arms (1 s), then turns with the arms hanging.
- In each pass she turns slowly to HER RIGHT, a quarter turn in 3 s, and stands still for about 2 s facing the camera,
  with her left side, her back and her right side to the camera, then faces the camera again.
- `passes/<pass>/frames/NNNN.png` (from 0000) and `passes/<pass>/<pass>.mp4`.
- `passes/<pass>/control/turn.json`: the PLANNED turn of every frame (as `gen/tools/puppet_views.py`: 0 = facing the
  camera, positive = her left side comes to the front, 180 = the back) and the arms (0 = apart, 1 = down). Exact at
  the stops (pinned pictures). Between the stops the video keeps its own pace: `passes/<pass>/turn_seen.json`
  (`tools/turn_seen.py`) has the turn measured from her shoulders' width. Task 6 must use a measured turn.
- `stills/` and `stills/down/`: the 8 pictures every stop is pinned to.
- Per pass: `pieces/pNN/` (raw, fixed = light-matched, check, done.json, rejected_s<seed>), `check/` (the whole video
  checked again), `joins.json`, `turn_seen.json`, `pass.log`.

## How it is made (all commands)

`T=gen/red_robe/turn_video`. The team's ComfyUI needs the login in a private file (`user:password`, `chmod 600`, not
in the project folder): `export COMFY_AUTH_FILE=<that file>`.

1. **Start picture** (Qwen Image 2.1 edit): the woman and the re-lit robe of keys 11/12 (`gen/red_robe/depth/start_v2_s1.png`)
   with the product photo's turban, on a plain studio wall. Seed 4 of 4 kept the framing and the robe (seed 2 moved
   the camera closer, seed 1 has a grainy wall, seed 3 is a little closer):

       cd gen/tools
       python3 comfy_qwen_edit.py --name turn_start_v1 --image $T/inputs/start_room.png --ref $T/inputs/product_1024.png \
           --ref $T/inputs/turban_photo.png --prompt-file $T/start/prompt_start.txt --out $T/start --seed 1 --seed 2 --seed 3 --seed 4
       cp $T/start/turn_start_v1_s4.png $T/start/start.png

   Turban against the product photo (measured when the start picture was chosen; green / gold / red stone / feather
   all there): green Lab (39,-15,20) against (39,-19,23), gold (55,2,38) against (59,1,41).

2. **Her pose** in the start picture (DWPose, CPU):

       ~/miniconda3/envs/fashn/bin/python $T/tools/detect_pose.py $T/start/start.png $T/start/start_pose.json

3. **A pass** (pose video, pieces, light, checks, joining; can be stopped and started again):

       cd $T
       python3 tools/run_pass.py apart --arms apart --plan "$(cat passes/apart/plan.txt)" \
           --ref inputs/turn_ref_start.png --ref inputs/turn_ref_robe.png --ref inputs/turn_ref_turban.png \
           --still 90=stills/left90.png --still 180=stills/back180.png --still 270=stills/right270.png --still 360=start/start.png
       python3 tools/run_pass.py down --arms down --plan "$(cat passes/down/plan.txt)" --seed 200 \
           --ref inputs/turn_ref_start.png --ref inputs/turn_ref_robe.png --ref inputs/turn_ref_turban.png \
           --still 90=stills/down/left90_down.png --still 180=stills/down/back180_down.png \
           --still 270=stills/down/right270_down.png --still 360=stills/down/front_down.png

   - `tools/turn_pose.py` draws the stick-figure video of the turn from the start picture's pose (the points get a
     depth, are turned about the upright line through her middle, and what is behind the head or the body is left
     out). Plans: `passes/apart/plan.txt` = `stop 1; turn +90 3; stop 2.125; turn +90 3; stop 2.125; turn +90 3;
     stop 2.125; turn +90 3; stop 1.125`; `passes/down/plan.txt` starts with `arms down 1` instead of `stop 1`. The
     stops are long enough that every join of two pieces lies in the middle of a stop.
   - Each piece (124 frames = 5.2 s, consecutive pieces share one frame) gets its own timed prompt lines
     (`tools/turn_words.py`, base text `prompts/base.txt`) and runs `gen/tools/comfy_minimax.py` (MiniMax H3, Fun
     ControlNet with the stick figures, 3 reference pictures: start picture, robe photo, turban photo).
   - **Every stop is pinned** to its picture at its first and its last frame (`--guide FRAME=picture`,
     `--last-frame`): the piece's first stop to the piece's first frame, its last stop to `--still TURN=...`.
   - `tools/light_fix.py`: matches every frame's light to the start picture's wall (MiniMax makes clips 5-12% darker).
   - `tools/clip_check.py`: per frame and per stop: height (turban top to hem), sideways position, change from frame
     to frame while she should stand still, pattern change while turning (optical flow), turban colour, face. A piece
     that fails a limit (`LIMITS` in `run_pass.py`) is made again with the next seed.
   - Turban colour: its change against the pinned frames around it (the ends of the stops, blended by how far the
     turn has got between them), limit 5 (Lab distance 0-100; good pieces 1.0-3.3). Its distance to the start
     picture's turban is only shown: from the side and the back the turban looks different from the front view
     (about 7.7 at the right side).
   - Joining: the video model re-draws the fine pattern and makes her about 3% darker in each piece's first frame
     (the wall stays: light_fix.py), so a join showed as a jump in one frame (change 4.6-5.2 against 0.8 around it;
     she does not move, 0.25 px). `tools/join_seams.py` (run by `run_pass.py`, `--blend 12`) fades the 12 frames
     after each join (still in the stop) in from the join's frame: now at most 1.65 (the usual change while she stands
     still: 1.0-1.35). `passes/<pass>/joins.json`.
   - `--hold N` also pins a piece's first stop every N frames (made for the case below where she slid away in a
     first stop; not needed in the end, the next seed stood still).
   - After a change of the checks, check the finished pieces again (nothing is made):
     `python3 tools/run_pass.py apart --arms apart --plan "$(cat passes/apart/plan.txt)" --recheck` (and the same
     for `down`).

4. **The stills** (what the stops are pinned to). Made from the video model's own frames, so they look like the rest:
   - `stills/left90.png`: frame 88 of a first test without pins (`clips/test1`), feather recoloured.
   - `stills/back180.png`: the last frame of a run without an end pin (`scouts/apart_p01`, the most symmetric back
     frame), feather recoloured.
   - `stills/right270.png`: frame 79 of `scouts/apart_p02` was caught mid-turn with the skirt flaring out (442 px wide
     against 355 px on the left side): the skirt was settled with Qwen edit (`stills/skirt/`, seed 3; seeds 1 and 2
     turned her to the left), then the feather recoloured.
   - Feathers: `tools/plume_colour.py <in> <out>` gives the visible plume the product photo's light cream-gold colour
     (Lab 84,-3,21) and keeps its shape. (A Qwen "feather" edit drew a wide fan seen from the side, which is wrong:
     the fan faces forwards, so from the side it is a thin blade; that version is kept as `stills/left90_widefan.png`.)
   - Arms down: Qwen edit with `stills/prompt_arms_down.txt`, then `tools/paste_changes.py <original> <edit> <out>
     --rows 330-1024` takes only the changed arms from the edit, so the robe pattern is the same as in the "apart"
     stills (front: seed 2, left: seed 1, back: seed 3, right: seed 1).

5. **Checks of the whole video** (the page runs the first two itself):
   - `clip_check.py` on the joined frames -> `passes/<pass>/check/` (every stop, also the ones with a join).
   - `tools/fold_contrast.py` (light and folds of the red cloth, the measure of keys 11/12).
   - `~/miniconda3/envs/fashn/bin/python tools/turn_seen.py passes/<pass>`: her real turn from her shoulders' width
     against the plan -> `passes/<pass>/turn_seen.json` (run it before the page).

6. **The page**: `~/miniconda3/envs/rtv/bin/python $T/tools/turn_video_page.py`

## What was found on the way (tests in `clips/`)

| test | pins | result |
|---|---|---|
| `clips/test1` | first frame only | turned the right way and followed the stick figure, but during the final stop she KEPT TURNING to about 140 deg (change while "still" 7.9 against 2.0 in the first stop; 18 px sideways). From the side the feather turned dark brown. |
| `clips/test2` | first + last frame | she turned about 10-15 deg too far and came back to the pinned picture (change 6.6, 12.5 px). |
| `clips/test3` | first + stop start (97) + last | the stop held: change 2.05, 0 px sideways, height steady to 0.3%; the turn smoother too (pattern change 3.2 against 3.8-4.3). |
| piece 2, first try | the piece's first stop not pinned | from a side view she started turning at once (change 14.7, 34 px): so the first stop is pinned at its end too. |
| arms down, piece 4, seed 230 | all | in its first stop (right side) she slid 14 px sideways and grew 3% before the pinned frame 24 pulled her back (change while "still" 8.4): made again, seed 231 stood still (1.25). |
| arms apart, piece 3, seed 120 | all | failed only the first turban check, 8.07 against 8.0. That check compared every frame with the start picture's front view, and from the right side the turban looks different (the pinned right-side picture itself gives about 7.7). Against the pinned frames around it the turban changed by only 1.04, so the check was changed (see above) and this piece was kept. |

A stick figure looks almost the same from the front and the back, and from the side it is a single line; the video
model then follows its own idea of the motion. Pinning both ends of every stop removes that freedom.

Two more things measured on the finished passes:
- **Joins**: each piece's first frames are re-drawn (finer pattern different, her about 3% darker), so every join was
  a jump in one frame. Fixed by fading in the 12 frames after the join (see step 3).
- **Pace of the turn**: the stops are exact, but between them the video keeps its own pace. From her shoulders'
  width (`tools/turn_seen.py`): arms apart on average 7 degrees from the plan, at most 24 (in the middle of the
  quarter turns 45 deg: -8, 135 deg: +23, 225 deg: -10, 315 deg: +10; + = further than planned); arms down 8 on
  average, at most 44 (135 deg: +44: from the left side she reaches the back early). Part of it is the
  measure (in three-quarter back views DWPose sees the robe's broad shoulders, which pushes the estimate towards the
  back view). So task 6 must measure the turn of each frame, not take it from `turn.json`.
- **The same side in both passes** (middle frame of each stop, on the robe away from the arms): mean change 3.8 /
  2.5 / 3.2 (left side / back / right side), a little more than frame-to-frame noise: each pass re-draws the finest
  grain, the pattern's shapes are the same (`gen/pages/turn_video/same_side.jpg`).
- **Light and folds** (`fold_contrast.py`, the measure of keys 11/12): fold contrast 15.2% in both passes against
  13.6% for the re-made video of keys 11-14 and 12.0% for the old flat one (same frames).
- **Height**: from the side the hem line sits 14-19 px higher (front: row 927, left side 913, right side 908), so
  "turban top to hem" reads 0.97 at the side stops; the turban's top is on the same row from every side (224-228):
  she does not change size.

## Changed shared tools (defaults are as before)

- `gen/tools/comfy_minimax.py`: new options `--last-frame picture` and `--guide FRAME=picture` (more frames pinned
  to pictures, with ComfyUI's MiniMaxH3AddGuide). Old copy: `comfy_minimax_before_turn_video.py`.

## Limits

- The face and the light are the AI's. The light stays where it is in the studio while she turns (key light from the
  front left), so her back is darker than her front (red cloth about 85 against 96 of 255).
- Between the stops she does not turn exactly as planned (see "Pace of the turn").
- A stop is a pinned still picture: in the stops she stands almost frozen (the change from frame to frame is the
  size of camera noise).
- From behind, the turban's plume is the AI's guess (the product photo shows only the front).
- Under the turban at the back of her neck a little dark hair shows.

## Used by task 6: side and back pictures (48 views)

The robe cut from this video every 7.5 degrees, in the looks of keys 11 and 12: `gen/red_robe/turn_views/` (its
README has all commands; page `gen/pages/turn_views/`). Tools added here for it, in `tools/`:

| tool | what |
|---|---|
| `turn_flow.py` | the real turn of every frame (optical flow on her middle) -> `passes/<pass>/turn_measured.json` |
| `pose_frames.py` | DWPose on chosen frames (fashn env) -> `passes/<pass>/poses.json` |
| `turn_views.py` | the cut: frames by measured turn, trunk outline, rows, arms painted out, pass per angle |
| `match_look.py` | brings baked views to a key's colours, light, folds and grain |
| `neighbours.py` | how well neighbouring views match (after optical flow), and outline changes |
| `build_turn_views.sh` | the whole chain (cut, bake, both looks) |
| `turn_views_page.py` | the page |
