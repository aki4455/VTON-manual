# Headdress for the live try-on (key 9: "red robe + turban (AI)")

Key 8's AI teacher (FASHN) dresses only the body, so a hat is not learnt like key 8's garments.
The turban is a stiff 3D model, drawn on the head every frame:

- The 3D shape comes from TRELLIS (microsoft/TRELLIS-image-large, MIT licence), made from the turban in the robe's photo.
- The front uses the photo's own pixels.
- The sides and back use TRELLIS's colours, matched to the photo.
- The feather is a flat picture that always faces the camera.
- Seen from the front, its outline is the photo's (TRELLIS's face opening was higher, its sides hung lower: fixed
  column by column in `hat_views.py`).

Key 9 is key 8 plus the turban. Key 8 itself is unchanged.

## Files

- Data: `gen/out/hat/turban/`
  - `turban_rgba.png`: the cut-out from the photo.
  - `turban_nofeather_rgba.png`, `feather_rgba.png`, `feather.json`: the turban without its feather, and the feather alone.
  - `photo_calib.json`: where the turban sits relative to the eyes in the photo.
  - `trellis/seed5.npz`: the TRELLIS model that was used.
  - `views/hat3d.npz`: what the live server draws.
- Live code: `RTV/live_hat.py`. A master copy is in this folder.
  - Head tracking: an average 3D face is fitted to the face points from the joint detector.
  - The nod is used as seen: a webcam below the eyes sees the head from below, so the turban is drawn from below too.
    (Before Dec 7, 15:49, the nod was measured against the person's usual nod. So with a low webcam the turban looked
    too high: "levitating".)
  - Perspective: a webcam near the face makes the near parts bigger and the far parts smaller. `FOCAL = 1.25`
    (picture heights) in `live_hat.py`; 0 turns it off.
  - Drawing: OpenGL on its own thread. While the robe is being placed, it draws the turban.
- Server: `RTV/live_server.py`.
  - The key is `robe8h`; `HATS = {"robe8h": "turban"}`.
  - The turban was added with `hat_patch.py`.

## Commands (in order)

```bash
H=/home/user/projects/VTON-advanced/gen/tools/hat
D=/home/user/projects/VTON-advanced/gen/out/hat/turban

# 1 cut-out + eye positions from the 4K photo (garments/Fin4KUlugbek ...png), in the rtv env
~/miniconda3/envs/rtv/bin/python $H/photo_calib.py          # -> $D/turban_rgba.png, photo_calib.json
~/miniconda3/envs/rtv/bin/python $H/feather_split.py        # -> $D/turban_nofeather_rgba.png, feather_rgba.png, feather.json

# 2 3D model (env "trellis", made once by install_trellis.sh), several seeds, about 1 min each
~/miniconda3/envs/trellis/bin/python $H/run_trellis.py $D/turban_nofeather_rgba.png $D/trellis 1,2,3,4,5,6

# 3 place it on the head, colour it, write hat3d.npz (+ sheet.jpg to look at)
cd $D && ~/miniconda3/envs/trellis/bin/python $H/hat_views.py trellis/seed5.npz turban_nofeather_rgba.png \
    photo_calib.json views --depth 3.5 --feather feather_rgba.png --feather-json feather.json --nods 0

# 4 look at it: all angles, and on test clips (dump_points.py makes the clips' points first)
~/miniconda3/envs/rtv/bin/python $H/gl_sheet.py $D/views /tmp/sheet.jpg
~/miniconda3/envs/rtv/bin/python $H/dump_points.py $D/dump sweater_webcam,broad_man_talking,woman_big_hair,zumba_longhair,woman_hoodie_behind_head,woman_curly
~/miniconda3/envs/rtv/bin/python $H/track_test.py $D/views $D/track sweater_webcam,woman_hoodie_behind_head
~/miniconda3/envs/rtv/bin/python $H/hat_metrics.py   # old (v1_deployed) against new: hair showing, overhang, band, top

# 5 put it live (backup first; restarts only if nobody has a window open)
bash $H/hat_live.sh --restart
```

`gen/tools/garment_live.sh` also copies `live_hat.py` now. The staging copy (`gen/out/garments/live_next`) has the turban too.

## Measured (Dec 7, 2026; test video, 2 frames in flight)

- Key 8: 19.0 frames per second.
- Key 9: 18.0 frames per second (18.1 after the 15:49 change).
- The turban adds about 1.5 ms to each frame's path. The rest runs on its own thread.

## Dec 7, 15:49: smaller, and sits on the head (the user: "a little bit smaller ... sits on head, not levitating")

Measured on 6 test clips, frontal frames (`hat_metrics.py`; numbers in eye distances):
- Turban beyond the head ("overhang", area): 1.5-2.4 -> 0.8-1.2.
- Its lowest point in the middle (the band): 1.0 above the eyes -> 0.9 (the photo: 0.78).
- Camera below the eyes (2 clips): the turban's top was 0.45 above the head's top; now at the head's top.
- Price: on short-haired men filmed at eye level, some hair now shows above the turban's top corners.
The old version: `gen/out/hat/turban/v1_deployed/` (code, and `views/hat3d.npz`). Undo: copy its `live_hat.py` to
`RTV/live_hat.py` and its `views/hat3d.npz` to `RTV/assets/hats/turban/`, then restart the live server.

## Known limits

- Sides and back come from TRELLIS's guess: a boxy shape, softer detail than the front.
- Hair that sticks out below the turban stays visible.
- The nod comes from an average face: for some people it is off by a few degrees (then the turban leans a little).
- Very small faces (eye distance under 45 px): their usual nod instead of each frame's.
- People with a lot of hair: hair shows around the turban.

## Task 8 (2026-12-12): the turban carved from the turning video (not live: gen/out/hat/turban_v4/hat3d.npz)

Why: TRELLIS made the sides and back from one front photo: boxy, and from behind it even showed the jewel. The turning
video of task 5 shows the woman's turban from every side.

How (all in `gen/out/hat/turban/`):
1. `turban_cut.py <out>`: the turban cut out of the video by colour (green cloth, gold band, red stone; the plume and
   the skin pale, the hair dark) at 8 angles (`video_views/`, for a look).
2. TRELLIS's several-pictures mode (`run_trellis.py a.png,b.png,... out seeds`) was tried on those 8: all four seeds
   came out as broken shells (holes, open backs, loose pieces): not used (`trellis_multi/`, `views_m1..4/`).
3. `turban_hull.py hull/hull15.npz --step 15`: the shape carved from the turban's outline in 24 frames (every 15
   degrees; the camera stands still, she turns in place: axis x 398.8 px): what any frame sees as wall is cut away;
   the face, hair and neck hide the turban behind them, so they do not cut; above the turban's top edge everything
   cuts (the plume too). The surface the frames see as face or hair is dropped; each point's colour comes from the
   frames that see it most squarely (not from frames that see the plume there). Which way she turns: the way that
   makes the frames agree on colours (8.2 against 14.8).
4. `hat_views.py` as for the live turban, with new options: `--known-front 0` (the model's front is known: the outline
   search had picked 50 degrees), `--match 0` (the photo's outline has a dip where its feather was cut out: matching
   dented the top), `--clear-skull 1.03` (what lies inside the average head is pushed out: else holes in the back),
   `--bake-photo 1` (the photo's colours also on corners it sees that face up a little: the stone under the plume),
   `--scale 0.93` (see below), colours matched to the photo (the sides' brightness and contrast).

       cd gen/out/hat/turban
       ~/miniconda3/envs/rtv/bin/python ../../../tools/hat/turban_hull.py hull/hull15.npz --step 15
       ~/miniconda3/envs/trellis/bin/python ../../../tools/hat/hat_views.py hull/hull15.npz turban_nofeather_rgba.png \
           photo_calib.json views_hull_s0.93 --depth 3.5 --feather feather_rgba.png --feather-json feather.json --nods 0 \
           --known-front 0 --colour-match 1 --match-floor 0.6 --even 2 --bake-photo 1 --match 0 --clear-skull 1.03 --scale 0.93
       cp views_hull_s0.93d/hat3d.npz views_hull_s0.93d/hat.json ../turban_v4/

Size: at full size the new turban covered more of the head (hair showing 0.37 -> 0.03 on sweater_webcam) but stood
out about 40% more beyond it (overhang 0.80 -> 1.19). At 93%: hair showing lower than the live turban's on all 6
frontal clips, overhang the same or lower on 5 (+3% on zumba_longhair), the band's lowest point 0.78 eye distances
above the eyes (the photo's own: 0.78; live 0.93).

Results (turning test, key 14 with each turban, gen/out/hat/turban_test3; page gen/pages/turban_v4/):

| turn | off the head (%) live / new | size jumps (%) | shakes (%) | height against facing (%) |
|---|---|---|---|---|
| facing | 9.5 / 10.3 | 0.49 / 0.43 | 0.36 / 0.36 | 9.8 / 8.6 |
| side | 21.9 / 22.8 | 2.36 / 1.96 | 0.90 / 1.09 | 14.0 / 11.8 |
| back | 43.2 / 16.9 | 3.83 / 0.92 | 1.55 / 1.15 | 26.7 / 36.2 |

From behind the old turban showed only its two side pieces (its back was hidden inside the head), so its middle was
far off the head's; the new one's round back sits on it. "Height/size against facing" rise from behind for the new one
because a round turban is wider there and covers the back of the head lower. Drawing time 0.36 ms (live 0.34).

Limits: the sides and back come from a video where the turban is about 110 px wide: softer than the photo's front;
the seam where the photo's colours end (about 60-90 degrees) shows a little. Placement (the turban beside the head,
at the frame's edge from behind, floating when the head tilts back) is task 9's.

## Task 9 (2026-12-12): a steadier placement when the face comes and goes (not live)

Switched on per headdress folder by `options.json` = `{"steady": true}` (gen/out/hat/turban_v4 has it); a folder without
it (the live turban) is placed exactly as before. Code: gen/out/turn9/code/live_hat.py (diff: gen/out/turn9/live_hat.diff),
`HeadPose._steady`.

What it does: the other anchors give a place and size in every frame: the parser's head-and-hair mask above the
shoulders (its top: the eyes lie 1.6 eye distances below it, as learnt while facing; its middle: the skull's, 1.4 eye
distances behind the eyes; its width: 2.1 eye distances, as learnt), else the ears, else the shoulders. While the face
is seen, how far its place, size and turn are from theirs is learnt; when the face is lost that difference is carried
on (fading in 1.5 s) and the size changes by at most 4% a frame; when the face comes back the placement goes over to it
in 0.3 s. With nothing to go by, the last placement stays for half a second. A person never seen facing (close views
from behind): the size from the head mask (the body's length made the turban far too big there). A big face's nod may
go to 45 degrees from the usual one (was 25/30: a head tilted far back left the turban above the forehead).

Offline replay of the placement without drawing (joints and masks dumped once):

    ~/miniconda3/envs/rtv/bin/python gen/tools/hat/dump_points.py $PWD/gen/out/hat/turn_dump <names> $PWD/data/test_people/turns.json
    ~/miniconda3/envs/rtv/bin/python gen/tools/hat/pose_replay.py gen/out/hat/turn_dump gen/out/hat/turban_test3/results.json \
        --code gen/out/turn9/code --steady 1

Results (turning test gen/out/hat/turban_test7 against key 14 in turban_test3; page gen/pages/turban_v4/, "Task 9"):
turban shakes all 0.86 -> 0.56 (back 1.55 -> 0.58; side 0.90 -> 1.19, the round turban's sharper outline), size jumps
1.94 -> 0.66, off the head 23.4 -> 11.5 (back 43.2 -> 8.5), missing half-turned / side 7.2 / 12.6 -> 0 / 0 %, height
against facing: facing 9.8 -> 7.6, side 14.0 -> 8.6. On the frames where both drew a turban, within 2 frames of the face
being found or lost: shakes 3.44 -> 1.54, size jumps 2.23 -> 1.17; elsewhere 0.78 -> 0.44 and 1.93 -> 0.63.
Limit: at the very start of the fast spin (dancer_spin_fast 0.4 s) it draws a turban for two frames where key 14 drew
none, far off (shake 85-98 there).

2026-12-14, live as keys 15/16's turban (RTV/assets/hats/turban_v4): seen live from below and behind its rim's underside
was ragged BLACK (the test sheets at nod 20 showed it too: taken for shade). Three causes, fixed: turban_hull.py gave no
colour to points no frame sees squarely (now their nearest seen points' colour, 0.7 as light); the colour matching
mapped the darkest tenth to the photo's black shadows (now --match-floor 0.6: never darker than 60% of the model's own
lightness); the sides' evening shifted lightness by a fixed amount, taking the bright side's dark corners below 0 (now
--even 2: scaled). Corners darker than 0.05: 10.9% -> 1.4% (the carved model's own: 0.06%). The shape is the same.

