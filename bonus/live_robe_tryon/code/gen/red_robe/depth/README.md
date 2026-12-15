# Keys 11 and 12: the red robe with depth (2026-12-09)

Feedback: next to RTV's built-in garments (coat, han) the robe looks flat.

- **Key 11** (`robe11`, "red robe + turban (AI, 3D, folds)") = key 10 with pictures that have depth.
- **Key 12** (`robe12`, "red robe + turban (AI, 3D, folds, deep red)") = key 11 with a deeper red velvet.
- Keys 1-10 are not changed. The network (key 8's, `RTV/assets/ai_robe`) is the same: nothing was trained.

Page with pictures and videos: `gen/pages/key11_depth/` (http://127.0.0.1:8780/key11_depth/).

## Why the robe was flat

1. The old AI video was flat: its prompt asked for "even soft lighting", and its starting picture (made by the
   try-on model FASHN) was flat too.
2. The video gives only the robe's sides and back. The front is the product photo.
3. Our own tools evened the light: `puppet_views.py` set every side/back picture to the photo's red and made its
   folds weaker; `puppet_views_bake.py` replaced the video's light by the photo's gentle shading.
4. One bright red everywhere, so the folds that the photo has were hard to see.
5. Key 10 (3D light) was never on the live page: the live server was not restarted after December 7.

## How the pictures were made (all commands)

`D=/home/user/projects/VTON-advanced/gen/red_robe/depth`. The team's ComfyUI needs the login in a private file
(`user:password`, `chmod 600`, not in the project folder): `export COMFY_AUTH_FILE=<that file>`.

1. **Starting pictures with real light** (Qwen Image 2.1 edit on the team's ComfyUI, under a minute per picture):

       cd gen/tools
       python3 comfy_qwen_edit.py --name relight_v2 --image ../red_robe/minimax/first_frame_12.5s_832x1024.png \
           --ref ../red_robe/minimax/garment_robe_only.png --prompt-file $D/relight/prompt_v2.txt --out $D/relight --seed 1 --seed 2
       python3 comfy_qwen_edit.py --name relight1407_v2 --image $D/old_1407.png \
           --ref ../red_robe/minimax/garment_robe_only.png --prompt-file $D/relight/prompt_v2.txt --out $D/relight --seed 1 --seed 2

   Chosen: `relight/relight_v2_s1.png` (copied to `start_v2_s1.png`) and `relight/relight1407_v2_s1.png`. Seed 2 moved
   the camera closer both times: not used. Look at every result before using it.

2. **Outline videos** of the old video's frames (so the new clips keep the old shapes and moves):

       ~/miniconda3/envs/rtv/bin/python $D/tools/make_control.py 300 f00
       ~/miniconda3/envs/rtv/bin/python $D/tools/make_control.py 423 f01
       ~/miniconda3/envs/rtv/bin/python $D/tools/make_control.py 1407 f09

3. **Three clips with MiniMax H3** (124 frames each; only these parts of the routine are used by the live robe: the
   turn from front to back, frames 300-546, and the back with the arms down, frames 1407-1530):

       cd gen/tools
       python3 comfy_minimax.py --name depth_test1_canny_e05 --pose $D/control_f00_canny.mp4 --ref $D/start_v2_s1.png \
           --ref ../red_robe/minimax/garment_robe_only.png --first-frame $D/start_v2_s1.png --prompt-file $D/prompt_depth_test.txt \
           --out $D/test1_canny_e05 --width 832 --height 1024 --length 124 --steps 20 --seed 42 --ref-size max --end-percent 0.5
       python3 comfy_minimax.py --name depth_f01 --pose $D/control_f01_canny.mp4 --ref $D/start_v2_s1.png \
           --ref ../red_robe/minimax/garment_robe_only.png --first-frame $D/test1_canny_e05/0124.png --prompt-file $D/prompt_f01.txt \
           --out $D/f01 --width 832 --height 1024 --length 124 --steps 20 --seed 43 --ref-size max --end-percent 0.5
       python3 comfy_minimax.py --name depth_f09 --pose $D/control_f09_canny.mp4 --ref $D/start_v2_s1.png \
           --ref ../red_robe/minimax/garment_robe_only.png --first-frame $D/relight/relight1407_v2_s1.png --prompt-file $D/prompt_f09.txt \
           --out $D/f09 --width 832 --height 1024 --length 124 --steps 20 --seed 51 --ref-size max --end-percent 0.5

   `--end-percent 0.5` is the important option: the outlines are followed only in the first half of the steps, the
   second half adds its own folds and light. With 1.0 every step is tied to the old flat robe's outlines (fewer new
   folds); with 0.3 the shapes drift (the robe gets 7% wider); a pose video (skeleton) instead of outlines gives
   another body shape, and the cutting tool fails. The prompts ask for velvet with deep folds and a key light, and
   forbid "flat even colour on the robe".

   Check that a clip stayed in place against the old video:

       ~/miniconda3/envs/rtv/bin/python $D/tools/align_check.py $D/f01 423
       ~/miniconda3/envs/rtv/bin/python $D/tools/compare_clip.py $D/f01 423 $D/f01_vs_old.jpg

   | clip | robe overlap with the old video | sideways shift | width |
   |---|---|---|---|
   | f00 with end 1.0 (`test1_canny`) | 0.81 | 2.2 px | x1.02 |
   | f00 with end 0.5 (`test1_canny_e05`, used) | 0.87 | 3.3 px | x1.03 |
   | f00 with end 0.3 (`test1_canny_e03`) | 0.84 | 5.9 px | x1.07 |
   | f01 (end 0.5) | 0.85 | 2.3 px | x1.02 |
   | f09 (end 0.5) | 0.86 | 4.5 px | x1.04 |

4. **Side and back pictures** cut from the new clips, keeping the video's own light:

       cd $D/tools && NAME=g2 GAIN=1.25,1.8,1.0,1.1,20 KEEP="1" bash build_views.sh

   It links the clips' frames by routine number (`frames_new/`), runs `gen/tools/puppet_views.py --frames ... --gain ...`
   (-> `views_g2/`) and `gen/tools/puppet_views_bake.py --views ... --out ... --keep-light 1` (-> `puppet_g2_kl1/`).

5. **Deeper folds** on all pictures (the pictures' own folds, made stronger; gold, belt and trims are not touched):

       ~/miniconda3/envs/rtv/bin/python $D/tools/front_folds.py $D/puppet_g2_kl1 $D/puppet_v2 --boost 2.0 --sleeve-boost 1.6 --views-boost 2.0 --ridge 0.2
       ~/miniconda3/envs/rtv/bin/python $D/tools/front_folds.py $D/puppet_g2_kl1 $D/puppet_v2_sheen --boost 2.0 --sleeve-boost 1.6 --views-boost 2.0 --ridge 0.45

   `puppet_v2/` = key 11. `--ridge` is how much brighter a fold's top may get. With the photo's bright red, 0.45 looked
   like shiny satin in bright rooms, so key 11 has 0.2 (the depth comes from darker shadows). `puppet_v2_sheen/` (0.45)
   is only the base of key 12: on the deeper red the stronger sheen looks like velvet.

6. **Deeper red**:

       ~/miniconda3/envs/rtv/bin/python $D/tools/make_palette.py $D/puppet_v2_sheen $D/puppet_v2_deep --light 0.8 --contrast 1.15 --colour 0.9

   `puppet_v2_deep/` = key 12.

7. **Tests** (in-process, the live server's steps):

       cd $D
       ~/miniconda3/envs/rtv/bin/python tools/views_compare.py $D/cmp_final $D/puppet_v2 $D/puppet_v2_deep --names "key 11,key 12" \
           --only woman_dress_desert,woman_dress_workshop,turning_dancer,lamp_man_turn --max 130
       ~/miniconda3/envs/rtv/bin/python tools/flatness.py $D/cmp_final --names "camera,key 10,key 11,key 12"
       ~/miniconda3/envs/rtv/bin/python tools/bench_views.py $D/bench26_v3 $D/puppet_v2 --max 100
       ~/miniconda3/envs/rtv/bin/python tools/bench_views.py $D/bench26_v2 $D/puppet_v2_sheen $D/puppet_v2_deep --max 100
       ~/miniconda3/envs/rtv/bin/python tools/page_pictures.py && ~/miniconda3/envs/rtv/bin/python tools/page_fill.py   # the page

8. **Live**:

       gen/red_robe/depth/tools/video2_live.sh                   # files only; the keys appear at the server's next start
       gen/red_robe/depth/tools/video2_live.sh --restart         # also restarts the live server, only if nobody has a window open
       gen/red_robe/depth/tools/video2_live.sh --restart-anyway  # restarts also with a window open (only when its owner agreed)

   It copies the pictures to `RTV/assets/puppets/red_robe_video2` and `red_robe_video2_deep`, adds the two menu lines
   to `RTV/live_server.py` (`video2_patch.py`; also in the staging copy `gen/out/garments/live_next`), and the menu
   pictures to `RTV/live_web/thumbs`. A backup goes to `gen/out/garments/deployed_before_<date_time>`.

## Results

| | key 10 | key 11 | key 12 |
|---|---|---|---|
| Fold contrast of the red cloth, 4 clips (`flatness.py`; higher = less flat) | 10.5% | 15.6% | 15.9% |
| Bright against dark parts of the cloth (ratio) | 2.51 | 2.88 | 2.77 |
| 26 clips: blurred wall where the robe does not cover | 2.03% | 2.01% | 1.99% |
| 26 clips: the same, worst tenth of the frames | 2.89% | 2.86% | 2.89% |
| 26 clips: own clothes still seen | 2.69% | 2.67% | 2.75% |
| 26 clips: robe size change within 0.2 s | 2.77% | 2.77% | 2.70% |
| Speed, test server, frames per second (dancer / line-dance man / desert / webcam man) | 21.8 / 21.8 / 21.0 / 17.7 | 21.7 / 21.3 / 20.8 / 17.7 | 21.9 / 21.4 / 20.8 / 17.7 |

The fit and the speed are as before: only the pictures changed. (In one run with another job on the graphics card, the
built-in garment "han" gave 8.8 frames per second, keys 10-12 gave 18 to 19.)

## Training (keys 13 and 14): the networks trained on the new looks, the way of key 8

Keys 11 and 12 use key 8's network. It learnt from the AI teacher's pictures of the OLD look, so it has never seen the
deeper folds or the deeper red. Keys 13 and 14 are keys 11 and 12 with their own networks, trained with key 8's own
scripts (`gen/tools/ai_teacher.py`, `ai_prep.py`, `key8_train.py`, `key8_eval.py`, `live_ai.py build`). Only the
garment's pictures are other ones.

| | pictures (cut-outs) | garment spec | network |
|---|---|---|---|
| key 13 | key 11's (`RTV/assets/puppets/red_robe_video2`) | `gen/garments/red_robe_video2/garment.json` | `RTV/assets/ai_robe_video2` |
| key 14 | key 12's (`RTV/assets/puppets/red_robe_video2_deep`) | `gen/garments/red_robe_video2_deep/garment.json` | `RTV/assets/ai_robe_video2_deep` |

1. **The teacher's two garment pictures per look** (front: the product photo with the same deeper folds, and the same
   deeper red for key 14; back: the new video's frame 398 brought to the look of the key's own back view):

       ~/miniconda3/envs/rtv/bin/python $D/tools/teacher_pictures.py $D/puppet_v2 $D/teacher/folds --ridge 0.2
       ~/miniconda3/envs/rtv/bin/python $D/tools/teacher_pictures.py $D/puppet_v2_sheen $D/teacher/deep --ridge 0.45 --deep

   Look at `teacher/<look>/check.jpg` (old front | new front | old back | the video's frame | new back | the key's view).

2. **A short test of the teacher** before the long run (12 people, the same seed as the real run):

       cd gen/tools && ~/miniconda3/envs/fashn/bin/python -u $D/tools/teacher_test.py $D/teacher/test \
           --look folds=$D/teacher/folds/front.png,$D/teacher/folds/back.png \
           --look deep=$D/teacher/deep/front.png,$D/teacher/deep/back.png --front 10 --side 2 --back 0

   Result (`teacher/test/numbers.json`, sheets `sheet_*.jpg`): the teacher keeps the new looks. Fold contrast of the
   red cloth in its pictures: key 8's 11.1%, "folds" 15.0%, "deep" 14.9%; colourfulness 59.9 / 62.6 / 50.6.

3. **The garment specs** `gen/garments/red_robe_video2/garment.json` and `red_robe_video2_deep/garment.json`: the two
   pictures, the cut-out folder, and three switches so that the training is key 8's: `"colour_check": "red"` (key 8's
   check of the teacher's pictures), `"prints": false` (key 8's losses), `"side_fixes": true` (the cut-out drawn as
   keys 10-12 draw it for people turned to the side).

4. **The whole run** (teacher, training data, network, numbers, engine), both looks one after the other, about 14 hours;
   it pauses while somebody uses the live try-on, and can be started again after a stop:

       tmux new-session -d -s v2-train "bash $D/tools/train_v2_night.sh 6"     # both looks, 6 h of training each
       bash $D/tools/train_v2.sh red_robe_video2_deep 6                         # or one look

   The single steps inside `train_v2.sh <garment>` (key 8's commands):

       cd gen && ~/miniconda3/envs/fashn/bin/python -u tools/ai_teacher.py --garment <garment>
       cd RTV && ~/miniconda3/envs/rtv/bin/python -u ../gen/tools/ai_prep.py --garment <garment> --watch 60
       cd gen && ~/miniconda3/envs/rtv/bin/python -u tools/key8_train.py g_<garment> --garment <garment> \
           --from ../RTV/assets/ai_robe/net.pt --hours 6 --pairs 1
       cd gen && ~/miniconda3/envs/rtv/bin/python tools/key8_eval.py out/key8/g_<garment>/final.pt 200 <garment>
       cd gen/out/garments/live_next && ~/miniconda3/envs/rtv/bin/python -u live_ai.py build <final.pt> gen/garments/<garment>/ai

   Logs: `gen/out/garments/train_v2_night.log`, `gen/out/garments/<garment>/` (make.log, teacher.log, prep.log) and
   `gen/out/key8/g_<garment>/` (log.txt, val_*.jpg, eval.txt, eval_key8.txt, build.txt, ready.txt).
   Use `live_next`'s `live_ai.py` for the engine: RTV's own `live_ai.py build` always writes key 8's files.

5. **Old network against new network** on the 26 test clips (the live server's steps):

       ~/miniconda3/envs/rtv/bin/python $D/tools/net_compare.py $D/trained/cmp26 \
           --key "key 11=$R/red_robe_video2" --key "key 13=$R/red_robe_video2@$G/red_robe_video2/ai" \
           --key "key 12=$R/red_robe_video2_deep" --key "key 14=$R/red_robe_video2_deep@$G/red_robe_video2_deep/ai" \
           --video woman_dress_desert,woman_dress_workshop,turning_dancer,lamp_man_turn

   (`R=RTV/assets/puppets`, `G=gen/garments`; a network can also be a checkpoint file such as `final.pt`.)

6. **Live**:

       gen/red_robe/depth/tools/trained_live.sh              # files only; the keys appear at the server's next start
       gen/red_robe/depth/tools/trained_live.sh --restart    # also restarts the live server, only if nobody has a window open

   Menu pictures: `tools/trained_thumbs.py`. Undo: copy `live_server.py` back from the newest
   `gen/out/garments/deployed_before_<date_time>`, delete `RTV/assets/ai_robe_video2*`, restart.

### Training results (2026-12-10)

The run: key 12's look first (teacher 17:46-01:13 with a stop for the machine's restart at 18:05, training 18:59-01:00,
37,819 steps, 2,025 training pictures), then key 11's (teacher 01:13-08:3x, training 02:16-08:16, 37,806 steps). Both
started from key 8's network. The side and back views come last in the teacher's order: the trainings saw about 40%
of them. Engines: 2.9 and 3.0 ms per frame (key 8's: 3.0). Outline against the teacher's (`eval.txt`, ~108 people
left out): new 0.889 / 0.892, key 8's network 0.887 / 0.890: the same.

26 test clips (`trained/cmp26_deep`, `trained/cmp26_folds`; both networks through PyTorch fp16, the live steps):

| | key 12 | key 14 (trained) | key 11 | key 13 (trained) |
|---|---|---|---|---|
| Fold contrast of the red cloth (%) | 13.18 | 12.23 (-7%) | 13.24 | 13.40 (+1%) |
| Brightness L* / colourfulness of the red cloth | 21.6 / 41.0 | 20.4 / 39.2 | 21.2 / 48.1 | 22.7 / 50.1 |
| Blurred wall where the robe does not cover (%) | 1.99 | 1.95 | 2.01 | 2.02 |
| The same at the sides, turned people (%) | 3.42 | 3.01 (-12%) | 3.52 | 2.91 (-17%) |
| Own clothes still seen (%) | 2.75 | 2.69 | 2.67 | 2.65 |
| Robe size change within 0.2 s (%) | 2.70 | 2.79 | 2.77 | 2.84 |

Live (test viewer, close-up clip, 4 frames on the way): key 13 22.5 frames/s, key 14 23.2. Live since 2026-12-10 10:09.

So the training changes the look only a little: key 14 a bit darker and flatter than key 12, key 13 a bit brighter
than key 11; fewer gaps at the sides for both.

**Why the AI keys look flatter than their pictures** (`trained/test_gain_*`, 10 clips; a test switch in
`net_compare.py`, not in the live code): the network's light map (`gain`, 1/8 of the frame's size) partly cancels the
cut-out's own folds. Keeping only its broad changes (`GAIN=blur:24`: Gaussian, 24 px at 1024 x 576) or one value per
colour (`GAIN=flat`) gives about 30% more fold contrast with the same fit:

| 10 clips | key 12 | key 12, broad light | key 14 | key 14, broad light |
|---|---|---|---|---|
| Fold contrast (%) | 14.5 | 18.8 | 13.0 | 17.9 |
| Brightness L* / colourfulness | 22.2 / 41.4 | 24.0 / 43.9 | 20.4 / 39.4 | 22.4 / 41.9 |
| Blurred wall / own clothes seen (%) | 2.23 / 3.37 | 2.23 / 3.38 | 2.31 / 3.34 | 2.31 / 3.34 |

Pictures: `gen/pages/trained/broad_light.jpg` (http://127.0.0.1:8780/trained/broad_light.jpg; `tools/broad_sheet.py`).

## Turning test (2026-12-10)

Why: the user: "if user rotates, it is struggling to keep garment on him qualified, some tweaks visible" (also the
turban). Task 1 of the turning plan: numbers per turn angle, to compare every later improvement with.

`tools/turn_test.py` builds live keys the way `live_server.py` does (pictures, network engine, 3D light, turban) and runs
them on 10 clips of people who turn: `data/test_people/turns.json` (turning_dancer and lamp_man_turn from the 26 test
clips, 8 Mixkit clips in `data/test_people/turns/`; tests only, never training). Every frame goes into a group by the
body's turn: facing (under 30°), half-turned (30-60°), side (60-120°), back (120° and more). What each number means:
the tool's top comment and the page.

    cd gen/red_robe/depth/tools
    ~/miniconda3/envs/rtv/bin/python turn_test.py ../../../pages/turn_test --key "key 13=robe13" --key "key 14=robe14"
    # a version not in the live server: --key "name=<puppet folder>@<network folder>+hat:<hat folder>"

About 13 minutes for 10 clips and 2 keys. Page: `gen/pages/turn_test/` (http://127.0.0.1:8780/turn_test/): the table,
per clip a video (camera | key 13 | key 14) and links to its worst moments. A second run gave all 482 numbers the same
at the page's 2 decimals (largest difference 0.0012: the GPU rounds a few pixels differently from run to run).

Starting point, key 14 as live on 2026-12-10 (key 13 is within a few % of it; the turban is the same in both):

| key 14 | facing | half-turned | side | back |
|---|---|---|---|---|
| frames | 889 | 222 | 266 | 744 |
| body not covered (%) | 2.21 | 4.00 | 4.75 | 2.66 |
| own clothes seen (%) | 5.29 | 5.72 | 5.46 | 2.48 |
| robe edge shakes (% of the torso) | 0.61 | 1.23 | 0.86 | 0.71 |
| pattern jumps (0-255) | 3.93 | 5.52 | 5.83 | 2.70 |
| pattern doubled (0-255) | 0.47 | 1.68 | 1.86 | 2.08 |
| turban shakes (% of the head's width) | 0.36 | 0.55 | 0.90 | 1.55 |
| turban size jumps (%) | 0.49 | 0.99 | 2.36 | 3.83 |
| turban size wrong (%) | 8.84 | 12.65 | 15.99 | 26.46 |
| turban height wrong (%) | 9.83 | 13.71 | 14.14 | 26.38 |
| turban off the head (%) | 9.54 | 14.57 | 21.90 | 43.15 |
| turban missing (%) | 0 | 7.21 | 12.55 | 1.08 |

Robe missing (a person in view, no robe): 3.15% of all frames, nearly all in dancer_spin_fast (46%: a fast spin, the
body hidden by flying hair and blur).

What the worst moments show: from the side the sleeve turns into a large metallic blob and the pattern smears
(woman_dress_back 1.9-2.2 s); the turban floats beside the head when the head tilts back (man_suit_side 8.0 s), lands
at the frame's edge from behind (woman_beach_back 3.6 s), is far too big and too low from behind in a close view
(man_back_to_front 0.4 s: with no face its size comes from the body's length), and is missing from the side when no
face is seen (woman_dress_back).

## Teacher on the turned people (2026-12-10)

Task 3 of the turning plan. The AI teacher (`gen/tools/ai_teacher.py`) dressed the 907 new turned people of task 2
(`data/train_people/crops_video.jsonl`, see `data/train_people/video/README.md`) in both robe looks: people seen from
behind with the robe's back picture, the others with its front picture. `ai_prep.py` then made their training files,
the way of key 8 (remaking 4 old people gave the same files, up to the GPU's rounding of a few values by 1/255).

    bash gen/red_robe/depth/tools/teacher_video.sh   # deep red, then red; about 3 h; log gen/out/garments/teacher_video.log
    cd gen && ~/miniconda3/envs/rtv/bin/python red_robe/depth/tools/teacher_video_check.py --sheets   # counts and sheets

Every step runs under `gen/tools/pause_while_seen.sh` (it pauses while somebody is in front of a live try-on camera).
The run on 2026-12-10: deep red 18:54-20:29 (6.3 s a picture), red 20:29-21:53 (5.5 s), each look's `ai_prep.py` 4-7 minutes
(0.47 s a picture or less).

The teacher dressed all 907 people in both looks. `ai_prep.py` could not use 1 (mx44019_00006: the head is cut off by
the picture's top edge, no body found). Pictures that pass the training's own checks (`key8_train.py`: overlap with
the cut-out robe, joints moved, background changed, red share, robe size), with the old training people beside them
(their turn as their training file measures it):

| | half-turned (30-59°) | side (60-119°) | back (120-180°) | all |
|---|---|---|---|---|
| new people | 322 | 307 | 278 | 907 |
| deep red (key 14): good | 271 (84%) | 234 (76%) | 259 (93%) | 764 |
| red (key 13): good | 275 (85%) | 227 (74%) | 262 (94%) | 764 |
| old people, deep red: good | 319 of 408 (78%) | 111 of 166 (67%) | 135 of 153 (88%) | |
| old people, red: good | 318 of 408 (78%) | 110 of 166 (66%) | 134 of 153 (88%) | |

Kept for tests (`key8_train.held_out`; since task 4 whole clips, 9 of the 264): 32 (deep red) and 34 (red). So the good pictures of people
from the side about triple (deep red 111 to 345), from behind nearly triple (135 to 394), half-turned 319 to 590.
Reasons for dropping (one picture can fail several checks), deep red: overlap 73, joints 51, colour 18, background 12,
size 5; red: overlap 82, joints 53, colour 11, background 12, size 4.

What 24 random pictures per look and turn show (`gen/pages/teacher_video/`, http://127.0.0.1:8780/teacher_video/):
people seen from behind get the robe's back (the shoulder pattern, belt and hem), from the side the right length and
sleeves, and the colour is that of the old teacher pictures. The checks drop the failures seen there: a robe turned
purple or grey in black-and-white or coloured light (colour), a white background put behind a blurred dancer
(background), close views of hair or a back (overlap). They also drop some good pictures (joints, background).

Limits: when the legs are wide apart the teacher sometimes draws the robe's lower part like wide trousers (a few in
100 of the half-turned new people; the old people have it too). The checks do not catch it; left in, as in key 8.
Things held in front of the body (a basket, a backpack) are sometimes taken away, sometimes kept as a blob.

The live try-on during the run: the only page open (until 20:01) showed an empty room, and the server's time per frame
stayed 6 ms, as before the run. Nobody stood in view, so nothing was paused. The pause itself was checked on a dummy
job with a made-up live log: paused 2 s after a person came into view, went on 60 s after they left.

## Training with the turned people (task 4, 2026-12-10/11)

Keys 13 and 14's networks trained on from the live ones, with the turned people of tasks 2-3 shown more often
(`key8_train.py --turns 1,1.5,2.5,2`: the steps show facing people 40%, half-turned 20%, side 21%, back 19%; without
it 56/19/11/13). Everything else as for key 8 (`--pairs 1`, the same losses). Nothing went live.

    tmux new-session -d -s turns-train "bash gen/red_robe/depth/tools/train_turns.sh"   # about 3 h for both looks
    cd gen && ~/miniconda3/envs/rtv/bin/python red_robe/depth/tools/turns_page.py        # http://127.0.0.1:8780/turns_train/

`train_turns.sh`, per look: 12000 steps (about 50 min) with every 2000th step kept (`--keep 2000`), numbers per turn
for the live network and each kept step on the held-out people (`turn_eval.py`), the step picked by
`pick_step.py` (the best on the turned people without the facing ones worse by more than 0.002; when no step is
0.003 above the live network there, the last step), the engine (`gen/garments/<look>/ai_turns`); then the turning
test and the 26 clips with all four keys. The new networks: `gen/out/key8/s_<look>/final.pt`.

**Why not 6 h, as keys 13 and 14 had.** The first run (deep red, 6 h = 89,633 steps, `gen/out/key8/
t_red_robe_video2_deep`) learned its training pictures by heart: the training alpha loss halved (0.161 -> 0.083)
while the test pictures' rose (0.191 -> 0.201), and on the held-out people it ended where the live network is
(turned 0.853 both). On the turning test it covered the turned people a little better (-7% body not covered) but its
pattern jumped more (+8%). The red look's 6 h run was stopped at step 4700 (`t_red_robe_video2_stopped`). With
12000 steps every kept step (2000 to 12000) beat the live network on the held-out turned people (deep red
0.859-0.862 against 0.853, red 0.868-0.871 against 0.863).

Results (`gen/pages/turns_train/`; live key -> new network):

| | deep red (key 14), step 8000 | red (key 13), step 2000 |
|---|---|---|
| held-out turned people (57 / 59), overlap | 0.853 -> 0.862 | 0.863 -> 0.871 |
| held-out facing people (84 / 83), overlap | 0.898 -> 0.899 | 0.894 -> 0.896 |
| turning test, turned frames: body not covered | 3.35 -> 3.32% (-1%) | 3.51 -> 3.45% (-2%) |
| turning test, turned frames: own clothes seen | 3.71 -> 3.66% (-1%) | 3.67 -> 3.67% (0%) |
| turning test, all frames: pattern jumps | 3.90 -> 3.73 (-4%) | 4.04 -> 3.70 (-8%) |
| turning test, all frames: edge shake | 0.743 -> 0.734 (-1%) | 0.744 -> 0.722 (-3%) |
| 26 clips: body not covered | 1.95 -> 1.88% (-3%) | 2.02 -> 1.81% (-10%) |
| 26 clips: own clothes seen | 2.69 -> 2.65% (-1%) | 2.65 -> 2.73% (+3%) |
| engine | 2.9 -> 2.9 ms | 3.0 -> 2.9 ms |

So: a little closer to the teacher on turned people, a steadier pattern, the front as before, the same speed; but on
the turning test hardly fewer uncovered places or own clothes (1-2%). The step was picked on the held-out people, so
those numbers flatter it a little; every kept step beat the live network there, though, and the turning test and the
26 clips were not used for the pick. Single clips are worse: the close-up `woman_head_turn` shows more of her own
clothes with the red network (9.4 -> 12.1% in its facing frames, a few frames where the hand passes the neck), the
deep red one leaves more uncovered on `turning_dancer` (26 clips: 3.7 -> 4.4%). The turning test's "body not covered"
counts all that the person mask takes in: on `woman_dress_back` it takes in a mirror image, and robe drawn on that
counts as covering (the first run did that). Few held-out people stand side-on (10) or with the back (11).
For task 10: train the final networks the same way (12000 steps, kept steps, the pick), not for a whole night.

## Changed shared tools (defaults are as before)

- `gen/tools/comfy_qwen_edit.py`: new, Qwen Image 2.1 edit on the team's ComfyUI.
- `gen/tools/comfy_minimax.py`: `--end-percent`.
- `gen/tools/puppet_views.py`: `--frames`, `--gain slow,fold,cloud,rest[,dark]`; a fix for cloth that reaches the
  picture's edge. Old copy: `tools/puppet_views.orig.py`.
- `gen/tools/puppet_views_bake.py`: `--views`, `--out`, `--keep-light`. Old copy: `tools/puppet_views_bake.orig.py`.
  Run without options it writes the same `views.npz` and `trunk_lit.png` as before (checked).
- For the training: `gen/tools/garment_spec.py` (spec switches `colour_check`, `prints`, `side_fixes`; `red_check()`),
  `ai_prep.py` (`side_fixes`), `key8_train.py` and `key8_eval.py` (the switches). A garment without the switches is
  handled exactly as before.
- `gen/tools/key8_train.py` (2026-12-10/11, the turning plan's task 4): `--turns <facing,half-turned,side,back>` shows
  pictures by weight of their turn (without it every picture equally often, as before; its log is as before),
  `--keep N` also keeps the averaged weights every N steps (`ema_<step>.pt`, to pick the best step afterwards; without
  it only `last.pt`, as before), and `held_out()` keeps the pictures of a video clip (`mx<clip>_<frame>`) together, all
  for tests or all for training (photo people as before). Old copy: `gen/out/key8/key8_train_before_turns.py`.

## Undo

Keys 11 and 12 are separate menu entries with their own folders; keys 1-10 do not use them. To take them out:
copy `gen/out/garments/deployed_before_20261209_155157/live_server.py` back to `RTV/live_server.py` (and
`.../live_next/live_server.py`, `live_ai.py` to `gen/out/garments/live_next/`), delete
`RTV/assets/puppets/red_robe_video2*` and `RTV/live_web/thumbs/robe11.jpg`, `robe12.jpg`, then restart the live server.

## Limits

- The robe is still made of pictures: the folds are deeper, but they do not move with the body.
- Key 12's red is darker than the product photo's red: a choice for the owner of the garment.
- Only the three parts of the video that the live robe uses were made again, not the whole routine.
