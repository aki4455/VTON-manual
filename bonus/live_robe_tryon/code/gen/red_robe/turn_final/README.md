# The turning plan's final keys: key 15 (red) and key 16 (deep red) (task 10, 2026-12-12)

Keys 13 and 14 with everything the turning plan made (tasks 1-9). Keys 1-14 stay as they are, to compare.

| part | from | where |
|---|---|---|
| training with people seen from the side and back | tasks 2-4 | task 4's networks (gen/out/key8/s_red_robe_video2*/final.pt) are the start |
| 48 side and back pictures (every 7.5 degrees) | task 6 | gen/red_robe/turn_views/puppet_red, puppet_deep |
| smoother turning, bent elbows | task 7 | options.json + views_flow.npz in those folders; code: code/live_puppet.py |
| the turban carved from the turning video | task 8 | gen/out/hat/turban_v4/hat3d.npz |
| a steadier turban placement | task 9 | gen/out/hat/turban_v4/options.json; code: code/live_hat.py |
| the networks trained on the new pictures | task 10 | gen/out/key8/f_red_robe_turn*/final.pt, engines gen/garments/red_robe_turn*/ai |

The two code files in `code/` are RTV's live_puppet.py and live_hat.py with tasks 7 and 9's changes; both change the
drawing only for folders with an options.json, so keys 1-14 are drawn exactly as before with them (checked on the
turning test: the same numbers).

## Garments

gen/garments/red_robe_turn/garment.json and red_robe_turn_deep/garment.json: the new pictures' folders, and keys 13
and 14's teacher pictures (data/train_people/dressed_red_robe_video2*: the teacher does not depend on the side
pictures). Their training pictures (ai_prep.py, drawn with `code/`) go to data/train_people/prep_red_robe_turn*
(11 GB each: the disk is 90% full, so each look's is removed once its network is done; step 0 makes it again).

## Commands

    # everything up to the comparisons (about 4.5 hours; restartable; pauses while somebody uses the live try-on)
    bash gen/red_robe/turn_final/tools/train_final.sh                  # log: gen/out/garments/train_final.log
    # the menu pictures
    ~/miniconda3/envs/rtv/bin/python gen/red_robe/turn_final/tools/turn_final_thumbs.py
    # live (backup first; ONLY with the user's OK for the restart)
    bash gen/red_robe/turn_final/tools/turn_final_live.sh [--restart | --restart-anyway]

## The whole turning plan again, in order

1. turning test: gen/red_robe/depth/tools/turn_test.py (gen/red_robe/depth/README.md, "Turning test")
2. turned people from free videos: gen/tools/ai_people_video_*.py (data/train_people/video/README.md)
3. the teacher on them: gen/red_robe/depth/tools/teacher_video.sh
4. training with them: gen/red_robe/depth/tools/train_turns.sh
5. the turning video: gen/red_robe/turn_video/README.md
6. the 48 pictures: gen/red_robe/turn_video/tools/build_turn_views.sh (gen/red_robe/turn_views/README.md)
7. smoother turning: gen/red_robe/turn_smooth/README.md (patch_live_puppet.py; view_flow.py)
8. the turban: gen/tools/hat/README.md, "Task 8" (turban_cut.py, turban_hull.py, hat_views.py)
9. its placement: gen/tools/hat/README.md, "Task 9" (gen/out/turn9/live_hat.diff)
10. this folder

## Results (2026-12-12; page gen/pages/turn_final/)

The networks: the first run (12000 steps from task 4's network, gen/out/key8/f_red_robe_turn_deep) learned its training
people by heart (test loss lowest at 500-1000 steps, 0.1737 -> 0.1888 at the end) and on the held-out people no kept
step beat the start (turned 0.858-0.861 against 0.863). A short run (2000 steps, a step kept every 250, f2_*) did not
either (deep red: turned 0.859-0.862 against 0.863; red: 0.874 against 0.878): task 4's networks had learnt these people
already and draw the new pictures as well as they can. So keys 15 and 16 use task 4's networks (gen/out/key8/
s_red_robe_video2*/final.pt; engines rebuilt in gen/garments/red_robe_turn*/ai: 2.9 ms per frame, as keys 13 and 14).

Turning test (10 clips; old key -> new key, all frames; lower is better):

| measure | key 13 -> 15 (red) | key 14 -> 16 (deep red) |
|---|---|---|
| body not covered (%) | 2.99 -> 2.77 (side 4.57 -> 3.95) | 2.87 -> 2.76 (side 4.75 -> 3.95) |
| own clothes seen (%) | 4.16 -> 4.32 (facing 4.84 -> 5.42) | 4.37 -> 4.30 |
| pattern jumps | 4.04 -> 3.80 | 3.90 -> 3.78 |
| pattern doubled | 1.41 -> 1.14 | 1.34 -> 1.10 |
| sleeve stretched (%) | 0.80 -> 0.22 | 0.82 -> 0.23 |
| turban shakes (%) | 0.86 -> 0.56 | 0.86 -> 0.56 |
| turban size jumps (%) | 1.94 -> 0.66 | 1.94 -> 0.66 |
| turban off the head (%) | 23.4 -> 11.5 (back 43.2 -> 8.5) | the same |
| turban missing (%) | 5.6 -> 3.0 | the same |

The 26 everyday test clips (mostly facing): uncovered 2.02 -> 1.78 and 1.95 -> 1.88 %, worst tenth 2.80 -> 2.50 and
2.85 -> 2.65, own clothes 2.65 -> 2.71 and 2.69 -> 2.64 %, size steadiness 2.84 -> 2.78 and 2.79 -> 2.77, fold contrast
13.4 -> 13.1 and 12.2 -> 12.3 %, colour the same. Speed: the same engines' time; task 7's options +0.08 ms a frame;
the turban 0.36 ms (0.34).

Limits: the hem band of the side and back pictures is soft (task 6's pictures; the proposed task 11 not approved); the
sides of the turban softer than its photo front; the pattern's jumps come mostly from elsewhere than the views' mixing.

## Live (2026-12-14, the user's OK)

10:42 turn_final_live.sh --restart (backup gen/out/garments/deployed_before_20261214_104209): keys 15 and 16 in the
menu, keys 1-14 as they were. The script started the server without the options it runs with (--host 0.0.0.0 --https:
phones and other computers): restarted by hand at 10:43 with them; the script now keeps the running server's options.
A test client (https, ?test=1) on the turning clip lamp_man_turn: robe14 20.6/24.1 frames/s served, robe16 20.1/23.7
(the server's median 50 / 54 ms a frame); the new turban's rim underside showed black from behind: fixed (gen/tools/hat/
README.md, 2026-12-14) and the server restarted at 10:47 (nobody connected). Undo: copy the backup's live_server.py,
live_puppet.py, live_hat.py into RTV and restart with ./start_live.sh --host 0.0.0.0 --https.

