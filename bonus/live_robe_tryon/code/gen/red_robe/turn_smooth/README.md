# Smooth turning: less pattern doubling, sleeves without stretched stripes (task 7, 2026-12-11/12)

Not live. The live robe code (RTV/live_puppet.py) is unchanged; the changes are in a patch that task 10 applies with
the new keys (only with the user's OK). Page: http://127.0.0.1:8780/turn_smooth/ (gen/pages/turn_smooth/).

## The three changes

All three are switched on per picture folder by a small file `options.json` next to `views.npz`:

    {"view_morph": true, "view_deadband": 1.5, "sleeve_fix": true}

A folder without `options.json` (keys 1-14 as they are now) is drawn exactly as before: the patched code with no
options gives the same pictures (checked on the turning test, see Results).

1. **view_morph: the two mixed side views moved onto each other.** From the side and the back the robe is drawn from
   the two views nearest to the person's turn, mixed. Where the two views do not line up, their patterns show at once
   (doubled) and the pattern fades from one place to the other while the person turns. Now `view_flow.py` finds once,
   for every pair of neighbouring views, where each point of one view's pattern lies in the other (optical flow both
   ways, kept where the two ways agree). While drawing, each view is read where the other view's pattern point lies,
   by how far the mixing has gone: both show the same point, and the pattern slides from the first view's place to
   the second's. At most 14 view pixels of shift (`MORPH_MAX`). Needs `views_flow.npz` in the folder.
2. **view_deadband: calm choice of views.** The measured turn shakes a little even when the person stands still (half
   the frames wobble less than 0.2 degrees, 90% less than 1.3 degrees). The views are now chosen and mixed by a turn
   that ignores changes smaller than 1.5 degrees back and forth (it is at most 1.5 degrees behind the real turn), so
   the mixing does not go to and fro while the person stands in a half-turn.
3. **sleeve_fix: bent elbows.** The lilac sleeve is a ribbon along shoulder side - elbow - wrist, its rows turned
   round the elbow. At a strongly bent elbow (bend over 1 radian: a hand on the hip, arms folded) the rows turned
   over a stretch shorter than the sleeve's half width: on the outer side they fanned out (the picture stretched 2-3
   times: with the 3D light a bright smooth blob, "the metallic blob" of task 1) and on the inner side they folded
   over each other. Now, from a bend of 0.5 radians (gradually, fully from 1.1), the part above the elbow and the
   forearm are two straight pieces (rows square to the upper arm, and square to the forearm) that go on a little
   beyond the elbow below the over-sleeve and overlap there like a bent sleeve's two halves. Below a bend of 0.5 the
   two pieces are exactly the ribbon's two halves (same pixels). Also: a row of the ribbon lies right where the lilac
   picture is mirrored (above its top edge), so no row shows a 1-2 pixel strip of the picture drawn 5-7 pixels tall
   (a thin streak across the forearm below the elbow, in every key until now).

## What is here

| file | what it does |
|---|---|
| tools/patch_live_puppet.py | the change to RTV/live_puppet.py: `python patch_live_puppet.py <in> <out>` |
| tools/front_check.py | the same pictures with and without options.json on the 26 everyday clips: changed pixels, time per frame |
| tools/turn_smooth_page.py | the page |
| ../turn_video/tools/view_flow.py | `views_flow.npz`: the neighbouring views' flows (build_turn_views.sh runs it for task 6's folders) |
| ../depth/tools/turn_test.py | the turning test; new: `--code <folder>` (live code not yet live) and the "sleeve stretched" measure |

Made files (not needed to keep): gen/out/turn7/code/live_puppet.py (the patched copy), the test folders
gen/out/turn7/k14_t7 (key 14's pictures + options + their flows), deep_t7 (task 6's deep red + options), deep_plain
(task 6's deep red, no options), the test outputs gen/out/turn7/test1 (first morph), test2 (final), front1, front_noise (the check of the check).

## How to make it again

    ROOT=/home/user/projects/VTON-advanced; PY=~/miniconda3/envs/rtv/bin/python; S=$ROOT/gen/red_robe/turn_smooth
    # 1. the flows and the options (task 6's folders: build_turn_views.sh does both)
    $PY $ROOT/gen/red_robe/turn_video/tools/view_flow.py <puppet folder>          # about 1 minute for 48 views
    printf '{"view_morph": true, "view_deadband": 1.5, "sleeve_fix": true}\n' > <puppet folder>/options.json
    # 2. the patched code (a copy)
    mkdir -p $ROOT/gen/out/turn7/code
    $PY $S/tools/patch_live_puppet.py $ROOT/RTV/live_puppet.py $ROOT/gen/out/turn7/code/live_puppet.py
    # 3. the turning test (about 10 minutes per version) with the copy
    A=$ROOT/RTV/assets; K="@$A/ai_robe_video2_deep+hat:$A/hats/turban"
    $PY $ROOT/gen/red_robe/depth/tools/turn_test.py $ROOT/gen/out/turn7/test1 --code $ROOT/gen/out/turn7/code \
        --key "key 14=robe14" --key "key 14 + task 7=$ROOT/gen/out/turn7/k14_t7$K" \
        --key "new 48 views=$ROOT/gen/red_robe/turn_views/puppet_deep$K" --key "new 48 views + task 7=$ROOT/gen/out/turn7/deep_t7$K"
    # 4. the front on the 26 everyday clips, and the time per frame
    $PY $S/tools/front_check.py $ROOT/gen/out/turn7/front1 --code $ROOT/gen/out/turn7/code --hat $A/hats/turban \
        --a $ROOT/gen/out/turn7/deep_plain@$A/ai_robe_video2_deep --b $ROOT/gen/out/turn7/deep_t7@$A/ai_robe_video2_deep
    # 5. the page
    $PY $S/tools/turn_smooth_page.py $ROOT/gen/out/turn7/front1 $ROOT/gen/out/turn7/page/elbows.jpg $ROOT/gen/out/turn7/test1 $ROOT/gen/out/turn7/test2

Going live (task 10, with the user's OK, nobody streaming, backup first): apply the patch to RTV/live_puppet.py (and
gen/out/garments/live_next/), put the new keys' folders with `views_flow.npz` and `options.json` into
RTV/assets/puppets. Keys without options.json stay as they are.

## Results (2026-12-12)

Turning test (10 clips, all versions with key 14's network and turban; lower is better; run 2 for the task 7 rows,
run 1 for the others). "doubled": the robe's pictures mixed where they differ; "stretched": % of the robe drawn
from a lilac sleeve picture stretched over 1.8 times.

| version | doubled facing / half / side / back / all | pattern jumps all | jumps standing half-turned | sleeve stretched all / side |
|---|---|---|---|---|
| key 14 (live) | 0.47 / 1.68 / 1.86 / 2.08 / 1.34 | 3.90 | 3.89 | 0.82 / 0.81 |
| key 14 + task 7 | 0.46 / 1.60 / 1.70 / 1.76 / 1.19 | 3.90 | 3.91 | 0.23 / 0.00 |
| new 48 views (task 6) | 0.57 / 1.81 / 1.51 / 1.67 / 1.20 | 3.95 | 3.67 | 0.81 / 0.79 |
| new 48 views + task 7 | 0.58 / 1.81 / 1.45 / 1.39 / 1.10 | 3.95 | 3.66 | 0.23 / 0.00 |

- The patched code without options.json gives key 14's numbers of task 1 exactly (holes 2.21, jumps 3.93, doubled
  0.47 facing): keys without the options are drawn as before.
- Doubling between two side views alone (gen/out/turn7 debug, 3 clips): with the morph 10% lower facing, 20%
  half-turned, 18% sideways, 27% from the back. The first try moved the views everywhere and made it worse near the
  front (the flow is wrong on the robe's flanks seen edge-on); now only where the flow is sure. On the pictures alone
  the flows cut the difference of two neighbours by 65% (19.2 -> 6.7); in the live robe the views' geometry already
  lines them up to 4-6 pixels (median), and what is left is the two video frames' own differences (folds and light
  moved), which no shift removes. The doubling left near the front is mostly the seam between the photo and the
  views (photo-view pairs, as large as view-view ones there).
- Pattern jumps did not change, also while standing half-turned: the views' mixing is a small part of what changes
  from frame to frame (the measured turn wobbles under 0.2 degrees in half the frames: the mix moved by about 2% a
  frame). Where the rest comes from is not measured yet.
- Sleeve stretched: 0.82 -> 0.23% of the robe, from the side 0.81 -> 0.00. What is left is nearly all one clip
  (woman_beach_back 3.4-3.6 s, 23-25% in every version, also the live key): the arm is raised out of the frame and
  the pose detector puts the elbow at the waist, so the forearm (1.18 torso lengths) is drawn up the frame's edge.
- Front (26 everyday clips, the new deep red with and without options, same frames): facing with straight arms 0.44%
  of the robe's pixels change by more than 8 of 255 (mean difference 0.4 of 255: not visible); with an arm bent 0.5
  radians or more 9.6% (the elbows, on purpose, and the network answers a little around them). A check of the
  check (both sides without options) gives 0.001%.
- Speed: 95.3 ms per frame without, 95.4 ms with the options (median; the check of the check: -0.12 ms): no
  change.

## Limits

- Doubling is lower, not gone; jumps are unchanged (see above).
- A bent elbow now shows a crease; where the forearm's piece goes on beyond the elbow below the over-sleeve, the
  lilac picture's top rows (dark in the photo, in the over-sleeve's shadow) can show as a darker fold.
- An arm pointing at the camera still shows the lilac sleeve shortened (its pattern packed tighter): that is how a
  sleeve seen end-on looks, and it is not stretched.
- Wrong joints (an arm out of the frame) still give a stretched sleeve.
