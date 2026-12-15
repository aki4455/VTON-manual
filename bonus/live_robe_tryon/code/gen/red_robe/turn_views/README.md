# New side and back pictures of the robe: 48 views (task 6, 2026-12-11)

The turning plan's task 6. The robe's trunk cut from the new turning video (task 5, `gen/red_robe/turn_video/`) at
**48 angles, every 7.5 degrees**. Keys 11 to 14 have 24, every 15 degrees. There are two looks: **key 11's** (red)
and **key 12's** (deep red). Keys 11 to 14's files are only read, never written (checked: `old_keys_md5_before.txt`
and the page).

These pictures are **not live**. The new keys are made in task 10, and only with the user's OK.

Page: `gen/pages/turn_views/` (http://127.0.0.1:8780/turn_views/).

## What is here

| folder | what |
|---|---|
| `views/` | the cut pictures in the video's own colours: `turn_+097.5.png` (BGRA, twice the frame's size), `views.json` (frame, pass, measured turn, rows), `sheet.jpg`, `check/` (each chosen frame with what was found drawn on it) |
| `baked_kl1/` | the same baked to the live puppet's format (`views.npz`, 1280 x 400), the video's light kept: as keys 11-12's base `gen/red_robe/depth/puppet_g2_kl1/` |
| `puppet_red/` | a whole puppet folder: key 11's front pictures + the new views in key 11's colours, light, folds and grain; `look.json` has the numbers |
| `puppet_deep/` | the same for key 12 |
| `old_keys_md5_before.txt` | checksums of keys 11-14's side and back pictures before task 6 |

## How to make it again

    bash gen/red_robe/turn_video/tools/build_turn_views.sh                       # about 15 minutes
    ~/miniconda3/envs/rtv/bin/python gen/red_robe/turn_video/tools/turn_views_page.py   # the page, about 3 minutes

Before that, once (already done; the results are in `gen/red_robe/turn_video/passes/<pass>/`): each frame's
measured turn, then DWPose on the frames the cut may pick (for every angle, the nearest frame of each pass):

    cd gen/red_robe/turn_video
    ~/miniconda3/envs/rtv/bin/python tools/turn_flow.py passes/apart        # -> passes/apart/turn_measured.json
    ~/miniconda3/envs/rtv/bin/python tools/turn_flow.py passes/down
    ~/miniconda3/envs/rtv/bin/python tools/turn_views.py --out ../turn_views/views --frames 2>/dev/null |
        while read pass frames; do ~/miniconda3/envs/fashn/bin/python tools/pose_frames.py passes/$pass $frames; done
                                                                            # -> passes/<pass>/poses.json

## How it works

All tools are in `gen/red_robe/turn_video/tools/`.

1. **The real turn of every frame** (`turn_flow.py`). Between the stops the video keeps its own pace (task 5), so
   each frame's turn is measured: the sideways movement (optical flow) of the strip around her middle, divided by the
   body's radius, added up per quarter turn and scaled so each quarter is exactly 90 degrees. Both passes agree to
   about 2 degrees.
2. **The cut** (`turn_views.py`). For every angle it takes the frame of each pass whose measured turn is nearest
   (all within 1.8 degrees), then:
   - **the trunk's outline** above the belt: the body shape of the old cutting tool (`gen/tools/puppet_views.py`),
     made x1.070 wider and x1.150 deeper for this video. The factors come from 173 rows where both edges were seen
     (usual miss 1.7 px). Below the belt the skirt's own outline is used;
   - **the trunk's middle** from its edges where they are seen, else from the hips (DWPose) or the skirt's middle;
   - **the rows**: the belt's by its yellow, the collar's upper edge, the hem band's first gold line and the hem.
     Each is smoothed over the turn (she does not move up or down);
   - **the arms**: DWPose's arm lines, checked with the sleeves' lilac, their beige pattern and the skin's colour.
     The near over-sleeve is robe-coloured, so from 50 to 145 degrees (where it lies over the trunk's side) it is
     found by its place only. All of it is painted with velvet: the broad light from the velvet around, the skirt's
     folds carried up from below the hand (fading toward the belt), and grain like the velvet's;
   - **the pass** (arms apart / arms down): the one where the arms hide less, but neighbours stay in the same pass
     unless the other one hides more than 3% of the trunk less. Frames of one pass follow each other, so the skirt's
     folds match between neighbours.
3. **The bake** (`gen/tools/puppet_views_bake.py --keep-light 1`, as for keys 11-12). It brings every picture to the
   same rows (collar, belt, hem band, hem). For views more than 46 degrees from the front it also draws the belt
   again, also where a forearm crossed it.
4. **The looks** (`match_look.py`). The new video's robe is darker, its gold more orange, and it has more grain, so
   each look is matched to that key's own side and back pictures:
   - **velvet brightness in layers** (log of L\*): the median by height on the robe; broad light (wider than about 35
     px), folds (3 to 35 px) and grain (finer). Each layer is brought to the key's distribution. Two correction
     rounds measure the result exactly like the key;
   - **colour**: the key's colour for that brightness;
   - **gold**: by quantiles;
   - **belt, lining and trims**: stay as they are.

   In this video velvet gets more orange as it gets brighter, so velvet and gold are told apart by a line in
   (brightness, hue): hue 34 + 0.3 L\*.
5. **Checks** (`neighbours.py`, and the page): each picture is moved onto its neighbour with optical flow. What still
   differs is measured on the belt, the hem band and the whole robe, plus how much the outline changes.

## Results (2026-12-11)

- 48 views, all from the "arms a little apart" pass, so neighbours are frames 4-6 apart (about 0.2 s) except
  around the stops. The first version chose the pass per view only by how much the arms hide, and switched 20 times
  around the turn. One pass costs 0.24% more painted trunk on average. The chosen frames are within 1.8 degrees of
  their angle.
- The arms hide more than a tenth of the trunk in 20 of the 48 views (at most 21%, side views).
- Body shape for this video: x1.070 wide, x1.150 deep.
- Keys 11-14's side and back pictures have the same checksums before and after (5 files).

**Neighbours**: what still differs after moving each picture onto the next (L\*, 0-100), and how much the outline
changes (pixels). Lower is better.

| pictures | views | step | belt | hem band | whole robe (worst pair) | outline (worst pair) |
|---|---|---|---|---|---|---|
| new, key 11 look | 48 | 7.5 | 3.31 | 2.88 | 2.38 (4.74) | 4.2 (10.5) |
| the same, every second view | 24 | 15 | 4.57 | 3.89 | 3.51 (5.22) | 7.4 (17.5) |
| key 11 | 24 | 15 | 4.42 | 5.65 | 4.12 (6.36) | 12.8 (27.2) |
| new, key 12 look | 48 | 7.5 | 3.26 | 3.05 | 2.37 (4.78) | 4.2 (10.5) |
| key 12 | 24 | 15 | 4.32 | 5.75 | 4.05 (6.53) | 12.8 (27.2) |

Even at the keys' 15-degree step the new pictures match better on the hem band, the whole robe and the outline. On
the belt they are about the same (4.57 against 4.42). With the pass chosen per view (first version), the key 11 look
had: belt 3.49, hem band 3.12, whole robe 2.61 (worst 5.25), outline 5.3 (worst 15.2).

**Looks**: the velvet's brightness L\* (10/50/90% of its pixels), the gold's, and how strong the velvet's light and
shade is in three sizes (% of brightness).

| pictures | velvet L\* | gold L\* | broad | folds | grain |
|---|---|---|---|---|---|
| new, key 11 look | 15.1 / 28.5 / 40.5 | 26.9 / 42.0 / 57.8 | 8.8 | 23.5 | 5.0 |
| key 11 | 14.2 / 27.9 / 39.0 | 27.3 / 41.7 / 57.4 | 8.2 | 23.7 | 4.4 |
| new, key 12 look | 14.4 / 24.0 / 35.7 | 26.7 / 41.9 / 57.7 | 9.4 | 23.5 | 5.1 |
| key 12 | 13.6 / 23.4 / 34.3 | 26.9 / 41.5 / 57.3 | 8.9 | 23.8 | 4.5 |

The video's own pictures (velvet L\* 4.0 / 9.4 / 17.2) are measured with this video's velvet and gold split, which
includes its very dark shadows; there the strengths (broad 23.9, folds 36.1, grain 12.6) are not comparable with the
rows above. The last bit of grain (5.0 against 4.4) is mostly 8-bit rounding in the dark red.

Things fixed while checking the pictures:
- the darkest velvet (one pixel in six) was not counted as velvet at first, so it was not brightened;
- the painted arm areas were flat and showed as a "ghost arm": they now get folds and grain;
- pale flecks (the sleeve's beige pattern at the forearm's edge) and thin lines (the arm's own edge) are painted too;
- at 135 and 142.5 degrees (both sides) the near over-sleeve's embroidered cap stayed in the trunk picture: the
  over-sleeve is now painted from 50 to 145 degrees.

## Limits

- Where an arm hid the robe (up to about a fifth of it in the side views, 20 of the 48 views over a tenth) the
  velvet is painted, not seen. There its folds are calmer than the real ones.
- The new video's robe is a little different from the old one: the hem band's pattern is more floral. Its gold was
  more orange; it is now brought to the key's gold.
- Each picture is one frame, so its folds are those of that moment.

## Task 7 (2026-12-12): views_flow.npz and options.json

build_turn_views.sh now also writes, in puppet_red/ and puppet_deep/, `views_flow.npz` (view_flow.py: where each
view's pattern lies in its neighbours) and `options.json` (the live robe's task 7 options). What they do:
gen/red_robe/turn_smooth/README.md.
