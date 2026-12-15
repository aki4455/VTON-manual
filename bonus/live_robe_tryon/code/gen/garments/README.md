# Garments for the live try-on, made the way of key 8 (the "red robe (AI)")

Key 8 was approved by the user on 2026-12-04 ("It is the best so far"): the garment's own pictures are bent onto the
person (key 7, `RTV/live_puppet.py`), and a network (`RTV/live_ai.py`, `live_ai_net.py`) that learnt from an AI try-on
model (FASHN VTON 1.5, "the teacher") on about 2,800 photos of people decides how the garment sits: its size, outline,
folds and light. This folder holds the other garments made the same way.

## One garment = one folder with one file

`gen/garments/<name>/garment.json` (read by `gen/tools/garment_spec.py`):

| field | meaning |
|---|---|
| `label` | the name in the live page's menu, e.g. `"sweater (AI)"` |
| `category` | the teacher's: `"tops"` (shirts, sweaters, jackets, coats to the hips) or `"one-pieces"` (dresses, robes, long coats). `"bottoms"` (trousers, skirts) is not possible yet: the cut-out has a body part and two sleeves, no legs |
| `front`, `front_type` | the front photo (path from this folder) and its kind: `"flat-lay"` (a product photo on a plain light background) or `"model"` (worn by a person) |
| `back`, `back_type` | the same for the back (optional: a flat-lay front without a back gets a plain back made from it, `tools/garment_back.py`; a real back photo is always better) |
| `puppet` | set by the build: the cut-out pictures' folder (`puppet`) |

Example (`jin_18/garment.json`):

```json
{"label": "sweater (AI)", "category": "tops", "front": "front.jpg", "front_type": "flat-lay",
 "back": "back.png", "back_type": "flat-lay", "puppet": "puppet"}
```

## One command

```bash
cd /home/user/projects/VTON-advanced/gen
UNTIL=4 bash tools/garment_make.sh <name>   # first only the cut-out pictures (2-3 minutes): look at them
bash tools/garment_make.sh <name> 6         # then everything (about 4 h teacher + 6 h training; runs alone)
bash tools/garment_queue.sh 6 <name> <name> ...   # several: one teacher and one training at a time
bash tools/garment_live.sh <name> --restart # into the live page (only when nobody uses it; key <name without _>ai)
```

About 9 GB of disk per garment (mostly `data/train_people/prep_<name>`).

What `garment_make.sh` does (each step is skipped when its result is there, so it can simply be run again):

1. a back picture if there is none (`garment_back.py --candidates`): for a one-colour garment first a plain one (its
   colour and light, no print, buttons, pockets, pleats or logo), then two next choices (`back_details.png`: only the
   print and details painted over; `back_mirror.png`: the front mirrored); a patterned garment gets the mirrored front
2. a 3D mannequin (the SMPL body, relaxed A-pose, dark trousers) seen from the front and from behind (`garment_mannequin.py`)
3. the teacher dresses the mannequin in the garment (`garment_dress.py`, `build/dressed_*.png`). The back view must show
   the same garment as the front (sleeve length on each arm part, hem height); if not, other seeds and the next back
   choice are tried, and the first that matches is kept (`build/dress.json`; the spec's `back` is set to it). Found
   2026-12-05: the teacher drew a blazer's back short and with short sleeves (seed 42; seed 99 was right), and read a
   blouse's plain back as a cropped t-shirt with every seed (its `back_details.png` was right)
4. the cut-out pictures from it, in the red robe's size and layout (`garment_build.py`, `puppet/`): body part, upper and
   lower sleeves (short sleeves: no lower part), the back view, joints, garment type and what it covers, the menu tile
5. the teacher dresses the ~2,800 training people (`ai_teacher.py --garment`, `data/train_people/dressed_<name>`)
6. their training data while 5 runs (`ai_prep.py --garment`, `data/train_people/prep_<name>`)
7. the network, trained from the red robe's (it knows people, light and cloth already), then its numbers on people
   left out of the training, the test clips (key 7 against the new key) and the fast engine
   (`garment_train.sh`; `out/key8/g_<name>/`: `eval.txt`, `clips/`, `clips.txt`; network in `<name>/ai/`).
   A garment with a print on plain cloth (its cut-out's print share below a half, `key8_train.py` says it in `log.txt`):
   the print is left out of the light's and the mixing's losses, so the network keeps the cut-out's print sharp and only
   bends and lights it (2026-12-05: without this the sweater's bow became a dark smudge, because the AI teacher draws a
   big print a little elsewhere on every person). Patterned garments (the red robe) train as before

Steps 5-7 pause by themselves while somebody uses the live try-on. Logs: `gen/out/garments/<name>/`.

## What to look at before step 5

- `build/dressed_+000.png`, `build/dressed_+180.png`: the teacher's garment on the mannequin, front and back. It must
  look like the garment (length, sleeves, print). A print on the back means the back picture is wrong.
- `puppet/trunk.png`, `up_*.png`, `low_*.png`: the parts; `puppet/thumb.jpg`: the menu tile.

## Garments so far

RTV's own garments, all from its product photos (`RTV/assets/garment_images/<name>_white_bg.jpg`; no back photos):

| name | what | state (2026-12-05) |
|---|---|---|
| `red_robe` | the first one (key 8); its cut-out pictures were partly made by hand | live (robe8) |
| `jin_18` | sweater with a bow print (its back made by the first garment_back.py) | training (`out/key8/g_jin_18`) |
| `lab_03` | black t-shirt with a photo print, short sleeves | queued (`garment_queue.sh`) |
| `jin_22` | blazer over a blouse with a bow | queued |
| `jin_17` | pink blouse, puffy long sleeves (back: `back_details.png`) | queued |
| `lab_07` | dark polo shirt, short sleeves | queued |
| `lab_04` | white t-shirt with a small logo, short sleeves | queued |

Old versions of the backs and cut-outs: `gen/out/garments/<name>/v1` (details mode), `v2_plain` (plain only).
