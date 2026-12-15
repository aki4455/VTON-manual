# Training videos from a garment photo

RTV trains one small, fast model per garment from a video of someone wearing that garment. When the
garment exists only as a photo, AI can make that video instead. This folder compares two ways of doing
that, on the same 8-second clip of the same person:

- **Method A, video try-on (MagicTryOn):** the person in a real video is dressed in the garment, in
  every frame at once.
- **Method B, picture then animation (FASHN VTON 1.5, then Wan-Animate-2):** FASHN dresses the person in
  one frame. Wan-Animate-2 then makes that dressed picture perform the moves of the whole clip.

## Folders

- `setup/`: scripts that install the environments and download the models (`download_models.sh`,
  `install_envs.sh`, `install_fashn.sh`).
- `../migrate/`: moving the whole project to another server (copy, checks, speed test): see
  `../migrate/MIGRATION.md`.
- `tools/`: the scripts each step runs (below).
- `compare1/`: the first comparison: the red robe photo, and RTV's `example_input.mp4` from 10 s to 18 s.
  - `inputs/`: the clip, cropped to 592x1024 portrait, at 24 fps (`drive_24fps.mp4`) and at 16 fps
    (`person_16fps.mp4`, 129 frames, plus its frames).
  - `garment/`: the photo, the person cut out (`person_rgba.png`), the garment alone (`cloth.png`), and its
    line drawing (`anilines_out/cloth.png`).
  - `magictryon/`: method A's inputs (mask, masked person, DensePose videos), its log and result.
  - `animate2/`: method B's picture from FASHN, its log and result.
  - `run_all.sh`, `run_b_after_a.sh`: run the methods one after the other on their own (they keep going if
    the SSH session or Claude Code closes) and rebuild the page after each; progress in `run_all.log`.
  - `page/`: the comparison page, served at http://localhost:8780 (127.0.0.1 only; open it through the SSH
    tunnel). Rebuild with `python3 tools/build_compare_page.py compare1`.
- `red_robe/`: the red robe's training video, made with method B (the user chose it on 2026-11-24).
  - `inputs/routine_24fps.mp4`: RTV's 89 s pose routine (`../data/rtv_example/example_video.mp4`) at the full
    width, 704x864: with her arms out to the side her fingertips reach the edges of the frame
    (`tools/person_extent.py`). `front_12.5s.png` is the frame FASHN dresses.
  - `fashn/robe_front_12.5s_sharp_704x864.png`: the picture Wan-Animate-2 animates. FASHN works at up to
    576x864, so it was run on a 576x864 window around her and the result put back into the frame (it changes
    the wall at the window's edges by under 0.5/255 on average); on the whole frame its result would have to
    be enlarged 1.22x.
  - `prompt.txt`; `run_video.sh` runs everything on its own and restarts up to 4 tries;
    progress in `run_video.log` and `video/run.log`.
  - `video/`: `robe_routine_frames/` (saved segment by segment), `robe_routine_segments/` (what a restart
    needs) and, at the end, `robe_routine.mp4`.

## Environments (conda)

| Environment | For | Notes |
|---|---|---|
| `magictryon` | MagicTryOn and its preprocessing, AniLines, `prepare_garment.py` | PyTorch 2.2 like the authors; install anything new with `-c setup/magictryon_constraints.txt` |
| `vtongen` | Wan-Animate-2 | diffusers from pull request #14412 (the Wan-Animate-2 pipeline is not released yet) |
| `fashn` | FASHN VTON 1.5 | PyTorch 2.7, pinned by `setup/fashn_constraints.txt` |
| `rtv` | DensePose (detectron2) | the RTV environment |

Models are in `../models/`, code from other projects in `../third_party/`.

## Steps

```bash
# Garment photo -> person cut-out, garment alone, reference picture (env: magictryon)
python tools/prepare_garment.py <photo.png> <out dir>
# Line drawing of the garment (env: magictryon; run inside third_party/Magic-TryOn/inference/customize/AniLines)
python infer.py --dir_in <dir with cloth.png> --dir_out <out dir> --mode detail --binarize -1

# Method A
python tools/densepose_video.py <frames dir> densepose.mp4 16                       # env: rtv
python tools/magictryon_masks.py <frames dir> <out dir> --category dresses           # env: magictryon
python tools/magictryon_run.py --video ... --mask ... --agnostic ... --densepose ... \
    --cloth cloth.png --cloth-line line.png --caption "The garment is ..." --out result.mp4

# Method B (pick a crop that holds the person in every frame: python tools/person_extent.py video.mp4, env: rtv)
python tools/fashn_run.py --person <front frame> --garment photo.png --type model --out dressed.png      # env: fashn
python tools/animate2_run.py --image dressed_592x1024.png --driving drive_24fps.mp4 \
    --prompt "人物外观描述：... 背景描述：..." --out result.mp4                                   # env: vtongen

# Both side by side
python tools/side_by_side.py compare.mp4 "Original=..." "A=..." "B=..."
```

### MiniMax H3 (the method in use since 2026-11-26)

Method B's dressed picture, animated by MiniMax H3 on the team's ComfyUI server (https://your-comfyui-server.example, an RTX
PRO 6000) instead of Wan-Animate-2 on our GPU: about 4.5 minutes per 5 seconds of video at 832x1024, against
about 11 minutes per 3.4 seconds with Wan here. The person's moves come from a stick-figure pose video. The
ComfyUI login is read from a private file outside the project, named in `COMFY_AUTH_FILE`.

```bash
python tools/pose_video.py red_robe/inputs/routine_24fps.mp4 red_robe/minimax/pose_routine_704x864.mp4 --threads 8  # env: fashn
python tools/facing.py red_robe/inputs/routine_24fps.mp4 red_robe/minimax/facing.json --every 4                     # env: fashn
COMFY_AUTH_FILE=<login file> python3 tools/minimax_chain.py \
    --pose-video red_robe/minimax/pose_routine_704x864.mp4 --real-video red_robe/inputs/routine_24fps.mp4 \
    --facing red_robe/minimax/facing.json \
    --anchor-frame 300 --anchor-image red_robe/minimax/first_frame_12.5s_832x1024.png \
    --ref red_robe/fashn/robe_front_12.5s_sharp_704x864.png --ref red_robe/minimax/garment_robe_only.png \
    --prompt-file red_robe/minimax/prompt_chain.txt --work red_robe/minimax/chain --seed 142       # system python3
```

- A chain of 5-second clips (MiniMax H3 makes at most 15 seconds at once), forwards and backwards from the frame
  FASHN dressed; each clip starts from the last frame of the one before. Run the same command again to continue
  after the last finished clip. Result: `red_robe/minimax/chain/frames/` and `robe_routine_minimax.mp4`.
- MiniMax H3 darkens each clip unevenly (carpet more than wall). A first version corrected the light evenly; over
  5 clips a bright patch grew on the wall and the robe and framing drifted (`chain/discarded_v1/`). The chain now
  matches each frame's light to the real video's room with a smooth light map (see the top of `minimax_chain.py`).
- A stick-figure pose video looks almost the same from the front and the back: with one general prompt, MiniMax
  turned her the wrong way in a clip (`chain/discarded_v2/`). `facing.py` finds which way she faces in the real
  video (from the shoulders), and each clip's prompt gets timed lines ("[2.3s-2.8s] She is in profile, facing the
  right side of the frame."). Checked with `facing.py` on the results: 87-97% of frames face the same way as in
  the real video (the rest are mid-turn).
- `garment_robe_only.png`: the garment photo with its transparent area made light grey and cut to the robe (no
  turban, no boots), so MiniMax does not copy them. `prompt_chain.txt`: MiniMax's prompt style (scene, timed
  action, camera, audio, negative), with `<Picture 1>` / `<Picture 2>` for the reference pictures.

## From the training video to the garment's own model (full body)

RTV's live try-on already handles long garments (its `coat` and `han` models: `VITON/viton_fullbody_seq.py`,
a 3:4 crop around the whole body, a recurrent pix2pixHD), but RTV publishes only its upper-body training code.
These scripts add the full-body half, using RTV's own models, losses and preparation of the frames:

```bash
# Garment masks for every frame (FASHN human parser: top, dress, skirt, pants, belt, scarf)     # env: vtongen
python tools/garment_masks.py red_robe/video/robe_routine_frames red_robe/masks
# Body model drawing, DensePose and joints per frame, as RTV's full-body try-on computes them  # env: rtv
python tools/fullbody_dataset.py red_robe/video/robe_routine_frames red_robe/masks red_robe/dataset
# Training (runs of 8 consecutive frames for the recurrent model; --continue resumes)          # env: rtv
python tools/train_fullbody.py --data red_robe/dataset --name red_robe_seq_576 --out red_robe/model \
    --height 576 --width 432
# Try-on of a model on any video, input and result side by side (model in RTV/rtv_ckpts/<name>/)  # env: rtv
python tools/tryon_video.py ../data/rtv_example/example_input.mp4 red_robe_seq_576 tryon.mp4 --crop 576x432
```

- The masks are the parser's garment probability, cut at 0.2 and 0.8 with a ramp between: the parser is never
  fully sure (about 0.08 on the background, 0.95 on the garment). Hands in front of the garment are left out,
  as they should be: in live use the person's own hand stays visible.
- `fullbody_data.py` (used by the training) prepares each frame exactly as RTV's try-on prepares a camera frame:
  the crop from the body model's joints, smoothed over the video like RTV's live crop; the body drawing's
  channels reversed; nearest-neighbour warping for the body drawing and DensePose. The mask target follows
  RTV's convention (0 to 1), so a model trained here runs in RTV's code and in the live server unchanged.
- Crop size and detail: the live server works on 576x1024 frames. RTV's full-body crop is 1.4 times the
  distance from the head to the feet, so a 576x432 crop draws the garment at about 60% of the screen's
  resolution (then enlarged 1.7x); a 1024x768 crop draws it at about the screen's resolution. Larger crops
  cost speed.

### Paired training: inputs from the real video (since 2026-11-28; use this)

Trained on inputs computed from the AI-made video, where the person already wears the garment, the first red robe
model learned the robe's width from that body's outline; live, a person in their own clothes has a narrower
outline, and the robe came out narrow, tube-like, with holes at the hem (`red_robe/minimax/diagnosis/`: outline
overlap with the MiniMax robe 0.79 with inputs from the real video, 0.89 with inputs from the robe video). The
AI-made video copies the real one frame by frame, so the inputs can come from the real video instead, exactly as a
live camera sees a person:

```bash
# Inputs from the real video (576x1024 like the live server, with the fast input settings), targets from the
# AI-made video moved onto the real person (scale + shift fitted on torso joints, smoothed); frames whose arms
# differ too much (MiniMax did not copy that pose) are left out of training                             # env: rtv
python tools/paired_dataset.py --real-video red_robe/inputs/routine_24fps.mp4 --frames red_robe/minimax/chain/frames \
    --masks red_robe/minimax/masks --body red_robe/minimax/dataset/body.npz --out red_robe/minimax/dataset_paired --fast-inputs
# Training (here: starting from the first robe model's weights, copied into the new model's folder first)
python tools/train_fullbody.py --data red_robe/minimax/dataset_paired --name red_robe_paired_576 --out red_robe/minimax/model \
    --height 576 --width 432 --seq-len 8 --bf16 --workers 8 --epochs 12 --epochs-decay 12 --continue
# A TensorRT engine of the trained model for the live server (rtv_ckpts/<name>/trt_step_576x432_fp16.engine)
cd ../RTV && python live_trt.py red_robe_paired_576
```

- For the red robe: torso joints fit to 0.65% of the body's height after the alignment (median); 216 of 2136 frames
  left out for the arms (elbow or wrist more than 12% of the body's height apart).
- `--fast-inputs`: BEV's network in bfloat16 and DensePose at the frame's size in bfloat16 (RTV enlarges the frame
  to 750x1333): 49 -> 25 ms for DensePose, 17 -> 12 ms for BEV. The live server uses the same settings for these
  models (`FAST_INPUT_GARMENTS` in `RTV/live_server.py`), so training and live inputs match.
- Then add the model to `CATALOG`, `OWN_GARMENTS` and `FAST_INPUT_GARMENTS` in `RTV/live_server.py`, link its folder
  into `RTV/rtv_ckpts/`, and build its TensorRT engine.
- `tools/live_video.py` runs a video through the running live server with one garment and saves what a person would
  see live, for side-by-side comparisons on the same input.

**Without DensePose (`--mesh-parts`, since 2026-11-28; the fastest live).** The network's second input, the
simplified DensePose (body white, each arm's upper arm, forearm and hand in its own colour), can be drawn from the
body model instead (`RTV/live_inputs.BodyParts`: the SMPL mesh coloured by its bones, 2 ms instead of DensePose's
25 + 7 ms). Its overlap with DensePose's on RTV's example video: body 0.74, arm parts 0.37-0.54 (DensePose follows
the clothes' outline, the body model the body). A model trained on it needs no DensePose live (`MESH_INPUT_GARMENTS`
in `RTV/live_server.py`):

```bash
python tools/paired_dataset.py ... --out red_robe/minimax/dataset_mesh --fast-inputs --mesh-parts   # writes ssdp/, no iuv/
python tools/train_fullbody.py --data red_robe/minimax/dataset_mesh --name red_robe_mesh_576 ...      # as above
```

The red robe's (`red_robe_mesh_576`, key 3 live) was fine-tuned from `red_robe_paired_576` for 6 + 6 epochs
(`red_robe/minimax/run_training_mesh.sh`, 1 hour).

**Inputs from the AI video itself (`tools/self_dataset.py`, 2026-11-30).** With the body parts drawn from the body
model, the inputs no longer show the outline of what the person wears (BEV runs with the body shape fixed: RTV's
`fix_body`), so inputs and targets can be the same AI-made frames and line up exactly (the pairs above are off by
about 4% of the body's height). `red_robe_self_576` (key 4) was trained so: NOT sharper. Measured: the network
memorises its 2136 training frames: sharp on those exact inputs, blurred on the same moves seen on another person
(the live case); neither the crop size (576x432 can show the embroidery sharp) nor the misalignment is the main cause.

**The garment's texture on the body model (`tools/texture_dataset.py`, 2026-11-30, key 5).** A third input picture:
the robe's colours baked onto the body model's surface (from the AI video: per surface point the most frontal view)
and drawn in each frame's pose, so the network gets the embroidery already in place instead of remembering it:

```bash
python tools/self_dataset.py --frames red_robe/minimax/chain/frames --masks red_robe/minimax/masks \
    --out red_robe/minimax/dataset_self                                                     # 2 min    env: rtv
python tools/texture_dataset.py --data red_robe/minimax/dataset_self \
    --texture red_robe/minimax/texture/robe_texture.png                                    # 3 min, writes tex/
# train_fullbody.py sees "tex" in info.json and builds a 9-channel network. To start from a 6-channel model, widen
# its first layers with the new channels' weights at 0 (it then draws exactly as before; see run_training_tex.sh)
# Live: copy the texture to the model folder as garment_texture.png (RTV/live_texture.py, RTV/LIVE.md)
```

**Cleaner targets and a skip path (`tools/clean_targets.py`, `train_fullbody.py --skip`, 2026-11-30).** Seen live
on key 5: holes in the robe where the body model's hands were (the garment masks leave hands out, so the network
learnt to cut them out) and a light rim (the AI video's white wall blended into the robe's soft edge).
`clean_targets.py` writes a dataset whose targets have the robe going on behind hands in front of the body model
(torso, arms, legs; colours from the robe around them), no hands elsewhere, and the robe's colours at its outer edge.
`--skip` gives the generator two full-size layers that also see the input pictures (RNNSkipGenerator), so the
texture's fine detail need not pass through the network's 1/8-size middle; `--init-from` starts it from a trained
model, exactly equal to it at first:

```bash
python tools/clean_targets.py --data red_robe/minimax/dataset_self --out red_robe/minimax/dataset_clean  # 5 min  env: rtv
python tools/train_fullbody.py --data red_robe/minimax/dataset_clean --name red_robe_skip_576 --out red_robe/minimax/model \
    --skip --drop-vm 0.25 --init-from red_robe/minimax/model/red_robe_tex_576 ...   # see red_robe/minimax/run_training_skip.sh
```

`tools/export_parser.py` (env `vtongen`) saves the FASHN human parser for the live server (RTV/live_parser.py).

`tools/pause_while_live.sh '<pattern of the training command>' <training log> <its own log>` pauses a training
(SIGSTOP) while someone uses the live try-on and lets it go on 60 s after they stop, so trainings can run while the
user tests (`red_robe/minimax/run_training_self.sh`, `run_training_tex.sh` and their `after_training_*.sh`).

## The cut-out garment's pictures (key 7, since 2026-12-03)

Key 7 of the live try-on (`RTV/live_puppet.py`, see `RTV/LIVE.md`) needs no training: it bends the robe's own pictures onto
the person. They are in `red_robe/puppet/`:

- `front/`: the parts of the front, cut out of the 4K garment photo: trunk, two red over-sleeves, two lilac sleeves
  (`puppet_front.py`; the lines where hands, shoes and sleeve ends are were drawn by hand on this photo), and `views.npz`.
- `views/`: 24 pictures of the trunk, one for every 15 degrees of turn, from the AI video (`puppet_views.py`): the upper part
  from one turn, belt and skirt from another one in which the arms are out of the way. Colours matched to the photo.
- `puppet_views_bake.py` brings the 24 pictures into the front picture's rows and writes `front/views.npz`.
- Then copy `front/` to `RTV/assets/puppets/red_robe/` and pick the garment again in the live page (a new server start is
  needed if it was already loaded).

```bash
P=~/miniconda3/envs/rtv/bin/python
$P tools/puppet_front.py                  # front parts from the photo
$P tools/puppet_views.py                  # 24 side and back pictures from the AI video (2 minutes, CPU)
$P tools/puppet_views_bake.py --sheet     # into the front picture's rows
cp red_robe/puppet/front/* ../RTV/assets/puppets/red_robe/
cd ../RTV                                 # checks (they use the GPU: not while somebody uses the live page)
$P ../gen/tools/puppet_video.py <video> out.mp4 --side     # one video
$P ../gen/tools/puppet_people.py <out folder>              # many short clips of different people
$P ../gen/tools/tryon_bench.py <out folder> --video        # the fixed pass/fail test, key 6 against key 7 (10 minutes)
```

`tryon_bench.py`'s limits are fixed (see its header): use the same ones for every new version, so that "better" is measured
and not felt. Result of 2026-12-03 on 35 clips (key 6 / key 7): shoulder width right in 34% / 97% of the frames, body not
covered 9.6% / 1.8%, finest pattern detail 1 / 14, limits kept 4 of 11 / 9 of 13. The clips of people are in
`data/test_people` (for tests only, see the README there). Report with pictures: `red_robe/puppet/page/` (pages server,
port 8780: `red_robe_key7/`).

## Key 8: a network learns from an AI try-on model how the robe sits (since 2026-12-03)

Key 7 sizes the robe by rules; key 8 (`RTV/live_ai.py`, see `RTV/LIVE.md`) lets a small network decide size, outline,
folds and light, and keeps key 7's sharp pictures. It learnt from an AI try-on model (FASHN VTON 1.5, too slow for live:
5-10 s per picture) that dressed thousands of different people in the robe.

- People: Open Images photos (CC BY), one large upright adult each (`ai_people_pick.py`, `ai_people_fetch.py`,
  `ai_people_crops.py`: 576 x 1024 crops like the page sends). Photos that may show children are left out, by the
  dataset's own labels (`ai_people_adults.py`) and by CLIP (`ai_people_clip.py`): 2,809 left. They stay on this machine.
- People seen turned (2026-12-10, the turning plan's task 2): 907 more pictures cut from free Mixkit clips
  (`ai_people_video_*.py`, see `data/train_people/video/README.md`): 322 half-turned, 307 from the side, 278 from behind,
  from 264 clips, never from a test clip, every picture looked at. Same `crops/` folder, listed in `crops_video.jsonl`.
- The teacher dresses them (`ai_teacher.py`, env `fashn`; restartable, about 8 s per picture with other GPU work):
  front photo for people seen from the front or side, the AI video's back view for people seen from behind.
- `ai_prep.py` (env `rtv`, `--watch 120` follows the teacher): what the live system sees (camera, key 7's two layers,
  parser classes, joints, turn) and the teacher's picture, at 288 x 512, with checks; pictures where the teacher went
  wrong are left out in training (about 13%). 4% of the people are kept for tests (never trained on).
- `key8_train.py`: the training (8.3 hours for the network in use: `out/key8/n3/final.pt`). It pauses while somebody uses
  the live page if started with `tools/pause_while_live.sh`.
- Checks: `key8_eval.py` (outline against the teacher on the test people; n3: overlap 0.894, key 7 0.852),
  `key8_clips.py` (test clips of people, key 7 against key 8, steadiness), `key8_stress.py` (the engine beside other GPU
  work: must not freeze), `key8_graph_check.py` (the server's CUDA graph against the steps one by one).
- Into the live server: `cd ../RTV && python live_ai.py build ../gen/out/key8/<name>/final.pt` (engine and `net.pt` in
  `RTV/assets/ai_robe/`), then restart the server.

```bash
P=~/miniconda3/envs/rtv/bin/python
~/miniconda3/envs/fashn/bin/python -u tools/ai_teacher.py                  # the teacher (hours; restartable)
(cd ../RTV && $P -u ../gen/tools/ai_prep.py --watch 120)                     # training data, follows the teacher
$P -u tools/key8_train.py n4 --hours 8 --batch 4 --pairs 1 --lr 2e-4 --from out/key8/n3/final.pt
$P tools/key8_eval.py out/key8/n4/last.pt                                   # outline against the teacher
(cd ../RTV && $P live_ai.py build ../gen/out/key8/n4/final.pt && $P ../gen/tools/key8_stress.py assets/ai_robe/net_fp16.engine)
```

## Running the 14B models on this GPU

The A6000 has 48 GB, of which about 37 GB is ours (other people's programs use about 10 GB). Both models
were written for 80 GB GPUs; the run scripts change how memory is used, not the settings or the maths. The
docstrings at the top of `magictryon_run.py` and `animate2_run.py` list every change. In short:

- Weights are stored in 8-bit (FP8) and computed in 16-bit (BF16).
- RoPE (the position encoding) is computed in 32-bit, a slice at a time. Both original versions compute it in
  64-bit with several full-size copies; at 592x1024 that alone needed about 12 GB and was the first crash.
- MagicTryOn: the negative and positive prompt halves go through the model one after the other (same result,
  half the working memory). Peak: about 27 GB; about 3.5 min per step at 129 frames.
- Wan-Animate-2: the cache of the driving video (about 41 GB) is kept in system RAM, except for the first 3
  layers; the text encoder is unloaded after use. Each block frees its temporary tensors as soon as they are
  used and runs its per-token parts on slices of 16384 tokens (`LowMemoryBlocks`): the original keeps about
  7 GB of temporaries alive per block, which does not fit here. Checked at full size with the first 4 layers
  of the real model: without the slices the frames are bit-for-bit the same as with the original code; with
  them they differ by 0.2/255 on average (rounding). Expected peak: about 28 GB; about 1 min per step.
- Each segment's frames are saved as soon as it is decoded, and a stopped run continues after the last saved
  segment (`SegmentStore`; random noise is still drawn for the skipped segments). Checked with 4 real layers
  and 3 segments: the frames are bit-for-bit the same as the pipeline's own output, with or without a stop.
  The pipeline's own code also keeps every decoded segment on the GPU (about 0.3 GB each, 8 GB for 89 s).
- The pipeline turns the whole driving video into float32 on the GPU before the first segment: 1.6 GB for
  8 s, but 15.8 GB for 89 s at 704x864, and up to three float32 copies in system RAM while it is made. The
  first 89 s run (2026-11-24) was stopped by Linux for that (out of RAM, 52.5 GiB). `LazyDrivingVideo` keeps
  the video as 8-bit frames in RAM (3.6 GiB for 89 s) and converts one segment at a time with the pipeline's
  own operations and memory layout. The layout matters: with a channels-last layout, CLIP and the VAE use
  other GPU kernels, and the frames differed by up to 5/255. Checked with 4 real layers on the 8 s clip:
  the frames are bit-for-bit the same as the original pipeline's, with and without `SegmentStore`.
- At start-up the script checks free GPU memory and free RAM and may change `--gpu-cache-layers` (it logs
  why); it logs this run's RAM and the free RAM at every step.
- System RAM is shared too (110 GiB). With 37 layers of cache in RAM, a Wan-Animate-2 run holds about 44 GiB;
  on 2026-11-23 another developer's `rdworker.py` held about 49 GiB, which left about 8.5 GiB free and swap
  full. Both run scripts set their `oom_score_adj` to 1000, so if RAM runs out Linux stops our run, not
  someone else's program. More cache layers on the GPU (`--gpu-cache-layers`, about 0.95 GiB each) means less
  RAM; at 3 layers the GPU peak was 28.7 GiB (1.6 GB of it the whole 8 s video), so a few more fit. The
  89 s run uses 8 layers: about 32 GiB GPU peak; the process holds about 45 GiB of RAM while it works (30 GiB
  of it the cache of 32 layers, made again for each segment).
- `oom_score_adj` is not enough. On 2026-11-24 at about 06:49 the server ran out of RAM during segment 10 (our
  run held 45 GiB; other programs had grown), and Linux did not stop any program: the machine froze and was
  restarted at 06:58. So `animate2_run.py` now stops itself with exit code 75 if available RAM falls below
  5 GiB (checked every second), or if a new segment's cache would not fit with 7 GiB to spare (checked before
  each segment, so no work is lost). `red_robe/run_video.sh` then waits until 55 GiB is free and starts again.

Problems found on the way (all handled in the scripts):

- MagicTryOn's pipeline fails with any step callback (`prompt_embeds_2` is undefined): do not pass
  `callback_on_step_end`.
- The Wan-Animate-2 weights on Hugging Face use older layer names than the current diffusers pull request
  (`to_q`, `add_k_proj`, ... instead of `q`, `k_img`, ...). `from_pretrained` then loads almost nothing and the
  model fails when moved to the GPU; `animate2_run.py` renames them while loading.
- Wan-Animate-2 calls the flash-attn package, which is not installed: replaced by PyTorch's own attention.
- The Wan-Animate-2 pipeline reads the driving video with the `decord` package (now in `setup/install_envs.sh`).
- Its in-context attention is compiled by PyTorch; the default compile settings need more GPU shared memory
  than an A6000 has, so keep `mode="max-autotune"` (the authors' choice; it skips settings that do not fit).
- FASHN: give it the original garment photo with `--type model`. The cut-out garment with `--type flat-lay`
  turned the long robe into a short tunic. For the picture that method B animates, use a frame where the
  person faces the camera with arms down (frame 25 of this clip), so the front of the garment is shown.

## Licences

All of this is for research (a university project). MagicTryOn is CC BY-NC-SA 4.0. FASHN VTON 1.5 is
Apache 2.0, but its human parser carries NVIDIA's SegFormer licence (research and evaluation only).
Wan-Animate-2 is Apache 2.0. RTV allows non-commercial use only. MiniMax H3 has the MiniMax H3 Community
License; the team's managers handle its terms.
