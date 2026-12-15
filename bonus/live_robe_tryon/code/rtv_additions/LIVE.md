# Live try-on in the browser

RTV's own demos (`rtl_demo.py`, `demo.py`) need a webcam and a monitor attached to the GPU
machine. `live_server.py` runs RTV on this headless GPU server instead. Your browser captures the
webcam, streams the frames here over a WebSocket, and shows the try-on frames that come back.

## Start and stop the server (on the GPU server)

```bash
cd ~/projects/VTON-advanced/RTV
tmux new-session -d -s rtv-live "./start_live.sh 2>&1 | tee live_server.log"   # start
tmux attach -t rtv-live          # watch the log (detach again with Ctrl-b, then d)
tmux kill-session -t rtv-live    # stop
```

The models are ready about 5 s after start. Frames are slower for the next ~15 s while RTV
preloads every garment into RAM. While running, the server holds about 3.6 GB of GPU memory,
plus about 2 GB once a full-body garment (red robe, coat, han) has been used.

## Connect (on the computer with the webcam)

Browsers allow camera access only on `https://` pages or on `http://localhost`, so connect
through an SSH tunnel. In a terminal (PowerShell works on Windows), run this and leave it open:

```bash
ssh -N -L 8765:127.0.0.1:8765 user@SERVER_IP
```

Then open **http://localhost:8765** in Chrome, Edge or Firefox and press **Start camera**.
In VS Code Remote-SSH you can forward port 8765 in the Ports panel instead (a little slower than the plain tunnel).

Without SSH: `./start_live.sh --host 0.0.0.0 --https` serves `https://SERVER_IP:8765` on
the network with a self-signed certificate (accept the browser warning once).

## Using it

- Keys `0`–`9` pick a garment (`0` = none) and `F` toggles full screen (also while a check box or the slider has the
  keyboard; not while a menu has it). Key `7` is the red robe without a network, the
  **cut-out robe** (2026-12-03, see below): the right size, never see-through, the sharpest. Use this one; `1`–`6`
  are kept to compare. Keys `1`–`6` are our own red robe drawn by networks,
  trained on the MiniMax H3 video in `gen/red_robe/minimax`: `1` the first model (`red_robe_minimax_576`), `2` trained
  on pairs, inputs from the real video (`red_robe_paired_576`), `3` the same with the body parts drawn from the body
  model instead of DensePose: the fastest (`red_robe_mesh_576`), `4` trained on the AI video itself, inputs and
  targets lined up exactly (`red_robe_self_576`; not sharper than `3`), `5` with a third input picture, the robe's
  texture baked onto the body model (`red_robe_tex_576`, see below), `6` the same retrained on cleaned targets with a
  skip path for the texture's detail (`red_robe_skip_576`, 2026-11-30: no holes around hands, no light rim, a little
  sharper; the best of these six). Key `1` is picked when the page starts.
- Stand 1.5–2 m from the camera with your head and upper body in the frame. `red robe`, `coat` and
  `han` are full-body garments: show your whole body, head to feet.
- The picture is cropped to a centred 9:16 portrait, as RTV expects. If your camera is mounted
  sideways (like the RTV authors'), set Rotate.
- RTV's own garments are drawn over your clothes rather than replacing them, so fitted, plain clothing looks best
  with them. Our garments (keys `1`–`7`) hide your own clothes where the garment does not cover them and show your
  real hands and face in front of it ("Hide my own clothes", on by default; see below). The background behind you is
  learnt from the frames: step out of the camera's view for 2 seconds once and it is exact, otherwise the parts never
  seen are filled smoothly from around them.
- The server works for one browser window at a time (since 2026-11-28): when another window or tab starts its
  camera, the first one stops and says so ("Opened in another window"; its button takes the stream back). Two
  windows used to share the GPU (half the frames each) and the garment, and the full-body garments' memory of
  earlier frames mixed the two people: a second, ghost-like garment where the other person stood. A new window, or
  a pause in frames of more than 1 s, also clears that memory.
- Test clients (`migrate/live_speed_test.py`, `gen/tools/live_video.py`) connect as `ws?test=1`: they never take
  the stream from a person's window (their frames come back empty meanwhile), and a person's window always takes it
  from them (since 2026-11-30).
- The page keeps 4 frames on the way to the server and back (5 with "Higher frame rate": on a slow connection a few
  more frames per second, a little more delay).
- The line under the three numbers shows the speeds (since 2026-12-03), for example `camera 15/s (1280×720) · sent
  14/s · shown 14/s · delay 140 ms · JPEG 8 ms`. "camera": how many pictures per second the webcam really gives (left
  out if the browser cannot count them). "sent": pictures sent to the server per second. "shown": results shown per
  second. "delay": the time from sending a picture to showing its result. "JPEG": the time the browser needs to make a
  picture ready for sending. A slow webcam does not lower "sent": the page then sends the same picture twice.
- What limits the speed? Compare "sent" with these three numbers, in this order. The first one close to it is the limit
  (checked on 2026-12-03 with the page's own script, a test server and 10 different settings):
  1. 1000 / the slowest step in the server's log line (34 ms: 29 per second): the server is the limit.
  2. 1000 / "JPEG" (50 ms: 20 per second): the browser's JPEG making is the limit.
  3. frames on the way (4; 5 with "Higher frame rate") × 1000 / ("JPEG" + "delay") (4 × 1000 / 160: 25 per second): the
     number of frames on the way is the limit. One more helps, as long as the delay does not grow with it.
- "Record 10 s" (since 2026-12-03) saves pictures of a problem for the developer: the camera pictures exactly as
  received, the results exactly as sent back, and `frames.json` with the times, the garment and the stage times of
  each frame. They go to `RTV/recordings/<date-time>/` (`in_00000.jpg`, `out_00000.jpg`, ...). A window records only
  its own frames, only after its button is pressed, for 10 s or until it is pressed again, 400 frames at most. No web
  server shows this folder, only this account can read it, git ignores it and `migrate/copy_to.sh` does not copy it. It
  may hold 2 GB, and 5 GB of the disk stay free; after that the server refuses new recordings, so delete old ones. If
  the server is killed during a recording, the list is in `frames.jsonl` instead of `frames.json`. The button appears
  only if the server's status says `"record": true`. Messages: the page sends `{"type": "record", "on": true}` (or
  `false`), the server answers with `"on"` and, at the end, with `"frames"` and `"folder"`.
- A recording also tells how long a frame is outside the server (network and page): `received` of frame k + 4 minus
  `sent` of frame k (k + 5 with 5 frames on the way; `"page"` in `frames.json` says how many, and the page's speeds).

## Speed

Frames per second and delay per frame on this server (RTX A6000 in a KVM VM), one frame at a
time. "As shipped" was timed inside one Python process. The right column was timed through the
WebSocket from this machine, so your network's round trip comes on top.

| | RTV as shipped | `live_server.py` |
|---|---|---|
| tops (keys 2–7) | 5.6 FPS, 180 ms | 9.5 FPS, 105 ms |
| coat, han (keys 8–9) | 5.0 FPS, 200 ms | 8.2 FPS, 120 ms |

On the new server (SERVER_IP, RTX A6000 used by us only, 2026-11-28), measured with
`migrate/live_speed_test.py`: red robe 9.5 FPS (110 ms), coat 10.6 FPS (100 ms). After `fast_ssdp` (RTV's
simplified DensePose as a lookup table: same output, 21 -> 2 ms), our garments' network in bfloat16 (as
trained) and a faster `live_compose.clean_overlay`: red robe 11.7 FPS (89 ms), coat 11.1 FPS (95 ms). The page
then kept 2 frames in flight (3 with "Higher frame rate"; it was 1 and 2; since 2026-12-03 4 and 5): with 1, the server
waited idle during each network round trip. A third frame adds nothing now: the GPU itself is the limit (per frame,
measured one step at a time: DensePose 55 ms, BEV 33 ms, robe network 18 ms in bfloat16).

`--garments robe,coat` offers only those garments. RTV keeps every tight garment's network in RAM (about
0.7 GB each, 4 GB for all six), so with little RAM start the server with only the garments you need.

The red robe runs as fast as coat (same network). On 2026-11-27, while another developer's
training kept the GPU busy (100%), both ran at about 4.8 FPS (206 ms) instead of 8.2.

Each frame goes through a chain of steps, one after another: BEV, rendering the measurement
garment, DensePose, the garment network, and compositing. Much of each step's time is Python and
kernel-launch overhead, not arithmetic: CUDA graphs on BEV and the DensePose backbone alone took
a frame from 180 to 124 ms, while FP16 gained nothing. While streaming, RTV keeps the GPU running
kernels about 60% of the time. Other jobs on the GPU only slow RTV down while they compute. On
2026-11-23 they held 14 GB but used no GPU time.

`live_speedups.py` cuts the overhead with CUDA graphs, DensePose running in parallel with BEV,
cached anchors, and vectorised post-processing. Its output differs from RTV's no more than two
runs of unmodified RTV differ from each other. Options:

- `--original`: run RTV exactly as shipped, with no speedups.
- `--densepose-native`: run DensePose at the frame's own resolution instead of enlarging it
  first. In-process this saved ~20 ms per frame one at a time, but nothing with frames queued.
  It also changes the garment outline by more than the run-to-run noise, so it is off by
  default.

## Optional: two workers

`live_server_workers.py` runs two worker processes, each with its own copy of the models, that
take turns on frames. Its page, `live_web/index_workers.html`, keeps one frame in flight per
worker. Start it with `RTV_LIVE_SERVER=live_server_workers.py ./start_live.sh`
(`--workers N` changes the count). Each worker holds about 3.6 GB of GPU memory and 6 GB of RAM.

Measured here on 2026-11-23, with replies sent back in the order the frames arrived:

| | `live_server.py` | two workers |
|---|---|---|
| tops, clean video | 9.3 FPS, 105 ms | 12.6 FPS, 150 ms |
| tops, every 3rd frame shows nobody | 7.7 frames with the person/s | 8.6 frames with the person/s |
| coat, han | 8.2 FPS | the same (their frames must stay in order, so one worker) |

The first version replied as soon as each worker finished. Frames that finish quickly, such as
ones where the models find nobody, overtook slower ones, and the page discarded the late frames,
which are the ones with the garment on them. In real use it showed fewer frames than one worker
(6.3 vs 7.6 per second in the test above). A third worker, or NVIDIA MPS, added at most ~1.5 FPS:
with two workers the GPU itself is the limit.

## Measured speeds (2026-11-28 and 2026-11-30, free GPU, `migrate/live_speed_test.py`, 2 frames in flight)

| garment | frames per second | server time per frame |
|---|---|---|
| cut-out robe, key 7 (2026-12-03 evening; 4 in flight, 60 ms outside the server) | 22–27 (5 in flight: 25–28) | 141–175 ms (with the 60 ms outside) |
| AI robe, key 8 (2026-12-04; close webcam video, 4 in flight, 60 ms outside; key 7 there: 24.4) | 21.2 | 189 ms (with the 60 ms outside) |
| sharper robe, key 6, own clothes hidden (3 in flight, live server) | 22.9 | 92 ms |
| textured robe, key 5, own clothes hidden (3 in flight; test server 23.4) | 23.0 | 91 ms |
| fast robe, key 3 (`red_robe_mesh_576`) | 27.1 (27.7 with 3 in flight) | 71 ms |
| newest robe, key 4 (`red_robe_self_576`) | 26.9 | 70 ms |
| textured robe, key 5 (`red_robe_tex_576`) | 25.8 | 76 ms |
| new robe, key 2 (DensePose) | 18.9 | 92 ms |
| first robe, key 1 | 12.6 | 134 ms |
| coat | 11.5 | 90 ms |

The user saw 20–24 FPS with key 3 through the SSH tunnel (2026-11-30: "very good"). What made it: two threads per
frame for our garments (`TryOnEngine.prepare` on the GPU thread: BEV, drawings; `finish` on a second thread: network,
blending, JPEG), no DensePose for garments trained with body parts drawn from the body model
(`MESH_INPUT_GARMENTS`), and two BEV fixes with identical output (`live_speedups.unwrap_bev`: no DataParallel check
of every weight per call; `fast_smpl_chain`: no GPU wait at each of the 23 joints).

## Our own garments: faster inputs and TensorRT (2026-11-28)

- `FAST_INPUT_GARMENTS` (`robe2`, key 2): BEV's network in bfloat16 and DensePose at the frame's size in bfloat16
  (`live_speedups.bev_bfloat16`, `DensePoseModes`). They change the inputs a little, so only models trained on
  inputs made the same way get them (`gen/tools/paired_dataset.py --fast-inputs`). DensePose is shared: it
  switches setting with the selected garment (a switch waits for a DensePose run in progress).
- TensorRT: if `rtv_ckpts/<model>/trt_step_576x432_fp16.engine` exists (`python live_trt.py <model>`, a few
  minutes), our garments run their network on it: about a third faster than PyTorch in bfloat16, colours within
  0.02 of 255 of float32. TensorRT 10.3 is installed in the `rtv` environment without dependencies
  (`pip install --no-deps tensorrt-cu12-libs==10.3.0 tensorrt-cu12-bindings==10.3.0 onnx==1.16.2`; module
  `tensorrt_bindings`). On Ubuntu 26.04 (glibc 2.43) its builder library needs its "executable stack" flag
  cleared (it does not need one): see `migrate/MIGRATION.md`.
- An engine is built for one GPU model and TensorRT version: build it again after a move to another GPU.

## Garment texture on the body model (2026-11-30, key 5)

Our robe models drew the embroidery from pictures of the body model only, so they had to remember where every bit of
it goes in every pose: sharp on their training frames, blurred on any pose seen even slightly differently (a live
camera). A garment whose checkpoint folder has `garment_texture.png` gets a third input picture: the body model drawn
with that texture in the live pose (`live_texture.BodyTexture`; 9 input channels instead of 6; about 3 ms more per
frame). The texture is baked from the AI video by `gen/tools/texture_dataset.py`: the body model drawn with UV codes
(RTV's renderer samples textures exactly, GL_NEAREST) tells for each pixel which point of the body's surface it shows,
and per point the most frontal view's colour is kept. `RTV_NO_MEMORY=robe3,...` (environment) clears those garments'
network memory before every frame (a test: sharper on training frames, but more flicker on real video).

## The cut-out robe: no network draws it (key 7, 2026-12-03)

Keys `1`–`6` had three faults that more training did not cure: the network never sees how wide the person is (RTV's body
model gives everyone the same body), so the robe was too narrow; what it left uncovered was painted with a guessed
background, so the real body looked see-through; and it cannot place the fine pattern, so the pattern was blurred. Key 7
works like a paper doll instead (`live_puppet.py`). The robe's own pictures are bent onto the person in every frame:
the front from the 4K garment photo, sides and back from the AI video (24 pictures, one for every 15 degrees of turn).

- What it needs to know about the person: the joints in the camera picture (`live_pose.py`: DWPose as a TensorRT engine,
  `assets/pose/`), the person's outline (the human parser), the turn angle and which arm is in front (BEV, every second
  frame, in a thread of its own; the turn angle is checked against the joints).
- Size: first the shoulders' width and the torso's length in the picture; then, row by row, the robe is widened until it
  covers the person's outline (up to 1.35 times at once, up to 1.6 times slowly: loose clothes; sleeves 1.45 times).
  Both are smoothed over time. If the hips or one shoulder are outside the picture, the size comes from the parts that
  are seen. Beside a second head the robe only gets wider than 1.35 where both sides are wide (else it is the other
  person). The page's slider "Robe width" (80-130%, `Fitter.wide_by`, server option `wide`) changes the width by hand.
- The robe is drawn fully opaque, with OpenGL (EGL, no screen needed). Own clothes are hidden only where they still stick
  out; the learnt background is shown there. The real head and hands lie on top (`live_edges.py` cleans the edges of
  hair and hands: C code, compiled by gcc at the first start, kept in `__pycache__`). `live_light.py` matches the robe to
  the room's light.
- Somebody standing beside the wearer keeps their clothes: below a second head nothing is hidden.
- Hands: the cuff never covers the palm and fingers that the joint detector found (`RobePlacer.cuffs`). Near the camera
  (shoulders wider than 0.85 of the picture) with a hand in view, the parser looks a second time at a smaller picture,
  because it misses big hands (`LivePuppet.near_hands`, `Parser.hands`; about 8 ms, only then).
- Both elbows and both wrists found at the same places: one of these arms is outside the picture, the surer one counts.
- At a table or desk the robe ends at its edge (`cut_at_desk`). When the light goes on or off, the robe follows within
  2 to 3 frames (`live_light.py`, `jump`).
- Nobody in the picture: the camera picture is shown as it is. After one second without a person everything learnt about
  the size starts afresh, also when somebody is suddenly at another place (the next person). If only the joints are lost,
  the last ones are used for up to 3 frames (`steady`). At the picture's left or right border the robe waits for three
  good frames before it appears (also after the robe was away for more than a second).
- It always needs the parser, whatever "Hide my own clothes" says.
- Pictures of a garment: `assets/puppets/<name>/` (`front.json`, five front parts, `trunk_lit.png`, `views.npz`), copied
  from `gen/red_robe/puppet/front`. How they are made: `gen/README.md`.
- Test it without the server: `gen/tools/puppet_people.py` (many short clips of different people),
  `gen/tools/puppet_video.py` (one video), `gen/tools/tryon_bench.py` (fixed pass/fail numbers, key 6 against key 7).
- Known limits: no moving folds; sides and back are less sharp than the front; arms crossed in front of the chest,
  sitting and very fast turns are not perfect; very loose own clothes may stick out a little; a phone or cup in the hand
  is covered by the robe (two rules were tried and dropped: they often fired without any thing in the hand); a chair with
  gaps in front of the body; hands in a very dark room; a second person close beside may lose parts; with long hair a
  small pointed piece of the collar can stand up between hair and neck (cutting it off damaged sleeves and neckline);
  closer than about 50 cm the hands are not always whole; every new garment needs its own pictures (about a day of work).

## Own clothes hidden, real hands in front, the person's size (2026-11-30)

- `live_parser.py`: the FASHN human parser (SegFormer-B4, 18 classes: face, hair, hands, clothes, arms, legs...),
  rebuilt in plain PyTorch (the `rtv` environment has no `transformers`) from the weights
  `gen/tools/export_parser.py` saved (`assets/parser/fashn_parser.pt`; checked against transformers' output: same
  class at 100% of pixels), run as a 16-bit TensorRT engine (`python live_parser.py build`; 6.2 ms per frame at
  320x576). It runs on a thread of its own, beside the GPU thread.
- `live_compose.Compositor` (on a third thread, "blending and JPEG", ~8 ms): the person's clothes, arms and legs
  are replaced by the background where the garment does not cover them (bare skin within 9 px of the face and hands
  stays: wrists; and the neck, up to 40 px below the head. Seen from the front, the person's own collar turns into the
  neck's colour instead of a gap: live_compose.Compositor.neck_colour); the real face, hair and hands go in front of the garment; small holes inside the garment where
  the camera shows clothes are filled with its colours; the garment's edge takes its colours from just inside (the AI
  video's white wall gave the old models a light rim). The background is learnt where the parser has been sure for
  3 frames, 8 px away from the person; parts never seen are filled from around them (`push_pull`). Only the
  person wearing the garment loses their clothes (the parser's person parts touching the garment): someone else in
  view stays as they are.
- The page's "Hide my own clothes" switches it per window (message `{"type": "options", "hide_own": ...}`);
  `RTV_HIDE_OWN=0` (environment) turns it off for good. It costs about 2-3 frames per second (25.8 -> 23.4). The
  GPU thread and the TensorRT network run on high-priority CUDA streams (`priority=-5`), the parser on the default,
  lowest one, so the parser does not slow the body model down much (22.1 -> 23.4 frames per second).
- The server log gives each thread's time: "(decode 2, body model 45, network 32, blending and JPEG 15)"; the
  slowest one sets the frame rate.
- The person's size: RTV draws everyone with the same average body (`fix_body`), so a taller or bigger person got a
  garment smaller than them. A garment folder with `garment_fit.json` (`body_scale_ref`) gets the average body scaled
  by (BEV's own body shape / the average one, skeleton length) / `body_scale_ref`, the same ratio for the person of
  its training video (0.980 for the MiniMax robe video, 0.976 for the routine video): `SMPL/my_bev.py`, measured
  every 8th frame and smoothed. RTV's example video's woman gets 0.957, the routine video's 0.990.

## The AI robe: a network sizes and lights the cut-out robe (key 8, 2026-12-04)

Key 7's size came from fixed rules ("widen until the person's outline is covered"); on loose clothes that made the robe
too big, and it looked like a picture resized onto the person. Key 8 keeps key 7's pictures (the sharp 4K pattern) and
lets a network decide how they sit: it learnt from 2,747 photos of different people dressed in the robe by an AI try-on
model (FASHN VTON 1.5, `gen/tools/ai_teacher.py`; outline overlap with that model on 105 unseen people: key 7 0.852,
key 8 0.894).

- `live_ai_net.py`: the network (U-Net, 32.5 M weights, 288 x 512). Inputs: the camera picture, key 7's robe in two
  layers (trunk and sleeves behind / sleeves in front), the parser's classes, the joints, the turn. Outputs: how to bend
  each layer (two flow fields), the robe's outline, light and folds (coarse, so it cannot blur single ornaments), a
  picture of its own for places key 7's robe does not reach, and a guess of the background behind the own clothes.
- `live_ai.py`: the network in the server (`make(LivePuppet)`: `paint()` replaces key 7's drawing). It runs as a
  TensorRT engine (`assets/ai_robe/net_fp16.engine`, 2.9 ms; `python live_ai.py build <checkpoint>` also writes
  `net.pt`). All GPU steps of a frame are one CUDA graph (recorded at the first frame; if that fails it logs a warning
  and runs the steps one by one). Over time the outline and light are smoothed (`steady`, quicker when the person moves).
- TensorRT's own GroupNorm and LayerNorm kernels froze the GPU when other work ran beside them (with several frames on
  the way: the parser, the body model and this network at once). The build therefore writes the normalizations as
  plain means, in 32 bits (`_plain_norm`; same speed). Check a new engine with
  `gen/tools/key8_stress.py <engine>` (it must not say FROZE).
- `start_live.sh` sets `OMP_NUM_THREADS=8`: with one thread per core the server's stages got in each other's way
  (key 8: 18 instead of 21 frames per second; key 7 the same either way).
- Training: `gen/README.md` ("Key 8"). Checks: `gen/tools/key8_eval.py` (outline against the AI model),
  `gen/tools/key8_clips.py` (test clips, key 7 against key 8, steadiness), `gen/tools/key8_graph_check.py` (CUDA graph
  against the steps one by one).
- Where the own clothes are hidden, the room's background that the placer learnt is shown (as in key 7), not the
  network's own guess of it: that guess left pale pieces of a white jacket beside the arms (2026-12-04). The robe is
  not widened over clothes that stick out (key 7's `extend`): its size is the network's.
- Its GPU steps run as one CUDA graph (a recording of all GPU steps, replayed at once). While any thread records a
  graph, PyTorch's shared random-number generator is in a "recording" state for the whole process, so key 8 records
  and replays under `live_speedups._GRAPH_LOCK` (as BEV does), and the camera's grain comes from 16 noise pictures made
  once with key 8's own generator. Without this the graph switched itself off when another garment loaded (seen in the
  user's test, 2026-12-04 19:04: key 8 then ran about 2 frames per second slower), and a frame could fail (the camera
  picture shown instead). Test: `gen/tools/key8_graph_race.py` (another thread keeps recording graphs).
- The user tested key 8 on 2026-12-04: "the best so far. Very good results." That version is kept in
  `gen/out/key8/approved_by_user_1909` (the fix above changed only `live_ai.py` after it).
- Known limits: the waist line is a little less steady than key 7's; about 3 frames per second slower than key 7; where
  the background behind wide clothes was never seen, it is filled from the room around (soft).

## Files added to RTV

- `live_server.py`: the server (aiohttp). `live_speedups.py`: the speedups.
- `live_trt.py`: TensorRT engines for our own garments' network (see above).
- `live_record.py`: the recordings of the page's "Record 10 s" button, written by a background thread.
- `live_inputs.py`: our full-body garments' frame in two halves for the server's two threads, and `BodyParts`: the
  simplified DensePose drawn from the body model, for garments trained without DensePose (see below).
- `live_texture.py`: the garment's texture on the body model (UV codes, `BodyTexture`), see above.
- `live_parser.py`, `assets/parser/`: the human parser (see above).
- `live_ai.py`, `live_ai_net.py`, `assets/ai_robe/`: the AI robe (key 8, see above).
- `live_puppet.py`: the cut-out garments (key 7, see above). `live_pose.py`, `assets/pose/`: joints in the picture
  (133 points) as a TensorRT engine (`python live_pose.py build`). `live_light.py`: the room's light on the robe.
  `live_edges.py`: clean edges of hair and hands. `assets/puppets/`: the garments' pictures.
- `live_compose.py`: places our own models' garments (`OWN_GARMENTS` in `live_server.py`) on the camera
  picture without the black dots that RTV's way gives them (see the top of the file).
- `live_server_workers.py` and `live_web/index_workers.html`: the optional two-worker variant.
- `live_web/index.html`: the page. `live_web/thumbs/`: thumbnails for coat and han, rendered by
  the models (RTV ships no photos of them).
- `start_live.sh`: activates the `rtv` conda env and starts the server (`RTV_LIVE_SERVER` picks
  which one).
- `requirements-py312.txt`: `requirements.txt` with the two pins that have no Python 3.12
  build (scikit-image, matplotlib) moved up, plus aiohttp.

RTV's own files changed (2026-11-30), each change only used by our garments: `SMPL/my_bev.py` (`size_ref`, the
person's size), `model/pix2pixHD/networks.py` (`RNNSkipGenerator`, netG `rnn_skip`),
`model/pix2pixHD/pix2pixHD_rnn_rgba.py` (builds `rnn_skip` when asked), `VITON/viton_fullbody_seq.py`
(`make_pix2pix_model` reads `netG.txt` in a checkpoint folder). The rest are unchanged. detectron2 and the ROMP fork were built from
`../third_party/`. RTV's license allows non-commercial use only.
