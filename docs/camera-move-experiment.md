# Camera-move experiment (2026-11-28): every test, every setting, the whole pipeline

**Winner: setting C** (last view painted over its rough fill at 0.7 + "nothing new" prompt + the watcher). In all 5 scenes the
watcher found nothing invented on the first paint, so C came out the same as B and E: the smoothest, with nothing invented.
That combination (with the watcher's removal step as the safety net) is now the default. Adding objects (the potted plant)
works but isn't good enough yet; a fix is on the way.

![The 5 starting scenes (Z-Image Turbo)](experiment/scenes.jpg)

## Scores

| run | flicker (lower = smoother) | worst jump | painted % | invented (watcher) | seconds |
|---|---|---|---|---|---|
| classroom-A | 3.25 | 9.47 | 30 | none | 109 |
| classroom-B | 3.28 | 9.4 | 30 | none | 111 |
| classroom-C | 3.28 | 9.4 | 30 | none | 114 |
| classroom-D | 5.1 | 10.15 | 30 | none | 119 |
| classroom-E | 3.28 | 9.4 | 30 | none | 115 |
| cyberpunk-A | 5.94 | 16.6 | 63 | none | 103 |
| cyberpunk-B | 5.46 | 15.97 | 63 | none | 106 |
| cyberpunk-C | 5.45 | 15.92 | 63 | none | 127 |
| cyberpunk-D | 10.29 | 19.7 | 63 | none | 111 |
| cyberpunk-E | 5.45 | 15.92 | 63 | none | 122 |
| forest-A | 4.04 | 9.91 | 65 | none | 113 |
| forest-B | 3.98 | 9.75 | 65 | none | 105 |
| forest-C | 3.98 | 9.75 | 65 | none | 116 |
| forest-D | 5.21 | 10.47 | 65 | none | 109 |
| forest-E | 3.98 | 9.75 | 65 | none | 116 |
| kitchen-A | 2.52 | 7.49 | 44 | none | 101 |
| kitchen-B | 2.41 | 7.14 | 44 | none | 104 |
| kitchen-C | 2.41 | 7.14 | 44 | none | 120 |
| kitchen-D | 3.78 | 8.35 | 44 | none | 111 |
| kitchen-E | 2.42 | 7.2 | 44 | none | 120 |
| living-A | 2.32 | 5.26 | 26 | cabinet door | 114 |
| living-B | 2.21 | 5.05 | 26 | none | 106 |
| living-C | 2.22 | 5.04 | 26 | none | 115 |
| living-D | 2.45 | 4.78 | 26 | none | 115 |
| living-E | 2.21 | 4.97 | 26 | none | 114 |

## Per setting (averages over the 5 scenes)

| setting | what | flicker | scenes with invented objects | seconds |
|---|---|---|---|---|
| A | today (plain paint) | 3.61 | 1 of 5 | 108 |
| B | paint over rough fill 0.7 + strict prompt | 3.47 | 0 of 5 | 106 |
| C | B + watcher reseed (3 tries) | 3.47 | 0 of 5 | 118 |
| D | B + keyframe every 2nd frame | 5.37 | 0 of 5 | 113 |
| E | B + watcher boxes -> Z-Image removes them | 3.47 | 0 of 5 | 117 |

## Images

Per scene: rows A-E, columns = first frame, 1/3, 2/3, last frame, last frame reviewed by the watcher (red = painted, yellow box = invented).

![living: settings A-E, one row each](experiment/compare-living.jpg)

![cyberpunk: settings A-E, one row each](experiment/compare-cyberpunk.jpg)

![forest: settings A-E, one row each](experiment/compare-forest.jpg)

![kitchen: settings A-E, one row each](experiment/compare-kitchen.jpg)

![classroom: settings A-E, one row each](experiment/compare-classroom.jpg)

## The added potted plant through 5 camera moves (setting E)

The plant was painted into the bakery by the add test (box drawn on the floor, checked by the watcher); that same picture was then moved with: flyto = fly toward the plant and face it (click-spot), orbit = Rotate Clockwise, zoomleft = Zoom In + Pan Left, crane = Pedestal Up + Tilt Down, arc = Truck Right + Pan Left. Rows in compare-plant.jpg follow that order.

![The added plant through 5 camera moves (rows: fly to it, orbit, zoom in + pan left, crane, arc)](experiment/compare-plant.jpg)
- flyto: 90 s
- orbit: 100 s
- zoomleft: 94 s
- crane: 92 s
- arc: 90 s
![The bakery before / after adding a potted plant](experiment/add-test.jpg)


# The camera-move pipeline used for these results (Motion Studio, "Fast" engine)

Hardware: RTX 4070 Laptop, 8 GB VRAM, 32 GB RAM, Linux. One GPU model loaded at a time.
Code: ~/Downloads/motion-studio/ai/ (a copy of every script used is in `scripts/` next to this file).

## 0. The scene picture (step ① "Make picture")
- **Z-Image Turbo** Q4_K_M GGUF (`z-image-turbo-Q4_K_M.gguf`), text encoder `qwen_3_4b_fp4_flux2`, VAE `zimage/ae`, in ComfyUI.
- 1344×768, 8 steps, cfg 1.0, sampler res_multistep / simple, shift 3.0, seed 7. Prompt = the scene sentence +
  ", wide angle interior photo, eye level, level horizon, photoreal, highly detailed".
- Command: `create_background.py image OUT.png --prompt "..." --seed 7`

## 1. Sharpen the shot (~25-30 s)
- Fit (centre crop) to **1280×720**.
- **RealESRGAN x2** (`RealESRGAN_x2.pth`, ComfyUI ImageUpscaleWithModel), then a light **Z-Image Turbo img2img** pass at
  denoise **0.25** ("sharp detailed photo, crisp textures, same scene", seed 3) back at 1280×720. (`--sharpen`, 0 = off)

## 1b. (optional) Things added on purpose (`--add-shot "what@x1,y1,x2,y2"`, the stage's ▭ Add something)
- Box drawn on the stage → mapped into the 16:9 crop → **Z-Image Turbo + Fun ControlNet Union 2.1 lite (inpaint mode)**
  paints (ControlNet strength **0.5** — at 1.0 it copies the room and paints no object; small boxes are painted on an enlarged crop) "<what>, in <scene>, matching the light and perspective of the room, photoreal" only inside the box (seed 71, 90, 109...).
- The **watcher** (below) must find that object with its centre inside the box and ≥1/3 overlap; else repaint (up to 3 tries),
  else it's left out. Painted into the starting picture, so it becomes part of the 3D scene for every frame.

## 2. Depth + the camera's LAST view (~10 s) — `camtrol_path.py end`
- **Apple Depth Pro 2** (L, bf16, research-only licence) → metric depth grid 1024 wide + field of view (`dp2_depth.py`).
- One 3D point per pixel (camera looks down -z). **Flying pixels** (between two depths on an edge: local log-depth range
  > 0.3 and the pixel > 0.08 from both ends, 5×5) are dropped, so window bars etc. don't streak.
- The camera path: one of 143 moves (`camtrol_moves.json`: all 118 videos of the CamTrol project page with their motion
  measured by optical flow, + simple moves/combos at Scale I/II/III = ×0.5/1/1.6), a clicked spot (fly halfway there and face
  it), or a keyboard-flown path. Slides are capped at 0.35 × the scene's median depth.
- GPU z-buffer splat render (PyTorch): each point is a square 1-8 px wide sized from how far its neighbours land.
- **end_mask** = holes + big stretched patches (opened 7×7), dilated **9 px** (`--dilate`). Holes get a rough OpenCV Telea fill.

## 3. Paint ONLY the last view (~25-35 s) — `zimage_inpaint.py`
- **Z-Image Turbo + Fun ControlNet Union 2.1 lite, inpaint mode**, 8 steps, cfg 1, only inside end_mask, soft 4 px seam.
- `--paint-denoise 1.0` (setting A): paints the holes from noise. `0.7` (B-E): starts from the rough Telea fill, so it follows the room.
- Prompt A: "<scene>, the same place, continuing naturally, photoreal, highly detailed".
  `--strict` (B-E): "...a plain continuation of the walls, floor, ceiling and surfaces already there, nothing new added...".

## 3b. The watcher (Qwen3-VL-4B-Instruct Q4_K_M + mmproj Q8, llama-server :8087, GPU, ~3-8 s) — `watcher.py`
- Asks the model for **bounding boxes** of every object (Qwen-VL grounding JSON, 0-1000) in the start picture and the painted last frame.
- **Invented** = an object box ≥0.4% of the frame, ≥60% inside the painted area, whose main noun ("lamp", "bulb", "chair")
  isn't in the start picture's objects. Plain surfaces (wall, floor, ceiling, window, shelves...) are ignored.
- (Tried and rejected: Qwen3-VL-2B and free-text questions: they missed the invented lamp or reported things that weren't there.)
- C `--watch 3`: if invented, repaint the whole last view with a new seed and "no <thing>" in the prompt (best of 3).
- E `--remove 2`: box each invented object (+12% margin, dilate 15) → Telea fill from around it → Z-Image repaints only those
  boxes at denoise 0.85 ("plain empty surface continuing, nothing there, no <thing>") → watcher checks again (2 rounds).
- The watcher is stopped after each check so it never holds VRAM while Z-Image paints.

## 4. Keyframes from both pictures (~17 s) — `camtrol_path.py keys`
- The finished last frame gets its own Depth Pro 2 depth, scaled to match the shot where they overlap (median ratio), and
  becomes a second point cloud placed at the end camera.
- A keyframe every **4th** frame (`--passes 2`; D: every 2nd, `--passes 1`) rendered from **both** clouds: nearer surface wins
  (3% margin); where they agree the colours blend start→end with the eased time. Leftover holes: Telea.

## 5. In-between frames (~28 s) — `frame_gen.py`
- **Open-Frame-gen Nano** (MIT, ~90K params, `nano_v17_best.pth`), fp16 on the GPU: each pass puts one made-up frame between
  every two (2 passes = 4×). 25 keyframes → 97 frames. Then ffmpeg H.264 CRF 18, **24 fps**, 4 s.

## The 5 tests
| scene | camera motion |
|---|---|
| living room (fireplace, armchairs) | Rotate Clockwise (orbit), Scale II |
| cyberpunk street at night | Showcase 18 from the CamTrol page (zoom in + pan left + tilt up, measured) |
| misty forest clearing | Pedestal Up + Tilt Down (crane), Scale III (×1.6) |
| modern kitchen | Truck Left + Pan Right (parallax arc), Scale III (×1.6) |
| anime classroom | Scale III scene 4 from the CamTrol page (Roll CW 44°) |

| setting | flags |
|---|---|
| A | (defaults) — today's pipeline |
| B | `--paint-denoise 0.7 --strict` |
| C | B + `--watch 3` |
| D | B + `--passes 1` |
| E | B + `--remove 2` |
Every run also used `--keep` (saves shot / end_raw / end_mask / end pictures next to the clip). Exact commands: `run.sh`, `run2.sh`.

## How the results were scored — `move_metrics.py`, `watcher.py check`
- **flicker** = mean |f[t+1] − 2 f[t] + f[t−1]| over the clip (grey 0-255, 320×180): smooth motion is low, popping is high.
  **worst jump** = the largest single value.
- **invented** = the same watcher run over every final last frame (independent of whether that setting used the watcher).
- **painted %** = share of the last view that Z-Image had to paint.

## Side-by-side videos
compare-<scene>.mp4: left to right = settings A, B, C, D, E.
compare-plant.mp4: left to right = flyto, orbit, zoomleft, crane, arc.
