# Motion Studio

**A free, source-available 3D VTuber and animation studio** (noncommercial use). VRM characters, webcam motion capture, 360° rooms made from a single
sentence, and real AI camera moves through those rooms, all on one gaming laptop.

![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-orange)
![Windows | macOS | Linux](https://img.shields.io/badge/runs%20on-Windows%20%7C%20macOS%20%7C%20Linux-informational)
![8 GB VRAM](https://img.shields.io/badge/GPU-8%20GB%20VRAM-success)

> **Low VRAM by design.** Built and tested on an **RTX 4070 Laptop GPU (8 GB VRAM) with 32 GB RAM**. Every model is
> quantized (GGUF Q4/Q8) and loaded one at a time.

![A character standing in a 360° bakery made by Create background, with the finished camera move under the panel](docs/studio.jpg)

## What it's good at

- **VTubing and animation without a mocap suit:** webcam face, hand and body tracking drives any VRM character;
  import your own animations (VRMA, FBX, BVH), cues and a sequencer.
- **Instant sets from a sentence:** a picture, then a full 360° room around it, with depth so the floor lines up.
- **Camera moves through a still picture** that keep the room exactly as it is: no warping, no invented furniture.
- **Whole worlds on a laptop:** a low-VRAM version of SplatKit World (picture → 360° panorama → Gaussian splat).

## 🪄 Create background

In the app, open **Backdrop → 🪄 Create background (AI)**:

| Step | What happens | Time on an RTX 4070 Laptop |
|---|---|---|
| **① Describe the place → Make picture** | Z-Image Turbo paints it; it becomes your backdrop | **~30 s** |
| **② Make 2K panorama** | the picture grows into a 2K 360° panorama; Depth Pro 2 measures the room and it's projected onto a room-shaped box | **~10–15 min** |
| **③ Make camera move** | frame the shot, then pick **any of the 118 CamTrol videos' camera motions** from a searchable list (143 moves in all), **🎯 click the spot** the camera should end at, or **✈ fly it with the keyboard**; pick its size (Scale I/II/III) and length. The shot is **upscaled first** (RealESRGAN ×2 + a light Z-Image Turbo pass), then moved | **~2 min** (Fast engine) · ~5–10 min (Wan engine) |

![The whole pipeline on a real run: picture, 2K panorama, and three frames of the camera move](docs/create-background.jpg)

<p align="center"><img src="docs/camera-move.gif" alt="The finished camera move: a smooth pan through the bakery" width="520"></p>

The clips are listed under the panel and saved in your data folder under `studio/camera-moves/`. Before each step the app
frees the GPU (it pauses the voice models) and runs one model at a time, so it stays inside 8 GB.

## Camera moves: every CamTrol video, ~2 minutes each

The [CamTrol](https://lifedecoder.github.io/CamTrol/) project page has 119 video elements (118 different clips; the method
video appears twice). **Every one is in the list**, with the camera motion **measured from the clip itself** (optical flow:
slide, zoom and roll over time, mapped to pan/tilt or truck/pedestal by the page's caption; turntables become an orbit), so
picking one replays that clip's move on your picture. Highlight one and CamTrol's own preview plays beside the list.

| Group (as on the page) | Clips |
|---|---|
| Showcase (the banner at the top) | 18 |
| Method (the camera arcing around the subject) | 1 |
| Basic: Zoom In/Out · Pan Left/Right · Tilt Up/Down · Truck Right · Pedestal Down · Roll CW/ACW | 10 |
| Hybrid (Zoom In then Pedestal Up; the five-way mix) and Complex Trajectory I / II / III | 22 |
| 3D rotation: Rotate Anticlockwise · Rotate Clockwise · the OmniObject3D turntables | 30 |
| Multi-trajectory (one scene, six moves) | 6 |
| Motions at different scales: Scale I / II / III of 5 scenes | 15 |
| CamTrol vs prompt engineering (prompt only, prompt + camera words, +CamTrol) | 15 |
| CogVideoX + CamTrol | 1 |

Plus 14 simple moves at any size and 11 combinations, and **your own**: any mix of the basic motions, `then` = one after
another, `+` / `and` = together (`pedestal up + rotate cw then zoom in`). `ai/camtrol_measure.py` and
`ai/camtrol_catalog.py` rebuild the list (CamTrol's videos are only measured, not included here).

**🎯 Click end spot:** click anywhere on the stage; the camera flies toward that spot (halfway at Scale II) and turns to face it.

**✈ Fly it (keyboard):** fly the camera yourself and the move follows your exact path and timing:
W/S forward/back · A/D sideways · R/F up/down · ←/→ turn · ↑/↓ look up/down · Q/E roll · Shift faster · Enter done · Esc cancel.

![A flown path, Scale III roll, and Showcase 18 (zoom in + pan left + tilt up) on the same bakery: first, middle and last frame](docs/camtrol-clips.jpg)

**The Fast engine** (default) only asks the image model for **one** new picture:

1. **Depth Pro 2** turns the shot into a 3D point cloud (rendered on the GPU, with "flying pixels" on depth edges left out so nothing streaks).
2. The camera is moved to its **last** position and that view is rendered. **Z-Image Turbo** paints only what's new there (the holes and badly stretched spots); everything else keeps the real pixels.
3. Keyframes along the path are rendered from **both** point clouds (the shot's and the finished last frame's), so what the camera discovers looks the same all the way through.
4. **[Open-Frame-gen](https://github.com/Deadly-pro/Open-Frame-gen) Nano** (a 90K-parameter frame interpolator, MIT) makes the frames in between: keyframes every 4th frame, 2 passes → smooth 24 fps.

![Complex Trajectory I (zoom in turning left, then slide right looking up), one frame per second](docs/camtrol-fast.jpg)

`python ai/frame_gen.py IN.mp4 OUT.mp4 --passes 1` also doubles the frame rate of any video.

### The watcher: nothing invented, things added on purpose
A small vision model (**Qwen3-VL-4B**, Apache-2.0, ~2.9 GB, on the GPU for a few seconds) checks the painted last frame with
**bounding boxes**: any object sitting mostly in the painted part that wasn't in your picture is boxed, Z-Image paints just
that box over as plain surface, and the watcher checks again (on by default). With **▭ Add something** you drag a box on
the stage and say what goes there; Z-Image paints it inside the box (inpaint guidance 0.5, small boxes on an enlarged crop)
and the watcher must find it there, or it's repainted. It's painted before the depth step, so it's 3D for the whole move.

![The bakery before and after adding a potted plant in a drawn box](docs/add-object.jpg)
![That same potted plant through 5 camera moves: fly to it, orbit, zoom in + pan left, crane, parallax arc](docs/camera-move-plant.jpg)

> **Work in progress:** adding objects isn't good enough yet. The plant comes out, but it doesn't sit in the room as well as it
> should once the camera moves. A fix is on the way.

We tested 5 scenes × 5 settings (25 clips, scored for flicker and invented objects). Best, now the defaults: paint the last
view over its rough fill (denoise 0.7) with a "nothing new" prompt, a keyframe every 4th frame (every 2nd flickered more),
watcher removal on. Rows A-E below: today's old way, the new defaults, + watcher reseed, + keyframe every 2nd frame, + removal.

![Kitchen parallax arc with the 5 settings, one row each](docs/camera-move-settings.jpg)

Every test, every score and the full pipeline: **[docs/camera-move-experiment.md](docs/camera-move-experiment.md)**.

### Camera moves from your cameras
Every saved camera (Backdrop → **Cameras**) has a **🎥** button: pick any of the 143 motions from the dropdown (or
🎯 click its end spot, or ✈ fly it), a size and a length, press **Make move**. It looks through that camera, makes the move with the same pipeline, and drops the clip onto the
sequencer at the playhead.


### Video on the sequencer, frame by frame
The sequencer has a **🎬 Video** row. Drag a finished camera move from under the Create background panel (or any video
file from your computer) onto the timeline. It plays behind the characters in step with everything else; scrub to any
point, or step one frame at a time with **⏮ / ⏭** or the **,** and **.** keys. The time readout shows the frame number.

## Camera moves: what we tested (the Wan engine)

We tried 8 ways of moving a camera through a still room picture (5 rooms each, 832×480, 49 frames, on an 8 GB card). The winner:

1. **Z-Image Turbo** (Q4_K_M) + **Fun ControlNet Union 2.1 lite** paints, once, what the camera will discover at the edge.
2. **Depth Pro 2** turns the wider picture into a point cloud, rendered along the exact camera path (mesh-like z-buffered splats).
3. **Wan 2.1 Fun 1.3B Control-Camera** (Q8) starts from those renders (denoise 0.55, 20 steps), takes the camera
   conditioning too, and cleans them into a video.

![The winning pipeline on five rooms: first, middle and last frame of each move](docs/camera-moves-5-rooms.jpg)

What didn't work as well: Wan Fun 1.3B on its own (invents foreground objects), Wan 2.2 TI2V 5B with the Turbo LoRA at
partial denoise (blocky and glittery), Wan 2.2 Fun 5B Camera (soft and hazy).

## Quick start

### 1. The studio (Windows, macOS, Linux)
```bash
git clone https://github.com/aiemployeesvip/motion-studio
cd motion-studio
npm install                 # needs Node.js 20+
npm run dev                 # open http://127.0.0.1:5180 in Chrome or Firefox
```
That's everything you need for characters, mocap, cameras, backdrops and 360° rooms from panoramas you already have.

### 2. The AI tools (for Create background)
You need **git**, **Python 3.10–3.12** and, for speed, an **NVIDIA GPU with 8 GB** (Macs run it on Apple Silicon, slower).
```bash
pip install huggingface_hub
python ai/setup_ai.py --list    # see what it installs (~32 GB of models)
python ai/setup_ai.py           # ComfyUI + node packs + our nodes, Depth Pro 2, PyTorch for your GPU, all the models
```
It installs into `~/motion-ai` (set `MOTION_AI_HOME` to change it), works the same on Windows, macOS and Linux, and can be
re-run any time (it skips what's already there). The studio starts ComfyUI itself when you press a button
(`ai/start_comfy.py`).

<details><summary><b>Run the steps from the command line instead</b></summary>

```bash
# Windows: use  %USERPROFILE%\motion-ai\ComfyUI\.venv\Scripts\python.exe  as PY
PY=~/motion-ai/ComfyUI/.venv/bin/python
$PY ai/start_comfy.py
$PY ai/create_background.py image bakery.png --prompt "a sunny pastel bakery kitchen with shelves of bread"
$PY ai/create_background.py pano bakery.png bakery360.png --room bakery.room.json
$PY ai/create_background.py move my-shot.png move.mp4 --move pan_left        # or pan_right, push_in
```
</details>

## What's in it

| Area | Files | What it does |
|---|---|---|
| Studio app | `src/`, `index.html`, `vite.config.ts` | VRM characters, mocap, cameras, backdrops, 360° rooms (box or dome projection), recording |
| Create background | `ai/create_background.py`, `ai/setup_ai.py`, `ai/start_comfy.py` | the three steps above, the installer, the ComfyUI starter |
| Depth & rooms | `ai/dp2_depth.py`, `ai/pano_depth.py`, `ai/pano_room.py` | depth from a picture; 360° depth from cube faces with scale-aligned fusion; room box from depth |
| Camera moves (Fast) | `ai/camtrol_moves.json` (+ `ai/camtrol_measure.py`, `ai/camtrol_catalog.py`), `ai/camtrol_path.py`, `ai/zimage_inpaint.py`, `ai/frame_gen.py` | every CamTrol motion → last view painted by Z-Image → keyframes from both point clouds → Nano in-between frames |
| Camera moves (Wan) | `ai/zimage_outpaint.py`, `ai/camtrol_render.py`, `ai/cam_tests.py` | outpaint → point-cloud render along the path → video model |
| Low-VRAM world gen | `ai/splatkit_lowvram.py`, `ai/world_*.py` | Mickmumpitz's SplatKit World, quantized to fit 8 GB VRAM |
| ComfyUI nodes | `comfy_nodes/` | Wan 2.2 Fun **5B** Camera support + CamTrol latent; Matrix-3D 5B LoRA loader |

## Models and licences

All models download from Hugging Face with `setup_ai.py`; none are in this repo. Check each model card before commercial use:
Wan, Z-Image and the Fun ControlNet are Apache 2.0; Open-Frame-gen Nano is MIT (its 400 KB weights download from GitHub on first use); **Apple Depth Pro 2 is research-only** (apple-amlr); Krea 2 and the
SplatKit LoRAs have their own terms.

## Troubleshooting

- **A step says ComfyUI didn't start:** see `logs/comfyui.log` in your data folder (`%APPDATA%\ai-staff`,
  `~/Library/Application Support/ai-staff` or `~/.local/share/ai-staff`).
- **Out of GPU memory:** close other GPU apps (games, other AI tools). Each step loads one model at a time.
- **The camera move looks soft:** frame the shot closer on the stage; it's upscaled before the move, but more pixels in
  your framed view still means more detail.

## Related projects
[Social Media Manager](https://github.com/aiemployeesvip/social-media-manager) ·
[Automate Anything](https://github.com/aiemployeesvip/automate-anything) ·
[AI Phone Studio](https://github.com/aiemployeesvip/ai-phone-studio)

## Licence
**PolyForm Noncommercial License 1.0.0** (see `LICENSE`).

- **Free for noncommercial use:** personal projects, hobbies, study, research, teaching, and use by charities, schools,
  public research groups and government bodies. You can change it and share your changes under the same licence.
- **No commercial use.** Using it to make money, in a business, or in a paid product or service needs a separate
  commercial licence from us: ask by opening an issue on this repository.
- Copies downloaded before 28 November 2026 were released under AGPL-3.0 and stay under AGPL-3.0; this licence applies
  from that date on.

Third-party code keeps its own licence; see `THIRD_PARTY_NOTICES.md`. The ComfyUI node packs in `comfy_nodes/` run inside ComfyUI (GPL-3.0), so they stay under **GPL-3.0** (`comfy_nodes/LICENSE`); that folder is the one exception.
