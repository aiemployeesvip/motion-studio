# Motion Studio

**An open-source 3D VTuber and animation studio.** VRM characters, webcam motion capture, 360° rooms made from a single
sentence, and real AI camera moves through those rooms, all on one gaming laptop.

![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)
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
| **③ Make camera move** | frame the shot, pick Pan left / Pan right / Push in. The shot is **upscaled first** (RealESRGAN ×2 + a light Z-Image Turbo pass), then moved | **~5–10 min per camera move** |

![The whole pipeline on a real run: picture, 2K panorama, and three frames of the camera move](docs/create-background.jpg)

<p align="center"><img src="docs/camera-move.gif" alt="The finished camera move: a smooth pan through the bakery" width="520"></p>

The clips are listed under the panel and saved in your data folder under `studio/camera-moves/`. Before each step the app
frees the GPU (it pauses the voice models) and runs one model at a time, so it stays inside 8 GB.

## Camera moves: what we tested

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
| Camera moves | `ai/zimage_outpaint.py`, `ai/camtrol_render.py`, `ai/cam_tests.py` | outpaint → point-cloud render along the path → video model |
| Low-VRAM world gen | `ai/splatkit_lowvram.py`, `ai/world_*.py` | Mickmumpitz's SplatKit World, quantized to fit 8 GB VRAM |
| ComfyUI nodes | `comfy_nodes/` | Wan 2.2 Fun **5B** Camera support + CamTrol latent; Matrix-3D 5B LoRA loader |

## Models and licences

All models download from Hugging Face with `setup_ai.py`; none are in this repo. Check each model card before commercial use:
Wan, Z-Image and the Fun ControlNet are Apache 2.0; **Apple Depth Pro 2 is research-only** (apple-amlr); Krea 2 and the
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
**GNU Affero General Public License v3.0** (see `LICENSE`). If you modify it and let people use it, including over a
network, share your changes under the same licence. Third-party code keeps its own licence; see `THIRD_PARTY_NOTICES.md`.
