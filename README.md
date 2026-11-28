# Motion Studio

An open-source 3D VTuber / animation studio that runs on an **8 GB GPU**: VRM characters, webcam motion capture,
360° rooms from a single picture, and AI camera moves through those rooms.

Built with three.js + Vite in the browser, plus local Python / ComfyUI tools in `ai/`.

## What's in it

| Area | Files | What it does |
|---|---|---|
| Studio app | `src/`, `index.html` | VRM characters, cameras, backdrops, 360° panorama rooms (box or dome projection), recording |
| Depth & rooms | `ai/dp2_depth.py`, `ai/pano_depth.py`, `ai/pano_room.py` | Depth from a picture; 360° depth via cube faces + scale-aligned fusion; room box from depth |
| Camera moves (CamTrol) | `ai/zimage_outpaint.py`, `ai/camtrol_render.py`, `ai/cam_tests.py` | Outpaint → point-cloud render along the camera path → video model repairs it (see below) |
| Low-VRAM world gen | `ai/splatkit_lowvram.py`, `ai/world_*.py` | Mickmumpitz's SplatKit World pipeline quantized to fit 8 GB VRAM / 30 GB RAM |
| ComfyUI nodes | `comfy_nodes/` | Wan 2.2 Fun **5B** Camera support + CamTrol latent; Matrix-3D 5B LoRA loader |

## Camera moves: what worked best

We tested 8 ways of making a camera move through a still room picture (5 rooms each, 832×480, 49 frames, on an 8 GB card).
The clear winner:

1. **Z-Image Turbo** (Q4_K_M GGUF) + **Fun ControlNet Union 2.1 lite** outpaints the picture once in the direction the camera will move.
2. **Depth Pro 2** turns the wider picture into a point cloud, which is rendered along the exact camera path
   (mesh-like z-buffered splats, so near objects don't break into blocks).
3. **Wan 2.1 Fun 1.3B Control-Camera** (Q8 GGUF) takes those renders as its starting latent (denoise 0.55, 20 steps)
   plus the camera conditioning, and cleans them into a video.

About 3.6 minutes per 3-second clip. The room stays exactly the original and the new space doesn't flicker.

```
python ai/zimage_outpaint.py room.png room-wide.png --left 192
python ai/camtrol_render.py room.png renders/ --wide room-wide.png --left 192
python ai/cam_tests.py out/ camtrol13 room.png --renders renders/ --denoise 0.55
```

What didn't work as well: Wan Fun 1.3B on its own (invents foreground objects), Wan 2.2 TI2V 5B with the Turbo LoRA at
partial denoise (blocky/glittery), Wan 2.2 Fun 5B Camera (soft/hazy).

## Running

```
npm install
npm run dev        # http://127.0.0.1:5180
```

The AI tools expect ComfyUI (with ComfyUI-GGUF) at `~/motion-ai/ComfyUI` on port 8188; start it with `ai/start_comfy.sh`
(it limits RAM and reserves VRAM). Copy or symlink the folders in `comfy_nodes/` into `ComfyUI/custom_nodes/`.

### Models (not included, download them yourself)

| Model | Used for | Licence |
|---|---|---|
| Wan2.1-Fun-V1.1-1.3B-Control-Camera Q8_0 GGUF + clip_vision_h | camera moves | Apache 2.0 |
| Wan2.2-TI2V-5B / Wan2.2-Fun-5B-Control-Camera GGUF, UMT5-XXL GGUF, Wan VAEs | video | Apache 2.0 |
| Z-Image Turbo GGUF, Z-Image-Turbo-Fun-Controlnet-Union-2.1, Flux ae VAE | outpainting | Apache 2.0 (check each model card) |
| Apple Depth Pro 2 | depth | **research-only (apple-amlr)**: not for commercial use |
| Krea 2 Turbo GGUF, FLUX.2 klein | panoramas / image fixes | see each model card |

Check every model's own licence before using it in something commercial; this repository's licence covers the code only.

## Licence

Motion Studio is released under the **GNU Affero General Public License v3.0** (see `LICENSE`).
If you modify it and let people use it (including over a network), you must share your changes under the same licence.
Third-party code keeps its own licence; see `THIRD_PARTY_NOTICES.md`.
