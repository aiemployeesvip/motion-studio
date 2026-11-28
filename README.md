# Motion Studio

An open-source 3D VTuber / animation studio: VRM characters, webcam motion capture,
360° rooms from a single picture, and AI camera moves through those rooms.

> **Low VRAM by design.** Everything runs locally on one gaming laptop: **RTX 4070 Laptop GPU (8 GB VRAM) + 32 GB RAM**.
> Every model is quantized (GGUF Q4/Q8) and loaded one at a time.

## What it's good at
- **VTubing and animation without a mocap suit:** webcam face, hand and body tracking drives any VRM character.
- **Instant sets:** turn one picture into a 360° room you can stand a character in, with depth so the floor lines up.
- **Camera moves through a still picture** that keep the room exactly as it is (CamTrol + Wan 1.3B, see below).
- **Whole worlds on a laptop:** a low-VRAM version of SplatKit World (picture → 360° panorama → Gaussian splat).

Built with three.js + Vite in the browser, plus local Python / ComfyUI tools in `ai/`.

## 🪄 Create background (in the app)

Open the **Backdrop** panel → **🪄 Create background (AI)** and go step by step:

1. **Describe the place → Make picture.** Z-Image Turbo paints it in about **30 seconds**. It becomes your backdrop.
2. **Make 2K panorama.** The picture grows into a full **2K 360° panorama** in about **10–15 minutes**. Depth Pro 2 measures the
   room, and the panorama is projected onto a room-shaped box you can stand a character in.
3. **Move the camera.** Frame the shot you want on the stage, pick **Pan left**, **Pan right** or **Push in**, and press
   **Make camera move**. Your framed shot is **upscaled first** (RealESRGAN ×2 plus a light Z-Image Turbo detail pass), then
   the winning pipeline from our tests makes the move: Z-Image Turbo paints what the camera will discover, Depth Pro 2 builds
   a point cloud that's rendered along the exact path, and Wan 2.1 Fun 1.3B Camera turns it into a clean video.

> ⏱ **Each camera move takes roughly 5–10 minutes** on an RTX 4070 Laptop (8 GB VRAM). The finished clips appear under
> the panel and are saved in `~/.local/share/ai-staff/studio/camera-moves/`.

The app frees the GPU first (it pauses the voice models) and runs one step at a time to stay inside 8 GB.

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

## Install: everything you need

### 1. The studio (any OS)
```bash
# needs Node.js 20+
git clone https://github.com/aiemployeesvip/motion-studio && cd motion-studio
npm install
npm run dev          # open http://127.0.0.1:5180 (Firefox or Chrome)
```
That's all you need for characters, mocap, cameras, backdrops and 360° rooms from panoramas you already have.

### 2. The AI tools (Linux + NVIDIA, about 25 GB of downloads)
```bash
sudo apt install git python3-venv ffmpeg
pip install -U "huggingface_hub[cli]"
# ComfyUI with the GGUF loader
git clone https://github.com/comfyanonymous/ComfyUI ~/motion-ai/ComfyUI && cd ~/motion-ai/ComfyUI
python3 -m venv .venv && .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt opencv-python gguf
git clone https://github.com/city96/ComfyUI-GGUF custom_nodes/ComfyUI-GGUF && .venv/bin/pip install -r custom_nodes/ComfyUI-GGUF/requirements.txt
ln -s ~/motion-studio/comfy_nodes/* custom_nodes/         # our nodes: Wan Fun 5B Camera, CamTrol latent, Matrix-3D 5B
# Depth Pro 2 (Apple; research-only licence)
git clone https://github.com/apple-aiml-research/ml-depth-pro-2 ~/motion-ai/ml-depth-pro-2 && cd ~/motion-ai/ml-depth-pro-2
python3 -m venv .venv && .venv/bin/pip install -e .        # its weights download on first use
```

### 3. Models for the camera-move pipeline (the winner)
Run these from `~/motion-ai/ComfyUI/models`:
```bash
hf download QuantStack/Wan2.1-Fun-V1.1-1.3B-Control-Camera-GGUF Wan2.1-Fun-V1.1-1.3B-Control-Camera-Q8_0.gguf --local-dir diffusion_models   # 1.8 GB
hf download Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/clip_vision/clip_vision_h.safetensors --local-dir .  && mv split_files/clip_vision/* clip_vision/   # 1.3 GB
hf download Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/vae/wan_2.1_vae.safetensors --local-dir vae                                           # 0.25 GB
hf download city96/umt5-xxl-encoder-gguf umt5-xxl-encoder-Q8_0.gguf --local-dir text_encoders                                                       # 6 GB
hf download unsloth/Z-Image-Turbo-GGUF z-image-turbo-Q4_K_M.gguf --local-dir diffusion_models                                                    # 3.9 GB
hf download alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1 Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors --local-dir model_patches   # 2 GB
hf download Comfy-Org/Z-Image-Turbo split_files/vae/ae.safetensors --local-dir . && mkdir -p vae/zimage && mv split_files/vae/ae.safetensors vae/zimage/   # 0.34 GB
hf download Comfy-Org/Flux-2-Klein-4B split_files/text_encoders/qwen_3_4b_fp4_flux2.safetensors --local-dir . && mv split_files/text_encoders/* text_encoders/   # Qwen3-4B text encoder
hf download ai-forever/Real-ESRGAN RealESRGAN_x2.pth --local-dir upscale_models                 # 67 MB upscaler for camera moves
```
For **step 2 (panoramas)**: Krea 2 Turbo Q4_K_M GGUF plus the SplatKit World 360 LoRAs (`krea2_t2i_360_erp_lora_v1`, `krea2_oedit_360_erp_outpaint_lora_v1`) and the [SplatKit World](https://github.com/mickmumpitz) node pack with `ai/install_splatkit_world_lowvram.sh`.
Optional (other tools): `QuantStack/Wan2.2-TI2V-5B-GGUF` (Q8_0) + `wan2.2_vae` and the `Wan22_TI2V_5B_Turbo` LoRA for CamTrol with the 5B;
`QuantStack/Wan2.2-Fun-5B-Control-Camera-GGUF`; Krea 2 Turbo Q4_K_M for panoramas.

### 4. Make a camera move
```bash
~/motion-studio/ai/start_comfy.sh                      # ComfyUI on :8188 with RAM/VRAM limits
PY=~/motion-ai/ComfyUI/.venv/bin/python
$PY ai/zimage_outpaint.py room.png room-wide.png --left 192                       # ~25 s
$PY ai/camtrol_render.py room.png renders/ --wide room-wide.png --left 192        # ~20 s (Depth Pro 2 + point cloud)
$PY ai/cam_tests.py out/ camtrol13 room.png --renders renders/ --denoise 0.55     # ~3.5 min → out/camtrol13-room.mp4
```
Close other GPU apps first; each step loads one model at a time to stay inside 8 GB.

## Licence

Motion Studio is released under the **GNU Affero General Public License v3.0** (see `LICENSE`).
If you modify it and let people use it (including over a network), you must share your changes under the same licence.
Third-party code keeps its own licence; see `THIRD_PARTY_NOTICES.md`.
