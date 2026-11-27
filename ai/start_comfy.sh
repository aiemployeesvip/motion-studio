#!/usr/bin/env bash
# Local ComfyUI for Motion Studio's room builder (FLUX.2 klein 4B). Listens on 127.0.0.1:8188; keeps 2.5 GB free for Depth Pro 2.
COMFY="${MOTION_AI_HOME:-$HOME/motion-ai}/ComfyUI"
LOGS="$HOME/.local/share/ai-staff/logs"; mkdir -p "$LOGS"
curl -sf http://127.0.0.1:8188/system_stats >/dev/null && exit 0   # already running
cd "$COMFY" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# own memory fence: if a big step ever runs out of RAM, only ComfyUI stops (not the desktop / editor)
FENCE=""; command -v systemd-run >/dev/null && FENCE="systemd-run --user --scope --quiet -p MemoryMax=${COMFY_MEM_MAX:-26G} -p MemorySwapMax=4G"
setsid $FENCE .venv/bin/python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --reserve-vram 2.5 --cache-none >> "$LOGS/comfyui.log" 2>&1 < /dev/null &
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8188/system_stats >/dev/null && exit 0; sleep 1; done
echo "ComfyUI did not start — see $LOGS/comfyui.log" >&2; exit 1
