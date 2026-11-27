#!/usr/bin/env bash
# Low-VRAM SplatKit World for Motion Studio: Mickmumpitz's node packs + his models (quantized where agreed),
# Wan 2.2 TI2V 5B route (Matrix-3D 5B LoRA + 5B Turbo speed LoRA), no CLIP Vision.
set -u
export PATH=$HOME/.local/bin:$PATH UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=5
C=~/motion-ai/ComfyUI; PY=$C/.venv/bin/python; M=$C/models
cd $C
say(){ echo; echo "== $*"; }

say "node packs"
cd custom_nodes
for r in mickmumpitz/ComfyUI-SplatKit mickmumpitz/ComfyUI-Mickmumpitz-Nodes ostris/ComfyUI-Krea2-Ostris-Edit cubiq/ComfyUI_essentials mickmumpitz/ComfyUI-SplatKit-World city96/ComfyUI-GGUF; do
  d=$(basename $r); [ -d $d ] || git clone -q --depth 1 https://github.com/$r.git && echo "  $d ok"
done
[ -d ComfyUI_UltimateSDUpscale ] || git clone -q --recursive https://github.com/ssitu/ComfyUI_UltimateSDUpscale.git && echo "  ComfyUI_UltimateSDUpscale ok"
cd $C
say "python requirements (torch kept at the installed version)"
TV=$($PY -c "import torch;print(torch.__version__.split('+')[0])"); echo "torch==$TV" > /tmp/ms-constraints.txt
for d in custom_nodes/ComfyUI-SplatKit custom_nodes/ComfyUI-Mickmumpitz-Nodes custom_nodes/ComfyUI_essentials custom_nodes/ComfyUI-GGUF custom_nodes/ComfyUI-Krea2-Ostris-Edit custom_nodes/ComfyUI_UltimateSDUpscale; do
  [ -f $d/requirements.txt ] && { uv pip install --python $PY -r $d/requirements.txt -c /tmp/ms-constraints.txt 2>&1 | tail -1; echo "  $(basename $d) reqs done"; }
done
$PY -c "import torch; print('  torch still', torch.__version__)"

dl(){ # repo file dest_dir
  echo "  -> $(basename $2)"; hf download "$1" "$2" --local-dir "$3" 2>&1 | tail -1 >/dev/null
  [ -f "$3/$2" ] && ls -la "$3/$2" | awk '{printf "     %.2f GB\n", $5/1e9}' || echo "     FAILED: $1 $2"
}
say "models: panorama"
dl vantagewithai/Krea-2-Turbo-GGUF krea2_turbo-Q4_K_M.gguf $M/diffusion_models
dl Comfy-Org/Krea-2 text_encoders/qwen3vl_4b_fp8_scaled.safetensors $M
dl mickmumpitz/Krea2-360-ERP-LoRAs krea2_oedit_360_erp_outpaint_lora_v1.safetensors $M/loras
dl mickmumpitz/Krea2-360-ERP-LoRAs krea2_t2i_360_erp_lora_v1.safetensors $M/loras
dl Comfy-Org/Wan-2.1 split_files/vae/wan_2.1_vae.safetensors $M/vae
dl ai-forever/Real-ESRGAN RealESRGAN_x2.pth $M/upscale_models
say "models: fly-throughs (Wan 2.2 TI2V 5B)"
dl QuantStack/Wan2.2-TI2V-5B-GGUF Wan2.2-TI2V-5B-Q8_0.gguf $M/diffusion_models
dl Skywork/Matrix-3D checkpoints/pano_video_gen_720p_5b.safetensors $M/loras
dl Kijai/WanVideo_comfy LoRAs/Wan22-Turbo/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors $M/loras
dl city96/umt5-xxl-encoder-gguf umt5-xxl-encoder-Q8_0.gguf $M/text_encoders
dl Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/vae/wan2.2_vae.safetensors $M/vae

say "Spirula Studio (splat trainer)"
B=$C/custom_nodes/ComfyUI-SplatKit-World/bin; mkdir -p $B
if [ ! -x "$(find $B -name spirula -type f 2>/dev/null | head -1)" ]; then
  curl -sL -o /tmp/spirula.zip https://github.com/harry7557558/spirula-studio/releases/download/v2026.11.27/spirula-2026.11.27-ubuntu-vulkan-x86_64.zip && \
  (cd $B && $PY -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall('.')" /tmp/spirula.zip) && rm -f /tmp/spirula.zip
  find $B -name spirula -type f -exec chmod +x {} \; -print
fi
say "ALL DONE"; du -sh $M/diffusion_models $M/text_encoders $M/loras $M/vae $M/upscale_models
