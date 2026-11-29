#!/usr/bin/env python3
"""setup_ai.py - install Motion Studio's AI tools on Windows, macOS or Linux (re-run any time; it skips what's done).

    python ai/setup_ai.py              everything for "Create background" (~25 GB)
    python ai/setup_ai.py --list       show what it would install and download
    python ai/setup_ai.py models       only the models (ComfyUI already set up)

Installs into MOTION_AI_HOME (default ~/motion-ai):
  ComfyUI            + ComfyUI-GGUF + SplatKit World node packs + our nodes (comfy_nodes/), its own Python, PyTorch for your GPU
  ml-depth-pro-2     Apple Depth Pro 2 (research-only licence; its weights download on first use)
  models             Z-Image Turbo, Fun ControlNet Union 2.1 lite, Wan 2.1 Fun 1.3B Camera, UMT5, CLIP Vision H, VAEs, RealESRGAN x2,
                     Krea 2 Turbo Q4_K_M + Qwen3-VL encoder + the 360 LoRAs (panoramas)
Needs: git, Python 3.10-3.12, and  pip install huggingface_hub  for this script.
"""
import os
import platform
import shutil
import subprocess
import sys

HOME = os.path.expanduser(os.environ.get("MOTION_AI_HOME", "~/motion-ai"))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = os.path.join(HOME, "ComfyUI")
DP2 = os.path.join(HOME, "ml-depth-pro-2")
WIN, MAC = platform.system() == "Windows", platform.system() == "Darwin"
NVIDIA = shutil.which("nvidia-smi") is not None

# (repo, file in repo, folder under ComfyUI/models, name to save as, GB)
MODELS = [
    ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf", "diffusion_models", None, 3.85),
    ("alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1", "Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors", "model_patches", None, 2.02),
    ("Comfy-Org/Z-Image-Turbo", "split_files/vae/ae.safetensors", "vae/zimage", "ae.safetensors", 0.34),
    ("Comfy-Org/Flux-2-Klein-4B", "split_files/text_encoders/qwen_3_4b_fp4_flux2.safetensors", "text_encoders", None, 3.5),
    ("QuantStack/Wan2.1-Fun-V1.1-1.3B-Control-Camera-GGUF", "Wan2.1-Fun-V1.1-1.3B-Control-Camera-Q8_0.gguf", "diffusion_models", None, 1.67),
    ("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/clip_vision/clip_vision_h.safetensors", "clip_vision", None, 1.26),
    ("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/vae/wan_2.1_vae.safetensors", "vae/split_files/vae", None, 0.25),
    ("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q8_0.gguf", "text_encoders", None, 6.04),
    ("ai-forever/Real-ESRGAN", "RealESRGAN_x2.pth", "upscale_models", None, 0.07),
    # step 2, the 360° panorama (Mickmumpitz's SplatKit World graph with a quantized Krea 2 Turbo)
    ("vantagewithai/Krea-2-Turbo-GGUF", "krea2_turbo-Q4_K_M.gguf", "diffusion_models", None, 7.49),
    ("Comfy-Org/Krea-2", "text_encoders/qwen3vl_4b_fp8_scaled.safetensors", "text_encoders", None, 5.24),
    ("mickmumpitz/Krea2-360-ERP-LoRAs", "krea2_oedit_360_erp_outpaint_lora_v1.safetensors", "loras", None, 0.23),
    ("mickmumpitz/Krea2-360-ERP-LoRAs", "krea2_t2i_360_erp_lora_v1.safetensors", "loras", None, 0.23),
]
# ComfyUI node packs the panorama graph uses (third-party, open source)
PACKS = ["mickmumpitz/ComfyUI-SplatKit-World", "mickmumpitz/ComfyUI-SplatKit", "mickmumpitz/ComfyUI-Mickmumpitz-Nodes",
         "ostris/ComfyUI-Krea2-Ostris-Edit", "cubiq/ComfyUI_essentials", "ssitu/ComfyUI_UltimateSDUpscale"]


def venv_python(venv):
    return os.path.join(venv, "Scripts", "python.exe") if WIN else os.path.join(venv, "bin", "python")


def run(*cmd, cwd=None):
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def clone(url, dest):
    if not os.path.isdir(os.path.join(dest, ".git")):
        run("git", "clone", "--depth", "1", url, dest)


def make_venv(folder):
    py = venv_python(os.path.join(folder, ".venv"))
    if not os.path.exists(py):
        run(sys.executable, "-m", "venv", os.path.join(folder, ".venv"))
        run(py, "-m", "pip", "install", "-U", "pip")
    return py


def setup_comfy():
    print("ComfyUI")
    clone("https://github.com/comfyanonymous/ComfyUI", COMFY)
    py = make_venv(COMFY)
    torch = ["torch", "torchvision", "torchaudio"]
    if NVIDIA and not MAC:
        run(py, "-m", "pip", "install", *torch, "--index-url", "https://download.pytorch.org/whl/cu128")
    else:
        run(py, "-m", "pip", "install", *torch)
    run(py, "-m", "pip", "install", "-r", os.path.join(COMFY, "requirements.txt"), "opencv-python", "gguf")
    nodes = os.path.join(COMFY, "custom_nodes")
    clone("https://github.com/city96/ComfyUI-GGUF", os.path.join(nodes, "ComfyUI-GGUF"))
    run(py, "-m", "pip", "install", "-r", os.path.join(nodes, "ComfyUI-GGUF", "requirements.txt"))
    import tempfile
    tv = subprocess.run([py, "-c", "import torch;print(torch.__version__.split('+')[0])"], capture_output=True, text=True).stdout.strip()
    pin = os.path.join(tempfile.gettempdir(), "motion-studio-constraints.txt")
    open(pin, "w").write(f"torch=={tv}\n")   # node packs must not swap PyTorch for another build
    for r in PACKS:
        d = os.path.join(nodes, r.split("/")[1])
        if not os.path.isdir(os.path.join(d, ".git")):
            run("git", "clone", "--depth", "1", "--recursive", f"https://github.com/{r}", d)
        if os.path.exists(os.path.join(d, "requirements.txt")):
            run(py, "-m", "pip", "install", "-r", os.path.join(d, "requirements.txt"), "-c", pin)
    for n in os.listdir(os.path.join(REPO, "comfy_nodes")):   # copy (not symlink) so it works on Windows without admin rights
        src, dst = os.path.join(REPO, "comfy_nodes", n), os.path.join(nodes, n)
        if os.path.islink(dst):
            os.unlink(dst)
        shutil.copytree(src, dst, dirs_exist_ok=True)
        print(f"  our node: {n}")


def setup_depth():
    print("Depth Pro 2")
    clone("https://github.com/apple-aiml-research/ml-depth-pro-2", DP2)
    py = make_venv(DP2)
    run(py, "-m", "pip", "install", "-e", DP2)


def setup_models():
    print("models")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("Install the downloader first:  pip install huggingface_hub")
    for repo, f, folder, name, gb in MODELS:
        dest_dir = os.path.join(COMFY, "models", *folder.split("/"))
        dest = os.path.join(dest_dir, name or os.path.basename(f))
        if os.path.exists(dest):
            print(f"  {os.path.basename(dest)} is already there")
            continue
        print(f"  {os.path.basename(dest)} ({gb} GB) ...", flush=True)
        os.makedirs(dest_dir, exist_ok=True)
        got = hf_hub_download(repo, f, local_dir=os.path.join(COMFY, "models", ".downloads"))
        shutil.move(got, dest)
    shutil.rmtree(os.path.join(COMFY, "models", ".downloads"), ignore_errors=True)


def main():
    args = sys.argv[1:]
    print(f"{platform.system()} {platform.machine()}, NVIDIA GPU: {'yes' if NVIDIA else 'no'}, installing into {HOME}")
    if "--list" in args:
        print("ComfyUI + ComfyUI-GGUF + comfy_nodes/*, PyTorch", "(CUDA 12.8)" if NVIDIA and not MAC else "")
        print("node packs:", ", ".join(PACKS))
        print("Depth Pro 2 (apple-aiml-research/ml-depth-pro-2)")
        for repo, f, folder, name, gb in MODELS:
            print(f"  {gb:5.2f} GB  {name or os.path.basename(f):70s} -> ComfyUI/models/{folder}")
        print(f"  {sum(m[4] for m in MODELS):5.1f} GB of models in total")
        return 0
    if not shutil.which("git"):
        sys.exit("Install git first (git-scm.com).")
    if "models" not in args:
        setup_comfy()
        setup_depth()
    setup_models()
    print("\nDone. Start the studio with  npm run dev  and open the Backdrop panel -> Create background.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
