#!/usr/bin/env python3
"""Start the local ComfyUI for Motion Studio on Windows, macOS or Linux (127.0.0.1:8188).

Keeps 2.5 GB of VRAM free for Depth Pro 2 and doesn't cache models between runs (8 GB GPUs). On Linux with systemd it
also gets its own memory fence (COMFY_MEM_MAX, default 26G), so a huge step can only stop ComfyUI, not the desktop.
Returns when ComfyUI answers (or after 2 minutes). Log: <data>/logs/comfyui.log
"""
import os, platform, shutil, subprocess, sys, time, urllib.request
from venvpy import venv_python, data_dir

HOME = os.path.expanduser(os.environ.get('MOTION_AI_HOME', '~/motion-ai'))
COMFY = os.path.join(HOME, 'ComfyUI')


def up():
    try:
        urllib.request.urlopen('http://127.0.0.1:8188/system_stats', timeout=2)
        return True
    except OSError:
        return False


if up():
    sys.exit(0)
logs = os.path.join(data_dir(), 'logs'); os.makedirs(logs, exist_ok=True)
cmd = [venv_python(os.path.join(COMFY, '.venv')), 'main.py', '--listen', '127.0.0.1', '--port', '8188', '--disable-auto-launch',
       '--reserve-vram', '2.5', '--cache-none']
if platform.system() == 'Linux' and shutil.which('systemd-run'):
    cmd = ['systemd-run', '--user', '--scope', '--quiet', '-p', f"MemoryMax={os.environ.get('COMFY_MEM_MAX', '26G')}", '-p', 'MemorySwapMax=4G'] + cmd
kw = {'cwd': COMFY, 'stdin': subprocess.DEVNULL, 'stdout': open(os.path.join(logs, 'comfyui.log'), 'a'), 'stderr': subprocess.STDOUT,
      'env': {**os.environ, 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}}
if platform.system() == 'Windows':
    kw['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
else:
    kw['start_new_session'] = True
subprocess.Popen(cmd, **kw)
for _ in range(120):
    if up():
        sys.exit(0)
    time.sleep(1)
sys.exit(f"ComfyUI did not start, see {os.path.join(logs, 'comfyui.log')}")
