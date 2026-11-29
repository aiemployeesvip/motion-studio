"""Fake in-between frames with Open-Frame-gen Nano (github.com/Deadly-pro/Open-Frame-gen, MIT, ~90K parameters).

Each pass puts one made-up frame between every two real ones (2x the frames), so 2 passes = 4x, 3 passes = 8x.
Nano is tiny and fast (well under a second per frame at 1280x720, even on a laptop GPU, and it runs on the CPU too),
but it was trained on frames that are close together: give it frames a few steps apart, not a whole camera move.

usage:
  frame_gen.py IN_DIR OUT_DIR [--passes 2]           frames f000.png, f001.png ... -> OUT_DIR/f000.png ...
  frame_gen.py IN.mp4 OUT.mp4 [--passes 1] [--fps N] smooth a video (the output plays 2^passes times the frames)

The weights (400 KB) download once to $MOTION_AI_HOME/open-frame-gen/nano_v17_best.pth.
Model code below: Open-Frame-gen's NanoModel (src/nano.py), MIT License,
Copyright (c) 2026 Prithivi Nair, Prajwal R, Madhav S, Rashmi N Ugarakhod.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HOME = os.path.expanduser(os.environ.get('MOTION_AI_HOME', '~/motion-ai'))
WEIGHTS = os.path.join(HOME, 'open-frame-gen', 'nano_v17_best.pth')
WEIGHTS_URL = 'https://github.com/Deadly-pro/Open-Frame-gen/raw/main/checkpoints/nano_v17_best.pth'


def _dw_conv(in_ch, out_ch, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False), nn.BatchNorm2d(in_ch), nn.LeakyReLU(0.1, inplace=True),
        nn.Conv2d(in_ch, out_ch, 1, bias=True), nn.BatchNorm2d(out_ch), nn.LeakyReLU(0.1, inplace=True))


class SEBlock(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        mid = max(ch // r, 4)
        self.fc = nn.Sequential(nn.Linear(ch, mid), nn.ReLU(inplace=True), nn.Linear(mid, ch), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(torch.mean(x, dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)


class NanoModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = _dw_conv(6, 48, stride=2); self.e2 = _dw_conv(48, 96, stride=2); self.e3 = _dw_conv(96, 128, stride=2)
        self.btn = _dw_conv(128, 96); self.se = SEBlock(96, r=8)
        self.d1 = _dw_conv(96 + 128, 96); self.d2 = _dw_conv(96 + 96, 64); self.d3 = _dw_conv(64 + 48, 32)
        self.head = nn.Sequential(nn.Conv2d(32, 32, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True), nn.Conv2d(32, 3, 3, 1, 1))
        self.register_buffer('_t', torch.tensor([0.5], dtype=torch.float32))

    def warp(self, img, flow):
        _, _, h, w = flow.shape
        gy, gx = torch.meshgrid(torch.linspace(-1, 1, h, device=flow.device, dtype=flow.dtype),
                                torch.linspace(-1, 1, w, device=flow.device, dtype=flow.dtype), indexing='ij')
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0) + torch.stack([flow[:, 0] * (2.0 / (w - 1.0)), flow[:, 1] * (2.0 / (h - 1.0))], dim=-1)
        return F.grid_sample(img, grid, mode='bilinear', padding_mode='border', align_corners=True)

    def forward(self, x):
        _, _, h, w = x.shape
        img0, img1 = x[:, :3], x[:, 3:]
        s1 = self.e1(F.avg_pool2d(x, 2)); s2 = self.e2(s1); s3 = self.e3(s2)
        u1 = self.d1(torch.cat([self.se(self.btn(s3)), s3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u1, size=(h // 8, w // 8), mode='bilinear', align_corners=False), s2], dim=1))
        u3 = self.d3(torch.cat([F.interpolate(u2, size=(h // 4, w // 4), mode='bilinear', align_corners=False), s1], dim=1))
        out = self.head(u3)
        flow = F.interpolate(out[:, :2], size=(h, w), mode='bilinear', align_corners=False) * 4.0
        mask = F.interpolate(torch.sigmoid(out[:, 2:3]), size=(h, w), mode='bilinear', align_corners=False)
        t = self._t[0]
        return torch.clamp(self.warp(img0, flow * t) * mask + self.warp(img1, flow * (t - 1.0)) * (1.0 - mask), 0.0, 1.0)


_MODEL = {}


def model():
    if 'm' not in _MODEL:
        if not os.path.exists(WEIGHTS):
            os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
            urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS + '.part'); os.replace(WEIGHTS + '.part', WEIGHTS)
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        m = NanoModel(); m.load_state_dict(torch.load(WEIGHTS, map_location='cpu')); m = m.to(dev).eval()
        if dev.type == 'cuda':
            m = m.half()
        _MODEL['m'], _MODEL['dev'] = m, dev
    return _MODEL['m'], _MODEL['dev']


def _tensor(img, dev, dtype):
    return torch.from_numpy(np.array(img, dtype=np.uint8)).to(dev).permute(2, 0, 1).to(dtype).div(255.0)


@torch.inference_mode()
def middle(a, b):
    """The frame halfway between two pictures (PIL or HxWx3 uint8). Returns a PIL image."""
    m, dev = model(); dtype = next(m.parameters()).dtype
    a, b = np.asarray(a.convert('RGB') if isinstance(a, Image.Image) else a), np.asarray(b.convert('RGB') if isinstance(b, Image.Image) else b)
    h, w = a.shape[:2]; ph, pw = (-h) % 16, (-w) % 16          # Nano needs sizes divisible by 16
    x = torch.cat([_tensor(a, dev, dtype), _tensor(b, dev, dtype)], 0)[None]
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='replicate')
    y = m(x)[0, :, :h, :w]
    return Image.fromarray(y.mul(255).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy())


def double(frames):
    """[f0, f1, f2] -> [f0, f0.5, f1, f1.5, f2]"""
    out = []
    for i in range(len(frames) - 1):
        out += [frames[i], middle(frames[i], frames[i + 1])]
    return out + frames[-1:]


def smooth(frames, passes=2):
    for _ in range(passes):
        frames = double(frames)
    return frames


def _probe_fps(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate', '-of', 'csv=p=0', path],
                       capture_output=True, text=True)
    try:
        n, d = r.stdout.strip().split('/'); return float(n) / float(d)
    except ValueError:
        return 24.0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('--passes', type=int, default=2); ap.add_argument('--fps', type=float, default=0)
    a = ap.parse_args(); t0 = time.time()
    if os.path.isdir(a.src):
        frames = [Image.open(p).convert('RGB') for p in sorted(glob.glob(os.path.join(a.src, 'f*.png')))]
        out = smooth(frames, a.passes)
        os.makedirs(a.out, exist_ok=True)
        for i, f in enumerate(out):
            f.save(os.path.join(a.out, f'f{i:03d}.png'))
    else:
        tmp = tempfile.mkdtemp(prefix='framegen_')
        fps = a.fps or _probe_fps(a.src) * (2 ** a.passes)
        subprocess.run(['ffmpeg', '-v', 'error', '-i', a.src, os.path.join(tmp, 'f%04d.png')], check=True)
        frames = [Image.open(p).convert('RGB') for p in sorted(glob.glob(os.path.join(tmp, 'f*.png')))]
        out = smooth(frames, a.passes)
        for i, f in enumerate(out):
            f.save(os.path.join(tmp, f'o{i:05d}.png'))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(fps), '-i', os.path.join(tmp, 'o%05d.png'),
                        '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', a.out], check=True)
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({'ok': True, 'frames_in': len(frames), 'frames_out': len(out), 'seconds': round(time.time() - t0, 1)}))
