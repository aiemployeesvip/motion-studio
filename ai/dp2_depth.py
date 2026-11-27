"""Depth Pro 2 (Apple) → depth map + floor plane + lens for a backdrop image.

usage: dp2_depth.py IMAGE OUT_PREFIX [--size L] [--width 512]
writes OUT_PREFIX.f32 (float32 metres, row-major, top row first) and prints JSON:
  {w, h, hfov, vfov, floor: {normal:[x,y,z], d}, camHeight, seconds, device}
Camera coords: x right, y up, camera looks down -z. A pixel's point = (u*tan(hfov/2)*D, v*tan(vfov/2)*D, -D).
The floor plane satisfies normal·p + d = 0 with normal pointing up (towards the camera).
NOTE: Depth Pro 2 weights are under Apple's research-only licence (apple-amlr).
"""
import json, time, argparse
import numpy as np
from PIL import Image
import torch
from functools import partial
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from depth_pro_2 import DepthPro2, load_rgb
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator

ap = argparse.ArgumentParser()
ap.add_argument('image'); ap.add_argument('out')
ap.add_argument('--size', default='L', choices=['S', 'B', 'L', 'H'])
ap.add_argument('--width', type=int, default=512, help='width of the saved depth grid')
ap.add_argument('--max', type=int, default=1024, help='largest side the model sees')
a = ap.parse_args()
t0 = time.time()

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
prec = torch.bfloat16 if dev.type == 'cuda' else torch.float32
model = DepthPro2.from_pretrained(f'apple/DepthPro2-{a.size}', precision=prec)
model.fov = FOVEstimator(prec)
model.fov.load_state_dict(load_file(hf_hub_download('apple/DepthPro2-focal', 'model.safetensors')))
model = model.to(dev).eval()
image, f_px = load_rgb(a.image)  # f_px from EXIF when the photo has it
H0, W0 = image.shape[:2]
# the room only needs a ~512-wide grid: work at <= MAX px so it fits next to the voice model on 8 GB
k = min(1.0, a.max / max(H0, W0))
if k < 1:
    image = np.asarray(Image.fromarray(image).resize((round(W0 * k), round(H0 * k)), Image.LANCZOS))
    if f_px is not None: f_px *= k
    H0, W0 = image.shape[:2]
try:
    with torch.no_grad():
        pred = model.infer(to_normalized_tensor(image, device=dev), f_px=f_px)
except torch.OutOfMemoryError:  # graphics card busy (voices loaded): do it on the processor instead
    model = model.to('cpu').float(); model.fov = model.fov.float(); dev = torch.device('cpu')
    torch.cuda.empty_cache()
    with torch.no_grad():
        pred = model.infer(to_normalized_tensor(image, device=dev), f_px=f_px)
D = pred['depth'].float().cpu().numpy()
focal = float(pred['focallength_px'])
hf = 2 * np.arctan(W0 / (2 * focal))
finite = np.isfinite(D) & (D > 0)
far = float(np.percentile(D[finite], 99)) if finite.any() else 50.0
sky = (~finite) | (D > far * 1.5)
D = np.where(sky, far * 1.5, D)  # sky / infinitely far: push it back behind everything
del model
if dev.type == 'cuda': torch.cuda.empty_cache()

# resize to the output grid with the image's own aspect
w = a.width; h = max(2, round(w * H0 / W0))
Dg = np.asarray(Image.fromarray(D.astype(np.float32)).resize((w, h), Image.BILINEAR), dtype=np.float32)
SKg = np.asarray(Image.fromarray(sky.astype(np.float32)).resize((w, h), Image.BILINEAR), dtype=np.float32)
vf = 2 * np.arctan(np.tan(hf / 2) * H0 / W0)

# points in camera space
u = (np.arange(w) + 0.5) / w * 2 - 1
v = 1 - (np.arange(h) + 0.5) / h * 2
U, V = np.meshgrid(u, v)
P = np.stack([U * np.tan(hf / 2) * Dg, V * np.tan(vf / 2) * Dg, -Dg], -1)

# floor: RANSAC plane over the lower half of the picture, normal must point roughly up
lower = P[h // 2:][SKg[h // 2:] < 0.5].reshape(-1, 3)
rng = np.random.default_rng(0)
if len(lower) > 4000: lower = lower[rng.choice(len(lower), 4000, replace=False)]
best, best_n = None, -1
tol = 0.02 * float(np.median(Dg))
for _ in range(600):
    p = lower[rng.choice(len(lower), 3, replace=False)]
    n = np.cross(p[1] - p[0], p[2] - p[0]); ln = np.linalg.norm(n)
    if ln < 1e-9: continue
    n /= ln
    if n[1] < 0: n = -n
    if n[1] < 0.6: continue  # not a floor (wall / furniture side)
    d = -n @ p[0]
    if d <= 0: continue      # camera must be above it
    inl = np.abs(lower @ n + d) < tol
    c = int(inl.sum())
    if c > best_n: best_n, best = c, inl
floor = None
if best is not None:
    q = lower[best]; c = q.mean(0)
    _, _, vt = np.linalg.svd(q - c)
    n = vt[2] / np.linalg.norm(vt[2])
    if n[1] < 0: n = -n
    floor = {'normal': [float(n[0]), float(n[1]), float(n[2])], 'd': float(-n @ c), 'inliers': best_n / len(lower)}

Dg.astype('<f4').tofile(a.out + '.f32')
print(json.dumps({'w': w, 'h': h, 'hfov': float(np.degrees(hf)), 'focal': focal, 'model': f'DepthPro2-{a.size}', 'vfov': float(np.degrees(vf)), 'floor': floor,
                  'camHeight': floor['d'] if floor else None, 'near': float(Dg.min()), 'far': far,
                  'seconds': round(time.time() - t0, 2), 'device': dev.type}))
