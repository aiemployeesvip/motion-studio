"""360° depth from an equirectangular panorama: cube faces -> Depth Pro 2 per face -> scale alignment -> fusion.

Each cube face is a pinhole view with a known lens (100° so neighbouring faces overlap). Depth Pro 2 runs on each
face separately, so faces disagree slightly on scale; in the overlaps we solve one scale per face (front = 1, a global
least-squares fit in log space) and then blend the faces into one equirect distance map, each face weighted towards
its centre so the seams fade out.

usage: pano_depth.py PANO.png OUT_PREFIX [--face 1536] [--fov 100] [--out-width 2048] [--size L]
writes OUT_PREFIX.f32 (float32 distance along each ray, metres, H x W, top row first), OUT_PREFIX.json
(w, h, camHeight = distance down to the floor) and OUT_PREFIX_depth.png (a preview).
"""
import argparse, json, math, time
import numpy as np
from PIL import Image
import torch

ap = argparse.ArgumentParser()
ap.add_argument('pano'); ap.add_argument('out')
ap.add_argument('--face', type=int, default=1536); ap.add_argument('--fov', type=float, default=100.0)
ap.add_argument('--out-width', type=int, default=2048); ap.add_argument('--size', default='L')
a = ap.parse_args()
t0 = time.time()
Image.MAX_IMAGE_PIXELS = None
pano = np.asarray(Image.open(a.pano).convert('RGB'), dtype=np.float32)
PH, PW = pano.shape[:2]

# cube faces: forward direction, right, up (camera looks along -z; x right, y up)
FACES = {
    'front': ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
    'right': ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    'back': ((0, 0, 1), (-1, 0, 0), (0, 1, 0)),
    'left': ((-1, 0, 0), (0, 0, -1), (0, 1, 0)),
    'up': ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    'down': ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
}


def dir_to_erp(d):
    lon = np.arctan2(d[..., 0], -d[..., 2]); lat = np.arcsin(np.clip(d[..., 1], -1, 1))
    return (lon / (2 * math.pi) + 0.5), (0.5 - lat / math.pi)


def sample(img, u, v):
    H, W = img.shape[:2]
    x = (u * W - 0.5) % W; y = np.clip(v * H - 0.5, 0, H - 1)
    x0 = np.floor(x).astype(int); y0 = np.clip(np.floor(y).astype(int), 0, H - 2)
    fx = (x - x0)[..., None] if img.ndim == 3 else (x - x0); fy = (y - y0)[..., None] if img.ndim == 3 else (y - y0)
    x1 = (x0 + 1) % W
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x1] * fx * fy)


S = a.face
tanh = math.tan(math.radians(a.fov) / 2)
focal = (S / 2) / tanh
g = (np.arange(S) + 0.5) / S * 2 - 1
GX, GY = np.meshgrid(g * tanh, -g * tanh)            # image-plane coordinates of each face pixel

# ---- Depth Pro 2 ----
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
prec = torch.bfloat16 if dev.type == 'cuda' else torch.float32
model = DepthPro2.from_pretrained(f'apple/DepthPro2-{a.size}', precision=prec)
model.fov = FOVEstimator(prec)
model.fov.load_state_dict(load_file(hf_hub_download('apple/DepthPro2-focal', 'model.safetensors')))
model = model.to(dev).eval()

faces = {}
for name, (f, r, up) in FACES.items():
    f, r, up = map(np.array, (f, r, up))
    dirs = f[None, None] + GX[..., None] * r[None, None] + GY[..., None] * up[None, None]
    ray_len = np.linalg.norm(dirs, axis=-1)            # z-depth -> distance along the ray
    u, v = dir_to_erp(dirs / ray_len[..., None])
    img = sample(pano, u, v).clip(0, 255).astype(np.uint8)
    with torch.no_grad():
        D = model.infer(to_normalized_tensor(img, device=dev), f_px=focal)['depth'].float().cpu().numpy()
    D = np.where(np.isfinite(D) & (D > 0), D, np.nan)
    faces[name] = {'f': f, 'r': r, 'up': up, 'dist': D * ray_len}
    Image.fromarray(img).save(f'{a.out}_face_{name}.jpg', quality=88)
    print(f'face {name}: median {np.nanmedian(D):.2f} m', flush=True)
del model; torch.cuda.empty_cache()
print(f'depth done {time.time() - t0:.0f}s', flush=True)

# ---- equirect output grid and each face's view of it ----
OW = a.out_width; OH = OW // 2
uo = (np.arange(OW) + 0.5) / OW; vo = (np.arange(OH) + 0.5) / OH
LON, LAT = np.meshgrid((uo - 0.5) * 2 * math.pi, (0.5 - vo) * math.pi)
D3 = np.stack([np.cos(LAT) * np.sin(LON), np.sin(LAT), -np.cos(LAT) * np.cos(LON)], -1)


def face_lookup(fc):
    z = D3 @ fc['f']
    ok = z > 1e-6
    x = np.where(ok, (D3 @ fc['r']) / np.maximum(z, 1e-6), 9); y = np.where(ok, (D3 @ fc['up']) / np.maximum(z, 1e-6), 9)
    inside = ok & (np.abs(x) < tanh) & (np.abs(y) < tanh)
    px = (x / tanh + 1) / 2 * S - 0.5; py = (1 - (y / tanh + 1) / 2) * S - 0.5
    xi = np.clip(np.round(px).astype(int), 0, S - 1); yi = np.clip(np.round(py).astype(int), 0, S - 1)
    val = np.where(inside, fc['dist'][yi, xi], np.nan)
    # weight: 1 at the face centre, falling to 0 at its edge (seams fade out)
    w = np.where(inside, np.clip(1 - np.maximum(np.abs(x), np.abs(y)) / tanh, 0, 1) ** 2, 0)
    return val, w


look = {n: face_lookup(fc) for n, fc in faces.items()}
names = list(faces)

# ---- per-face scale from the overlaps: minimise sum (log s_i - log s_j - log(d_j/d_i))^2, s_front = 1 ----
rows, rhs, wts = [], [], []
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        vi, _ = look[names[i]]; vj, _ = look[names[j]]
        both = np.isfinite(vi) & np.isfinite(vj)
        if both.sum() < 500: continue
        lr = np.log(vj[both]) - np.log(vi[both])
        row = np.zeros(len(names)); row[i] = 1; row[j] = -1
        rows.append(row); rhs.append(np.median(lr)); wts.append(math.sqrt(both.sum()))
        print(f'overlap {names[i]}-{names[j]}: {both.sum()} px, disagreement x{math.exp(np.median(lr)):.3f}', flush=True)
A = np.array(rows) * np.array(wts)[:, None]; b = np.array(rhs) * np.array(wts)
A = np.vstack([A, np.eye(len(names))[0] * 1000]); b = np.append(b, 0)    # pin front = 1
logs = np.linalg.lstsq(A, b, rcond=None)[0]
scale = {n: math.exp(l) for n, l in zip(names, logs)}
print('face scales:', {n: round(s, 3) for n, s in scale.items()}, flush=True)

# ---- fuse (weighted mean of log distance) ----
num = np.zeros((OH, OW)); den = np.zeros((OH, OW))
for n in names:
    val, w = look[n]
    ok = np.isfinite(val) & (w > 0)
    num[ok] += w[ok] * np.log(val[ok] * scale[n]); den[ok] += w[ok]
dist = np.exp(num / np.maximum(den, 1e-9)).astype(np.float32)
dist[den == 0] = np.nanmedian(dist[den > 0])
far = float(np.percentile(dist, 99.5)); dist = np.minimum(dist, far * 1.2)

# camera height above the floor: points below the horizon that look like floor
pts_y = -D3[..., 1] * dist
below = (LAT < -math.radians(35))
cam_h = float(np.median(pts_y[below])) if below.any() else 1.5

dist.astype('<f4').tofile(a.out + '.f32')
json.dump({'w': OW, 'h': OH, 'camHeight': cam_h, 'near': float(dist.min()), 'far': far, 'faceScales': scale,
           'seconds': round(time.time() - t0, 1)}, open(a.out + '.json', 'w'))
inv = 1 / dist; inv = (inv - inv.min()) / (inv.max() - inv.min() + 1e-9)
Image.fromarray((inv * 255).astype(np.uint8)).save(a.out + '_depth.png')
print(json.dumps({'ok': True, 'w': OW, 'h': OH, 'camHeight': round(cam_h, 3), 'seconds': round(time.time() - t0, 1)}))
