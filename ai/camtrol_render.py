"""Modded CamTrol stage 1-2: Depth Pro 2 depth -> point cloud -> render the camera move (z-buffer splats) ->
classic OpenCV hole fill (Telea; no LaMa). Output frames feed Wan22CamTrolLatent (video model repairs + animates).

usage: camtrol_render.py IMAGE OUTDIR [--move pan_left|zoom_in|orbit] [--frames 49] [--amount 0.35]
"""
import argparse, json, os, subprocess, sys, math
import numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument('image'); ap.add_argument('outdir')
ap.add_argument('--move', default='pan_left'); ap.add_argument('--frames', type=int, default=49); ap.add_argument('--amount', type=float, default=0.35)
ap.add_argument('--wide', default='', help='outpainted version of IMAGE (extra pixels on the left); depth + points come from it')
ap.add_argument('--left', type=int, default=0)
a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
img = cv2.imread(a.image)[:, :, ::-1]; H, W = img.shape[:2]
srcimg = cv2.imread(a.wide)[:, :, ::-1] if a.wide else img; SH, SW = srcimg.shape[:2]; LEFT = a.left if a.wide else 0
pre = os.path.join(a.outdir, 'depth')
if not os.path.exists(pre + '.json'):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from venvpy import venv_python
    py = venv_python(os.path.join(os.path.expanduser(os.environ.get('MOTION_AI_HOME', '~/motion-ai')), 'ml-depth-pro-2', '.venv'))
    out = subprocess.run([py, os.path.join(os.path.dirname(__file__), 'dp2_depth.py'), a.wide or a.image, pre, '--width', str(SW)], capture_output=True, text=True)
    meta = json.loads(out.stdout.strip().splitlines()[-1]); json.dump(meta, open(pre + '.json', 'w'))
meta = json.load(open(pre + '.json'))
D = np.fromfile(pre + '.f32', '<f4').reshape(meta['h'], meta['w'])
D = cv2.resize(D, (SW, SH), interpolation=cv2.INTER_LINEAR)
th, tv = math.tan(math.radians(meta['hfov']) / 2), math.tan(math.radians(meta['vfov']) / 2)
u = ((np.arange(SW) + 0.5) / SW * 2 - 1)[None].repeat(SH, 0); v = (1 - (np.arange(SH) + 0.5) / SH * 2)[:, None].repeat(SW, 1)
P = np.stack([u * th * D, v * tv * D, -D], -1).reshape(-1, 3); C = srcimg.reshape(-1, 3)
med = float(np.median(D))
for i in range(a.frames):
    t = i / (a.frames - 1)
    if a.move == 'pan_left': cam, yaw = np.array([-a.amount * t, 0, 0]), 0.0
    elif a.move == 'zoom_in': cam, yaw = np.array([0, 0, -a.amount * 2 * t]), 0.0
    else:  # orbit around the scene centre
        ang = math.radians(15) * t; cam, yaw = np.array([med * math.sin(ang), 0, med * (1 - math.cos(ang))]) * -1, -ang
    Q = P - cam; c, s = math.cos(yaw), math.sin(yaw)
    x = c * Q[:, 0] - s * Q[:, 2]; z = s * Q[:, 0] + c * Q[:, 2]; y = Q[:, 1]
    ok = (z < -0.05)
    pxa = np.full(len(z), np.nan); pya = np.full(len(z), np.nan)
    pxa[ok] = ((x[ok] / -z[ok]) / th + 1) / 2 * SW - LEFT; pya[ok] = (1 - (y[ok] / -z[ok]) / tv) / 2 * SH
    # footprint: how far apart neighbouring source pixels land (mesh-like), but not across depth edges
    PX = pxa.reshape(SH, SW); PY = pya.reshape(SH, SW); DD = D
    gx = np.abs(np.diff(PX, axis=1, append=np.nan)); gy = np.abs(np.diff(PY, axis=0, append=np.nan))
    edge_x = np.abs(np.diff(np.log(DD), axis=1, append=0)) > 0.05; edge_y = np.abs(np.diff(np.log(DD), axis=0, append=0)) > 0.05
    gx[edge_x] = 1; gy[edge_y] = 1
    fp = np.clip(np.ceil(np.nan_to_num(np.maximum(gx, gy), nan=1)) + 1, 2, 8).astype(int).reshape(-1)
    ok = ok & np.isfinite(pxa)
    px, py, dz, col, k = pxa[ok], pya[ok], -z[ok], C[ok], fp[ok]
    frame = np.zeros((H, W, 3), np.uint8); zbuf = np.full(H * W, np.inf, np.float32)
    x0 = np.floor(px).astype(int); y0 = np.floor(py).astype(int)
    cand_i, cand_z, cand_c = [], [], []
    for ox in range(8):
        for oy in range(8):
            m = k > max(ox, oy); xi = x0[m] + ox; yi = y0[m] + oy
            v = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            cand_i.append(yi[v] * W + xi[v]); cand_z.append(dz[m][v]); cand_c.append(col[m][v])
    ci = np.concatenate(cand_i); cz = np.concatenate(cand_z).astype(np.float32); cc = np.concatenate(cand_c)
    np.minimum.at(zbuf, ci, cz)
    win = cz <= zbuf[ci]
    frame.reshape(-1, 3)[ci[win]] = cc[win]
    hit = np.isfinite(zbuf).reshape(H, W).astype(np.uint8)
    holes = (1 - hit) * 255
    if i == 0: frame = img.copy()
    else: frame = cv2.inpaint(np.ascontiguousarray(frame[:, :, ::-1]), holes.astype(np.uint8), 5, cv2.INPAINT_TELEA)[:, :, ::-1]
    cv2.imwrite(os.path.join(a.outdir, f'f{i:03d}.png'), frame[:, :, ::-1])
    if i in (0, a.frames // 2, a.frames - 1): cv2.imwrite(os.path.join(a.outdir, f'holes{i:03d}.png'), holes.astype(np.uint8))
print(json.dumps({'ok': True, 'frames': a.frames, 'hfov': meta['hfov'], 'median_depth': med}))
