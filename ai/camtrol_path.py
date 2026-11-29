"""Every CamTrol camera motion, rendered from a 3D point cloud on the GPU (the fast "last frame + fake frames" way).

  moves                                  print the motion list (camtrol_moves.json) as JSON
  parse  "zoom in then pan left"         a move from words: ' then ' / ' > ' = one after another, '+' / ' and ' / ',' = together
  end    SHOT.png OUTDIR --move M        render the camera's LAST view from the shot's point cloud
         [--target U,V]                  ...or fly toward the spot you clicked (0..1 across / down the shot)
         [--path-file FILE]              ...or follow a recorded path ({"path": {t, px, py, pz, yaw, pitch, roll}}):
                                         OUTDIR/end_raw.png + end_mask.png (white = holes and stretched spots to paint)
  keys   SHOT.png END.png OUTDIR --move M --frames 97 --every 4
                                         keyframes k000.png... from BOTH point clouds (the shot's and the finished last
                                         frame's), so what the camera discovers is the same all the way through

Camera coords: x right, y up, looking down -z (like dp2_depth.py). Distances scale with the scene's median depth,
so a move looks the same in a closet or a hall. Depth Pro 2 runs in its own venv (dp2_depth.py).
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

AI = os.path.dirname(os.path.abspath(__file__))
CATALOG = json.load(open(os.path.join(AI, 'camtrol_moves.json')))
SIZE = {'dolly': 0.30, 'x': 0.22, 'y': 0.15, 'yaw': 18.0, 'pitch': 10.0, 'roll': 15.0, 'orbit': 20.0}   # Scale II
PRIM = {'zoom_in': ('dolly', 1), 'zoom_out': ('dolly', -1), 'pan_left': ('yaw', 1), 'pan_right': ('yaw', -1),
        'tilt_up': ('pitch', 1), 'tilt_down': ('pitch', -1), 'truck_left': ('x', -1), 'truck_right': ('x', 1),
        'pedestal_up': ('y', 1), 'pedestal_down': ('y', -1), 'roll_cw': ('roll', -1), 'roll_acw': ('roll', 1),
        'rotate_cw': ('orbit', -1), 'rotate_acw': ('orbit', 1)}
WORDS = {'zoom in': 'zoom_in', 'push in': 'zoom_in', 'dolly in': 'zoom_in', 'zoom out': 'zoom_out', 'pull out': 'zoom_out',
         'dolly out': 'zoom_out', 'pan left': 'pan_left', 'pan right': 'pan_right', 'tilt up': 'tilt_up', 'tilt down': 'tilt_down',
         'truck left': 'truck_left', 'truck right': 'truck_right', 'slide left': 'truck_left', 'slide right': 'truck_right',
         'pedestal up': 'pedestal_up', 'pedestal down': 'pedestal_down', 'crane up': 'pedestal_up', 'crane down': 'pedestal_down',
         'boom up': 'pedestal_up', 'boom down': 'pedestal_down', 'roll cw': 'roll_cw', 'roll clockwise': 'roll_cw',
         'roll acw': 'roll_acw', 'roll anticlockwise': 'roll_acw', 'roll counterclockwise': 'roll_acw',
         'rotate cw': 'rotate_cw', 'rotate clockwise': 'rotate_cw', 'orbit right': 'rotate_cw', 'arc right': 'rotate_cw',
         'rotate acw': 'rotate_acw', 'rotate anticlockwise': 'rotate_acw', 'rotate counterclockwise': 'rotate_acw',
         'orbit left': 'rotate_acw', 'arc left': 'rotate_acw'}


def all_moves():
    return {m['id']: m for g in CATALOG['groups'] for m in g['moves']}


def parse(spec):
    """A catalog id, a primitive, or words like 'zoom in then pan left + tilt up'.
    Returns segments (a list) or {'path': {...}} (a CamTrol clip's measured motion), or raises ValueError."""
    if isinstance(spec, dict):
        return spec
    spec = str(spec).strip()
    moves = all_moves()
    pick = moves.get(spec) or next((m for m in moves.values() if m['label'].lower() == spec.lower()), None)
    if pick:
        return {'path': pick['path']} if 'path' in pick else pick['segments']
    segs = []
    for part in re.split(r'\s*(?:\bthen\b|>|->|→)\s*', spec.lower()):
        seg = []
        for bit in re.split(r'\s*(?:\+|,|&|\band\b)\s*', part):
            bit = re.sub(r'[^a-z ]', ' ', bit).strip(); bit = re.sub(r'\s+', ' ', bit).replace('_', ' ')
            if not bit:
                continue
            p = WORDS.get(bit) or (bit.replace(' ', '_') if bit.replace(' ', '_') in PRIM else None)
            if not p:
                raise ValueError(f"don't know the camera motion {bit!r}")
            seg.append(p)
        if seg:
            segs.append(seg)
    if not segs:
        raise ValueError('no camera motion given')
    return segs


def ease(t):
    return t * t * (3 - 2 * t)


def pose(segs, t, scale, med):
    """Camera (position, 3x3 rotation whose columns are the camera's right/up/back axes) at time t in 0..1.
    segs: named segments, or {'path': {t: [...], dolly/x/y/yaw/pitch/roll/orbit: [...]}} sampled over time
    (optionally px/py/pz: the camera's position itself, in units of the scene's median depth)."""
    v = dict.fromkeys(SIZE, 0.0)
    explicit = None
    if isinstance(segs, dict):
        p = segs['path']; tt = p['t']
        g = lambda k: float(np.interp(t, tt, p[k])) if k in p else 0.0
        if all(k in p for k in ('px', 'py', 'pz')):          # a clicked spot or a flown path: positions as given
            explicit = np.array([g('px'), g('py'), g('pz')]) * med
            for k in ('yaw', 'pitch', 'roll'):
                v[k] = g(k)
        else:
            for k in SIZE:
                v[k] = g(k) * scale
    else:
        T = ease(t) * len(segs)
        for i, seg in enumerate(segs):
            f = min(1.0, max(0.0, T - i))
            for p in seg:
                k, sgn = PRIM[p]
                v[k] += sgn * SIZE[k] * scale * f
    r = math.radians
    def Ry(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    def Rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    def Rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    orb = r(v['orbit'])
    pivot = np.array([0.0, 0.0, -med])
    pos = pivot + Ry(orb) @ np.array([0.0, 0.0, med])          # orbit: circle the middle of the scene, facing it
    R = Ry(orb + r(v['yaw'])) @ Rx(r(v['pitch'])) @ Rz(r(v['roll']))
    pos = pos + R @ np.array([v['x'] * med, 0.0, -v['dolly'] * med]) + np.array([0.0, v['y'] * med, 0.0])
    return (explicit if explicit is not None else pos), R


def toward(D, th, tv, u, v, amount):
    """A path that flies toward the clicked spot (u, v in 0..1) and turns to face it, stopping short of it."""
    import cv2
    H, W = D.shape
    x0, y0 = min(W - 1, max(0, int(u * W))), min(H - 1, max(0, int(v * H)))
    d = float(np.median(D[max(0, y0 - 3):y0 + 4, max(0, x0 - 3):x0 + 4]))
    P = np.array([(2 * u - 1) * th * d, (1 - 2 * v) * tv * d, -d])
    f = min(0.8, 0.5 * amount)                                   # Scale II = halfway there
    end = P * f; look = P - end
    yaw = math.degrees(math.atan2(-look[0], -look[2])); pitch = math.degrees(math.atan2(look[1], math.hypot(look[0], look[2])))
    med = float(np.median(D)); T = [i / 8 for i in range(9)]; e = [ease(t) for t in T]
    return {'path': {'t': T, 'px': [round(end[0] * k / med, 5) for k in e], 'py': [round(end[1] * k / med, 5) for k in e],
                     'pz': [round(end[2] * k / med, 5) for k in e], 'yaw': [round(yaw * k, 3) for k in e], 'pitch': [round(pitch * k, 3) for k in e]}}


# ---------- depth + point cloud ----------

def depth(image, pre, width):
    if not os.path.exists(pre + '.json'):
        sys.path.insert(0, AI)
        from venvpy import venv_python
        py = venv_python(os.path.join(os.path.expanduser(os.environ.get('MOTION_AI_HOME', '~/motion-ai')), 'ml-depth-pro-2', '.venv'))
        out = subprocess.run([py, os.path.join(AI, 'dp2_depth.py'), image, pre, '--width', str(width)], capture_output=True, text=True)
        if out.returncode != 0:
            raise SystemExit(json.dumps({'ok': False, 'error': 'Depth Pro 2: ' + (out.stderr or out.stdout).strip()[-300:]}))
        json.dump(json.loads(out.stdout.strip().splitlines()[-1]), open(pre + '.json', 'w'))
    meta = json.load(open(pre + '.json'))
    return np.fromfile(pre + '.f32', '<f4').reshape(meta['h'], meta['w']), meta


class Cloud:
    """A picture lifted into 3D: one point per pixel, plus how big each point's splat must be to leave no cracks."""

    def __init__(self, img, D, th, tv, pos=None, R=None):
        import torch
        self.torch = torch
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        H, W = img.shape[:2]
        import cv2
        D = cv2.resize(D, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        u = ((np.arange(W) + 0.5) / W * 2 - 1)[None].repeat(H, 0); v = (1 - (np.arange(H) + 0.5) / H * 2)[:, None].repeat(W, 1)
        P = np.stack([u * th * D, v * tv * D, -D], -1).reshape(-1, 3)
        if pos is not None:                                       # a picture taken from another camera: into world space
            P = P @ R.T + pos
        self.P = torch.tensor(P, dtype=torch.float32, device=self.dev)
        self.C = torch.tensor(img.reshape(-1, 3), dtype=torch.uint8, device=self.dev)
        logD = np.log(np.maximum(D, 1e-3))
        self.edge_x = torch.tensor(np.abs(np.diff(logD, axis=1, append=logD[:, -1:])) > 0.05, device=self.dev)
        self.edge_y = torch.tensor(np.abs(np.diff(logD, axis=0, append=logD[-1:])) > 0.05, device=self.dev)
        # "flying pixels": on a depth edge (a window bar in front of the far outside) the depth comes out in between
        # the two, so those points float in mid-air and smear into streaks when the camera moves. Leave them out.
        k5 = np.ones((5, 5), np.uint8)
        lo, hi = cv2.erode(logD, k5), cv2.dilate(logD, k5)
        flying = (hi - lo > 0.3) & (logD - lo > 0.08) & (hi - logD > 0.08)
        self.keep = torch.tensor(~flying.reshape(-1), device=self.dev)
        self.H, self.W = H, W

    def render(self, pos, R, th, tv, H, W):
        """-> (rgb uint8 HxWx3, hit bool HxW, depth HxW, stretched bool HxW)"""
        torch = self.torch
        Rt = torch.tensor(R, dtype=torch.float32, device=self.dev); cam = torch.tensor(pos, dtype=torch.float32, device=self.dev)
        Q = (self.P - cam) @ Rt                                   # world -> camera
        z = -Q[:, 2]
        ok = (z > 1e-3) & self.keep
        zs = torch.where(ok, z, torch.ones_like(z))
        px = ((Q[:, 0] / zs) / th + 1) / 2 * W; py = (1 - (Q[:, 1] / zs) / tv) / 2 * H
        PX = px.view(self.H, self.W); PY = py.view(self.H, self.W)
        gx = torch.zeros_like(PX); gx[:, :-1] = (PX[:, 1:] - PX[:, :-1]).abs()
        gy = torch.zeros_like(PY); gy[:-1] = (PY[1:] - PY[:-1]).abs()
        g = torch.maximum(torch.where(self.edge_x, torch.zeros_like(gx), gx), torch.where(self.edge_y, torch.zeros_like(gy), gy))
        fp = torch.clamp(torch.ceil(g) + 1, 1, 8).view(-1).to(torch.int64)
        ok = ok & torch.isfinite(px) & torch.isfinite(py) & (px > -8) & (px < W + 8) & (py > -8) & (py < H + 8)
        idx = torch.nonzero(ok).squeeze(1)
        x0 = torch.floor(px[idx] - (fp[idx] - 1) / 2).to(torch.int64); y0 = torch.floor(py[idx] - (fp[idx] - 1) / 2).to(torch.int64)
        zq = (z[idx] * 4096).clamp(max=2 ** 40).to(torch.int64)
        key = torch.full((H * W,), 2 ** 62, dtype=torch.int64, device=self.dev)
        k = fp[idx]
        for ox in range(8):
            for oy in range(8):
                m = k > max(ox, oy)
                if not bool(m.any()):
                    continue
                xi = x0[m] + ox; yi = y0[m] + oy
                v = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
                key.scatter_reduce_(0, (yi[v] * W + xi[v]), (zq[m][v] << 21) | idx[m][v], reduce='amin')
        hit = key < 2 ** 62
        win = (key & ((1 << 21) - 1))[hit]
        rgb = torch.zeros((H * W, 3), dtype=torch.uint8, device=self.dev); rgb[hit] = self.C[win]
        dep = torch.zeros(H * W, device=self.dev); dep[hit] = z[win]
        st = torch.zeros(H * W, dtype=torch.bool, device=self.dev); st[hit] = fp[win] >= 5
        return (rgb.view(H, W, 3).cpu().numpy(), hit.view(H, W).cpu().numpy(), dep.view(H, W).cpu().numpy(), st.view(H, W).cpu().numpy())


def load(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert('RGB'))


def save(path, arr):
    from PIL import Image
    Image.fromarray(arr).save(path)


def lens(meta):
    return math.tan(math.radians(meta['hfov']) / 2), math.tan(math.radians(meta['vfov']) / 2)


def cmd_end(a):
    import cv2
    img = load(a.shot); H, W = img.shape[:2]; os.makedirs(a.outdir, exist_ok=True)
    D, meta = depth(a.shot, os.path.join(a.outdir, 'shot_depth'), min(W, 1024))
    th, tv = lens(meta); med = float(np.median(D))
    if a.target:
        u, v = (float(x) for x in a.target.split(','))
        segs = toward(D, th, tv, u, v, a.scale)
    elif a.path_file:
        segs = json.load(open(a.path_file))
        if 'path' not in segs or 't' not in segs['path']:
            raise SystemExit(json.dumps({'ok': False, 'error': 'the recorded path is empty'}))
    else:
        segs = parse(a.move)
    pos, R = pose(segs, 1.0, a.scale, med)
    rgb, hit, _, st = Cloud(img, D, th, tv).render(pos, R, th, tv, H, W)
    st = cv2.morphologyEx(st.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0   # only big stretched patches, not noisy depth
    mask = ((~hit) | st).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((a.dilate, a.dilate), np.uint8))   # a margin so the painted part blends in
    rgb = cv2.inpaint(np.ascontiguousarray(rgb), ((~hit).astype(np.uint8) * 255), 3, cv2.INPAINT_TELEA)   # rough colours under the paint
    save(os.path.join(a.outdir, 'end_raw.png'), rgb); save(os.path.join(a.outdir, 'end_mask.png'), mask)
    json.dump({'med': med, 'hfov': meta['hfov'], 'vfov': meta['vfov'], 'segments': segs, 'scale': a.scale},
              open(os.path.join(a.outdir, 'path.json'), 'w'))
    print(json.dumps({'ok': True, 'holes': round(float((mask > 0).mean()), 3), 'kind': 'path' if isinstance(segs, dict) else 'segments'}))


def cmd_keys(a):
    import cv2
    shot = load(a.shot); end = load(a.end); H, W = shot.shape[:2]
    if end.shape[:2] != (H, W):
        end = cv2.resize(end, (W, H), interpolation=cv2.INTER_LANCZOS4)
    os.makedirs(a.outdir, exist_ok=True)
    info = json.load(open(os.path.join(a.work, 'path.json')))
    th, tv = math.tan(math.radians(info['hfov']) / 2), math.tan(math.radians(info['vfov']) / 2)
    D0, _ = depth(a.shot, os.path.join(a.work, 'shot_depth'), min(W, 1024))
    D1, _ = depth(a.end, os.path.join(a.work, 'end_depth'), min(W, 1024))
    segs, med = info['segments'], info['med']
    A = Cloud(shot, D0, th, tv)
    pe, Re = pose(segs, 1.0, info['scale'], med)
    # Depth Pro guesses each picture's scale on its own: match the last frame's depth to the shot's where they overlap
    _, hit, dep, _ = A.render(pe, Re, th, tv, H, W)
    D1r = cv2.resize(D1, (W, H), interpolation=cv2.INTER_LINEAR)
    good = hit & (dep > 0) & (D1r > 0)
    k = float(np.median(dep[good] / D1r[good])) if good.sum() > 500 else 1.0
    B = Cloud(end, D1 * k, th, tv, pos=pe, R=Re)
    n = a.frames
    keys = list(range(0, n, a.every)) + ([n - 1] if (n - 1) % a.every else [])
    for j, i in enumerate(keys):
        t = i / (n - 1)
        if i == 0:
            frame = shot
        elif i == n - 1:
            frame = end
        else:
            p, R = pose(segs, t, info['scale'], med)
            ca, ha, za, _ = A.render(p, R, th, tv, H, W)
            cb, hb, zb, _ = B.render(p, R, th, tv, H, W)
            w = ease(t)
            both = ha & hb
            near_a = both & (za < zb * 0.97); near_b = both & (zb < za * 0.97); mix = both & ~near_a & ~near_b
            out = np.zeros_like(ca, dtype=np.float32)
            out[ha & ~hb] = ca[ha & ~hb]; out[hb & ~ha] = cb[hb & ~ha]
            out[near_a] = ca[near_a]; out[near_b] = cb[near_b]
            out[mix] = ca[mix] * (1 - w) + cb[mix] * w
            frame = out.round().astype(np.uint8)
            holes = (~(ha | hb)).astype(np.uint8) * 255
            if holes.any():
                frame = cv2.inpaint(np.ascontiguousarray(frame), holes, 3, cv2.INPAINT_TELEA)
        save(os.path.join(a.outdir, f'f{j:03d}.png'), frame)
    print(json.dumps({'ok': True, 'keyframes': len(keys), 'depth_match': round(k, 3)}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('moves')
    p = sub.add_parser('parse'); p.add_argument('spec')
    p = sub.add_parser('end'); p.add_argument('shot'); p.add_argument('outdir'); p.add_argument('--move', default=''); p.add_argument('--scale', type=float, default=1.0)
    p.add_argument('--target', default=''); p.add_argument('--path-file', default=''); p.add_argument('--dilate', type=int, default=9)
    p = sub.add_parser('keys'); p.add_argument('shot'); p.add_argument('end'); p.add_argument('outdir'); p.add_argument('--work', required=True)
    p.add_argument('--frames', type=int, default=97); p.add_argument('--every', type=int, default=4)
    a = ap.parse_args()
    if a.cmd == 'moves':
        print(json.dumps(CATALOG))
    elif a.cmd == 'parse':
        try:
            print(json.dumps({'ok': True, 'segments': parse(a.spec)}))
        except ValueError as e:
            print(json.dumps({'ok': False, 'error': str(e)})); sys.exit(1)
    else:
        {'end': cmd_end, 'keys': cmd_keys}[a.cmd](a)
