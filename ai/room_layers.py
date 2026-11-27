"""Background layer for the 3D room: what's hidden behind foreground objects, filled in with LaMa.

usage: room_layers.py LAMA.onnx IMAGE DEPTH_PREFIX
reads  DEPTH_PREFIX.f32 + DEPTH_PREFIX.json (from dp2_depth.py)
writes DEPTH_PREFIX.bg.png (image with foreground objects removed) and DEPTH_PREFIX.bg.f32 (depth of that
background, same grid as the depth map) and prints JSON {ok, masked, seconds, device}.
"""
import json, sys, time
import numpy as np
from PIL import Image, ImageFilter
import onnxruntime as ort

lama_path, image_path, prefix = sys.argv[1:4]
t0 = time.time()
meta = json.load(open(prefix + '.json'))
w, h = meta['w'], meta['h']
D = np.fromfile(prefix + '.f32', dtype='<f4').reshape(h, w)


def max_filter(a, r):
    """Separable max filter with radius r (edge-padded)."""
    p = np.pad(a, r, mode='edge')
    out = p.copy()
    for k in range(1, r + 1):  # rows
        out[:, r:-r] = np.maximum(out[:, r:-r], np.maximum(p[:, r - k:p.shape[1] - r - k], p[:, r + k:p.shape[1] - r + k]))
    p2 = out.copy()
    for k in range(1, r + 1):  # columns
        out[r:-r, :] = np.maximum(out[r:-r, :], np.maximum(p2[r - k:p2.shape[0] - r - k, :], p2[r + k:p2.shape[0] - r + k, :]))
    return out[r:-r, r:-r]


def blur(a, r):
    """Box blur (3 passes ~ gaussian) with radius r."""
    for _ in range(3):
        for ax in (0, 1):
            p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in range(2)], mode='edge')
            c = np.cumsum(p, axis=ax, dtype=np.float64)
            c = np.concatenate([np.zeros_like(np.take(c, [0], axis=ax)), c], axis=ax)
            n = a.shape[ax]
            a = ((np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis=ax) - np.take(c, range(0, n), axis=ax)) / (2 * r + 1)).astype(np.float32)
    return a


# foreground = noticeably closer than the farthest thing around it
R = max(6, w // 24)
far_around = max_filter(D, R)
fg = D < far_around * 0.88
# grow the mask a little so object outlines (hair, fluff) go with the object
m = Image.fromarray((fg * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))
fg = np.asarray(m) > 127

# background depth under the objects: the far surroundings, smoothed
bgD = np.where(fg, far_around, D)
bgD = np.where(fg, blur(bgD, max(2, R // 2)), D)
bgD = np.maximum(bgD, D)  # never in front of what's actually there

# LaMa fill at 512x512
img = Image.open(image_path).convert('RGB')
W0, H0 = img.size
S = 512
x = np.asarray(img.resize((S, S), Image.BICUBIC), dtype=np.float32) / 255.0
mk = np.asarray(Image.fromarray((fg * 255).astype(np.uint8)).resize((S, S), Image.NEAREST), dtype=np.float32) / 255.0
mk = (mk > 0.5).astype(np.float32)
try: ort.preload_dlls()
except Exception: pass
prov = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()]
sess = ort.InferenceSession(lama_path, providers=prov)
out = sess.run(None, {'image': x.transpose(2, 0, 1)[None], 'mask': mk[None, None]})[0][0].transpose(1, 2, 0)
if out.max() > 2: out = out / 255.0
fill = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)).resize((W0, H0), Image.BICUBIC)
# keep the sharp original everywhere except the filled holes (soft edge)
full_mask = Image.fromarray((fg * 255).astype(np.uint8)).resize((W0, H0), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2))
bg = Image.composite(fill, img, full_mask)
bg.save(prefix + '.bg.png')
Image.fromarray((fg * 255).astype(np.uint8)).resize((W0, H0), Image.NEAREST).save(prefix + '.mask.png')  # for the high-quality refill
bgD.astype('<f4').tofile(prefix + '.bg.f32')
print(json.dumps({'ok': True, 'masked': round(float(fg.mean()), 3), 'seconds': round(time.time() - t0, 2), 'device': prov[0]}))
