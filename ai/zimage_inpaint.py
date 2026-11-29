"""Paint the masked parts of a picture with Z-Image Turbo + Fun ControlNet Union 2.1 (inpaint mode). No LaMa.
usage: zimage_inpaint.py IMAGE MASK OUT.png [--prompt ...] [--seed 3]
MASK: white = paint here. Everything else keeps the original pixels exactly (with a soft seam).
"""
import argparse, io, json, os, time, urllib.parse, urllib.request, uuid
import numpy as np
from PIL import Image, ImageFilter
ap = argparse.ArgumentParser(); ap.add_argument('image'); ap.add_argument('mask'); ap.add_argument('out')
ap.add_argument('--seed', type=int, default=3); ap.add_argument('--strength', type=float, default=1.0, help='ControlNet strength (lower lets the prompt add new things)'); ap.add_argument('--denoise', type=float, default=1.0, help='below 1: start from the rough fill already in IMAGE (follows it, invents less)'); ap.add_argument('--te', default='qwen_3_4b_fp4_flux2.safetensors')
ap.add_argument('--prompt', default='the same room, continuing naturally, photoreal, highly detailed')
a = ap.parse_args(); URL = os.environ.get('COMFY_URL', 'http://127.0.0.1:8188')
full = Image.open(a.image).convert('RGB'); fmask = Image.open(a.mask).convert('L').resize(full.size)
# a small box: paint on an enlarged crop around it (the object gets enough pixels to follow the prompt), paste back after
bb = fmask.point(lambda v: 255 if v > 127 else 0).getbbox(); CROP = None
if bb and (bb[2] - bb[0]) * (bb[3] - bb[1]) < 0.25 * full.width * full.height:
    cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2; half = max(bb[2] - bb[0], bb[3] - bb[1]) * 1.25
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half)); x1, y1 = int(min(full.width, cx + half)), int(min(full.height, cy + half))
    CROP = (x0, y0, x1, y1); k = 1024 / max(x1 - x0, y1 - y0)
    size = (max(16, round((x1 - x0) * k / 16) * 16), max(16, round((y1 - y0) * k / 16) * 16))
    src, mask = full.crop(CROP).resize(size, Image.LANCZOS), fmask.crop(CROP).resize(size)
else:
    src, mask = full, fmask
W, H = src.size
GW, GH = (W // 16) * 16, (H // 16) * 16          # the model wants multiples of 16


def req(path, data=None, headers=None):
    with urllib.request.urlopen(urllib.request.Request(URL + path, data=data, headers=headers or {}), timeout=1800) as f: return f.read()


def upload(img, name):
    b = io.BytesIO(); img.save(b, 'PNG'); bnd = uuid.uuid4().hex
    body = (f'--{bnd}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() + b.getvalue() + f'\r\n--{bnd}--\r\n'.encode()
    return json.loads(req('/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={bnd}'}))['name']


rgba = src.resize((GW, GH), Image.LANCZOS); rgba.putalpha(Image.eval(mask.resize((GW, GH)), lambda v: 255 - v))   # LoadImage mask = 1 - alpha
g = {
    'img': {'class_type': 'LoadImage', 'inputs': {'image': upload(rgba, f'zin_{uuid.uuid4().hex[:6]}.png')}},
    'unet': {'class_type': 'UnetLoaderGGUF', 'inputs': {'unet_name': 'z-image-turbo-Q4_K_M.gguf'}},
    'te': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': a.te, 'type': 'lumina2', 'device': 'default'}},
    'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'zimage/ae.safetensors'}},
    'cn': {'class_type': 'ModelPatchLoader', 'inputs': {'name': 'Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors'}},
    'zc': {'class_type': 'ZImageFunControlnet', 'inputs': {'model': ['unet', 0], 'model_patch': ['cn', 0], 'vae': ['vae', 0], 'strength': a.strength, 'inpaint_image': ['img', 0], 'mask': ['img', 1]}},
    'ms': {'class_type': 'ModelSamplingAuraFlow', 'inputs': {'model': ['zc', 0], 'shift': 3.0}},
    'pos': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['te', 0], 'text': a.prompt}},
    'neg': {'class_type': 'ConditioningZeroOut', 'inputs': {'conditioning': ['pos', 0]}},
    'lat': {'class_type': 'EmptySD3LatentImage', 'inputs': {'width': GW, 'height': GH, 'batch_size': 1}} if a.denoise >= 1 else
           {'class_type': 'VAEEncode', 'inputs': {'pixels': ['img', 0], 'vae': ['vae', 0]}},
    'ks': {'class_type': 'KSampler', 'inputs': {'model': ['ms', 0], 'positive': ['pos', 0], 'negative': ['neg', 0], 'latent_image': ['lat', 0], 'seed': a.seed, 'steps': 8, 'cfg': 1.0, 'sampler_name': 'res_multistep', 'scheduler': 'simple', 'denoise': min(1.0, a.denoise)}},
    'dec': {'class_type': 'VAEDecode', 'inputs': {'samples': ['ks', 0], 'vae': ['vae', 0]}},
    'save': {'class_type': 'SaveImage', 'inputs': {'images': ['dec', 0], 'filename_prefix': 'camtest/zin'}},
}
t0 = time.time()
pid = json.loads(req('/prompt', json.dumps({'prompt': g}).encode(), {'Content-Type': 'application/json'}))['prompt_id']
while True:
    time.sleep(1.5); h = json.loads(req(f'/history/{pid}')).get(pid)
    if h and (h['status'].get('completed') or h['status'].get('status_str') == 'error'): break
if h['status'].get('status_str') == 'error':
    m = [x for x in h['status']['messages'] if x[0] == 'execution_error']; raise SystemExit(json.dumps({'ok': False, 'error': m[0][1].get('exception_message', '')[:500] if m else '?'}))
o = h['outputs']['save']['images'][0]
gen = Image.open(io.BytesIO(req('/view?' + urllib.parse.urlencode({'filename': o['filename'], 'subfolder': o['subfolder'], 'type': o['type']})))).convert('RGB').resize((W, H), Image.LANCZOS)
soft = mask.filter(ImageFilter.GaussianBlur(4))                       # soft seam between kept and painted pixels
out = Image.composite(gen, src, soft)
if CROP:
    whole = full.copy(); whole.paste(out.resize((CROP[2] - CROP[0], CROP[3] - CROP[1]), Image.LANCZOS), CROP[:2]); out = whole
out.save(a.out)
print(json.dumps({'ok': True, 'painted': round(float((np.asarray(fmask) > 127).mean()), 3), 'crop': CROP, 'seconds': round(time.time() - t0, 1)}))
