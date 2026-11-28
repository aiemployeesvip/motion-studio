"""Outpaint a picture to the left (where a left camera move will look) with Z-Image Turbo + Fun ControlNet Union 2.1 (inpaint mode).
usage: zimage_outpaint.py IMAGE OUT.png [--left 192] [--prompt ...]
The original pixels are pasted back untouched; only the new strip is generated.
"""
import argparse, json, os, time, uuid, urllib.request, urllib.parse, io
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('image'); ap.add_argument('out')
ap.add_argument('--left', type=int, default=192); ap.add_argument('--seed', type=int, default=3)
ap.add_argument('--te', default='qwen_3_4b_fp4_flux2.safetensors')
ap.add_argument('--prompt', default='a cozy pastel pink girl\'s bedroom, pink curtains, flowers, plush toys, soft daylight, photoreal, highly detailed')
a = ap.parse_args(); URL = 'http://127.0.0.1:8188'
src = Image.open(a.image).convert('RGB'); W, H = src.size; NW = W + a.left
canvas = Image.new('RGB', (NW, H), (128, 128, 128)); canvas.paste(src, (a.left, 0))
mask = Image.new('L', (NW, H), 255); mask.paste(0, (a.left + 8, 0, NW, H))      # 8 px overlap so the seam blends


def req(path, data=None, headers=None):
    with urllib.request.urlopen(urllib.request.Request(URL + path, data=data, headers=headers or {}), timeout=1800) as f: return f.read()


def upload(img, name):
    b = io.BytesIO(); img.save(b, 'PNG'); bnd = uuid.uuid4().hex
    body = (f'--{bnd}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() + b.getvalue() + f'\r\n--{bnd}--\r\n'.encode()
    return json.loads(req('/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={bnd}'}))['name']


rgba = canvas.copy(); rgba.putalpha(Image.eval(mask, lambda v: 255 - v))   # LoadImage mask = 1 - alpha -> 1 where we generate
tag = uuid.uuid4().hex[:6]
g = {
    'img': {'class_type': 'LoadImage', 'inputs': {'image': upload(rgba, f'zout_{tag}.png')}},
    'unet': {'class_type': 'UnetLoaderGGUF', 'inputs': {'unet_name': 'z-image-turbo-Q4_K_M.gguf'}},
    'te': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': a.te, 'type': 'lumina2', 'device': 'default'}},
    'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'zimage/ae.safetensors'}},
    'cn': {'class_type': 'ModelPatchLoader', 'inputs': {'name': 'Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors'}},
    'zc': {'class_type': 'ZImageFunControlnet', 'inputs': {'model': ['unet', 0], 'model_patch': ['cn', 0], 'vae': ['vae', 0], 'strength': 1.0, 'inpaint_image': ['img', 0], 'mask': ['img', 1]}},
    'ms': {'class_type': 'ModelSamplingAuraFlow', 'inputs': {'model': ['zc', 0], 'shift': 3.0}},
    'pos': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['te', 0], 'text': a.prompt}},
    'neg': {'class_type': 'ConditioningZeroOut', 'inputs': {'conditioning': ['pos', 0]}},
    'lat': {'class_type': 'EmptySD3LatentImage', 'inputs': {'width': NW, 'height': H, 'batch_size': 1}},
    'ks': {'class_type': 'KSampler', 'inputs': {'model': ['ms', 0], 'positive': ['pos', 0], 'negative': ['neg', 0], 'latent_image': ['lat', 0], 'seed': a.seed, 'steps': 8, 'cfg': 1.0, 'sampler_name': 'res_multistep', 'scheduler': 'simple', 'denoise': 1.0}},
    'dec': {'class_type': 'VAEDecode', 'inputs': {'samples': ['ks', 0], 'vae': ['vae', 0]}},
    'save': {'class_type': 'SaveImage', 'inputs': {'images': ['dec', 0], 'filename_prefix': 'camtest/zout'}},
}
t0 = time.time()
pid = json.loads(req('/prompt', json.dumps({'prompt': g}).encode(), {'Content-Type': 'application/json'}))['prompt_id']
while True:
    time.sleep(2); h = json.loads(req(f'/history/{pid}')).get(pid)
    if h and (h['status'].get('completed') or h['status'].get('status_str') == 'error'): break
if h['status'].get('status_str') == 'error':
    m = [x for x in h['status']['messages'] if x[0] == 'execution_error']; raise SystemExit(json.dumps({'ok': False, 'error': m[0][1].get('exception_message', '')[:500] if m else '?'}))
o = h['outputs']['save']['images'][0]
gen = Image.open(io.BytesIO(req('/view?' + urllib.parse.urlencode({'filename': o['filename'], 'subfolder': o['subfolder'], 'type': o['type']})))).convert('RGB').resize((NW, H))
gen.paste(src, (a.left + 8, 0), None) if False else None
out = gen.copy(); keep = src.crop((8, 0, W, H)); out.paste(keep, (a.left + 8, 0))     # original pixels exactly
# feather the 8 px seam
for i in range(8):
    x = a.left + i; t = (i + 1) / 9
    out.paste(Image.blend(gen.crop((x, 0, x + 1, H)), src.crop((i, 0, i + 1, H)), t), (x, 0))
out.save(a.out)
print(json.dumps({'ok': True, 'width': NW, 'left': a.left, 'seconds': round(time.time() - t0, 1)}))
