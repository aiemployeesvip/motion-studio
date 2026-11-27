"""High-quality "what's behind the objects" fill with FLUX.2 [klein] 4B (FP8, Apache-2.0) via local ComfyUI.
Everything fits in 8 GB VRAM: text encoder (Qwen3 4B, 4-bit) runs first, then the 4 GB image model, then the VAE.

usage: hq_fill.py IMAGE MASK OUT [--url http://127.0.0.1:8188] [--prompt ...] [--mp 1.0] [--seed N]
MASK: white = remove. The masked area is painted red on the picture and the model is asked to remove
the red-highlighted objects; the result is pasted back only inside the (softened) mask, so the rest of
the picture keeps its original sharpness. Prints JSON {ok, seconds}.
"""
import argparse, io, json, time, random, urllib.request, urllib.parse, uuid
import numpy as np
from PIL import Image, ImageFilter

ap = argparse.ArgumentParser()
ap.add_argument('image'); ap.add_argument('mask'); ap.add_argument('out')
ap.add_argument('--url', default='http://127.0.0.1:8188')
ap.add_argument('--prompt', default=('Remove all the red highlighted objects from the scene. Fill those areas with the wall, '
                                     'floor, curtains and background that would be behind them, matching the room\'s style, '
                                     'perspective and lighting. Do not change anything else.'))
ap.add_argument('--mp', type=float, default=1.0, help='megapixels the model works at')
ap.add_argument('--seed', type=int, default=None)
ap.add_argument('--model', default='flux-2-klein-4b-fp8.safetensors')
ap.add_argument('--text-encoder', default='qwen_3_4b_fp4_flux2.safetensors')
ap.add_argument('--steps', type=int, default=4)
ap.add_argument('--no-mark', action='store_true', help='do not paint the mask red (input is already a rough fill, e.g. from LaMa)')
a = ap.parse_args()
t0 = time.time()

img = Image.open(a.image).convert('RGB')
W0, H0 = img.size
mask = Image.open(a.mask).convert('L').resize((W0, H0), Image.BILINEAR)
m = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
marked = np.asarray(img) if a.no_mark else (np.asarray(img, dtype=np.float32) * (1 - m) + np.array([255, 0, 0], np.float32) * m).astype(np.uint8)
k = (a.mp * 1e6 / (W0 * H0)) ** 0.5
WW, HH = max(16, round(W0 * k / 16) * 16), max(16, round(H0 * k / 16) * 16)
marked = np.asarray(Image.fromarray(marked).resize((WW, HH), Image.LANCZOS))

def req(path, data=None, headers=None):
    r = urllib.request.Request(a.url + path, data=data, headers=headers or {})
    with urllib.request.urlopen(r, timeout=600) as f: return f.read()

# upload the marked picture
name = f'motion-studio-{uuid.uuid4().hex[:8]}.png'
buf = io.BytesIO(); Image.fromarray(marked).save(buf, 'PNG')
bnd = uuid.uuid4().hex
body = (f'--{bnd}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() + buf.getvalue() + \
       (f'\r\n--{bnd}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{bnd}--\r\n').encode()
req('/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={bnd}'})

seed = a.seed if a.seed is not None else random.randint(0, 2**31)
wf = {
    '1': {'class_type': 'LoadImage', 'inputs': {'image': name}},
    '3': {'class_type': 'UNETLoader', 'inputs': {'unet_name': a.model, 'weight_dtype': 'default'}},
    '6': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': a.text_encoder, 'type': 'flux2', 'device': 'default'}},
    '7': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'flux2-vae.safetensors'}},
    '8': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['6', 0], 'text': a.prompt}},
    '10': {'class_type': 'VAEEncode', 'inputs': {'pixels': ['1', 0], 'vae': ['7', 0]}},
    '9': {'class_type': 'ReferenceLatent', 'inputs': {'conditioning': ['8', 0], 'latent': ['10', 0]}},
    '14': {'class_type': 'BasicGuider', 'inputs': {'model': ['3', 0], 'conditioning': ['9', 0]}},
    '15': {'class_type': 'EmptyFlux2LatentImage', 'inputs': {'width': WW, 'height': HH, 'batch_size': 1}},
    '16': {'class_type': 'Flux2Scheduler', 'inputs': {'steps': a.steps, 'width': WW, 'height': HH}},
    '17': {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': 'euler'}},
    '18': {'class_type': 'RandomNoise', 'inputs': {'noise_seed': seed}},
    '11': {'class_type': 'SamplerCustomAdvanced', 'inputs': {'noise': ['18', 0], 'guider': ['14', 0], 'sampler': ['17', 0], 'sigmas': ['16', 0], 'latent_image': ['15', 0]}},
    '12': {'class_type': 'VAEDecode', 'inputs': {'samples': ['11', 0], 'vae': ['7', 0]}},
    '13': {'class_type': 'SaveImage', 'inputs': {'images': ['12', 0], 'filename_prefix': 'motion-studio/fill'}},
}
pid = json.loads(req('/prompt', json.dumps({'prompt': wf, 'client_id': 'motion-studio'}).encode(), {'Content-Type': 'application/json'}))['prompt_id']
while True:
    time.sleep(1)
    h = json.loads(req(f'/history/{pid}')).get(pid)
    if not h: continue
    st = h.get('status', {})
    if st.get('status_str') == 'error':
        msgs = [m for m in st.get('messages', []) if m[0] == 'execution_error']
        raise SystemExit(json.dumps({'ok': False, 'error': (msgs[0][1].get('exception_message') if msgs else 'ComfyUI error')}))
    outs = h.get('outputs', {}).get('13', {}).get('images')
    if outs: break
o = outs[0]
png = req('/view?' + urllib.parse.urlencode({'filename': o['filename'], 'subfolder': o.get('subfolder', ''), 'type': o.get('type', 'output')}))
fill = Image.open(io.BytesIO(png)).convert('RGB').resize((W0, H0), Image.LANCZOS)
soft = mask.filter(ImageFilter.GaussianBlur(2))
Image.composite(fill, img, soft).save(a.out)
fill.save(a.out.rsplit('.', 1)[0] + '.raw.png')  # the model's whole picture, for comparing
print(json.dumps({'ok': True, 'seconds': round(time.time() - t0, 1)}))
