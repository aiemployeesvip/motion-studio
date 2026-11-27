"""360° panorama from one picture (low-VRAM SplatKit-World stage 1).

FLUX.2 klein BASE 4B (fp8) + nomadoor's 360 ERP outpaint LoRA (Apache-2.0), through the local ComfyUI.
The picture is projected (pinhole, its own lens) into the middle of a 2:1 equirectangular canvas painted green,
and the model fills the green with the rest of the room.

usage: pano_gen.py IMAGE OUT.png --hfov 57 [--yaw 0] [--pitch 0] [--prompt "..."] [--steps 20] [--cfg 5] [--seed N]
Writes OUT.png (2048x1024 ERP) and OUT.control.png (what the model was given). Prints JSON {ok, seconds}.
"""
import argparse, io, json, math, random, time, urllib.request, urllib.parse, uuid
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('image'); ap.add_argument('out')
ap.add_argument('--hfov', type=float, required=True, help='horizontal field of view of the picture (degrees)')
ap.add_argument('--yaw', type=float, default=0.0); ap.add_argument('--pitch', type=float, default=0.0)
ap.add_argument('--prompt', default='')
ap.add_argument('--steps', type=int, default=20); ap.add_argument('--cfg', type=float, default=5.0)
ap.add_argument('--lora', type=float, default=0.9)
ap.add_argument('--seed', type=int, default=None)
ap.add_argument('--W', type=int, default=2048)
ap.add_argument('--url', default='http://127.0.0.1:8188')
a = ap.parse_args()
t0 = time.time()

TRIGGER = ('Fill the green spaces according to the image. Outpaint as a seamless 360 equirectangular panorama (2:1). '
           'Keep the horizon level. Match left and right edges.')


def project_to_erp(img: Image.Image, hfov: float, W: int, yaw: float = 0, pitch: float = 0) -> Image.Image:
    """Place a pinhole picture into an equirectangular canvas (green elsewhere), looking at yaw/pitch."""
    H = W // 2
    src = np.asarray(img.convert('RGB'), dtype=np.float32)
    h, w = src.shape[:2]
    f = (w / 2) / math.tan(math.radians(hfov) / 2)
    u = (np.arange(W) + 0.5) / W; v = (np.arange(H) + 0.5) / H
    lon, lat = np.meshgrid((u - 0.5) * 2 * math.pi, (0.5 - v) * math.pi)
    # direction for each panorama pixel (x right, y up, -z forward)
    d = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), -np.cos(lat) * np.cos(lon)], -1)
    # into the picture camera's frame (undo its yaw, then pitch)
    cy, sy = math.cos(math.radians(-yaw)), math.sin(math.radians(-yaw))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cp, sp = math.cos(math.radians(-pitch)), math.sin(math.radians(-pitch))
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    d = d @ (Rx @ Ry).T
    front = d[..., 2] < -1e-6
    x = np.where(front, d[..., 0] / -d[..., 2], 0); y = np.where(front, d[..., 1] / -d[..., 2], 0)
    px = f * x + w / 2 - 0.5; py = -f * y + h / 2 - 0.5
    inside = front & (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
    # bilinear sample
    x0 = np.clip(np.floor(px).astype(int), 0, w - 2); y0 = np.clip(np.floor(py).astype(int), 0, h - 2)
    fx = np.clip(px - x0, 0, 1)[..., None]; fy = np.clip(py - y0, 0, 1)[..., None]
    c = (src[y0, x0] * (1 - fx) * (1 - fy) + src[y0, x0 + 1] * fx * (1 - fy) + src[y0 + 1, x0] * (1 - fx) * fy + src[y0 + 1, x0 + 1] * fx * fy)
    out = np.where(inside[..., None], c, np.array([0, 255, 0], np.float32))
    return Image.fromarray(out.astype(np.uint8))


def req(path, data=None, headers=None):
    r = urllib.request.Request(a.url + path, data=data, headers=headers or {})
    with urllib.request.urlopen(r, timeout=900) as f: return f.read()


def upload(im: Image.Image, name: str):
    b = io.BytesIO(); im.save(b, 'PNG'); bnd = uuid.uuid4().hex
    body = (f'--{bnd}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() + b.getvalue() + \
           (f'\r\n--{bnd}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{bnd}--\r\n').encode()
    req('/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={bnd}'})


control = project_to_erp(Image.open(a.image), a.hfov, a.W, a.yaw, a.pitch)
control.save(a.out.rsplit('.', 1)[0] + '.control.png')
name = f'pano-control-{uuid.uuid4().hex[:8]}.png'
upload(control, name)
W, H = a.W, a.W // 2
prompt = TRIGGER + (' ' + a.prompt if a.prompt else '')
wf = {
    '1': {'class_type': 'LoadImage', 'inputs': {'image': name}},
    '3': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'flux-2-klein-base-4b-fp8.safetensors', 'weight_dtype': 'default'}},
    '4': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': ['3', 0], 'lora_name': 'flux-2-klein-4B-360-erp-outpaint-lora_V1.safetensors', 'strength_model': a.lora}},
    '6': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'qwen_3_4b_fp4_flux2.safetensors', 'type': 'flux2', 'device': 'default'}},
    '7': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'flux2-vae.safetensors'}},
    '10': {'class_type': 'VAEEncode', 'inputs': {'pixels': ['1', 0], 'vae': ['7', 0]}},
    '8': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['6', 0], 'text': prompt}},
    '9': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['6', 0], 'text': 'text, worst quality, blurry, ugly'}},
    '11': {'class_type': 'ReferenceLatent', 'inputs': {'conditioning': ['8', 0], 'latent': ['10', 0]}},
    '12': {'class_type': 'ReferenceLatent', 'inputs': {'conditioning': ['9', 0], 'latent': ['10', 0]}},
    '15': {'class_type': 'EmptyFlux2LatentImage', 'inputs': {'width': W, 'height': H, 'batch_size': 1}},
    '16': {'class_type': 'KSampler', 'inputs': {'model': ['4', 0], 'positive': ['11', 0], 'negative': ['12', 0], 'latent_image': ['15', 0],
                                               'seed': a.seed if a.seed is not None else random.randint(0, 2**31), 'steps': a.steps, 'cfg': a.cfg,
                                               'sampler_name': 'euler', 'scheduler': 'simple', 'denoise': 1.0}},
    '17': {'class_type': 'VAEDecode', 'inputs': {'samples': ['16', 0], 'vae': ['7', 0]}},
    '18': {'class_type': 'SaveImage', 'inputs': {'images': ['17', 0], 'filename_prefix': 'motion-studio/pano'}},
}
pid = json.loads(req('/prompt', json.dumps({'prompt': wf, 'client_id': 'motion-studio-pano'}).encode(), {'Content-Type': 'application/json'}))['prompt_id']
while True:
    time.sleep(1)
    h = json.loads(req(f'/history/{pid}')).get(pid)
    if not h: continue
    st = h.get('status', {})
    if st.get('status_str') == 'error':
        msgs = [m for m in st.get('messages', []) if m[0] == 'execution_error']
        raise SystemExit(json.dumps({'ok': False, 'error': msgs[0][1].get('exception_message') if msgs else 'ComfyUI error'}))
    outs = h.get('outputs', {}).get('18', {}).get('images')
    if outs: break
o = outs[0]
png = req('/view?' + urllib.parse.urlencode({'filename': o['filename'], 'subfolder': o.get('subfolder', ''), 'type': o.get('type', 'output')}))
Image.open(io.BytesIO(png)).convert('RGB').save(a.out)
print(json.dumps({'ok': True, 'seconds': round(time.time() - t0, 1)}))
