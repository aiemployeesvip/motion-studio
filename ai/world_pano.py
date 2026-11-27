"""Stage 1 of the low-VRAM world pipeline: 360° panorama from one picture, using Mickmumpitz's own
SplatKit-World panorama graph (pano_v5_api.json, read-only) with our quantized Krea 2 Turbo.

usage: world_pano.py IMAGE OUTDIR --hfov 57 [--prompt "..."] [--seed 12345] [--8k]
Writes OUTDIR/pano_2k.png (2048x1024) and, with --8k, OUTDIR/pano.png (8192x4096). Prints JSON.
"""
import argparse, json, os, time, urllib.request, urllib.parse, uuid

ap = argparse.ArgumentParser()
ap.add_argument('image'); ap.add_argument('outdir')
ap.add_argument('--hfov', type=float, default=70.0)
ap.add_argument('--prompt', default='')
ap.add_argument('--seed', type=int, default=12345)
ap.add_argument('--8k', dest='k8', action='store_true', help='also run his 8K tiled upscale (slow on 8 GB)')
ap.add_argument('--krea', default='krea2_turbo-Q4_K_M.gguf')
ap.add_argument('--url', default='http://127.0.0.1:8188')
ap.add_argument('--text', default='', help='make the panorama from this description (his text mode) instead of a photo')
ap.add_argument('--from-2k', default='', help='upscale this existing 2K panorama to 8K (his 8K branch only)')
a = ap.parse_args()
t0 = time.time()
SKW = os.path.expanduser('~/motion-ai/ComfyUI/custom_nodes/ComfyUI-SplatKit-World')


def req(path, data=None, headers=None, timeout=3600):
    r = urllib.request.Request(a.url + path, data=data, headers=headers or {})
    with urllib.request.urlopen(r, timeout=timeout) as f: return f.read()


def upload(data: bytes, name: str):
    bnd = uuid.uuid4().hex
    body = (f'--{bnd}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() + data + \
           (f'\r\n--{bnd}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{bnd}--\r\n').encode()
    return json.loads(req('/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={bnd}'}))['name']


g = json.load(open(os.path.join(SKW, 'workflows', 'pano_v5_api.json')))
# --- exactly what his stage_pano() does for photo mode ---
if a.text:   # his text mode: text->360 LoRA branch only, prompt template from his pipeline
    g['9']['inputs']['value'] = True
    for k in ('13', '14', '15'): g.pop(k, None)
    g['19']['inputs']['input_3'] = ['11', 0]
    g['21']['inputs']['text'] = ('img-txt-2-360 A full 360 degree equirectangular panorama in 2:1 spherical projection, '
                                 f'{a.text.rstrip(". ")}, photoreal, seamless wrap, level horizon.')
else:
    g['9']['inputs']['value'] = False                 # image mode
    for k in ('12',): g.pop(k, None)                 # _one_lora(): drop the text-mode LoRA branch
    g['19']['inputs']['input_2'] = ['11', 0]
with open(a.image, 'rb') as f:
    g['35']['inputs']['image'] = upload(f.read(), f'world_input_{uuid.uuid4().hex[:6]}{os.path.splitext(a.image)[1]}') if not a.from_2k else 'x.png'
g['36']['inputs']['h_fov_deg'] = float(a.hfov)
g['42']['inputs']['value'] = a.prompt.strip() or 'Professional photography.'
for n in ('24', '51'): g[n]['inputs']['seed'] = a.seed
g['74']['inputs']['text'] = 'High resolution photography'
g['77']['inputs']['denoise'] = 0.12
g['67']['inputs']['filename_prefix'] = 'world/pano_2k'
g['78']['inputs']['filename_prefix'] = 'world/pano_8k'
# --- low-VRAM: our Krea 2 Turbo Q4_K_M through the GGUF loader ---
g['11'] = {'class_type': 'UnetLoaderGGUF', 'inputs': {'unet_name': a.krea}, '_meta': {'title': 'Krea 2 Turbo (GGUF Q4_K_M)'}}
if a.from_2k:  # only his 8K branch, fed with an existing 2K panorama instead of node 66
    g['60'] = {'class_type': 'LoadImage', 'inputs': {'image': upload(open(a.from_2k, 'rb').read(), f'world_pano2k_{uuid.uuid4().hex[:6]}.png')}}
    for n in g.values():
        for f, v in n['inputs'].items():
            if v == ['66', 0]: n['inputs'][f] = ['60', 0]
    keep, stack = set(), ['78']
    while stack:
        n = stack.pop()
        if n in keep or n not in g: continue
        keep.add(n)
        for v in g[n]['inputs'].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str): stack.append(v[0])
    g = {k: v for k, v in g.items() if k in keep}
elif not a.k8:  # first test: stop after the 2K panorama (drop the 8K upscale branch and its save)
    keep, stack = set(), ['67']
    while stack:
        n = stack.pop()
        if n in keep or n not in g: continue
        keep.add(n)
        for v in g[n]['inputs'].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str): stack.append(v[0])
    g = {k: v for k, v in g.items() if k in keep}
# --- match model file names to where they actually are (sub-folders) ---
info = json.loads(req('/object_info'))
def options(cls, field):
    spec = info.get(cls, {}).get('input', {}).get('required', {}).get(field)
    return spec[0] if spec and isinstance(spec[0], list) else (spec[1].get('options', []) if spec and len(spec) > 1 and isinstance(spec[1], dict) else [])
for n in g.values():
    for field, v in list(n['inputs'].items()):
        if isinstance(v, str) and v.endswith(('.safetensors', '.pth', '.gguf')):
            opts = options(n['class_type'], field)
            if v not in opts:
                hit = [o for o in opts if os.path.basename(o.replace('\\', '/')) == os.path.basename(v.replace('\\', '/'))]
                if hit: n['inputs'][field] = hit[0]
                else: raise SystemExit(json.dumps({'ok': False, 'error': f'model not found for {n["class_type"]}.{field}: {v}'}))
pid = json.loads(req('/prompt', json.dumps({'prompt': g, 'client_id': 'motion-studio-world'}).encode(), {'Content-Type': 'application/json'}))['prompt_id']
while True:
    time.sleep(2)
    h = json.loads(req(f'/history/{pid}')).get(pid)
    if not h: continue
    st = h.get('status', {})
    if st.get('status_str') == 'error':
        msgs = [m for m in st.get('messages', []) if m[0] == 'execution_error']
        raise SystemExit(json.dumps({'ok': False, 'error': (msgs[0][1].get('node_type'), msgs[0][1].get('exception_message')) if msgs else 'ComfyUI error'}))
    if st.get('completed') or h.get('outputs', {}).get('67') or h.get('outputs', {}).get('78'): break
os.makedirs(a.outdir, exist_ok=True)
saved = []
for node, key in (('67', 'pano_2k'), ('78', 'pano')):
    imgs = h.get('outputs', {}).get(node, {}).get('images', [])
    if imgs:
        o = imgs[0]
        data = req('/view?' + urllib.parse.urlencode({'filename': o['filename'], 'subfolder': o.get('subfolder', ''), 'type': o.get('type', 'output')}))
        open(os.path.join(a.outdir, key + '.png'), 'wb').write(data); saved.append(key)
print(json.dumps({'ok': bool(saved), 'saved': saved, 'seconds': round(time.time() - t0, 1)}))
