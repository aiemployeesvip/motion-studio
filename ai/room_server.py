"""Motion Studio room server: keeps Depth Pro 2 loaded (GPU) and grows the 3D room as you pan. No LaMa (user rule).

Runs on 127.0.0.1:8093 inside ~/motion-ai/ml-depth-pro-2/.venv.  FLUX.2 klein runs in the local ComfyUI (:8188).

POST /extend  (JSON)  {image: png b64, mask: png b64 (white = hole), depth: f32 b64 (metres, 0 = unknown),
                       w, h, focal: px, prompt?, flux?: bool, seed?}
    1. holes are painted flat grey
    2. FLUX.2 klein repaints the holes properly (second pass, only inside the holes)
    3. Depth Pro 2 on the filled view (with our focal length)
    4. align: scale+shift fitted on the known pixels, then the leftover difference is diffused into the
       holes so the new depth meets the old surface without a step
    -> {image: png b64 (filled), depth: f32 b64 (metres), seconds: {...}}
GET /health
"""
import base64, io, json, os, sys, time, random, urllib.request, urllib.parse, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from PIL import Image, ImageFilter
import torch

HOME = os.path.expanduser('~/motion-ai')
COMFY = os.environ.get('COMFY_URL', 'http://127.0.0.1:8188')
SIZE = os.environ.get('DEPTH_PRO_SIZE', 'L')

# ---------- models (loaded once) ----------
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
prec = torch.bfloat16 if dev.type == 'cuda' else torch.float32
depth_model = DepthPro2.from_pretrained(f'apple/DepthPro2-{SIZE}', precision=prec)
depth_model.fov = FOVEstimator(prec)
depth_model.fov.load_state_dict(load_file(hf_hub_download('apple/DepthPro2-focal', 'model.safetensors')))
depth_model = depth_model.to(dev).eval()
print('room server: models loaded on', dev, flush=True)


def b64png(s): return Image.open(io.BytesIO(base64.b64decode(s)))
def png64(im): b = io.BytesIO(); im.save(b, 'PNG'); return base64.b64encode(b.getvalue()).decode()


def grey_fill(img: Image.Image, mask: np.ndarray) -> Image.Image:
    """Holes painted flat grey (FLUX paints them; no LaMa — user rule)."""
    return Image.composite(Image.new('RGB', img.size, (128, 128, 128)), img, Image.fromarray((mask * 255).astype(np.uint8)))


def comfy(path, data=None, headers=None):
    r = urllib.request.Request(COMFY + path, data=data, headers=headers or {})
    with urllib.request.urlopen(r, timeout=300) as f: return f.read()


def upload(im: Image.Image, name: str):
    b = io.BytesIO(); im.save(b, 'PNG')
    bnd = uuid.uuid4().hex
    body = (f'--{bnd}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() + b.getvalue() + \
           (f'\r\n--{bnd}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{bnd}--\r\n').encode()
    comfy('/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={bnd}'})


_style_cache = {}
def style_ref(path: str):
    """The room's original picture, uploaded once, used as FLUX's style reference (image 2)."""
    if not path or not os.path.exists(path): return None
    key = (path, os.path.getmtime(path))
    if key not in _style_cache:
        im = Image.open(path).convert('RGB')
        k = (0.25e6 / (im.width * im.height)) ** 0.5  # small: enough for style, too small to copy furniture from
        im = im.resize((max(16, round(im.width * k / 16) * 16), max(16, round(im.height * k / 16) * 16)), Image.LANCZOS)
        name = f'room-style-{abs(hash(key)) % 10**8}.png'
        upload(im, name)
        _style_cache[key] = name
    return _style_cache[key]


def flux_refine(img: Image.Image, mask: np.ndarray, prompt: str, seed: int, style: str | None = None, view: Image.Image | None = None, grey: bool = True) -> Image.Image:
    """FLUX.2 klein edit pass over the rough fill (image 1), styled after the room's original picture (image 2);
    only the hole area is kept."""
    W, H = img.size
    k = min(1.0, (float(os.environ.get('ROOM_FLUX_MP', '0.6')) * 1e6 / (W * H)) ** 0.5)
    WW, HH = max(16, round(W * k / 16) * 16), max(16, round(H * k / 16) * 16)
    name = f'room-{uuid.uuid4().hex[:8]}.png'
    upload(img.resize((WW, HH), Image.LANCZOS), name)                      # grey-filled view: start point for the latent
    vname = f'room-view-{uuid.uuid4().hex[:8]}.png'
    src = view if view is not None else img
    ref = Image.composite(Image.new('RGB', src.size, (128, 128, 128)), src, Image.fromarray((mask * 255).astype(np.uint8))) if grey else src
    upload(ref.resize((WW, HH), Image.LANCZOS), vname)                    # reference: the real view, gaps left grey
    mname = f'room-mask-{uuid.uuid4().hex[:8]}.png'
    upload(Image.fromarray((mask * 255).astype(np.uint8)).resize((WW, HH), Image.NEAREST).convert('RGB'), mname)
    sname = style_ref(style) if style else None
    wf = {
        '1': {'class_type': 'LoadImage', 'inputs': {'image': name}},
        '3': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'flux-2-klein-4b-fp8.safetensors', 'weight_dtype': 'default'}},
        '6': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'qwen_3_4b_fp4_flux2.safetensors', 'type': 'flux2', 'device': 'default'}},
        '7': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'flux2-vae.safetensors'}},
        '8': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['6', 0], 'text': prompt}},
        '10': {'class_type': 'VAEEncode', 'inputs': {'pixels': ['1', 0], 'vae': ['7', 0]}},
        '30': {'class_type': 'LoadImage', 'inputs': {'image': vname}},
        '31': {'class_type': 'VAEEncode', 'inputs': {'pixels': ['30', 0], 'vae': ['7', 0]}},
        '32': {'class_type': 'LoadImageMask', 'inputs': {'image': mname, 'channel': 'red'}},
        '33': {'class_type': 'SetLatentNoiseMask', 'inputs': {'samples': ['10', 0], 'mask': ['32', 0]}},
        '9': {'class_type': 'ReferenceLatent', 'inputs': {'conditioning': ['8', 0], 'latent': ['31', 0]}},
        '14': {'class_type': 'BasicGuider', 'inputs': {'model': ['3', 0], 'conditioning': ['9', 0]}},
    }
    if sname:  # second reference: the room's own picture, so new areas match its style
        wf['20'] = {'class_type': 'LoadImage', 'inputs': {'image': sname}}
        wf['21'] = {'class_type': 'VAEEncode', 'inputs': {'pixels': ['20', 0], 'vae': ['7', 0]}}
        wf['22'] = {'class_type': 'ReferenceLatent', 'inputs': {'conditioning': ['9', 0], 'latent': ['21', 0]}}
        wf['14'] = {'class_type': 'BasicGuider', 'inputs': {'model': ['3', 0], 'conditioning': ['22', 0]}}
    wf.update({
        '15': {'class_type': 'EmptyFlux2LatentImage', 'inputs': {'width': WW, 'height': HH, 'batch_size': 1}},
        '16': {'class_type': 'Flux2Scheduler', 'inputs': {'steps': 4, 'width': WW, 'height': HH}},
        '17': {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': 'euler'}},
        '18': {'class_type': 'RandomNoise', 'inputs': {'noise_seed': seed}},
        '11': {'class_type': 'SamplerCustomAdvanced', 'inputs': {'noise': ['18', 0], 'guider': ['14', 0], 'sampler': ['17', 0], 'sigmas': ['16', 0], 'latent_image': ['33', 0]}},
        '12': {'class_type': 'VAEDecode', 'inputs': {'samples': ['11', 0], 'vae': ['7', 0]}},
        '13': {'class_type': 'SaveImage', 'inputs': {'images': ['12', 0], 'filename_prefix': 'motion-studio/room'}},
    })
    pid = json.loads(comfy('/prompt', json.dumps({'prompt': wf, 'client_id': 'motion-studio-room'}).encode(), {'Content-Type': 'application/json'}))['prompt_id']
    t0 = time.time()
    while time.time() - t0 < 240:
        time.sleep(0.25)
        h = json.loads(comfy(f'/history/{pid}')).get(pid)
        if not h: continue
        st = h.get('status', {})
        if st.get('status_str') == 'error':
            msgs = [m for m in st.get('messages', []) if m[0] == 'execution_error']
            raise RuntimeError(msgs[0][1].get('exception_message') if msgs else 'ComfyUI error')
        outs = h.get('outputs', {}).get('13', {}).get('images')
        if outs:
            o = outs[0]
            png = comfy('/view?' + urllib.parse.urlencode({'filename': o['filename'], 'subfolder': o.get('subfolder', ''), 'type': o.get('type', 'output')}))
            out = Image.open(io.BytesIO(png)).convert('RGB').resize((W, H), Image.LANCZOS)
            # keep FLUX only in the holes (+ a soft rim so the seam blends)
            rim = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(2))
            return Image.composite(out, img, rim)
    raise RuntimeError('FLUX took too long')


def predict_depth(img: Image.Image, focal: float) -> np.ndarray:
    x = np.asarray(img.convert('RGB'))
    with torch.no_grad():
        pred = depth_model.infer(to_normalized_tensor(x, device=dev), f_px=focal)
    D = pred['depth'].float().cpu().numpy()
    finite = np.isfinite(D) & (D > 0)
    far = float(np.percentile(D[finite], 99)) if finite.any() else 50.0
    return np.where(finite, np.minimum(D, far * 1.5), far * 1.5).astype(np.float32)


def blur(a, r):
    """Fast box blur (3 passes) via cumulative sums."""
    for _ in range(3):
        for ax in (0, 1):
            p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in range(2)], mode='edge')
            c = np.cumsum(p, axis=ax, dtype=np.float64)
            c = np.concatenate([np.zeros_like(np.take(c, [0], axis=ax)), c], axis=ax)
            n = a.shape[ax]
            a = ((np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis=ax) - np.take(c, range(0, n), axis=ax)) / (2 * r + 1)).astype(np.float32)
    return a


def align(pred: np.ndarray, known: np.ndarray, holes: np.ndarray) -> np.ndarray:
    """Fit pred to the known depth (scale+shift in inverse depth, robust), then diffuse the leftover
    difference into the holes so the new surface meets the old one without a step."""
    ok = (known > 0) & ~holes
    if ok.sum() < 200: return pred
    ip, ik = 1.0 / np.maximum(pred[ok], 1e-3), 1.0 / known[ok]
    s, t = 1.0, 0.0
    w = np.ones_like(ip)
    for _ in range(4):  # iteratively reweighted least squares (ignores outliers like object edges)
        A = np.stack([ip, np.ones_like(ip)], 1) * w[:, None]
        s, t = np.linalg.lstsq(A, ik * w, rcond=None)[0]
        r = np.abs(s * ip + t - ik)
        w = 1.0 / np.maximum(r / (np.median(r) + 1e-6), 1.0)
    inv = np.maximum(s / np.maximum(pred, 1e-3) + t, 1e-3)
    aligned = 1.0 / inv
    # residual correction: known - aligned on known pixels, spread smoothly into the holes (multi-scale normalised convolution)
    res = np.where(ok, known - aligned, 0).astype(np.float32)
    wt = ok.astype(np.float32)
    corr = np.zeros_like(res); acc = np.zeros_like(res)
    for r in (64, 24, 8):
        num, den = blur(res * wt, r), blur(wt, r)
        c = num / np.maximum(den, 1e-6)
        a = np.clip(den * 4, 0, 1)
        corr = corr * (1 - a) + c * a; acc = np.maximum(acc, a)
    out = aligned + corr * acc
    return np.where(ok, known, out).astype(np.float32)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header('content-type', 'application/json'); self.send_header('content-length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith('/health'): return self.send(200, {'ok': True, 'device': dev.type})
        self.send(404, {'error': 'not found'})

    def do_POST(self):
        try:
            n = int(self.headers.get('content-length', 0))
            j = json.loads(self.rfile.read(n))
            if self.path.startswith('/extend'): return self.send(200, extend(j))
            if self.path.startswith('/viewdepth'): return self.send(200, view_depth(j))
            if self.path.startswith('/fixframe'): return self.send(200, fix_frame(j))
            if self.path.startswith('/depth'): return self.send(200, depth_only(j))
            self.send(404, {'error': 'not found'})
        except Exception as e:
            import traceback; traceback.print_exc()
            self.send(500, {'error': str(e)})


IDEAS = ['a bed with soft pillows and a quilt', 'a tall wardrobe', 'a bookshelf full of books', 'a cosy window seat with cushions',
         'a plain wall with a few framed pictures', 'a door', 'a big window with curtains', 'an armchair and a small side table',
         'a chest of drawers with a plant on it', 'a wall with shelves of plushies', 'a corner with a floor lamp', 'a dresser and a rug']
_idea = [random.randint(0, len(IDEAS) - 1)]
JOBS = {}  # job id -> inputs, so a second pass doesn't have to resend anything


def extend(j):
    T = {}; t = time.time()
    if j.get('job') in JOBS:
        img, holes, known, rough, W, H_ = JOBS[j['job']]
        job = j['job']
    else:
        img = b64png(j['image']).convert('RGB')
        W, H_ = img.size
        holes = np.asarray(b64png(j['mask']).convert('L').resize((W, H_), Image.NEAREST)) > 127
        known = np.frombuffer(base64.b64decode(j['depth']), dtype='<f4').reshape(j['h'], j['w'])
        if known.shape != (H_, W):
            known = np.asarray(Image.fromarray(known).resize((W, H_), Image.NEAREST))
        holes = holes | (known <= 0)
        # grow the holes a touch so half-covered edge pixels get repainted too
        holes = np.asarray(Image.fromarray((holes * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 127
        rough = grey_fill(img, holes)
        job = uuid.uuid4().hex[:10]
        JOBS[job] = (img, holes, known, rough, W, H_)
        while len(JOBS) > 6: JOBS.pop(next(iter(JOBS)))
    filled = rough
    if True:  # always FLUX (no LaMa quick pass)
        share = float(holes.mean())
        thin = share < 0.2
        if thin:  # thin strip: show it the rough fill and just ask it to fix it
            prompt = j.get('prompt') or ('Fix this picture: some areas are smudged, smeared or blurry. Repair them so they blend in seamlessly '
                                         'with the room around them, continuing the same walls, floor, objects, art style, colours, '
                                         'perspective and lighting. Keep everything else exactly the same.')
        else:  # big unseen area: continue the room, and suggest something different so it doesn't repeat itself
            _idea[0] = (_idea[0] + 1) % len(IDEAS)
            prompt = j.get('prompt') or ('The flat grey areas are parts of this room we have not seen yet. Paint them as the rest of the '
                                         'same room, in exactly the same art style, colours, materials, perspective and lighting: walls, floor '
                                         f'and ceiling that carry on naturally, and {IDEAS[_idea[0]]}. Something new and different there, '
                                         'not another copy of furniture already in view. Keep everything that is not grey exactly the same.')
        try:
            # only work on the area around the gaps (plus a margin of real room for context): faster, and it sees what it must match
            ys, xs = np.nonzero(holes)
            m = max(96, int(0.12 * max(W, H_)))
            x0, x1 = max(0, xs.min() - m), min(W, xs.max() + 1 + m)
            y0, y1 = max(0, ys.min() - m), min(H_, ys.max() + 1 + m)
            if (x1 - x0) < 384: x0, x1 = max(0, min(x0, W - 384)), min(W, max(x1, 384))
            if (y1 - y0) < 384: y0, y1 = max(0, min(y0, H_ - 384)), min(H_, max(y1, 384))
            box = (x0, y0, x1, y1)
            sub = flux_refine(rough.crop(box), holes[y0:y1, x0:x1], prompt, int(j.get('seed', random.randint(0, 2**31))), None, view=img.crop(box), grey=True)
            filled = rough.copy(); filled.paste(sub, (x0, y0))
            T['crop'] = f'{x1 - x0}x{y1 - y0}'
        except Exception as e:
            print('flux failed:', e, flush=True)
        T['flux'] = round(time.time() - t, 2); t = time.time()
    pred = predict_depth(filled, float(j['focal'])); T['depth'] = round(time.time() - t, 2); t = time.time()
    if pred.shape != (H_, W): pred = np.asarray(Image.fromarray(pred).resize((W, H_), Image.BILINEAR))
    D = align(pred, known, holes); T['align'] = round(time.time() - t, 2)
    if dev.type == 'cuda': torch.cuda.empty_cache()
    return {'job': job, 'image': png64(filled), 'depth': base64.b64encode(D.astype('<f4').tobytes()).decode(),
            'mask': png64(Image.fromarray((holes * 255).astype(np.uint8))), 'w': W, 'h': H_, 'seconds': T}


def max_filter(a, r):
    p = np.pad(a, r, mode='edge'); out = p.copy()
    for k in range(1, r + 1):
        out[:, r:-r] = np.maximum(out[:, r:-r], np.maximum(p[:, r - k:p.shape[1] - r - k], p[:, r + k:p.shape[1] - r + k]))
    p2 = out.copy()
    for k in range(1, r + 1):
        out[r:-r, :] = np.maximum(out[r:-r, :], np.maximum(p2[r - k:p2.shape[0] - r - k, :], p2[r + k:p2.shape[0] - r + k, :]))
    return out[r:-r, r:-r]


def view_depth(j):
    """Depth for exactly what the user's camera sees: the visible part of the backdrop (alpha > 0), with the camera's
    own focal length. Returns the crop box and a depth grid for it (no AI back layer)."""
    T = {}; t = time.time()
    im = b64png(j['image']).convert('RGBA')
    W, H = im.size
    a = np.asarray(im)[..., 3]
    ys, xs = np.nonzero(a > 8)
    if len(xs) < 100: raise RuntimeError('Nothing of the backdrop is in view')
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    crop = im.crop((x0, y0, x1, y1))
    rgb = Image.new('RGB', crop.size, (128, 128, 128)); rgb.paste(crop, mask=crop.split()[3])
    D = predict_depth(rgb, float(j['focal'])); T['depth'] = round(time.time() - t, 2); t = time.time()
    cw, ch = rgb.size
    gw = min(512, cw); gh = max(2, round(gw * ch / cw))
    Dg = np.asarray(Image.fromarray(D).resize((gw, gh), Image.BILINEAR), dtype=np.float32)
    if dev.type == 'cuda': torch.cuda.empty_cache()
    return {'box': [x0, y0, x1, y1], 'W': W, 'H': H, 'gw': gw, 'gh': gh, 'seconds': T,
            'depth': base64.b64encode(Dg.astype('<f4').tobytes()).decode(),
            'image': png64(crop)}


FIX_PROMPT_ORIG = ('Image 1 is a slightly moved camera view of the room in image 2, with smears, stretched streaks and glitches. '
                   'Fix image 1 so it looks as much like the original image 2 as possible: the same objects with exactly the same '
                   'shapes, faces, ears, patterns and details as in image 2, restored and sharp. Keep the camera angle, framing and '
                   "layout of image 1. Do not add, remove or redesign anything.")
_orig_cache = {}
def original_ref(path: str):
    """The original framed picture, uploaded once at good resolution, as FLUX's second reference (image 2)."""
    if not path or not os.path.exists(path): return None
    key = (path, os.path.getmtime(path))
    if key not in _orig_cache:
        im = Image.open(path).convert('RGB')
        k = min(1.0, (0.6e6 / (im.width * im.height)) ** 0.5)
        im = im.resize((max(16, round(im.width * k / 16) * 16), max(16, round(im.height * k / 16) * 16)), Image.LANCZOS)
        name = f'orig-{abs(hash(key)) % 10**8}.png'
        upload(im, name)
        _orig_cache[key] = name
    return _orig_cache[key]


FIX_PROMPT = ('Fix and sharpen this image. Remove smears, stretched streaks, warped or bent edges, blur, black gaps and '
              'any glitches. Keep the same room, objects, layout, perspective, colours, lighting and art style exactly as they are.')


def flux_img2img(img: Image.Image, prompt: str, denoise: float, seed: int, steps: int = 8, original: str | None = None) -> Image.Image:
    """Image-to-image: start from THIS image's own latent and only re-noise it part of the way (denoise),
    so layout, objects and colours stay; FLUX only redraws the damaged detail. The image is also the reference."""
    W, H = img.size
    k = min(1.0, (float(os.environ.get('ROOM_FLUX_MP', '0.6')) * 1e6 / (W * H)) ** 0.5)
    WW, HH = max(16, round(W * k / 16) * 16), max(16, round(H * k / 16) * 16)
    name = f'fix-{uuid.uuid4().hex[:8]}.png'
    upload(img.resize((WW, HH), Image.LANCZOS), name)
    wf = {
        '1': {'class_type': 'LoadImage', 'inputs': {'image': name}},
        '3': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'flux-2-klein-4b-fp8.safetensors', 'weight_dtype': 'default'}},
        '6': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'qwen_3_4b_fp4_flux2.safetensors', 'type': 'flux2', 'device': 'default'}},
        '7': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'flux2-vae.safetensors'}},
        '10': {'class_type': 'VAEEncode', 'inputs': {'pixels': ['1', 0], 'vae': ['7', 0]}},
        '8': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['6', 0], 'text': prompt}},
        '9': {'class_type': 'ReferenceLatent', 'inputs': {'conditioning': ['8', 0], 'latent': ['10', 0]}},
        '14': {'class_type': 'BasicGuider', 'inputs': {'model': ['3', 0], 'conditioning': ['9', 0]}},
        '16': {'class_type': 'Flux2Scheduler', 'inputs': {'steps': steps, 'width': WW, 'height': HH}},
        '19': {'class_type': 'SplitSigmasDenoise', 'inputs': {'sigmas': ['16', 0], 'denoise': denoise}},
        '17': {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': 'euler'}},
        '18': {'class_type': 'RandomNoise', 'inputs': {'noise_seed': seed}},
        # start from the image's own latent, run only the low-noise end of the schedule
        '11': {'class_type': 'SamplerCustomAdvanced', 'inputs': {'noise': ['18', 0], 'guider': ['14', 0], 'sampler': ['17', 0], 'sigmas': ['19', 1], 'latent_image': ['10', 0]}},
        '12': {'class_type': 'VAEDecode', 'inputs': {'samples': ['11', 0], 'vae': ['7', 0]}},
        '13': {'class_type': 'SaveImage', 'inputs': {'images': ['12', 0], 'filename_prefix': 'motion-studio/fix'}},
    }
    oname = original_ref(original) if original else None
    if oname:  # image 2: the original framed picture — copy real details (ears, faces) from it instead of guessing
        wf['20'] = {'class_type': 'LoadImage', 'inputs': {'image': oname}}
        wf['21'] = {'class_type': 'VAEEncode', 'inputs': {'pixels': ['20', 0], 'vae': ['7', 0]}}
        wf['22'] = {'class_type': 'ReferenceLatent', 'inputs': {'conditioning': ['9', 0], 'latent': ['21', 0]}}
        wf['14'] = {'class_type': 'BasicGuider', 'inputs': {'model': ['3', 0], 'conditioning': ['22', 0]}}
    pid = json.loads(comfy('/prompt', json.dumps({'prompt': wf, 'client_id': 'motion-studio-fix'}).encode(), {'Content-Type': 'application/json'}))['prompt_id']
    t0 = time.time()
    while time.time() - t0 < 240:
        time.sleep(0.2)
        h = json.loads(comfy(f'/history/{pid}')).get(pid)
        if not h: continue
        st = h.get('status', {})
        if st.get('status_str') == 'error':
            msgs = [m for m in st.get('messages', []) if m[0] == 'execution_error']
            raise RuntimeError(msgs[0][1].get('exception_message') if msgs else 'ComfyUI error')
        outs = h.get('outputs', {}).get('13', {}).get('images')
        if outs:
            o = outs[0]
            png = comfy('/view?' + urllib.parse.urlencode({'filename': o['filename'], 'subfolder': o.get('subfolder', ''), 'type': o.get('type', 'output')}))
            return Image.open(io.BytesIO(png)).convert('RGB').resize((W, H), Image.LANCZOS)
    raise RuntimeError('FLUX took too long')


def fix_frame(j):
    """Image-to-image "fix and sharpen" of exactly the frame in the viewport."""
    t = time.time()
    img = b64png(j['image']).convert('RGB')
    orig = j.get('original')
    prompt = j.get('prompt') or (FIX_PROMPT_ORIG if orig and os.path.exists(orig) else FIX_PROMPT)
    out = flux_img2img(img, prompt, float(j.get('denoise', 0.4)), int(j.get('seed', 7)), original=orig)
    return {'image': png64(out), 'seconds': round(time.time() - t, 2)}


def depth_only(j):
    img = b64png(j['image']).convert('RGB')
    D = predict_depth(img, float(j['focal'])) if j.get('focal') else None
    return {'depth': base64.b64encode(D.astype('<f4').tobytes()).decode(), 'w': img.size[0], 'h': img.size[1]}


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', int(os.environ.get('ROOM_PORT', 8093))), H).serve_forever()
