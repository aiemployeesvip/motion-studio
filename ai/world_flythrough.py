"""Stage 4 test of the low-VRAM world pipeline: ONE fly-through with Wan 2.2 TI2V 5B (Q8 GGUF) + Matrix-3D's 5B
panorama LoRA (via our ComfyUI-Matrix3D-5B node) + the 5B Turbo speed LoRA. No CLIP Vision.
Camera render, prompts and path come from Mickmumpitz's SplatKit graph (SplatKit_CameraPlotRenderControlGeo).

usage: world_flythrough.py PANO.png OUTDIR [--anchors "x,y,z\\n..."] [--steps 4] [--cfg 1] [--seed 0]
Writes OUTDIR/control/*.png (the render with holes), OUTDIR/mask/*.png and OUTDIR/frames/*.png (the 5B result). Prints JSON.
"""
import argparse, json, os, time, urllib.request, urllib.parse, uuid

ap = argparse.ArgumentParser()
ap.add_argument('pano'); ap.add_argument('outdir')
ap.add_argument('--anchors', default='0.000, 0.000, 0.000\n0.199, 0.021, 0.482\n-0.184, 0.043, 0.864\n-0.006, 0.032, 1.477')
ap.add_argument('--steps', type=int, default=4); ap.add_argument('--cfg', type=float, default=1.0)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--length', type=int, default=81)
ap.add_argument('--turbo', type=float, default=1.0, help='Turbo speed LoRA strength (0 = off)')
ap.add_argument('--url', default='http://127.0.0.1:8188')
a = ap.parse_args()
t0 = time.time()
POS = 'A high quality panoramic video of the scene, photorealistic, very clear, smooth camera movement, ultra-detailed, high resolution. Panorama.'
NEG = 'The video is not of a high quality, it has a low resolution. Distortion. strange artifacts.'


def req(path, data=None, headers=None, timeout=3600):
    r = urllib.request.Request(a.url + path, data=data, headers=headers or {})
    with urllib.request.urlopen(r, timeout=timeout) as f: return f.read()


def upload(data, name):
    bnd = uuid.uuid4().hex
    body = (f'--{bnd}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() + data + \
           (f'\r\n--{bnd}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{bnd}--\r\n').encode()
    return json.loads(req('/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={bnd}'}))['name']


import hashlib
pano_bytes = open(a.pano, 'rb').read()
pano = upload(pano_bytes, f'world_pano_{hashlib.md5(pano_bytes).hexdigest()[:10]}.png')  # same name -> ComfyUI keeps the camera render cached
W, H = 1408, 704      # the 5B's training size (2:1)
g = {
    '1': {'class_type': 'LoadImage', 'inputs': {'image': pano}},
    # his camera render: panorama -> MoGe mesh -> fly-through with holes + validity mask (1440x720 equirect)
    '27': {'class_type': 'SplatKit_CameraPlotRenderControlGeo', 'inputs': {'panorama': ['1', 0], 'anchors': a.anchors, 'orientation': 'look_forward',
                                                                         'length': a.length, 'moge_level': 9, 'moge_ckpt': 'auto (download)', 'look_at_target': ''}},
    '30': {'class_type': 'ImageScale', 'inputs': {'image': ['27', 0], 'upscale_method': 'lanczos', 'width': W, 'height': H, 'crop': 'disabled'}},
    '31': {'class_type': 'ImageScale', 'inputs': {'image': ['27', 1], 'upscale_method': 'bilinear', 'width': W, 'height': H, 'crop': 'disabled'}},
    '32': {'class_type': 'ImageFromBatch', 'inputs': {'image': ['30', 0], 'batch_index': 0, 'length': 1}},
    # Wan 2.2 TI2V 5B (Q8) + Turbo speed LoRA + Matrix-3D 5B LoRA & extra condition (our node)
    '4': {'class_type': 'UnetLoaderGGUF', 'inputs': {'unet_name': 'Wan2.2-TI2V-5B-Q8_0.gguf'}},
    '12': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'split_files/vae/wan2.2_vae.safetensors'}},
    '5': {'class_type': 'Matrix3D5BPanoFlyThrough', 'inputs': {'model': ['4', 0], 'vae': ['12', 0], 'lora_name': 'checkpoints/pano_video_gen_720p_5b.safetensors',
                                                               'strength': 1.0, 'rendered_video': ['30', 0], 'rendered_mask': ['31', 0]}},
    '8': {'class_type': 'ModelSamplingSD3', 'inputs': {'model': ['7', 0], 'shift': 5}},
    '9': {'class_type': 'CLIPLoaderGGUF', 'inputs': {'clip_name': 'umt5-xxl-encoder-Q8_0.gguf', 'type': 'wan'}},
    '10': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['9', 0], 'text': POS}},
    '11': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['9', 0], 'text': NEG}},
    '16': {'class_type': 'Wan22ImageToVideoLatent', 'inputs': {'vae': ['12', 0], 'width': W, 'height': H, 'length': a.length, 'batch_size': 1, 'start_image': ['32', 0]}},
    '17': {'class_type': 'KSampler', 'inputs': {'model': ['8', 0], 'positive': ['10', 0], 'negative': ['11', 0], 'latent_image': ['16', 0], 'seed': a.seed,
                                                'steps': a.steps, 'cfg': a.cfg, 'sampler_name': 'euler', 'scheduler': 'simple', 'denoise': 1.0}},
    '18': {'class_type': 'VAEDecodeTiled', 'inputs': {'samples': ['17', 0], 'vae': ['12', 0], 'tile_size': 512, 'overlap': 64, 'temporal_size': 64, 'temporal_overlap': 8}},
    '19': {'class_type': 'ImageScale', 'inputs': {'image': ['18', 0], 'upscale_method': 'lanczos', 'width': 1440, 'height': 720, 'crop': 'disabled'}},
    '40': {'class_type': 'SaveImage', 'inputs': {'images': ['19', 0], 'filename_prefix': 'world/fly/frame'}},
    '41': {'class_type': 'SaveImage', 'inputs': {'images': ['27', 0], 'filename_prefix': 'world/fly/control'}},
    '42': {'class_type': 'SaveImage', 'inputs': {'images': ['27', 1], 'filename_prefix': 'world/fly/mask'}},
}
if a.turbo > 0:
    g['7'] = {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': ['5', 0], 'lora_name': 'LoRAs/Wan22-Turbo/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors', 'strength_model': a.turbo}}
else:
    g['8']['inputs']['model'] = ['5', 0]
pid = json.loads(req('/prompt', json.dumps({'prompt': g, 'client_id': 'motion-studio-fly'}).encode(), {'Content-Type': 'application/json'}))['prompt_id']
while True:
    time.sleep(3)
    h = json.loads(req(f'/history/{pid}')).get(pid)
    if not h: continue
    st = h.get('status', {})
    if st.get('status_str') == 'error':
        msgs = [m for m in st.get('messages', []) if m[0] == 'execution_error']
        raise SystemExit(json.dumps({'ok': False, 'error': (msgs[0][1].get('node_type'), msgs[0][1].get('exception_message', '')[:600]) if msgs else 'ComfyUI error'}))
    if st.get('completed'): break
for node, sub in (('40', 'frames'), ('41', 'control'), ('42', 'mask')):
    d = os.path.join(a.outdir, sub); os.makedirs(d, exist_ok=True)
    for i, o in enumerate(h['outputs'].get(node, {}).get('images', [])):
        data = req('/view?' + urllib.parse.urlencode({'filename': o['filename'], 'subfolder': o.get('subfolder', ''), 'type': o.get('type', 'output')}))
        open(os.path.join(d, f'{i:03d}.png'), 'wb').write(data)
print(json.dumps({'ok': True, 'seconds': round(time.time() - t0, 1), 'frames': len(h['outputs'].get('40', {}).get('images', []))}))
