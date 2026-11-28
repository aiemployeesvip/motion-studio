"""Camera-move test: 3 methods x N room pictures -> mp4s.
  camtrol : modded CamTrol - point-cloud renders (camtrol_render.py) as the init latent of Wan2.2 TI2V 5B (+Turbo LoRA), denoise<1
  fun5b   : Wan2.2-Fun-5B-Control-Camera Q8 (+Turbo LoRA), camera preset
  fun13b  : Wan2.1-Fun-V1.1-1.3B-Control-Camera Q8 + CLIP Vision H, camera preset
usage: cam_tests.py OUTDIR METHOD ROOM.png [ROOM.png ...] [--renders DIR,DIR,...] [--pose "Pan Left"]
"""
import argparse, json, os, subprocess, time, urllib.request, urllib.parse, uuid
ap = argparse.ArgumentParser(); ap.add_argument('outdir'); ap.add_argument('method'); ap.add_argument('rooms', nargs='+')
ap.add_argument('--renders', default=''); ap.add_argument('--pose', default='Pan Left'); ap.add_argument('--frames', type=int, default=49)
ap.add_argument('--denoise', type=float, default=0.75); ap.add_argument('--seed', type=int, default=7); ap.add_argument('--nolora', action='store_true'); ap.add_argument('--tag', default='')
a = ap.parse_args(); URL = 'http://127.0.0.1:8188'; W, H = 832, 480
PROMPT = ('a cozy pastel pink girl\'s bedroom with a vanity mirror, shelves, plush toys, flowers and big bright windows, '
          'smooth steady camera move, the room stays still, sharp detailed, photoreal soft daylight')
NEG = 'blurry, distorted, warping, flicker, morphing objects, people, text, watermark, low quality'


def req(path, data=None, headers=None):
    with urllib.request.urlopen(urllib.request.Request(URL + path, data=data, headers=headers or {}), timeout=3600) as f: return f.read()


def upload(path):
    bnd = uuid.uuid4().hex; data = open(path, 'rb').read()
    body = (f'--{bnd}\r\nContent-Disposition: form-data; name="image"; filename="camtest_{uuid.uuid4().hex[:6]}.png"\r\nContent-Type: image/png\r\n\r\n').encode() + data + f'\r\n--{bnd}--\r\n'.encode()
    return json.loads(req('/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={bnd}'}))['name']


def graph(room, render_dir):
    g = {'img': {'class_type': 'LoadImage', 'inputs': {'image': upload(room)}},
         'te': {'class_type': 'CLIPLoaderGGUF', 'inputs': {'clip_name': 'umt5-xxl-encoder-Q8_0.gguf', 'type': 'wan'}},
         'pos': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['te', 0], 'text': PROMPT}},
         'neg': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['te', 0], 'text': NEG}}}
    five = a.method in ('camtrol', 'fun5b')   # camtrol13 = CamTrol renders + Wan Fun 1.3B camera model
    g['vae'] = {'class_type': 'VAELoader', 'inputs': {'vae_name': 'split_files/vae/' + ('wan2.2_vae.safetensors' if five else 'wan_2.1_vae.safetensors')}}
    unet = {'camtrol': 'Wan2.2-TI2V-5B-Q8_0.gguf', 'fun5b': 'Wan2.2-Fun-5B-Control-Camera-Q8_0.gguf', 'fun13b': 'Wan2.1-Fun-V1.1-1.3B-Control-Camera-Q8_0.gguf', 'camtrol13': 'Wan2.1-Fun-V1.1-1.3B-Control-Camera-Q8_0.gguf'}[a.method]
    g['unet'] = {'class_type': 'UnetLoaderGGUF', 'inputs': {'unet_name': unet}}
    m = ['unet', 0]
    if five and not a.nolora:
        g['lora'] = {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': m, 'lora_name': 'LoRAs/Wan22-Turbo/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors', 'strength_model': 1.0}}; m = ['lora', 0]
    g['ms'] = {'class_type': 'ModelSamplingSD3', 'inputs': {'model': m, 'shift': 5.0 if five else 3.0}}
    pos, neg, lat = ['pos', 0], ['neg', 0], None
    if a.method == 'camtrol':
        g['ren'] = {'class_type': 'LoadFramesFromDir', 'inputs': {'directory': render_dir, 'pattern': 'f*.png'}}
        g['lat'] = {'class_type': 'Wan22CamTrolLatent', 'inputs': {'vae': ['vae', 0], 'start_image': ['img', 0], 'render_video': ['ren', 0], 'width': W, 'height': H}}
        lat = ['lat', 0]; steps, cfg, den = (20, 5.0, a.denoise) if a.nolora else (8, 1.0, a.denoise)
    else:
        g['cam'] = {'class_type': 'WanCameraEmbedding', 'inputs': {'camera_pose': a.pose, 'width': W, 'height': H, 'length': a.frames, 'speed': 1.0}}
        if a.method == 'fun5b':
            g['i2v'] = {'class_type': 'Wan22FunCameraImageToVideo', 'inputs': {'positive': pos, 'negative': neg, 'vae': ['vae', 0], 'width': W, 'height': H, 'length': a.frames, 'batch_size': 1, 'start_image': ['img', 0], 'camera_conditions': ['cam', 0]}}
            steps, cfg = (20, 5.0) if a.nolora else (8, 1.0)
        else:
            g['cvl'] = {'class_type': 'CLIPVisionLoader', 'inputs': {'clip_name': 'clip_vision_h.safetensors'}}
            g['cve'] = {'class_type': 'CLIPVisionEncode', 'inputs': {'clip_vision': ['cvl', 0], 'image': ['img', 0], 'crop': 'none'}}
            g['i2v'] = {'class_type': 'WanCameraImageToVideo', 'inputs': {'positive': pos, 'negative': neg, 'vae': ['vae', 0], 'width': W, 'height': H, 'length': a.frames, 'batch_size': 1, 'clip_vision_output': ['cve', 0], 'start_image': ['img', 0], 'camera_conditions': ['cam', 0]}}
            steps, cfg = 20, 5.0
        pos, neg, lat = ['i2v', 0], ['i2v', 1], ['i2v', 2]; den = 1.0
        if a.method == 'camtrol13':   # CamTrol: the point-cloud renders are the starting latent, partly re-noised
            g['ren'] = {'class_type': 'LoadFramesFromDir', 'inputs': {'directory': render_dir, 'pattern': 'f*.png'}}
            g['renc'] = {'class_type': 'VAEEncode', 'inputs': {'pixels': ['ren', 0], 'vae': ['vae', 0]}}
            lat = ['renc', 0]; den = a.denoise
    g['ks'] = {'class_type': 'KSampler', 'inputs': {'model': ['ms', 0], 'positive': pos, 'negative': neg, 'latent_image': lat, 'seed': a.seed, 'steps': steps, 'cfg': cfg, 'sampler_name': 'euler' if five else 'uni_pc', 'scheduler': 'simple', 'denoise': den}}
    g['dec'] = {'class_type': 'VAEDecodeTiled', 'inputs': {'samples': ['ks', 0], 'vae': ['vae', 0], 'tile_size': 512, 'overlap': 64, 'temporal_size': 64, 'temporal_overlap': 8}}
    g['save'] = {'class_type': 'SaveImage', 'inputs': {'images': ['dec', 0], 'filename_prefix': f'camtest/{a.method}'}}
    return g


os.makedirs(a.outdir, exist_ok=True)
renders = a.renders.split(',') if a.renders else [''] * len(a.rooms)
for room, rdir in zip(a.rooms, renders):
    name = f'{a.method}{a.tag}-{os.path.splitext(os.path.basename(room))[0]}'
    t0 = time.time()
    pid = json.loads(req('/prompt', json.dumps({'prompt': graph(room, rdir)}).encode(), {'Content-Type': 'application/json'}))['prompt_id']
    while True:
        time.sleep(3); h = json.loads(req(f'/history/{pid}')).get(pid)
        if h and (h.get('status', {}).get('completed') or h.get('status', {}).get('status_str') == 'error'): break
    if h['status'].get('status_str') == 'error':
        msg = [m for m in h['status'].get('messages', []) if m[0] == 'execution_error']
        print(json.dumps({'name': name, 'ok': False, 'error': msg[0][1].get('exception_message', '')[:400] if msg else '?'}), flush=True); continue
    fdir = os.path.join(a.outdir, name); os.makedirs(fdir, exist_ok=True)
    for i, o in enumerate(h['outputs']['save']['images']):
        open(os.path.join(fdir, f'{i:03d}.png'), 'wb').write(req('/view?' + urllib.parse.urlencode({'filename': o['filename'], 'subfolder': o['subfolder'], 'type': o['type']})))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '16', '-i', os.path.join(fdir, '%03d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', os.path.join(a.outdir, name + '.mp4')])
    print(json.dumps({'name': name, 'ok': True, 'seconds': round(time.time() - t0, 1)}), flush=True)
