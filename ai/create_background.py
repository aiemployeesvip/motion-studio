"""Create background: picture -> 2K 360 panorama -> camera move, for Motion Studio's "Create background" panel.

  create_background.py image  OUT.png  --prompt "a cozy pink bedroom"            Z-Image Turbo, ~30 s
  create_background.py pano   IMAGE OUT_PANO.png --room ROOM.json [--hfov 70]    2K 360 panorama + room box, ~3-6 min
  create_background.py move   VIEW.png OUT.mp4 --move MOVE [--scale 1] [--seconds 4] [--engine fast|wan]
      fast (default, ~1-2 min): any CamTrol motion (camtrol_moves.json, or words like "zoom in then pan left").
            Depth Pro 2 point cloud -> render the camera's LAST view -> Z-Image Turbo paints only what's new there ->
            keyframes from both pictures -> Open-Frame-gen Nano makes the in-between frames (frame_gen.py) -> 24 fps
      wan  (~5-10 min): truck_left / truck_right / zoom_in through Wan 2.1 Fun 1.3B (the older, slower way)

Prints "STEP i/n: what" lines while it works and one "RESULT {json}" line at the end. Needs ComfyUI on :8188.
The camera move is the winner of our tests: the framed view is upscaled (RealESRGAN x2, then a light Z-Image Turbo
detail pass), Z-Image Turbo outpaints the side the camera moves towards, Depth Pro 2 builds a point cloud that's
rendered along the move, and Wan 2.1 Fun 1.3B Control-Camera turns the renders into a clean video.
"""
import argparse, io, json, os, shutil, subprocess, sys, tempfile, time, urllib.parse, urllib.request, uuid
from PIL import Image, ImageOps

AI = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser(os.environ.get('MOTION_AI_HOME', '~/motion-ai'))
sys.path.insert(0, AI)
from venvpy import venv_python
PY = venv_python(os.path.join(HOME, 'ComfyUI', '.venv'))
DP2 = venv_python(os.path.join(HOME, 'ml-depth-pro-2', '.venv'))
URL = 'http://127.0.0.1:8188'
W, H = 832, 480
ZI = {'unet': 'z-image-turbo-Q4_K_M.gguf', 'te': 'qwen_3_4b_fp4_flux2.safetensors', 'vae': 'zimage/ae.safetensors'}


def step(i, n, what):
    print(f'STEP {i}/{n}: {what}', flush=True)


def done(**kw):
    print('RESULT ' + json.dumps(kw), flush=True)


def req(path, data=None, headers=None, timeout=1800):
    with urllib.request.urlopen(urllib.request.Request(URL + path, data=data, headers=headers or {}), timeout=timeout) as f:
        return f.read()


def upload(img, name):
    b = io.BytesIO(); img.save(b, 'PNG'); bnd = uuid.uuid4().hex
    body = (f'--{bnd}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() + b.getvalue() + f'\r\n--{bnd}--\r\n'.encode()
    return json.loads(req('/upload/image', body, {'Content-Type': f'multipart/form-data; boundary={bnd}'}))['name']


def run_graph(g, out_node):
    pid = json.loads(req('/prompt', json.dumps({'prompt': g}).encode(), {'Content-Type': 'application/json'}))['prompt_id']
    while True:
        time.sleep(1.5)
        h = json.loads(req(f'/history/{pid}')).get(pid)
        if h and (h['status'].get('completed') or h['status'].get('status_str') == 'error'):
            break
    if h['status'].get('status_str') == 'error':
        m = [x for x in h['status']['messages'] if x[0] == 'execution_error']
        raise SystemExit(json.dumps({'ok': False, 'error': (m[0][1].get('exception_message', '') if m else 'ComfyUI error')[:400]}))
    o = h['outputs'][out_node]['images'][0]
    return Image.open(io.BytesIO(req('/view?' + urllib.parse.urlencode({'filename': o['filename'], 'subfolder': o['subfolder'], 'type': o['type']})))).convert('RGB')


def zimage(prompt, width, height, seed=1, image=None, denoise=1.0):
    """Z-Image Turbo: text-to-image, or a light img2img pass when image is given."""
    g = {
        'unet': {'class_type': 'UnetLoaderGGUF', 'inputs': {'unet_name': ZI['unet']}},
        'te': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': ZI['te'], 'type': 'lumina2', 'device': 'default'}},
        'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': ZI['vae']}},
        'ms': {'class_type': 'ModelSamplingAuraFlow', 'inputs': {'model': ['unet', 0], 'shift': 3.0}},
        'pos': {'class_type': 'CLIPTextEncode', 'inputs': {'clip': ['te', 0], 'text': prompt}},
        'neg': {'class_type': 'ConditioningZeroOut', 'inputs': {'conditioning': ['pos', 0]}},
        'ks': {'class_type': 'KSampler', 'inputs': {'model': ['ms', 0], 'positive': ['pos', 0], 'negative': ['neg', 0], 'seed': seed,
                                                    'steps': 8, 'cfg': 1.0, 'sampler_name': 'res_multistep', 'scheduler': 'simple', 'denoise': denoise}},
        'dec': {'class_type': 'VAEDecode', 'inputs': {'samples': ['ks', 0], 'vae': ['vae', 0]}},
        'save': {'class_type': 'SaveImage', 'inputs': {'images': ['dec', 0], 'filename_prefix': 'createbg/z'}},
    }
    if image is None:
        g['lat'] = {'class_type': 'EmptySD3LatentImage', 'inputs': {'width': width, 'height': height, 'batch_size': 1}}
    else:
        g['img'] = {'class_type': 'LoadImage', 'inputs': {'image': upload(image.resize((width, height), Image.LANCZOS), f'cbg_{uuid.uuid4().hex[:6]}.png')}}
        g['lat'] = {'class_type': 'VAEEncode', 'inputs': {'pixels': ['img', 0], 'vae': ['vae', 0]}}
    g['ks']['inputs']['latent_image'] = ['lat', 0]
    return run_graph(g, 'save')


def esrgan_x2(img):
    g = {'img': {'class_type': 'LoadImage', 'inputs': {'image': upload(img, f'cbg_{uuid.uuid4().hex[:6]}.png')}},
         'um': {'class_type': 'UpscaleModelLoader', 'inputs': {'model_name': 'RealESRGAN_x2.pth'}},
         'up': {'class_type': 'ImageUpscaleWithModel', 'inputs': {'upscale_model': ['um', 0], 'image': ['img', 0]}},
         'save': {'class_type': 'SaveImage', 'inputs': {'images': ['up', 0], 'filename_prefix': 'createbg/up'}}}
    return run_graph(g, 'save')


def sh(args, **kw):
    r = subprocess.run(args, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise SystemExit(json.dumps({'ok': False, 'error': (r.stderr or r.stdout).strip()[-400:]}))
    return r.stdout


def cmd_image(a):
    step(1, 1, 'Painting your picture with Z-Image Turbo')
    t0 = time.time()
    img = zimage(a.prompt + ', wide angle interior photo, eye level, level horizon, photoreal, highly detailed', 1344, 768, seed=a.seed)
    img.save(a.out)
    done(ok=True, file=a.out, seconds=round(time.time() - t0))


def cmd_pano(a):
    t0 = time.time(); tmp = tempfile.mkdtemp(prefix='createbg_')
    step(1, 3, 'Growing the picture into a full 360° panorama (2K)')
    sh([PY, os.path.join(AI, 'world_pano.py'), a.image, tmp, '--hfov', str(a.hfov), '--prompt', a.prompt or ''])
    shutil.copy(os.path.join(tmp, 'pano_2k.png'), a.out)
    step(2, 3, 'Measuring the room in 3D (Depth Pro 2)')
    pre = os.path.join(tmp, 'pano_depth')
    sh([DP2, os.path.join(AI, 'pano_depth.py'), a.out, pre, '--face', '1024', '--out-width', '2048'])
    step(3, 3, 'Fitting the room box')
    if a.room:
        os.makedirs(os.path.dirname(a.room), exist_ok=True)
        sh([sys.executable, os.path.join(AI, 'pano_room.py'), pre, a.room])
    shutil.rmtree(tmp, ignore_errors=True)
    done(ok=True, file=a.out, seconds=round(time.time() - t0))


def cmd_move(a):
    try:
        if a.engine == 'fast':
            return cmd_move_fast(a)
        return cmd_move_wan(a)
    finally:
        for f in (a.view, a.path_file):   # the studio's temporary copies of the framed shot and the flown path
            if f and os.path.basename(f).startswith('.view-'):
                try: os.remove(f)
                except OSError: pass


def cmd_move_wan(a):
    a.move = {'truck_left': 'pan_left', 'truck_right': 'pan_right', 'zoom_in': 'push_in'}.get(a.move, a.move)
    if a.move not in ('pan_left', 'pan_right', 'push_in'):
        raise SystemExit(json.dumps({'ok': False, 'error': 'The Wan engine only does Truck Left, Truck Right and Zoom In. Use Fast for the rest.'}))
    t0 = time.time(); tmp = tempfile.mkdtemp(prefix='createbg_')
    n = 5 if a.move != 'push_in' else 4
    view = Image.open(a.view).convert('RGB')
    # crop the framed view to the video's shape (16:9-ish 832x480)
    view = ImageOps.fit(view, (max(W, view.width), round(max(W, view.width) * H / W)), Image.LANCZOS)
    step(1, n, 'Upscaling the shot (RealESRGAN x2 + a light Z-Image Turbo detail pass)')
    up = esrgan_x2(view)
    up = zimage('sharp detailed photo, crisp textures, same scene', W * 2, H * 2, seed=3, image=up, denoise=0.3)
    shot = up.resize((W, H), Image.LANCZOS)
    if a.move == 'pan_right':
        shot = ImageOps.mirror(shot)   # pan right = pan left on the mirrored picture, mirrored back at the end
    shot_p = os.path.join(tmp, 'shot.png'); shot.save(shot_p)
    renders = os.path.join(tmp, 'renders')
    if a.move == 'push_in':
        step(2, n, 'Building the 3D point cloud and rendering the push-in (Depth Pro 2)')
        sh([PY, os.path.join(AI, 'camtrol_render.py'), shot_p, renders, '--move', 'zoom_in', '--amount', '0.35'])
        pose = 'Zoom In'
    else:
        step(2, n, 'Painting what the camera will discover at the edge (Z-Image Turbo outpaint)')
        wide = os.path.join(tmp, 'wide.png')
        sh([PY, os.path.join(AI, 'zimage_outpaint.py'), shot_p, wide, '--left', '192', '--prompt', a.prompt or 'the same room, continuing naturally, photoreal, highly detailed'])
        step(3, n, 'Building the 3D point cloud and rendering the move (Depth Pro 2)')
        sh([PY, os.path.join(AI, 'camtrol_render.py'), shot_p, renders, '--wide', wide, '--left', '192'])
        pose = 'Pan Left'
    step(n - 1, n, 'Turning it into video (Wan 2.1 Fun 1.3B camera model, a few minutes)')
    vids = os.path.join(tmp, 'vids')
    sh([PY, os.path.join(AI, 'cam_tests.py'), vids, 'camtrol13', shot_p, '--renders', renders, '--denoise', '0.55', '--pose', pose], cwd=tmp)
    step(n, n, 'Saving the clip')
    mp4 = os.path.join(vids, 'camtrol13-shot.mp4')
    vf = ['-vf', 'hflip'] if a.move == 'pan_right' else []
    sh(['ffmpeg', '-y', '-loglevel', 'error', '-i', mp4, *vf, '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', a.out])
    shutil.rmtree(tmp, ignore_errors=True)
    done(ok=True, file=a.out, seconds=round(time.time() - t0))


def cmd_move_fast(a):
    """The camera's last view is the only picture Z-Image paints; Nano makes the frames in between."""
    t0 = time.time(); tmp = tempfile.mkdtemp(prefix='createbg_'); n = 6
    FW, FH = 1280, 720
    fps, every, passes = 24, 4, 2                         # keyframe every 4th frame, Nano fills 3 between each (2 passes)
    frames = int(round(a.seconds * fps / every)) * every + 1
    src = Image.open(a.view).convert('RGB')
    view = ImageOps.fit(src, (FW, FH), Image.LANCZOS)
    where = []
    if a.target:   # the spot clicked on the stage, moved into the centre-cropped 16:9 shot
        u, v = (float(x) for x in a.target.split(','))
        w, h = src.size; R = FW / FH
        if w / h > R: cw = h * R; u = (u * w - (w - cw) / 2) / cw
        else: ch = w / R; v = (v * h - (h - ch) / 2) / ch
        where = ['--target', f'{min(1, max(0, u)):.4f},{min(1, max(0, v)):.4f}']
    elif a.path_file:
        where = ['--path-file', a.path_file]
    step(1, n, 'Sharpening the shot (RealESRGAN x2 + a light Z-Image Turbo detail pass)')
    up = zimage('sharp detailed photo, crisp textures, same scene', FW, FH, seed=3, image=esrgan_x2(view), denoise=0.25)
    shot = os.path.join(tmp, 'shot.png'); up.resize((FW, FH), Image.LANCZOS).save(shot)
    work = os.path.join(tmp, 'work')
    step(2, n, 'Measuring the room in 3D and moving the camera to its last spot (Depth Pro 2)')
    sh([PY, os.path.join(AI, 'camtrol_path.py'), 'end', shot, work, '--move', a.move, '--scale', str(a.scale), *where])
    step(3, n, 'Painting what the camera discovers in its last view (Z-Image Turbo)')
    end = os.path.join(work, 'end.png')
    sh([PY, os.path.join(AI, 'zimage_inpaint.py'), os.path.join(work, 'end_raw.png'), os.path.join(work, 'end_mask.png'), end,
        '--prompt', (a.prompt + ', ' if a.prompt else '') + 'the same place, continuing naturally, photoreal, highly detailed'])
    step(4, n, f'Rendering {frames // every + 1} keyframes from both pictures')
    keys = os.path.join(tmp, 'keys')
    sh([PY, os.path.join(AI, 'camtrol_path.py'), 'keys', shot, end, keys, '--work', work, '--frames', str(frames), '--every', str(every)])
    step(5, n, 'Making the in-between frames (Open-Frame-gen Nano)')
    allf = os.path.join(tmp, 'frames')
    sh([PY, os.path.join(AI, 'frame_gen.py'), keys, allf, '--passes', str(passes)])
    step(6, n, 'Saving the clip')
    sh(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', os.path.join(allf, 'f%03d.png'),
        '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', a.out])
    shutil.rmtree(tmp, ignore_errors=True)
    done(ok=True, file=a.out, frames=frames, fps=fps, seconds=round(time.time() - t0))


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest='cmd', required=True)
p = sub.add_parser('image'); p.add_argument('out'); p.add_argument('--prompt', required=True); p.add_argument('--seed', type=int, default=1)
p = sub.add_parser('pano'); p.add_argument('image'); p.add_argument('out'); p.add_argument('--room', default=''); p.add_argument('--hfov', type=float, default=70); p.add_argument('--prompt', default='')
p = sub.add_parser('move'); p.add_argument('view'); p.add_argument('out'); p.add_argument('--move', default='pan_left'); p.add_argument('--prompt', default='')
p.add_argument('--engine', default='fast', choices=['fast', 'wan']); p.add_argument('--scale', type=float, default=1.0); p.add_argument('--seconds', type=float, default=4.0)
p.add_argument('--target', default='', help='U,V: fly toward this spot of the framed view (0..1)'); p.add_argument('--path-file', default='', help='a flown camera path (JSON)')
a = ap.parse_args()
{'image': cmd_image, 'pano': cmd_pano, 'move': cmd_move}[a.cmd](a)
