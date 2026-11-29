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


def remove_invented(shot, end, mask, work, rounds, scene=''):
    """Watcher -> boxes of invented objects -> rough fill from around them -> Z-Image repaints only the boxes as empty
    surface -> watcher checks again. Every frame of the move borrows from this last frame, so this cleans the whole clip."""
    import cv2, numpy as np
    log, W = [], os.path.join(AI, 'watcher.py')
    for k in range(rounds + 1):
        v = json.loads(sh([sys.executable, W, 'check', shot, end, mask]).strip().splitlines()[-1])
        if v.get('clean') or k == rounds:
            log.append({'round': k, 'left': v.get('new', [])}); break
        img = cv2.imread(end); H, Wd = img.shape[:2]
        rm = np.zeros((H, Wd), np.uint8)
        for x1, y1, x2, y2 in v.get('boxes', []):
            px, py = (x2 - x1) * 0.12 * Wd, (y2 - y1) * 0.12 * H           # a little around the object, for its shadow
            rm[max(0, int(y1 * H - py)):int(y2 * H + py), max(0, int(x1 * Wd - px)):int(x2 * Wd + px)] = 255
        rm = cv2.dilate(rm, np.ones((15, 15), np.uint8))
        pre = os.path.join(work, f'remove{k}_in.png'); rmp = os.path.join(work, f'remove{k}_mask.png'); out = os.path.join(work, f'remove{k}.png')
        cv2.imwrite(pre, cv2.inpaint(img, rm, 9, cv2.INPAINT_TELEA)); cv2.imwrite(rmp, rm)   # start from the surroundings, not the object
        print(f"REMOVE round {k + 1}: {', '.join(v.get('new', []))}", flush=True)
        subprocess.run([sys.executable, W, 'stop'], capture_output=True)
        sh([PY, os.path.join(AI, 'zimage_inpaint.py'), pre, rmp, out, '--seed', str(41 + 13 * k), '--denoise', '0.85', '--prompt',
            (scene + ', ' if scene else '') + 'the same place, plain empty surface continuing, nothing there, no objects, '
            'no ' + ', no '.join(v.get('new', [])) + ', photoreal'])
        shutil.copy(out, end)
        log.append({'round': k, 'removed': v.get('new', [])})
    subprocess.run([sys.executable, W, 'stop'], capture_output=True)
    return log


def add_objects(end, work, adds, scene='', tries=3):
    """Paint things in ON PURPOSE: each 'what@x1,y1,x2,y2' (0..1 of the last view) is painted only inside its box, then
    the watcher has to find it there; if it doesn't, it's painted again with another seed."""
    import cv2, numpy as np
    log, W = [], os.path.join(AI, 'watcher.py')
    for i, spec in enumerate(adds):
        what, _, box = spec.rpartition('@')
        x1, y1, x2, y2 = (min(1.0, max(0.0, float(v))) for v in box.split(','))
        img = cv2.imread(end); H, Wd = img.shape[:2]
        m = np.zeros((H, Wd), np.uint8); m[int(y1 * H):int(y2 * H), int(x1 * Wd):int(x2 * Wd)] = 255
        mp = os.path.join(work, f'add{i}_mask.png'); cv2.imwrite(mp, m)
        done_ok = False
        for k in range(tries):
            out = os.path.join(work, f'add{i}_{k}.png')
            print(f'ADD {what} (try {k + 1})', flush=True)
            subprocess.run([sys.executable, W, 'stop'], capture_output=True)
            sh([PY, os.path.join(AI, 'zimage_inpaint.py'), end, mp, out, '--seed', str(71 + 19 * k), '--strength', '0.5', '--prompt',
                f'{what}, in {scene or "the same place"}, matching the light and perspective of the room, photoreal, highly detailed'])
            v = json.loads(sh([sys.executable, W, 'verify', out, what, f'{x1},{y1},{x2},{y2}']).strip().splitlines()[-1])
            if v.get('ok'):
                shutil.copy(out, end); done_ok = True; break
        log.append({'add': what, 'box': [x1, y1, x2, y2], 'ok': done_ok, 'tries': k + 1})
        print(f"ADD {what}: {'there' if done_ok else 'not found after ' + str(tries) + ' tries, left out'}", flush=True)
    subprocess.run([sys.executable, W, 'stop'], capture_output=True)
    return log


def crop_box(spec, size, R):
    """'what@x1,y1,x2,y2' drawn on the stage view -> the same box in the centre-cropped 16:9 shot."""
    what, _, box = spec.rpartition('@'); x1, y1, x2, y2 = (float(v) for v in box.split(','))
    w, h = size
    if w / h > R:
        cw = h * R; f = lambda u: (u * w - (w - cw) / 2) / cw; x1, x2 = f(x1), f(x2)
    else:
        ch = w / R; f = lambda v: (v * h - (h - ch) / 2) / ch; y1, y2 = f(y1), f(y2)
    c = lambda v: min(1.0, max(0.0, v))
    return f'{what}@{c(x1):.4f},{c(y1):.4f},{c(x2):.4f},{c(y2):.4f}'


def cmd_move_fast(a):
    """The camera's last view is the only picture Z-Image paints; Nano makes the frames in between."""
    t0 = time.time(); tmp = tempfile.mkdtemp(prefix='createbg_'); n = 6
    FW, FH = 1280, 720
    fps, passes = 24, a.passes; every = 2 ** passes        # default: keyframe every 4th frame, Nano fills 3 between each (2 passes)
    times = {}; tick = [time.time()]
    def lap(k): times[k] = round(time.time() - tick[0], 1); tick[0] = time.time()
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
    up = esrgan_x2(view)
    if a.sharpen > 0:
        up = zimage('sharp detailed photo, crisp textures, same scene', FW, FH, seed=3, image=up, denoise=a.sharpen)
    shot = os.path.join(tmp, 'shot.png'); up.resize((FW, FH), Image.LANCZOS).save(shot); lap('sharpen')
    report = {}
    if a.add_shot:   # boxes drawn on the stage: painted into the starting picture, so they're in 3D for the whole move
        os.makedirs(os.path.join(tmp, 'work'), exist_ok=True)
        report['added_to_shot'] = add_objects(shot, os.path.join(tmp, 'work'), [crop_box(x, src.size, FW / FH) for x in a.add_shot], a.prompt)
        lap('add to shot')
    work = os.path.join(tmp, 'work')
    step(2, n, 'Measuring the room in 3D and moving the camera to its last spot (Depth Pro 2)')
    sh([PY, os.path.join(AI, 'camtrol_path.py'), 'end', shot, work, '--move', a.move, '--scale', str(a.scale), '--dilate', str(a.dilate), *where])
    lap('depth+end view')
    step(3, n, 'Painting what the camera discovers in its last view (Z-Image Turbo)' + (' + the watcher checks it' if a.watch else ''))
    end = os.path.join(work, 'end.png'); raw, mask = os.path.join(work, 'end_raw.png'), os.path.join(work, 'end_mask.png')
    keep = ('the same place, a plain continuation of the walls, floor, ceiling and surfaces already there, nothing new added, '
            'photoreal, highly detailed') if a.strict else 'the same place, continuing naturally, photoreal, highly detailed'
    tries, banned = [], []
    for k in range(max(1, a.watch)):
        no = (', no ' + ', no '.join(banned)) if banned else ''
        out = os.path.join(work, f'end_try{k}.png')
        sh([PY, os.path.join(AI, 'zimage_inpaint.py'), raw, mask, out, '--seed', str(3 + 17 * k), '--denoise', str(a.paint_denoise),
            '--prompt', (a.prompt + ', ' if a.prompt else '') + keep + no])
        if not a.watch:
            shutil.copy(out, end); break
        v = json.loads(sh([sys.executable, os.path.join(AI, 'watcher.py'), 'check', shot, out, mask]).strip().splitlines()[-1])
        subprocess.run([sys.executable, os.path.join(AI, 'watcher.py'), 'stop'], capture_output=True)   # give the GPU back to Z-Image
        tries.append({'try': k + 1, 'new': v.get('new', []), 'file': out})
        print(f"WATCHER try {k + 1}: {'clean' if v.get('clean') else 'invented ' + ', '.join(v.get('new', []))}", flush=True)
        if v.get('clean'):
            break
        banned = sorted(set(banned) | set(v.get('new', [])))[:8]
    if tries:
        best = min(tries, key=lambda t: len(t['new'])); shutil.copy(best['file'], end)
        report['watcher'] = [{k: t[k] for k in ('try', 'new')} for t in tries]
    if a.remove:   # the watcher boxes what was invented; Z-Image paints just those boxes over as plain surface; checked again
        report['removed'] = remove_invented(shot, end, mask, work, a.remove, a.prompt)
    if a.add:      # things painted in on purpose, each in its own box, checked by the watcher
        report['added'] = add_objects(end, work, a.add, a.prompt)
    lap('paint last frame')
    step(4, n, f'Rendering {frames // every + 1} keyframes from both pictures')
    keys = os.path.join(tmp, 'keys')
    sh([PY, os.path.join(AI, 'camtrol_path.py'), 'keys', shot, end, keys, '--work', work, '--frames', str(frames), '--every', str(every)])
    step(5, n, 'Making the in-between frames (Open-Frame-gen Nano)')
    allf = os.path.join(tmp, 'frames')
    lap('keyframes')
    sh([PY, os.path.join(AI, 'frame_gen.py'), keys, allf, '--passes', str(passes)])
    lap('nano')
    step(6, n, 'Saving the clip')
    sh(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', os.path.join(allf, 'f%03d.png'),
        '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', a.out])
    if a.keep:   # experiments: keep the pictures to compare
        for f in ('shot.png', 'work/end_raw.png', 'work/end_mask.png', 'work/end.png'):
            if os.path.exists(os.path.join(tmp, f)):
                shutil.copy(os.path.join(tmp, f), a.out[:-4] + '.' + os.path.basename(f))
    shutil.rmtree(tmp, ignore_errors=True)
    done(ok=True, file=a.out, frames=frames, fps=fps, seconds=round(time.time() - t0), times=times, **report)


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest='cmd', required=True)
p = sub.add_parser('image'); p.add_argument('out'); p.add_argument('--prompt', required=True); p.add_argument('--seed', type=int, default=1)
p = sub.add_parser('pano'); p.add_argument('image'); p.add_argument('out'); p.add_argument('--room', default=''); p.add_argument('--hfov', type=float, default=70); p.add_argument('--prompt', default='')
p = sub.add_parser('move'); p.add_argument('view'); p.add_argument('out'); p.add_argument('--move', default='pan_left'); p.add_argument('--prompt', default='')
p.add_argument('--engine', default='fast', choices=['fast', 'wan']); p.add_argument('--scale', type=float, default=1.0); p.add_argument('--seconds', type=float, default=4.0)
p.add_argument('--passes', type=int, default=2, help='Nano passes: a keyframe every 2^passes frames')
p.add_argument('--dilate', type=int, default=9, help='margin around painted holes (px)'); p.add_argument('--paint-denoise', type=float, default=0.7, help='<1: paint over the rough fill')
p.add_argument('--strict', action=argparse.BooleanOptionalAction, default=True, help='paint plain continuation only (--no-strict = looser)'); p.add_argument('--watch', type=int, default=0, help='watcher tries (0 = off)')
p.add_argument('--remove', type=int, default=2, help='rounds of: watcher boxes invented objects, Z-Image paints them out (0 = off)')
p.add_argument('--add-shot', action='append', default=[], help='"what@x1,y1,x2,y2" drawn on the stage view: painted into the starting picture; repeatable')
p.add_argument('--add', action='append', default=[], help='"what@x1,y1,x2,y2": paint this in on purpose, inside that box of the last view (0..1); repeatable')
p.add_argument('--sharpen', type=float, default=0.25, help='Z-Image detail pass on the shot (0 = off)'); p.add_argument('--keep', action='store_true', help='keep shot/end pictures next to the clip')
p.add_argument('--target', default='', help='U,V: fly toward this spot of the framed view (0..1)'); p.add_argument('--path-file', default='', help='a flown camera path (JSON)')
a = ap.parse_args()
{'image': cmd_image, 'pano': cmd_pano, 'move': cmd_move}[a.cmd](a)
