"""The watcher: a small vision model checks the painted last frame of a camera move for INVENTED things.

Z-Image only paints the parts of the last view the camera couldn't see (white in end_mask.png). The watcher looks at the
start picture and the painted last frame with those parts outlined in red, and lists anything inside the red outline
that is a new object (a lamp, a chair, a person...) instead of more of what was already there (wall, floor, shelves...).

  watcher.py check SHOT.png END.png MASK.png [REVIEW.png]  -> {"clean": bool, "new": [...], "boxes": [...], "seconds": s}
  watcher.py verify IMAGE "what" x1,y1,x2,y2      -> {"ok": bool, "found": [...]}  (an object added on purpose, inside its box?)
  watcher.py start | stop                         start / stop the model server (Qwen3-VL-4B-Instruct, :8087)

Model: Qwen/Qwen3-VL-4B-Instruct-GGUF (Apache 2.0), Q4_K_M + mmproj Q8_0, ~2.9 GB, in $WATCHER_DIR (default ~/models/watcher).
GPU when there's room for it (~3 GB), else the CPU. Answers in ~2 s on an RTX 4070 Laptop.
"""
import base64, io, json, os, re, shutil, subprocess, sys, time, urllib.request
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PORT = int(os.environ.get('WATCHER_PORT', '8087'))
URL = f'http://127.0.0.1:{PORT}'
DIR = os.path.expanduser(os.environ.get('WATCHER_DIR', '~/models/watcher'))
MODEL = os.environ.get('WATCHER_MODEL', 'Qwen3VL-4B-Instruct-Q4_K_M.gguf'); MMPROJ = os.environ.get('WATCHER_MMPROJ', 'mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf')
HF = 'https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/'
SURFACES = {'wall', 'walls', 'floor', 'ceiling', 'window', 'windows', 'sky', 'shadow', 'light', 'sunlight', 'reflection', 'trim',
            'baseboard', 'corner', 'shelf', 'shelves', 'cabinet', 'cabinets', 'counter', 'tile', 'tiles', 'curtain', 'ground',
            'grass', 'tree', 'trees', 'road', 'pavement', 'water', 'texture', 'pattern', 'edge', 'border', 'molding'}


def up():
    try:
        return json.load(urllib.request.urlopen(URL + '/health', timeout=2)).get('status') == 'ok'
    except Exception:
        return False


def server_bin():
    for p in (os.environ.get('LLAMA_SERVER', ''), os.path.expanduser('~/llama.cpp/build/bin/llama-server'), shutil.which('llama-server') or ''):
        if p and os.path.exists(p):
            return p
    raise SystemExit(json.dumps({'ok': False, 'error': 'llama-server not found (set LLAMA_SERVER)'}))


def free_vram_mb():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except Exception:
        return 0


def start():
    if up():
        return 'already up'
    os.makedirs(DIR, exist_ok=True)
    for f in (MODEL, MMPROJ):
        p = os.path.join(DIR, f)
        if not os.path.exists(p):
            urllib.request.urlretrieve(HF + f, p + '.part'); os.replace(p + '.part', p)
    ngl = '99' if free_vram_mb() > 3200 else '0'
    log = open(os.path.join(DIR, 'watcher.log'), 'a')
    subprocess.Popen([server_bin(), '-m', os.path.join(DIR, MODEL), '--mmproj', os.path.join(DIR, MMPROJ), '-ngl', ngl, '-c', '8192', '-np', '1',
                      '--host', '127.0.0.1', '--port', str(PORT)], stdout=log, stderr=log, start_new_session=True)
    for _ in range(120):
        if up():
            return 'up on the ' + ('GPU' if ngl != '0' else 'CPU')
        time.sleep(1)
    raise SystemExit(json.dumps({'ok': False, 'error': 'the watcher model didn\'t start (see ' + os.path.join(DIR, 'watcher.log') + ')'}))


def stop():
    try:
        out = subprocess.run(['ss', '-ltnp'], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if f':{PORT} ' in line:
                for pid in re.findall(r'pid=(\d+)', line):
                    os.kill(int(pid), 15)
    except Exception:
        pass


def b64(img, w=896):
    img = img.convert('RGB')
    if img.width > w:
        img = img.resize((w, round(img.height * w / img.width)), Image.LANCZOS)
    b = io.BytesIO(); img.save(b, 'JPEG', quality=88)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()


def ask(images, text, max_tokens=160):
    content = [{'type': 'image_url', 'image_url': {'url': b64(i)}} for i in images] + [{'type': 'text', 'text': text}]
    body = {'messages': [{'role': 'user', 'content': content}], 'max_tokens': max_tokens, 'temperature': 0, 'repeat_penalty': 1.3}
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL + '/v1/chat/completions', json.dumps(body).encode(),
                                                                {'Content-Type': 'application/json'}), timeout=180))
    return r['choices'][0]['message']['content'] or ''


def words(s):
    return [w.strip(' .').lower() for w in re.split(r'[,\n]| and ', s) if w.strip(' .') and len(w.strip(' .')) < 40]


def outlined(end, mask):
    """The painted last frame with the painted parts outlined in red (so the model knows where to look)."""
    m = mask.convert('L').resize(end.size)
    edge = m.filter(ImageFilter.FIND_EDGES).point(lambda v: 255 if v > 40 else 0).filter(ImageFilter.MaxFilter(5))
    out = end.convert('RGB').copy(); out.paste((255, 0, 0), mask=edge)
    return out


FIND = ('Find every separate object in this picture and give each one its own box. Name each with its most specific '
        'everyday name. Answer only JSON: [{"label": "...", "bbox_2d": [x1, y1, x2, y2]}] with coordinates 0-1000.')


def detect(img):
    """[(label, (x1, y1, x2, y2) in 0..1)] - Qwen-VL's grounding: boxes are what it is good at."""
    ans = ask([img], FIND, 900)
    out = []
    for m in re.finditer(r'"label"\s*:\s*"([^"]+)"[^\[]*?"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)', ans):
        x1, y1, x2, y2 = (min(1.0, max(0.0, float(v) / 1000)) for v in m.groups()[1:])
        if x2 > x1 and y2 > y1:
            out.append((m.group(1).strip().lower(), (x1, y1, x2, y2)))
    return out


def head(w):
    """The main noun: 'hanging lamp' -> lamp, 'loaf of bread' -> loaf, 'bread loaves' -> loaf."""
    w = w.lower().split(' of ')[0].strip().split()
    n = w[-1] if w else ''
    n = {'loaves': 'loaf', 'shelves': 'shelf', 'leaves': 'leaf', 'knives': 'knife'}.get(n, n)
    return re.sub(r'(?<=[^s])s$', '', n)


def same(a, b):
    """Same kind of thing when the main nouns match: 'hanging lamp' ~ 'lamp'; 'light bulb' is not 'light fixture'."""
    return head(a) == head(b)


def check(shot, end, mask):
    """Objects that sit mostly inside the painted parts and aren't in the start picture = invented."""
    t0 = time.time()
    shot, end, mask = Image.open(shot).convert('RGB'), Image.open(end).convert('RGB'), Image.open(mask)
    m = np.asarray(mask.convert('L').resize(end.size)) > 127
    if m.mean() < 0.01:
        return {'clean': True, 'new': [], 'seconds': 0, 'note': 'nothing was painted'}
    before = [l for l, _ in detect(shot)] + words(ask([shot], 'List every object in this picture, comma separated, each only once.', 120))
    H, W = m.shape
    new, boxes = [], []
    for label, (x1, y1, x2, y2) in detect(end):
        if label in SURFACES or head(label) in SURFACES:
            continue
        X1, Y1, X2, Y2 = int(x1 * W), int(y1 * H), max(int(x2 * W), int(x1 * W) + 1), max(int(y2 * H), int(y1 * H) + 1)
        area = (X2 - X1) * (Y2 - Y1) / (W * H)
        inside = float(m[Y1:Y2, X1:X2].mean())
        if area < 0.004 or inside < 0.6:            # tiny, or mostly real (not painted) pixels
            continue
        if any(same(label, b) for b in before):
            continue
        new.append(label); boxes.append([round(v, 3) for v in (x1, y1, x2, y2)])
    return {'clean': not new, 'new': sorted(set(new)), 'boxes': boxes, 'before': sorted(set(before))[:40], 'seconds': round(time.time() - t0, 1)}


def locate(img, label):
    """Boxes (0..1) where the model finds this kind of object."""
    ans = ask([img if isinstance(img, Image.Image) else Image.open(img).convert('RGB')],
              f'Find every {label} in this picture. Answer only JSON: [{{"label": "{label}", "bbox_2d": [x1, y1, x2, y2]}}] '
              'with coordinates 0-1000, or [] if there is none.', 300)
    out = []
    for m in re.finditer(r'"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)', ans):
        x1, y1, x2, y2 = (min(1.0, max(0.0, float(v) / 1000)) for v in m.groups())
        if x2 > x1 and y2 > y1:
            out.append((x1, y1, x2, y2))
    return out


def inside(found, box):
    """Is a found box where it was asked for? (its centre inside the asked box, and they overlap by a third)"""
    fx1, fy1, fx2, fy2 = found; x1, y1, x2, y2 = box
    cx, cy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
    ix = max(0, min(fx2, x2) - max(fx1, x1)) * max(0, min(fy2, y2) - max(fy1, y1))
    small = min((fx2 - fx1) * (fy2 - fy1), (x2 - x1) * (y2 - y1)) or 1
    return x1 <= cx <= x2 and y1 <= cy <= y2 and ix / small >= 0.33


def verify_add(img, label, box):
    """Did the object we painted on purpose come out, where we asked? -> {ok, found}"""
    found = locate(img, label)
    return {'ok': any(inside(f, box) for f in found), 'found': [[round(v, 3) for v in f] for f in found]}


def review(end, mask, boxes, path):
    """The last frame with the painted parts outlined in red and invented objects boxed in yellow."""
    img = outlined(Image.open(end), Image.open(mask)); d = ImageDraw.Draw(img); W, H = img.size
    for x1, y1, x2, y2 in boxes:
        d.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=(255, 220, 0), width=5)
    img.save(path)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'start':
        print(json.dumps({'ok': True, 'watcher': start()}))
    elif cmd == 'stop':
        stop(); print(json.dumps({'ok': True}))
    elif cmd == 'verify':      # watcher.py verify IMAGE "potted plant" x1,y1,x2,y2   (0..1)
        start()
        print(json.dumps(verify_add(sys.argv[2], sys.argv[3], tuple(float(v) for v in sys.argv[4].split(',')))))
    elif cmd == 'check':
        start()
        r = check(*sys.argv[2:5])
        if len(sys.argv) > 5:
            review(sys.argv[3], sys.argv[4], r.get('boxes', []), sys.argv[5])
        print(json.dumps(r))
    else:
        print(__doc__)
