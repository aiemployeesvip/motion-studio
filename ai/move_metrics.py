"""Score a finished camera move: smoothness (flicker), the painted share of the last view, and invented objects.
usage: move_metrics.py CLIP.mp4 [--watch]   (expects CLIP.shot.png / .end.png / .end_mask.png next to it: create_background.py --keep)
flicker = mean |f[t+1] - 2 f[t] + f[t-1]| over the clip (0-255 grey levels; smooth motion is low, popping is high);
spike = the worst single frame of it (one bad jump between keyframes shows up here)."""
import json, os, subprocess, sys
import cv2, numpy as np
clip = sys.argv[1]; base = clip[:-4]
cap = cv2.VideoCapture(clip); F = []
while True:
    ok, f = cap.read()
    if not ok: break
    F.append(cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.float32))
d2 = [float(np.abs(F[i + 1] - 2 * F[i] + F[i - 1]).mean()) for i in range(1, len(F) - 1)]
out = {'frames': len(F), 'flicker': round(float(np.mean(d2)), 2), 'spike': round(float(np.max(d2)), 2)}
if os.path.exists(base + '.end_mask.png'):
    out['painted'] = round(float((cv2.imread(base + '.end_mask.png', 0) > 127).mean()), 3)
if '--watch' in sys.argv and os.path.exists(base + '.end.png'):
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'watcher.py'), 'check',
                        base + '.shot.png', base + '.end.png', base + '.end_mask.png'], capture_output=True, text=True)
    try:
        w = json.loads(r.stdout.strip().splitlines()[-1]); out['invented'] = w.get('new', [])
    except Exception:
        out['invented'] = None
print(json.dumps(out))
