"""Measure the camera motion in each CamTrol preview clip: per frame, track corners (LK) and fit a similarity
(translation, zoom, roll) with RANSAC, accumulate over the clip. Output: clip -> curves sampled at 9 points."""
import glob, json, math, os, sys
import cv2, numpy as np

def measure(path):
    cap = cv2.VideoCapture(path); frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]; k = 384 / w
        frames.append(cv2.cvtColor(cv2.resize(f, (384, round(h * k))), cv2.COLOR_BGR2GRAY))
    H, W = frames[0].shape
    tx = ty = rot = 0.0; ls = 0.0
    curve = [(0.0, 0.0, 0.0, 0.0)]
    for a, b in zip(frames, frames[1:]):
        p0 = cv2.goodFeaturesToTrack(a, 600, 0.01, 6)
        M = None
        if p0 is not None and len(p0) > 12:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
            g = st.reshape(-1) == 1
            if g.sum() > 12:
                M, inl = cv2.estimateAffinePartial2D(p0[g], p1[g], method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if M is None:
            curve.append(curve[-1]); continue
        s = math.hypot(M[0, 0], M[1, 0]); r = math.atan2(M[1, 0], M[0, 0])
        # translation of the image centre (so a zoom about the centre isn't read as a slide)
        c = np.array([W / 2, H / 2]); moved = M[:, :2] @ c + M[:, 2]
        d = moved - c
        tx += d[0] / W; ty += d[1] / H; rot += r; ls += math.log(s)
        curve.append((tx, ty, rot, ls))
    return np.array(curve), len(frames)

out = {}
for p in sorted(glob.glob(os.path.join(sys.argv[1], '*.mp4'))):
    c, n = measure(p)
    idx = np.linspace(0, len(c) - 1, 9)
    samp = np.array([np.interp(idx, np.arange(len(c)), c[:, k]) for k in range(4)]).T
    out[os.path.basename(p)] = {'frames': n, 'tx': samp[:, 0].round(4).tolist(), 'ty': samp[:, 1].round(4).tolist(),
                                'roll': np.degrees(samp[:, 2]).round(2).tolist(), 'zoom': np.exp(samp[:, 3]).round(4).tolist()}
    e = out[os.path.basename(p)]
    print(f"{os.path.basename(p):34s} tx {e['tx'][-1]:+.3f} ty {e['ty'][-1]:+.3f} roll {e['roll'][-1]:+6.1f} zoom {e['zoom'][-1]:.3f}")
json.dump(out, open(sys.argv[2], 'w'), indent=0)
