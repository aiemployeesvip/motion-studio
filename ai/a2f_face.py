"""Audio2Face-3D (v2.3 regression, ONNX) -> ARKit-52 face weights per frame, in plain Python.

  python a2f_face.py speech.wav out.json [--fps 30] [--model ~/motion-ai/Audio2Face-3D-SDK/_data/audio2face-models/audio2face-3d-v2.3-mark]

Pipeline (mirrors NVIDIA's SDK regression executor + blendshape solve):
  1. 16 kHz audio, a 0.52 s window centred on each frame, x input strength
  2. network.onnx (+ neutral implicit emotion) -> 272 skin PCA coefficients per frame
  3. face geometry = mean + coefficients x shapes (only the front-of-face vertices)
  4. least-squares fit onto the 52 ARKit blendshapes (bounded 0..1, light smoothing)
Runs on CPU in a second or two per sentence; uses no graphics memory.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.optimize import lsq_linear
from scipy.signal import resample_poly

DEFAULT_MODEL = os.path.expanduser("~/motion-ai/Audio2Face-3D-SDK/_data/audio2face-models/audio2face-3d-v2.3-mark")


def load_audio(path, sr=16000):
    a, s = sf.read(path, dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if s != sr:
        g = np.gcd(int(s), sr)
        a = resample_poly(a, sr // g, int(s) // g).astype(np.float32)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    t0 = time.time()
    m = a.model
    info = json.load(open(os.path.join(m, "network_info.json")))
    cfg = json.load(open(os.path.join(m, "model_config.json")))["config"]
    bscfg = json.load(open(os.path.join(m, "bs_skin_config.json")))["blendshape_params"]
    ap_ = info["audio_params"]
    win, ofs, sr = ap_["buffer_len"], ap_["buffer_ofs"], ap_["samplerate"]

    audio = load_audio(a.wav, sr) * float(cfg.get("input_strength", 1.0))
    n = max(1, int(np.ceil(len(audio) / sr * a.fps)))
    padded = np.concatenate([np.zeros(ofs, np.float32), audio, np.zeros(win, np.float32)])
    windows = np.stack([padded[int(round(i / a.fps * sr)): int(round(i / a.fps * sr)) + win] for i in range(n)])[:, None, :]

    # neutral implicit emotion: the model's source shot/frame from its config
    db = np.load(os.path.join(m, "implicit_emo_db.npz"))
    names = [x.decode() for x in db["emo_spec_names"]]
    shot = cfg.get("source_shot", names[0])
    k = names.index(shot) if shot in names else 0
    implicit = db["emo_db"][db["emo_spec_start"][k] + min(int(cfg.get("source_frame", 0)), int(db["emo_spec_size"][k]) - 1)]
    explicit = np.zeros(len(info["params"]["explicit_emotions"]), np.float32)
    emotion = np.tile(np.concatenate([implicit, explicit])[None, None, :], (n, 1, 1)).astype(np.float32)

    sess = ort.InferenceSession(os.path.join(m, "network.onnx"), providers=["CPUExecutionProvider"])
    out = []
    for i in range(0, n, 64):
        out.append(sess.run(None, {"input": windows[i:i + 64].astype(np.float32), "emotion": emotion[i:i + 64]})[0][:, 0, :])
    res = np.concatenate(out)
    coeffs = res[:, : info["params"]["num_shapes_skin"]]
    # the model's own face during silence = its neutral (removes any constant offset vs the blendshape rig)
    silent = sess.run(None, {"input": np.zeros((1, 1, win), np.float32), "emotion": emotion[:1]})[0][:, 0, : coeffs.shape[1]]

    # geometry on the front of the face only (what the blendshape solve looks at)
    md = np.load(os.path.join(m, "model_data.npz"))
    bs = np.load(os.path.join(m, "bs_skin.npz"))
    pose_names = [x.decode() for x in bs["poseNames"]][1:]  # drop 'neutral'
    mask = bs["frontalMask"].astype(np.int64)
    neutral = bs["neutral"][mask]
    M = md["shapes_matrix_skin"][:, mask, :].reshape(len(coeffs[0]), -1)        # [272, V*3]
    delta = ((coeffs - silent) @ M) * float(cfg.get("skin_strength", 1.0))       # [T, V*3] motion away from the silent face
    A = np.stack([bs[p][mask].reshape(-1) for p in pose_names], axis=1)  # blendshapes are stored as offsets from neutral: [V*3, 52]

    active = np.array(bscfg.get("bsSolveActivePoses", [1] * len(pose_names)), bool)[: len(pose_names)]
    l2 = float(bscfg.get("strengthL2regularization", 0.5)) * 1e-3
    smooth = float(bscfg.get("strengthTemporalSmoothing", 0.3))
    Aa = A[:, active]
    # bounded ridge least squares, reduced to a small k x k system via Cholesky (same answer, ~1000x less work)
    G = Aa.T @ Aa
    G += l2 * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
    R = np.linalg.cholesky(G).T                     # G = R^T R
    rhs = np.linalg.solve(R.T, (delta @ Aa).T).T     # per frame: R^-T A^T d
    weights = np.zeros((n, len(pose_names)), np.float32)
    prev = None
    for f in range(n):
        w = lsq_linear(R, rhs[f], bounds=(0.0, 1.0), method="bvls").x
        if prev is not None:
            w = (1 - smooth) * w + smooth * prev
        prev = w
        weights[f, active] = w
    json.dump({"format": "arkit52/1", "fps": a.fps, "duration": n / a.fps, "names": pose_names,
               "weights": [[round(float(v), 3) for v in row] for row in weights]}, open(a.out, "w"))
    print(f"a2f: {n} frames in {time.time() - t0:.1f}s · jawOpen max {weights[:, pose_names.index('jawOpen')].max():.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
