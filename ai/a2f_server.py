"""Always-on Audio2Face-3D service (:8091). Loads the model once, runs it on the GPU when available.

  POST /face            body = WAV (any rate)             -> {"fps", "names", "weights": [[52]...]}
  POST /live?s=<id>     body = float32 mono 16 kHz PCM     -> {"names", "w": [52], "lag": seconds}
                        (append audio from a mic; returns the face for the newest frame it can see)
  GET  /health                                             -> {"ok", "provider"}
"""
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.optimize import lsq_linear
from scipy.signal import resample_poly

MODEL = os.environ.get("A2F_MODEL", os.path.expanduser("~/motion-ai/Audio2Face-3D-SDK/_data/audio2face-models/audio2face-3d-v2.3-mark"))
PORT = int(os.environ.get("PORT", "8091"))


class A2F:
    def __init__(self, m):
        info = json.load(open(os.path.join(m, "network_info.json")))
        cfg = json.load(open(os.path.join(m, "model_config.json")))["config"]
        bscfg = json.load(open(os.path.join(m, "bs_skin_config.json")))["blendshape_params"]
        a = info["audio_params"]
        self.win, self.ofs, self.sr = a["buffer_len"], a["buffer_ofs"], a["samplerate"]
        self.strength = float(cfg.get("input_strength", 1.0))
        self.skin = float(cfg.get("skin_strength", 1.0))
        try:
            ort.preload_dlls()  # CUDA / cuDNN from the pip packages
        except Exception:
            pass
        want = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(os.path.join(m, "network.onnx"), providers=want)
        self.provider = self.sess.get_providers()[0]
        db = np.load(os.path.join(m, "implicit_emo_db.npz"))
        names = [x.decode() for x in db["emo_spec_names"]]
        shot = cfg.get("source_shot", names[0])
        k = names.index(shot) if shot in names else 0
        implicit = db["emo_db"][db["emo_spec_start"][k] + min(int(cfg.get("source_frame", 0)), int(db["emo_spec_size"][k]) - 1)]
        self.emotion = np.concatenate([implicit, np.zeros(len(info["params"]["explicit_emotions"]), np.float32)]).astype(np.float32)
        md = np.load(os.path.join(m, "model_data.npz"))
        bs = np.load(os.path.join(m, "bs_skin.npz"))
        self.names = [x.decode() for x in bs["poseNames"]][1:]
        mask = bs["frontalMask"].astype(np.int64)
        nsk = info["params"]["num_shapes_skin"]
        self.nsk = nsk
        self.M = md["shapes_matrix_skin"][:, mask, :].reshape(nsk, -1)
        A = np.stack([bs[p][mask].reshape(-1) for p in self.names], axis=1)
        self.active = np.array(bscfg.get("bsSolveActivePoses", [1] * len(self.names)), bool)[: len(self.names)]
        Aa = A[:, self.active]
        G = Aa.T @ Aa
        G += float(bscfg.get("strengthL2regularization", 0.5)) * 1e-3 * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
        self.R = np.linalg.cholesky(G).T
        self.P = (self.M @ Aa)                 # coefficients -> blendshape space directly (272 x k): skips building the mesh
        self.smooth = float(bscfg.get("strengthTemporalSmoothing", 0.3))
        self.silent = self.net(np.zeros((1, 1, self.win), np.float32))[0]
        self.lock = threading.Lock()

    def net(self, windows):
        out = []
        for i in range(0, len(windows), 128):
            w = windows[i:i + 128]
            out.append(self.sess.run(None, {"input": w, "emotion": np.tile(self.emotion[None, None, :], (len(w), 1, 1))})[0][:, 0, : self.nsk])
        return np.concatenate(out)

    def solve(self, coeffs, prev=None):
        rhs = np.linalg.solve(self.R.T, (((coeffs - self.silent) * self.skin) @ self.P).T).T
        out = np.zeros((len(coeffs), len(self.names)), np.float32)
        for f in range(len(coeffs)):
            w = lsq_linear(self.R, rhs[f], bounds=(0.0, 1.0), method="bvls").x
            if prev is not None:
                w = (1 - self.smooth) * w + self.smooth * prev
            prev = w
            out[f, self.active] = w
        return out, prev

    def face(self, audio, fps=30.0):
        audio = audio * self.strength
        n = max(1, int(np.ceil(len(audio) / self.sr * fps)))
        padded = np.concatenate([np.zeros(self.ofs, np.float32), audio, np.zeros(self.win, np.float32)])
        windows = np.stack([padded[int(round(i / fps * self.sr)): int(round(i / fps * self.sr)) + self.win] for i in range(n)])[:, None, :]
        with self.lock:
            coeffs = self.net(windows.astype(np.float32))
        w, _ = self.solve(coeffs)
        return {"format": "arkit52/1", "fps": fps, "duration": n / fps, "names": self.names, "weights": np.round(w, 3).tolist()}


a2f = None
live = {}  # session -> {"buf": np.array, "prev": weights, "t": last use}


def read_wav(body):
    a, s = sf.read(io.BytesIO(body), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if s != a2f.sr:
        g = np.gcd(int(s), a2f.sr)
        a = resample_poly(a, a2f.sr // g, int(s) // g).astype(np.float32)
    return a


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.send_header("access-control-allow-origin", "*")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._send(200, {"ok": True, "provider": a2f.provider if a2f else None})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(n)
            if self.path.startswith("/face"):
                t = time.time()
                out = a2f.face(read_wav(body))
                print(f"[a2f] {len(out['weights'])} frames in {time.time() - t:.2f}s on {a2f.provider}", flush=True)
                return self._send(200, out)
            if self.path.startswith("/live"):
                sid = self.path.split("s=")[-1] if "s=" in self.path else "default"
                st = live.setdefault(sid, {"buf": np.zeros(a2f.win, np.float32), "prev": None, "t": 0})
                chunk = np.frombuffer(body, dtype="<f4")
                st["buf"] = np.concatenate([st["buf"], chunk])[-a2f.win:]
                st["t"] = time.time()
                with a2f.lock:
                    coeffs = a2f.net((st["buf"] * a2f.strength)[None, None, :])
                w, st["prev"] = a2f.solve(coeffs, st["prev"])
                return self._send(200, {"names": a2f.names, "w": np.round(w[0], 3).tolist(), "lag": a2f.ofs / a2f.sr})
            self._send(404, {"error": "not found"})
        except Exception as e:
            print("[a2f] error:", repr(e), file=sys.stderr, flush=True)
            self._send(500, {"error": str(e)})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    t = time.time()
    a2f = A2F(MODEL)
    print(f"a2f server on :{PORT} · {a2f.provider} · ready in {time.time() - t:.1f}s", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
