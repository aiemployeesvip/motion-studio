"""Kimodo text-to-motion -> Motion Studio clip. Runs Kimodo's own generator, then converts its SOMA output.

  python kimodo_gen.py --prompt "A person waves." --duration 5 --seed 0 --name "wave" --out clip.motion.json
(run with Kimodo's own Python; TEXT_ENCODER_DEVICE=cpu keeps the 8B text encoder off the graphics card,
 so the motion model itself fits well under 3 GB of graphics memory)
"""
import argparse
import glob
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from soma_to_vrm import progress, write_motion  # noqa: E402


def joint_names(count):
    from kimodo.skeleton.definitions import SOMASkeleton30, SOMASkeleton77
    for cls in (SOMASkeleton77, SOMASkeleton30):
        names = [n for n, _ in cls.bone_order_names_with_parents]
        if len(names) == count:
            return names
    raise RuntimeError(f"unexpected joint count {count}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="Kimodo motion")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("KIMODO_MODEL", "Kimodo-SOMA-RP-v1"))
    a, _ = ap.parse_known_args()

    progress(5, "Loading Kimodo (first run downloads the model and text encoder)…")
    tmp = tempfile.mkdtemp(prefix="kimodo-")
    cmd = [sys.executable, "-m", "kimodo.scripts.generate", a.prompt, "--model", a.model,
           "--duration", str(a.duration), "--seed", str(a.seed), "--output", os.path.join(tmp, "motion")]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        line = line.rstrip()
        print(line, flush=True)
        low = line.lower()
        if "saving the npz" in low:
            progress(90, "Saving…")
        elif "%|" in line or "denois" in low or "sampling" in low:
            progress(60, "Generating motion…")
        elif "loading" in low or "download" in low:
            progress(20, line[:80])
    if p.wait() != 0:
        sys.exit(p.returncode)

    files = sorted(glob.glob(os.path.join(tmp, "**", "*.npz"), recursive=True))
    files = [f for f in files if "amass" not in os.path.basename(f)] or files
    if not files:
        raise SystemExit("Kimodo produced no output")
    d = np.load(files[0], allow_pickle=True)
    rots = d["global_rot_mats"]
    rots = rots[0] if rots.ndim == 5 else rots
    root = d["root_positions"]
    root = root[0] if root.ndim == 3 else root
    fps = float(d["fps"]) if "fps" in d.files else round(rots.shape[0] / a.duration)  # Kimodo sizes clips as duration * fps
    progress(95, "Converting to VRM…")
    write_motion(a.out, a.name, joint_names(rots.shape[1]), rots, root, fps)
    progress(100, "Done")


if __name__ == "__main__":
    main()
