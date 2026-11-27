"""SOMA skeleton motion (Kimodo / ARDY / MotionBricks output) -> Motion Studio clip (.motion.json).

Writes each VRM bone's WORLD rotation relative to the T-pose ("space": "world"); the studio turns
those into local rotations along each character's own skeleton, so it plays on any VRM.
Only numpy is needed (each generator's environment already has it).
"""
import json
import sys
import numpy as np

# SOMA joint -> VRM humanoid bone. Note SOMA calls the thigh "Leg" and the shin "Shin";
# fingers have 4 segments (1 = metacarpal, 2..4 = the three VRM finger bones).
SOMA_TO_VRM = {
    "Hips": "hips", "Spine1": "spine", "Spine2": "chest", "Chest": "upperChest",
    "Neck1": "neck", "Head": "head",
    "LeftLeg": "leftUpperLeg", "LeftShin": "leftLowerLeg", "LeftFoot": "leftFoot", "LeftToeBase": "leftToes",
    "RightLeg": "rightUpperLeg", "RightShin": "rightLowerLeg", "RightFoot": "rightFoot", "RightToeBase": "rightToes",
}
for side in ("Left", "Right"):
    s = side.lower()
    SOMA_TO_VRM.update({
        f"{side}Shoulder": f"{s}Shoulder", f"{side}Arm": f"{s}UpperArm",
        f"{side}ForeArm": f"{s}LowerArm", f"{side}Hand": f"{s}Hand",
        f"{side}HandThumb1": f"{s}ThumbMetacarpal", f"{side}HandThumb2": f"{s}ThumbProximal", f"{side}HandThumb3": f"{s}ThumbDistal",
    })
    for soma, vrm in (("Index", "Index"), ("Middle", "Middle"), ("Ring", "Ring"), ("Pinky", "Little")):
        SOMA_TO_VRM.update({
            f"{side}Hand{soma}2": f"{s}{vrm}Proximal",
            f"{side}Hand{soma}3": f"{s}{vrm}Intermediate",
            f"{side}Hand{soma}4": f"{s}{vrm}Distal",
        })


def mats_to_quats(m):
    """[..., 3, 3] rotation matrices -> [..., 4] quaternions (x, y, z, w)."""
    m = np.asarray(m, dtype=np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    q = np.empty((len(m), 4))
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    for i, (r, tr) in enumerate(zip(m, t)):
        if tr > 0:
            s = np.sqrt(tr + 1.0) * 2
            q[i] = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q[i] = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q[i] = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q[i] = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    # keep neighbouring frames on the same hemisphere (no flips when interpolating)
    q = q.reshape(*shape, 4)
    if q.ndim == 3:
        for j in range(q.shape[1]):
            for f in range(1, q.shape[0]):
                if np.dot(q[f, j], q[f - 1, j]) < 0:
                    q[f, j] = -q[f, j]
    return q


def write_motion(path, name, joint_names, global_rot_mats, root_positions, fps, y_up=True):
    """global_rot_mats: [T, J, 3, 3] world rotations relative to the T-pose; root_positions: [T, 3] metres."""
    g = np.asarray(global_rot_mats)
    T = g.shape[0]
    if not y_up:  # Z-up source -> Y-up (rotate -90 deg about X)
        c = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
        g = c @ g @ c.T
        root_positions = np.asarray(root_positions) @ c.T
    quats = mats_to_quats(g)
    times = [round(i / fps, 4) for i in range(T)]
    bones = {}
    for j, jn in enumerate(joint_names):
        vrm = SOMA_TO_VRM.get(jn)
        if vrm:
            bones[vrm] = {"times": times, "quats": [round(float(v), 5) for v in quats[:, j].reshape(-1)]}
    out = {
        "format": "motion-studio/1", "name": name, "fps": fps, "duration": (T - 1) / fps,
        "space": "world", "bones": bones,
    }
    if root_positions is not None:
        out["hipsPosition"] = {"times": times, "values": [round(float(v), 4) for v in np.asarray(root_positions).reshape(-1)]}
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def progress(pct, msg):
    print("@@P " + json.dumps({"pct": pct, "msg": msg}), flush=True)


if __name__ == "__main__":
    print("mapping covers", len(SOMA_TO_VRM), "SOMA joints", file=sys.stderr)
