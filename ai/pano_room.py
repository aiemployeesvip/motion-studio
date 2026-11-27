"""Room box for a 360° panorama from its fused depth (pano_depth.py output): distances to the four walls, the floor and
the ceiling, measured around the horizon / straight up / straight down. Motion Studio projects the panorama onto this box.

usage: pano_room.py DEPTH_PREFIX OUT.json
"""
import json, math, sys
import numpy as np

pre, out = sys.argv[1:3]
m = json.load(open(pre + '.json'))
H, W = m['h'], m['w']
d = np.fromfile(pre + '.f32', dtype='<f4').reshape(H, W)
lon = (np.arange(W) + 0.5) / W * 2 * math.pi - math.pi
lat = math.pi / 2 - (np.arange(H) + 0.5) / H * math.pi
LON, LAT = np.meshgrid(lon, lat)
x = np.cos(LAT) * np.sin(LON) * d; y = np.sin(LAT) * d; z = -np.cos(LAT) * np.cos(LON) * d
band = np.abs(LAT) < math.radians(12)


def wall(sel, comp):
    v = np.abs(comp[band & sel])
    return float(np.percentile(v, 60)) if v.size else 3.0      # walls (not the furniture in front of them)


room = {
    'front': wall(np.abs(LON) < math.radians(25), z),               # -z
    'back': wall(np.abs(np.abs(LON) - math.pi) < math.radians(25), z),
    'right': wall(np.abs(LON - math.pi / 2) < math.radians(25), x),
    'left': wall(np.abs(LON + math.pi / 2) < math.radians(25), x),
    'floor': float(m['camHeight']),
    'ceiling': float(np.percentile(y[LAT > math.radians(60)], 50)) if (LAT > math.radians(60)).any() else 2.5,
}
room = {k: round(max(0.5, v), 3) for k, v in room.items()}
json.dump(room, open(out, 'w'))
print(json.dumps(room))
