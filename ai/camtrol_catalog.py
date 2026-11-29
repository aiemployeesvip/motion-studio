r"""Rebuild camtrol_moves.json: one entry per video on the CamTrol project page (lifedecoder.github.io/CamTrol).

  1. download the page's clips:  curl -sL https://lifedecoder.github.io/CamTrol/ | grep -o 'videos/[^"]*\.mp4' | sort -u
     -> save each as clips/<path with / replaced by __> (e.g. clips/basic__0.mp4). They're the CamTrol authors' videos:
     not in this repo, only measured.
  2. python camtrol_measure.py clips measured.json        (camera motion per clip: slide, zoom, roll over time)
  3. python camtrol_catalog.py measured.json camtrol_moves.json camtrol_moves.json
"""
import json, math, sys
M = json.load(open(sys.argv[1])); old = json.load(open(sys.argv[2]))
BASE = 'https://lifedecoder.github.io/CamTrol/videos/'
T = [round(i / 8, 4) for i in range(9)]


def fov(name):
    if name.startswith('multi-trajectory'): return 60, math.degrees(2 * math.atan(math.tan(math.radians(30)) * 576 / 1024))
    if name.startswith('cogvideox'): return 60, math.degrees(2 * math.atan(math.tan(math.radians(30)) * 480 / 720))
    return 60, 60


def curves(name, use=('yaw', 'pitch', 'roll', 'dolly'), dead=True):
    """use: which camera params the measured motion means. 'x'/'y' instead of 'yaw'/'pitch' for truck/pedestal."""
    e = M[name]; h, v = fov(name); th, tv = 2 * math.tan(math.radians(h / 2)), 2 * math.tan(math.radians(v / 2))
    tx, ty, roll, zoom = e['tx'], e['ty'], e['roll'], e['zoom']
    big = lambda a, lim: max(abs(x) for x in a) >= lim
    out = {}
    if 'yaw' in use and (not dead or big(tx, 0.06)): out['yaw'] = [max(-45, min(45, math.degrees(math.atan(x * th)))) for x in tx]
    if 'x' in use and (not dead or big(tx, 0.06)): out['x'] = [max(-0.35, min(0.35, -x * th)) for x in tx]
    if 'pitch' in use and (not dead or big(ty, 0.06)): out['pitch'] = [max(-35, min(35, math.degrees(math.atan(y * tv)))) for y in ty]
    if 'y' in use and (not dead or big(ty, 0.06)): out['y'] = [max(-0.35, min(0.35, y * tv)) for y in ty]
    if 'roll' in use and (not dead or big(roll, 4)): out['roll'] = [max(-50, min(50, r)) for r in roll]
    if 'dolly' in use and (not dead or big([math.log(z) for z in zoom], 0.06)): out['dolly'] = [max(-0.9, min(0.7, 1 - 1 / z)) for z in zoom]
    return {k: [round(x, 4) for x in a] for k, a in out.items()}


def orbit(name, sign, deg=30):
    p = curves(name, use=('dolly',))
    p['orbit'] = [round(sign * deg * t, 3) for t in T]
    return p


def words(p):
    """What a measured path does, in CamTrol's words."""
    f = lambda k: p.get(k, [0])[-1] if k in p else 0
    w = []
    if 'orbit' in p: w.append('rotate ' + ('anticlockwise' if f('orbit') > 0 else 'clockwise'))
    if abs(f('dolly')) > 0.05: w.append('zoom ' + ('in' if f('dolly') > 0 else 'out'))
    if abs(f('yaw')) > 2: w.append('pan ' + ('left' if f('yaw') > 0 else 'right'))
    if abs(f('x')) > 0.05: w.append('truck ' + ('right' if f('x') > 0 else 'left'))
    if abs(f('pitch')) > 2: w.append('tilt ' + ('up' if f('pitch') > 0 else 'down'))
    if abs(f('y')) > 0.05: w.append('pedestal ' + ('up' if f('y') > 0 else 'down'))
    if abs(f('roll')) > 3: w.append('roll ' + ('CW' if f('roll') < 0 else 'ACW'))
    return ' + '.join(w) or 'almost still'


def entry(clip, label, path, also=''):
    src = clip.replace('__', '/')
    return {'id': 'ct_' + clip[:-4].replace('__', '_').replace('-', '_'), 'label': label, 'path': {'t': T, **path},
            'preview': BASE + src if clip != 'method.mp4' else 'https://lifedecoder.github.io/CamTrol/videos/method.mp4',
            'also': (also + ' ' + words(path)).strip()}


G = []
# 1. the banner at the top of the page
G.append({'name': 'CamTrol showcase (top of the page)', 'moves': [
    entry(f'background__{i}.mp4', f'Showcase {i} · {words(curves(f"background__{i}.mp4"))}', curves(f'background__{i}.mp4')) for i in range(1, 19)]})
# 2. method diagram: the camera arcs around the subject
G.append({'name': 'Method', 'moves': [entry('method.mp4', 'Method · camera arcs around the subject', orbit('method.mp4', 1, 25), 'corgi arc orbit')]})
# 3. basic
basic = {0: ('Zoom Out', ('dolly',)), 2: ('Pan Left', ('yaw',)), 4: ('Tilt Up', ('pitch',)), 6: ('Truck Right', ('x',)), 8: ('Roll CW', ('roll',)),
         1: ('Zoom In', ('dolly',)), 3: ('Pan Right', ('yaw',)), 5: ('Tilt Down', ('pitch',)), 7: ('Pedestal Down', ('y',)), 9: ('Roll ACW', ('roll',))}
G.append({'name': 'Basic camera trajectories', 'moves': [entry(f'basic__{i}.mp4', f'{basic[i][0]}', curves(f'basic__{i}.mp4', basic[i][1], dead=False))
                                                     for i in (0, 2, 4, 6, 8, 1, 3, 5, 7, 9)]})
# 4. hybrid + complex
hy = []
for j in range(1, 6):
    hy.append(entry(f'hybrid__1_{j}.mp4', f'Hybrid: Zoom In first, then Pedestal Up · scene {j}', curves(f'hybrid__1_{j}.mp4', ('dolly', 'y'))))
for j in range(1, 6):   # zoom out + pedestal up + truck left + tilt down + pan right: the slides and turns cancel on screen, so build it
    z = M[f'hybrid__2_{j}.mp4']['zoom']; k = 0.6
    hy.append(entry(f'hybrid__2_{j}.mp4', f'Hybrid: Zoom Out + Pedestal Up + Truck Left + Tilt Down + Pan Right · scene {j}',
                    {'dolly': [round(max(-0.9, 1 - 1 / x), 4) for x in z], 'y': [round(0.25 * t, 4) for t in T], 'x': [round(-0.25 * t, 4) for t in T],
                     'pitch': [round(-10 * t, 3) for t in T], 'yaw': [round(-12 * t, 3) for t in T]}))
for r, nm in ((3, 'I'), (4, 'II'), (5, 'III')):
    for j in range(1, 5):
        c = f'hybrid__{r}_{j}.mp4'
        hy.append(entry(c, f'Complex Trajectory {nm} · scene {j} · {words(curves(c))}', curves(c)))
G.append({'name': 'Hybrid and complex trajectories', 'moves': hy})
# 5. 3D rotation
ro = []
for r, sign, nm in ((1, 1, 'Rotate Anticlockwise'), (2, -1, 'Rotate Clockwise')):
    for j in range(1, 11):
        ro.append(entry(f'rotate__{r}_{j}.mp4', f'{nm} · object {j}', orbit(f'rotate__{r}_{j}.mp4', sign)))
for j in range(1, 11):
    c = f'rotate__3_{j}.mp4'; sign = 1 if M[c]['tx'][-1] > 0 else -1
    ro.append(entry(c, f'OmniObject3D turntable · object {j} · {"anticlockwise" if sign > 0 else "clockwise"}', orbit(c, sign), 'omniobject3d object'))
G.append({'name': '3D rotation-like generation', 'moves': ro})
# 6. multi-trajectory
mt = {'out': ('Zoom Out', ('dolly',)), 'up': ('Tilt Up', ('pitch',)), 'left': ('Pan Left', ('yaw',)), 'in': ('Zoom In', ('dolly',)),
      'down': ('Tilt Down', ('pitch',)), 'right': ('Pan Right', ('yaw',))}
G.append({'name': 'Multi-trajectory (same scene)', 'moves': [entry(f'multi-trajectory__{k}__1.mp4', f'Multi-trajectory · {v[0]}', curves(f'multi-trajectory__{k}__1.mp4', v[1], dead=False))
                                                         for k, v in mt.items()]})
# 7. scales
sc = []
for s, nm in ((1, 'I'), (2, 'II'), (3, 'III')):
    for j in range(1, 6):
        c = f'scale__{j}_{s}.mp4'
        e3 = M[f'scale__{j}_3.mp4']   # the scene's own motion, read from its biggest version
        main = max((abs(e3['tx'][-1]) / 0.06, 'yaw'), (abs(e3['ty'][-1]) / 0.06, 'pitch'), (abs(e3['roll'][-1]) / 4, 'roll'),
                   (abs(math.log(e3['zoom'][-1])) / 0.06, 'dolly'))[1]
        p = curves(c, (main,), dead=False)
        sc.append(entry(c, f'Scale {nm} · scene {j} · {words(p)}', p))
G.append({'name': 'Motions at different scales', 'moves': sc})
# 8. prompt engineering vs CamTrol
prompts = ['"A dragon..."', '"People linger..."', '"A ceramic cat..."', '"Roses and birds..."', '"Volcano explodes..."']
said = ['+"camera zooms in"', '+"rotates clockwise"', '+"rotates anticlockwise"', '+"pans right"', '+"zooms in, pedestal up"']
cmp_ = []
for i in range(1, 6):
    for row, tag in ((1, 'prompt only'), (2, f'prompt {said[i - 1]}'), (3, '+CamTrol')):
        c = f'compare__{i}_{row}.mp4'
        if row == 3 and i in (2, 3):
            p = orbit(c, -1 if i == 2 else 1)
        elif row == 3 and i == 5:
            p = curves(c, ('dolly', 'y'))
        else:
            p = curves(c)
        cmp_.append(entry(c, f'vs prompt engineering · {prompts[i - 1]} · {tag} · {words(p)}', p))
G.append({'name': 'CamTrol vs prompt engineering', 'moves': cmp_})
# 9. CogVideoX
G.append({'name': 'CogVideoX + CamTrol', 'moves': [entry('cogvideox__1.mp4', 'CogVideoX + CamTrol · Zoom In', curves('cogvideox__1.mp4', ('dolly',), dead=False))]})

n = sum(len(g['moves']) for g in G)
# keep our simple named moves and combinations after the CamTrol videos
named = [m for g in old['groups'] for m in g['moves'] if 'segments' in m and 'path' not in m]
simple = [m for m in named if len(m['segments']) == 1 and len(m['segments'][0]) == 1]
extra = [m for m in named if m not in simple and m['id'] not in ('zoom_in_then_pedestal_up', 'camtrol_five_way')]
for m in extra:
    m['label'] = {'complex_1': 'Push in turning left, then slide right looking up', 'complex_2': 'Rising orbit (spiral)',
                  'complex_3': 'Slide, push in with a roll, then turn'}.get(m['id'], m['label'])
G.append({'name': 'Simple moves (any size)', 'moves': simple})
G.append({'name': 'More combinations', 'moves': extra + [{'id': 'zoom_in_then_pedestal_up', 'label': 'Zoom In, then Pedestal Up', 'segments': [['zoom_in'], ['pedestal_up']]},
                                                         {'id': 'camtrol_five_way', 'label': 'Zoom Out + Pedestal Up + Truck Left + Tilt Down + Pan Right', 'segments': [['zoom_out', 'pedestal_up', 'truck_left', 'tilt_down', 'pan_right']]}]})
cat = {'about': ('Every video on the CamTrol project page (lifedecoder.github.io/CamTrol, ' + str(n) + ' clips: the page has 119 video elements, '
                 'method.mp4 twice). Each "path" is the camera motion measured from that clip (optical flow: slide, zoom, roll over time, '
                 'mapped to pan/tilt or truck/pedestal by the page caption; turntables become an orbit), at Scale II. '
                 '"segments" moves are simple named moves: segments run one after another, the parts of a segment together.'),
       'scales': old['scales'], 'groups': G}
json.dump(cat, open(sys.argv[3], 'w'), indent=1)
print(n, 'CamTrol clips +', len(simple) + len(extra) + 2, 'simple/combination moves')
