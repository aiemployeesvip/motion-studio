"""Drive Mickmumpitz's SplatKit World app (with the Motion Studio low-VRAM patch) through a whole world:
upload a 2:1 panorama, let it build geometry, approve its suggested camera paths, then fly-throughs, SphereSfM and
Spirula training. Prints each stage as it finishes.

usage: world_run.py PANO.png --prompt "..." [--quality preview|full]
"""
import argparse, base64, json, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('pano'); ap.add_argument('--prompt', default='')
ap.add_argument('--quality', default='preview', choices=['preview', 'full'])
ap.add_argument('--url', default='http://127.0.0.1:8188/splatkit/world')
ap.add_argument('--resume', default='', help='job id to resume instead of starting a new one')
a = ap.parse_args()


import re
# the app's write requests need the token its own page carries (local security check against other websites)
_page = urllib.request.urlopen(a.url + '/', timeout=30).read().decode()
TOKEN = re.search(r'const TOKEN = "([^"]+)"', _page).group(1)


def call(path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    hdr = {'X-SplatKit-Token': TOKEN}
    if data: hdr['Content-Type'] = 'application/json'
    r = urllib.request.Request(a.url + path, data=data, headers=hdr)
    with urllib.request.urlopen(r, timeout=timeout) as f: return json.loads(f.read())


if a.resume:
    jid = a.resume; call(f'/api/jobs/{jid}/resume', {}); print('resumed job', jid, flush=True)
else:
    img = 'data:image/png;base64,' + base64.b64encode(open(a.pano, 'rb').read()).decode()
    job = call('/api/jobs', {'mode': 'pano', 'image': img, 'filename': 'pano.png', 'prompt': a.prompt, 'quality': a.quality, 'title': 'Pastel bedroom (low VRAM)'})
    jid = job['id']; print('job', jid, flush=True)
t0 = time.time(); seen = {}; approved = bool(a.resume)
while True:
    time.sleep(10)
    j = call(f'/api/jobs/{jid}')
    for s, st in (j.get('stages') or {}).items():
        k = (st.get('status'), st.get('detail'))
        if seen.get(s) != k:
            seen[s] = k
            print(f'[{(time.time() - t0) / 60:5.1f} min] {s}: {st.get("status")} {st.get("detail") or ""}', flush=True)
    stg = j.get('stages') or {}
    if not approved and stg.get('geometry', {}).get('status') == 'done' and stg.get('paths', {}).get('status') != 'done':
        p = call(f'/api/jobs/{jid}/paths')
        on = [i + 1 for i, x in enumerate(p.get('paths', [])) if x.get('enabled')]
        print(f'           approving his suggested camera paths: cameras {on}', flush=True)
        call(f'/api/jobs/{jid}/approve', {})
        approved = True
    if j.get('status') in ('done', 'error', 'cancelled'):
        print('FINISHED:', j.get('status'), j.get('error') or '', f'in {(time.time() - t0) / 60:.1f} min', flush=True)
        print(json.dumps({k: v for k, v in j.items() if k in ('id', 'files', 'world', 'splat')})[:800])
        break
