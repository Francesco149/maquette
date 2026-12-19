# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "scipy"]
# ///
"""Reference pictures for a character with no oracle: one drawing becomes the look of an UNLIT 3D model (no ink outline,
no painted light), so the gates compare like with like. Higgsfield (under a credit or two a picture), logged in OUT/runs.jsonl.
  draw_refs.py sheet SRC OUT --note "the design in words" [--n 3]    front, left side, back, right side in one row
  draw_refs.py extra SHEET SRC OUT --note ...                        three-quarter, 65 degrees, bald head: to look at, not measured
  draw_refs.py cut PICTURE OUT name [name ...]                       figures left to right become OUT/name.png with alpha"""
import argparse, io, json, os, re, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy import ndimage as nd
H = os.path.dirname(os.path.realpath(__file__)); HF = H + '/../../bloom/tools/gen3d/hfrun.py'
ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('a', nargs='+'); ap.add_argument('--note', default=''); ap.add_argument('--n', type=int, default=3); ap.add_argument('--only', default='q,a65,bald'); ap.add_argument('--model', default='nano_banana_3'); a = ap.parse_args()
LOOK = ('Style: the viewport of a finished hand-made anime game character model shown with UNLIT flat textures: clean flat colour areas, crisp edges, thin slightly darker lines only where cloth '
        'pieces or hair strands meet. NO black ink outline round the figure, NO drop shadows, NO glossy highlights on the hair, NO painted light. Transparent background, no floor, no shadow, no text.')
def call(refs, prompt, aspect, out, tag):
    cmd = ['uv', 'run', '-q', '--script', HF, '--', 'generate', 'create', a.model, '--prompt', prompt, '--aspect_ratio', aspect, '--resolution', '4k', '--background', 'transparent', '--thinking_level', 'high']
    for p in refs: cmd += ['--image', p]
    r = subprocess.run(cmd + ['--wait', '--wait-timeout', '12m', '--json'], capture_output=True, text=True); u = re.findall(r'"result_url": ?"([^"]+)"', r.stdout)
    if not u: return print(tag, 'no picture:', (r.stdout + r.stderr)[-400:])
    Image.open(io.BytesIO(urllib.request.urlopen(urllib.request.Request(u[0], headers={'User-Agent': 'curl/8'}), timeout=120).read())).save(f'{out}/{tag}.png')
    open(out + '/runs.jsonl', 'a').write(json.dumps(dict(t=time.strftime('%F %T'), tag=tag, model=a.model, id=re.findall(r'"id": ?"([^"]+)"', r.stdout)[:1], prompt=prompt)) + '\n'); print(tag, 'ok')
SAME = f'The same character as in the picture: same face, proportions (about 2.5 heads tall chibi), hair and clothes. Hands empty. {a.note} '
if a.cmd == 'sheet':
    src, out = a.a; os.makedirs(out, exist_ok=True)
    P = SAME + ('Draw a modelling turnaround: four full-body views in ONE row, same size, same ground line, same head height, wide empty gaps between them. Left to right: (1) exact FRONT; (2) exact 90 degree side '
        'profile, nose to the LEFT edge of the picture; (3) exact BACK; (4) exact 90 degree side profile, nose to the RIGHT edge. Orthographic camera at chest height, no perspective, level. The same stiff A-pose in every view: both arms held '
        'straight, 40 degrees away from the body, so there is clear background between each arm and the body in the front and back views; fingers slightly apart, thumb forward; legs straight, feet a little apart. In the side views '
        'the near arm hangs in front of the body. Every length, hem and knot is at the same height in all four views. ') + LOOK
    with ThreadPoolExecutor(4) as ex: list(ex.map(lambda i: call([src], P, '21:9', out, f'sheet{i}'), range(a.n)))
elif a.cmd == 'extra':
    sh, src, out = a.a; R = 'Picture 1 is the approved turnaround of this character, picture 2 the original drawing. '
    Q = {'q': ('One full-body view of the model turned 40 degrees, so that her LEFT side comes towards us and her nose points towards the lower left of the picture. Same A-pose, same proportions, orthographic, level camera. ', '3:4'),
         'a65': ('Two full-body views side by side with a wide gap, same size and ground line, orthographic, level camera, same A-pose: (1) the model turned 65 degrees, almost a side view, nose to the left, the far eye only just visible; (2) the model seen from behind at three-quarter (145 degrees), her back towards us. ', '4:3'),
         'bald': ('Only the HEAD of this character as a modelling reference for the face under the hair: completely bald, no hair, smooth skull, ears visible, same eyes, brows, mouth and expression, neck cut off cleanly. Two views side by side, same size, same height: (1) exact front; (2) exact 90 degree side profile, nose to the LEFT edge. ', '16:9')}
    with ThreadPoolExecutor(3) as ex: list(ex.map(lambda k: call([sh, src], R + SAME + Q[k][0] + LOOK, Q[k][1], out, k), a.only.split(',')))
elif a.cmd == 'cut':
    p, out, *names = a.a; I = np.array(Image.open(p).convert('RGBA')); col, al = I[..., :3], I[..., 3] / 255; m = nd.binary_opening(al > .5, iterations=2); l, n = nd.label(nd.binary_dilation(m, iterations=6))
    size = nd.sum(m, l, range(1, n + 1)); keep = sorted(np.argsort(size)[::-1][:len(names)] + 1, key=lambda k: np.where((l == k).any(0))[0][0]); assert len(keep) == len(names), f'{len(keep)} figures found'
    for k, nm in zip(keep, names):
        A = np.where(l == k, al, 0); y, x = np.where(A > .5); s = (slice(max(y.min() - 8, 0), y.max() + 9), slice(max(x.min() - 8, 0), x.max() + 9)); Image.fromarray(np.dstack([col, (A * 255).astype('uint8')])[s]).save(f'{out}/{nm}.png'); print(nm, np.ptp(x), np.ptp(y))
