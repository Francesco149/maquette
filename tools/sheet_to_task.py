# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "scipy"]
# ///
"""Generated pictures become a task (no oracle). Cut-outs with alpha: front, side (her left: facing the picture's left
edge), back; --look adds pictures the agent only looks at (more angles, a bald head, the original).
  sheet_to_task.py OUT --front F --side S --back B --eye Z [--look NAME=FILE ...] [--folds JSON] [--parts NAME ...] [--kind chibi|full]
--eye: the eye line's height, 0 feet .. 1 top of the hair (read it off the front picture).
The views are brought to one scale and checked against each other BEFORE any modelling: a model cannot match pictures
that disagree. Exit 2 = regenerate the named view."""
import argparse, json, os, shutil, sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
ap = argparse.ArgumentParser(); ap.add_argument('out'); [ap.add_argument('--' + k) for k in ('front', 'side', 'back')]; ap.add_argument('--look', nargs='*', default=[], metavar='NAME=FILE'); ap.add_argument('--folds', type=json.loads, default={}, help='{"hakama": 12}: parts whose folds must be geometry'); ap.add_argument('--parts', nargs='*', default=[]); ap.add_argument('--contour', type=float, default=.0024, help='width of the drawn outer line, cut away: it is not a part'); ap.add_argument('--brief', default='', help='what the pictures cannot say'); ap.add_argument('--eye', type=float, required=True); ap.add_argument('--kind', default='chibi'); ap.add_argument('--asym', action='store_true', help='the design itself is lopsided'); a = ap.parse_args()
N, FR = 2048, 1.25; os.makedirs(a.out, exist_ok=True); bad = []
def load(p, centre):
    I = np.asarray(Image.open(p).convert('RGBA')).copy(); m = I[..., 3] > 127
    if m.mean() > .97: sys.exit(f'{p}: no transparent background, cut it out first')
    y, x = np.where(m); y0, y1 = y.min(), y.max(); k = N / FR / (y1 - y0 + 1); im = Image.fromarray(I); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    cx = (x.min() + x.max()) / 2 if centre == 'box' else np.median(x[y > y1 - (y1 - y0) * .12]); o = Image.new('RGBA', (N, N)); o.paste(im, (round(N / 2 - cx * k), round(N / 2 + N / FR / 2 - (y1 + 1) * k))); return o
def trim(i):
    I = np.asarray(i).copy(); r = round(a.contour * N / FR); y, x = np.mgrid[-r:r + 1, -r:r + 1]
    if r: I[..., 3] = np.minimum(I[..., 3], np.where(nd.binary_erosion(I[..., 3] > 127, x * x + y * y <= r * r), 255, 0))
    return Image.fromarray(I)
F, S, B = trim(load(a.front, 'box')), trim(load(a.side, 'feet')), trim(load(a.back, 'box')); M = lambda i: np.asarray(i)[..., 3] > 127
iou = lambda p, q: (p & q).sum() / (p | q).sum()
mb = iou(M(F), M(B)[:, ::-1]); print(f'front against the mirrored back: {mb:.3f} (want 0.90)'); mb < .90 and bad.append('back')
if not a.asym: s = iou(M(F), M(F)[:, ::-1]); print(f'front against itself mirrored: {s:.3f} (want 0.88: straight pose, level camera)'); s < .88 and bad.append('front')
wf, ws = M(F).sum(1) > 0, M(S).sum(1) > 0; rows = lambda i: np.array([np.ptp(np.where(r)[0]) if r.any() else 0 for r in M(i)])
# landmark rows: the neck is the narrowest place between head and body in both pictures
neck = lambda i: (lambda r: int(np.argmin(np.where((np.arange(N) > N * .25) & (np.arange(N) < N * .62) & (r > 0), r, 9999))))(rows(i)); d = abs(neck(F) - neck(S)) * FR / N; print(f'narrowest row between head and body, front against side: {d:.3f} of the height apart (a hint: long hair hides necks)')
for n, i in (('front', F), ('side', S), ('back', B)): i.save(f'{a.out}/{n}.png')
w = .36 if a.kind == 'chibi' else .24; foc = [0, 0, a.eye + (.0 if a.kind == 'chibi' else -.005), w]
for n, i in (('front', F), ('side', S)):
    cx = N / 2 if n == 'front' else N / 2 + (np.where(M(S)[int(N * (.5 - (a.eye - .5) / FR))])[0].min() - N / 2) + w * .35 * N / FR
    if n == 'side': foc[1] = round((cx - N / 2) * FR / N, 4)
    h = w / FR * N / 2; cy = N * (.5 - (a.eye - .5) / FR); i.crop((round(cx - h), round(cy - h), round(cx + h), round(cy + h))).resize((1536, 1536), Image.LANCZOS).save(f'{a.out}/face_{n}.png')
for k in a.look: k, f = k.split('=', 1); shutil.copy(f, f'{a.out}/look_{k}.png')
json.dump(dict(views=dict(front=[0, 0], side=[90, 0], back=[180, 0]), face_focus=foc, kind=a.kind, generated=True, brief=a.brief, folds=a.folds, parts=a.parts, soft_views=dict(side=1.8, back=1.8, face_side=1.5)), open(a.out + '/task.json', 'w'), indent=1)
print('REGENERATE: ' + ', '.join(bad) if bad else 'the views agree'); sys.exit(2 if bad else 0)
