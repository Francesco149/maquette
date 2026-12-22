"""Pictures to redraw from. An image model asked to draw a sheet "again, with longer legs" draws the same sheet again; shown a picture that already has the right heights, it keeps them. Neither of these is measured, both are only picture 1 of a redraw.
  bend(views, marks, out)              the views with every landmark of `compare` moved to the design's height: one map for all of them, the head scaled as a whole
  crops(views, heads, out)             the head of each whole view, enlarged, in one square frame: every head at the same size and height"""
import os
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from cutout import alpha

def clear(P):
    """The flat background that stands out best from her colours, as far as it is from the nearest that covers a thousandth of her."""
    c = P[P[..., 3] > 200][:, :3][::7]; return max(((255, 0, 255), (0, 255, 0), (0, 0, 255)), key=lambda b: np.percentile(np.sqrt(((c - np.array(b)) ** 2).sum(1)), .1))
def flat(R, bg):
    a = R[..., 3:] / 255; return Image.fromarray((R[..., :3] + np.array(bg) * (1 - a)).round().clip(0, 255).astype('uint8'))      # R: colours already times alpha
def figure(p): I = alpha(p); y, x = np.where(I[..., 3] > 127); return I, x.min(), y.min(), x.max() + 1, y.max() + 1

def bend(views, marks, out, H=1400):
    at = {}
    for w in marks.replace(',', ' ').split(): k, v = w.split('=', 1); v = [float(q.split('*')[0]) for q in v.split('/')]; at[k] = (v[0], v[-1])
    P = sorted({(0., 0.), (1., 1.), *at.values()}); new, old = map(np.array, zip(*P))
    if (np.diff(new) <= .01).any() or (np.diff(old) <= .01).any(): raise SystemExit('the marks must rise in both pictures and lie a hundredth apart at least: ' + ', '.join(f'{a:.3f}/{b:.3f}' for a, b in P))
    chin = at.get('chin', (1., 1.)); k = (1 - chin[0]) / (1 - chin[1]) if chin[1] < 1 else 1.; os.makedirs(out, exist_ok=True); F = [figure(p) for p in views]; bg = clear(F[0][0])      # the head keeps its shape: as much wider as it gets taller
    if at.keys() - {'chin'} == set(): print('only the chin is given: shoulder, waist, crotch and knee are guessed in between. Give them all')
    for p, (I, x0, y0, x1, y1) in zip(views, F):
        h = y1 - y0; m = I[y0:y0 + max(2, int(.12 * h)), :, 3] > 127; ax = float(np.median([(r[0] + r[-1]) / 2 for r in map(np.flatnonzero, m) if len(r)])); W = int(max(1.04 * (x1 - x0) * H / h * max(k, 1.) + 80, H * .7)) // 2 * 2; T = H + 120
        yy, xx = np.mgrid[0:T, 0:W].astype(float); z = 1 - (yy - 60) / H; zo = np.interp(z, new, old); zo = np.where((z > 1) | (z < 0), z, zo); s = np.interp(z, (chin[0] - .045, chin[0]), (1, k)); mid = (x0 + x1) / 2      # widened round the crown's middle, so that head and neck stay in line
        sx = mid + (ax - mid) + ((xx - W / 2) * h / H - (ax - mid)) / s; sy = y0 + (1 - zo) * h - .5; Q = np.dstack([I[..., :3] * I[..., 3:] / 255, I[..., 3]]); R = np.dstack([nd.map_coordinates(Q[..., c], [sy, sx], order=1, cval=0) for c in range(4)]); f = f"{out}/{os.path.basename(p)}"; flat(R, bg).save(f); print(f, f'{W} x {T}')
    print('bent: ' + ', '.join(f'{n} {b:.3f} -> {a:.3f}' for n, (a, b) in at.items()) + '. Not a measured picture: draw each view over it (refs draw views)')

def crops(views, heads, out, n=1254):
    os.makedirs(out, exist_ok=True); F = {}
    for k, p in views.items():                                         # wide hair and ears come along, up to 1.6 heads across
        I, x0, y0, x1, y1 = figure(p); h = y1 - y0; r = np.flatnonzero((I[y0:y0 + int(1.12 * h / heads), :, 3] > 127).any(0)); f = np.flatnonzero((I[y1 - int(.12 * h):y1, :, 3] > 127).any(0)); F[k] = I, y0, h, r[0], np.ptp(r) / h, (f[0] + f[-1]) / 2
    w = float(np.clip(1.08 * max(f[4] for f in F.values()), 1.4 / heads, 1.6 / heads)); bg = clear(next(iter(F.values()))[0])
    for k, (I, y0, h, left, wide, feet) in F.items():
        s = w * h; cx = left + wide * h / 2 if wide < .97 * w else feet if k == 'front' else left + .46 * s      # what is wider than the frame loses hair, never the face: in front it is over the feet, turned at the left
        g = (np.arange(n) + .5) / n; sy, sx = np.meshgrid(y0 - .04 * s + g * s - .5, cx - s / 2 + g * s - .5, indexing='ij'); Q = np.dstack([I[..., :3] * I[..., 3:] / 255, I[..., 3]]); R = np.dstack([nd.map_coordinates(Q[..., c], [sy, sx], order=1, cval=0) for c in range(4)]); f = f'{out}/in_{k}.png'; flat(R, bg).save(f); print(f, f'enlarged {n / s:.1f} times')
