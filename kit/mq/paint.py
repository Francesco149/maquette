"""Painting in reference coordinates. Each call adds a layer to a part (or a list of parts, or a name prefix like
'hair*'); layers run in order. Points are world coordinates of the named picture, as ./mq probe and ./mq zoom print
them: front and back (x, z), side (y, z). Colours: '#rrggbb' or (r, g, b) 0-255.
  fill(part, color)                         the base colour; every part needs one
  poly(part, view, points, color)           a traced region (skin under a neckline, a stripe, a gradient's dark end)
  line(part, view, points, width, color)    a drawn line: seam, fold, mouth, lash detail (width in world units)
  ellipse(part, view, (a, b), (ra, rb), color)
  grad(part, axis, (t0, color0), (t1, color1))  a soft ramp along 'x' 'y' or 'z': hair tips, cheeks under bangs
  stamp(part, view, picture, box=None)      project the reference picture itself onto the faces turned to that view
                                            (best for irises and prints; never for shading or whole bodies)
                                            stamp(part, 'face_front') takes it from the head close-up
  skin(part, color, hand=HAND)              bare skin of the body and the hands: the base colour, warmth at wrist and fingertips, and the soft lines where fingers and
                                            thumb touch (without them a fist is one pale lump); cuff=1 the full blush of a wrist inside a sleeve
  meant((x, y, z), r, 'why')                 a dark mark on bare skin that no measured picture shows (a mole behind the ear) is meant: the check lets it be and says so
  cell(part, picture)                       the part's own UV box shows this RGBA picture (mouth cells)
view 'any' in poly/line/ellipse = front picture coordinates on both the front and the back of the part."""
import os, json, fnmatch
import numpy as np
import bpy
from . import geom
API = ['fill', 'poly', 'line', 'ellipse', 'grad', 'stamp', 'cell', 'alpha', 'skin', 'meant']
LAYERS = []; TWICE = []; MEANT = []; ROOT = ''; FRAME = 1.25; SOFT = .0012

def reset(ws):
    global ROOT
    LAYERS.clear(); TWICE.clear(); MEANT.clear(); ROOT = ws

def _c(c):
    if isinstance(c, str): c = [int(c.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)]
    return np.asarray(c[:3], float) / 255
def _add(part, fn): LAYERS.append((part, fn))
def _uvw(view, P):
    view = view.removeprefix('face_'); return {'front': (P[:, 0], P[:, 2]), 'any': (P[:, 0], P[:, 2]), 'back': (P[:, 0], P[:, 2]), 'side': (P[:, 1], P[:, 2]), 'top': (P[:, 0], P[:, 1])}[view]
def _face(view, N):
    view = view.removeprefix('face_'); return {'front': N[:, 1] < .05, 'back': N[:, 1] > -.05, 'side': N[:, 0] > -.05, 'any': np.ones(len(N), bool), 'top': N[:, 2] > 0}[view]

def fill(part, color): c = _c(color); _add(part, lambda P, N, C: C.__setitem__((slice(None), slice(0, 3)), c))
def skin(part, color, hand, cuff=.25, lines=1.):
    """Every tint is a share of her own skin colour, so it suits a dark skin as well as a fair one. hand = her left hand (limbs.py); points of the body are measured from its wrist up the arm."""
    base = _c(color); tint = lambda h: np.clip(base * _c(h) / _c('#fde8d9'), 0, 1); fade = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1)); blush, tip, fold = tint('#f8cebc'), tint('#ffdfd2'), tint('#e7ab9b'); fill(part, color)
    def f(P, N, C):
        fr = hand.frame; S = fr['size']; g = np.where(P[:, :1] < 0, -1., 1.) * [1, 0, 0] + [0, 1, 1]; P, N = P * g, N * g; Q = (P - fr['at']) / S; x = Q @ fr['along']; r = np.linalg.norm(Q - x[:, None] * fr['along'], axis=1)
        _blend(C, cuff * fade((.32 - x) / .26) * fade((x + 1.05) / .9) * fade((.55 - r) / .1), blush); _blend(C, .34 * fade((x - .58) / .34) * fade((.75 - r) / .1), tip)
        m = (x > .2) & (r < .9)
        if not m.any(): return
        best = np.full(m.sum(), 9.); L = np.zeros(m.sum())             # each point belongs to the nearest finger bone; the line runs along that finger's two sides
        for n, H in hand.hinges.items():
            J = [hand.v[ids].mean(0) for ids in H]
            for k, (a, b) in enumerate(zip(J, J[1:])):
                d = b - a; t = ((P[m] - a) @ d) / (d @ d); u = np.linalg.norm(P[m] - a - np.clip(t, 0, 1)[:, None] * d, axis=1); d = d / np.linalg.norm(d); c = np.cross(fr['up'], d); c /= np.linalg.norm(c); e = abs(N[m] @ c)
                q = fade((e - .70) / .27) * (fade((t + .1) / .45) if k == 0 else 1.) * (fade((1.15 - t) / .5) if k == 2 else 1.) * (1. if n != 'Thumb' or k == 2 else fade((t - .1) / .8) if k else 0.); h = u < best; best[h] = u[h]; L[h] = q[h]
        z = np.zeros(len(P)); z[m] = L; _blend(C, .62 * lines * z, fold)
    _add(part, f)
def meant(at, r, why): MEANT.append([*map(float, at), float(r), why])
def alpha(part, a): _add(part, lambda P, N, C: C.__setitem__((slice(None), 3), a))
def _blend(C, m, c): C[:, :3] = C[:, :3] * (1 - m[:, None]) + c * m[:, None]
def _edge(d, P):                                                       # about one texel of antialiasing
    return np.clip(.5 - d / SOFT, 0, 1)
def _segd(a, b, pts):
    d = np.full(len(a), 9.)
    for p, q in zip(pts, pts[1:]):
        v = q - p; L = v @ v + 1e-18; t = np.clip(((a - p[0]) * v[0] + (b - p[1]) * v[1]) / L, 0, 1); d = np.minimum(d, np.hypot(a - p[0] - t * v[0], b - p[1] - t * v[1]))
    return d
def poly(part, view, points, color, smooth=False, mirror=False):
    c = _c(color); Q = np.asarray(points, float); Q = geom.curve(np.vstack([Q, Q[:1]]), len(Q) * 8) if smooth else np.vstack([Q, Q[:1]])
    def f(P, N, C):
        for s in ((1, -1) if mirror else (1,)):
            a, b = _uvw(view, P); a = a * s; ins = np.zeros(len(a), bool)
            for p, q in zip(Q, Q[1:]):
                k = (p[1] > b) != (q[1] > b); ins ^= k & (a < (q[0] - p[0]) * (b - p[1]) / (q[1] - p[1] + 1e-18) + p[0])
            _blend(C, _edge(np.where(ins, -1, 1) * _segd(a, b, Q), P) * _face(view, N), c)
    _add(part, f)
def line(part, view, points, width, color, smooth=True, mirror=False):
    c = _c(color); Q = np.asarray(points, float); Q = geom.curve(Q, len(Q) * 8) if smooth and len(Q) > 2 else Q
    def f(P, N, C):
        for s in ((1, -1) if mirror else (1,)):
            a, b = _uvw(view, P); _blend(C, _edge(_segd(a * s, b, Q) - width / 2, P) * _face(view, N), c)
    _add(part, f)
def ellipse(part, view, at, r, color, mirror=False, soft=0):
    c = _c(color)
    def f(P, N, C):
        for s in ((1, -1) if mirror else (1,)):
            a, b = _uvw(view, P); e = np.hypot((a * s - at[0]) / r[0], (b - at[1]) / r[1]); m = np.clip((1 - e) / soft, 0, 1) if soft else _edge((e - 1) * min(r), P); _blend(C, m * _face(view, N), c)
    _add(part, f)
def grad(part, axis, lo, hi):
    i = 'xyz'.index(axis); a, b = _c(lo[1]), _c(hi[1])
    def f(P, N, C):
        t = np.clip((P[:, i] - lo[0]) / (hi[0] - lo[0] + 1e-18), 0, 1); t = (t * t * (3 - 2 * t))[:, None]; C[:, :3] = a * (1 - t) + b * t
    _add(part, f)
def _img(path):
    p = path if os.path.isabs(path) else os.path.join(ROOT, path); im = bpy.data.images.load(p, check_existing=True); im.colorspace_settings.name = 'Non-Color'
    w, h = im.size; a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); return a.reshape(h, w, 4)
def _sample(I, x, y):
    h, w = I.shape[:2]; x = np.clip(x - .5, 0, w - 1.001); y = np.clip(y - .5, 0, h - 1.001); i, j = y.astype(int), x.astype(int); u, v = (x - j)[:, None], (y - i)[:, None]
    i1, j1 = np.minimum(i + 1, h - 1), np.minimum(j + 1, w - 1); return (I[i, j] * (1 - u) + I[i, j1] * u) * (1 - v) + (I[i1, j] * (1 - u) + I[i1, j1] * u) * v
def stamp(part, view, picture=None, box=None, mirror=False, facing=.25):
    """box = (a0, z0, a1, z1) limits it; mirror: the part's -X half takes the +X half's picture."""
    I = _img(picture or f'ref/{view}.png'); c, z0, w = 0., .5, FRAME
    if view.startswith('face_'): F = json.load(open(ROOT + '/ref/task.json'))['face_focus']; view = view[5:]; c, z0, w = F[1] if view == 'side' else F[0], F[2], F[3]      # the close-up: more pixels, the same coordinates
    def f(P, N, C):
        a, b = _uvw(view, P); a = abs(a) if mirror else a; px = {'front': a - c, 'back': -a, 'side': a - c}[view]; n = {'front': -N[:, 1], 'back': N[:, 1], 'side': abs(N[:, 0])}[view]
        S = _sample(I, (px / w + .5) * I.shape[1], ((b - z0) / w + .5) * I.shape[0]); m = np.clip((n - facing) / .15, 0, 1) * (S[:, 3] > .98)
        if box: m = m * (a >= box[0]) * (a <= box[2]) * (b >= box[1]) * (b <= box[3])
        C[:, :3] = C[:, :3] * (1 - m[:, None]) + S[:, :3] * m[:, None]
    _add(part, f)
def cell(part, picture): _add(part, ('cell', picture))

def claimed_twice(p, own, texel, P, C, size):
    """Two places of a part on one texel are fine while they ask for one colour (mirrored halves); if not, the later one wins and the other place shows a stain that nobody painted there. own: how much skin each sample stands for, 0 past its triangle's edge."""
    i = np.flatnonzero(own); i = i[np.argsort(texel[i], kind='stable')]; t = texel[i]; first = i[np.searchsorted(t, t)]; bad = (abs(C[i, :3] - C[first, :3]).max(1) > .1) & (np.linalg.norm(P[i] - P[first], axis=1) > .003)
    if not bad.any(): return
    a, b = i[bad], first[bad]; c = P[b].round(2); u, n = np.unique(c, axis=0, return_counts=True); q = (c == u[n.argmax()]).all(1); hx = lambda k: '#%02x%02x%02x' % tuple((np.median(C[k, :3], 0) * 255).round().astype(int)); wh = lambda k: tuple(float(v) for v in np.median(P[k], 0).round(3))
    TWICE.append(dict(part=p.name, texels=int(bad.sum()), share=round(float(bad.sum() / max(len(np.unique(t)), 1)), 5), at=[wh(b[q]), wh(a[q])], rgb=[hx(b[q]), hx(a[q])], lost=np.c_[P[b], own[b] * (abs(C[a, :3] - C[b, :3]).max(1) / .2) ** 2]))      # a stain twice as strong counts four times
def render(mat, group, size):
    """Rasterise every part's triangles into the atlas with their positions and normals, run the layers, pad the edges."""
    global SOFT; SOFT = .0012 * (geom.SCALE['face'] if mat in ('face', 'eye', 'mouth') else 1.)      # a face a seventh of her height has finer lines
    img = np.zeros((size, size, 4)); done = np.zeros((size, size), bool)
    for p in group:
        if p.sym and p.sym != p.name and p.sym in geom.PARTS and not getattr(p, 'own_uv', False): continue
        NV = np.zeros_like(p.v)
        for q in p.f: P = p.v[q]; NV[q] += np.cross(P[2] - P[0], P[(3 if len(q) > 3 else 1)] - P[1]) if len(q) > 3 else np.cross(P[1] - P[0], P[2] - P[0])
        NV /= np.linalg.norm(NV, axis=1)[:, None] + 1e-12; X, Y, PP, NN, IN = [], [], [], [], []
        for q, c in zip(p.f, p.corner):
            for a, b, d in [(0, i, i + 1) for i in range(1, len(q) - 1)]:
                t = c[[a, b, d]] * size; lo = np.floor(t.min(0) - 1).astype(int).clip(0); hi = np.ceil(t.max(0) + 1).astype(int).clip(None, size)
                gx, gy = np.meshgrid(np.arange(lo[0], hi[0]) + .5, np.arange(lo[1], hi[1]) + .5); d0, d1 = t[1] - t[0], t[2] - t[0]; D = d0[0] * d1[1] - d0[1] * d1[0]
                if abs(D) < 1e-9 or gx.size == 0: continue
                w1 = ((gx - t[0, 0]) * d1[1] - (gy - t[0, 1]) * d1[0]) / D; w2 = (d0[0] * (gy - t[0, 1]) - d0[1] * (gx - t[0, 0])) / D; w0 = 1 - w1 - w2; m = (w0 > -.02) & (w1 > -.02) & (w2 > -.02)
                if not m.any(): continue
                W = np.stack([w0[m], w1[m], w2[m]], 1); I = [q[a], q[b], q[d]]; X.append(gx[m]); Y.append(gy[m]); PP.append(W @ p.v[I]); NN.append(W @ NV[I]); IN.append((W.min(1) > 0) * np.linalg.norm(np.cross(p.v[q[b]] - p.v[q[a]], p.v[q[d]] - p.v[q[a]])) / abs(D))
        if not X: continue
        X, Y = np.concatenate(X).astype(int), np.concatenate(Y).astype(int); P, N = np.vstack(PP), np.vstack(NN); C = np.ones((len(P), 4)); C[:, :3] = (1, 0, 1); painted = False
        for who, fn in LAYERS:
            names = [w.name if isinstance(w, geom.Part) else w for w in (who if isinstance(who, (list, tuple)) else [who])]
            if not any(fnmatch.fnmatch(p.name, n) or fnmatch.fnmatch(getattr(p, 'paint_as', p.name), n) for n in names): continue   # paint_as: a part cut from another keeps its paint
            painted = True
            if isinstance(fn, tuple):
                I = _img(fn[1]); a = np.vstack(p.corner) * size; lo, hi = a.min(0), a.max(0); C[:] = _sample(I, (X + .5 - lo[0]) / (hi[0] - lo[0]) * I.shape[1], (Y + .5 - lo[1]) / (hi[1] - lo[1]) * I.shape[0])
            else: fn(P, N, C)
        if not painted: print('NOTE', p.name, 'has no paint: it shows magenta')
        claimed_twice(p, np.concatenate(IN), Y * size + X, P, C, size); img[Y, X] = C; done[Y, X] = True
    for _ in range(6):                                                 # bleed colours past the island edges
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            s = np.roll(done, (dy, dx), (0, 1)) & ~done; img[s] = np.roll(img, (dy, dx), (0, 1))[s]; done |= s
    img[~done] = (.5, .5, .5, 1); return img[::-1]
