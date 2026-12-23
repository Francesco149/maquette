"""Painting in reference coordinates. Each call adds a layer to a part (or a list of parts, or a name prefix like
'hair*'); layers run in order. Points are world coordinates of the named picture, as ./mq probe and ./mq zoom print
them: front and back (x, z), side (y, z). Colours: '#rrggbb' or (r, g, b) 0-255.
  fill(part, color)                         the base colour; every part needs one
  poly(part, view, points, color)           a traced region (skin under a neckline, a stripe, a gradient's dark end)
  line(part, view, points, width, color)    a drawn line: seam, fold, mouth, lash detail (width in world units)
  crease(part, view, points, width, color)  a fold of skin or cloth: drawn as line, but it lies on the surface, as wide as you say also where that turns away, and runs out at both ends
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
import os, json, dis, fnmatch, itertools, random, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import bpy
from . import geom
API = ['fill', 'poly', 'line', 'crease', 'ellipse', 'grad', 'stamp', 'cell', 'alpha', 'skin', 'meant']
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
        Pm, Nm = P[m], N[m]; best = np.full(len(Pm), 9.); L = np.zeros(len(Pm))             # each point belongs to the nearest finger bone; the line runs along that finger's two sides
        for n, H in hand.hinges.items():
            J = [hand.v[ids].mean(0) for ids in H]
            for k, (a, b) in enumerate(zip(J, J[1:])):
                d = b - a; t = ((Pm - a) @ d) / (d @ d); u = np.linalg.norm(Pm - a - np.clip(t, 0, 1)[:, None] * d, axis=1); d = d / np.linalg.norm(d); c = np.cross(fr['up'], d); c /= np.linalg.norm(c); e = abs(Nm @ c)
                q = fade((e - .70) / .27) * (fade((t + .1) / .45) if k == 0 else 1.) * (fade((1.15 - t) / .5) if k == 2 else 1.) * (1. if n != 'Thumb' or k == 2 else fade((t - .1) / .8) if k else 0.); h = u < best; best[h] = u[h]; L[h] = q[h]
        z = np.zeros(len(P)); z[m] = L; _blend(C, .62 * lines * z, fold)
    _add(part, f)
def meant(at, r, why): MEANT.append([*map(float, at), float(r), why])
def alpha(part, a): _add(part, lambda P, N, C: C.__setitem__((slice(None), 3), a))
def _blend(C, m, c): C[:, :3] = C[:, :3] * (1 - m[:, None]) + c * m[:, None]
HERE = threading.local()                                               # parts are painted side by side: each thread has the line softness of the material it is at
def _soft(): return getattr(HERE, 'soft', SOFT)
def _edge(d, P):                                                       # about one texel of antialiasing
    return np.clip(.5 - d / _soft(), 0, 1)
def _seg(a, b, p, q): v = q - p; L = v @ v + 1e-18; t = np.clip(((a - p[0]) * v[0] + (b - p[1]) * v[1]) / L, 0, 1); return np.hypot(a - p[0] - t * v[0], b - p[1] - t * v[1])
def _segd(a, b, pts):
    d = np.full(len(a), 9.)
    for i in range(0, len(a), 32768):                                  # in blocks that stay in the processor's cache
        k = slice(i, i + 32768); x, y, z = a[k], b[k], d[k]
        for p, q in zip(pts, pts[1:]): np.minimum(z, _seg(x, y, p, q), out=z)
    return d
def _near(a, b, Q, reach, closed=False):
    """Which points a drawn line can colour at all, how far from it they are (exact within reach, 9 beyond), and whether they lie inside it. What is left out would be blended with a share of 0: the pixels are the same."""
    lo, hi = Q.min(0) - reach, Q.max(0) + reach; i = np.flatnonzero((a >= lo[0]) & (a <= hi[0]) & (b >= lo[1]) & (b <= hi[1])); i = i[np.argsort(b[i], kind='stable')]; a, b = a[i], b[i]; d = np.full(len(i), 9.); ins = np.zeros(len(i), bool)
    for p, q in zip(Q, Q[1:]):
        (u, v), (x, y) = sorted((p[0], q[0])), sorted((p[1], q[1])); j, k = np.searchsorted(b, (x - reach, y + reach)); m = j + np.flatnonzero((a[j:k] >= u - reach) & (a[j:k] <= v + reach)); d[m] = np.minimum(d[m], _seg(a[m], b[m], p, q))
        if closed: j, k = np.searchsorted(b, (x, y)); ins[j:k] ^= a[j:k] < (q[0] - p[0]) * (b[j:k] - p[1]) / (q[1] - p[1] + 1e-18) + p[0]
    return i, d, ins
def _tint(C, i, m, c): C[i, :3] = C[i, :3] * (1 - m[:, None]) + c * m[:, None]
def poly(part, view, points, color, smooth=False, mirror=False):
    c = _c(color); Q = np.asarray(points, float); Q = geom.curve(np.vstack([Q, Q[:1]]), len(Q) * 8) if smooth else np.vstack([Q, Q[:1]])
    def f(P, N, C):
        for s in ((1, -1) if mirror else (1,)):
            a, b = _uvw(view, P); i, d, ins = _near(a * s, b, Q, _soft(), True); _tint(C, i, _edge(np.where(ins, -1, 1) * d, P) * _face(view, N[i]), c)
    _add(part, f)
def line(part, view, points, width, color, smooth=True, mirror=False):
    c = _c(color); Q = np.asarray(points, float); Q = geom.curve(Q, len(Q) * 8) if smooth and len(Q) > 2 else Q
    def f(P, N, C):
        for s in ((1, -1) if mirror else (1,)):
            a, b = _uvw(view, P); i, d, _ = _near(a * s, b, Q, width / 2 + _soft()); _tint(C, i, _edge(d - width / 2, P) * _face(view, N[i]), c)
    _add(part, f)
def crease(part, view, points, width, color, mirror=False):
    """line() widens and tears where the skin turns away from the view (an armpit, the side of a breast). Here every point is first put on the skin that the view sees, and the rest is measured in space."""
    c = _c(color); Q = np.asarray(points, float); Q = geom.curve(Q, len(Q) * 8) if len(Q) > 2 else Q[0] + np.linspace(0, 1, 9)[:, None] * (Q[1] - Q[0])
    def f(P, N, C):
        z = _soft(); w = max(width, 2.5 * z); ax, up = {'front': (1, -1), 'any': (1, -1), 'back': (1, 1), 'side': (0, 1), 'top': (2, 1)}[view.removeprefix('face_')]; deep = P[:, ax] * up
        for s in ((1, -1) if mirror else (1,)):
            a, b = _uvw(view, P); a = a * s; m = np.flatnonzero(_face(view, N) & (a > Q[:, 0].min() - w) & (a < Q[:, 0].max() + w) & (b > Q[:, 1].min() - w) & (b < Q[:, 1].max() + w)); on = []
            for q in Q:
                d = np.hypot(a[m] - q[0], b[m] - q[1]); k = np.flatnonzero(d < 1.5 * z)
                if len(k): h = deep[m[k]]; o = np.insert(q * (s, 1), ax, h[h > h.max() - 4 * z].mean() * up); on.append(o)      # exactly where it is drawn, as deep as the skin is there
            if len(on) < 2: continue
            on = np.array(on); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(on, axis=0), axis=1))]; L /= L[-1] + 1e-12; i = np.flatnonzero(((P > on.min(0) - w) & (P < on.max(0) + w)).all(1)); d = np.full(len(i), 9.); t = np.zeros(len(i))
            for p, q, l, h in zip(on, on[1:], L, L[1:]):
                v = q - p; u = np.clip((P[i] - p) @ v / (v @ v + 1e-18), 0, 1); e = np.linalg.norm(P[i] - p - u[:, None] * v, axis=1); n = e < d; d[n] = e[n]; t[n] = (l + (h - l) * u)[n]
            r = np.clip(4 * t * (1 - t), 0, 1) ** .5; _tint(C, i, np.clip(.5 - (d - w * r / 2) / z, 0, 1) * np.clip(3 * r, 0, 1), c)      # thinner towards the ends, and paler where it would be thinner than a texel
    _add(part, f)
def ellipse(part, view, at, r, color, mirror=False, soft=0):
    c = _c(color)
    def f(P, N, C):
        for s in ((1, -1) if mirror else (1,)):
            a, b = _uvw(view, P); e = np.hypot((a * s - at[0]) / r[0], (b - at[1]) / r[1]); i = np.flatnonzero(e < 1 + (0 if soft else _soft() / min(r))); e = e[i]; m = np.clip((1 - e) / soft, 0, 1) if soft else _edge((e - 1) * min(r), P); _tint(C, i, m * _face(view, N[i]), c)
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
        i = np.flatnonzero((n > facing) & ((a >= box[0]) & (a <= box[2]) & (b >= box[1]) & (b <= box[3]) if box else True)); S = _sample(I, (px[i] / w + .5) * I.shape[1], ((b[i] - z0) / w + .5) * I.shape[0]); _tint(C, i, np.clip((n[i] - facing) / .15, 0, 1) * (S[:, 3] > .98), S[:, :3])
    _add(part, f)
def cell(part, picture): _add(part, ('cell', picture))

def claimed_twice(p, own, texel, P, C, size):
    """Two places of a part on one texel are fine while they ask for one colour (mirrored halves); if not, the later one wins and the other place shows a stain that nobody painted there. own: how much skin each sample stands for, 0 past its triangle's edge."""
    i = np.flatnonzero(own); i = i[np.argsort(texel[i], kind='stable')]; t = texel[i]; new = np.flatnonzero(np.r_[True, t[1:] != t[:-1]]) if len(t) else t; first = i[np.repeat(new, np.diff(np.r_[new, len(t)]))]; two = np.flatnonzero(i != first); i, first = i[two], first[two]; bad = (abs(C[i, :3] - C[first, :3]).max(1) > .1) & (np.linalg.norm(P[i] - P[first], axis=1) > .003)
    if not bad.any(): return
    a, b = i[bad], first[bad]; c = P[b].round(2); u, n = np.unique(c, axis=0, return_counts=True); q = (c == u[n.argmax()]).all(1); hx = lambda k: '#%02x%02x%02x' % tuple((np.median(C[k, :3], 0) * 255).round().astype(int)); wh = lambda k: tuple(float(v) for v in np.median(P[k], 0).round(3))
    return dict(part=p.name, texels=int(bad.sum()), share=round(float(bad.sum() / max(len(new), 1)), 5), at=[wh(b[q]), wh(a[q])], rgb=[hx(b[q]), hx(a[q])], lost=np.c_[P[b], own[b] * (abs(C[a, :3] - C[b, :3]).max(1) / .2) ** 2])      # a stain twice as strong counts four times
def fan(p):
    """The part's triangles, in the order of its faces: their points, their places in the texture, their face."""
    n = np.array([len(q) for q in p.f]); F = np.fromiter(itertools.chain.from_iterable(p.f), int, n.sum()); at = np.cumsum(n) - n; r = np.repeat(np.arange(len(n)), n - 2); j = np.arange(len(r)) - np.repeat(np.cumsum(n - 2) - (n - 2), n - 2); c = np.stack([at[r], at[r] + j + 1, at[r] + j + 2], 1); return F[c], np.vstack(p.corner)[c], r
def scan(t, lo, wh, flat, slack):
    """Every pixel of triangles t (n, 3, 2), lo and wh their boxes: yields (triangle, x, y, its three shares) for those inside by slack, some hundred thousand at a time: all at once is gigabytes."""
    d0, d1 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]; D = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]; T = np.flatnonzero((abs(D) >= flat) & (wh > 0).all(1)); m = wh[T].prod(1); e = np.r_[0, np.cumsum(m)]; i = 0
    while i < len(T):
        j = max(i + 1, int(np.searchsorted(e, e[i] + 300000, 'right')) - 1); k = np.arange(e[j] - e[i]) - np.repeat(e[i:j] - e[i], m[i:j]); r = np.repeat(T[i:j], m[i:j]); w = wh[r, 0]; gx, gy = lo[r, 0] + k % w + .5, lo[r, 1] + k // w + .5; x, y = gx - t[r, 0, 0], gy - t[r, 0, 1]; i = j
        w1 = (x * d1[r, 1] - y * d1[r, 0]) / D[r]; w2 = (d0[r, 0] * y - d0[r, 1] * x) / D[r]; w0 = 1 - w1 - w2; k = np.flatnonzero((w0 > slack) & (w1 > slack) & (w2 > slack)); yield r[k], gx[k].astype(int), gy[k].astype(int), np.stack([w0[k], w1[k], w2[k]], 1), D
def mix(W, V, T): return W[:, :1] * V[T[:, 0]] + W[:, 1:2] * V[T[:, 1]] + W[:, 2:] * V[T[:, 2]]
def texels(p, size):
    """Every texel of a part, triangle by triangle: column, row, place, normal, how much skin it stands for (0 past its triangle's edge)."""
    NV = np.zeros_like(p.v)
    n = np.array([len(q) for q in p.f]); F = np.fromiter(itertools.chain.from_iterable(p.f), int, n.sum()); at = np.cumsum(n) - n; f = lambda k: p.v[F[at + np.minimum(k, n - 1)]]
    G = np.where((n > 3)[:, None], np.cross(f(2) - f(0), f(3) - f(1)), np.cross(f(1) - f(0), f(2) - f(0))); o = np.repeat(np.arange(len(n)), n); twin = [at[k] + j for k, q in enumerate(p.f) if len(set(q)) < len(q) for j in range(len(q)) if q[j] in q[j + 1:]]; k = np.delete(np.arange(len(F)), twin); np.add.at(NV, F[k], G[o[k]]); NV /= np.linalg.norm(NV, axis=1)[:, None] + 1e-12      # a point twice in one face counts once
    T, t, _ = fan(p); t = t * size; lo = np.floor(t.min(1) - 1).astype(int).clip(0); wh = np.ceil(t.max(1) + 1).astype(int).clip(None, size) - lo; A = np.linalg.norm(np.cross(p.v[T[:, 1]] - p.v[T[:, 0]], p.v[T[:, 2]] - p.v[T[:, 0]]), axis=1)
    out = [(x, y, mix(W, p.v, T[r]), mix(W, NV, T[r]), (W.min(1) > 0) * A[r] / abs(D[r])) for r, x, y, W, D in scan(t, lo, wh, 1e-9, -.02)]; return [np.concatenate(x) for x in zip(*out)] if out else None
def laid(p): return [fn for who, fn in LAYERS if any(fnmatch.fnmatch(p.name, n) or fnmatch.fnmatch(getattr(p, 'paint_as', p.name), n) for n in [w.name if isinstance(w, geom.Part) else w for w in (who if isinstance(who, (list, tuple)) else [who])])]      # paint_as: a part cut from another keeps its paint
def dice(fn, seen):
    """Does a layer of the model's own keep something from one part to the next (one row of random numbers, a counter)? Then the order of the parts is seen in the picture, and they are painted one by one."""
    c = getattr(fn, '__code__', None)
    if c is None or id(fn) in seen or fn.__globals__ is globals(): return False
    seen.add(id(fn)); code = [c]; cells = []
    for k in code: code += [x for x in k.co_consts if hasattr(x, 'co_names')]
    for x in fn.__closure__ or ():
        try: cells.append(x.cell_contents)
        except ValueError: pass                                        # not filled yet
    names = {n for k in code for n in k.co_names}; V = cells + [fn.__globals__[n] for n in names if n in fn.__globals__]
    return bool(names & {'random', 'SOFT'}) or any(i.opname == 'STORE_GLOBAL' or i.opname == 'STORE_DEREF' and i.argval in c.co_freevars for k in code for i in dis.get_instructions(k)) or any(isinstance(v, (np.random.Generator, np.random.RandomState, random.Random)) or dice(v, seen) for v in V)
def render(mat, group, size): return renders([(mat, group, size)])[mat]
def renders(todo):
    """[(material, its parts, size)] -> {material: picture}: every texel with its place and normal through the layers, the edges padded. Parts side by side (MQ_JOBS): numpy works outside Python's lock."""
    soft = lambda mat: .0012 * (geom.SCALE['face'] if mat in ('face', 'eye', 'mouth') else 1.)      # a face a seventh of her height has finer lines
    own = lambda p: not (p.sym and p.sym != p.name and p.sym in geom.PARTS and not getattr(p, 'own_uv', False)); todo = [(mat, [(p, laid(p)) for p in g if own(p) and p.f], size) for mat, g, size in todo]; fns = {id(f): f for _, g, _ in todo for _, L in g for f in L}
    pics = {f[1]: _img(f[1]) for f in fns.values() if isinstance(f, tuple)}; n = 1 if any(dice(f, set()) for f in fns.values() if not isinstance(f, tuple)) else int(os.environ.get('MQ_JOBS') or 3)      # Blender opens pictures on its main thread only
    def one(p, L, mat, size):
        global SOFT; HERE.soft = SOFT = soft(mat); q = texels(p, size)
        if not q: return None
        X, Y, P, N, IN = q; C = np.ones((len(P), 4)); C[:, :3] = (1, 0, 1)
        for fn in L:
            if isinstance(fn, tuple): I = pics[fn[1]]; a = np.vstack(p.corner) * size; lo, hi = a.min(0), a.max(0); C[:] = _sample(I, (X + .5 - lo[0]) / (hi[0] - lo[0]) * I.shape[1], (Y + .5 - lo[1]) / (hi[1] - lo[1]) * I.shape[0])
            else: fn(P, N, C)
        return Y * size + X, C, claimed_twice(p, IN, Y * size + X, P, C, size)
    out = {}
    with ThreadPoolExecutor(n) as ex:
        J = [[ex.submit(one, p, L, mat, size) for p, L in g] for mat, g, size in todo]
        for (mat, g, size), js in zip(todo, J):
            img = np.zeros((size * size, 4)); done = np.zeros((size, size), bool)
            while js:                                                  # in the order of the parts, whichever is ready first
                (p, L), r = g.pop(0), js.pop(0).result()
                if not r: continue
                if not L: print('NOTE', p.name, 'has no paint: it shows magenta')
                img[r[0]] = r[1]; done.ravel()[r[0]] = True; r[2] and TWICE.append(r[2])
            img = img.reshape(size, size, 4); bleed(img, done, 6); img[~done] = (.5, .5, .5, 1); out[mat] = img[::-1]
    return out
def bleed(img, done, n):
    """Colours past the edge of what is painted, n texels far."""
    for _ in range(n):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)): y, x = np.nonzero(np.roll(done, (dy, dx), (0, 1)) & ~done); img[y, x] = img[(y - dy) % len(img), (x - dx) % img.shape[1]]; done[y, x] = True
