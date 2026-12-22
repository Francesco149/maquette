"""Expressions: one face that moves two ways, both made from the same model.

Blend-shape face (close-ups, cutscenes): the lids are skin that really closes over the eye, the mouth is a slit with a
  pocket behind it, the iris slides on the eye plate. Shape keys with VRM 1.0 names on every part that moves.
Swap face (the rest of the game, cheapest on a phone): a decal over each eye and one over the mouth whose texture is a
  grid of cells, each a front view of the blend-shape face at one expression, baked here. The game picks a cell by
  moving the decal's UVs; the iris still slides behind the open eye's see-through hole.
Because the swap cells are photographs of the blend-shape face, the two can never disagree, and you model only one.

In model.py, once the face, lids, brows and irises exist:
    EXPR = Expr(FACE, mouth=(z, half_width))
The kit does the rest after model.py has run (build.py calls finish() and bake()). What it needs from you:
  - FACE.rim (the Face class sets it): the lip of HER LEFT eye opening, the ring the lids close from. A face you build
    yourself sets FACE.rim to that ring too, or passes eye=[(x, z), ...] round the opening.
  - upper lid lines as parts named lash*, the crease as crease*, lower lash lines as lowlash* (paint them or make strips),
    brows as brow*, the eye white as eye.L/.R and the iris on its own disc, iris(...).L/.R, in front of it.
  - mouth=(z, half width): where the closed mouth's line is. The kit cuts a slit with loops and a pocket into the face
    there; drop the mouth patch (a part named 'mouth' is removed with a note) and do not paint a mouth line on the skin.
Parts in the face's material keep their paint; the pocket, its lip line and the tongue are painted here (colours below)."""
import math, fnmatch
import numpy as np
from . import geom, paint
A = geom.A
API = ['Expr', 'iris']
STATE = {}

EYE_CELLS = [('neutral', None, 0), ('blink', 'blink', 1), ('half', 'blink', .5), ('happy', 'happy', 1),
             ('surprised', 'surprised', 1), ('angry', 'angry', 1), ('sad', 'sad', 1), ('relaxed', 'relaxed', 1), ('deadpan', 'deadpan', 1)]
MOUTH_CELLS = [('neutral', None, 0), ('aa', 'aa', 1), ('ih', 'ih', 1), ('ou', 'ou', 1), ('ee', 'ee', 1), ('oh', 'oh', 1),
               ('smile', 'smile', 1), ('frown', 'frown', 1), ('laugh', 'laugh', 1), ('shout', 'shout', 1), ('wavy', 'wavy', 1), ('gasp', 'gasp', 1)]
GRID = (4, 3)                                                          # cells across, down; cell 0 at the top left

# VRM 1.0 preset names. eye: what the lids do; brow: (what, side); mouth: a traced shape and how much of it; look
PRESETS = {
    'blink': dict(eye='close'), 'blinkLeft': dict(eye='close', side=1), 'blinkRight': dict(eye='close', side=-1),
    'happy': dict(eye='joy', brow='joy', mouth=('smile', 1.)),
    'angry': dict(eye='angry', brow='angry', mouth=('frown', .8)),
    'sad': dict(eye='sad', brow='sad', mouth=('frown', .7)),
    'deadpan': dict(eye='flat', brow='flat', mouth=('frown', .5)),         # not VRM: half-shut, unimpressed
    'relaxed': dict(eye='relax', mouth=('smile', .45)),
    'surprised': dict(eye='wide', brow='up', mouth=('gasp', .55)),
    'irisSmall': dict(shrink=.42), 'eyeShock': dict(eye='shock'),
    'lookUp': dict(look=(0, 1)), 'lookDown': dict(look=(0, -1)), 'lookLeft': dict(look=(1, 0)), 'lookRight': dict(look=(-1, 0)),
    # the parts of a face each on its own, to mix: what acting on film needs (mq/faceread.py), and ready moves and hand-made clips too
    'eyeJoy': dict(eye='joy'), 'eyeWide': dict(eye='wide'), 'eyeHalf': dict(eye='relax'), 'eyeAngry': dict(eye='angry'), 'eyeSad': dict(eye='sad'), 'eyeFlat': dict(eye='flat'),
    'browUpLeft': dict(brow='raise', side=1), 'browUpRight': dict(brow='raise', side=-1), 'browDownLeft': dict(brow='lower', side=1), 'browDownRight': dict(brow='lower', side=-1), 'browAngry': dict(brow='knit'), 'browSad': dict(brow='plead'),
}                                                                          # and every mouth shape of mouths.json under its own name: aa ih ou ee oh (VRM), smile laugh frown shout ...

def ss(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)
def fall(d, band): return 1 - ss(np.abs(d) / band)

def dense(V, T): Q = V[T]; return np.vstack([V, Q.mean(1), (Q + np.roll(Q, 1, 1)).reshape(-1, 3) / 2])      # a surface as points: its corners, its faces' and edges' middles

def tris(f): return np.array([(q[0], q[i], q[i + 1]) for q in f for i in range(1, len(q) - 1)], int).reshape(-1, 3)

def drop(pts, V, T, front=True, which=False):
    """y of the surface (verts V, triangles T) under each front-picture point (x, z); nan where there is none."""
    P = A(pts).reshape(-1, 2); a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; out = np.full(len(P), np.nan); tri = np.full(len(P), -1)      # which: the triangle too
    lo = np.minimum(np.minimum(a, b), c); hi = np.maximum(np.maximum(a, b), c)
    for k, (x, z) in enumerate(P):
        m = np.where((lo[:, 0] <= x + 1e-9) & (hi[:, 0] >= x - 1e-9) & (lo[:, 2] <= z + 1e-9) & (hi[:, 2] >= z - 1e-9))[0]
        if not len(m): continue
        p, d0, d1 = a[m], b[m] - a[m], c[m] - a[m]; D = d0[:, 0] * d1[:, 2] - d0[:, 2] * d1[:, 0]; ok = np.abs(D) > 1e-14; D = np.where(ok, D, 1)
        w1 = ((x - p[:, 0]) * d1[:, 2] - (z - p[:, 2]) * d1[:, 0]) / D; w2 = (d0[:, 0] * (z - p[:, 2]) - d0[:, 2] * (x - p[:, 0])) / D
        i = ok & (w1 >= -1e-7) & (w2 >= -1e-7) & (w1 + w2 <= 1 + 1e-7)
        if i.any(): y = (p[:, 1] + w1 * d0[:, 1] + w2 * d1[:, 1])[i]; j = y.argmin() if front else y.argmax(); out[k] = y[j]; tri[k] = m[i][j]
    return (out, tri) if which else out

def front(pts, V, T, h):
    """The front-most surface depth round each point (x, z) within h: what a thin part laid over it must stay in front of."""
    P = A(pts).reshape(-1, 2); Y = [drop(P + o, V, T) for o in ((0, 0), (h, 0), (-h, 0), (0, h), (0, -h), (h * .7, h * .7), (-h * .7, -h * .7), (h * .7, -h * .7), (-h * .7, h * .7))]
    Y = np.vstack(Y); out = np.nanmin(np.where(np.isnan(Y), np.inf, Y), 0); return np.where(np.isinf(out), np.nan, out)      # nan where nothing lies under the point

def _fill(Y, shape):
    """nan holes in a grid of depths: the nearest known value along the rows, then the columns."""
    G = Y.reshape(shape).copy()
    for _ in range(max(shape)):
        if not np.isnan(G).any(): break
        for ax in (0, 1):
            for sh in (1, -1):
                S = np.roll(G, sh, ax); m = np.isnan(G) & ~np.isnan(S)
                if ax == 0: m[0 if sh == 1 else -1, :] = False
                else: m[:, 0 if sh == 1 else -1] = False
                G[m] = S[m]
    return np.nan_to_num(G, nan=np.nanmean(G) if not np.isnan(G).all() else 0).ravel()

def _parts(pats, side=0):
    out = []
    for n, p in geom.PARTS.items():
        if any(fnmatch.fnmatch(n, q) for q in pats) and (side == 0 or np.sign(p.v[:, 0].mean()) == side): out.append(p)
    return out

def _inpoly(x, z, E):
    ins = np.zeros(len(x), bool); Q = np.vstack([E, E[:1]])
    for p, q in zip(Q, Q[1:]):
        k = (p[1] > z) != (q[1] > z); ins ^= k & (x < (q[0] - p[0]) * (z - p[1]) / (q[1] - p[1] + 1e-18) + p[0])
    return ins

def _wind(p):
    """Make the winding agree across shared edges (no reorienting: the first face keeps its turn)."""
    em = {}
    for i, q in enumerate(p.f):
        for a, b in zip(q, q[1:] + q[:1]): em.setdefault((min(a, b), max(a, b)), []).append(i)
    seen = [False] * len(p.f)
    for r in range(len(p.f)):
        if seen[r]: continue
        seen[r] = True; st = [r]
        while st:
            i = st.pop(); q = p.f[i]
            for a, b in zip(q, q[1:] + q[:1]):
                for j in em[(min(a, b), max(a, b))]:
                    if seen[j]: continue
                    w = p.f[j]
                    if any(x == a and y == b for x, y in zip(w, w[1:] + w[:1])): p.f[j] = w[::-1]
                    seen[j] = True; st.append(j)

def iris(name, plate, at, r, lift=None, n=11, mat='eye', texel=3.0):
    """The iris on a disc of its own just in front of the eye plate (HER LEFT one; .mirror() it), so the eye can look
    round while the plate keeps the white. at: its centre, r = (rx, rz): its radii, both in the front picture. The disc's
    edge is the iris's edge: paint the iris and its highlights on this part, only the white and its shade on the plate."""
    lift = .0005 * geom.SCALE['face'] if lift is None else lift; pl = geom.PARTS[plate] if isinstance(plate, str) else plate; g = np.linspace(-1, 1, n); V, UV, F = [], [], []
    for a in g:
        for b in g:
            x, z = b * math.sqrt(1 - a * a / 2) * r[0], a * math.sqrt(1 - b * b / 2) * r[1]; V.append((at[0] + x, 0, at[1] + z)); UV.append((x + r[0], z + r[1]))
    for i in range(n - 1):
        for j in range(n - 1): k = i * n + j; F.append([k, k + 1, k + n + 1, k + n])
    V = A(V); h = max(r) / (n - 1); y = front(V[:, [0, 2]], pl.v, tris(pl.f), h); y = _fill(y, (n, n)); V[:, 1] = y - lift
    p = geom.Part(name, V, F, UV, mat, texel=texel, kind='decal'); p.on = pl.name; p.lift = lift; p.h = h; return geom._front(p)

class Expr:
    """Declare once in model.py: EXPR = Expr(FACE, mouth=(z, half_width)). See the module's docstring.
    Character knobs: close (where shut lids meet, 0 lower lid .. 1 upper), arch (how high the happy ^^ bows, in eye
    heights), jaw (how large her mouth opens: 1 as traced), line_w (how thick the mouth's ink is), shapes (her own mouth shapes, a file mq/mouthtrace.py wrote, over
    the kit's mouths.json), unit (half the distance between her eyes, what the shapes are measured in)."""
    def __init__(s, face, mouth=None, eye=None, upper=('lash*',), lower=('lowlash*', 'lash_low*'), crease=('crease*',),
                 brows=('brow*',), irises=('iris*',), drop=('mouth',), close=.22, line_w=1., line='#2a1014',
                 inside='#5a1424', tongue='#e8707c', teeth='#fffaf4', lift=None, arch=.3, jaw=1.0, shapes=None, unit=None, clear=None):
        s.face = face; s.mouth = mouth; s.eye = eye; s.pat = dict(upper=upper, lower=lower, crease=crease, brows=brows, irises=irises)
        k = geom.SCALE['face']; lift, clear = (d * k if v is None else v for v, d in ((lift, .0007), (clear, .0006))); s.dropn = drop; s.clear = clear; s.line_w = line_w; s.close = close; s.arch, s.jaw = arch, jaw; s.unit = unit; s.col = dict(line=line, inside=inside, tongue=tongue, teeth=teeth); s.lift = lift; s.own = shapes
        STATE['expr'] = s

    # ------------------------------------------------------------- the eye opening
    def _opening(s):
        F = s.face.part if hasattr(s.face, 'part') else s.face; s.F = F
        E = A(s.eye) if s.eye is not None else A(s.face.rim)[:, [0, 2]]
        if E[:, 0].mean() < 0: E = E * [-1, 1]
        n = len(E); i0, i1 = int(E[:, 0].argmin()), int(E[:, 0].argmax())
        a = A([E[(i0 + k) % n] for k in range((i1 - i0) % n + 1)]); b = A([E[(i1 + k) % n] for k in range((i0 - i1) % n + 1)])[::-1]
        up, lo = (a, b) if a[:, 1].mean() > b[:, 1].mean() else (b, a)    # both run from the inner corner to the outer one
        def rs(P, M=97):
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, d[-1], M); return np.stack([np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])], 1)
        s.Ua, s.La = rs(up), rs(lo); s.ta = np.linspace(0, 1, len(s.Ua))  # the lid edges by their share of the way round: a blunt corner folds shut
        s.x0, s.x1 = E[:, 0].min(), E[:, 0].max(); s.E = E; s.U = s.unit or float((s.x0 + s.x1) / 2)
        s.hm = float(np.max(s.Ua[:, 1] - s.La[:, 1])); s.mx = .3 * (s.x1 - s.x0); s.bu, s.bd = 1.3 * s.hm, .75 * s.hm
        s.Us, s.Ls = s.Ua[:, 1], s.La[:, 1]

    def _targets(s, kind):
        """Where the upper and lower lid edges go (both (M, 2), x and z), by their share t of the way from the inner corner."""
        U, L = s.Ua, s.La; h = np.maximum(U[:, 1] - L[:, 1], 0)[:, None]; hm = s.hm; t = s.ta[:, None]; z = A([0, 1.])
        bump = np.sin(math.pi * t) ** .6; o = .008 * hm * np.maximum(bump, .5) * z
        if kind in ('close', 'joy'):
            if kind == 'close': C = L + s.close * (U - L)                  # a shut eye follows the lower lid: a gentle smile-down curve
            else:                                                          # ^^: an arch round the eye's middle (as good VTuber avatars do Joy)
                m = len(U) // 2; zm = (U[m, 1] + L[m, 1]) / 2; ch = U[:1] * (1 - t) + U[-1:] * t
                ends = ch[:, 1:] + (zm - .15 * hm - ch[:, 1:]) * .6      # the arc's feet sink toward the middle where the corners sit high
                C = np.c_[ch[:, 0], ends[:, 0] + (zm + s.arch * hm - ends[:, 0]) * np.sin(math.pi * t[:, 0]) ** .7]
                C[:, 1] = np.clip(C[:, 1], L[:, 1] + .05 * h[:, 0], U[:, 1] - .05 * h[:, 0])
            return C - o, C + o
        if kind == 'shock': return U + .34 * hm * bump * z, L - .2 * hm * bump * z
        if kind == 'wide': return U + .16 * hm * bump * z, L - .05 * hm * bump * z
        if kind == 'angry': return U - .42 * h * (1 - t) ** 1.3 * z, L + .12 * h * z
        if kind == 'sad': return U - .12 * h * t ** 1.5 * z + .04 * hm * (1 - t) * bump * z, L + .05 * h * z   # the brows carry sad
        if kind == 'flat': return U - .32 * h * t ** 1.4 * z, L + .06 * h * z
        if kind == 'relax': return U - .45 * h * z, L + .12 * h * z
        raise ValueError(kind)

    def _near(s, X):
        du = np.linalg.norm(X[:, None] - s.Ua[None], axis=2); dl = np.linalg.norm(X[:, None] - s.La[None], axis=2)
        return du.min(1), du.argmin(1), dl.min(1), dl.argmin(1)

    def _field(s, kind, X):
        """(dx, dz) of skin points X (x, z) on HER LEFT side: each follows its nearest lid edges, fading with distance outside."""
        Up, Lp = s._targets(kind); dU, dL = Up - s.Ua, Lp - s.La; du, ju, dl, jl = s._near(X); wu = (dl / (du + dl + 1e-12))[:, None]
        ins = _inpoly(X[:, 0], X[:, 1], s.E)[:, None]
        fu = np.where(ins, 1, fall(du, s.bu)[:, None]); fl = np.where(ins, 1, fall(dl, s.bd)[:, None])
        return wu * dU[ju] * fu + (1 - wu) * dL[jl] * fl

    def _edge(s, kind, X, which):
        """(dx, dz) of a line riding the upper or lower lid edge: the nearest edge point's move, in full."""
        Up, Lp = s._targets(kind); du, ju, dl, jl = s._near(X)
        if which != 'upper': return (Lp - s.La)[jl]
        wu = (dl / (du + dl + 1e-12))[:, None]                          # a lash wrapped round a blunt corner follows the lid it sits on
        d = (Up - s.Ua)[ju] * wu + (Lp - s.La)[jl] * (1 - wu); M = len(s.Ua); k = int(.86 * (M - 1)); span = s.x1 - s.x0
        w = ss((X[:, 0] - (s.x1 - .14 * span)) / (.14 * span))[:, None] * fall(np.maximum(X[:, 0] - s.x1, 0), 1.5 * s.mx)[:, None] * wu
        return d * (1 - w) + (Up - s.Ua)[k] * w                       # the wing past the outer corner bends with the upper lid, as drawn; where it wraps down a blunt corner it keeps to the lower one

    def _skin(s, kind, V, m, sides=(1, -1)):
        """(dx, dz) of points V (rows of x, y, z), both sides mirrored; m: which may move."""
        out = np.zeros((len(V), 2))
        for sd in sides:
            k = m & (np.sign(V[:, 0]) == sd)
            if k.any(): out[k] = s._field(kind, V[k][:, [0, 2]] * [sd, 1]) * [sd, 1]
        return out

    def _brow(s, kind, xa, b0, b1):
        """How far each brow point rises (t: 0 at the inner end)."""
        t = np.clip((xa - b0) / max(b1 - b0, 1e-9), 0, 1); hm = s.hm
        return {'up': .3 * hm + 0 * t, 'joy': .12 * hm + 0 * t, 'angry': (-.34 + .4 * t) * hm, 'sad': (.42 - .46 * t) * hm, 'flat': (.26 - .32 * t) * hm, 'raise': (.5 + .1 * np.sin(math.pi * t)) * hm, 'lower': (-.42 + .12 * t) * hm, 'knit': (-.62 + .74 * t) * hm, 'plead': (.6 - .7 * t) * hm}[kind]

    # ------------------------------------------------------------- the mouth: a slit with loops and a pocket
    def _block(s, cz, rx, rz):
        """A clean rectangle of the Face grid's own cells round the mouth: no steps in its edge, clear of the eyes, a row away from the jaw line. Nothing if the shell is no longer that grid."""
        G = getattr(s.F, 'grid', None)
        if not G: return None
        V = s.F.v; have = {frozenset(q) for q in s.F.f}; J = len(G[0]) // 2; Z = [V[r[J]][2] if r[J] is not None else np.nan for r in G]; cell = lambda i, j: frozenset((G[i][j], G[i][j + 1], G[i + 1][j + 1], G[i + 1][j]))
        lo = max([i for i, z in enumerate(Z) if z <= cz - rz and i >= 1], default=1); hi = min([i for i, z in enumerate(Z) if z >= cz + rz], default=0); im = int(np.nanargmin(np.abs(np.array(Z) - cz))); w = next((j for j in range(2, J) if G[im][J + j] is not None and V[G[im][J + j]][0] >= rx), 0)
        while hi > 1 and Z[hi - 1] > cz + .15 * rz and any(cell(i, j) not in have for i in range(lo, hi) for j in range(J - w, J + w)): hi -= 1
        out = {cell(i, j) for i in range(lo, hi) for j in range(J - w, J + w)}; return out if w and hi - lo >= 2 and Z[lo] < cz - .3 * rz and Z[hi] > cz + .3 * rz and out <= have else None
    def _cut(s):
        F = s.F; cz, w = s.mouth; cx = 0.; rx, rz = max(1.9 * w, .42 * s.U), max(1.45 * w, .25 * s.U); hh = .012 * w; V0 = F.v.copy(); T0 = tris(F.f)
        C = A([V0[q].mean(0) for q in F.f]); N = A([np.cross(V0[q[1]] - V0[q[0]], V0[q[-1]] - V0[q[0]]) for q in F.f])
        block = s._block(cz, rx, rz); best = None
        lids = {i for q, h in zip(F.f, s._in()) if h for i in q}; free = (N[:, 1] * s.fs > 0) & ~A([any(i in lids for i in q) for q in F.f]).astype(bool)
        for grow, fill in (((0, 0),) if block else ()) + tuple((g, f) for g in (1, 1.15, 1.3, 1.5, 1.7, 2.0, 2.3) for f in (1, 0)):               # a face of another make: a larger region until its edge is one ring, the steps in the edge filled
            rem = A([frozenset(q) in block for q in F.f]).astype(bool) if not grow else (((C[:, 0] - cx) / (rx * grow)) ** 2 + ((C[:, 2] - cz) / (rz * grow)) ** 2 < 1) & (N[:, 1] * s.fs > 0)
            for _ in range(12 if fill else 0):
                eg = {frozenset(e) for q, r in zip(F.f, rem) if r for e in zip(q, q[1:] + q[:1])}; more = ~rem & free & A([sum(frozenset(e) in eg for e in zip(q, q[1:] + q[:1])) > 1 for q in F.f]).astype(bool)
                if not more.any(): break
                rem = rem | more
            keep = [q for q, r in zip(F.f, rem) if not r]; gone = [q for q, r in zip(F.f, rem) if r]
            ek = {(a, b) for q in keep for a, b in zip(q, q[1:] + q[:1])}; nxt = {}; bad = False
            for q in gone:
                for a, b in zip(q, q[1:] + q[:1]):
                    if (b, a) in ek: bad |= a in nxt; nxt[a] = b
            if not nxt or bad: continue
            loop = [min(nxt, key=lambda i: V0[i, 0] - 1e-6 * V0[i, 2])]
            while nxt.get(loop[-1]) is not None and nxt[loop[-1]] != loop[0] and len(loop) <= len(nxt): loop.append(nxt[loop[-1]])
            if len(loop) != len(nxt) or len(loop) % 2 or len(loop) < 8: continue
            p = V0[loop][:, [0, 2]]; e0, e1 = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p; turn = np.arctan2(e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0], (e0 * e1).sum(1)); dents = int((turn * np.sign(turn.sum()) < -.35).sum())      # steps in its edge: there the skin folds when she speaks
            if best is None or dents < best[0]: best = (dents, grow, loop, keep)
            if not dents: break
        if best: dents, grow, loop, keep = best
        else: raise ValueError(f'Expr: no clean ring of faces round the mouth at z {cz}: check mouth=(z, half width) and that the face is quads there')
        if grow > 1: print(f'NOTE Expr: the face is coarse at the mouth: cut a region {grow}x the default')
        B = np.array(loop, int); k = len(B); P = V0[B]; rx, rz = (rx * grow, rz * grow) if grow and dents else (np.ptp(P[:, 0]) / 2, np.ptp(P[:, 2]) / 2); th = np.arctan2((P[:, 2] - cz) / rz, (P[:, 0] - cx) / rx)
        cont = np.stack([cx + w * np.cos(th), cz + hh * np.sin(th)], 1); V = list(V0); UV = list(F.uv); uvc = F.uv[B].mean(0); faces = list(keep)
        prev = list(B); rings = []
        while k < 40:                                                     # double the ring: k quads and k triangles, then 2k round the slit
            t = .1; q = P[:, [0, 2]] * (1 - t) + cont * t; y = drop(q, V0, T0); y = np.where(np.isnan(y), P[:, 1], y); o = len(V); ub = A(UV)[prev]
            V += list(np.c_[q[:, 0], y, q[:, 1]]); UV += list(ub + (uvc - ub) * t * .55); cur = list(range(o, o + k))
            faces += [[prev[j], prev[(j + 1) % k], cur[(j + 1) % k], cur[j]] for j in range(k)]; prev = cur
            Pm = A(V)[prev]; Um = A(UV)[prev]; Pm2 = np.repeat(Pm, 2, 0); Pm2[1::2] = (Pm + np.roll(Pm, -1, 0)) / 2; Um2 = np.repeat(Um, 2, 0); Um2[1::2] = (Um + np.roll(Um, -1, 0)) / 2
            th2 = np.repeat(th, 2); d = np.angle(np.exp(1j * (np.roll(th, -1) - th))); th2[1::2] = th + d / 2; th = th2
            cont = np.stack([cx + w * np.cos(th), cz + hh * np.sin(th)], 1); t = .2; q = Pm2[:, [0, 2]] * (1 - t) + cont * t      # refined well away from the lips: a coarse ring close to them would cut the corners of an open mouth
            y = drop(q, V0, T0); y = np.where(np.isnan(y), Pm2[:, 1], y); o = len(V); V += list(np.c_[q[:, 0], y, q[:, 1]]); UV += list(Um2 + (uvc - Um2) * .25)
            cur = list(range(o, o + 2 * k)); a = prev
            for j in range(k):
                faces.append([a[j], a[(j + 1) % k], cur[(2 * j + 2) % (2 * k)], cur[2 * j + 1]]); faces.append([a[j], cur[2 * j + 1], cur[2 * j]])
            prev = cur; k = 2 * k; P = A(V)[prev]; B2 = None
        s.nlips = len(faces); uvb = A(UV)[prev]; s.up = np.sin(th) > 0    # the lips start here: the doubled ring (its triangles) stays in the face
        for c_ in (0., math.pi): j = int(np.abs(np.angle(np.exp(1j * (th - c_)))).argmin()); th[j] = c_      # a vertex sits in each corner
        jr, jl = int(np.abs(th).argmin()), int(np.abs(np.abs(th) - math.pi).argmin()); g_ = 1 if s.up[(jr + 1) % k] else -1                 # and the others spread evenly from corner to corner, above and below
        for i in range(1, k):
            j = (jr + g_ * i) % k; m = (g_ * (jl - jr)) % k
            if i != m: th[j] = math.pi * i / m if i < m else -math.pi * (k - i) / (k - m); s.up[j] = i < m
        s.sa = 1 - np.abs(np.angle(np.exp(1j * th))) / math.pi; lw = s._ink(s.sa, .0062, True); loop_ = np.stack([cx + w * (2 * s.sa - 1), cz + np.where(s.up, hh, -hh)], 1); out_ = loop_ + s._out(loop_) * lw[:, None]
        for q_, t in ((P[:, [0, 2]] * .6 + out_ * .4, .4), (P[:, [0, 2]] * .25 + out_ * .75, .75), (out_, .9), (loop_, 1.)):
            y = drop(q_, V0, T0); y = np.where(np.isnan(y), P[:, 1], y); o = len(V); V += list(np.c_[q_[:, 0], y, q_[:, 1]]); UV += list(uvb + (uvc - uvb) * t * .55); cur = list(range(o, o + k))
            if t == 1.: s.nink = len(faces)
            faces += [[prev[j], prev[(j + 1) % k], cur[(j + 1) % k], cur[j]] for j in range(k)]; rings.append((cur, t)); prev = cur
        lip = A(V)[prev]; bag = []; nbag = len(faces); U_ = s.U
        for (sc, d, bz, s0), f in zip(((1.03, .022, .02, .97), (1.0, .07, .05, .9), (.8, .15, .06, .72)), (.65, .78, .9)):      # behind the lips a little wider than the opening: from ahead nothing of the wall shows
            o = len(V); q_ = loop_ + np.c_[0 * s.sa, np.where(s.up, 1, -1) * bz * U_ * np.sin(math.pi * s.sa)]; V += list(np.c_[q_[:, 0] * s0, lip[:, 1] + d * U_, q_[:, 1]]); UV += list(uvb + (uvc - uvb) * f); cur = list(range(o, o + k))
            faces += [[prev[j], prev[(j + 1) % k], cur[(j + 1) % k], cur[j]] for j in range(k)]; bag.append((cur, d, sc)); prev = cur
        c = [prev[(jr + g_ * i) % k] for i in range(k)]; faces += [[c[j], c[j + 1], c[k - j - 2], c[k - j - 1]] for j in range(k // 2 - 1)]      # the back wall is sewn from corner to corner, wherever the ring began: else its quads run the pocket's whole length
        V = A(V); n0 = len(V0); N_ = V[n0:]                              # the new rings are mirror twins: the face under them may be a hair lopsided
        if len(N_):
            j = np.linalg.norm(N_[:, None, [0, 2]] - (N_[:, [0, 2]] * [-1, 1])[None], axis=2).argmin(1); V[n0:, 1] = (N_[:, 1] + N_[j, 1]) / 2
        s.nkeep = len(keep); ref = list(keep[0]); F.v, F.uv, F.f = V, A(UV), [list(map(int, f)) for f in faces]; _wind(F)
        if F.f[0] != ref: F.f = [q[::-1] for q in F.f]
        used = sorted({i for q in F.f for i in q}); mp = np.full(len(F.v), -1); mp[used] = np.arange(len(used))
        F.v, F.uv, F.f = F.v[used], F.uv[used], [[int(mp[i]) for i in q] for q in F.f]; R = lambda L: [int(mp[i]) for i in L]; s.back = {int(mp[i]) for i in s.back if mp[i] >= 0}
        s.m = dict(new=[int(mp[i]) for i in range(n0, len(mp)) if mp[i] >= 0], cz=cz, w=w, hh=hh, rings=[(R(r), t) for r, t in rings], bag=[(R(r), d, sc) for r, d, sc in bag], lipy=lip[:, 1], th=th, k=k, inner=set(range(nbag, len(F.f))), ink=set(range(s.nink, nbag)))

    def _ink(s, sa, w, rest=False):
        """How thick the ink is along the lip loop, in units: thin ends on a closed mouth, full round an open one."""
        t = np.sin(math.pi * np.clip(sa, 0, 1)); return s.line_w * w * s.U * (.25 + .75 * t ** .7 if rest else .8 + .2 * t)
    def _out(s, Q):
        """Outward directions along a closed loop of points."""
        d = np.roll(Q, -1, 0) - np.roll(Q, 1, 0); n = np.stack([d[:, 1], -d[:, 0]], 1); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12; a = .5 * np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]); n = n * (1 if a > 0 else -1)
        if np.ptp(Q[:, 1]) < .02 * np.ptp(Q[:, 0]) + 1e-9: n = np.stack([np.where(np.abs(Q[:, 0]) > .97 * np.abs(Q[:, 0]).max(), np.sign(Q[:, 0]), 0), np.where(np.abs(Q[:, 0]) > .97 * np.abs(Q[:, 0]).max(), 0, np.where(s.up, 1., -1.))], 1)
        return n
    def _shapes(s):
        """The mouth shapes in world units round the closed mouth's middle, opened by `jaw`."""
        import json, os
        J = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mouths.json')))
        if s.own: from . import geom as g_; J.update(json.load(open(s.own if os.path.isabs(s.own) else os.path.join(paint.ROOT or '.', s.own))) if isinstance(s.own, str) else s.own)
        out = {}
        for n, T in J.items():
            if n.startswith('_'): continue
            k = s.U * (s.jaw if T['open'] else 1.); f = lambda P: A(P) * k + [0, s.mouth[0]]; out[n] = dict(upper=f(T['upper']), lower=f(T['lower']), teeth=A(T['teeth']) * k, low=A(T['low']) * k, tongue=None if T.get('tongue') is None else f(T['tongue']), open=T['open'])
        return out
    def _relax(s):
        """Where every skin vertex round the mouth sits between the lips and the cheeks: along which ray (the angle of confocal ellipses round the slit, so rays never cross) and how far out on it. An opening mouth moves the inner end of every ray,
        the outer end stays: skin crowds together and never folds, however many times its own size the slit opens."""
        V, mo = s.F.v, s.m; cz, U, w = mo['cz'], s.U, mo['w'] * 1.02; NV = np.zeros_like(V)
        for q in s.F.f: NV[q] += np.cross(V[q[1]] - V[q[0]], V[q[-1]] - V[q[0]])
        NV /= np.linalg.norm(NV, axis=1)[:, None] + 1e-12; dz = V[:, 2] - cz; mid = (np.abs(V[:, 0]) < .25 * U) & (dz < -.1 * U) & (NV[:, 1] * s.fs > .02); s.chin = float(V[mid, 2].min()) if mid.any() else cz - .6 * U; ax = lambda z: (1.15 * U, np.where(z > 0, .55 * U, 1.03 * (cz - s.chin))); e = (V[:, 0] / ax(dz)[0]) ** 2 + (dz / ax(dz)[1]) ** 2; bagv = {i for r, *_ in mo['bag'] for i in r}; tied = set(mo['rings'][-1][0]) | set(mo['rings'][-2][0]); new = set(mo['new'])
        fr = s.free = np.array([i for i in range(len(V)) if e[i] < .998 and (NV[i, 1] * s.fs > .05 or i in new) and i not in bagv and i not in tied], int); X, Z = V[fr, 0], dz[fr]; k = np.arccosh((X + 1j * Z + 1e-12j) / w); nu = np.where(Z >= 0, np.abs(k.imag), -np.abs(k.imag)); s.ray = (1 - np.abs(nu) / math.pi, Z >= 0)
        q = s._on(V[mo['rings'][-2][0]][:, [0, 2]] - [0, cz]); d = np.stack([X, Z], 1) - q; L = np.linalg.norm(d, axis=1) + 1e-12; d /= L[:, None]; lo, hi = np.zeros(len(fr)), np.full(len(fr), 3 * U)
        for _ in range(40): m = (lo + hi) / 2; P = q + d * m[:, None]; inn = (P[:, 0] / ax(P[:, 1])[0]) ** 2 + (P[:, 1] / ax(P[:, 1])[1]) ** 2 < 1; lo, hi = np.where(inn, m, lo), np.where(inn, hi, m)
        s.end = q + d * lo[:, None] + [0, cz]; s.rho = np.clip(L / np.maximum(lo, 1e-9), 0, 1)
        t = ss((cz + .05 * U - V[:, 2]) / (cz + .05 * U - s.chin)); s.jawf = t * ss((1.8 * U - np.abs(V[:, 0])) / (1.45 * U)) * (V[:, 2] < cz + .05 * U)      # the chin, and what goes down with it
    def _on(s, ring):
        """Points of a ring round the mouth (one a loop vertex) where the skin's rays begin."""
        sa, up = s.ray; out = np.zeros((len(sa), 2))
        for side in (True, False):
            m = s.up == side; c = (s.sa < 1e-9) | (s.sa > 1 - 1e-9); m = m | c; o = np.argsort(s.sa[m]); g = up == side
            for i in (0, 1): out[g, i] = np.interp(sa[g], s.sa[m][o], ring[m][o][:, i])
        return out
    def _jaw(s, Q): return ss((s.mouth[0] + .05 * s.U - Q[:, 1]) / (s.mouth[0] + .05 * s.U - s.chin)) * ss((1.8 * s.U - np.abs(Q[:, 0])) / (1.45 * s.U))
    def _unjaw(s, Q, low):
        """Where a point of her lowered jaw was before (the way back, found by stepping)."""
        P = Q * 1.
        for _ in range(12): P = Q + np.c_[0 * Q[:, 0], low * s._jaw(P)]
        return P
    def _mouth(s, name, amt=1.):
        """Offsets (n, 3) of the face's vertices for a traced shape: the lip loop and its ink ring where the shape has them, the skin after them, the pocket behind; and the shapes of teeth, tongue and their ink lines into s.inner."""
        T = s.shapes[name]; V, mo = s.F.v, s.m; F0 = s.front0; D = np.zeros_like(V); sa = s.sa; u = np.linspace(0, 1, len(T['upper'])); at = lambda P: np.stack([np.interp(sa, u, P[:, 0]), np.interp(sa, u, P[:, 1])], 1); loop = np.where(s.up[:, None], at(T['upper']), at(T['lower']))
        if not T['open']: loop = loop + np.where(s.up, .0006, -.0006)[:, None] * s.U * [0, 1]
        out = loop + s._out(loop) * s._ink(sa, .0225 if T['open'] else .0075, not T['open'])[:, None]; (R1, _), (R2, _) = mo['rings'][-2], mo['rings'][-1]; dep = lambda Q: np.where(np.isnan(y := drop(Q, *F0)), np.nanmean(y), y)
        low = max(0., s.chin + .06 * s.U - out[:, 1].min()); s.low[name] = low; print(f'MOUTH {name}: chin down by {low * 1000:.1f}') if low > .001 else None; D[:, 2] = -low * s.jawf      # a mouth that opens past her chin takes the chin along
        rest_ = lambda Q: s._unjaw(Q, low); jf = s._jaw
        for r, Q in ((R1, out), (R2, loop)): D[r] = np.c_[Q[:, 0], dep(rest_(Q)), Q[:, 1]] - V[r]
        fr = s.free; E_ = s.end - np.c_[0 * s.rho, low * jf(s.end)]; q_ = s._on(out); far = np.linalg.norm(q_ - s._on(V[R1][:, [0, 2]]), axis=1) / (.4 * s.U); rho = s.rho ** (1 / (1 + 1.5 * far)); Q = q_ * (1 - rho)[:, None] + E_ * rho[:, None]      # the wider it opens the more the skin near the lips gives way: the straight edges of a coarse face would cut across them
        d = Q - V[fr][:, [0, 2]]; y = drop(rest_(Q), *F0); D[fr, 0], D[fr, 2] = d[:, 0], d[:, 1]; D[fr, 1] = np.where((np.hypot(d[:, 0], d[:, 1]) > 1e-6) & ~np.isnan(y), np.nan_to_num(y) - V[fr, 1], 0)
        c = np.array([0, loop[:, 1].mean()]); yl = V[R2, 1] + D[R2, 1]
        for r, dp, sc in mo['bag']: Q = c + (loop - c) * sc; D[r] = np.c_[Q[:, 0], yl + dp * s.U, Q[:, 1]] - V[r]
        return D * amt
    def _normal(s, Q):
        """Outward directions along a closed outline."""
        d = np.roll(Q, -1, 0) - np.roll(Q, 1, 0); n = np.stack([d[:, 1], -d[:, 0]], 1); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12; a = np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]); return n if a > 0 else -n
    def _strips(s, name):
        """Teeth, tongue and the ink along them for a shape: rows of points behind the lips, left to right. Where a mouth shows none they lie hidden behind the lip."""
        T = s.shapes[name] if name else None; cz, U = s.mouth[0], s.U; w = s.mouth[1]; n = 17; line = np.stack([np.linspace(-w, w, n), np.full(n, cz)], 1); up, lo = (T['upper'], T['lower']) if T else (line, line); z = lambda P, d: P + np.stack([0 * np.asarray(d) + 0 * P[:, 0], 0 * P[:, 0] + d], 1); hid = .035 * U; i = .0135 * U * s.line_w
        op = 1. if T and T['open'] else 0.; ring = np.vstack([up, lo[::-1][1:-1]]); no = s._normal(ring) * hid * op; nu, nl = no[:n], np.vstack([no[:1], no[n:], no[n - 1:n]])[::-1]; nl[0], nl[-1] = no[0], no[n - 1]; up2, lo2 = up + nu, lo + nl; pull = lambda P: np.array([np.interp(i_, np.arange(n), P) for i_ in np.arange(n)])
        te, lt = (pull(T['teeth']), pull(T['low'])) if T else (np.zeros(n), np.zeros(n)); on, on2 = (te > .016 * U) * 1., (lt > .016 * U) * 1.; e1, e2 = np.where(on[:, None] > 0, z(up, -te), up + nu * .5), np.where(on2[:, None] > 0, z(lo, lt), lo + nl * .5)
        tg = T['tongue'] if T and T['tongue'] is not None else lo2; has = 1. if T and T['tongue'] is not None else 0.; nm = np.gradient(tg, axis=0); nm = np.stack([-nm[:, 1], nm[:, 0]], 1); nm /= np.linalg.norm(nm, axis=1)[:, None] + 1e-9
        if not T or not T['open']:                                       # a closed mouth: they lie behind the lips, small and whole
            c = (up + lo) / 2; r = lambda a, b, k=3: tuple(z(c, (a + (b - a) * j / (k - 1)) * U) for j in range(k)); return dict(teeth=(r(.05, .012), .035), teeth_low=(r(-.012, -.05), .042), tongue=(r(.02, -.045), .052), ink_a=(r(.012, .004, 2), .034), ink_b=(r(-.004, -.012, 2), .041), ink_c=(r(.034, .02, 2), .051))
        return dict(teeth=((up2, (up2 + e1) / 2, e1), .035), teeth_low=((e2, (lo2 + e2) / 2, lo2), .042), tongue=((tg, tg * .5 + lo2 * .5, lo2), .052), ink_a=((e1, z(e1, -i * on)), .034), ink_b=((z(e2, i * on2), e2), .041), ink_c=((tg + nm * i * has, tg), .051))

    def _ahead(s, V, d, T, Q, moved=False):
        """The move d of a surface (V, T) with its corners brought forward wherever one of the points Q would come through a face of it: in front at its own points is not in front between them. moved: only the faces that move."""
        d = d.copy()
        for _ in range(4):
            y, t = drop(Q[:, [0, 2]], V + d, T, which=True); gap = np.where(t < 0, 0, np.nan_to_num(y) - Q[:, 1] + s.clear); k = gap > 1e-6
            if moved: k[k] &= np.hypot(*d[T[t[k]]][:, :, [0, 2]].transpose(2, 0, 1)).max(1) > 1e-6
            if not k.any(): break
            push = np.zeros(len(V)); np.maximum.at(push, T[t[k]].ravel(), np.repeat(gap[k], 3)); d[:, 1] -= push
        return d

    # ------------------------------------------------------------- everything after model.py
    def finish(s):
        for n in s.dropn:
            if n in geom.PARTS: print(f'NOTE Expr: part {n} removed: the mouth is the slit now'); del geom.PARTS[n]
        s._opening(); F = s.F; s._seat()
        N = A([np.cross(F.v[q[1]] - F.v[q[0]], F.v[q[-1]] - F.v[q[0]]) for q in F.f])
        s.fs = -1. if N[A([F.v[q][:, 1].mean() for q in F.f]).argsort()[:max(1, len(F.f) // 4)], 1].mean() < 0 else 1.
        if s.mouth: s.front0 = (F.v.copy(), tris(F.f)); s.shapes = s._shapes(); s.low = {}; s._cut(); s._relax(); s._inner()
        s.face0 = (s.F.v.copy(), tris(s.F.f)); s._keys(); s._decals(); s._paint()
        if s.mouth: s._split()
        s.hole = s._in(); s.v1 = F.v.copy()                              # the walls leave the shell last of all (_socket): a finish() of the model's own still finds the whole face
        return dict(mouth=list(s.mouth) if s.mouth else None, unit=round(s.U, 5), sunk=s.sunk, keys=sorted({k for p in geom.PARTS.values() for k in getattr(p, 'keys', {})}), presets=s.all,
                    morph=sorted(p.name for p in s.lids), swap=sorted(p.name for p in s.decals),
                    cells=dict(eyecell=[c[0] for c in EYE_CELLS], mouthcell=[c[0] for c in MOUTH_CELLS] if s.mouth else []), grid=GRID)

    def _in(s): C = A([s.F.v[q].mean(0) for q in s.F.f]); return _inpoly(np.abs(C[:, 0]), C[:, 2], s.E)      # the faces of the shell inside an eye's opening: the socket's wall
    def _seat(s):
        """The socket's wall goes back exactly to her eye plate, wherever the model put or bent it: no gap to look through, no more wall than the plate's depth asks for."""
        F = s.F; hole = s._in(); s.back = set(); W = [q for q, h in zip(F.f, hole) if h]; seen = {i for q, h in zip(F.f, hole) if not h for i in q}; step = {i: 0 for q in W for i in q if i in seen}; up = {i: i for i in step}; n = 0
        while (new := {i: (step[j] + 1, up[j]) for q in W for i, j in [*zip(q, q[1:] + q[:1]), *zip(q[1:] + q[:1], q)] if j in step and i not in step}): n += 1; step.update({i: a for i, (a, _) in new.items()}); up.update({i: b for i, (_, b) in new.items()})
        for sd in (1, -1):
            pl = [p for p in geom.PARTS.values() if p.mat == 'eye' and not any(fnmatch.fnmatch(p.name, q) for q in s.pat['irises']) and np.sign(p.v[:, 0].mean()) == sd]; I = np.array([i for i, a in step.items() if a and np.sign(F.v[i, 0]) == sd], int)
            if not pl or not len(I): continue
            s.back |= {i for i in I if step[i] == n}; V = np.vstack([p.v for p in pl]); y = np.fmin.reduce([drop(F.v[I][:, [0, 2]], p.v, tris(p.f)) for p in pl]); j = np.linalg.norm(V[None, :, [0, 2]] - F.v[I][:, None, [0, 2]], axis=2).argmin(1); y0 = A([F.v[up[i], 1] for i in I]); k = geom.SCALE['face']
            y = np.maximum(np.where(np.isnan(y), V[j, 1], y) + .0004 * k, y0 + .0015 * k); F.v[I, 1] = y0 + (y - y0) * A([step[i] / n for i in I])
    def _colour(s, p, at=slice(None)):
        """What the model paints on a part, at its points."""
        N = np.zeros_like(p.v); C = np.ones((len(p.v), 4)); mine = False
        for q in p.f: N[q] += np.cross(p.v[q[1]] - p.v[q[0]], p.v[q[-1]] - p.v[q[0]])
        N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
        for who, fn in paint.LAYERS:
            if callable(fn) and any(fnmatch.fnmatch(p.name, getattr(w, 'name', w)) for w in (who if isinstance(who, (list, tuple)) else [who])): fn(p.v, N, C); mine = True
        return np.median(C[at, :3], 0) if mine else None
    def _socket(s):
        """The socket belongs to the eye, not to the skin: parts of their own, socket.L and .R, the lash's ink under the upper lid, the shaded white of the eye below. And the skin right behind a lash line is
        inked too: seen from below or from the side no skin stands between lash and eye. Paint 'socket.*' yourself for another colour."""
        F = s.F; same = F.v.shape == s.v1.shape and len(s.hole) == len(F.f); off = (F.v - s.v1).mean(0) if same else np.zeros(3); hole = s.hole if same else s._in(); s.sockets = []; x = A([F.v[q][:, 0].mean() for q in F.f]) - off[0]      # off: where the model has put the head since
        for n, sd in (('socket.L', 1), ('socket.R', -1)):
            idx = [q for q, h, a in zip(F.f, hole, x) if h and a * sd > 0]
            if not idx: continue
            used = sorted({i for q in idx for i in q}); mp = {a: i for i, a in enumerate(used)}; p = geom.Part(n, F.v[used], [[mp[i] for i in q] for q in idx], F.uv[used], F.mat, texel=F.texel, kind='decal'); p.keys = {k: d[used] for k, d in F.keys.items() if np.abs(d[used]).max() > 1e-7}; s.sockets.append(p)
        F.f = [q for q, h in zip(F.f, hole) if not h]; used = sorted({i for q in F.f for i in q}); mp = {a: i for i, a in enumerate(used)}; F.f = [[mp[i] for i in q] for q in F.f]; F.v, F.uv = F.v[used], F.uv[used]; F.keys = {k: d[used] for k, d in F.keys.items()}
        if hasattr(F, 'mouthd'): F.mouthd = {k: d[used] for k, d in F.mouthd.items()}
        lash = _parts(s.pat['upper']); ink = next((c for p in lash if (c := s._colour(p)) is not None), paint._c(s.col['line'])); pl = [p for p in geom.PARTS.values() if p.mat == 'eye' and p not in _parts(s.pat['irises'])]; white = next((c for p in pl if (c := s._colour(p)) is not None), paint._c('#ffffff')); shade = white * [.90, .86, .92]
        home = lambda P: np.c_[np.abs(P[:, 0] - off[0]), P[:, 2] - off[2]]
        def wall(P, N, C): du, _, dl, _ = s._near(home(P)); C[:, :3] = np.where((du < dl)[:, None], ink, shade)
        if not any(str(w).startswith('socket') for who, _ in paint.LAYERS for w in (who if isinstance(who, (list, tuple)) else [who])): paint._add([p.name for p in s.sockets], wall)
        def under(P, N, C):
            e0, e1 = s.E.min(0), s.E.max(0); r = .12 * s.hm + .012 * s.U; I = np.where(((H := home(P))[:, 0] > e0[0] - r) & (H[:, 0] < e1[0] + r) & (H[:, 1] > e0[1]) & (H[:, 1] < e1[1] + r))[0]
            for i in range(0, len(I), 20000):
                J = I[i:i + 20000]; du, ju, dl, _ = s._near(H[J]); J = J[(du < r * np.clip(np.minimum(s.ta[ju], 1 - s.ta[ju]) / .15, .1, 1)) & (du < dl)]; mid = np.full(len(J), -9.)
                for p in lash:                                          # from the lid's edge up to the middle of the lash in front of it: turned, it never looks out on the other side
                    hi, lo = np.full(len(J), -9.), np.full(len(J), 9.)
                    for t in p.v[tris(p.f)][:, :, [0, 2]]:
                        for a, b in ((0, 1), (1, 2), (2, 0)):
                            q = (P[J, 0] - t[a, 0]) / (t[b, 0] - t[a, 0] + 1e-15); k = (q >= 0) & (q <= 1); z = t[a, 1] + q * (t[b, 1] - t[a, 1]); hi, lo = np.where(k, np.maximum(hi, z), hi), np.where(k, np.minimum(lo, z), lo)
                    mid = np.maximum(mid, np.where(hi > lo, (hi + lo) / 2, -9))
                C[J[P[J, 2] < mid], :3] = ink
        if lash: paint._add(F.name, under)
        s.hole = np.zeros(len(F.f), bool)                                # none of the shell's own faces lies in an eye any more

    def _keys(s):
        F = s.F; V = F.v; NV = np.zeros_like(V)
        for q in F.f: NV[q] += np.cross(V[q[1]] - V[q[0]], V[q[-1]] - V[q[0]])
        NV /= np.linalg.norm(NV, axis=1)[:, None] + 1e-12; xa = np.abs(V[:, 0])
        inside = _inpoly(xa, V[:, 2], s.E)
        near = (xa > s.x0 - s.mx * 1.2) & (xa < s.x1 + s.mx * 1.2) & (V[:, 2] < s.Us.max() + s.bu) & (V[:, 2] > s.Ls.min() - s.bd)
        mfront = near & ((NV[:, 1] * s.fs > .15) | inside); s.mfront = mfront
        s.lids = _parts(s.pat['upper']) + _parts(s.pat['lower']) + _parts(s.pat['crease']); brows = _parts(s.pat['brows']); irs = _parts(s.pat['irises'])
        role = {p.name: r for r in ('upper', 'lower', 'crease') for p in _parts(s.pat[r])}
        bx = [np.abs(p.v[:, 0]) for p in brows]; b0, b1 = (min(b.min() for b in bx), max(b.max() for b in bx)) if bx else (0, 1)
        mo = s.m if s.mouth else None
        for p in geom.PARTS.values(): p.keys = {}
        s.mouthd = {}; s.y0 = {}; s.sunk = {}
        ep = [p for p in geom.PARTS.values() if p.mat == 'eye']; s.eyes = bool(ep)
        if ep:                                                          # the eye plates and irises, as one surface to stay in front of
            o = 0; VV, TT = [], []
            for p in ep: VV.append(p.v); TT.append(tris(p.f) + o); o += len(p.v)
            s.eyeV, s.eyeT = np.vstack(VV), np.vstack(TT)
        ALL = {**PRESETS, **({n: dict(mouth=(n, 1.)) for n in s.shapes} if mo else {})}; s.all = list(ALL)
        for name, R in ALL.items():
            sides = (R['side'],) if 'side' in R else (1, -1)
            def eyes(X, fn):
                d = np.zeros(len(X))
                for sd in sides:
                    k = np.sign(X[:, 0]) == sd; d[k] = fn(X[k], sd)
                return d
            if 'eye' in R:
                kind = R['eye']; m = mfront.copy(); Tk0 = tris(F.f)
                d = np.zeros_like(V); D2 = s._skin(kind, V, m, sides); d[:, 0], d[:, 2] = D2[:, 0], D2[:, 1]
                if kind in ('close', 'joy', 'relax', 'angry', 'sad') and s.eyes:   # skin drawn over the opening passes in front of the eye
                    mv = m & (np.hypot(d[:, 0], d[:, 2]) > 1e-6); P2 = (V + d)[mv][:, [0, 2]]
                    ye = front(P2, s.eyeV, s.eyeT, .14 * s.hm); ok = ~np.isnan(ye); idx = np.where(mv)[0][ok]
                    d[idx, 1] = np.minimum(V[idx, 1], ye[ok] - 2 * s.clear) - V[idx, 1]
                    d = s._ahead(V, d, Tk0[m[Tk0].all(1)], dense(s.eyeV, s.eyeT), moved=True)
                F.keys[name] = d; Tk = tris(F.f); Vk = V + d; NK = np.zeros_like(Vk)
                for q in F.f: NK[q] += np.cross(Vk[q[1]] - Vk[q[0]], Vk[q[-1]] - Vk[q[0]])
                NK /= np.linalg.norm(NK, axis=1)[:, None] + 1e-12; s.NVk = NK * (-1 if np.median(NK[s.mfront][:, 1]) > 0 else 1)   # pointing out of the face
                for p in s.lids:
                    r = role[p.name]; e = np.zeros_like(p.v)                # the lid line rides the lid edge; crease and lower lines their skin
                    E2 = s._skin(kind, p.v, np.ones(len(p.v), bool), sides) if r == 'crease' else np.zeros((len(p.v), 2))
                    if r != 'crease':
                        for sd in sides:
                            k = np.sign(p.v[:, 0]) == sd
                            if k.any(): E2[k] = s._edge(kind, p.v[k][:, [0, 2]] * [sd, 1], r) * [sd, 1]
                    e[:, 0], e[:, 2] = E2[:, 0], E2[:, 1]
                    h = .14 * s.hm
                    if p.name not in s.y0: s.y0[p.name] = front(p.v[:, [0, 2]], V, Tk, h)
                    y1 = front((p.v + e)[:, [0, 2]], Vk, Tk, h); y0 = s.y0[p.name]; ok0 = ~np.isnan(y0); ok = ~np.isnan(y1)
                    gap = np.where(ok0, np.maximum(y0 - p.v[:, 1], s.clear), s.clear)      # its rest distance in front of the skin, at least `clear`
                    Y = np.where(ok, np.minimum(p.v[:, 1], y1 - gap), p.v[:, 1]); cap = 3 * np.hypot(e[:, 0], e[:, 2]) + .08 * s.hm
                    e[:, 1] = np.clip(Y - p.v[:, 1], -cap, cap)                # no jumps at the face's silhouette
                    P3 = p.v + e; near_ = np.linalg.norm(P3[:, None] - Vk[None, s.mfront], axis=2); j = near_.argmin(1); Sv = Vk[s.mfront][j]; Sn = s.NVk[s.mfront][j]
                    sd = np.einsum('ij,ij->i', P3 - Sv, Sn); mine = np.isin(np.sign(p.v[:, 0]), sides); push = mine & (sd < s.clear) & (near_.min(1) < .1 * s.hm)
                    e[push] += (s.clear - sd[push])[:, None] * Sn[push]           # out along the skin's normal, wherever the skin faces
                    yp = drop((p.v + e)[:, [0, 2]], Vk, Tk); fix = mine & ~np.isnan(yp) & ((p.v + e)[:, 1] > yp - s.clear)
                    e[fix, 1] = yp[fix] - s.clear - p.v[fix, 1]                 # never inside its own skin, cap or not
                    if mine.any() and np.abs(e).max() > 1e-7: e = s._ahead(p.v, e, tris(p.f), dense(Vk, Tk[s.mfront[Tk].all(1)]))
                    p.keys[name] = e; Y = (p.v + e)[:, 1]; sk = ~np.isnan(yp) & (Y > yp + 5e-5)
                    if sk.any():
                        s.sunk[name] = s.sunk.get(name, 0) + int(sk.sum())
                        for i in np.where(sk)[0][:3]: print(f'NOTE Expr: {name}: {p.name} point ({p.v[i, 0]:.4f}, {p.v[i, 2]:.4f}) ends behind the skin')
            if 'brow' in R:
                for p in brows:
                    t_ = lambda X, sd: np.clip((X[:, 0] * sd - b0) / max(b1 - b0, 1e-9), 0, 1); d = np.zeros_like(p.v); d[:, 2] = eyes(p.v, lambda X, sd: s._brow(R['brow'], X[:, 0] * sd, b0, b1)); d[:, 0] = eyes(p.v, lambda X, sd: -sd * .16 * s.hm * (1 - t_(X, sd)) if R['brow'] == 'knit' else 0 * X[:, 0])
                    y0_ = front(p.v[:, [0, 2]], *s.face0, .1 * s.hm); y1_ = front((p.v + d)[:, [0, 2]], *s.face0, .1 * s.hm); d[:, 1] = np.where(np.isnan(y0_) | np.isnan(y1_), 0, y1_ - y0_); p.keys[name] = d      # along the skin of her brow
            if 'mouth' in R and mo and R['mouth'][0] in s.shapes:
                n_, amt = R['mouth']; d = s._mouth(n_, amt); F.keys[name] = F.keys.get(name, np.zeros_like(V)) + d; s.mouthd[name] = d; P0, P1 = s._strips(None), s._strips(n_)
                for q, (rows, dp) in P1.items():
                    X1 = np.vstack([np.c_[r[:, 0], s._deep(r, dp, s.low.get(n_, 0.)), r[:, 1]] for r in rows]); s.strip[q].keys[name] = (X1 - s.strip[q].v) * amt
            if 'shrink' in R:
                for p in irs:
                    pl = geom.PARTS.get(getattr(p, 'on', '') or other_plate(p.name)); c_ = (p.v.max(0) + p.v.min(0)) / 2; X = p.v + (c_ - p.v) * (1 - R['shrink']); X[:, 1] = p.v[:, 1]
                    if pl is not None: y = front(X[:, [0, 2]], pl.v, tris(pl.f), 2.5 * getattr(p, 'h', .002)); X[:, 1] = np.where(np.isnan(y), p.v[:, 1], y) - 2 * getattr(p, 'lift', .001)      # a small disc on a bent plate: its whole face in front
                    p.keys[name] = X - p.v
            if 'look' in R:
                for p in irs:
                    pl = geom.PARTS.get(getattr(p, 'on', '') or other_plate(p.name))
                    if pl is None: continue
                    r = (np.ptp(p.v[:, 0]) / 2, np.ptp(p.v[:, 2]) / 2); X = p.v.copy(); X[:, 0] += R['look'][0] * .32 * r[0]; X[:, 2] += R['look'][1] * .22 * r[1]
                    y = front(X[:, [0, 2]], pl.v, tris(pl.f), getattr(p, 'h', .002)); y = np.where(np.isnan(y), p.v[:, 1] + getattr(p, 'lift', .001), y)
                    X[:, 1] = y - getattr(p, 'lift', .001); p.keys[name] = X - p.v
        for k, R in ALL.items():                                           # lids that open wider: the wall's far end stays on the plate, or one looks past it into her head
            if R.get('eye') in ('wide', 'shock'): F.keys[k][sorted(s.back)] = 0
        so = F.keys.get('surprised', 0 * V) - s.mouthd.get('surprised', 0 * V); F.keys['swapOpen'] = so * 1.06
        for p in geom.PARTS.values():
            p.keys = {k: d for k, d in p.keys.items() if np.abs(d).max() > 1e-7}

    def _split(s):
        """The mouth's own parts, cut from the face along its rings (same vertices, same keys): mouth_lips (the face's paint
        at the mouth texture's finer texel, and the drawn line) and mouth_in, the pocket behind the lip loop in one colour,
        so the colour changes exactly at the opening's edge and no skin shows inside it."""
        F = s.F; nk = s.nlips; inner = s.m['inner']; n = len(F.f); V, UV, K, MD, FF = F.v, F.uv, F.keys, s.mouthd, F.f
        ink = s.m['ink']; groups = [(None, list(range(nk))), ('mouth_lips', [i for i in range(nk, n) if i not in inner and i not in ink]), ('mouth_ink', sorted(ink)), ('mouth_in', sorted(inner))]
        for name, idx in groups:
            used = sorted({v for i in idx for v in FF[i]}); mp = np.full(len(V), -1); mp[used] = np.arange(len(used))
            f = [[int(mp[v]) for v in FF[i]] for i in idx]; keys = {k: d[used] for k, d in K.items()}; md = {k: d[used] for k, d in MD.items()}
            if name is None: F.v, F.uv, F.f, F.keys, F.mouthd = V[used], UV[used], f, keys, md; continue
            p = geom.Part(name, V[used], f, UV[used], 'mouth', sym=name, texel=1.0, kind='pocket' if name == 'mouth_in' else 'solid')      # a pocket lies folded shut at rest: that is no crumpled mesh
            p.keys = {k: d for k, d in keys.items() if np.abs(d).max() > 1e-7}; p.mouthd = md
            if name == 'mouth_lips': p.paint_as = F.name
        s.mouthp = [geom.PARTS[q] for q in ('mouth_lips', 'mouth_ink', 'mouth_in')] + list(s.strip.values())

    def _deep(s, P, d, low=0.): y = drop(s._unjaw(P, low), *s.front0); return np.where(np.isnan(y), np.nanmean(y), y) + d * s.U
    def _inner(s):
        """Teeth, tongue and their ink lines: strips behind the lips, folded away behind the closed mouth's line."""
        s.strip = {}
        for q, (rows, dp) in s._strips(None).items():
            n = len(rows[0]); V = np.vstack([np.c_[r[:, 0], (lambda y: (y + y[::-1]) / 2)(s._deep(r, dp)), r[:, 1]] for r in rows]); F = [[(a + 1) * n + j, (a + 1) * n + j + 1, a * n + j + 1, a * n + j] for a in range(len(rows) - 1) for j in range(n - 1)]      # facing the viewer: folded flat at rest, nothing else can tell
            p = geom.Part(q, V, F, np.stack([np.tile(np.linspace(0, 1, n), len(rows)), np.repeat(np.linspace(0, 1, len(rows)), n)], 1) * .004, 'mouth', texel=1.0, kind='decal'); p.sym = q; p.thin = True; s.strip[q] = p; p.keys = {}

    # ------------------------------------------------------------- the swap face: decals whose cells are baked later
    def _decal(s, name, mat, box, surf, nx, nz):
        x0, z0, x1, z1 = box; g = np.stack(np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(z0, z1, nz + 1)), -1).reshape(-1, 2)
        y = _fill(drop(g, *surf), (nz + 1, nx + 1)) - s.lift; V = np.c_[g[:, 0], y, g[:, 1]]; F = []
        for i in range(nz):
            for j in range(nx): a = i * (nx + 1) + j; F.append([a, a + 1, a + nx + 2, a + nx + 1])
        u = (g[:, 0] - x0) / (x1 - x0); v = (g[:, 1] - z0) / (z1 - z0); UV = np.c_[u / GRID[0], 1 - (1 - v) / GRID[1]]
        p = geom.Part(name, V, F, UV, mat, texel=1.0, kind='decal'); p.box = box; p.atlas = True; return geom._front(p)

    def _decals(s):
        F = s.F; T = tris(F.f); s.decals = []
        pts = [p.v + d for p in s.lids for n in ('blink', 'happy', 'surprised', 'angry', 'sad', 'relaxed') for d in [p.keys.get(n, 0 * p.v)]]
        L = np.vstack([q[q[:, 0] > 0] for q in pts + [np.c_[s.E[:, 0], 0 * s.E[:, 0], s.E[:, 1]]]]); m = .14 * s.hm
        box = (max(L[:, 0].min() - m, 1e-4), L[:, 2].min() - m, L[:, 0].max() + m, L[:, 2].max() + m)
        closed = F.v + F.keys.get('blink', 0 * F.v); s.decals.append(s._decal('eyecell.L', 'eyecell', box, (closed, T), 16, 11)); s.edge = {'eyecell': m}; s.decals.append(s.decals[0].mirror())
        if s.mouth:
            mo = s.m; D = np.zeros(len(F.v), bool)
            for n in {c[1] for c in MOUTH_CELLS if c[1]}: D |= np.abs(s.mouthd.get(n, 0 * F.v)).max(1) > 2e-5
            P = F.v[D]; m = .15 * mo['w']; x1 = np.abs(P[:, 0]).max() + m if len(P) else 1.9 * mo['w']
            s.edge['mouthcell'] = m; box = (-x1, P[:, 2].min() - m if len(P) else mo['cz'] - 1.5 * mo['w'], x1, P[:, 2].max() + m if len(P) else mo['cz'] + mo['w'])
            d = s._decal('mouthcell', 'mouthcell', box, (F.v, T), 18, 14); d.sym = 'mouthcell'; s.decals.append(d); ys = front(d.v[:, [0, 2]], F.v, T, .6 * (box[2] - box[0]) / 18); d.v[:, 1] = np.where(np.isnan(ys), d.v[:, 1], ys - s.lift)      # in front of every facet under it
            G = d.v.reshape(15, 19, 3); G[..., 1] = (G[..., 1] + G[:, ::-1, 1]) / 2; d.v = G.reshape(-1, 3)

    def _paint(s):
        if not s.mouth: return
        c = s.col
        for q, k in (('mouth_ink', 'line'), ('mouth_in', 'inside'), ('tongue', 'tongue'), ('teeth', 'teeth'), ('teeth_low', 'teeth'), ('ink_a', 'line'), ('ink_b', 'line'), ('ink_c', 'line')): paint.fill(q, c[k])

    # ------------------------------------------------------------- after the textures: the cells
    def bake(s, tex, px0=4200):
        out = {}; px0 = px0 / geom.SCALE['face']                          # a small face on a tall body has the same pixels as a large one
        for d in s.decals:
            if d.name.endswith('.R'): continue
            cells = EYE_CELLS if d.mat == 'eyecell' else MOUTH_CELLS; x0, z0, x1, z1 = d.box; px = px0
            W = max(32, int((x1 - x0) * px)); H = max(32, int((z1 - z0) * px))
            src = [s.F] + (s.sockets + s.lids if d.mat == 'eyecell' else s.mouthp)
            img = np.zeros((H * GRID[1], W * GRID[0], 4))
            for i, (nm, pre, amt) in enumerate(cells):
                kd = lambda p: (p.mouthd.get(pre, 0 * p.v) if hasattr(p, 'mouthd') else p.keys.get(pre, 0 * p.v)) if d.mat == 'mouthcell' else p.keys.get(pre, 0 * p.v)
                parts = [(p, p.v + amt * kd(p) if pre else p.v) for p in src]
                col, dep, who, fid = _raster(parts, d.box, W, H, tex, ss_=2)
                a = (who >= 0).astype(float)
                if d.mat == 'eyecell':                                 # the socket: the plate and iris show through
                    hol = (who >= 1) & (who <= len(s.sockets)); a[hol] = 0; op = a > 0
                    for _ in range(round(4 * px * geom.SCALE['face'] / 4200)):              # but the lid skin reaches 2 px (at 4200 a unit) into it: seen at an angle, the real
                        g = op.copy()                                  # lid rim behind the cell would show as a sliver at the edge
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)): g |= np.roll(op, (dy, dx), (0, 1))
                        op = g & (op | hol)
                    a[op & hol] = 1
                yy, xx = np.indices(a.shape); e = np.minimum.reduce([xx, yy, a.shape[1] - 1 - xx, a.shape[0] - 1 - yy])
                a = a * np.clip(e / (.6 * s.edge[d.mat] * px * 2), 0, 1)   # the border is plain skin: fade it, so where the face curves away from the decal its edge never shows past the cheek
                col = (col * a[..., None]).reshape(H, 2, W, 2, 3).sum((1, 3)); a = a.reshape(H, 2, W, 2).sum((1, 3)); col = col / np.maximum(a, 1e-9)[..., None]; a = a / 4
                done = a > .02
                for _ in range(8):                                     # bleed colour into the clear pixels: no dark fringe when filtered
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        sh = np.roll(done, (dy, dx), (0, 1)) & ~done; col[sh] = np.roll(col, (dy, dx), (0, 1))[sh]; done |= sh
                r, c_ = divmod(i, GRID[0]); img[r * H:(r + 1) * H, c_ * W:(c_ + 1) * W] = np.dstack([col, a])[::-1]
            out[d.mat] = img
        return out

def other_plate(n): return 'eye' + n[n.index('.'):] if '.' in n else 'eye'

def _raster(parts, box, W, H, tex, ss_=1):
    """Front view of parts [(part, verts)] over box at W x H (times ss_): colour from each part's painted texture,
    depth (y) and which part (-1: nothing). Rows run bottom to top."""
    x0, z0, x1, z1 = box; W, H = W * ss_, H * ss_; dep = np.full((H, W), np.inf); col = np.zeros((H, W, 3)); who = np.full((H, W), -1); fid = np.full((H, W), -1)
    sx, sz = W / (x1 - x0), H / (z1 - z0)
    for pi, (p, V) in enumerate(parts):
        I = tex[p.mat]; S = I.shape[0]
        for fi, (q, c) in enumerate(zip(p.f, p.corner)):
            for a, b, e in [(0, i, i + 1) for i in range(1, len(q) - 1)]:
                P = V[[q[a], q[b], q[e]]]; t = np.c_[(P[:, 0] - x0) * sx, (P[:, 2] - z0) * sz]
                lo = np.floor(t.min(0)).astype(int).clip(0); hi = np.ceil(t.max(0)).astype(int) + 1; hi = np.minimum(hi, [W, H])
                if (hi <= lo).any(): continue
                gx, gy = np.meshgrid(np.arange(lo[0], hi[0]) + .5, np.arange(lo[1], hi[1]) + .5); d0, d1 = t[1] - t[0], t[2] - t[0]; D = d0[0] * d1[1] - d0[1] * d1[0]
                if abs(D) < 1e-12: continue
                w1 = ((gx - t[0, 0]) * d1[1] - (gy - t[0, 1]) * d1[0]) / D; w2 = (d0[0] * (gy - t[0, 1]) - d0[1] * (gx - t[0, 0])) / D; w0 = 1 - w1 - w2
                m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
                if not m.any(): continue
                y = w0 * P[0, 1] + w1 * P[1, 1] + w2 * P[2, 1]; Y, X = gy[m].astype(int), gx[m].astype(int); z = y[m]; k = z < dep[Y, X]
                if not k.any(): continue
                Y, X = Y[k], X[k]; uv = (w0[m][k, None] * c[a] + w1[m][k, None] * c[b] + w2[m][k, None] * c[e])
                r_ = np.clip(((1 - uv[:, 1]) * S).astype(int), 0, S - 1); c2 = np.clip((uv[:, 0] * S).astype(int), 0, S - 1)
                dep[Y, X] = z[k]; col[Y, X] = I[r_, c2, :3]; who[Y, X] = pi; fid[Y, X] = fi
    return col, dep, who, fid

def finish():
    s = STATE.get('expr')
    if not s: return None
    n = lambda P: sum(len(q) - 2 for p in P if p.mat not in ('eyecell', 'mouthcell') for q in p.f)
    n0 = n(geom.PARTS.values()); r = s.finish(); n1 = n(geom.PARTS.values()); s._socket(); own = n(s.sockets)
    return dict(r, tris=own + max(n1 - n0, n(p for p in geom.PARTS.values() if p.mat == 'mouth')))      # tris: the kit's own mouth and sockets: what it added, or its parts where the model had cut rings for them already

def bake(tex):
    s = STATE.get('expr')
    return s.bake(tex) if s else {}

def reset(): STATE.clear()
