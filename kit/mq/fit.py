"""What cut.py (a finished character taken apart) and wear.py (a look put together) share: a run read with its bones and weights, and the ways a thing made for one body is carried to another.

Clothes were once moved from body to body point by point, each point pushed off the skin for itself: stripes tore, a card crumpled. Here the SPACE round the body is bent instead (Field): where the donor's skin has to go two fingers
out to become the frame's, everything that lies there goes along, shirt, button and trim by the same way. What must keep its shape (stiff) then takes the one place, turn and size that comes nearest to where its points were sent."""
import bpy, json, math, fnmatch
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mq import deps                                                      # SciPy, where Blender has none
from scipy.spatial import cKDTree
from mq import dress as D
A = np.array
REGION = (('hand', ('Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little')), ('arm', ('UpperArm', 'LowerArm')), ('foot', ('Foot', 'Toes')), ('leg', ('UpperLeg', 'LowerLeg')))
def region(b):
    """trunk, or arm hand leg foot with its side: what may be fitted to what."""
    for k, w in REGION:
        if any(x in b for x in w): return k + ('.L' if b.startswith('left') else '.R')
    return 'head' if b in ('head', 'hair') else 'trunk'
def match(n, pats): return any(fnmatch.fnmatch(n, p) for p in pats)
def smooth(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)

class Run:
    """A finished character or a frame: parts as modelled (ob), bones, and for each part a dict of weights by bone name (fingers kept, helpers, chains and soft parts folded into the bone they hang on)."""
    def __init__(s, ws):
        s.dir = ws + '/out'; s.info = json.load(open(s.dir + '/build.json')); s.rig = json.load(open(s.dir + '/rig.json')); s.cls = s.rig['classes']
        with bpy.data.libraries.load(s.dir + '/rig.blend') as (a, b): b.objects = list(a.objects)
        got = [o for o in b.objects if o]; arm = next(o for o in got if o.type == 'ARMATURE'); s.bones = {x.name: (A(x.head_local), A(x.tail_local)) for x in arm.data.bones}; up = {x.name: x.parent.name if x.parent else None for x in arm.data.bones}
        def fold(b):
            while b:
                if any(f in b for f in D.FING): return b
                f = D.fold(b)
                if f in ('hair', 'skirt') or f in s.bones and (f in D.TORSO or f[4:] in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand', 'UpperLeg', 'LowerLeg', 'Foot', 'Toes') or f[5:] in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand', 'UpperLeg', 'LowerLeg', 'Foot', 'Toes')): return f
                b = up.get(b)
            return 'hips'
        names = s.info['parts']; plain = lambda o: o.name if o.name in names else o.name.rsplit('.', 1)[0]; rigged = {}
        for o in got:
            if o.type != 'MESH': continue
            gi = {g.index: fold(g.name) for g in o.vertex_groups}; rigged[plain(o)] = (cKDTree(xyz(o)), [[(gi[g.group], g.weight) for g in v.groups] for v in o.data.vertices])
        for o in got: bpy.data.objects.remove(o)
        with bpy.data.libraries.load(s.dir + '/model.blend') as (a, b): b.objects = list(a.objects)
        s.ob = {plain(o): o for o in b.objects if o and o.type == 'MESH' and plain(o) in names}; s.W = {}
        for n, o in s.ob.items():
            if n in rigged and len(rigged[n][1]): kd, w = rigged[n]; s.W[n] = [w[i] or [('head', 1.)] for i in kd.query(xyz(o))[1]]
            else: s.W[n] = [[('head', 1.)]] * len(o.data.vertices)
        s.face = s.info.get('face') or {}
    def skin(s, pats=('body', 'hand.*')):
        """Her bare surface in one: points, faces, weights, and which part each came from."""
        V, F, W, own = [], [], [], []
        for n, o in s.ob.items():
            if match(n, pats): k = sum(map(len, V)); X = xyz(o); V.append(X); F += [[i + k for i in p.vertices] for p in o.data.polygons]; W += s.W[n]; own += [(n, i) for i in range(len(X))]
        return Skin(np.vstack(V), F, W, own, s.bones)

class Skin:
    def __init__(s, V, F, W, own, bones):
        s.V, s.F, s.W, s.own = V, F, W, own; s.main = [max(w, key=lambda t: t[1])[0] for w in W]; s.reg = A([region(b) for b in s.main]); s.E = A(sorted({(min(a, b), max(a, b)) for f in F for a, b in zip(f, f[1:] + f[:1])}))
        s.radius = {}
        for b in {*s.main}:
            m = A([x == b for x in s.main])
            if m.sum() > 5 and b in bones: s.radius[b] = float(np.median(D.seg_dist(V[m], *bones[b])))
    def blur(s, X, k):
        """Values on the points evened out along the surface, k times."""
        i, j = s.E.T; c = np.zeros(len(X)); np.add.at(c, i, 1); np.add.at(c, j, 1)
        for _ in range(k): S = np.zeros_like(X); np.add.at(S, i, X[j]); np.add.at(S, j, X[i]); X = (X + S / np.maximum(c, 1)[:, None]) / 2
        return X
    def near(s, reg):
        """The surface a point of region `reg` may be laid on: that region and what borders on it."""
        m = s.reg == reg; g = m.copy()
        for _ in range(3): i, j = s.E.T; h = g.copy(); h[i] |= g[j]; h[j] |= g[i]; g = h
        F = [f for f in s.F if g[f].all()]; return tree(s.V, F) if F else None
    def tree(s): return tree(s.V, s.F)

def xyz(o): X = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', X); return X.reshape(-1, 3).astype(float)
def tree(V, F): return BVHTree.FromPolygons([tuple(v) for v in V], [tuple(f) for f in F])
def closest(T, X, reach=1.):
    C, N, d = X.copy(), np.zeros_like(X), np.full(len(X), np.nan)
    for i, x in enumerate(X):
        co, n, _, _ = T.find_nearest(Vector(x), reach)
        if co is not None: C[i], N[i] = co, n; d[i] = (Vector(x) - co).dot(n)
    return C, N, d

# ------------------------------------------------------------ a body carried onto another
def carry(src, dst, s_skin, d_skin):
    """Bone to bone: {bone: (from, to, matrix)} from one run's skeleton to another's, limbs as thick as the other's."""
    B0, B1 = src.bones, dst.bones; ratio = lambda b: float(np.clip(d_skin.radius[b] / s_skin.radius[b], .5, 2.)) if b in s_skin.radius and b in d_skin.radius else 1.
    legs = (B1['leftUpperLeg'][0][2] - B1['leftFoot'][0][2]) / (B0['leftUpperLeg'][0][2] - B0['leftFoot'][0][2]); T = D.transforms({b: v for b, v in B0.items() if b in B1}, B1, ratio, legs=legs)
    for sd in ('left', 'right'):                                        # a finger is as thick as the hand is large
        k = np.linalg.norm(B1[sd + 'Hand'][1] - B1[sd + 'Hand'][0]) / np.linalg.norm(B0[sd + 'Hand'][1] - B0[sd + 'Hand'][0])
        for b in T:
            if b.startswith(sd) and any(f in b for f in D.FING): (h0, t0), (h1, t1) = B0[b], B1[b]; a = np.linalg.norm(t1 - h1) / max(np.linalg.norm(t0 - h0), 1e-6); T[b] = (h0, h1, D.frame(h1, t1) @ np.diag([k, a, k]) @ D.frame(h0, t0).T)
    return T

def onto(s_skin, d_skin, T, rounds=5):
    """The donor's skin laid on the frame's: where each of its points ends up, and how far that is from where the bones alone would put it."""
    P0 = D.warp(s_skin.V, s_skin.W, T); P = P0.copy(); trees = {r: d_skin.near(r) for r in {*s_skin.reg}}
    for k in range(rounds):
        R = np.zeros_like(P)
        for r, t in trees.items():
            m = np.where(s_skin.reg == r)[0]
            if t is None or r.startswith('hand'): continue                # hands: finger by finger, by the bones alone
            C, _, _ = closest(t, P[m]); R[m] = C - P[m]
        P = P + s_skin.blur(R, 6 if k < rounds - 1 else 2)
    return P, P - P0

class Field:
    """The bend of the space round a body: known at the points of its skin, taken between them from the nearest ones that move with the same bones; it fades with the distance (a skirt's hem goes by the hips)."""
    def __init__(s, skin, R, fade=.14):
        s.kd = cKDTree(skin.V); s.R = R; s.fade = fade; s.b = sorted({b for w in skin.W for b, _ in w}); s.i = {b: i for i, b in enumerate(s.b)}; s.w = s.mat(skin.W)
    def mat(s, W):
        M = np.zeros((len(W), len(s.b)))
        for i, w in enumerate(W):
            for b, x in w:
                for c, k in (('hips', .4), ('leftUpperLeg', .3), ('rightUpperLeg', .3)) if b == 'skirt' else ((b, 1.),):
                    if c in s.i: M[i, s.i[c]] += x * k
        return M
    def at(s, X, W, k=40):
        d, i = s.kd.query(X, k=min(k, len(s.R))); h = .008 + .7 * d[:, :1]; sim = np.minimum(s.mat(W)[:, None, :], s.w[i]).sum(2); w = np.exp(-(d / h) ** 2) * (sim ** 2 + .003)
        return (w[..., None] * s.R[i]).sum(1) / (w.sum(1)[:, None] + 1e-12) * np.exp(-(d[:, :1] / s.fade) ** 2)

def rigid(X, Y, lo=.8, hi=1.25):
    """One turn, size and place that brings X nearest to Y (Kabsch, Umeyama): how a stiff piece goes."""
    a, b = X.mean(0), Y.mean(0); U, S, Vt = np.linalg.svd((Y - b).T @ (X - a)); E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ E @ Vt; k = float(np.clip((S * np.diag(E)).sum() / (((X - a) ** 2).sum() + 1e-12), lo, hi))
    return lambda Q: (Q - a) @ (k * R).T + b

def clear(V, trees, gap, reach=.05, wide=.018, rounds=4, only=None, stay=None):
    """A thing kept outside other surfaces: where a point lies inside or nearer than gap, it and what is round it go out together (by the largest need nearby, fading over `wide`), so a lock or a hem moves whole. -> points, how far the furthest went."""
    V = V.copy(); V0 = V.copy(); kd = cKDTree(V); d, i = kd.query(V, k=min(48, len(V))); f = smooth(1 - d / (3 * wide))
    for _ in range(rounds):
        M = np.zeros_like(V); any_ = False
        for T in trees:
            C, N, s = closest(T, V, reach); need = np.where(np.isnan(s), 0, np.clip(gap - s, 0, reach)); need = need if only is None else need * only
            if need.max(initial=0) < 1e-5: continue
            any_ = True; m = N * need[:, None]; n = need[i] * f; j = n.argmax(1); r = np.arange(len(V)); near = m[i[r, j]] * f[r, j][:, None]; avg = (near[i] * f[..., None]).sum(1) / f.sum(1)[:, None]; own = np.linalg.norm(m, axis=1) > np.linalg.norm(avg, axis=1); M += np.where(own[:, None], m, avg)
        if not any_: break
        V = V + (M if stay is None else M * (1 - stay)[:, None])
    return V, float(np.linalg.norm(V - V0, axis=1).max(initial=0))

# ------------------------------------------------------------ the head
class Skull:
    """The round every hairstyle sits on, worked out from a face's measures: an egg with its own front, back, top and bottom, under the hairline of any face so placed."""
    def __init__(s, face, kind='chibi'):
        W, H = face['W'], face['H']; c = dict(chibi=(1.125, 1.816, 1.12, 1.03, 1.24, 1.86, 1.9), full=(1.25, 1.553, 1.12, 1.05, 1.37, 1.44, 1.35))[kind]
        s.c = A([0, face['ny'] + c[0] * W, face['chin'] + c[1] * H]); s.r = A([c[2] * W, c[3] * W, c[4] * W, c[5] * H, c[6] * H])
    def unit(s, X):
        """Points in the egg's own measure (length 1: on it)."""
        d = X - s.c; return d / np.stack([np.full(len(X), s.r[0]), np.where(d[:, 1] < 0, s.r[1], s.r[2]), np.where(d[:, 2] > 0, s.r[3], s.r[4])], 1)
    def back(s, U): return s.c + U * np.stack([np.full(len(U), s.r[0]), np.where(U[:, 1] < 0, s.r[1], s.r[2]), np.where(U[:, 2] > 0, s.r[3], s.r[4])], 1)
    def lift(s, X, least=1.02, wide=.03):
        """Hair out of the egg, neighbours along with it."""
        for _ in range(3):
            U = s.unit(X); n = np.linalg.norm(U, axis=1); need = np.clip(least - n, 0, None)
            if need.max(initial=0) < 1e-4: break
            d, i = cKDTree(X).query(X, k=min(32, len(X))); f = smooth(1 - d / (3 * wide)); k = np.maximum(need, (need[i] * f).max(1)); X = s.back(U * ((n + k) / np.maximum(n, 1e-6))[:, None])
        return X

def headfit(src, dst):
    """A face onto the frame's head: one size (chin to eye line), chin on chin, the ears' line on the ears' line."""
    a, b = src, dst; k = b['H'] / a['H']; e0, e1 = a['ny'] + .98 * a['W'], b['ny'] + .98 * b['W']
    return lambda X: np.stack([X[:, 0] * k, (X[:, 1] - e0) * k + e1, (X[:, 2] - a['chin']) * k + b['chin']], 1)

def hairfit(X, src, dst, skull):
    """Hair onto the frame's skull: heights by chin and eye line; across, before and behind so that its inner side lies where the skull is (the donor may have no skull to go by). -> function of points."""
    k = dst['H'] / src['H']; z = lambda q: (q - src['chin']) * k + dst['chin']; c0 = src['ny'] + 1.14 * src['W']; W = src['W']; Z = z(X[:, 2]); band = (Z > dst['chin'] + .9 * dst['H']) & (Z < skull.c[2] + .55 * skull.r[3]); y = X[:, 1] - c0; x = abs(X[:, 0])
    level = np.sqrt(np.clip(1 - ((Z - skull.c[2]) / np.where(Z > skull.c[2], skull.r[3], skull.r[4])) ** 2, .05, 1))      # how wide the egg is at that height
    def side(m, v, r):
        if m.sum() < 8: return k
        return float(np.clip(r * 1.03 / np.percentile(v[m] / level[m], 12), .75 * k, 1.35 * k))
    kx = side(band & (abs(y) < .45 * W), x, skull.r[0]); kb = side(band & (y > .3 * W) & (x < .45 * W), y, skull.r[2]); kf = side(band & (y < -.3 * W) & (x < .45 * W), -y, skull.r[1]); kf = min(kf, 1.15 * kx); kb = min(max(kb, .85 * kx), 1.2 * kx)
    def f(P):
        q = P[:, 1] - c0; t = smooth(q / (.6 * W) + .5); return np.stack([P[:, 0] * kx, skull.c[1] + q * (kf * (1 - t) + kb * t), z(P[:, 2])], 1)
    f.k = (kx, kf, kb, k); return f
