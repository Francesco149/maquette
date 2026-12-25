"""What cut.py (a finished character taken apart) and wear.py (a look put together) share: a run read with its bones and weights, and the ways a thing made for one body is carried to another.

Clothes were once moved from body to body point by point, each point pushed off the skin for itself: stripes tore, a card crumpled. Here the SPACE round the body is bent instead (Field): where the donor's skin has to go two fingers
out to become the frame's, everything that lies there goes along, shirt, button and trim by the same way. What must keep its shape (stiff) then takes the one place, turn and size that comes nearest to where its points were sent."""
import bpy, json, math, fnmatch, functools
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
        s.bones = bones; s.V, s.F, s.W, s.own = V, F, W, own; s.main = [max(w, key=lambda t: t[1])[0] for w in W]; s.reg = A([region(b) for b in s.main]); s.E = A(sorted({(min(a, b), max(a, b)) for f in F for a, b in zip(f, f[1:] + f[:1])}))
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

def girdle(skin, n=56, step=.012):
    """Both legs and the hips in one smooth round, slice by slice: what a skirt lies on. It hangs over the gap between the thighs, it does not go in."""
    from scipy.spatial import ConvexHull
    P = D_dense(skin.V, [f for f in skin.F if all(skin.reg[i] in ('trunk', 'leg.L', 'leg.R') for i in f)]); z0, z1 = np.percentile(skin.V[skin.reg == 'leg.L'][:, 2], 8), skin.bones['spine'][1][2]; Z = np.arange(z0, z1, step); a = np.arange(n) * 2 * math.pi / n; U = np.stack([np.sin(a), -np.cos(a)], 1); V, rows = [], 0
    for z in Z:
        Q = P[abs(P[:, 2] - z) < step * .8][:, :2]
        if len(Q) < 12: continue
        H = ConvexHull(Q).equations; c = (Q.min(0) + Q.max(0)) / 2; t = -(H[:, :2] @ c + H[:, 2])[:, None] / np.where(H[:, :2] @ U.T > 1e-6, H[:, :2] @ U.T, np.nan); V.append(np.c_[c + U * np.nanmin(t, 0)[:, None], np.full(n, z)]); rows += 1
    return tree(np.vstack(V), [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(rows - 1) for j in range(n)])
def D_dense(V, F): return np.vstack([V[A(f)].T @ w for f in F for w in (np.full(len(f), 1 / len(f)), *np.eye(len(f)))]).reshape(-1, 3)

def body_part(blend, info):
    """The frame's body as a Part to make cloth on (drape, shell, sleeve): not built itself. u of its texture runs from the front to the back of each limb, the same on both sides, v along the bone."""
    from mq import geom
    with bpy.data.libraries.load(blend) as (a, b): names = [n for n in a.objects if n in info['parts']]; b.objects = list(names)
    obs = list(b.objects); V, F, W = [], [], []
    for o in obs: k = sum(map(len, V)); X = xyz(o); g = {x.index: x.name for x in o.vertex_groups}; V.append(X); F += [[i + k for i in p.vertices] for p in o.data.polygons]; W += [max(((q.weight, g[q.group]) for q in v.groups), default=(0, 'hips'))[1] for v in o.data.vertices]
    V = np.vstack(V); uv = np.zeros((len(V), 2)); B = {b: (A(h), A(t)) for b, (h, t) in info['bones'].items()}
    for b in {*W}:
        m = A([x == b for x in W]); h, t = B.get(b, B['hips']); d = t - h; l = np.linalg.norm(d); d = d / l; r = V[m] - h; al = r @ d; o_ = r - al[:, None] * d; n = np.linalg.norm(o_, axis=1); f = A([0, -1, 0]) - d * -d[1]; f /= np.linalg.norm(f); uv[m] = np.c_[np.arccos(np.clip(o_ @ f / np.maximum(n, 1e-9), -1, 1)) * np.median(n), (h @ [0, 0, 1]) + al * np.sign(d[2] or 1)]
    p = geom.Part('body', V, F, uv, 'body', add=False); p.arms = {i for i, x in enumerate(W) if region(x).startswith(('arm', 'hand'))}; p.legs = {i for i, x in enumerate(W) if region(x).startswith(('leg', 'foot'))}; p.sym = 'body'; p.joints = {j: (A(v['at']), v['r']) for j, v in info['joints'].items()}
    for o in obs: bpy.data.objects.remove(o)
    return p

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
    top = lambda B: B['leftUpperArm'][0][2]; sz = top(B1) / top(B0)       # the trunk and a skirt go by heights, floor to shoulders: where a hip joint sits under a wide skirt is anybody's guess, where the skirt sits is seen
    for b in ('hips', 'spine', 'chest', 'upperChest', 'skirt'):
        h0, h1 = (B[b if b != 'skirt' else 'hips'][0] * [1, 1, 0] for B in (B0, B1)); w = ratio(b) if b != 'skirt' else float(np.clip(ratio('hips'), .92, 1.08)); T[b] = (h0, h1, np.diag([w, w, sz]))
    for sd in ('left', 'right'):                                        # a finger is as thick as the hand is large
        k = np.linalg.norm(B1[sd + 'Hand'][1] - B1[sd + 'Hand'][0]) / np.linalg.norm(B0[sd + 'Hand'][1] - B0[sd + 'Hand'][0])
        for b in T:
            if b.startswith(sd) and any(f in b for f in D.FING): (h0, t0), (h1, t1) = B0[b], B1[b]; a = np.linalg.norm(t1 - h1) / max(np.linalg.norm(t0 - h0), 1e-6); T[b] = (h0, h1, D.frame(h1, t1) @ np.diag([k, a, k]) @ D.frame(h0, t0).T)
    return T

def across(P, W, bones, trees):
    """Where each point comes to lie on the frame's skin: straight out from the middle of its bone, by each bone that holds it (the nearest place on the skin is another thing: a full thigh laid on a slim one runs into the crotch)."""
    C = np.zeros_like(P); tot = np.zeros(len(P))
    for i, (p, ws) in enumerate(zip(P, W)):
        for b, w in ws:
            r = region(b); t = trees.get(r)
            if w < .12 or t is None or r in ('head',) or r.startswith(('hand', 'foot')) or b not in bones: continue
            h, e = bones[b]
            if r == 'trunk':
                if b.endswith('Shoulder'): continue
                a = A([0, h[1], p[2]])
            else: d = e - h; a = h + d * np.clip((p - h) @ d / (d @ d), .02, .98)
            v = p - a; n = np.linalg.norm(v)
            if n < 1e-5: continue
            q = t.ray_cast(Vector(a), Vector(v / n), n + .08)[0]
            if q is not None and np.linalg.norm(A(q) - p) < .09: C[i] += A(q) * w; tot[i] += w
    ok = tot > .3; return np.where(ok[:, None], C / np.maximum(tot, 1e-9)[:, None], P), ok

def onto(s_skin, d_skin, T, rounds=4):
    """The donor's skin laid on the frame's: where each of its points ends up, and how far that is from where the bones alone would put it."""
    P0 = D.warp(s_skin.V, s_skin.W, T); trees = {r: d_skin.near(r) for r in {*s_skin.reg}}; C, ok = across(P0, s_skin.W, d_skin.bones, trees); R = C - P0; i, j = s_skin.E.T
    for _ in range(12):                                                 # where no ray found skin, as its neighbours went
        S = np.zeros_like(R); c = np.zeros(len(R)); np.add.at(S, i, R[j] * ok[j][:, None]); np.add.at(S, j, R[i] * ok[i][:, None]); np.add.at(c, i, ok[j]); np.add.at(c, j, ok[i]); new = ~ok & (c > 0)
        if not new.any(): break
        R[new] = S[new] / c[new][:, None]; ok = ok | new
    P = P0 + s_skin.blur(R, 5)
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

def turn(X, Y):
    a, b = X.mean(0), Y.mean(0); U, S, Vt = np.linalg.svd((Y - b).T @ (X - a)); E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); return U @ E @ Vt, S * np.diag(E)
def rigid(X, Y, lo=.8, hi=1.25, by=None, most=25.):
    """One turn, size and place that brings X nearest to Y (Kabsch, Umeyama): how a stiff piece goes. by: where the bones alone would put X; a turn that differs from theirs by more than `most` degrees is an accident of a small flat thing (a card stood on its side), theirs is taken."""
    a, b = X.mean(0), Y.mean(0); R, S = turn(X, Y)
    if by is not None:
        R0, _ = turn(X, by)
        if np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1))) > most: R = R0; S = A([((Y - b) * ((X - a) @ R.T)).sum(), 0, 0])
    k = float(np.clip(S.sum() / (((X - a) ** 2).sum() + 1e-12), lo, hi))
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

def under(P0, P, n0, n, T0, X, F, wide=.035, back=.02, most=.004, rounds=4):
    """The other way round: points P of an inner cloth that lay under the outer one (tree T0, then) must lie under it now (its points X, faces F). A belt is a few long flat pieces: its own points may all be clear while the skirt stands through between them. n0, n: straight out from the skin at P0 and P. -> the outer cloth's points."""
    was = np.zeros(len(P0))
    for i, p in enumerate(P0):
        h = T0.ray_cast(Vector(p - n0[i] * back), Vector(n0[i]), 2 * back); was[i] = h[3] - back if h[0] is not None else -1
    ids = np.where(was > 0)[0]
    if not len(ids): return X
    X = X.copy()
    for _ in range(rounds):
        T = tree(X, F); need = np.zeros(len(ids))
        for k, i in enumerate(ids):
            h = T.ray_cast(Vector(P[i] - n[i] * back), Vector(n[i]), 2 * back)
            if h[0] is not None: need[k] = min(was[i] * .9, most) - (h[3] - back)
        q = need > 2e-4
        if not q.any(): break
        kd = cKDTree(P[ids[q]]); d, j = kd.query(X, k=min(12, int(q.sum()))); d, j = d.reshape(len(X), -1), j.reshape(len(X), -1); g = need[q][j] * smooth(1.25 * (1 - d / wide)); b = g.argmax(1); r = np.arange(len(X)); X = X + n[ids[q]][j[r, b]] * np.maximum(g[r, b], 0)[:, None]
    return X

def layers(X0, X, F, order, T0, T1, only=None, hard=()):
    """Garments of one body carried to another keep their order: what lay over a piece lies over it by as much (up to 4 mm), looked at from both sides; small things (a button, a buckle) go with the cloth they are on.
    X0, X: the points of each part before and now; F their faces; order: the item's layer, then how far off the skin; T0, T1: her skin before and now; only: how much each point may move; hard: numbers of the parts that are no cloth. -> new points, the furthest move."""
    X = list(X); d = [np.nan_to_num(closest(T0, x, .05)[2], nan=.05) for x in X0]; big = [i for i, x in enumerate(X0) if len(x) >= 24 and np.ptp(x, 0).max() > .08 and i not in hard]; gone = {}; far = 0.; T_ = {i: tree(X0[i], F[i]) for i in big}
    def over(i, j):
        """Which of two lies further out: by the item's layer, then where they meet (all in all a skirt stands further off her than the blouse over its waist)."""
        if order[i] != order[j]: return -1 if order[i] < order[j] else 1
        a, b = (d[p][~np.isnan(closest(T_[q], X0[p], .03)[2])] for p, q in ((i, j), (j, i))); a, b = (a, b) if min(len(a), len(b)) > 5 else (d[i], d[j]); return float(np.median(a) - np.median(b))
    big = sorted(big, key=functools.cmp_to_key(over))
    def joined(ids, P): k = np.cumsum([0] + [len(P[i]) for i in ids]); return tree(np.vstack([P[i] for i in ids]), [[a + k[n] for a in q] for n, i in enumerate(ids) for q in F[i]])
    def out(T, P): C, N, _ = closest(T, P, .2); v = P - C; l = np.linalg.norm(v, axis=1)[:, None]; v = np.where(l > 1e-3, v / np.maximum(l, 1e-9), N); return np.where((v * N).sum(1)[:, None] < 0, -v, v)
    n0, n1 = [out(T0, x) for x in X0], [out(T1, x) for x in X]
    for n, i in enumerate(big[1:], 1):
        d0 = np.nan_to_num(closest(joined(big[:n], X0), X0[i], .02)[2], nan=-1.); over = d0 > .0003; Y = X[i]; w = 0.
        if over.any(): Y, w = clear(X[i], [joined(big[:n], X)], np.where(over, np.minimum(d0 * .9, .004), -1.), reach=.02, wide=.02, only=None if only is None else only[i])
        box = lambda x: ((x > X0[i].min(0) - .01) & (x < X0[i].max(0) + .01)).all(1); near = [(j, m) for j in big[:n] if (m := box(X0[j])).any()]
        if near:
            Z = under(*(np.vstack([q[j][m] for j, m in near]) for q in (X0, X, n0, n1)), tree(X0[i], F[i]), Y, F[i])
            if only is not None: Z = Y + (Z - Y) * only[i][:, None]
            w = max(w, float(np.linalg.norm(Z - Y, axis=1).max())); Y = Z
        gone[i] = Y - X[i]; X[i] = Y; far = max(far, w)
    if gone:
        kd = cKDTree(np.vstack([X0[i] for i in big])); al = np.vstack([gone.get(i, 0 * X0[i]) for i in big])
        left = [i for i in range(len(X)) if i not in big]; trees = {i: cKDTree(X0[i]) for i in left}
        while left:                                                       # what touches moves as one: a card, its ring and the board behind it
            g = [left.pop(0)]
            for i in g: more = [j for j in left if trees[i].query(X0[j])[0].min() < .006]; g += more; left = [j for j in left if j not in more]
            m = al[kd.query(np.vstack([X0[i] for i in g]))[1]].mean(0)
            for i in g: X[i] = X[i] + m
    return X, far

# ------------------------------------------------------------ the head
class Skull:
    """The round every hairstyle sits on, worked out from a face's measures: its own front, back, top and bottom, and fuller at the shoulders than an ellipse (p over 2), so that no head goes to a point.
    The first one (up 1.86 and 1.44) was an egg: 3.7 face heights from chin to top for a chibi and 3.0 for a full-size head, where the finished cast's hair ends at 2.9; it pushed good hair up. Measure with outline.py before changing these."""
    def __init__(s, face, kind='chibi', wide=1.):
        W, H = face['W'], face['H']; c = dict(chibi=(1.125, 1.75, 1.19, 1.03, 1.24, 1.72, 1.9), full=(1.25, 1.50, 1.12, 1.05, 1.40, 1.14, 1.35))[kind]; s.p = dict(chibi=2.3, full=2.25)[kind]
        s.c = A([0, face['ny'] + c[0] * W, face['chin'] + c[1] * H]); s.r = A([c[2] * W * wide, c[3] * W * wide, c[4] * W * wide, c[5] * H, c[6] * H])      # wide: for a wider face
    def round(s, u):
        """How far out a direction lies, 1 on the surface: an ellipse going round, fuller going up."""
        h = np.hypot(u[:, 0], u[:, 1]); z = u[:, 2]; return np.where(z > 0, (h ** s.p + np.abs(z) ** s.p) ** (1 / s.p), np.hypot(h, z))
    def unit(s, X):
        """Points in the skull's own measure (length 1: on it)."""
        d = X - s.c; u = d / np.stack([np.full(len(X), s.r[0]), np.where(d[:, 1] < 0, s.r[1], s.r[2]), np.where(d[:, 2] > 0, s.r[3], s.r[4])], 1); return u * (s.round(u) / np.maximum(np.linalg.norm(u, axis=1), 1e-9))[:, None]
    def back(s, U):
        u = U * (np.linalg.norm(U, axis=1) / np.maximum(s.round(U), 1e-9))[:, None]; return s.c + u * np.stack([np.full(len(U), s.r[0]), np.where(U[:, 1] < 0, s.r[1], s.r[2]), np.where(U[:, 2] > 0, s.r[3], s.r[4])], 1)
    def lift(s, X, least=1.02, wide=.03, F=None):
        """Hair out of the skull, neighbours along with it. F, its faces: only where its outermost layer lies too deep, and all layers there by the same way; a root under a lock that is out already stays where it is."""
        if F is not None:
            U = s.unit(X); n = np.linalg.norm(U, axis=1); T = tree(U, F); out = n.copy()
            for i, u in enumerate(U):
                if n[i] < .3: out[i] = 9.; continue
                d = Vector(u / n[i]); h = T.ray_cast(d * 3., -d, 3.); out[i] = max(n[i], 3. - h[3]) if h[0] is not None else n[i]
            need = np.clip(least - out, 0, None); d, i = cKDTree(X).query(X, k=min(48, len(X))); f = smooth(1 - d / (3 * wide)); m = (need[i] * f).max(1); m = (m[i] * f).sum(1) / f.sum(1); k = np.where(out > least + .25, 0, np.maximum(need, m)); return s.back(U * ((n + k) / np.maximum(n, 1e-6))[:, None])
        for _ in range(3):
            U = s.unit(X); n = np.linalg.norm(U, axis=1); need = np.where(n > .72, np.clip(least - n, 0, None), 0)      # what lies deep inside is a root or a lining nobody sees
            if need.max(initial=0) < 1e-4: break
            d, i = cKDTree(X).query(X, k=min(32, len(X))); f = smooth(1 - d / (3 * wide)); k = np.where(n > .72, np.maximum(need, (need[i] * f).max(1)), 0); X = s.back(U * ((n + k) / np.maximum(n, 1e-6))[:, None])
        return X

def headfit(src, dst):
    """A face onto the frame's head: one size (chin to eye line), chin on chin, the ears' line on the ears' line."""
    a, b = src, dst; k = b['H'] / a['H']; e0, e1 = a['ny'] + .98 * a['W'], b['ny'] + .98 * b['W']
    return lambda X: np.stack([X[:, 0] * k, (X[:, 1] - e0) * k + e1, (X[:, 2] - a['chin']) * k + b['chin']], 1)

def hairfit(src, dst, skull):
    """Hair onto the frame's skull: in the size of her face, chin on chin, the ears' line on the ears' line; Skull.lift and wear.py see to the rest. -> function of points, .k its size."""
    f = headfit(src, dst); f.k = dst['H'] / src['H']; return f
