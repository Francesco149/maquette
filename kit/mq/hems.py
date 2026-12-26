"""A skirt goes over her legs with its cloth, not with its bones alone.
The columns of a skirt are kept off her legs as they hang and swing (motion.follow, clip.py Springs): there a leg is a few round rods, a wall two bones, and then the whole clip is made slow. What is left are places where the
thigh as it is made comes through between two columns, and the ribbed hem of a long hoodie, too short for its bones to feel a leg. So, once the clip's skirt is known:
  over()   clip.py: every frame's skirt is skinned as an engine will, and so are legs, shorts and hose under it. From outside, level, toward each point of the cloth: a leg met on the way stands out by that much. The columns that carry the point turn
           outward by what it lacks, as slow curves over the whole clip (no frame decides by itself), and all is looked at again.
  Out      the same look at any posed skirt, for anim_check.py: how far her legs stand out through it, and where.
What lies in front of the cloth as she was made (a slit's edge, a hem drawn in) is let be as deep as it was."""
import math, os
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
GAP = .0025; MOST = math.radians(50); ROUNDS = 12; FAR = .6                # cloth keeps this far off a leg (body heights); so far a column opens; looks; where a ray begins

def skirts(info, objs): return [o for o in objs if o.type == 'MESH' and info['classes'].get(o.name) == 'skirt' and o.name in (info.get('skirt') or {})]
def of(o): return {g.index: g.name for g in o.vertex_groups}
def under(info, objs):
    """What she has on her legs, skin and tight cloth, foot and shoe left out: [(object, its faces on the legs)]."""
    out = []
    for o in objs:
        if o.type != 'MESH' or not (info['classes'].get(o.name) == 'skin' or info['kinds'].get(o.name) == 'suit'): continue
        gi = of(o); leg = [bool(v.groups) and any(k in gi[max(v.groups, key=lambda g: g.weight).group] for k in ('UpperLeg', 'LowerLeg', 'Knee', 'ThighSoft')) for v in o.data.vertices]; F = [tuple(p.vertices) for p in o.data.polygons if all(leg[i] for i in p.vertices)]
        if F: out.append((o, F))
    return out

def points(o, top):
    """Places all over a skirt, below where it is tied: rows of (vertices, shares), as an index table and a weight table."""
    V = np.array([v.co for v in o.data.vertices]); R = [((i,), (1.,)) for i in range(len(V))]; E = {tuple(sorted(k)) for p in o.data.polygons for k in p.edge_keys}
    for a, b in E:
        if np.linalg.norm(V[a] - V[b]) > .012: R.append(((a, b), (.5, .5)))
    for p in o.data.polygons: q = tuple(p.vertices); R.append((q, (1. / len(q),) * len(q)))
    n = max(len(r[0]) for r in R); I = np.array([r[0] + (r[0][0],) * (n - len(r[0])) for r in R]); S = np.array([r[1] + (0.,) * (n - len(r[0])) for r in R]); X = (V[I] * S[..., None]).sum(1); k = X[:, 2] < top - .01; return I[k], S[k], X[k]

class Out:
    """How far her legs stand out through a skirt."""
    def __init__(s, o, info, legs, y0):
        s.o = o; s.I, s.S, X = points(o, info['skirt'][o.name]['top']); d = X * (1, 1, 0) - (0, y0, 0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        t = BVHTree.FromPolygons([v.co[:] for v in o.data.vertices], [tuple(p.vertices) for p in o.data.polygons]); h = [t.ray_cast(Vector(x + .001 * u), Vector(u), .5) for x, u in zip(X, d)]; r = (X * d).sum(1); k = np.array([(q[0] is None or q[3] < .004) and r[i] > r[(np.abs(X[:, 2] - X[i, 2]) < .012) & (np.linalg.norm((X - X[i]) - ((X - X[i]) @ u)[:, None] * u, axis=1) < .016) & ((X @ u) > 0)].max() - .012 for i, (q, u) in enumerate(zip(h, d))]); s.I, s.S, s.d, X = s.I[k], s.S[k], d[k], X[k]; s.X = X      # its outside: what hangs between her legs is no wall over them, nor is the bottom of a pleat
        s.free = None; s.free = np.maximum(s.look(X, legs, np.eye(3))[0], 0)
    def look(s, X, legs, turn):
        """X: its points now, legs: [(points, faces)] now, turn: how her hips are turned -> (how far each point lies behind the outside of a leg, beyond what it did at rest and with GAP to spare; where that leg's outside is)."""
        T = s.T = [BVHTree.FromPolygons(V.tolist(), F) for V, F in legs]; D = s.d @ np.asarray(turn).T; D[:, 2] = 0; D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-6); lo, hi = np.min([V.min(0) for V, _ in legs], 0) - GAP, np.max([V.max(0) for V, _ in legs], 0) + GAP
        out = np.full(len(X), -1.); at = np.array(X, float); side = np.array([[-1. * d[1], d[0]] for d in D]); mid = (lo + hi) / 2; half = (hi - lo) / 2; near = (X[:, 2] > lo[2]) & (X[:, 2] < hi[2]) & (np.abs(((X - mid)[:, :2] * side).sum(1)) < (np.abs(side) * half[:2]).sum(1))
        for i in np.flatnonzero(near):
            d = Vector(D[i]); p = Vector(X[i])
            for t in T:
                h = t.ray_cast(p + d * FAR, -d, FAR + GAP)
                if h[0] is not None and FAR - h[3] + GAP > out[i]: out[i] = FAR - h[3] + GAP; at[i] = h[0]
        return (out if s.free is None else np.where(out > 0, out - s.free, out)), at
    def now(s, V): return (V[s.I] * s.S[..., None]).sum(1)

def skin(o, bi):
    """Its weights as a table over the bones in bi, four to a point as an engine takes them."""
    gi = of(o); W = np.zeros((len(o.data.vertices), len(bi)))
    for v in o.data.vertices:
        for g in v.groups:
            if gi[g.group] in bi: W[v.index, bi[gi[g.group]]] += g.weight
    W[W < np.sort(W, 1)[:, -4:-3]] = 0; return W / np.maximum(W.sum(1, keepdims=True), 1e-9)
def worn(ws, o, bi):
    """The same of cloth that gives way to an arm (yield_.py), as it hangs before any arm presses it: the net it hangs on besides is set later, to the place this gives."""
    f = ws + '/out/yield.npz'
    if os.path.exists(f):
        D = np.load(f); N = [str(x) for x in D['parts']]
        if o.name in N and len(k := np.flatnonzero(D['part'] == N.index(o.name))) == len(o.data.vertices): W = np.zeros((len(k), len(bi))); W[:, [bi[str(b)] for b in D['names']]] = D['W0'][k]; return W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    return skin(o, bi)
def posed(V, W, M): T = np.einsum('ij,jkl->ikl', W, M); return np.einsum('ikl,il->ik', T[..., :3], V) + T[..., 3]

def over(C, c, REC, SIZE):
    """clip.py, once skirt and legs are known over the whole clip: REC, every bone's own turn frame by frame, gets the skirt's columns opened as far as her legs need."""
    objs = C.bpy.data.objects; G = skirts(C.RIGI, objs); L = under(C.RIGI, objs)
    if not G or not L: return
    bs = [b.name for b in C.B]; bi = {b: i for i, b in enumerate(bs)}; ri = [np.linalg.inv(np.array(b.matrix_local)) for b in C.B]; n = len(REC); M = np.zeros((n, len(bs), 3, 4)); Q = []; cols = {k: v for k, v in C.CH.items() if k.startswith('skirt')}; y0 = C.B['hips'].head_local.y
    legs = [(np.array([v.co for v in o.data.vertices]), worn(C.WS, o, bi), F) for o, F in L]; worst = [0., 0., 0]
    for f, r in enumerate(REC):
        for b, (q, l) in r.items(): p = C.P[b]; p.rotation_quaternion = q; p.location = l; p.scale = SIZE[f].get(b, (1., 1., 1.))
        C.upd(); M[f] = np.array([(np.array(C.P[b].matrix) @ ri[i])[:3] for i, b in enumerate(bs)]); Q.append({b: C.delta(b) for v in cols.values() for b in v} | {'hips': C.delta('hips')})
    LV = [[(posed(V, W, M[f]), F) for V, W, F in legs] for f in range(n)]; turn = [np.array(q['hips'].to_matrix()) for q in Q]
    for o in G:
        names = C.RIGI['skirt'][o.name]['chains']; N = len(names); s = Out(o, C.RIGI, [(V, F) for V, _, F in legs], y0); V = np.array([v.co for v in o.data.vertices]); W = worn(C.WS, o, bi); ch = [cols[k] for k in names]; A = np.zeros((n, 2 * N)); Wp = (W[s.I] * s.S[..., None]).sum(1)
        th = 2 * math.pi * np.arange(N) / N; way = np.stack([np.sin(th), -np.cos(th), 0 * th], 1); ids = np.array([[bi[b] for b in v[:2]] for v in ch]); H = np.array([[C.B[b].head_local[:] for b in v[:2]] for v in ch]); tail = np.array([C.B[v[0]].tail_local[:] for v in ch]); along = np.clip((s.d @ way.T), 0, 1)
        J = np.zeros((len(s.X), 2 * N))                                    # how far a point comes out when a column's upper or lower bone turns by a radian
        for k in range(N):
            w0, w1 = Wp[:, ids[k, 0]], Wp[:, ids[k, 1]]; J[:, 2 * k] = along[:, k] * (w0 * np.maximum(H[k, 0, 2] - s.X[:, 2], 0) + w1 * (H[k, 0, 2] - tail[k, 2])); J[:, 2 * k + 1] = along[:, k] * w1 * np.maximum(H[k, 1, 2] - s.X[:, 2], 0)
        J2 = np.maximum((J ** 2).sum(1), 2e-5); near = np.sqrt((J ** 2).sum(1)); near = np.clip(near / near.max() / .16 - .75, 0, 1)      # by the waistband a column has no hold on the cloth: a millimetre there would open all of it
        def opened(f, a):
            m = M[f].copy(); turns = {}
            for k in range(N):
                d = turn[f] @ way[k]; d[2] = 0; d /= max(np.linalg.norm(d), 1e-6); ax = Vector((d[1], -d[0], 0)); i0, i1 = ids[k]      # about the level line across it, its lower end outward
                for j, i in enumerate((i0, i1)):
                    q = C.Quaternion(ax, float(a[2 * k + j])); R = np.array(q.to_matrix()); h = M[f][i][:, :3] @ H[k, j] + M[f][i][:, 3]; h1 = h if j == 0 else m[i0][:, :3] @ tail[k] + m[i0][:, 3] + h - (M[f][i0][:, :3] @ tail[k] + M[f][i0][:, 3]); m[i][:, :3] = R @ M[f][i][:, :3]; m[i][:, 3] = R @ (M[f][i][:, 3] - h) + h1; turns[ch[k][j]] = q
            return m, turns
        on = range(n)
        for r in range(ROUNDS):
            D = np.zeros_like(A); deep = np.zeros(n)
            for f in on:
                m, _ = opened(f, A[f]); X = s.now(posed(V, W, m)); x, _ = s.look(X, LV[f], turn[f]); need = np.maximum(x, 0) * near; deep[f] = need.max(); q = np.flatnonzero(need > 1e-4)
                for i in q[need[q] > .008]: need[i] = min(need[i], .004 + 1.3 * min(t.find_nearest(Vector(X[i]))[3] or 9. for t in s.T))      # level through a leg that slopes is a long way: a wall that turns gets out by the short one, and is asked again
                if not len(q): continue
                a = np.zeros(2 * N); Jq = J[q]
                for _ in range(20): v = np.maximum(need[q] - Jq @ a, 0) / J2[q]; a += .6 * (v[:, None] * Jq).max(0)
                D[f] = np.minimum(a, .35)
            if r == 0: worst = max(worst, [float(deep.max()), 0., int(deep.argmax())])
            if deep.max() < GAP * .7: break
            if r == ROUNDS - 1: break
            A = A + D
            for j in (0, 1): B_ = A[:, j::2]; A[:, j::2] = np.maximum(B_, .35 * np.maximum(np.roll(B_, 1, 1), np.roll(B_, -1, 1)))      # its neighbours come along a little
            A = np.clip(C.slow(c, A, HOLD=2, EASE=1.4) if len(A) > 4 else A, 0, MOST)
        if A.max() < 1e-3: continue
        print(f'NOTE {c.name}: {o.name} opened over her legs, up to {math.degrees(A.max()):.0f} deg: they stood out through it by up to {worst[0] * 1000:.0f} mm (frame {worst[2] + 1}), now {max(0., deep.max() - GAP) * 1000:.1f}')
        for f, rec in enumerate(REC):
            _, t = opened(f, A[f])
            for k in range(N):
                up = Q[f]['hips']
                for j, b in enumerate(ch[k][:2]): rl = C.B[b].matrix_local.to_3x3().to_quaternion(); q = t[b] @ Q[f][b]; rec[b] = (rl.inverted() @ up.inverted() @ q @ rl, rec[b][1]); up = q
