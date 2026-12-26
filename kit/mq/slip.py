"""A garment that has slipped off a shoulder: its armhole lies out on the upper arm, and goes where that place on the arm goes.

An armhole on the shoulder is the trunk's: the arm turns inside it. One that lies a third of the way to the elbow and is still sewn to collarbone and trunk stands still while the arm swings, and the arm leaves it:
back over the edge with a hand on her hip, the sleeve bunched in front, its seam torn into rags. So the cloth round such an edge hangs on a few bones of its own (leftSlip1Helper ..), spread over it. Each goes with the trunk
and with its place on the arm by its share, turns with where the arm points and never rolls with it, and stays off what lies under the garment, arm, back and breast: between her shoulder blade and the arm an edge would run straight through the arm's back.
They follow from the pose alone (drive, called by motion.helpers): the same in a clip, a still pose and a game that knows the bones. The sleeve is sewn to the same (rig.sewn_on).
  bones   which side has slipped (the top of its armhole more than OFF of the way to the elbow), and the bones
  weigh   the garment's share of them, before the sleeves are sewn on
  join    any wide sleeve, slipped or not: its edge laid just under the edge of the garment's armhole, where fitting the two to her figure had left a few millimetres of skin between them
  trim    after everything is mounted: a collar or band that runs along that edge goes with the edge, not with the loose cloth beyond it"""
import json, math
import numpy as np
OFF = .2; FULL = .12; WIDE = 1.; K = 18; EDGE = 11; TURN = .8; GAP = .004; SKIN = 220                # how far round the armhole's top (in upper arms) all goes with the arm, how far from there the trunk has it back; bones a side, and how many of them along the edge; their share of the way the arm points; how far off what lies under it; points that say where that is
def ease(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)

def top_of(X, a, e):
    """The points of an armhole that lie over the arm, and how far along it they are (0 shoulder joint, 1 elbow)."""
    d = e - a; L = np.linalg.norm(d); d = d / L; up = np.array([0, 0, 1.]) - d * d[2]; up /= np.linalg.norm(up); v = X - a; h = v @ up; q = h > h.max() - .25 * np.ptp(h); return q, float(np.median(v[q] @ d) / L)

def bones(s):
    from mathutils import Vector
    from scipy.spatial import cKDTree
    s.slipped = {}; s.slip_say = {}
    for n, sh in s.sheets.items():
        sd = sh['side']; a, e = (np.array(v) for v in s.bones[sd + 'UpperArm'][:2]); X = s.V(n)[sh['pins']]; ln = np.linalg.norm(e - a)
        if len(X) < 8 or not s.tops(): continue
        q, u = top_of(X, a, e)
        if not OFF < u < 1: continue
        d_ = dict(top=X[q], a=a, ax=(e - a) / ln, size=float(ln), on=[min(s.tops(), key=lambda t: cKDTree(s.V(t)).query(X)[0].mean())]); Z = np.vstack([X] + [s.V(t) for t in d_['on']]); Z = Z[much(d_, Z) > .06]
        rim = np.vstack([X] + [V[np.concatenate([a_ for a_, _ in L])] for V, L in (edges(s, t) for t in d_['on']) if L]); rim = rim[much(d_, rim) > .3]; P = [X[q][np.linalg.norm(X[q] - X[q].mean(0), axis=1).argmin()]]
        for C, m in ((rim, EDGE), (Z, K)):                              # most of them along the edge: a line of cloth across an arm needs them close, or it cuts the corner through it
            while len(P) < min(m, len(Z)): P.append(C[np.linalg.norm(C[:, None] - np.array(P)[None], axis=2).min(1).argmax()])
        P = np.array(P); f = much(d_, P)
        d_.update(P=P, bones=[f'{sd}Slip{i + 1}Helper' for i in range(len(P))]); s.slipped[n] = d_
        for b, p, g in zip(d_['bones'], P, f): s.add(b, Vector(p), Vector(p) + Vector((0, 0, .02)), sd + ('UpperArm' if g > .5 else 'Shoulder'), Vector((0, -1, 0))); s.slip_say[b] = [float(g), float(u)]
        print(f'NOTE {n}: slipped off her shoulder, its armhole lies {u:.2f} of the way to the elbow: {len(P)} bones along it')

def tell(s):
    """What drive needs to know, on the bones themselves."""
    for b, v in s.slip_say.items(): s.arm.data.bones[b]['slip'] = v

def lies_on(s, d_, sd):
    """Points of what lies under it (her skin, a top under this one): where, which way is out, the two bones that carry each."""
    from scipy.spatial import cKDTree
    Q, N, C = [], [], []; par = lambda b: s.parent[b] if b.endswith(('Helper', 'Soft')) and s.parent.get(b) else b; near = cKDTree(np.vstack([s.V(t) for t in d_['on']] + [d_['top']]))
    for t, c in s.cls.items():
        if t in d_['on'] or t not in s.weights or c not in ('skin', 'cloth') or t.startswith('hand') or s.kind.get(t, '').split(':')[0] in ('on', 'over', 'span', 'tail'): continue
        me = s.ob[t].data; X = s.V(t); M = np.array([v.normal for v in me.vertices]); names, W = s.weights[t]; W = np.asarray(W); inner = near.query(X)[0] < .1
        g = abs(X[:, 0]) > .1 * abs(d_['a'][0]); g &= (X[:, 0] * d_['a'][0] > 0) & inner
        for i in np.flatnonzero(g):
            w = {}
            for k in np.argsort(-W[i])[:4]: w[par(names[k])] = w.get(par(names[k]), 0) + float(W[i, k])
            w = sorted(w.items(), key=lambda x: -x[1])[:2]; Q.append(X[i]); N.append(M[i]); C.append((w[0][0], w[-1][0], w[0][1] / (sum(x[1] for x in w) if len(w) > 1 else w[0][1])))
    if not Q: return
    Q, N = np.array(Q), np.array(N); out = np.array([1.] * len(Q)); T = cKDTree(Q); r, j = T.query(Q, k=min(12, len(Q)))
    out = np.max(np.einsum('vkj,vj->vk', Q[j] - Q[:, None], N) * (np.einsum('vkj,vj->vk', N[j], N) > .5), 1) < .004; Q, N, C = Q[out], N[out], [c for c, o in zip(C, out) if o]      # only the outermost of several layers
    at = [int(near.query(Q)[0].argmin())]; D = np.linalg.norm(Q - Q[at[0]], axis=1)
    while len(at) < min(SKIN, len(Q)): at.append(int(D.argmax())); D = np.minimum(D, np.linalg.norm(Q - Q[at[-1]], axis=1))
    B = sorted({b for i in at for b in C[i][:2]}); s.arm.data.bones[sd + 'Shoulder']['slip_on'] = json.dumps([B, [[*np.round(Q[i], 4).tolist(), *np.round(N[i], 3).tolist(), B.index(C[i][0]), B.index(C[i][1]), round(C[i][2], 3)] for i in at]])

def off(p, n, Q, N, soft=.006):
    """How far a point is off that surface, and which way is out there: over the nearest of its points, evenly, so that nothing jumps. Not those that look the other way (n: the way the cloth itself looks)."""
    r = np.linalg.norm(Q - p, axis=1) + .05 * np.clip(.3 - N @ n, 0, 1); w = np.exp(-(r - r.min()) / soft) + 1e-12; w /= w.sum(); m = w @ N; m /= np.linalg.norm(m) + 1e-9; return float(w @ ((p - Q) * N).sum(1)), m

SEEN = {}
def drive(arm, sd, delta, rest_dir):
    from mathutils import Matrix, Quaternion, Vector
    P = arm.pose.bones; L = [b for b in P if b.name.startswith(sd + 'Slip')]
    if not L: return
    up = P[sd + 'UpperArm']; sk = lambda pb: pb.matrix @ pb.bone.matrix_local.inverted(); S, U = sk(P[sd + 'Shoulder']), sk(up); qa = delta(arm, sd + 'Shoulder'); d0 = rest_dir(arm, sd + 'UpperArm'); swing = (qa @ d0).rotation_difference(delta(arm, sd + 'UpperArm') @ d0); a0 = up.bone.head_local; ln = up.bone.length
    say = arm.data.bones[sd + 'Shoulder'].get('slip_on')
    if say:
        if say not in SEEN:
            names, T = json.loads(say); T = np.array(T); at = {}
            for b in L: x = np.array(b.bone.head_local); at[b.name] = (n := off(x, np.zeros(3), T[:, :3], T[:, 3:6])[1]), off(x, n, T[:, :3], T[:, 3:6])[0]
            SEEN[say] = names, T, at
        names, T, at = SEEN[say]; M = np.array([sk(P[b]) for b in names]); i, j, k = T[:, 6].astype(int), T[:, 7].astype(int), T[:, 8, None]; h = np.c_[T[:, :3], np.ones(len(T))]; mv = lambda M_, x: np.einsum('vij,vj->vi', M_, x)[:, :3]
        Q = mv(M[i], h) * k + mv(M[j], h) * (1 - k); N = mv(M[i][:, :3, :3], T[:, 3:6]) * k + mv(M[j][:, :3, :3], T[:, 3:6]) * (1 - k); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    for pb in L:
        g, u0 = pb.bone['slip'][:2]; p0 = pb.bone.head_local; t0 = (p0 - a0).dot(d0); on = a0 + d0 * max(t0, u0 * ln); q = Quaternion().slerp(swing, TURN * g * g) @ qa      # what lies nearer the chest than the edge goes with the edge's place on the arm, not round the joint
        p = (S @ p0).lerp(U @ on + q @ (p0 - on), g)
        if say:                                                         # out of her, on the side it lay on
            n0, h0 = at[pb.name]; n = np.array(q @ Vector(n0)); x = np.array(p); need = min(max(h0, 0) + .25 * GAP, GAP + .002)
            for _ in range(4): h, m = off(x, n, Q, N); x = x + m * max(0., need - h)
            p = Vector(x)
        pb.matrix = Matrix.LocRotScale(p, q @ pb.bone.matrix_local.to_quaternion(), None)

def owners(o):
    """The bone each point of a garment followed most before its edge got bones of its own; none where it does not hang on them (a sleeve on her other side has had its own share since)."""
    w = json.loads(o.get('slip_was') or '[]'); k = {g.index for g in o.vertex_groups if 'Slip' in g.name}
    return [b if any(g.group in k and g.weight > .02 for g in v.groups) else None for b, v in zip(w, o.data.vertices)] if len(w) == len(o.data.vertices) else None

def much(d_, X):
    """How much of each point goes with the slipped edge."""
    from scipy.spatial import cKDTree
    f = ease(1 - (cKDTree(d_['top']).query(X)[0] / d_['size'] - FULL) / (WIDE - FULL)); mid = abs(d_['top'][:, 0]).min(); g = np.sign(d_['top'][:, 0].mean()); f = f * ease((X[:, 0] * g + .25 * mid) / (.9 * mid))      # never past her middle
    up = np.array([0, 0, 1.]) - d_['ax'] * d_['ax'][2]; h = (X - d_['a']) @ (up / np.linalg.norm(up)) / d_['size']; t = np.clip((X - d_['a']) @ d_['ax'], 0, d_['size']); w = np.linalg.norm(X - d_['a'] - t[:, None] * d_['ax'], axis=1) / d_['size']; return f * ease((h + .75) / .65) * ease((.85 - w) / .5)      # and what lies under the arm is her flank's, what lies on her breast is the breast's

def carried(d_, X):
    """Points x bones: on the four bones nearest, fading out where the trunk has the cloth back."""
    from mq import sleeve
    return sleeve.weights(np.linalg.norm(X[:, None] - d_['P'][None], axis=2)) * ease(much(d_, X) / .2)[:, None]

def give(names, W, bones, F):
    """F: points x these bones; what is left stays as it was."""
    names = list(names); W = W / (W.sum(1, keepdims=True) + 1e-12) * (1 - F.sum(1, keepdims=True)); return names + list(bones), np.hstack([W, F])

def weigh(s):
    for n, d_ in s.slipped.items():
        lies_on(s, d_, s.sheets[n]['side'])
        for t in d_['on']:
            if 'slip_was' not in s.ob[t]: names, W = s.weights[t]; s.ob[t]['slip_was'] = json.dumps([names[k] for k in np.asarray(W).argmax(1)])
            s.weights[t] = give(*s.weights[t], d_['bones'], carried(d_, s.V(t)))

def trim(s):
    from scipy.spatial import cKDTree
    for n, d_ in s.slipped.items():
        sh = s.sheets[n]; P = s.V(n)[sh['pins']]; names, W = s.weights[n]; R = W[sh['pins']]
        for t, k in s.kind.items():
            X = s.V(t)
            for g in d_['on']:
                if k == 'over:' + g: w = json.loads(s.ob[g]['slip_was']); s.ob[t]['slip_was'] = json.dumps([w[i] for i in cKDTree(s.V(g)).query(X)[1]])
            if k != 'over:' + n: continue
            s.ob[t]['slip_was'] = json.dumps([sh['side'] + 'Shoulder'] * len(X)); d, j = cKDTree(P).query(X, k=3)
            if np.percentile(d[:, 0], 90) > .035: continue
            g = 1 / (d + .002) ** 2; s.weights[t] = (list(names), np.einsum('vk,vkb->vb', g / g.sum(1, keepdims=True), R[j]))

# ---------------------------------------------------------------- one seam
def edges(s, t):
    """The open edges of a garment: [(corners a, corners b)] loop by loop, and its points."""
    from mq import sleeve
    V = s.V(t); return V, [(np.array(L), np.array(L[1:] + L[:1])) for L in sleeve.loops_of([list(p.vertices) for p in s.ob[t].data.polygons]) if len(L) > 5]

def onto(X, A, B):
    """For every point the nearest place on the segments A-B: which, how far along, how far off."""
    d = B - A; k = np.clip(np.einsum('vsi,si->vs', X[:, None] - A[None], d) / np.maximum((d * d).sum(1), 1e-12), 0, 1); r = np.linalg.norm(X[:, None] - A[None] - k[..., None] * d[None], axis=2); j = r.argmin(1); i = np.arange(len(X)); return j, k[i, j], r[i, j]

def under(s, t, Q, D, inward, tuck=.005, deep=.0012):
    # a little way in from the edge and under the cloth: two edges end to end open into a slit wherever two bones share them, and where the garment's edge has a notch between two points of the sleeve's
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    tree = lambda n: BVHTree.FromPolygons([tuple(v.co) for v in s.ob[n].data.vertices], [list(p.vertices) for p in s.ob[n].data.polygons]); T, S = tree(t), tree('body'); out = []
    for q, d in zip(Q, D):
        q = Vector(q); n = T.find_nearest(q)[1]; e = n.cross(Vector(d)).normalized(); e = e if e.dot(Vector(inward)) > 0 else -e; q = q + e * tuck      # square to the edge, towards the trunk
        c, n, _, _ = T.find_nearest(q); q = c - n * deep; k, m, _, _ = S.find_nearest(q); h = (q - k).dot(m); out.append(np.array(q + m * max(0, .0008 - h) if h > -.01 else q))      # never under her skin
    return np.array(out)

def join(s, n, X, F, hole, most=.015, reach=.035):
    """X, the sleeve's cloth, with its open end on the armhole's edge where that lies all along within `most`; the cloth behind it eases into it."""
    from scipy.sparse.csgraph import dijkstra
    from mq import sleeve
    best = None; H = np.array(sorted(hole), int); a_, e_ = (np.array(v) for v in s.bones[('left' if X[:, 0].mean() > 0 else 'right') + 'UpperArm'][:2]); inward = a_ - e_
    for t in s.tops() if len(H) > 7 else []:
        V, L = edges(s, t)
        for a, b in L:
            j, k, r = onto(X[H], V[a], V[b])
            if r.max() < most and (best is None or r.mean() < best[0]):
                Q, D = V[a][j] + k[:, None] * (V[b] - V[a])[j], (V[b] - V[a])[j]; at = {int(h): i for i, h in enumerate(H)}; ring = np.array(sorted({tuple(sorted((at[f[i]], at[f[i - 1]]))) for f in np.asarray(F).tolist() for i in range(len(f)) if f[i] in at and f[i - 1] in at})); taken = set()
                for _ in range(len(H) // 2):                            # a corner of the armhole that lies between two points of the sleeve's edge gets one of its own: cut off, it is a hole
                    gap = onto(V[a], Q[ring[:, 0]], Q[ring[:, 1]])[2]; gap[(gap > 1.6 * most) | np.isin(np.arange(len(a)), list(taken))] = 0; i = int(gap.argmax())
                    if gap[i] < .0015: break
                    d = np.linalg.norm(Q - V[a][i], axis=1); w = int(d.argmin()); taken.add(i); Q[w] = V[a][i]; D[w] = V[b][i] - V[a][i - 1]
                best = r.mean(), under(s, t, Q, D, inward)
    if best is None or best[0] < 5e-4: return X
    go = best[1] - X[H]; d = dijkstra(sleeve.graph(X, F)[2], directed=False, indices=H); near = d.min(0); f = ease(1 - np.where(np.isfinite(near), near, 9) / reach); Y = X + go[d.argmin(0)] * f[:, None]; Y[H] = best[1]
    if not hasattr(s, 'unjoined'): s.unjoined = {}
    s.unjoined[n] = s.V(n)                                                  # rig.armholes measures the seam on it: that an edge was tidied must not move her weights, nor with them the hull her arms keep clear of
    me = s.ob[n].data; m = len(X); D = Y - X
    for i in range(m): me.vertices[i].co = Y[i]; me.vertices[i + m].co = np.array(me.vertices[i + m].co) + D[i]
    me.update(); print(f'NOTE {n}: its edge laid on the armhole, {best[0] * 1000:.0f} mm on average'); return Y

def seams(s):
    """What sewn_on asks: for a point that lies on a garment's open edge the two corners it lies between and their shares."""
    E = []
    for t in s.tops():
        V, L = edges(s, t)
        if L: a, b = (np.concatenate([q[i] for q in L]) for i in (0, 1)); E.append((t, a, b, V[a], V[b]))
    def at(x):
        for t, a, b, A, B in E:
            j, k, r = onto(np.array(x)[None], A, B)
            if r[0] < .008: w = {}; [w.__setitem__(n, w.get(n, 0) + v * g) for i, g in ((a[j[0]], 1 - k[0]), (b[j[0]], k[0])) for n, v in zip(s.weights[t][0], s.weights[t][1][i]) if v * g > 0]; return w
    return at
