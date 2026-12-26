"""What sits on a shoulder, on cloth: a snail, a bird, a doll. It rides on top.

Hung on the collarbone it stays where the shoulder was, and a wide sleeve that rises with the arm swallows it; hung on the cloth under it, it tips over with the sleeve. So it gets one bone of its own, laid over the whole clip like a cape (mantle.py LAID), last of all:
it goes with the spot of cloth it sat on, stands nearly as upright as her chest does (LEAN of the cloth's turn), and is lifted until nothing of its foot is deeper in any cloth than it was made.
  found   small solid things said to go with a collarbone (`on:leftShoulder`) that stand on a wide sleeve or a cape and touch it with their foot only (a shoulder plate lies on it all over: that is armour)"""
import numpy as np
LEAN = .3; SMALL = .16; TOUCH = .012; OVER = .06                          # share of the cloth's own turn; largest size (body heights); how near is on it; how far above its foot cloth is still looked for
def nrm(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

def found(s):
    from mq import sort
    soft = list(s.sheets) + list(s.mantle.get('parts', ())); out = []; left = [n for n, k in s.kind.items() if k in ('on:leftShoulder', 'on:rightShoulder')]
    while left and soft:
        g = [left.pop(0)]
        for a in g: more = [b for b in left if s.kind[b] == s.kind[g[0]] and sort.KD(s.V(a)).query(s.V(b))[0].min() < .006]; g += more; left = [b for b in left if b not in more]
        D = np.vstack([s.sorted.D[n] for n in g]); C = np.vstack([s.sorted.D[n] for n in soft]); d, j = sort.KD(C).query(D); on = d < TOUCH
        if np.ptp(D, 0).max() < SMALL and on.any() and (d < .005).mean() < .3 and D[on][:, 2].mean() < D[:, 2].mean() and C[j[on]][:, 2].mean() < D[:, 2].mean() - .2 * np.ptp(D[:, 2]): out.append(g)
    return out

def bones(s):
    """Before the armature is built, once the wide sleeves and the capes are known."""
    from mathutils import Vector
    s.riders = {}
    for i, g in enumerate(found(s)):
        X = np.vstack([s.V(n) for n in g]); low = X[X[:, 2] < X[:, 2].min() + .25 * np.ptp(X[:, 2])].mean(0); b = f'rider{i + 1}'; s.add(b, Vector(low), Vector(low) + Vector((0, 0, .03)), 'upperChest', Vector((0, -1, 0))); s.riders[b] = g; s.chains[b] = [b]; print(f'NOTE {", ".join(g)}: rides on the cloth under it')
def weigh(s):
    for b, g in s.riders.items():
        for n in g: s.weights[n] = ([b], np.ones((len(s.V(n)), 1)))

def lay(arm, info, Ms, R, loop, clip):
    """-> [the bones, their keys against the parent], what to say (as mantle.lay)"""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from scipy.spatial import cKDTree
    from mq import mantle
    H = info.get('riders') or {}; n = len(Ms); B = arm.data.bones; names = [b.name for b in B]; bi = {b: i for i, b in enumerate(names)}; S = Ms @ np.linalg.inv(R)[None]; i = np.arange(n); pv, nx = ((i - 1) % n, (i + 1) % n) if loop else (np.maximum(i - 1, 0), np.minimum(i + 1, n - 1)); out, say = [], []; kinds = info.get('kinds') or {}
    def slow(X, k):
        for _ in range(k): X = .25 * X[pv] + .5 * X + .25 * X[nx]
        return X
    for b, g in H.items():
        P = np.vstack([[v.co[:] for v in bpy.data.objects[q].data.vertices] for q in g]); foot = P[P[:, 2] < P[:, 2].min() + .3 * np.ptp(P[:, 2])]; o0 = R[bi[b]][:3, 3]; V, X, F = [], [], []; k = 0
        for o in bpy.data.objects:
            if o.type != 'MESH' or o.get('face_mode') == 'swap' or info['classes'].get(o.name) not in ('cloth', 'sleeve', 'skirt', 'band') or kinds.get(o.name, '').split(':')[0] in ('on', 'over', 'span', 'tail'): continue
            v = np.array([q.co for q in o.data.vertices]); f = [p.vertices[:] for p in o.data.polygons[int(o.get('lined', 0)):]]; near = cKDTree(foot).query(v)[0] < .16
            if not near.any(): continue
            V.append(v); X.append(mantle.skinned(v, mantle.table(o, bi), S)); F += [tuple(q + k for q in p) for p in f if near[list(p)].any()]; k += len(v)
        V, X = np.vstack(V), np.concatenate(X); used = np.unique([q for p in F for q in p]); d = cKDTree(foot).query(V[used])[0]; h = np.linalg.norm(V[used] - o0, axis=1); w = np.exp(-(h / max(.018, h.min() * 1.3)) ** 2) * (d < .05); at = used[w > .02]; w = w[w > .02]; w = w / w.sum()
        ch = S[:, bi['upperChest'], :3, :3]; T = mantle.rigid(V[at], X[at], w, ch)[:, :3, :3]; q = np.einsum('fji,fjk->fik', ch, T); ax = .5 * np.stack([q[:, 2, 1] - q[:, 1, 2], q[:, 0, 2] - q[:, 2, 0], q[:, 1, 0] - q[:, 0, 1]], 1); an = np.arctan2(np.linalg.norm(ax, axis=1), (np.trace(q, axis1=1, axis2=2) - 1) / 2); ax = slow(nrm(ax) * an[:, None], 6) * LEAN      # its turn against her chest, a part of it
        a = np.linalg.norm(ax, axis=1)[:, None, None] + 1e-12; K = np.zeros((n, 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]; K -= K.transpose(0, 2, 1); K = K / a; Q = ch @ (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K)
        c0 = w @ V[at]; c = np.einsum('v,vfi->fi', w, X[at]); base = Ms[:, bi['upperChest'], :3, 3]; c = base + slow(c - base, 3); pos = c + np.einsum('fij,j->fi', Q, o0 - c0)
        def sunk(Y, f=None):
            t = BVHTree.FromPolygons((V if f is None else X[:, f]).tolist(), F); r = np.full(len(Y), -1.)
            for j, y in enumerate(Y):
                z = t.ray_cast(Vector(y) + Vector((0, 0, OVER)), Vector((0, 0, -1)), OVER + .02)
                if z[0] is not None: r[j] = OVER - z[3]
            return r
        was = np.maximum(sunk(foot), 0) + .0005; up = np.zeros(n)
        for f in range(n): up[f] = max(0., float((sunk(pos[f] + (foot - o0) @ Q[f].T, f) - was).max()))
        first = up.max(); m = up
        for _ in range(2): m = np.maximum(m, np.maximum(m[pv], m[nx]))
        up = np.maximum(slow(m, 3), up); pos[:, 2] += up; G = np.tile(np.eye(4), (n, 1, 1)); G[:, :3, :3] = Q @ R[bi[b]][:3, :3]; G[:, :3, 3] = pos; p = bi[B[b].parent.name]; out.append(np.linalg.inv(np.linalg.inv(R[p]) @ R[bi[b]])[None] @ np.linalg.inv(Ms[:, p]) @ G)
        say.append(f'NOTE {clip}: {g[0]} rides on the cloth under it, lifted by up to {first * 1000:.0f} mm, its spot up to {np.linalg.norm(c - np.einsum("fij,j->fi", S[:, p, :3], np.r_[c0, 1]), axis=1).max() * 1000:.0f} mm from where her chest would have it')
    return (list(H), np.stack(out, 1)), say
