"""Cloth that lies over the shoulders and is sewn to no sleeve: a short cape, a sailor collar, a wide collar worn off the shoulders. Trunk and arm carry it together.
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/mantle.py -- WORKSPACE CLIP          laid for the whole clip, after the wide sleeves -> CLIP.blend, out/anim/CLIP.mantle.npz

Carried by the trunk alone it lets every arm through; a blend of trunk and arm is better and still cuts through a bent shoulder. So, as with sleeves (steady.py) and hair (lies.py), the whole clip at once:
 1. every point starts where trunk and arm would carry it between them (`share`: whose skin lies under it, eased along the cloth);
 2. all frames together: threads to their length, off her skin, her other clothes and her sleeves as they are in that frame (each by itself: what lay on it at rest lies on it always), and every push is felt in the frames beside, so nothing jumps;
 3. bones spread over the cloth learn it (each point hangs on four), what they miss is asked for again.
Which pieces: found by where they lie (`found`); RIG = dict(mantle=['part', ...]) names them, mantle=[] is none. Last of all layers, because it lies on all of them: no sleeve and no arm keeps clear of it, it gives way to them."""
import json, os, sys
import numpy as np
K = 30; GAP = .0055; LINKS = 9; SWEEPS = 120; FAR = .05; MOST = .008; FALL = .0012; LEAN = .25          # bones for a whole cape (fewer for a small one); how far off what is under it; threads a point; sweeps over the clip; how deep a point may sit and still be brought out; the furthest in one sweep; how much a sweep lets hang what lies out over the arm
def nrm(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

# ---------------------------------------------------------------- the rig
def reach(X, a, e):
    """How far along the upper arm (0 shoulder joint, 1 elbow), and how far from its line."""
    a, e = np.array(a), np.array(e); d = e - a; t = (X - a) @ d / (d @ d); return t, np.linalg.norm(X - a - np.clip(t, 0, 1)[:, None] * d, axis=1)

def found(s):
    """Cloth on the trunk of which something lies out over both or one of the upper arms: past the joint, above or round the arm, near it. A bodice ends at the armhole, a jacket's body too."""
    said = s.conf.get('mantle')
    if said is not None: return [n for n in said if n in s.ob]
    out = []; b = s.bones
    for n, k in s.kind.items():
        if k != 'cloth': continue
        X = s.V(n); lo, hi = X[:, 2].min(), X[:, 2].max(); z = s.J['shoulder.L'].z; h = z - s.J['hip.L'].z
        if X[:, 0].min() > -.02 or X[:, 0].max() < .02 or lo < z - .75 * h or hi < z - .3 * h: continue              # a jacket or a dress goes down to the waist: its armhole is a seam
        over = pit = 0
        for sd, g in (('left', 1), ('right', -1)):
            a, e = (np.array(v) for v in b[sd + 'UpperArm'][:2]); L = np.linalg.norm(e - a); t, d = reach(X, a, e); over = max(over, float(((t > .12) & (d < .55 * L)).mean())); q = (X - a) / L
            pit += int(((abs(q[:, 1]) < .18) & (q[:, 2] < -.12) & (q[:, 2] > -1) & (q[:, 0] * g > -.75) & (q[:, 0] * g < .12)).sum())      # what passes through the armpit has armholes: a bodice, and it stays with the trunk
        if over > .035 and pit <= .01 * len(X): out.append(n)
    return out

def short(s, V, sx):
    """A sleeve that ends about the elbow has no bag to swing: it goes with its upper arm, stiff, and is laid by nobody."""
    sd = 'left' if sx == '.L' else 'right'; a, w = np.array(s.bones[sd + 'UpperArm'][0]), np.array(s.bones[sd + 'LowerArm'][1]); return bool(np.percentile((V - a) @ (w - a) / ((w - a) @ (w - a)), 97) < .62)

def sewn(s):
    """A short sleeve hangs whole on her blouse: all round the armhole it goes with the cloth it is sewn to, underneath too, and only then with the arm. Eased at the top alone (armholes), its lower half swung out with an arm laid back and stood before her armpit as a flap."""
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import dijkstra
    from mq import sleeve
    tops = s.tops()
    for n, d_ in s.sleeve.items():
        X = s.V(n)
        if d_['sheet'] or not tops or not short(s, X, d_['side']): continue
        t = min(tops, key=lambda q: np.sort(cKDTree(s.V(q)).query(X)[0])[:20].mean()); d, j = cKDTree(s.V(t)).query(X); at = d < .007
        if at.sum() < 8: continue
        far = cKDTree(X[at]).query(X)[0]; f = np.clip(1 - far / max(.6 * float(far.max()), 1e-4), 0, 1); f = f * f * (3 - 2 * f); names, W = s.weights[n]; tn, TW = s.weights[t]; al = list(dict.fromkeys(list(names) + list(tn))); A = np.zeros((len(X), len(al))); B = np.zeros_like(A)
        A[:, [al.index(b) for b in names]] = W / np.maximum(W.sum(1, keepdims=True), 1e-9); k = cKDTree(s.V(t)).query(X, k=4); g = 1 / (k[0] + .003) ** 2; g /= g.sum(1, keepdims=True); B[:, [al.index(b) for b in tn]] = np.einsum('vk,vkb->vb', g, (TW / np.maximum(TW.sum(1, keepdims=True), 1e-9))[k[1]])
        c = s.cuffs.get(n)
        if c is None: s.weights[n] = (al, s.smooth(n, A * (1 - f)[:, None] + B * f[:, None], 4, keep=at)); continue
        P, w, E, l = welded(X, s.tri(n)); G = graph(P, E, l); D = np.stack([np.nan_to_num(dijkstra(G, directed=False, indices=int(np.linalg.norm(P - np.array(s.bones[b][0]), axis=1).argmin())), posinf=9) for b in c['bones']], 1)[w]      # now: a lining may have gone since
        near = np.clip(1 - far / max(.3 * float(far.max()), 1e-4), 0, 1); near = near * near * (3 - 2 * near); c['held'] = [float(x) for x in f]; c['to'] = t; B = np.where(B < .08, 0, B); B /= B.sum(1, keepdims=True); c['W'] = (list(tn) + c['bones'], np.hstack([B[:, [al.index(b) for b in tn]] * near[:, None], sleeve.weights(D) * (1 - near)[:, None]]))
        s.weights[n] = c['W']
def held(s, n, names, W):
    """What skin under a sleeve takes from it: all its weights; of a short one only what is sewn on, and the rest stays the arm's own. Hung on the cloth's bones, the upper arm went with every fall of the cloth and was drawn out below the hem. -> names, weights, how much of each point that is"""
    c = s.cuffs.get(n); own = np.array([c is not None and b in c['bones'] for b in names]); W = W / (W.sum(1, keepdims=True) + 1e-12); return [b for b, o in zip(names, own) if not o], W[:, ~own], W[:, ~own].sum(1)
def side_of(sx): return 'left' if sx == '.L' else 'right'

def links(X, k=LINKS):
    from scipy.spatial import cKDTree
    d, j = cKDTree(X).query(X, k=min(k + 1, len(X))); i = np.repeat(np.arange(len(X)), j.shape[1] - 1); j = j[:, 1:].ravel(); d = d[:, 1:].ravel(); E = np.unique(np.sort(np.stack([i, j], 1), 1), axis=0); E = E[E[:, 0] != E[:, 1]]; return E, np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)

def welded(X, F):
    """One point for all that lie on one spot, and the threads: along the faces, and to the nearest of the other pieces and the other side."""
    u, i = np.unique(np.round(X / 2e-5).astype(np.int64), axis=0, return_index=True)[:2]; w = np.unique(np.round(X / 2e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); P = X[i]; E, _ = links(P, 6); T = w[F]; E = np.vstack([E, T[:, :2], T[:, 1:], T[:, [2, 0]]]); E = np.sort(E, 1); E = np.unique(E[E[:, 0] != E[:, 1]], axis=0)
    return P, w, E, np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)

def graph(P, E, l):
    from scipy import sparse
    return sparse.coo_matrix((np.r_[l, l] + 1e-6, (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(P),) * 2).tocsr()

def cuffs(s, K_=9):
    """Before the armature: a short sleeve gets a few bones of its own. With the upper arm's it would roll as that rolls: a hand on the hip turned the sleeve's underside out behind her and drew its cloth over the flank."""
    from mathutils import Vector
    from scipy.sparse.csgraph import dijkstra
    s.cuffs = {}
    for n, k in s.kind.items():
        if k != 'sleeve': continue
        X = s.V(n); sx = '.L' if X[:, 0].mean() > 0 else '.R'
        if not short(s, X, sx) or s.conf.get('cuffs') is False: continue
        P, w, E, l = welded(X, s.tri(n)); G = graph(P, E, l); a = np.array(s.bones[side_of(sx) + 'UpperArm'][0]); D = [np.nan_to_num(dijkstra(G, directed=False, indices=int(np.linalg.norm(P - a, axis=1).argmax())), posinf=9)]
        while len(D) < K_: D.append(np.nan_to_num(dijkstra(G, directed=False, indices=int(np.min(D, 0).argmax())), posinf=9))
        at = [int(d.argmin()) for d in D]; nm = f'cuff{sx[1]}'; names = [f'{nm}{q + 1}' for q in range(K_)]; [s.add(b, Vector(P[i]), Vector(P[i]) + Vector((0, 0, .02)), side_of(sx) + 'UpperArm', Vector((0, -1, 0))) for b, i in zip(names, at)]
        s.chains[nm] = names; s.cuffs[n] = dict(side=side_of(sx), bones=names)

def chains(s):
    """Before the armature is built: which pieces, and their bones, as far from each other as they can be."""
    from mathutils import Vector
    from scipy.sparse.csgraph import dijkstra
    s.mantle = {}; cuffs(s); N = found(s)
    if not N: return
    X = np.vstack([s.V(n) for n in N]); off = np.cumsum([0] + [len(s.V(n)) for n in N]); F = np.vstack([s.tri(n) + o for n, o in zip(N, off)]); P, w, E, l = welded(X, F); G = graph(P, E, l); size = np.linalg.norm(np.ptp(P, axis=0)); area = np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1).sum() / 2
    k = int(s.conf.get('cloth', {}).get('mantle', max(12, min(K, len(P) // 8)))); at = [int(P[:, 0].argmax()), int(P[:, 0].argmin())]; D = [np.nan_to_num(dijkstra(G, directed=False, indices=i), posinf=9) for i in at]
    while len(at) < k: j = int(np.min(D, 0).argmax()); at.append(j); D.append(np.nan_to_num(dijkstra(G, directed=False, indices=j), posinf=9))
    a = share(s, P, E); names = []
    for q, i in enumerate(at):
        sd = 'left' if P[i, 0] > 0 else 'right'; nm = f'mantle{q + 1:02d}'; names.append(nm); s.add(nm, Vector(P[i]), Vector(P[i]) + Vector((0, 0, .025)), sd + 'UpperArm' if a[i] > .5 else 'upperChest', Vector((0, -1, 0)))
    s.chains['mantle'] = names; s.mantle = dict(parts=N, bones=names, D=np.stack(D, 1)[w], share=[float(x) for x in a[w]])

def share(s, P, E):
    """How much of each point the arm carries: by whose line it lies nearer to, eased along the cloth until no thread changes hands at once."""
    m = np.zeros(len(P))
    for sd, g in (('left', 1), ('right', -1)):
        a, e = (np.array(x) for x in s.bones[sd + 'UpperArm'][:2]); L = np.linalg.norm(e - a); t, d = reach(P, a, e); on = P[:, 0] * g > 0; x = np.clip((t + .12) / .5, 0, 1); y = np.clip((.75 * L - d) / (.4 * L), 0, 1); m[on] = (x * x * (3 - 2 * x) * y * y * (3 - 2 * y))[on]
    deg = np.bincount(E.ravel(), minlength=len(P)) + 1e-9
    for _ in range(12): m = .5 * m + .5 * (np.bincount(E[:, 0], m[E[:, 1]], len(P)) + np.bincount(E[:, 1], m[E[:, 0]], len(P))) / deg
    return .92 * m

def weigh(s):
    from mq import sleeve
    for n, c in s.cuffs.items():
        if 'W' in c: s.weights[n] = c.pop('W')      # whatever was laid over it since
    s.cuffs = {n: c for n, c in s.cuffs.items() if 'to' in c}; M = getattr(s, 'mantle', None)
    if not M: return
    W = sleeve.weights(M.pop('D')); o = 0
    for n in M['parts']: k = len(s.V(n)); s.weights[n] = (list(M['bones']), W[o:o + k]); o += k

def parts(info): return set((info.get('mantle') or {}).get('parts', ()))

# ---------------------------------------------------------------- the clip
def poses(arm, clip):
    """Every bone in every frame of a clip (frames x bones x 4 x 4), and at rest."""
    import bpy
    act = bpy.data.actions[clip]; arm.animation_data.action = act; n = int(round(act.frame_range[1])); B = arm.data.bones; R = np.array([np.array(b.matrix_local) for b in B]); Ms = np.zeros((n, len(B), 4, 4))
    for f in range(n): bpy.context.scene.frame_set(f + 1); Ms[f] = [np.array(b.matrix) for b in arm.pose.bones]
    return Ms, R

BESIDE = .06                                                                 # a hand this near the other arm, elbow to half the forearm, lies there on purpose (body heights)
def hands_out(NS, c, info, least=.004):
    """After a bake: where a hand sinks into her clothes as they really hang. The arms are solved against her hull, which goes with her hips; a robe on a hip pushed out hangs plumb all the same, 3 cm beside it, and took the fingers in.
    What each frame lacks goes on the hand's (or the arm's) slow curve -> whether the clip must be baked again."""
    import bpy
    arm = NS.arm; Ms, R = poses(arm, c.name); names = [b.name for b in arm.data.bones]; bi = {b: i for i, b in enumerate(names)}; S = Ms @ np.linalg.inv(R)[None]; seg = lambda b: (R[bi[b]][:3, 3], np.array(arm.data.bones[b].tail_local)); again = False; n = c.frames + (0 if c.loop else 1); left = info['classes']
    for sd, (nm, g) in NS.SIDES.items():
        P, X = [], []
        for o in bpy.data.objects:
            if o.type == 'MESH' and o.name.startswith('hand') and sum(v.co.x for v in o.data.vertices) * g > 0: V = np.array([v.co for v in o.data.vertices]); k = np.arange(0, len(V), 5); P.append(V[k]); X.append(skinned(V[k], table(o, bi)[k], S))
        if not P: continue
        P, X = np.vstack(P), np.concatenate(X); U = Under([o for o in bpy.data.objects if left.get(o.name) in ('skirt', 'cloth', 'band')], info, bi, S, P, [seg(b) for b in ('hips', 'spine', 'chest', 'upperChest') if b in bi], near=9., but='Slip')      # (cloth of a slipped edge goes with this very arm: it would drive it on and on)
        U.L = [L for L in U.L if np.ptp(L['V'][:, 0]) > .1]; D = np.zeros((X.shape[1], 3))
        for L in U.L:
            L['off'][:] = .002
        U.look(X)
        for L, (p, m, on) in zip(U.L, U.at): h = on * (L['off'][:, None] - ((X - p) * m).sum(2)); i = h.argmax(0); f = np.arange(len(i)); q = m[i, f] * np.clip(h[i, f], 0, .05)[:, None]; D = np.where((np.linalg.norm(q, axis=1) > np.linalg.norm(D, axis=1))[:, None], q, D)
        q = under_skirt(NS, bpy, P, X, bi, S, ('hips', nm + 'Hand'), info); D = np.where((np.linalg.norm(q, axis=1) > np.linalg.norm(D, axis=1))[:, None], q, D)
        d = np.linalg.norm(D, axis=1); D = D[:n]
        if np.percentile(d, 90) < least: continue
        q = float(np.percentile(d, 90)); had = c.__dict__.setdefault('sunk', {}); was = had.get(sd, 9.); had[sd] = q
        if q > .85 * was: continue      # asked for before and hardly less since: another arm, a chest or its own reach holds it there, a third bake will not help
        o = 'right' if nm == 'left' else 'left'; at = lambda b, t=0.: Ms[:n, bi[o + b], :3, 3] * (1 - t) + (Ms[:n, bi[o + ('Hand' if b == 'LowerArm' else 'LowerArm')], :3, 3]) * t; H = Ms[:n, bi[nm + 'Hand'], :3, 3]
        if np.median(np.min([np.linalg.norm(H - at(b, t), axis=1) for b, t in (('UpperArm', .5), ('UpperArm', .8), ('LowerArm', 0.), ('LowerArm', .25), ('LowerArm', .5))], 0)) < BESIDE: continue      # tucked under the other arm (folded arms) it lies between that and her: the way out of her clothes is through that sleeve
        take = getattr(c, 'take', None); ik = sd in c.ik and not take; ref = bi[c.ik[sd]] if ik else 0; k = ('turn' if take else 'hand' if ik else 'arm', sd)
        if take: d_ = Ms[:n, bi[nm + 'Hand'], :3, 3] - Ms[:n, bi[nm + 'UpperArm'], :3, 3]; x = np.einsum('fji,fj->fi', S[:n, bi['upperChest'], :3, :3], np.degrees(np.cross(d_, D) / (d_ ** 2).sum(1, keepdims=True)))      # a clip of the library: its arm is turned as a whole, as library.py asks for it
        else: x = np.einsum('fji,fj->fi', S[:n, ref, :3, :3], D) if ik else np.stack([np.degrees(np.linalg.norm(D, axis=1) / NS.BODY['arm']), 0 * d[:n]], 1)
        NS.CURVE[k] = NS.slow(c, NS.CURVE.get(k, 0.) + x); again = True      # (a line of its own: behind the `else` it was never done for a clip of the library)
        print(f'NOTE {c.name}: the {nm} hand sat up to {d.max() * 1000:.0f} mm in her clothes as they hang: brought out, and baked again')
    return again
def under_skirt(NS, bpy, P, X, bi, S, bones, info, room=.004, most=.13):
    """How far a hand is under a skirt: from each of its points level outward, to her side and a little the way it swings (straight away from her hips a hand that swings before her was driven forward, the arm stretched out); what is met there is over the hand, however far off. (The nearest cloth of a wide stiff skirt with several layers of petals is as often the layer inside as the one outside.) -> frames x 3"""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    n = X.shape[1]; D = np.zeros((n, 3)); O = [o for o in bpy.data.objects if o.type == 'MESH' and info['classes'].get(o.name) == 'skirt']
    for o in O:
        V = skinned(np.array([v.co for v in o.data.vertices]), table(o, bi), S); F = [p.vertices[:] for p in o.data.polygons]; h = np.array(NS.B['hips'].head_local); c = np.einsum('fij,j->fi', S[:, bi['hips'], :3], np.r_[h, 1])
        for f in range(n):
            lo, hi = V[:, f].min(0), V[:, f].max(0); Y = X[:, f]; Y = Y[(Y[:, 2] > lo[2]) & (Y[:, 2] < hi[2])]
            if not len(Y): continue
            u = Y.mean(0) - c[f]; a = S[f, bi['hips'], :3, 0] * (1, 1, 0); a /= np.linalg.norm(a) + 1e-9; a = a * np.sign((P[:, 0]).mean()); u = a + .35 * (u - (u @ a) * a) / max(np.linalg.norm(u[:2]), 1e-6); u[2] = 0; u /= np.linalg.norm(u) + 1e-9; t = BVHTree.FromPolygons(V[:, f].tolist(), F); far = 0.
            for y in Y:
                a = t.ray_cast(Vector(y + u * most), Vector(-u), most)
                if a[0] is not None: far = max(far, most - a[3] + room)
            if far > np.linalg.norm(D[f]): D[f] = u * far
    return D
def table(o, bi):
    """Points x bones, dense: whatever moves this mesh."""
    gi = {g.index: g.name for g in o.vertex_groups}; W = np.zeros((len(o.data.vertices), len(bi)))
    for v in o.data.vertices:
        for g in v.groups:
            if gi[g.group] in bi: W[v.index, bi[gi[g.group]]] = g.weight
    return W / np.maximum(W.sum(1, keepdims=True), 1e-9)
def skinned(V, W, S):
    """Points x frames x 3: rest V under the skinning matrices S (frames x bones x 4 x 4)."""
    k = np.flatnonzero(W.max(0) > 0); return np.einsum('vk,fkij,vj->vfi', W[:, k], S[:, k, :3], np.c_[V, np.ones(len(V))], optimize=True)
def rigid(P, Q, w, about=None):
    """The rigid move of each frame that takes P (points x 3) to Q (points x frames x 3). about: a turn (frames x 3 x 3) it leans to: a few points in a row do not say how they are turned, and would tell each frame another tale."""
    w = w / w.sum(); a = w @ P; b = np.einsum('v,vfi->fi', w, Q); H = np.einsum('v,vi,vfj->fij', w, P - a, Q - b[None]); H = H if about is None else H + LEAN * np.trace((P - a).T @ ((P - a) * w[:, None])) * about.transpose(0, 2, 1); U, _, V = np.linalg.svd(H); d = np.sign(np.linalg.det(np.einsum('fji,fkj->fik', V, U))); C = np.tile(np.eye(3), (len(b), 1, 1)); C[:, 2, 2] = d
    R = np.einsum('fji,fjk,flk->fil', V, C, U); T = np.tile(np.eye(4), (len(b), 1, 1)); T[:, :3, :3] = R; T[:, :3, 3] = b - np.einsum('fij,j->fi', R, a); return T

def spread(V, F, step=.007):
    """Points spread over a surface -> the face's corners and the shares of each."""
    T, G = [], []
    for f in F:
        a, b, c = V[f]; k = int(np.clip(np.ceil(max(np.linalg.norm(a - b), np.linalg.norm(b - c), np.linalg.norm(a - c)) / step), 1, 12))
        for i in range(k):
            for j in range(k - i): x, y = (i + 1 / 3) / k, (j + 1 / 3) / k; T.append(f); G.append((1 - x - y, x, y))
    return np.array(T), np.array(G)

class Under:
    """What lies under it: skin and each garment for itself, only what comes near, as it is in every frame. side: how far off each point sat at rest. but: not the cloth that bones of this name carry."""
    def __init__(s, objs, info, bi, S, P, lines, near=.12, but=''):
        from scipy.spatial import cKDTree
        mine = parts(info); cls = info['classes']; kinds = info.get('kinds') or {}; s.L = []; kd = cKDTree(P)
        for o in objs:
            c = cls.get(o.name, '')
            if o.type != 'MESH' or o.name in mine or c not in ('skin', 'cloth', 'sleeve', 'band', 'skirt') or o.name.startswith('hand') or kinds.get(o.name, '').split(':')[0] in ('on', 'over', 'span', 'tail') or o.get('face_mode') == 'swap': continue
            V = np.array([v.co for v in o.data.vertices]); Q = o.data.polygons[int(o.get('lined', 0)):]; F = np.array([(p.vertices[0], p.vertices[i], p.vertices[i + 1]) for p in Q for i in range(1, len(p.vertices) - 1)], int).reshape(-1, 3)
            F = F[(kd.query(V)[0] < near)[F].any(1)]
            if but and (k := [i for b, i in bi.items() if but in b]): F = F[~(table(o, bi)[:, k].sum(1) > .15)[F].any(1)]
            if not len(F): continue
            m = V[F].mean(1); k = np.stack([((m - a - np.clip((m - a) @ (e - a) / ((e - a) @ (e - a)), 0, 1)[:, None] * (e - a)) ** 2).sum(1) for a, e in lines], 1).argmin(1); a, e = (np.array([x[i] for x in lines])[k] for i in (0, 1)); d = e - a; q = m - a - np.clip(((m - a) * d).sum(1) / (d * d).sum(1), 0, 1)[:, None] * d; F = F[(nrm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])) * nrm(q)).sum(1) > .35]      # the outside only: a lining, a hem turned in or the rim of an armhole would push the wrong way
            if len(F) < 8: continue
            u, G = np.unique(F, return_inverse=True); T, g = spread(V[u], G.reshape(-1, 3)); tb = table(o, bi)[u]; X = skinned(V[u], tb, S); G = G.reshape(-1, 3); m = np.zeros((len(u), 3)); fn = nrm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])); [np.add.at(m, G[:, i], fn) for i in range(3)]; m = nrm(m)
            s.L.append(dict(name=o.name, T=T, g=g, V=V[u], N=m, X=X, NX=skinned(V[u] + .01 * m, tb, S) - X, sleeve=c == 'sleeve'))      # which way is out goes with the cloth as it was sewn: in a fold a face's own normal turns over
        for L in s.L: c, m, r = s.near(L, L['V'], L['N'], P); d = ((P - c) * m).sum(1); L['off'] = np.where(r < FAR, np.clip(d, -FAR if not L['sleeve'] else -.004, GAP), GAP)
    @staticmethod
    def near(L, V, M, P, k=8):
        """The nearest of the points spread over a surface: where, which way is out there (evened over the nearest few: no edges to jump at), how far."""
        from scipy.spatial import cKDTree
        Q, N = ((L['g'][:, :, None] * v[L['T']]).sum(1) for v in (V, M)); N = nrm(N); r, j = cKDTree(Q, balanced_tree=False).query(P, k=k); w = 1 / (r + .002) ** 2; m = nrm((w[..., None] * N[j]).sum(1)); w /= w.sum(1, keepdims=True); return (w[..., None] * Q[j]).sum(1), m, r[:, 0]
    def look(s, P):
        """The planes each point must stay before, in every frame."""
        s.at = []
        for L in s.L: r = [s.near(L, L['X'][:, f], L['NX'][:, f], P[:, f]) for f in range(P.shape[1])]; c, m, q = (np.stack([x[i] for x in r], 1) for i in range(3)); d = np.abs(((P - c) * m).sum(2)); s.at.append((c, m, np.where(q < FAR, np.clip((d / np.maximum(q, 1e-6) - .45) / .3, q < .004, 1), 0)))      # beyond a sleeve's open end one is not inside it: the nearest of it lies aside, not under
    def push(s, P, most, look=True):
        """How far each point must go (points x frames x 3), and the deepest that is left."""
        if look: s.look(P)
        D = np.zeros_like(P); deep = np.zeros(P.shape[1])
        for L, (c, m, on) in zip(s.L, s.at):
            g = on * (L['off'][:, None] - ((P - c) * m).sum(2)); g = np.where(g > FAR, 0, np.maximum(g, 0)); deep = np.maximum(deep, g.max(0)); D += np.maximum(0, np.minimum(g, most) - (D * m).sum(2))[..., None] * m
        return D, deep

def solve(P, E, l, X0, hold, U, loop, sweeps=SWEEPS, log=None, fall=0.):
    """The cloth of all frames together. X0: where trunk and arm carry it; hold: how firmly (points)."""
    n = X0.shape[1]; i = np.arange(n); pv, nx = ((i - 1) % n, (i + 1) % n) if loop else (np.maximum(i - 1, 0), np.minimum(i + 1, n - 1)); X = X0.copy(); from scipy import sparse
    m = len(E); A = sparse.coo_matrix((np.r_[np.ones(m), -np.ones(m)], (E.T.ravel(), np.tile(np.arange(m), 2))), shape=(len(P), m)).tocsr(); deg = np.bincount(E.ravel(), minlength=len(P))[:, None, None]; even = lambda D: .25 * D[:, pv] + .5 * D + .25 * D[:, nx]; H = hold[:, None, None]
    for k in range(sweeps):
        for _ in range(3): d = X[E[:, 0]] - X[E[:, 1]]; r = np.linalg.norm(d, axis=2, keepdims=True) + 1e-9; e = r - l[:, None, None]; X -= (A @ (d * (np.where(e > 0, e, .6 * e) / r) * .5).reshape(m, -1)).reshape(X.shape) / deg * 1.6
        X[..., 2] -= fall * min(1, max(0, 1.6 - 2 * k / sweeps)); O = X - X0; X = X0 + even(O) * (1 - H)
        if k % 2 == 0 or k > sweeps - 8: D, deep = U.push(X, MOST, k % 12 == 0 or k in (sweeps - 7, sweeps - 3)); D = even(even(D)); X += even(even(D)) * 1.1 if k < sweeps - 8 else D
        if log is not None and k % 30 == 0: log.append(float(deep.max()))
    return X

def fit(P, W, Y, T=None, its=10, base=0.):
    """Bones (frames x bones x 4 x 4, skinning matrices) that carry the points P to Y with the weights W."""
    K_ = W.shape[1]; h = np.c_[P, np.ones(len(P))]; A = np.stack([rigid(P, Y, np.sqrt(W[:, k]) + .02) for k in range(K_)], 1)[..., :3, :3]; T = np.stack([rigid(P, Y, W[:, k] + 1e-6, A[:, k]) for k in range(K_)], 1) if T is None else T.copy(); C = [np.einsum('v,fij,vj->vfi', W[:, k], T[:, k, :3], h) for k in range(K_)]; Z = sum(C) + base
    for _ in range(its):
        for k in range(K_):
            w = W[:, k]; m = w > .02; q = (Y[m] - (Z[m] - C[k][m])) / w[m, None, None]; near = np.einsum('fij,vj->vfi', T[:, k, :3], h[m]); T[:, k] = rigid(P[m], .85 * q + .15 * near, w[m] ** 2 + 1e-5, A[:, k]); c = np.einsum('v,fij,vj->vfi', w, T[:, k, :3], h); Z += c - C[k]; C[k] = c
    return T, Z

def lay(arm, info, Ms, R, loop, clip):
    """The capes and collars -> [their bones, the keys (frames x bones x 4 x 4), against the parent], what to say"""
    import bpy
    M = info.get('mantle')
    if not M: return None, []
    n = len(Ms); B = arm.data.bones; names = [b.name for b in B]; bi = {b: i for i, b in enumerate(names)}; inv = np.linalg.inv(R)
    S = Ms @ inv[None]; O = [bpy.data.objects[p] for p in M['parts']]; V = [np.array([v.co for v in o.data.vertices]) for o in O]; off = np.cumsum([0] + [len(v) for v in V]); X = np.vstack(V)
    F = np.array([(p.vertices[0] + k, p.vertices[i] + k, p.vertices[i + 1] + k) for o, k in zip(O, off) for p in o.data.polygons for i in range(1, len(p.vertices) - 1)]); P, w, E, l = welded(X, F); one = np.zeros(len(P), int); one[w] = np.arange(len(w)); mb = [bi[b] for b in M['bones']]; W = np.vstack([table(o, {b: i for i, b in enumerate(M['bones'])}) for o in O])[one]; a = np.array(M['share'])[one]
    def carried():
        sk = bpy.data.objects['body']; from scipy.spatial import cKDTree
        Q = np.array([v.co for v in sk.data.vertices]); T = table(sk, bi); arms = np.array([any(x in b for x in ('Arm', 'Hand', 'Elbow', 'Forearm') + ('Thumb', 'Index', 'Middle', 'Ring', 'Little')) for b in names]); T = T * ~arms; ok = np.flatnonzero(T.sum(1) > .5); T = T[ok] / T[ok].sum(1, keepdims=True); d, j = cKDTree(Q[ok]).query(P, k=12); g = 1 / (d + .01) ** 2; tr = np.einsum('vk,vkb->vb', g / g.sum(1, keepdims=True), T[j])
        deg = np.bincount(E.ravel(), minlength=len(P))[:, None] + 1e-9
        for _ in range(12): N = np.zeros_like(tr); np.add.at(N, E[:, 0], tr[E[:, 1]]); np.add.at(N, E[:, 1], tr[E[:, 0]]); tr = .5 * tr + .5 * N / deg
        tr = tr * (1 - a)[:, None]; side = P[:, 0] > 0; tr[side, bi['leftUpperArm']] += a[side]; tr[~side, bi['rightUpperArm']] += a[~side]; return skinned(P, tr, S)
    X0 = carried(); seg = lambda b: (R[bi[b]][:3, 3], np.array(B[b].tail_local)); U = Under(bpy.data.objects, info, bi, S, P, [seg(b) for b in ('hips', 'spine', 'chest', 'upperChest', 'neck', 'leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm') if b in bi]); first = float(U.push(X0, MOST)[1].max()); log = []; firm = .02 + .3 * (1 - np.clip(a / .15, 0, 1))
    for g in (FALL, FALL / 4, 0.):                                     # a cape hangs; a narrow collar that would be drawn out by its own weight (what holds it is a seam nobody told us of) is only carried
        Y = solve(P, E, l, X0, firm, U, loop, log=log, fall=g * (a / a.max())[:, None])
        if np.percentile(np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=2) / np.maximum(l, .004)[:, None], 99.5) < 1.75: break
    T, Z = fit(P, W, Y)
    want = Y.copy(); i = np.arange(n); pv, nx = ((i - 1) % n, (i + 1) % n) if loop else (np.maximum(i - 1, 0), np.minimum(i + 1, n - 1))
    for _ in range(4): D, deep = U.push(Z, MOST); D = .25 * D[:, pv] + .5 * D + .25 * D[:, nx]; want = want + .25 * D[:, pv] + .5 * D + .25 * D[:, nx]; T, Z = fit(P, W, want, T, 4)
    O = want - X0
    for _ in range(6): O = .25 * O[:, pv] + .5 * O + .25 * O[:, nx]      # the last word is time's: what differs from the way trunk and arm carry it changes slowly
    T, Z = fit(P, W, X0 + O, T, 4); deep = U.push(Z, MOST)[1]; pace = np.linalg.norm(Z[:, nx] - 2 * Z + Z[:, pv], axis=2)[:, 1:-1].max(); base = np.linalg.norm(X0[:, nx] - 2 * X0 + X0[:, pv], axis=2)[:, 1:-1].max(); st = np.linalg.norm(Z[E[:, 0]] - Z[E[:, 1]], axis=2) / np.maximum(l, .004)[:, None]
    par = [bi[B[b].parent.name] for b in M['bones']]; G = T @ R[mb][None]; rest = np.linalg.inv(R[par]) @ R[mb]; Lc = np.linalg.inv(rest)[None] @ np.linalg.inv(Ms[:, par]) @ G
    say = f"NOTE {clip}: {', '.join(M['parts'])} laid over shoulders and arms: {first * 1000:.0f} mm deep as carried, {np.percentile(deep, 50) * 1000:.1f} (worst frame {deep.max() * 1000:.0f}) as laid, off the wish of the cloth by {np.linalg.norm(Z - Y, axis=2).mean() * 1000:.1f}; quickest change {pace * 1000:.1f} mm a frame (carried {base * 1000:.1f}), threads up to {np.percentile(st, 99.5):.2f}"
    return (M['bones'], Lc), [say]

def bags(arm, ws, clip, least=.75):
    """A long sleeve's bag under an arm that hangs. Hung from one steep line, real cloth falls together to a cord behind her hand; nobody draws it so: a kimono's sleeve stays a broad flat bag. Where the fallen one is pinched (narrower than `least` of its cut) it is carried
    broad instead: its breadth along the forearm, or from the wrist backward where that hangs steep, plumb, a little behind the arm in time, then laid on her clothes like the rest here; an arm that lifts has its falling cloth back."""
    import bpy
    info = json.load(open(ws + '/out/rig.json')); H = info.get('sheets') or {}; say = []
    if not H: return []
    Ms, R = poses(arm, clip); n = len(Ms); B = arm.data.bones; names = [b.name for b in B]; bi = {b: i for i, b in enumerate(names)}; S = Ms @ np.linalg.inv(R)[None]; loop = bool(json.load(open(f'{ws}/out/anim/{clip}.json'))[clip].get('loop')); i = np.arange(n); pv, nx = ((i - 1) % n, (i + 1) % n) if loop else (np.maximum(i - 1, 0), np.minimum(i + 1, n - 1)); out_b, out_L = [], []
    def slow(X, k):
        for _ in range(k): X = .25 * X[pv] + .5 * X + .25 * X[nx]
        return X
    for part, sh in H.items():
        o = bpy.data.objects[part]; m = sh['cloth']; V = np.array([v.co for v in o.data.vertices])[:m]; W = table(o, bi)[:m]; X = skinned(V, W, S); sd = sh['side']; g = 1 if sd == 'left' else -1; e, w = R[bi[sd + 'LowerArm']][:3, 3], np.array(B[sd + 'LowerArm'].tail_local); lr = sh['arm'][1]
        t = np.clip((V - e) @ (w - e) / ((w - e) @ (w - e)), 0, 1); z = (e + t[:, None] * (w - e))[:, 2] - V[:, 2]; deep = z.max()
        if deep < .55 * np.linalg.norm(w - R[bi[sd + 'UpperArm']][:3, 3]): continue                                            # no bag to speak of
        band = (z > .35 * deep) & (z < .75 * deep); wide = lambda Q: np.linalg.svd(Q - Q.mean(0), compute_uv=False)[1]; pinch = float(np.median([wide(X[band, f]) for f in range(0, n, 4)]) / wide(V[band]))
        if pinch > least: continue
        E_, W_ = Ms[:, bi[sd + 'LowerArm'], :3, 3], np.einsum('fij,j->fi', S[:, bi[sd + 'LowerArm'], :3], np.r_[w, 1]); d = nrm(W_ - E_); steep = np.clip((-d[:, 2] - .45) / .3, 0, 1); steep = slow(steep * steep * (3 - 2 * steep), 6); low = np.clip((.35 - d[:, 2]) / .35, 0, 1); low = slow(low * low * (3 - 2 * low), 6)
        fwd = np.einsum('fij,j->fi', S[:, bi['upperChest'], :3, :3], np.array([0, -1., 0])); h = d * (1, 1, 0) + .8 * steep[:, None] * nrm(fwd * (1, 1, 0)); h = slow(nrm(h), 8); h = nrm(h * (1, 1, 0)); side = np.stack([-h[:, 1], h[:, 0], 0 * steep], 1)
        h0 = nrm((w - e) * (1, 1, 0)); s0 = np.array([-h0[1], h0[0], 0]); A = e + .8 * (w - e); at = Ms[:, bi['hips'], :3, 3]; Af = at + slow(E_ + .8 * (W_ - E_) - at, 3);      # beside her hips: a walk goes on, its last frame lies a cycle ahead of its first
        u, v, y = (V - A) @ h0, (V - A) @ s0, V[:, 2] - A[2]; c = np.median(v[band]); F = np.stack([u, .35 * (v - c) + c * .35, y], 1)
        T = Af[None] + F[:, 0][:, None, None] * h[None] + F[:, 1][:, None, None] * side[None]; T[..., 2] += F[:, 2][:, None]
        q = np.clip((z - 1.2 * lr) / (.3 * deep), 0, 1); q = q * q * (3 - 2 * q); X0 = X + (q[:, None] * low[None])[..., None] * (T - X)
        Q = np.array(sh['quads']); D = np.vstack([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]], Q[:, [0, 2]], Q[:, [1, 3]]]); D = np.unique(np.sort(D, 1), axis=0); D = D[D[:, 0] != D[:, 1]]; flat = V.copy(); flat += q[:, None] * (.65 * (c - v) - .65 * c)[:, None] * s0; l = np.linalg.norm(flat[D[:, 0]] - flat[D[:, 1]], axis=1)
        seg = lambda b: (R[bi[b]][:3, 3], np.array(B[b].tail_local)); U = Under([x for x in bpy.data.objects if info['classes'].get(x.name) in ('skirt', 'band', 'skin')], info, bi, S, V, [seg(b) for b in ('hips', 'spine', 'chest', 'upperChest', 'leftUpperLeg', 'rightUpperLeg') if b in bi], near=9.)
        for L in U.L: L['off'][:] = np.where(q > .3, GAP, -FAR)
        Y = solve(V, D, l, X0, np.where(q < .02, .9, .06), U, loop); K_ = sorted({k for k in np.flatnonzero(W.max(0) > 0) if names[k] in sh['bones']}); G, Z = fit(V, W[:, K_] / np.maximum(W[:, K_].sum(1, keepdims=True), 1e-9), Y); par = [bi[B[names[k]].parent.name] for k in K_]
        out_b += [names[k] for k in K_]; out_L.append(np.linalg.inv(np.linalg.inv(R[par]) @ R[K_])[None] @ np.linalg.inv(Ms[:, par]) @ (G @ R[K_][None])); after = float(np.median([wide(Z[band, f]) for f in range(0, n, 4)]) / wide(V[band])); say.append(f'NOTE {clip}: the bag of {part} fell together to {pinch:.2f} of its breadth: carried broad, {after:.2f}'); print(say[-1], flush=True)
    f = f'{ws}/out/anim/{clip}.bags.npz'
    if out_b: np.savez(f, bones=out_b, L=np.concatenate(out_L, 1))
    elif os.path.exists(f): os.remove(f)
    return say

def shorts(arm, info, Ms, R, loop, clip):
    """The short sleeves: sewn to the blouse all round, they go where the upper arm points and never roll with it, hang a little, and lie off arm and body. -> as lay"""
    import bpy
    H = info.get('cuffs') or {}; say = []; out_b, out_L = [], []
    if not H: return None, []
    n = len(Ms); B = arm.data.bones; names = [b.name for b in B]; bi = {b: i for i, b in enumerate(names)}; S = Ms @ np.linalg.inv(R)[None]; seg = lambda b: (R[bi[b]][:3, 3], np.array(B[b].tail_local)); ch = S[:, bi['upperChest'], :3, :3]
    for part, c in H.items():
        o = bpy.data.objects[part]; V = np.array([v.co for v in o.data.vertices]); F = np.array([(p.vertices[0], p.vertices[i], p.vertices[i + 1]) for p in o.data.polygons for i in range(1, len(p.vertices) - 1)]); P, w, E, l = welded(V, F); one = np.zeros(len(P), int); one[w] = np.arange(len(w)); f = np.array(c['held'])[one]; W = table(o, bi)[one]; mb = [bi[b] for b in c['bones']]; fixed = W.copy(); fixed[:, mb] = 0; ua = bi[c['side'] + 'UpperArm']
        t = bpy.data.objects[c['to']]; from scipy.spatial import cKDTree
        TV = np.array([v.co for v in t.data.vertices]); d, j = cKDTree(TV).query(P, k=4); g = 1 / (d + .003) ** 2; TW = np.einsum('vk,vkb->vb', g / g.sum(1, keepdims=True), table(t, bi)[j]); a, e = seg(c['side'] + 'UpperArm'); d0 = nrm(e - a); d1 = np.einsum('fji,fj->fi', ch, np.einsum('fij,j->fi', S[:, ua, :3, :3], d0))      # where the arm points, as her chest sees it
        k = np.cross(d0, d1); co = np.clip(d1 @ d0, -.95, 1); X_ = np.zeros((n, 3, 3)); X_[:, 0, 1], X_[:, 0, 2], X_[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]; X_ -= X_.transpose(0, 2, 1); Q = ch @ (np.eye(3) + X_ + X_ @ X_ / (1 + co)[:, None, None]); at = Ms[:, ua, :3, 3]
        swing = at[None] + np.einsum('fij,vj->vfi', Q, P - a); X0 = f[:, None, None] * skinned(P, TW, S) + (1 - f)[:, None, None] * swing
        U = Under([x for x in bpy.data.objects if info['classes'].get(x.name) == 'skin' or x.name == c['to']], info, bi, S, P, [seg(b) for b in ('hips', 'spine', 'chest', 'upperChest', 'neck', 'leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm') if b in bi])
        for L in U.L: L['off'] = np.where(f > .5, -FAR, np.minimum(L['off'], GAP * .6))
        Y = solve(P, E, l, X0, .03 + .9 * f ** 2, U, loop, fall=.4 * FALL * (1 - f)[:, None]); base = skinned(P, fixed, S); G, Z = fit(P, W[:, mb], Y, base=base); par = [ua] * len(mb); want = Y; i = np.arange(n); pv, nx = ((i - 1) % n, (i + 1) % n) if loop else (np.maximum(i - 1, 0), np.minimum(i + 1, n - 1))
        for _ in range(4): D = U.push(Z, MOST)[0] * (f < .999)[:, None, None]; D = .25 * D[:, pv] + .5 * D + .25 * D[:, nx]; want = want + .25 * D[:, pv] + .5 * D + .25 * D[:, nx]; G, Z = fit(P, W[:, mb], want, G, 4, base)      # what the bones missed of it, asked for again
        out_b += c['bones']; out_L.append(np.linalg.inv(np.linalg.inv(R[par]) @ R[mb])[None] @ np.linalg.inv(Ms[:, par]) @ (G @ R[mb][None])); say.append(f'NOTE {clip}: {part} hangs from its armhole and goes where the arm points; its bones miss that by {np.linalg.norm(Z - Y, axis=2).mean() * 1000:.1f} mm, {U.push(Z, MOST)[1].max() * 1000:.0f} mm in arm or body at most')
    return (out_b, np.concatenate(out_L, 1)), say

def ride(*a):
    from mq import rider; return rider.lay(*a)      # what sits on top of all that
LAID = (('cuffs', shorts), ('mantle', lay), ('riders', ride))
def still(arm, info):
    """The same in a still pose (poses, lab). Left to their parents they stood there as no clip shows them: stiff as the arm, drawn out to four times their length at the armhole of a raised one."""
    import bpy
    from mathutils import Matrix
    R = np.array([np.array(b.matrix_local) for b in arm.data.bones])
    for w, go in LAID:
        if not info.get(w): continue
        bpy.context.view_layer.update(); (B, L), _ = go(arm, info, np.repeat(np.array([[np.array(b.matrix) for b in arm.pose.bones]]), 3, 0), R, False, 'pose')
        for b, m in zip(B, L[1]): arm.pose.bones[b].matrix_basis = Matrix(m.tolist())

def put(arm, ws, clip, lod=False, what='mantle'):
    """The keys of its bones into the clip (or its simple version: the bones are keyed against their parents, and the body is the same)."""
    import bpy
    from mathutils import Matrix
    f = f'{ws}/out/anim/{clip}.{what}.npz'
    if not os.path.exists(f): return
    D = np.load(f); keep = arm.animation_data.action; arm.animation_data.action = bpy.data.actions[clip + ('_lod' if lod else '')]
    for k, b in enumerate(str(x) for x in D['bones']):
        p = arm.pose.bones[b]; p.rotation_mode = 'QUATERNION'; was = None
        for i, m in enumerate(D['L'][:, k]):
            l, q, _ = Matrix(m.tolist()).decompose(); q = -q if was and q.dot(was) < 0 else q; was = q; p.rotation_quaternion = q; p.location = l; p.keyframe_insert('rotation_quaternion', frame=i + 1); p.keyframe_insert('location', frame=i + 1)
    arm.animation_data.action = keep

if __name__ == '__main__':
    import bpy
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mq import deps
    A = sys.argv[sys.argv.index('--') + 1:]; ws, clip = os.path.abspath(A[0]), A[1]; arm = bpy.data.objects['rig']
    said = bags(arm, ws, clip); put(arm, ws, clip, what='bags') if said else None      # first what hangs from the arms, then what lies on them
    info = json.load(open(ws + '/out/rig.json')); loop = bool(json.load(open(f'{ws}/out/anim/{clip}.json'))[clip].get('loop'))
    for w, go in LAID:
        if not info.get(w): continue
        (names, L), say = go(arm, info, *poses(arm, clip), loop, clip); print('\n'.join(say), flush=True); np.savez(f'{ws}/out/anim/{clip}.{w}.npz', bones=names, L=L); put(arm, ws, clip, what=w); said = True
    if said: bpy.context.preferences.filepaths.save_version = 0; bpy.ops.wm.save_as_mainfile(filepath=f'{ws}/out/anim/{clip}.blend', copy=True)
