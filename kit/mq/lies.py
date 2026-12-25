"""What hanging hair lies on (clip.py Springs, anim_check.py, rig_check.py): her trunk as one sees it, skin and clothes (not her face: a lock beside the jaw is flung out as she nods, squeezed between it and her neck), posed vertex by vertex with its swinging bust, and for each lock where on it the maker laid it.
A lock hangs from her head but lies on her chest: carried by the head alone it goes stiffly along as the head turns or the chest sinks, and stands in the air in front of her; from the front nobody sees it.
How hair goes in a clip: Springs lets it swing as if nothing were in its way, which is always smooth; Settle then lays it on her and round her arms, over all frames at once. Done frame by frame a touch was found in one frame and lost in the next, and a lock jumped by up to 60 thousandths for a
place 25 deep in her that had been "outside" a frame before: all hair that shook, shook there.
"""
import math
import numpy as np
from mathutils import Vector, Quaternion
from mathutils.bvhtree import BVHTree
from mq import over

LIMBS = ('UpperArm', 'LowerArm', 'Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little', 'LowerLeg', 'Foot', 'Toes', 'Elbow')
CLEAR = .002; NEAR, FAR = .010, .025      # how far a lock keeps off her; a lock this near lies on her, one this far hangs beside her
ramp = lambda x: (lambda u: u * u * (3 - 2 * u))(max(0., min(1., x)))
dot = lambda a, b: np.einsum('...i,...i->...', a, b)
ss = lambda x: (lambda u: u * u * (3 - 2 * u))(np.clip(x, 0, 1))
nrm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
near = lambda gap: 1 - ramp((gap - NEAR) / (FAR - NEAR))

def outer(V, F):
    """The faces one sees: not skin under cloth (straight out it meets the cloth from inside), nor a lining (it looks at skin, and right behind it is the cloth)."""
    T = BVHTree.FromPolygons(V.tolist(), F); out = []
    for f in F:
        c = Vector(V[list(f)].mean(0)); n = (Vector(V[f[1]]) - Vector(V[f[0]])).cross(Vector(V[f[2]]) - Vector(V[f[0]]))
        if n.length < 1e-12: continue
        n.normalize(); a, na, _, _ = T.ray_cast(c + n * 2e-4, n, .03); b, nb, _, _ = T.ray_cast(c - n * 2e-4, -n, .012)
        if a is None or na.dot(n) < 0 and not (b is not None and nb.dot(n) < 0): out.append(f)
    return out

class Skin:
    """How far points are off a surface (negative: in it) and which way is out, without a jump from one place to the next: every face near says how far, the nearer the louder. The nearest face alone changes its mind: between two breasts, under an arm, past the rim of a collar its answer leaps from off her to deep in her."""
    SOFT, WIDE, REACH = .006, 2.4, .11                                   # faces this near to each other speak alike; so many times as far as the nearest is still heard; no further than this
    def __init__(s, V, F): s.t = np.array([(f[0], f[i], f[i + 1]) for f in F for i in range(1, len(f) - 1)]); s.pose(V)
    def at(s, V): q = Skin.__new__(Skin); q.t = s.t; q.pose(V); return q
    def pose(s, V): T = V[s.t].astype(np.float32); s.a = T[:, 0]; s.ab = T[:, 1] - T[:, 0]; s.ac = T[:, 2] - T[:, 0]; s.nn = np.cross(s.ab, s.ac); l = np.linalg.norm(s.nn, axis=1); s.area = l / 2; s.n = s.nn / np.maximum(l, 1e-12)[:, None]; s.c = T.mean(1); s.r = np.linalg.norm(T - s.c[:, None], axis=2).max(1)
    def heard(s, P, more=0.):
        """The faces that have a say about these points, or about them when they have moved by `more`."""
        m = P.mean(0); Q, C = P - m, s.c - m; e = np.sqrt(np.maximum(dot(Q, Q)[:, None] - 2 * Q @ C.T + dot(C, C), 0)); return np.flatnonzero(((e - s.r - more < np.minimum(s.WIDE * (e.min(1) + more + s.SOFT), s.REACH)[:, None]).any(0)) & (s.area > 1e-10))
    def off(s, P, k=None):
        """-> points; points x 3. Far away: 9."""
        k = s.heard(P) if k is None else k; x = np.full(len(P), 9.); N = np.zeros((len(P), 3))
        if not len(k): return x, N
        m = P.mean(0); Q = (P - m).astype(np.float32); a, ab, ac, n = s.a[k] - m.astype(np.float32), s.ab[k], s.ac[k], s.n[k]; to = lambda e: Q @ e.T - dot(a, e); h, u, v = to(n), to(ab), to(ac); uu, uv, vv = dot(ab, ab), dot(ab, ac), dot(ac, ac); q = uu * vv - uv * uv + 1e-15; b, c = (vv * u - uv * v) / q, (uu * v - uv * u) / q
        pa = np.maximum(dot(Q, Q)[:, None] - 2 * Q @ a.T + dot(a, a), 0); edge = lambda l2, on, e2: (lambda t: l2 - 2 * t * on + t * t * e2)(np.clip(on / np.maximum(e2, 1e-18), 0, 1)); d2 = np.minimum(np.minimum(edge(pa, u, uu), edge(pa, v, vv)), edge(pa - 2 * u + uu, v - u - uv + uu, uu + vv - 2 * uv)); d2 = np.where((b >= 0) & (c >= 0) & (b + c <= 1), h * h, np.maximum(d2, 0)); d = np.sqrt(d2); d0 = d.min(1)
        w = s.area[k] / (d2 + s.SOFT ** 2) ** 2 * ss((s.REACH - d) / .03) * ss((s.WIDE - d / (d0[:, None] + s.SOFT)) / .6); S = w.sum(1); ok = S > 1e-9; S = np.maximum(S, 1e-9); f = (w * h).sum(1) / S; x[ok] = d0[ok]; N[ok] = nrm(w @ n)[ok]; i = np.flatnonzero(ok & (f < 0))
        if len(i): t = np.where(d0[i] < .001, 1., 0.); j = np.flatnonzero(t < 1); t[j] = ss((s.within(P[i[j]]) - .45) / .1); x[i] = f[i] * t + d0[i] * (1 - t)
        return x, N
    def within(s, P):
        """How far her surface closes round a point: 1 in her, 0 off her, a half in the hole where an arm was left out (beside her ribs, behind the one plane and the other, one is not in her)."""
        a = s.a[None] - P[:, None]; b, c = a + s.ab, a + s.ac; la, lb, lc = (np.sqrt(dot(q, q)) for q in (a, b, c)); return np.arctan2(dot(a, s.nn[None]), la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb).sum(1) / (2 * math.pi) if len(P) else np.zeros(0)

class Trunk:
    def __init__(s, arm, info, obs, low=0.):
        """low: nothing further down is looked at (the lowest hair)."""
        # Ft: a tail, the ends of a bow: hair goes over them too (over.Outside), but no lock is carried by them
        s.arm = arm; s.hair = info.get('hair') or {}; cls = info['classes']; tails = {n for n, t in (info.get('tails') or {}).items() if t['parent'] in ('hips', 'spine', 'chest', 'upperChest')}; s.F = []; s.Ft = []; ix = {}; own = []; V, F, W = [], [], []; n = 0
        for o in obs:
            if o.type != 'MESH' or cls.get(o.name) not in ('skin', 'cloth', 'band', 'skirt', 'sleeve') and o.name not in tails or o.name in (info.get('sheets') or {}) or o.name.startswith('hand'): continue
            gi = {g.index: g.name for g in o.vertex_groups}; rows = [[(gi[g.group], g.weight) for g in v.groups if gi[g.group] in arm.data.bones] for v in o.data.vertices]; X = np.array([v.co for v in o.data.vertices])
            ok = np.array([bool(r) and not any(x in max(r, key=lambda q: q[1])[0] for x in LIMBS) for r in rows]) & (X[:, 2] > low)
            for r in rows: [ix.setdefault(b, len(ix)) for b, _ in r]
            V.append(X); own += [o.name in tails] * len(X); W += [[(ix[b], w) for b, w in r] for r in rows]; F += [tuple(i + n for i in p.vertices) for p in o.data.polygons if all(ok[i] for i in p.vertices)]; n += len(X)
        if not F: return
        V = np.vstack(V); F = outer(V, F); use = np.unique([i for f in F for i in f]); new = {int(i): k for k, i in enumerate(use)}; s.F = [tuple(new[i] for i in f) for f in F if not own[f[0]]]; s.Ft = [tuple(new[i] for i in f) for f in F if own[f[0]]]; s.V0 = np.c_[V[use], np.ones(len(use))]; s.names = list(ix); s.W = np.zeros((len(use), len(ix)))
        for k, i in enumerate(use):
            for b, w in W[i]: s.W[k, b] += w
        s.W /= np.maximum(s.W.sum(1, keepdims=True), 1e-9); s.rest = {b: np.array(arm.data.bones[b].matrix_local.inverted()) for b in s.names}; s.T0 = BVHTree.FromPolygons(s.V0[:, :3].tolist(), s.F); s.S = s.S0 = Skin(s.V0[:, :3], s.F)
    def pose(s, skin=True):
        """Her surface as she is posed now; not skin: only where its places have gone."""
        A = np.array(s.arm.matrix_world); s.M = np.array([A @ np.array(s.arm.pose.bones[b].matrix) @ s.rest[b] for b in s.names])
        if skin: s.S = s.skin(s.M)
    def skin(s, M): return s.S0.at(np.einsum('nb,bij,nj->ni', s.W, M[:, :3], s.V0))
    def spot(s, p):
        """The place on her a point lies nearest to: its weights, which way it faces (with what is round it: one small face says little)."""
        c, n, f, _ = s.T0.find_nearest(p); m = sum((q[1] for q in s.T0.find_nearest_range(c, .02) if q[1].dot(n) > 0), Vector()); return s.W[list(s.F[f])].mean(0), m.normalized()
    def carry(s, w, p, n=None):
        """Where that place takes a point (a direction) of the rest pose."""
        M = np.einsum('b,bij->ij', w, s.M[:, :3]); return Vector(M @ (*p, 1.)), Vector(M[:, :3] @ np.array(n)).normalized() if n is not None else None
    def holds(s, w, n0):
        """How far what lay on this place still lies there: all the way on what faces up; on what stands upright as long as she does (as she bows it swings plumb, along her or off her); not at all under her."""
        n, up = s.carry(w, (0, 0, 0), n0)[1], s.carry(w, (0, 0, 0), (0, 0, 1))[1]; return max(ramp((n.z - .1) / .4), ramp((up.z - .8) / .15)) * ramp((n.z - min(-.1, n0.z) + .35) / .35)

def spread(X, m):
    """m of these points, as far from each other as can be."""
    c = [int(np.linalg.norm(X - X.mean(0), axis=1).argmax())]; d = np.linalg.norm(X - X[c[0]], axis=1)
    while len(c) < min(m, len(X)): c.append(int(d.argmax())); d = np.minimum(d, np.linalg.norm(X - X[c[-1]], axis=1))
    return np.array(c)

class Locks:
    """Each chain of hanging hair: which of its bones lie on her, and the way they lie. skin: {chain: (its points as modelled, how much each hangs on her head and on every bone)} (clip.py lock_skin)."""
    def __init__(s, arm, trunk, chains, skin):
        s.t = trunk; s.at = {}; B = arm.data.bones
        for c, bs in chains.items():
            J = [B[bs[0]].head_local.copy()] + [B[b].tail_local.copy() for b in bs]; lie = []; V, W = skin.get(c, (np.zeros((0, 3)), np.zeros((0, 1 + len(bs)))))
            for i, b in enumerate(bs):
                X = V[W.argmax(1) == i + 1] if len(V) else V; u = (X - np.array(J[i])) @ np.array(J[i + 1] - J[i]) / B[b].length ** 2; X = X[u > .55]; g = trunk.S0.off(X[spread(X, 24)])[0] if len(X) else (); lie.append(near(max(0., min(g))) if len(X) else 0.)
            s.at[c] = dict(cord=trunk.hair.get(c, {}).get('cord', False), fat=over.fat(V, W, J), J=J, lie=lie, spot=[trunk.spot(p) for p in J], V=V, W=W)
    def path(s, c):
        """The way this lock lies on her now, from its root down and on past its tip, and how much each bone keeps to it."""
        a = s.at[c]; P, hold = [], [1.]
        for p, (w, n0) in zip(a['J'], a['spot']): P.append(np.array(s.t.carry(w, p)[0])); hold.append(s.t.holds(w, n0))
        P.append(P[-1] + (P[-1] - P[-2]) * 2); X = np.array(P); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; x = np.linspace(0, d[-1], 80)
        return np.stack([np.interp(x, d, X[:, k]) for k in range(3)], 1), [l * h for l, h in zip(a['lie'], hold[2:])]
    @staticmethod
    def along(path, p, L):
        """Which way a bone goes from here to end on the way, a bone's length on (a lock slides along itself as her head comes nearer or goes), and how far that can be asked of it: a short one far off the way would fold up."""
        d = np.linalg.norm(path - np.array(p), axis=1); i = int(d.argmin()); k = next((k for k in range(i + 1, len(d)) if d[k] >= L), None)
        near_ = 1 - ramp((d[i] / L - .4) / .5)
        if k is None: return (Vector(path[-1]) - p).normalized(), near_
        u = (L - d[k - 1]) / max(d[k] - d[k - 1], 1e-9) if d[k - 1] < L else 0.; return (Vector(path[k - 1] + (path[k] - path[k - 1]) * u) - p).normalized(), near_

def yaw(q):
    """Only the turn about the plumb line: what hangs turns with a head, it does not tilt with it."""
    l = math.hypot(q.w, q.z); return Quaternion((q.w / l, 0, 0, q.z / l)) if l > 1e-6 else Quaternion()

def turned(a, b):
    """The least turns from direction a to each of b."""
    v = np.cross(a, b); K = np.zeros((len(b), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]; return np.eye(3) + K + K @ K / np.maximum(1 + b @ a, 1e-6)[:, None, None]

class Settle:
    """The hair of a whole clip laid on her at once. How it swings with nothing in its way is given; what is looked for is the least each bone must be turned aside in every frame so that no lock is in her or in an arm. What a frame needs is spread over the frames beside before it counts: a lock begins to give
    way a little before it is touched and comes back a little after, and nothing can jump; its own swing stays as quick as it was, for only the push is spread."""
    SPAN = 2.5; SWEEPS = 18; GAIN = 1.4; LEAK = .94; POINTS = 48; DEEP = -.012; BACK = .9      # frames a push is spread over; how often all is looked at; how much of what is missing is given each time, and kept of what was given (what no turn can mend must not pile up); points a chain; modelled further in than this a point is rooted in her
    def __init__(s, trunk, Ms, arms, loop, pad, dressed):
        """Ms: her trunk's bones in every frame (Trunk.M); arms: frames x capsules x 7; dressed: how much thicker a sleeve makes them."""
        s.n = len(arms); s.arms = np.array(arms, float); s.pad, s.dressed = pad, dressed; s.S0 = trunk.S0 if trunk else None; s.t = trunk; s.Ms = Ms; s.fore = float(trunk.arm.data.bones['neck'].head_local.y) if trunk else 0.; s.S = [trunk.skin(M) for M in Ms] if trunk else []; r = int(3 * s.SPAN) + 1; g = np.exp(-.5 * (np.arange(-r, r + 1) / s.SPAN) ** 2); i = np.arange(s.n)[:, None] + np.arange(-r, r + 1); i = i % s.n if loop else np.clip(i, 0, s.n - 1); s.even = np.zeros((s.n, s.n))
        for f in range(s.n): np.add.at(s.even[f], i[f], g / g.sum())
    def aside(s, p, q, lay, fat=0., front=False):
        """How far the arms push the end q of a bone from p: halfway along and at its end, backward rather than forward. What lies on her lies under the sleeve: only the arm itself moves it. fat: a braid is as thick as it is; one that hangs before her goes in front of a forearm, not into her."""
        out = np.zeros((s.n, 3))
        for k in range(s.arms.shape[1]):
            a, b, r = s.arms[:, k, :3], s.arms[:, k, 3:6], s.arms[:, k, 6] + max(fat, s.dressed * (1 - lay)) + s.pad; ab = b - a
            for t, gain in ((.5, 1.6), (1., 1.)):
                x = p + (q - p) * t + out * t; w = np.clip(dot(x - a, ab) / np.maximum(dot(ab, ab), 1e-9), 0, 1); d = x - a - w[:, None] * ab; l = np.linalg.norm(d, axis=1); d[:, 1] = np.minimum(d[:, 1] - .3 * r, 0.) if front else np.maximum(d[:, 1] + .3 * r, 0.); out += nrm(d) * (np.maximum(0, r - l) * gain)[:, None]
        return out
    @staticmethod
    def carry(V, W, J, R, H, Y):
        """The points of a chain's locks (V, W: Locks.at) in every frame. J its joints, R their rest directions, H how her head is turned, Y the joints now."""
        P = (np.einsum('fij,mj->fmi', H, V - J[0]) + Y[:, :1]) * W[:, :1]
        for i, r in enumerate(R): P = P + (np.einsum('fij,mj->fmi', turned(r, nrm(Y[:, i + 1] - Y[:, i])), V - J[i]) + Y[:, i:i + 1]) * W[:, i + 1:i + 2]
        return P
    def lay(s, at, H, X):
        """at: Locks.at of a chain; H: frames x 3 x 3; X: frames x joints x 3, as it swings. -> X laid on her"""
        J = np.array(at['J']); R = nrm(np.diff(J, axis=0)); L = np.linalg.norm(np.diff(X[0], axis=0), axis=1); k, n = len(R), s.n; V, W, hold = at['V'], at['W'], np.array(at['lie']) * s.BACK; D = nrm(np.diff(X, axis=1)); U = np.zeros((n, k, 3)); Y = X.copy(); d = np.empty_like(D)
        cord = over.Outside(s.t, s.Ms, V, s.t.F + s.t.Ft) if at['cord'] and s.S and len(V) else None; tail = over.tails(s.t, s.Ms, V) if s.S and len(V) and not cord else None
        if s.S and len(V): g0 = cord.rest() if cord else s.S0.off(V)[0]; i = np.flatnonzero((g0 > s.DEEP) & (g0 < .09) & (W[:, 0] < .97)); i = i[spread(V[i], s.POINTS * (2 if cord else 1))] if len(i) else i; V, W, keep = V[i], W[i], np.minimum(CLEAR, g0[i]); [q.only(i) for q in (cord, tail) if q]      # what was modelled a little inside may stay so
        else: V = V[:0]
        even = s.even @ s.even if max(at['fat']) > 0 else s.even      # a braid is heavy: it gives way more slowly than a strand
        before = max(at['fat']) > 0 and J[-1][1] < s.fore - .02; lever = np.zeros((len(V), k)); heard = [None] * n; look = np.ones(n, bool)      # how far each point goes along with the end of each bone: all the way out on that bone, and less with every bone after it, which strives back to where it lay
        for i in range(k):
            a = 0.
            for j in range(i, k): b = 1. if j == i else a * (1 - hold[j]); lever[:, i] += W[:, j + 1] * (a + (b - a) * np.clip((V - J[j]) @ R[j] / L[j], 0, 1.2)); a = b
        for z in range(s.SWEEPS + 1):
            v = np.einsum('fg,gkj->fkj', even, U); v = v / (1 + np.linalg.norm(v, axis=2, keepdims=True) ** 4) ** .25
            for i in range(k): d[:, i] = nrm(D[:, i] * (1 - hold[i]) + nrm(X[:, i + 1] - Y[:, i]) * hold[i] + v[:, i]); Y[:, i + 1] = Y[:, i] + d[:, i] * L[i]      # lifted over a shoulder, a lock comes back to where it lies
            if z == s.SWEEPS: return Y
            push = np.stack([s.aside(Y[:, i], Y[:, i + 1], at['lie'][i], at['fat'][i], before) for i in range(k)], 1); E = np.zeros((n, k, 3)); P = s.carry(V, W, J, R, H, Y) if len(V) else None; fresh = z in (0, 2, 5, 10, 17); look |= fresh
            for f in np.flatnonzero(look) if len(V) else ():
                if cord: g, N = cord.off(f, P[f])
                elif fresh: g, N = s.S[f].off(P[f]); i = np.flatnonzero(g < .03); heard[f] = i, s.S[f].heard(P[f, i], .015) if len(i) else i      # between looks at all of it only what is near counts
                else: i, h = heard[f]; g, N = np.full(len(V), 9.), np.zeros((len(V), 3)); g[i], N[i] = s.S[f].off(P[f, i], h) if len(i) else (9., 0.)
                if tail:
                    a, b = tail.off(f, P[f]); m = a < g; g, N = np.where(m, a, g), np.where(m[:, None], b, N)
                look[f] = g.min() < .03 or bool(tail); w = ss((.012 + keep - g) / .012)[:, None] * lever
                for i in np.flatnonzero(np.abs(push[f]).max(1) > 0):       # an arm does not push into her what is near her, nor does it lift over itself what lies on her: that slides aside
                    m = nrm((N * w[:, i:i + 1]).sum(0)); o = push[f, i] @ m; push[f, i] -= m * o * min(1., 2 * w[:, i].max()) * (1. if o < 0 else at['lie'][i])
                q = np.flatnonzero(g < keep + .02); G = lever[q][:, :, None] * (N[q][:, None] - (N[q] @ d[f].T)[:, :, None] * d[f]); G2 = (G ** 2).sum((1, 2)); miss = np.minimum(keep[q] - g[q], .02) * ss((np.sqrt(G2) - .25) / .35); G2 = np.maximum(G2, .2)      # only what turns a bone helps: a point at its root, or one that would have to be drawn out along it, asks for nothing
                for _ in range(4):
                    for m in range(len(q)):
                        r = miss[m] - (G[m] * E[f]).sum()
                        if r > 0: E[f] += G[m] * (r / G2[m])
            U = U * s.LEAK + s.GAIN * (E + push) / L[:, None]

class Watch:
    """Does a lock lie where it was laid? Each lock in bands from its root down, against her surface. obs: the parts that hang (class hair)."""
    LIFT, LEVEL, HELD, SUNK = .014, .25, 15, .012      # further off her than it was modelled by this, or its lower half this near to level, for longer than a swing lasts (frames), or this much further in her for a third of that: a fault
    def __init__(s, trunk, obs):
        s.t = trunk; s.bands = {}
        for o in obs:
            X = np.array([v.co for v in o.data.vertices]); z = X[:, 2]; k = max(3, min(10, round(np.ptp(z) / .02))); cut = np.linspace(z.max(), z.min(), k + 1); B = []
            for a, b in zip(cut, cut[1:]):
                i = np.flatnonzero((z <= a + 1e-6) & (z >= b - 1e-6))
                if not len(i): continue
                g = trunk.S0.off(X[i])[0].min(); w, n = trunk.spot(Vector(X[i].mean(0))); B.append(dict(i=i, c=X[i].mean(0), gap=min(g, 1.), w=w, n=n))
            if len(B) > 2: s.bands[o.name] = B
    def aslant(s):
        """As modelled: a lock in the air in front of her that does not hang plumb. {part: (how far off her, from z, to z)}"""
        out = {}; mid = s.t.arm.data.bones['neck'].head_local.y
        for p, B in s.bands.items():
            run = []; best = (0., None)
            for a, b in zip(B, B[1:]):
                d = b['c'] - a['c']; h = math.hypot(d[0], d[1])
                if min(a['gap'], b['gap']) > .009 and max(a['c'][1], b['c'][1]) < mid and b['n'].y < -.25 and h > .5 * abs(d[2]): run.append((h, a, b))
                else: run = []
                if sum(r[0] for r in run) > best[0] and max(b['gap'] for _, _, b in run) > .014: best = (sum(r[0] for r in run), list(run))
            if best[0] > .02: r = best[1]; out[p] = (max((x['gap'] for _, a, b in r for x in (a, b) if x['gap'] < 1.), default=.05), r[0][1]['c'][2], r[-1][2]['c'][2])
        return out
    def look(s, V):
        """In the pose the trunk has now, V: {part: its points}. {part: (how much further off her than modelled, the height of that place as modelled, where it is, its lower half's direction up or down if it hung as modelled, how much deeper in her than modelled)}"""
        out = {}
        for p, B in s.bands.items():
            X = V[p]; up = (0., 0., None); deep = (0., None)
            for b in B:
                if b['gap'] > .012: continue
                g = min(.06, s.t.S.off(X[b['i']])[0].min()); deep = max(deep, (min(0., b['gap']) - g, X[b['i']].mean(0)), key=lambda q: q[0]); g -= max(0., b['gap'])
                if s.t.holds(b['w'], b['n']) < .7: continue                # she bows, leans back or lies: it hangs off her
                if g > up[0]: up = (g, float(b['c'][2]), X[b['i']].mean(0))
            k = len(B) // 2; d0 = B[-1]['c'] - B[k]['c']; d = X[B[-1]['i']].mean(0) - X[B[k]['i']].mean(0); out[p] = (*up, float(d[2] / np.linalg.norm(d)) if d0[2] < -.6 * np.linalg.norm(d0) else -1., *deep)
        return out
    def faults(s, L):
        """L: look() of every frame, in order -> [(words, frames, the worst, where)]"""
        out = []
        for p in s.bands:
            for bad, say, long, size, at in (
                    (lambda q: q[0] > s.LIFT, lambda q: f'floats {q[0] * 1000:.0f} thousandths off where it lay on her (z {q[1]:.2f} as modelled)', s.HELD, 0, 2),
                    (lambda q: q[3] > -s.LEVEL, lambda q: 'stands out level like a wire', s.HELD, 3, 2), (lambda q: q[4] > s.SUNK, lambda q: f'goes {q[4] * 1000:.0f} thousandths into her', s.HELD // 3, 4, 5)):
                run, best = [], []
                for f, q in enumerate(L):
                    run = run + [f] if bad(q[p]) else []; best = run if len(run) > len(best) else best
                if len(best) > long: w = max(best, key=lambda f: L[f][p][size]); out.append((f'{p} {say(L[w][p])}, frames {best[0] + 1}-{best[-1] + 1}, most at {w + 1}. Look from the side: an arm or a hand on it wants more room; nothing there: a fault of the kit, say so in NOTES.md', [f + 1 for f in best], w + 1, L[w][p][at]))
        return out
