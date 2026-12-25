"""What hanging hair lies on (clip.py Springs, anim_check.py, rig_check.py): her trunk as one sees it, skin and clothes (not her face: a lock beside the jaw is flung out as she nods, squeezed between it and her neck), posed vertex by vertex with its swinging bust, and for each lock where on it the maker laid it.
A lock hangs from her head but lies on her chest: carried by the head alone it goes stiffly along as the head turns or the chest sinks, and stands in the air in front of her; from the front nobody sees it.
"""
import math
import numpy as np
from mathutils import Vector, Quaternion
from mathutils.bvhtree import BVHTree

LIMBS = ('UpperArm', 'LowerArm', 'Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little', 'LowerLeg', 'Foot', 'Toes', 'Elbow')
CLEAR = .002; NEAR, FAR = .010, .025; MOST = .004      # how far a lock keeps off her; a lock this near lies on her, one this far hangs beside her; the most she moves it out in a third of a frame (it is lifted, it does not snap)
ramp = lambda x: (lambda u: u * u * (3 - 2 * u))(max(0., min(1., x)))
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

class Trunk:
    def __init__(s, arm, info, obs, low=0.):
        """low: nothing further down is looked at (the lowest hair)."""
        s.arm = arm; cls = info['classes']; s.F = []; ix = {}; V, F, W = [], [], []; n = 0
        for o in obs:
            if o.type != 'MESH' or cls.get(o.name) not in ('skin', 'cloth', 'band', 'skirt', 'sleeve') or o.name in (info.get('sheets') or {}) or o.name.startswith('hand'): continue
            gi = {g.index: g.name for g in o.vertex_groups}; rows = [[(gi[g.group], g.weight) for g in v.groups if gi[g.group] in arm.data.bones] for v in o.data.vertices]; X = np.array([v.co for v in o.data.vertices])
            ok = np.array([bool(r) and not any(x in max(r, key=lambda q: q[1])[0] for x in LIMBS) for r in rows]) & (X[:, 2] > low)
            for r in rows: [ix.setdefault(b, len(ix)) for b, _ in r]
            V.append(X); W += [[(ix[b], w) for b, w in r] for r in rows]; F += [tuple(i + n for i in p.vertices) for p in o.data.polygons if all(ok[i] for i in p.vertices)]; n += len(X)
        if not F: return
        V = np.vstack(V); F = outer(V, F); use = np.unique([i for f in F for i in f]); new = {int(i): k for k, i in enumerate(use)}; s.F = [tuple(new[i] for i in f) for f in F]; s.V0 = np.c_[V[use], np.ones(len(use))]; s.names = list(ix); s.W = np.zeros((len(use), len(ix)))
        for k, i in enumerate(use):
            for b, w in W[i]: s.W[k, b] += w
        s.W /= np.maximum(s.W.sum(1, keepdims=True), 1e-9); s.rest = {b: np.array(arm.data.bones[b].matrix_local.inverted()) for b in s.names}; s.T = s.T0 = BVHTree.FromPolygons(s.V0[:, :3].tolist(), s.F)
    def pose(s):
        """Her surface as she is posed now."""
        A = np.array(s.arm.matrix_world); s.M = np.array([A @ np.array(s.arm.pose.bones[b].matrix) @ s.rest[b] for b in s.names]); s.T = BVHTree.FromPolygons(np.einsum('nb,bij,nj->ni', s.W, s.M[:, :3], s.V0).tolist(), s.F)
    def off(s, p, rest=False):
        """How far a point is off her (negative: inside) and which way is out; far away: None."""
        c, n, _, d = (s.T0 if rest else s.T).find_nearest(p, .06)
        if c is None: return None, None
        x = (p - c).dot(n); return (x, n) if x < 0 and -x > .5 * d else (d, (p - c) / d if d > 1e-6 else n)      # past the rim of a collar is not inside it
    def spot(s, p):
        """The place on her a point lies nearest to: its weights, which way it faces (with what is round it: one small face says little)."""
        c, n, f, _ = s.T0.find_nearest(p); m = sum((q[1] for q in s.T0.find_nearest_range(c, .02) if q[1].dot(n) > 0), Vector()); return s.W[list(s.F[f])].mean(0), m.normalized()
    def carry(s, w, p, n=None):
        """Where that place takes a point (a direction) of the rest pose."""
        M = np.einsum('b,bij->ij', w, s.M[:, :3]); return Vector(M @ (*p, 1.)), Vector(M[:, :3] @ np.array(n)).normalized() if n is not None else None
    def holds(s, w, n0):
        """How far what lay on this place still lies there: all the way on what faces up; on what stands upright as long as she does (as she bows it swings plumb, along her or off her); not at all under her."""
        n, up = s.carry(w, (0, 0, 0), n0)[1], s.carry(w, (0, 0, 0), (0, 0, 1))[1]; return max(ramp((n.z - .1) / .4), ramp((up.z - .8) / .15)) * ramp((n.z - min(-.1, n0.z) + .35) / .35)

class Locks:
    """Each chain of hanging hair: which of its bones lie on her, and the way they lie. skin: {bone: [(point from the bone's root as modelled, lever)]} (clip.py lock_skin)."""
    def __init__(s, arm, trunk, chains, skin):
        s.t = trunk; s.at = {}; B = arm.data.bones
        for c, bs in chains.items():
            J = [B[bs[0]].head_local.copy()] + [B[b].tail_local.copy() for b in bs]; lie = []; pts = {}
            for b in bs:
                q = [(x, u, trunk.off(B[b].head_local + x, True)[0]) for x, u in skin.get(b, ())]; low = [g for _, u, g in q if u > .55 and g is not None]
                lie.append(near(max(0., min(low))) if low else 0.); pts[b] = [(x, u, min(CLEAR, 1. if g is None else g)) for x, u, g in q if g is None or g > -.004]      # what was modelled a little inside may stay so; what is rooted deep in her says nothing
            s.at[c] = dict(J=J, lie=lie, pts=pts, spot=[trunk.spot(p) for p in J])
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
    def clear(s, b, root, turned, more=0.):
        """How far the end of a bone must move so that no point of its lock is in her. more: how far something else has just pushed it."""
        e = Vector()
        for q, u, keep in s.at[b.rsplit('.', 1)[0]]['pts'][b]:
            x, n = s.t.off(root + turned @ q + e * u)
            if x is not None and x < keep: e += n * ((keep - x) / u)
        return e if e.length < MOST + more else e * ((MOST + more) / e.length)

def yaw(q):
    """Only the turn about the plumb line: what hangs turns with a head, it does not tilt with it."""
    l = math.hypot(q.w, q.z); return Quaternion((q.w / l, 0, 0, q.z / l)) if l > 1e-6 else Quaternion()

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
                g = [x for x in (trunk.off(Vector(X[j]), True)[0] for j in i) if x is not None]; w, n = trunk.spot(Vector(X[i].mean(0))); B.append(dict(i=i, c=X[i].mean(0), gap=min(g) if g else 1., w=w, n=n))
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
                g = [x for x in (s.t.off(Vector(X[j]))[0] for j in b['i']) if x is not None]; g = min(g) if g else .06; deep = max(deep, (min(0., b['gap']) - g, X[b['i']].mean(0)), key=lambda q: q[0]); g -= max(0., b['gap'])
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
