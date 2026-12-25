"""Long thin hair over what stands out on her: a bow on her back, a tail, a flared skirt, the end of a braid with its ribbon.
Pushed off her clothes point by point (fit.clear) such a lock tears: it goes in on one side of a bow and comes out on the other, a kink at each, and a brush under a ribbon ends in splinters. Here it is a cord, as in hang.py: its middle line is lifted, by one slow curve, until all of the lock lies outside the outermost thing under it.
  find    which locks are cords: long, narrow, with no neighbour beside them; strands wound round each other are one, and what is tied into them (a ribbon, the brush, a stray end) rides on them
  Cord    one of them; from the ribbon at its end on it is one solid thing
  lay     all cords over her, at the length they were made
wear.py finds them as the hair was made and lays them last, over all she has on; rig.py asks `narrow` how many bones a lock wants."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mq import fit as K
from mq.hang import Lock, NODES, pieces, unit, turned
WIDE, LONG, GAP, REACH = .055, 4., .004, .17                              # a cord is no further from its middle than this, and so many times as long; how far it keeps off; what stands out further than this beyond it is not under it

def edges(Q): return np.unique(np.sort(np.array([(q[k - 1], q[k]) for q in Q for k in range(len(q))]), axis=1), axis=0)
def sample(k, m=24): s = np.linspace(0, 1, m); f = k.s0 / k.s0[-1]; return np.stack([np.interp(s, f, k.C[:, i]) for i in range(3)], 1)

def find(V, E, low):
    """V, E: the points and edges of a hairstyle as it was made; low: where the head ends -> [Cord]"""
    lab = pieces(V, E); n = lab.max() + 1; at = [np.where(lab == c)[0] for c in range(n)]; L = {}; hang = V[:, 2] < low
    for c, i in enumerate(at):
        X = V[i]
        if len(i) < 12 or X[:, 2].max() < low or X[:, 2].min() > low - .10: continue
        new = np.full(len(V), -1); new[i] = np.arange(len(i)); k = Lock(X, new[E[lab[E[:, 0]] == c]])
        if not k.sheet: k.wide = float(np.percentile(np.linalg.norm(k.off, axis=1), 80)); L[c] = k
    ids = list(L); near = np.zeros((len(ids),) * 2)
    for a, x in enumerate(ids):
        for b, y in enumerate(ids[:a]):
            d = sample(L[x]) - sample(L[y]); e = np.linalg.norm(d, axis=1); near[a, b] = abs(L[x].s0[-1] / L[y].s0[-1] - 1) < .35 and np.median(e) < 1.4 * max(L[x].wide, L[y].wide) and np.linalg.norm(d.mean(0)) < .6 * e.mean()      # wound round each other: now on this side of it, now on that
    g = connected_components(coo_matrix(near), directed=False)[1] if ids else []
    loose = [c for c in range(n) if len(at[c]) and V[at[c], 2].max() < low]; tree = {c: cKDTree(V[at[c]]) for c in loose}; out = []; T = np.array([[tree[a].query(V[at[b]])[0].min() < .006 for b in loose] for a in loose]) if loose else None; tie = connected_components(coo_matrix(T), directed=False)[1] if loose else []      # what begins below the head sits on something; a knot, its loops and ends: one piece
    for q in range(max(g, default=-1) + 1):
        m = [ids[a] for a in range(len(ids)) if g[a] == q]; i = np.concatenate([at[c] for c in m]); kd = cKDTree(V[i]); r = [[c for c, t in zip(loose, tie) if t == u] for u in range(max(tie, default=-1) + 1)]; r = [x for x in r if min(kd.query(V[at[c]])[0].min() for c in x) < .008]
        k = Cord(V, [L[c] for c in m], [at[c] for c in m], [np.concatenate([at[c] for c in x]) for x in r]); own = np.zeros(len(V), bool); own[k.i] = True; other = hang & ~own; w = V[i][hang[i]]
        side = float(np.mean(cKDTree(V[other]).query(w)[0] < .02)) if other.any() and len(w) else 0.
        if k.wide < WIDE and k.s0[-1] > LONG * k.wide and side < .15: out.append(k)
    return out

class Cord(Lock):
    """i: its points among all of the hair; s: how far along its middle line C each lies; off: its place beside it. Points tied together have one s."""
    def __init__(k, V, L, at, ride):
        k.sheet = False
        if len(L) == 1: k.C, k.s0, k.s = L[0].C, L[0].s0, L[0].s
        else:
            C = np.mean([sample(l, NODES) for l in L], 0); k.C = C; k.s0 = k.far(C); X = V[np.concatenate(at)]; k.s = k.s0[cKDTree(C).query(X)[1]]
        k.T = k.along(k.C); own = np.concatenate(at); I, S = [own], [k.s]; end = k.s0[-1]; kd = cKDTree(k.C)
        for r in ride:
            d, j = kd.query(V[r]); u = float(k.s0[j[np.argsort(cKDTree(V[own]).query(V[r])[0])[:4]]].mean()); long = V[r][:, 2].min() < V[own][:, 2].min() + .01 or k.s0[j].max() > .97 * k.s0[-1]
            if long: end = min(end, float(k.s0[j].min()))                 # a ribbon and all that comes after it
            I.append(r); S.append(np.full(len(r), u))
        k.end = end; k.i = np.concatenate(I); k.s = np.minimum(np.concatenate(S), end); k.s = np.where(np.concatenate([np.full(len(r), len(r) and q > 0 and s[0] >= end - .02) for q, (r, s) in enumerate(zip(I, S))]), end, k.s); k.start(V)
    def start(k, V): k.V = V[k.i]; k.off = k.V - k.at(k.s, k.s0, k.C); k.turn = 1.; k.wide = float(np.percentile(np.linalg.norm(k.off[k.s < k.end], axis=1), 80)) if (k.s < k.end).any() else 0.
    def moved(k, V):
        """The same cord on points that have moved with her head (another size, another height)."""
        r = K.rigid(k.V, V[k.i], .3, 3.); k.C = r(k.C); k.s = k.s * (f := k.far(k.C)[-1] / k.s0[-1]); k.end *= f; k.s0 = k.far(k.C); k.T = k.along(k.C); k.start(V); return k

def lift(k, tree, mid, low, rounds=6):
    """How far each node of a cord must go out from her middle (x, y): one slow curve that is nowhere less than what a point there needs. Out is rather straight back (or forward) than aside: a bow is wide and flat. -> its points"""
    n = NODES; m = max(4, round(n * max(.05, .11 * k.s0[-1]) / k.s0[-1])); have = np.zeros(n); want = np.zeros(n); h = np.hanning(2 * m + 3)[1:-1]; h /= h.sum(); P = k.V; node = np.clip(np.searchsorted(k.s0, k.s), 0, n - 1)
    even = lambda x: np.convolve(np.pad(x, m, 'edge'), h, 'valid'); d = unit((k.C[:, :2] - mid) * [.4, 1.]); u = unit(np.stack([even(d[:, 0]), even(d[:, 1]), np.zeros(n)], 1)); root = K.smooth(k.s0 / (.6 * m / n * k.s0[-1] + .02))
    for _ in range(rounds):
        need = np.zeros(len(P))
        for j in np.where(P[:, 2] < low)[0]:
            e = Vector(u[node[j]]); hit = tree.ray_cast(Vector(P[j]) + e * REACH, -e, REACH + GAP); need[j] = 0. if hit[0] is None else REACH - hit[3] + GAP
        if need.max(initial=0) < 5e-4: break
        x = np.zeros(n); np.maximum.at(x, node, np.where(need > 0, have[node] + need, 0.)); want = np.maximum(want, x); have = even(np.array([want[max(0, a - m):a + m + 1].max() for a in range(n)])) * root; P = k.lay(u * have[:, None])
    return P, float(have.max())

def off_arms(X, W, B, r=.075):
    """Which points of what she wears are no part of an arm or its sleeve, for hair hangs beside those: a bow as wide as her back takes its weights from an arm too, but it is not near one."""
    arm = [b for b in B if any(q in b for q in ('UpperArm', 'LowerArm', 'Hand'))]; w = np.array([sum(x for b, x in q if b in arm) for q in W]) > .5; d = np.full(len(X), 9.)
    for b in arm: p, q = (np.asarray(e, float) for e in B[b][:2]); v = q - p; t = np.clip((X - p) @ v / max(v @ v, 1e-9), 0, 1); d = np.minimum(d, np.linalg.norm(X - p - t[:, None] * v, axis=1))
    return ~w | (d > r)

def lay(V, cords, tree, mid, low):
    """-> V with every cord on her, how far the furthest went out"""
    V = V.copy(); most = 0.
    for k in cords: V[k.i], w = lift(k.moved(V), tree, np.asarray(mid, float), low); most = max(most, w)
    return V, most

def drape(V, Q, tail, tree, mid, only, thick=.055, wide=.075, rounds=4):
    """A curtain of hair over a tail that comes up under it: all locks go out together where one of them meets it, a soft hill; pushed off its nearest side one by one, half of them went under it. thick: no more of a tail than this is reached over. Q: the hair's faces; tail: the tail's points. Only locks that go on down past a good part of it: hair that ends at a tail's tip lies beside it. -> points, how far the furthest went"""
    V0 = V; lab = pieces(V, edges(Q)); foot = np.full(lab.max() + 1, 9.); np.minimum.at(foot, lab, V[:, 2]); hi, lo = tail[:, 2].max(), tail[:, 2].min(); only = only * (foot[lab] < hi - .4 * (hi - lo)); idx = np.where(only > 0)[0]
    if not len(idx): return V, 0.
    d = (V0[:, :2] - mid) * [.6, 1.]; u = unit(np.c_[d, np.zeros(len(V))]); kd = cKDTree(V0); have = np.zeros(len(V))
    for _ in range(rounds):
        need = np.zeros(len(V))
        for j in idx:
            e = Vector(u[j]); hit = tree.ray_cast(Vector(V[j]) + e * thick, -e, thick + GAP); need[j] = 0. if hit[0] is None else thick - hit[3] + GAP
        q = np.where(need > 5e-4)[0]
        if not len(q): break
        want = have.copy()
        for j in q: i = np.array(kd.query_ball_point(V0[j], 1.6 * wide)); r = np.linalg.norm(V0[i] - V0[j], axis=1); want[i] = np.maximum(want[i], (have[j] + need[j]) * K.smooth(1.25 * (1 - r / (1.6 * wide))))
        have = np.minimum(want, 1.1 * thick); V = V0 + u * (have * K.smooth(only))[:, None]
    return V, float(have.max())

def narrow(X, root, ends=(), beside=None):
    """X: the points of the locks on one chain, below `root`. ends: the points of each thing tied into them further down; beside: those of all other hair there. -> the heights of the chain's joints from the root down, and whether the last bone is that end; or None when it is no cord: more and shorter bones than a curtain of hair wants, for it goes over a bow's edge; and from a ribbon near its end on, one."""
    lo = X[:, 2].min(); L = root - lo; mids = []
    if beside is not None and len(beside) and np.mean(cKDTree(beside).query(X)[0] < .02) > .15: return None      # one of a curtain
    for a in np.linspace(root, lo, 13)[:-1]:
        q = X[(X[:, 2] <= a) & (X[:, 2] >= a - L / 12)]
        if len(q) > 3: mids.append(np.linalg.norm(np.ptp(np.percentile(q[:, :2], (8, 92), axis=0), axis=0)))
    if L < .12 or not mids or np.median(mids) > 2 * WIDE or L < LONG * .5 * np.median(mids) * .8: return None
    tie = [e[:, 2].max() for e in ends if e[:, 2].min() < lo + .35 * L]; tie = max((z for z in tie if z < lo + .5 * L), default=None); end = lo if tie is None else tie
    k = int(np.clip(np.ceil((root - end) / .055), 2, 9)); return [*np.linspace(root, end, k + 1), *([lo] if tie is not None else [])], tie is not None

def along(z, J, tied):
    """How much each point at height z hangs on each bone of a chain with joints at heights J: between the two nearest bone middles; tied: what hangs below the last joint but one is one solid thing."""
    J = np.array(J); k = len(J) - 1; t = np.interp(-z, -J, np.arange(k + 1.)); W = np.stack([np.clip(1 - np.abs(np.clip(t, .5, k - .5) - (i + .5)), 0, 1) for i in range(k)], 1)
    if tied:
        w = K.smooth((t - (k - 1.6)) / .6); u = np.clip(t, .5, k - 1.5); W = np.stack([np.clip(1 - np.abs(u - (i + .5)), 0, 1) for i in range(k)], 1) * (1 - w)[:, None]; W[:, -1] = w
    return W

def seat(V, F, tree, deep=.003, reach=.03):
    """The open foot of an ear stands off the hair on one side, a straight hard edge in the air: it is drawn down until its rim is in the hair, and what is above it follows, less and less."""
    n = {}; [n.__setitem__(e, n.get(e, 0) + 1) for q in F for e in (tuple(sorted((q[k - 1], q[k]))) for k in range(len(q)))]; rim = sorted({v for e, c in n.items() if c == 1 for v in e})
    if len(rim) < 3: return V, 0.
    z = V[:, 2]; hi, lo = z.max(), z[rim].min(); rim = np.array([v for v in rim if z[v] < lo + .45 * (hi - lo)])
    if len(rim) < 3: return V, 0.
    c, N, s = K.closest(tree, V[rim], reach); s = np.nan_to_num(s); d = -N * np.clip(s + deep, 0, reach)[:, None]; q, j = cKDTree(V[rim]).query(V, k=min(6, len(rim))); w = 1 / (q + 1e-4) ** 2; w /= w.sum(1)[:, None]; near = K.smooth(1 - q[:, 0] / (.42 * (hi - lo)))
    return V + (d[j] * w[..., None]).sum(1) * near[:, None], float(np.linalg.norm(d, axis=1).max())

def fat(V, W, J):
    """How thick each bone's stretch of a lock is all round, when it is a braid: 0 for a strand or a sheet of hair, which gives way as one is used to (lies.Settle.aside)."""
    out = []
    for i in range(len(J) - 1):
        q = V[W.argmax(1) == i + 1] if len(V) else V; a = np.array(J[i + 1] - J[i])
        if len(q) < 12 or not np.linalg.norm(a): out.append(0.); continue
        a = a / np.linalg.norm(a); o = q - q.mean(0); o = o - np.outer(o @ a, a); u, v = np.sqrt(np.maximum(np.linalg.eigvalsh(o.T @ o / len(o))[1:], 0)); out.append(float(1.3 * u) if u > .45 * v and u > .009 else 0.)
    return out if min(out[:-1], default=0.) > 0 else [0.] * len(out)

class Outside:
    """How far each point of a cord is off the outermost thing under it, seen from outside, in every frame of a clip (lies.Settle). The nearest surface alone does not know which side is right: once a lock has swung through the near loop of a bow, the inside of that loop sends it further in."""
    R, NEAR = .10, .035
    def __init__(s, trunk, Ms, V, F, aside=.4, R=None):
        s.t, s.V, s.Ms, s.F, s.R = trunk, V, Ms, F, R or s.R; mid = trunk.arm.data.bones['head'].head_local; s.u = unit(np.c_[(V[:, :2] - [mid.x, mid.y]) * [aside, 1.], np.zeros(len(V))]); b = next(trunk.names.index(b) for b in ('hips', 'spine', 'chest', 'upperChest') if b in trunk.names); s.turn = [M[b][:3, :3] for M in Ms]; s.trees = {}
    def only(s, i): s.V, s.u = s.V[i], s.u[i]
    def tree(s, f):
        if f not in s.trees: s.trees[f] = BVHTree.FromPolygons(np.einsum('nb,bij,nj->ni', s.t.W, s.Ms[f][:, :3], s.t.V0).tolist(), s.F)
        return s.trees[f]
    def cast(s, tree, P, U):
        g = np.full(len(P), 9.)
        for j, (p, u) in enumerate(zip(P, U)):
            e = Vector(u); hit = tree.ray_cast(Vector(p) + e * s.R, -e, s.R + s.NEAR)
            if hit[0] is not None: g[j] = hit[3] - s.R
        return g
    def rest(s): return np.minimum(s.cast(BVHTree.FromPolygons(s.t.V0[:, :3].tolist(), s.F), s.V, s.u), .05)      # what hangs in the open now may come to lie on something
    def off(s, f, P): U = s.u @ s.turn[f].T; return s.cast(s.tree(f), P, U), U

def tails(trunk, Ms, V):
    """What a curtain of hair (its points V) goes over besides her clothes: the tails it hangs down past. All its locks go the same way out, as in `drape`; each pushed off its own side of the tail, they let it through between them."""
    if not trunk.Ft: return None
    z = trunk.V0[np.unique([i for f in trunk.Ft for i in f]), 2]; return Outside(trunk, Ms, V, trunk.Ft, .6, .055) if V[:, 2].min() < z.max() - .4 * np.ptp(z) and V[:, 1].mean() > trunk.arm.data.bones['head'].head_local.y else None
