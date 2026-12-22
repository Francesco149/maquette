"""Wide sleeves as cloth, simulated while a clip is made and baked onto bones: a game plays them like any other bone.

  rig time    prepare(): the sleeve as one layer of cloth fine enough to fold, its lining the same points a hair further in (point for point, so the two
              can never part or cross), a thin hem. bones(): bones spread evenly over the cloth. weights(): each point on the four bones nearest along the cloth.
  clip time   Sleeves.run(): the cloth falls. Many small steps (XPBD: position-based, unconditionally stable), gravity, air, the arm and hand inside it, the posed robe,
              sash and skirt beside it, its own two walls; only the armhole is held, sewn to the robe. Then the bones are fitted to the cloth, frame by frame.

What went wrong before and why it is built so: a sleeve glued to its arm goes wherever the arm goes; one pulled back to the shape it was modelled in floats (no weight); a
solver given both layers, or points that hold on to the wall opposite, tears itself apart. So: one layer, gravity, neighbours along the cloth only, contacts that
place a point but never throw it."""
import math, os, pickle
import numpy as np
from mq import deps                                                    # SciPy, where Blender has none
from mq import steady

K_BONES = 24; THICK = .0015; LEAN = .012; DEEP = .36; CROOK = .5; PIT = .05; FINE = .017                                # bones a sleeve; cloth to lining; the share of a sleeve by the shoulder whose lining is painted like the cloth; the longest edge (body heights) that still folds well
def sm(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def nrm(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

# ------------------------------------------------------------ rig time: the cloth
def normals(V, F):
    N = np.zeros_like(V)
    for k in (3, 4):
        Q = np.array([f for f in F if len(f) == k])
        if len(Q): c = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, -1]] - V[Q[:, 1]]) if k == 4 else np.cross(V[Q[:, 1]] - V[Q[:, 0]], V[Q[:, 2]] - V[Q[:, 0]]); [np.add.at(N, Q[:, j], c) for j in range(k)]
    return nrm(N)

def loops_of(F):
    """The open edges as loops of vertices, each in order."""
    half = {}; [half.__setitem__((f[i], f[(i + 1) % len(f)]), 1) for f in F for i in range(len(f))]; nx = {a: b for a, b in half if (b, a) not in half}; out = []
    while nx:
        a = next(iter(nx)); L = []
        while a in nx: L.append(a); a = nx.pop(a)
        out.append(L)
    return out

def held(X, F, hole, top):
    """The points the robe holds: the armhole; and for every piece of cloth without one (a closed sleeve, a second layer, a shawl) its part nearest the shoulder."""
    from scipy.sparse.csgraph import connected_components
    k, lab = connected_components(graph(X, F)[2], directed=False); out = list(hole); d = np.linalg.norm(X - top, axis=1)
    for c in range(k):
        q = np.flatnonzero(lab == c)
        if not set(q.tolist()) & set(hole): out += [int(i) for i in q[d[q] < d[q].min() + .016]]
    return out

def finer(V, F, UV, N, hold):
    """Every face in four, new points on the cloth's own curve (along the normals at their edge's ends); on a held edge (the armhole) on the straight line, as the robe's is."""
    V = list(V); mid = {}; nF, nU = [], []
    def m(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            p, q = np.array(V[a]), np.array(V[b]); x = (p + q) / 2
            if not (a in hold and b in hold): d = q - p; x = x - (N[a] * (d @ N[a]) - N[b] * (d @ N[b])) / 8
            mid[k] = len(V); V.append(x)
        return mid[k]
    for f, u in zip(F, UV):
        n = len(f); e = [m(f[i], f[(i + 1) % n]) for i in range(n)]; ue = [(u[i] + u[(i + 1) % n]) / 2 for i in range(n)]; c = len(V)
        V.append(sum(np.array(V[i]) for i in e) / n * 2 - sum(np.array(V[i]) for i in f) / n if n == 4 else sum(np.array(V[i]) for i in e) / n); uc = sum(u) / n
        for i in range(n): nF.append([f[i], e[i], c, e[i - 1]]); nU.append([u[i], ue[i], uc, ue[i - 1]])
    return np.array(V), nF, nU

def wide(V, a0, el, wr, rad):
    """Does this sleeve hang from its arm (cloth), or lie round it (skinned like a glove)?"""
    a0, el, wr = (np.array(p, float) for p in (a0, el, wr)); La, Lb = np.linalg.norm(el - a0), np.linalg.norm(wr - el); u = np.linspace(0, (La + Lb) * 1.08, 220)[:, None]; AX = np.where(u <= La, a0 + (el - a0) * u / La, el + (wr - el) * (u - La) / Lb)
    d = np.linalg.norm(V[:, None] - AX[None], axis=2); j = d.argmin(1); below = V[:, 2] < AX[j, 2]; depth = np.percentile(d.min(1)[below], 95) if below.sum() > 8 else 0.; return bool(depth >= max(2.6 * rad, .05))

def prepare(V, F, UV, inner, top, shell=0):
    """(V, F, UV, n, the points held, is it a tube with an armhole): the sleeve made ready to move. inner[i]: face i is lining; UV: per face, per corner; top: where the shoulder is; shell: geom.sleeve's count, 0 for a
    sleeve modelled some other way. Out: vertices 0..n-1 the cloth, n..2n-1 its lining."""
    oF = [list(f) for f, i in zip(F, inner) if not i and (not shell or max(f) < shell)]; oU = [[np.array(x, float) for x in u] for f, u, i in zip(F, UV, inner) if not i and (not shell or max(f) < shell)]
    if not shell:                                                      # a hem modelled as faces of its own is no cloth: strips far narrower than the rest, at an open edge
        V_ = np.array(V, float); md = np.median([np.linalg.norm(V_[f[i]] - V_[f[i - 1]]) for f in oF for i in range(len(f))])
        for _ in range(3):
            rim = {i for L in loops_of(oF) for i in L}; keep = [not (len(f) == 4 and any(i in rim for i in f) and min(np.linalg.norm(V_[f[i]] - V_[f[i - 1]]) for i in range(4) if not (f[i] in rim and f[i - 1] in rim)) < .25 * md) for f in oF]
            if all(keep): break
            oU = [u for u, k in zip(oU, keep) if k]; oF = [f for f, k in zip(oF, keep) if k]
    used = sorted({i for f in oF for i in f}); m = {a: i for i, a in enumerate(used)}; X = np.array(V, float)[used]; oF = [[m[i] for i in f] for f in oF]; old = [(np.array(V, float)[list(f)], u) for f, u, i in zip(F, UV, inner) if i]
    lU = None
    if shell:                                                          # its lining face for face: the same points, painted on their own
        at = {frozenset(f): (f, u) for f, u in zip(F, UV) if min(f) >= shell}; lU = []
        for f in oF: g, u = at[frozenset(used[i] + shell for i in f)]; d = dict(zip(g, u)); lU.append([np.array(d[used[i] + shell], float) for i in f])
    hold = lambda: min(loops_of(oF), key=lambda L: np.linalg.norm(X[L].mean(0) - top), default=[])
    E = lambda: np.array([np.linalg.norm(X[f[i]] - X[f[i - 1]]) for f in oF for i in range(len(f))])
    for _ in range(2):
        if np.percentile(E(), 70) <= FINE: break
        N = normals(X, oF); h = set(hold())
        if lU is not None: _, _, lU = finer(X, oF, lU, N, h)
        X, oF, oU = finer(X, oF, oU, N, h)
    n = len(X); N = normals(X, oF); arm = held(X, oF, hold(), top)
    if lU is None and old:                                             # painted from the old lining beside it
        from scipy.spatial import cKDTree
        kd = cKDTree(np.array([p.mean(0) for p, _ in old])); lU = []
        for f in oF:
            p, u = old[kd.query(X[f].mean(0))[1]]; row = []
            for i in f: w = 1 / (np.linalg.norm(p - X[i], axis=1) + 1e-4) ** 2; row.append((w[:, None] * np.array(u)).sum(0) / w.sum())
            lU.append(row)
    if lU is None: lU = oU
    if arm:                                                            # deep inside, by the shoulder, nobody sees the lining, but cloth tucks hardest there: it gets the cloth's own paint, so no tuck shows a wrong colour
        from scipy.sparse.csgraph import dijkstra
        d = dijkstra(graph(X, oF)[2], directed=False, indices=arm).min(0); far = np.percentile(d[np.isfinite(d)], 98); lU = [u if d[f].mean() < DEEP * far else l for f, u, l in zip(oF, oU, lU)]
    G = [f[:1] + f[:0:-1] for f in oF]; gU = [[u[0]] + u[:0:-1] for u in lU]; Fn = oF + [[i + n for i in f] for f in G]; Un = oU + gU; at = {}
    for f, u, lu in zip(oF, oU, lU):
        for i in range(len(f)): at[(f[i], f[(i + 1) % len(f)])] = (u[i], u[(i + 1) % len(f)], lu[i], lu[(i + 1) % len(f)])
    for L in loops_of(oF):
        if set(L) & set(arm): continue
        for a, b in zip(L, L[1:] + L[:1]): ua, ub, la, lb = at[(a, b)]; Fn.append([b, a, a + n, b + n]); Un.append([ub, ua, la, lb])      # the hem
    return np.vstack([X, X - N * THICK]), Fn, Un, n, arm, len(hold()) > 5 and len(loops_of(oF)) > 1

def split(X, F, UV, n):
    """The same triangles for the cloth and its lining (n quads each, in the same order, then the hem): bent, a quad folds along one of its diagonals, and two layers that chose differently cross."""
    Fo, Uo = [], []; m = sum(max(f) < n for f in F); way = [len(f) == 4 and np.linalg.norm(X[f[0]] - X[f[2]]) > np.linalg.norm(X[f[1]] - X[f[3]]) for f in F[:m]]
    for i, (f, u) in enumerate(zip(F, UV)):
        if len(f) == 3: Fo.append(f); Uo.append(u); continue
        a = int(i < 2 * m and way[i % m]); f, u = f[a:] + f[:a], list(u[a:]) + list(u[:a]); Fo += [[f[0], f[1], f[2]], [f[0], f[2], f[3]]]; Uo += [[u[0], u[1], u[2]], [u[0], u[2], u[3]]]
    return Fo, Uo

def graph(X, F):
    from scipy import sparse
    E = np.array(sorted({(min(f[i], f[i - 1]), max(f[i], f[i - 1])) for f in F for i in range(len(f))})); D = np.array(sorted({(min(a, b), max(a, b)) for f in F if len(f) == 4 for a, b in ((f[0], f[2]), (f[1], f[3]))})).reshape(-1, 2)
    A = np.vstack([E, D]); l = np.linalg.norm(X[A[:, 0]] - X[A[:, 1]], axis=1); return E, D, sparse.coo_matrix((l, (A[:, 0], A[:, 1])), shape=(len(X),) * 2).tocsr()

def bones(X, F, arm, K=K_BONES):
    """Where the bones sit: points of the cloth as far from each other as they can be, along the cloth; the armhole is the robe's. -> (points' indices, distances points x K)"""
    from scipy.sparse.csgraph import dijkstra
    _, _, G = graph(X, F); d = dijkstra(G, directed=False, indices=arm).min(0); d[~np.isfinite(d)] = 9; c = []
    edge = [i for L in loops_of(F) if not set(L) & set(arm) for i in L]; far = X[edge] if edge else X; first = edge[int(far[:, 2].argmin())] if edge else int(d.argmax())
    D = [dijkstra(G, directed=False, indices=first)]; c = [first]; near = np.minimum(d * 1.3, D[0])
    while len(c) < K: i = int(np.where(np.isfinite(near), near, -1).argmax()); c.append(i); D.append(dijkstra(G, directed=False, indices=i)); near = np.minimum(near, D[-1])
    for _ in range(6):                                                   # each to the middle of its own patch: even spacing
        own = np.argmin(D, 0)
        for k in range(len(c)):
            p = np.flatnonzero(own == k); i = int(p[np.linalg.norm(X[p] - X[p].mean(0), axis=1).argmin()]) if len(p) else c[k]
            if i != c[k]: c[k] = i; D[k] = dijkstra(G, directed=False, indices=i)
    return c, np.array(D).T

def weights(D):
    """Four nearest bones along the cloth, fading to nothing where a fifth takes over: smooth everywhere."""
    s = np.sort(D, 1); r = s[:, 4:5] if D.shape[1] > 4 else s[:, -1:] * 1.01; w = np.maximum(0, 1 - D / np.maximum(r, 1e-9)) ** 2; return w / np.maximum(w.sum(1, keepdims=True), 1e-12)

def learn(w, D, X, Y, X2, Y2, solve, carried, rounds=3):
    """The weights that carry the cloth best: X rest, Y the cloth in many poses (poses x points x 3). In turn the bones are fitted (solve(w) -> poses x bones x 3 x 4) and each point picks, among the
    nine bones nearest along the cloth, at most four and their shares. X2, Y2: the same points a little way in, so that a bone's turning counts. `carried`: the points bones carry (the rest are sewn on)."""
    from scipy.optimize import nnls
    near = np.argsort(D, 1)[:, :9]; w = w.copy()
    for _ in range(rounds):
        G = solve(w); tx = lambda P: np.einsum('fkij,vj->fvki', G[..., :3], P) + G[:, None, :, :, 3]; A = np.concatenate([tx(X), tx(X2) * .7]); Y_ = np.concatenate([Y, Y2 * .7])
        for v in carried:
            c = near[v]; B = np.vstack([A[:, v][:, c].transpose(0, 2, 1).reshape(-1, len(c)), 30. * np.ones((1, len(c))), .03 * np.eye(len(c))]); y = np.r_[Y_[:, v].ravel(), 30., .03 * w[v, c]]; a, _ = nnls(B, y); k = np.argsort(-a)[:4]; a, _ = nnls(B[:, k], y); z = np.zeros(w.shape[1]); z[c[k]] = a / max(a.sum(), 1e-9); w[v] = z
    return w

def frame(X, F, c):
    """Rest axes of a bone: along the cloth's fall, and its normal."""
    n = normals(X, F)[c]; y = np.array([[0, 0, -1.]]) - n * -n[:, 2:]; bad = np.linalg.norm(y, axis=1) < .2; y[bad] = np.cross(n[bad], [0, 1., 0]); return nrm(y), n

# ------------------------------------------------------------ clip time
def skin_table(o, bones):
    """(bone index, weight) of every vertex, four at most."""
    gi = {g.index: bones.get(g.name, -1) for g in o.vertex_groups}; n = len(o.data.vertices); I = np.zeros((n, 4), int); W = np.zeros((n, 4))
    for v in o.data.vertices:
        g = sorted(((x.weight, gi[x.group]) for x in v.groups if gi.get(x.group, -1) >= 0), reverse=True)[:4]
        for k, (w, b) in enumerate(g): I[v.index, k] = b; W[v.index, k] = w
    return I, W / np.maximum(W.sum(1, keepdims=True), 1e-9)

def lbs(X, I, W, M):
    """Skinned points. M: bones x 3 x 4 (posed times rest inverse)."""
    A = M[I]; return np.einsum('nk,nkij,nj->ni', W, A[..., :3], X) + np.einsum('nk,nki->ni', W, A[..., 3])

CF = dict(grav=9.8, sub=18, air=14., drag=1.6, shear=8e-6, bend=8e-6, crease=.82, rub=.35, slip=.028, sewn=.06, gap=.0075, pad=.0045, vmax=3.2, bare=.35, reach=.18, warm=64, pre=130, fit=14)      # weight (body heights a second squared), steps a frame, air against the
# cloth's face and along it (1/s), softness of shear and bend (0 stiff), how far a point's two neighbours may fold together (of their distance when flat), friction, how far a sleeve slides up its arm before it holds, how far from the armhole its seam still guides it, cloth to cloth, cloth to arm and clothes, fastest, frames from the modelled pose into the clip, frames a loop runs before it counts, sweeps of the fit; `bare`: how much of a forearm a sleeve may leave bare when the arm goes up (1: as far as it falls); `reach`: how much longer a sleeve may grow then (0: real cloth)
DZ = .01; NTH = 56; TRUST = (1., .6, .35, .15, 0., 0.); TAKES = (1., 1.3, .75, 1.6, .9, 1.15)                  # cloth is chance: in air a little thicker or thinner it folds another way. A sleeve the checks find fault with is taken again (takes.py)

def bent(arm):
    """How much this elbow counts as sharply bent: 0 below 45 degrees, 1 from 60 (a share, not a switch: a switch is a snap)."""
    (a, b), (c, d) = arm[:2]; return float(sm((.71 - nrm(b - a) @ nrm(d - c)) / .21))

def part_turn(R, w):
    """The share w of a rotation."""
    U, _, Vt = np.linalg.svd(R); R = U @ Vt; a = math.acos(max(-1., min(1., (np.trace(R) - 1) / 2))); x = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-6 or np.linalg.norm(x) < 1e-9: return R if w > .5 else np.eye(3)
    x = nrm(x); K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]]); return np.eye(3) + math.sin(a * w) * K + (1 - math.cos(a * w)) * K @ K

class Cloth:
    """One sleeve's layer of cloth: its threads, sorted so that no two of a batch share a point."""
    def __init__(s, X, F, pins):
        from scipy.sparse.csgraph import dijkstra
        s.k = 1.; s.X = X; s.F = np.array([f if len(f) == 4 else f + f[-1:] for f in F]); s.n = len(X); s.w = np.ones(s.n); s.w[pins] = 0; s.pins = pins; E, D, G = graph(X, F); nb = {}; [(nb.setdefault(a, set()).add(b), nb.setdefault(b, set()).add(a)) for a, b in E.tolist()]
        fs = {frozenset(p) for f in F for p in ((f[i], f[j]) for i in range(len(f)) for j in range(len(f)))}; B = set()
        for b, ns in nb.items():                                       # straight through a point: the neighbour opposite, two threads on; what keeps cloth from creasing
            for a in ns:
                c = max((x for x in ns if x != a and frozenset((a, x)) not in fs), key=lambda x: -(nrm(X[a] - X[b]) @ nrm(X[x] - X[b])), default=None)
                if c is not None and nrm(X[a] - X[b]) @ nrm(X[c] - X[b]) < -.3: B.add((min(a, c), max(a, c)))
        s.sets = [(s.batches(E), 0.), (s.batches(D), 'shear'), (s.batches(np.array(sorted(B))), 'bend')]; s.E = E; s.along = dijkstra(G, directed=False, indices=pins).min(0) if len(pins) else X[:, 2].copy()      # how far down the sleeve a point is
        s.tw = s.partners(); M = (X + X[s.tw]) / 2; s.thick = np.einsum('ij,ij->i', X[s.wall] - X[s.tw[s.wall]], s.normal(M)[s.wall]); Bq = np.array(sorted(B)).reshape(-1, 2); l = np.linalg.norm(M[Bq[:, 0]] - M[Bq[:, 1]], axis=1); k = l > .6 * np.linalg.norm(X[Bq[:, 0]] - X[Bq[:, 1]], axis=1); s.fold = (Bq[k, 0], Bq[k, 1], l[k])
    def batches(s, P):
        col = []; out = []
        for a, b in P.tolist():
            if s.w[a] + s.w[b] == 0: continue
            k = next((k for k, c in enumerate(col) if a not in c and b not in c), len(col))
            if k == len(col): col.append(set()); out.append([])
            col[k] |= {a, b}; out[k].append((a, b))
        r = []
        for o in out: o = np.array(o); wa, wb = s.w[o[:, 0]], s.w[o[:, 1]]; r.append((o[:, 0], o[:, 1], np.linalg.norm(s.X[o[:, 0]] - s.X[o[:, 1]], axis=1), wa, wb, wa + wb))
        return r
    def pull(s, P, cf, h):
        for bs, soft in s.sets:
            al = (cf[soft] if soft else 0.) / (h * h)
            for a, b, l0, wa, wb, w in bs:
                l0 = l0 * s.k; d = P[b] - P[a]; l = np.sqrt(np.einsum('ij,ij->i', d, d)) + 1e-12; c = (l - l0) / (w + al)
                if soft == 'bend': c = np.where(l < cf['crease'] * l0, np.minimum(c, (l - cf['crease'] * l0) / w), c)      # never sharper than this: a crease tighter than cloth and lining are thick would turn them inside out
                g = d * (c / l)[:, None]; P[a] += g * wa[:, None]; P[b] -= g * wb[:, None]
    def partners(s):
        """The point straight across on the other wall, for every point of the hanging cloth (itself on the fold over the arm and on the seam below). Across: level, square to the way the arm points."""
        X = s.X; N = s.normal(X); h = X[s.along > np.percentile(s.along, 80)].mean(0) - X[s.pins].mean(0) if len(s.pins) else np.array([1., 0, 0]); h[2] = 0; e = nrm(np.cross(h, [0, 0, 1.])); side = N @ e; U = X - (X @ e)[:, None] * e; tw = np.arange(s.n)
        for v in np.flatnonzero(np.abs(side) > .2):
            c = np.flatnonzero((np.sign(side) != np.sign(side[v])) & (np.abs(side) > .2)); d = np.linalg.norm(U[c] - U[v], axis=1); k = int(d.argmin())
            if d[k] < .012: tw[v] = c[k]
        s.wall = np.flatnonzero((tw != np.arange(s.n)) & (np.minimum(s.along, s.along[tw]) > (PIT if len(s.pins) else 0))); return tw      # not in the armpit: pressed between arm and body cloth has no room for sides, and nobody sees it
    def curtain(s, P, gap, most=1.):
        """The two walls of the hanging cloth are one curtain: they stay on their own sides of the surface midway between them, at least `gap` apart, gape only so far, hardly slide on each other, and
        that surface never folds sharply. Its own normals tell the sides, so nothing can swap or lock. Moves P; -> the worst it had to mend"""
        M = (P + P[s.tw]) / 2; v = s.wall; n = s.normal(M)[v]; d = P[v] - P[s.tw[v]]; h = np.einsum('ij,ij->i', d, n); lo = np.minimum(gap, .85 * s.thick); hi = 1.7 * s.thick + .012; e = np.maximum(0, lo - h) - np.maximum(0, h - hi) * .3; t = d - h[:, None] * n
        push = n * (np.clip(e, -most, most) * .5)[:, None] - t * .06; k = np.zeros(s.n); q = np.zeros_like(P); np.add.at(q, v, push); np.add.at(q, s.tw[v], -push); np.add.at(k, v, 1); np.add.at(k, s.tw[v], 1); P += (q / np.maximum(k, 1)[:, None]) * s.w[:, None]
        a, b, l0 = s.fold; d = M[b] - M[a]; l = np.linalg.norm(d, axis=1) + 1e-12; m = l < .8 * l0
        if m.any():
            g = d[m] * (np.minimum(.8 * l0[m] - l[m], most) / l[m] * .5)[:, None]; q = np.zeros_like(P); k = np.zeros(s.n)
            for i, sg in ((a[m], -1), (b[m], 1), (s.tw[a[m]], -1), (s.tw[b[m]], 1)): np.add.at(q, i, sg * g); np.add.at(k, i, 1)
            P += (q / np.maximum(k, 1)[:, None]) * s.w[:, None]
        return float(np.maximum(0, lo - h).max()) if len(v) else 0.
    def normal(s, P):
        F = s.F; c = np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 1]]); N = np.zeros_like(P)
        for j in range(4): np.add.at(N, F[:, j], c)
        return nrm(N)

def side(d, l, d0, r):
    """Out of a capsule to r from its axis, along d (l long), or, when that has changed sides since the step before (d0), back to where it came from: a push the way a point lies drives cloth that a fast arm or a taut thread has carried across the axis out
    on the wrong side for good. -> (the way, how far)"""
    n = d / l[:, None]; n0 = d0 / (np.linalg.norm(d0, axis=1, keepdims=True) + 1e-12); h = np.einsum('ij,ij->i', d, n0); over = h < 0; g = np.where(over[:, None], n0 * (r - h)[:, None], n * (r - l)[:, None]); return g, np.linalg.norm(g, axis=1) + 1e-12

class Hand:
    """Her arm and hand as cloth meets them: every bone of palm, thumb and fingers a capsule as thick as the skin on it (as thick as the wrist, a hand came out through the front of its own sleeve, thumb first), and the
    lines through them, from the upper arm to each fingertip, by which a wall that has got to the wrong side of the arm is told and led back."""
    FAR = .06; EVERY = 3; STEP = .002; NEAR = .016; SPREAD = .05                          # how near the hand cloth is looked at; steps between two looks; how fast a wall is led back; how much of it round the crossing (body heights)
    def __init__(s, bi, bt, skin, sd, arm, C, F):
        """bi: bone -> number; bt: bone -> (head, tail) at rest; skin: [(points, the bone each follows most)]; arm: its two capsules; C, F: the cloth and its faces"""
        s.V = C.X; pin = set(int(p) for p in C.pins); hem = np.array(sorted({i for l in loops_of(F) for i in l if i not in pin}), int); c = C.X[C.F].mean(1); d = np.linalg.norm(c[:, None] - C.X[hem][None], axis=2) if len(hem) else np.full((len(c), 1), 9.); s.hem, s.dh = hem[d.argmin(1)] if len(hem) else d.argmin(1), d.min(1)      # each face's nearest point on the open edge
        F = [[b for b in (sd + f + g for g in (('Metacarpal', 'Proximal', 'Distal') if f == 'Thumb' else ('Proximal', 'Intermediate', 'Distal'))) if b in bi] for f in ('Middle', 'Index', 'Ring', 'Little', 'Thumb')]; F = [f for f in F if f]; ha = sd + 'Hand'; w = bt[ha][0]; C = []; s.lines = []
        X = {}; [X.setdefault(b, []).append(p) for V, who in skin for p, b in zip(V, who) if b.startswith(sd)]; X = {b: np.array(v) for b, v in X.items()}
        def off(P, a, b): t = np.clip((P - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1); return np.linalg.norm(P - a - t[:, None] * (b - a), axis=1)
        palm = [bt[f[0]][0] for f in F] or [bt[ha][1]]; own = np.array([off(X[ha], w, e) for e in palm]) if ha in X else None
        for k, e in enumerate(palm):
            line = [len(C)]; d = own[k][own.argmin(0) == k] if own is not None else []; C.append((bi[ha], w, bi[ha], e, float(np.clip(np.percentile(d, 75), .25 * arm[1][5], arm[1][5])) if len(d) > 3 else arm[1][5] * .7))
            for b in F[k] if F else []: a, e = bt[b]; d = off(X[b], a, e) if b in X else []; line.append(len(C)); C.append((bi[b], a, bi[b], e, float(np.clip(np.percentile(d, 75), .1 * arm[1][5], arm[1][5])) if len(d) > 3 else arm[1][5] * .3))
            s.lines.append(line)
        (u, a0, _, el, ra, _), (f, _, _, wr, rb, rc) = arm; C += [(f, el, f, wr, rc), (u, a0 + (el - a0) * .4, u, el, ra)]; s.n = len(C) - 1; s.b, s.r = np.array([c[0] for c in C]), np.array([c[4] for c in C]); s.p, s.q = np.array([c[1] for c in C]), np.array([c[3] for c in C]); s.lines = [[s.n, s.n - 1] + l for l in s.lines]
    def ends(s, M): M = M[..., s.b, :, :]; return [np.einsum('...kij,kj->...ki', M[..., :3], x) + M[..., 3] for x in (s.p, s.q)]
    def look(s, F, P, A, B, pad):
        """What is near which bone of the hand, points and the middles of faces: only that is tried until the next look."""
        A, B = A[:s.n], B[:s.n]; lo, hi = np.minimum(A, B).min(0) - s.FAR, np.maximum(A, B).max(0) + s.FAR; near = ((P > lo) & (P < hi)).all(1); v = np.flatnonzero(near); f = np.flatnonzero(near[F].any(1)); s.F = F[f]; s.v = v; X = np.vstack([P[v], P[s.F].mean(1)])
        ab = B - A; l2 = (ab * ab).sum(1); t = np.clip((X @ ab.T - (A * ab).sum(1)) / l2, 0, 1).T; d = X[None] - A[:, None] - t[..., None] * ab[:, None]; s.k, s.i = np.nonzero((d * d).sum(2) < (s.r[:s.n, None] + pad + s.NEAR) ** 2)
    def push(s, P, was, A, B, A0, B0, pad, lost):
        """Out of the hand, faces too (a finger is thinner than the cloth's threads are apart), to the side they were on a step ago. -> (points, how far each, which capsule's motion it feels, where on it)"""
        if not len(s.k): return None
        k, i, nv = s.k, s.i, len(s.v); X = np.vstack([P[s.v], (P[s.F[:, 0]] + P[s.F[:, 1]] + P[s.F[:, 2]] + P[s.F[:, 3]]) / 4]); a = A[k]; ab = B[k] - a; d = X[i] - a; t = np.clip((d * ab).sum(1) / (ab * ab).sum(1), 0, 1); d -= t[:, None] * ab; l = np.sqrt((d * d).sum(1)) + 1e-12; r = s.r[k] + pad; m = np.flatnonzero(l < r)
        if not len(m): return None
        no = np.r_[lost[s.v], lost[s.F].any(1)]; m = m[~no[i[m]]]; k, i, t = k[m], i[m], t[m]; a = A0[k]; f = s.F[i[i >= nv] - nv]; Y = np.empty((len(m), 3)); Y[i < nv] = was[s.v[i[i < nv]]]; Y[i >= nv] = was[f].mean(1); g, w = side(d[m], l[m], Y - a - t[:, None] * (B0[k] - a), r[m])
        b = i >= nv; at = np.r_[s.v[i[~b]], f.T.ravel()]; j = np.r_[np.flatnonzero(~b), np.tile(np.flatnonzero(b), 4)]; n = len(P); W = np.bincount(at, w[j], n); q = np.flatnonzero(W > 0); D = np.stack([np.bincount(at, g[j, c] * w[j], n)[q] for c in range(3)], 1) / W[q, None]; K = np.zeros(n, int); T = np.zeros(n); K[at] = k[j]; T[at] = t[j]
        return q, D, K[q], T[q]
    def astray(s, P, F, A, B):
        """Where a line through her arm goes through the cloth. Down a line from the shoulder she is inside; the wall by which it leaves lies on the wrong side of her from there on. It is led the shorter way: across her arm until its
        open edge has passed (she is out by the opening then), or outward until it has passed her fingertips. One she enters from outside, the hand being out by the opening, is led off the same way. An arm that left by the opening crosses nothing. -> [(points, way)]"""
        a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]; d_ = P[F[:, 3]]; lo, hi = np.minimum(np.minimum(a, b), np.minimum(c, d_)), np.maximum(np.maximum(a, b), np.maximum(c, d_)); k, f = np.nonzero(((np.minimum(A, B)[:, None] <= hi) & (np.maximum(A, B)[:, None] >= lo)).all(2))
        if not len(k): return []
        k, f = np.r_[k, k], np.r_[f, f]; h = len(f) // 2; o = a[f]; e1 = np.vstack([b[f[:h]], c[f[h:]]]) - o; e2 = np.vstack([c[f[:h]], d_[f[h:]]]) - o; D = B[k] - A[k]; x = np.cross(D, e2); det = (e1 * x).sum(1); det = np.where(np.abs(det) < 1e-15, 1e-15, det); w = A[k] - o; u = (w * x).sum(1) / det; y = np.cross(w, e1); v = (D * y).sum(1) / det; t = (e2 * y).sum(1) / det; ok = (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)
        if not ok.any(): return []
        n = nrm(np.cross(e1, e2))[ok]; way = np.sign((n * D[ok]).sum(1)); at = {}; [at.setdefault(int(k_), []).append((float(t_), int(f_), w_, n_)) for k_, t_, f_, w_, n_ in zip(k[ok], t[ok], f[ok], way, n)]; out = {}
        for l in s.lines:
            bad = False; Z = [(i, *z) for i, j in enumerate(l) for z in sorted(at.get(j, ()), key=lambda z: z[0])]; X = [A[l[i]] + t_ * (B[l[i]] - A[l[i]]) for i, t_, *_ in Z]
            for z, ((i, _, f_, w_, n_), x) in enumerate(zip(Z, X)):
                fold = w_ < 0 and bad; g = n_ if w_ > 0 or bad else -n_; bad = w_ > 0; back = next((X[y] for y in range(z + 1, len(Z)) if bad and Z[y][3] < 0), None); far = 0. if fold else (back - x) @ g if back is not None else ((B[l[i:]] - x) @ g).max()      # out and in again: a fold lies across her arm, and goes back over it
                if not fold and s.dh[f_] < far: h = x - P[s.hem[f_]]; g = h / max(np.linalg.norm(h), 1e-9); far = s.dh[f_]
                if f_ not in out or far < out[f_][1]: out[f_] = (g, far)
        r = []; V = s.V
        for f_, (n_, _) in out.items(): d = np.linalg.norm(V - V[F[f_]].mean(0), axis=1); q = np.flatnonzero(d < s.SPREAD); r.append((q, n_ * (1 - sm((d[q] - .012) / (s.SPREAD - .012)))[:, None]))
        return r

def L_imp(V, F, pins):
    """How much each point counts when bones are fitted: the open edge and the cloth just behind it most."""
    from scipy.spatial import cKDTree
    e = [i for L in loops_of(F) if not set(L) & set(int(p) for p in pins) for i in L]; return 1 + 2 * np.exp(-(cKDTree(V[e]).query(V)[0] / .02) ** 2) if e else np.ones(len(V))

class Guide:
    """A film of her leads the sleeves (filmcloth.py): the points of cloth the film could follow go where it has them, what sticks out of the drawn sleeve is drawn in, where the drawn sleeve is wider the nearest cloth goes there. All of it
    softly, across the picture only, as seen from her arm in the film and laid on her arm in the clip: cloth keeps its length, its weight, the arm inside it and its own two walls, and what no camera saw is left to them."""
    GAIN, STILL, EVERY, MOST = .07, .7, 3, .0012
    @staticmethod
    def of(ws, take, S, fps):
        f = f'{ws}/out/film/{take.name}.guide.npz' if take is not None else ''
        if not S.on or not os.path.exists(f) or take.mirror or not take.own: print(f'GUIDE none: {take.name if take else None} on={S.on} file={os.path.exists(f)} own={getattr(take, "own", None)}'); return None
        D = np.load(f); D = {k: D[k] for k in D.files}; mine = {L['part']: len(L['V']) for L in S.sl}
        return Guide(D, take, S) if all((D[v + '_v'][D[v + '_part'] == n] < m).all() for v in ('front', 'side') for n, m in mine.items()) else None
    def __init__(s, D, take, S):
        s.D, s.S, s.fps = D, S, float(D['fps']); s.when, s.n = take.when, len(D['G']); b = [str(x) for x in D['bones']]; s.M = np.einsum('tbij,bjk->tbik', D['G'].astype(float), np.linalg.inv(D['rest'].astype(float)))[:, :, :3]; s.col = {S.bi[n]: i for i, n in enumerate(b) if n in S.bi}; s.V = {}; s.off = 0.
        for v in ('front', 'side'): c = D[v + '_cam']; s.V[v] = dict(r=c[:3], u=c[3:6], o=c[6:9], px=c[9], wh=c[10:12], q=D[v + '_q'], c=D[v + '_c'], part=D[v + '_part'], vi=D[v + '_v'], b=D[v + '_b'], near=D[v + '_near'], white=D[v + '_white'])
        s.hip = S.spine[0]
    def at(s, trust):
        """The same, trusted so far: a sleeve with a fault is taken again and leans on the film less each time (TRUST), in the end not at all."""
        s.trust = trust; return s if trust > 0 else None
    def see(s, w, p): q = p - w['o']; return np.stack([w['wh'][0] / 2 + q @ w['r'] * w['px'], w['wh'][1] / 2 - q @ w['u'] * w['px']], -1)
    def film(s, b, x): i = min(int(x), s.n - 2); return s.M[i, s.col[b]] * (1 - x + i) + s.M[i + 1, s.col[b]] * (x - i)
    def begin(s, L, f, M, pts):
        """Frame f of the clip, her bones M, points of her robe and skirt."""
        x = min(max(s.when(max(f, 0)) / 30 * s.fps, 0.), s.n - 1.001); i = int(x); w1 = x - i; t = i + (w1 > .5); V = L['V']; s.now = []; caps = L['caps'][:2]; d = []; at = []
        for b, p, _, q, _, _ in caps: u = np.clip((V - p) @ (q - p) / ((q - p) @ (q - p)), 0, 1); c = p + u[:, None] * (q - p); d.append(np.linalg.norm(V - c, axis=1)); at.append(c)
        own = d[1] < d[0]; F = {b: s.film(b, x) for b in (L['up'], L['fo'], s.hip)}; ap = lambda A, X: X @ A[:, :3].T + A[:, 3]; mine = np.where(own[:, None], ap(M[L['fo']], at[1]), ap(M[L['up']], at[0])); his = np.where(own[:, None], ap(F[L['fo']], at[1]), ap(F[L['up']], at[0])); hp = s.S.rest[s.hip][:3, 3]
        arms = {}
        for K in s.S.sl: (b0, p0, _, p1, _, _), (b1, _, _, p2, _, _) = K['caps'][:2]; A, B_ = s.film(b0, x), s.film(b1, x); arms[K['sd']] = [ap(A, p0), ap(A, p1), ap(B_, p2)]
        for v, w in s.V.items():
            k = w['part'] == L['part']; far = v == 'side' and L['sd'] == 'right'; q = w['q'][i, k] * (1 - w1) + w['q'][i + 1, k] * w1; c = np.minimum(w['c'][i, k], w['c'][i + 1, k]); m = c > .15; sh = s.see(w, mine) - s.see(w, his); wt = w['white'][t]; body = np.zeros_like(wt); bp = ((s.see(w, pts) - (s.see(w, ap(M[s.hip], hp)) - s.see(w, ap(F[s.hip], hp)))) / 4).astype(int); ok = (bp >= 0).all(1) & (bp[:, 0] < wt.shape[1]) & (bp[:, 1] < wt.shape[0]); body[bp[ok, 1], bp[ok, 0]] = True; body = grow(body, 3)
            yx = np.argwhere(wt & ~body); P2 = yx[:, ::-1] * 4. + 2; dist = {}
            for sd, j in arms.items(): z = s.see(w, np.array(j)); dist[sd] = np.min([np.linalg.norm(P2 - z[e] - np.clip((P2 - z[e]) @ (z[e + 1] - z[e]) / max((z[e + 1] - z[e]) @ (z[e + 1] - z[e]), 1e-9), 0, 1)[:, None] * (z[e + 1] - z[e]), axis=1) for e in (0, 1)], 0)
            oth = [dist[sd] for sd in dist if sd != L['sd']]
            if oth: k_ = dist[L['sd']] < oth[0] + (-25 if far else 0 if v == 'front' else 25)
            else: k_ = np.ones(len(yx), bool)
            k_ &= dist[L['sd']] < .2 * w['px']; s.now.append(dict(w=w, sh=sh, q=q[m], c=c[m], vi=w['vi'][k][m], b=w['b'][k][m], near=w['near'][1 if far else 0][t], todo=yx[k_], shape=wt.shape, hold=None))
        s.k = 0; F_ = L['C'].F; s.cells = F_
    def pull(s, P):
        """Where the film wants this cloth to go now: a small step for every point."""
        Q = np.zeros_like(P); K = np.full(len(P), 1e-6)
        for n in s.now:
            w = n['w']; p = s.see(w, P) - n['sh']; E = np.zeros((len(P), 2)); W = np.zeros(len(P))
            if len(n['q']):
                e = n['q'] - np.einsum('jk,jki->ji', n['b'], p[n['vi']])
                for j in range(4): g = n['b'][:, j] * n['c']; np.add.at(E, n['vi'][:, j], e * g[:, None]); np.add.at(W, n['vi'][:, j], g)
            c = (p / 4).astype(int); ok = (c >= 0).all(1) & (c[:, 0] < n['shape'][1]) & (c[:, 1] < n['shape'][0]); y, x = c[ok, 1], c[ok, 0]; nr = n['near'][y, x].astype(int); out = (nr[:, 0] != y) | (nr[:, 1] != x); i = np.flatnonzero(ok)[out]; E[i] += (nr[out][:, ::-1] * 4. + 2 - p[i]) * .8; W[i] += .8
            if len(n['todo']):
                if s.k % s.EVERY == 0 or n['hold'] is None:
                    q = p[s.cells]; u = np.array([.125, .375, .625, .875]); a, b = np.meshgrid(u, u); a, b = a.ravel(), b.ravel(); G = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1); z = (np.einsum('gk,fki->fgi', G, q).reshape(-1, 2) / 4).astype(int); z = z[(z >= 0).all(1) & (z[:, 0] < n['shape'][1]) & (z[:, 1] < n['shape'][0])]; has = np.zeros(n['shape'], bool); has[z[:, 1], z[:, 0]] = True; has = grow(has, 1); m = n['todo'][~has[n['todo'][:, 0], n['todo'][:, 1]]]
                    from scipy.spatial import cKDTree
                    if len(m) > 3: t = m[:, ::-1] * 4. + 2; _, j = cKDTree(p).query(t); n['hold'] = (j, t)
                    else: n['hold'] = ()
                if n['hold']: j, t = n['hold']; a = np.zeros((len(P), 2)); k = np.zeros(len(P)); np.add.at(a, j, t - p[j]); np.add.at(k, j, 1); h = k > 0; E[h] += a[h] / k[h, None] * 1.2; W[h] += 1.2
            Q += (E[:, :1] * w['r'] - E[:, 1:] * w['u']) / w['px']; K = np.maximum(K, W)
        s.k += 1; Q /= np.maximum(K, 1.)[:, None]; l = np.linalg.norm(Q, axis=1, keepdims=True) * s.GAIN; return Q * s.GAIN * s.trust * np.minimum(1, s.MOST / np.maximum(l, 1e-12))

def grow(m, k):
    for _ in range(k): a = m.copy(); a[1:] |= m[:-1]; a[:-1] |= m[1:]; a[:, 1:] |= m[:, :-1]; a[:, :-1] |= m[:, 1:]; m = a
    return m

class Sleeves:
    DZ, bent = DZ, staticmethod(bent)
    def __init__(s, arm, info, objs):
        s.on = bool(info.get('sheets'))
        if not s.on: return
        B = arm.data.bones; s.names = [b.name for b in B]; s.bi = {n: i for i, n in enumerate(s.names)}; s.rest = np.array([np.array(b.matrix_local) for b in B]); s.ri = np.linalg.inv(s.rest); s.par = [s.bi[b.parent.name] if b.parent else -1 for b in B]
        cls = info['classes']; s.sl = []; s.cf = dict(CF, **info.get('cloth', {})); pt = lambda b, e='head_local': np.array(getattr(B[b], e))
        for part, sh in info['sheets'].items():
            o = objs[part]; n = sh['cloth']; sd = sh['side']; V = np.array([v.co for v in o.data.vertices])[:n]; F = [list(f) for f in sh['quads']]; I, W = skin_table(o, s.bi); I, W = I[:n], W[:n]
            pins = np.array(sh['pins'], int); ib = np.array([s.bi[b] for b in sh['bones']]); col = {b: k for k, b in enumerate(ib)}; w = np.zeros((n, len(ib)))
            for j in range(4): k = np.array([col.get(b, -1) for b in I[:, j]]); m = k >= 0; w[np.flatnonzero(m), k[m]] += W[m, j]
            free = np.setdiff1d(np.arange(n), pins); up, fo, ha = s.bi[sd + 'UpperArm'], s.bi[sd + 'LowerArm'], s.bi[sd + 'Hand']; fin = sd + 'MiddleProximal'; e = pt(fin, 'tail_local') if fin in s.bi else pt(sd + 'Hand', 'tail_local'); r = sh['arm']
            a0, el, wr = pt(sd + 'UpperArm'), pt(sd + 'LowerArm'), pt(sd + 'LowerArm', 'tail_local'); ax = nrm(wr - a0); u = np.clip((V - a0) @ ax / np.linalg.norm(wr - a0), 0, 1); g = sm((u - .35) / .3)      # the pose the cloth starts from: turned with its arm
            s.sl.append(dict(part=part, sd=sd, el=el, V=V, F=F, C=Cloth(V, F, pins), I=I, W=W, w=w, pins=pins, ib=ib, free=free, imp=L_imp(V, F, pins), g=g, up=up, fo=fo, caps=[(up, a0, up, el, r[0], r[1]), (fo, el, fo, wr, r[1], r[2]), (ha, wr, ha, e, r[2], r[2]), (up, el + (a0 - el) * CROOK, fo, el + (wr - el) * CROOK, r[1] * .95, (r[1] + r[2]) / 2)]))      # upper arm, forearm, hand; and across the crook of the elbow: cloth spans it, caught in it it would knot
        for L in s.sl: s.hold(L); pins_ = set(int(p) for p in L['pins']); L['cuff'] = np.array(sorted({i for lp in loops_of(L['F']) if not set(lp) & pins_ for i in lp}), int)
        bt = {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in B}; skin = []
        for nm, c in cls.items():
            if c == 'skin' and nm in objs: o = objs[nm]; gi = {g.index: g.name for g in o.vertex_groups}; skin.append((np.array([v.co for v in o.data.vertices]), [gi[max(v.groups, key=lambda x: x.weight).group] if v.groups else '' for v in o.data.vertices]))
        for L in s.sl: L['hand'] = Hand(s.bi, bt, skin, L['sd'], L['caps'][:2], L['C'], L['F'])
        s.tr = []                                                      # the trunk: points spread over the robe, the sash and the skirt, skinned once a frame
        for nm, c in cls.items():
            o = objs.get(nm)
            if o is None or c not in ('cloth', 'band', 'skirt') or o.get('face_mode') == 'swap': continue
            V = np.array([v.co for v in o.data.vertices]); I, W = skin_table(o, s.bi); Q = []
            for p in o.data.polygons:
                v = list(p.vertices)
                for a, b, d in [(v[0], v[i], v[i + 1]) for i in range(1, len(v) - 1)]:
                    k = max(1, int(np.ceil(max(np.linalg.norm(V[a] - V[b]), np.linalg.norm(V[b] - V[d]), np.linalg.norm(V[a] - V[d])) / .008)))
                    Q += [(a, b, d, 1 - (i + j) / k, i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]
            Q = np.array(Q); s.tr.append((V, I, W, Q[:, :3].astype(int), Q[:, 3:]))
        s.spine = [s.bi[b] for b in ('hips', 'spine', 'chest', 'upperChest', 'neck') if b in s.bi]
        H = s.trunk(np.repeat(np.eye(4)[None, :3], len(s.names), 0))
        for L in s.sl: p, d = s.pen(L['V'], H); L['allow'] = np.maximum(p + s.cf['pad'] + s.cf['gap'] * sm(np.einsum('ij,ij->i', L['C'].normal(L['V']), d) * 2), 0)      # what already lies that close as modelled (by the armhole) may stay so

    def above(s, L, Ms):
        """For every point the place on the arm it hangs from, frame by frame: what it is smoothed against. (Smoothed in the world, cloth on a fast arm cuts the corner and ends on its wrong side.)"""
        V = L['V']; out = []
        for b, p, c, q, _, _ in L['caps'][:2]: t = np.clip((V - p) @ (q - p) / ((q - p) @ (q - p)), 0, 1); out.append((np.linalg.norm(V - p - t[:, None] * (q - p), axis=1), p + t[:, None] * (q - p), b))
        own = (out[1][0] < out[0][0])[None, :, None]; at = [np.einsum('fij,vj->fvi', Ms[:, b, :, :3], x) + Ms[:, b, :, 3][:, None] for _, x, b in out]; return np.where(own, at[1], at[0])

    def by(s, L, M):
        q, pn, a, _ = L['by']; return lbs(L['V'][q], L['I'][pn], L['W'][pn], M) * (1 - a) + (L['V'][q] @ M[L['up'], :, :3].T + M[L['up'], :, 3]) * a

    def hold(s, L):
        """The cloth lying over the arm, each point with its place along the upper arm or the forearm; and the cloth by the armhole, which strays only so far from where shoulder and arm carry it."""
        from scipy.sparse.csgraph import dijkstra
        V = L['V']; L['held'] = []; G = dijkstra(graph(V, L['F'])[2], directed=False, indices=L['pins']); dh = G.min(0); q = np.flatnonzero((dh < s.cf['sewn']) & (L['C'].w > 0)); _, a, _, e = L['caps'][0][:4]; ax = nrm(e - a); d = V[q] - a; below = -(d - (d @ ax)[:, None] * ax)[:, 2]; L['by'] = (q, L['pins'][G.argmin(0)[q]], sm(dh[q] / s.cf['sewn'])[:, None], .55 * dh[q] ** 2 / s.cf['sewn'] + .12 * sm((below - .02) / .035))      # the underside hangs
        for nt, (_, a, _, e, _, _) in zip(('up', 'fo'), L['caps'][:2]):
            ax = nrm(e - a); u = (V - a) @ ax; ln = np.linalg.norm(e - a); d = V - a - u[:, None] * ax; up = np.array([0, 0, 1.]) - ax * ax[2]; h = d @ nrm(up); q = np.flatnonzero((u > (.5 * ln if nt == 'up' else 0)) & ((u <= ln) | (nt == 'fo')) & (h > 0) & (L['C'].w > 0)); L['top' + nt] = q; L['held'].append((nt, u[q], sm(h[q] / .02) * .5))

    # ---- the trunk as a radius by height and direction
    def trunk(s, M):
        P = []
        for V, I, W, f, w in s.tr: X = lbs(V, I, W, M); P.append((X[f] * w[..., None]).sum(1))
        P = np.concatenate(P); jo = np.array([M[b, :, :3] @ s.rest[b][:3, 3] + M[b, :, 3] for b in s.spine]); z = np.arange(P[:, 2].min() - DZ, P[:, 2].max() + 2 * DZ, DZ); o = np.argsort(jo[:, 2]); cx, cy = np.interp(z, jo[o, 2], jo[o, 0]), np.interp(z, jo[o, 2], jo[o, 1])
        zi = np.clip(((P[:, 2] - z[0]) / DZ).round().astype(int), 0, len(z) - 1); dx, dy = P[:, 0] - cx[zi], P[:, 1] - cy[zi]; th = ((np.arctan2(dy, dx) / (2 * math.pi) * NTH).round().astype(int)) % NTH; R = np.zeros((len(z), NTH)); np.maximum.at(R, (zi, th), np.hypot(dx, dy))
        for _ in range(3):
            E = R == 0
            if not E.any(): break
            R = np.where(E, np.maximum.reduce([np.roll(R, 1, 1), np.roll(R, -1, 1)]), R)
        S = (np.roll(R, 1, 1) + np.roll(R, -1, 1) + 2 * R) / 4; S = np.vstack([S[:1], (S[:-2] + S[2:] + 2 * S[1:-1]) / 4, S[-1:]]); return dict(z0=z[0], c=np.stack([cx, cy], 1), R=np.maximum(S, R * .985), P=P[::4].astype(np.float32))

    def pen(s, X, H, H1=None, f=0.):
        """How deep points are inside the trunk, and the way out (level)."""
        def one(H):
            k = np.clip((X[:, 2] - H['z0']) / DZ, 0, len(H['R']) - 1.001); i = k.astype(int); a = k - i; c = H['c'][i] * (1 - a[:, None]) + H['c'][i + 1] * a[:, None]; d = X[:, :2] - c; r = np.hypot(d[:, 0], d[:, 1]); t = np.arctan2(d[:, 1], d[:, 0]) / (2 * math.pi) * NTH
            j = np.floor(t).astype(int); b = t - j; j0, j1 = j % NTH, (j + 1) % NTH; Rr = (H['R'][i, j0] * (1 - b) + H['R'][i, j1] * b) * (1 - a) + (H['R'][i + 1, j0] * (1 - b) + H['R'][i + 1, j1] * b) * a
            out = X[:, 2] < H['z0'] - DZ; return np.where(out, -1., Rr - r), d / np.maximum(r, 1e-6)[:, None]
        p, d = one(H)
        if H1 is not None and f > 0: p1, d1 = one(H1); p = p * (1 - f) + p1 * f; d = d * (1 - f) + d1 * f
        return p, np.concatenate([d, np.zeros((len(d), 1))], 1)

    # ---- the solve
    def fall(s, L, Ms, TR, fps, air=1., guide=None, when=None):
        """Where the cloth is at the end of every frame of Ms."""
        cf = s.cf; C = L['C']; sub = cf['sub']; h = 1 / fps / sub; pins = L['pins']; w = C.w[:, None]; free = C.w > 0; from_ = lambda M: lbs(L['V'], np.stack([np.full(C.n, L['up']), np.full(C.n, L['fo'])], 1), np.stack([1 - L['g'], L['g']], 1), M)
        pin = lambda M: lbs(L['V'][pins], L['I'][pins], L['W'][pins], M); ends = lambda M: [(M[b, :, :3] @ p + M[b, :, 3], M[c, :, :3] @ q + M[c, :, 3]) for b, p, c, q, _, _ in L['caps']]
        P = from_(Ms[0]); P[pins] = pin(Ms[0]); V = np.zeros_like(P); out = np.zeros((len(Ms),) + P.shape); p0, c0, hip = pin(Ms[0]), ends(Ms[0]), s.spine[0]; H = L['hand']; h0 = H.ends(Ms[0]); at = lambda M: M[hip, :, :3] @ s.rest[hip][:3, 3] + M[hip, :, 3]; 
        for f, M in enumerate(Ms):
            up_ = s.raised(L, M); C.k = 1. + cf['reach'] * up_; p1, c1 = pin(M), ends(M); b1_ = s.by(L, M); b0_ = b1_ if f == 0 else b0_; go = (at(M) - at(Ms[max(0, f - 1)])) * fps; T0, T1 = TR[max(0, f - 1)], TR[f]; bd0, bd1 = bent(c0), bent(c1); h1 = H.ends(M); led = guide is not None and when[f] is not None
            if led: guide.begin(L, when[f], M, T1['P'])
            for k in range(sub):
                x = (k + 1) / sub; xp = k / sub; N = C.normal(P) if k % 3 == 0 else N; rel = V - go; V = V - rel * min(1., cf['drag'] * air * h) - N * (np.einsum('ij,ij->i', rel, N) * min(1., cf['air'] * air * h))[:, None]; V[:, 2] -= cf['grav'] * h      # air: it moves with her
                was = P.copy(); old = P.copy(); P = P + V * h * w; P[pins] = p0 + (p1 - p0) * x; C.pull(P, cf, h)
                if led:                                                   # led, hardly thrown. What lies on the arm is the arm's: in a film her elbow is not quite where hers is, and a sleeve drawn slimmer would be pulled through it. What hangs is the film's
                    q = guide.pull(P) * w                                     # along the arm and round it the film leads even what lies on it (how far a sleeve slides back, which side it covers); into the arm, never
                    for (_, _, _, _, ra, rb), (a0, b0), (a1, b1) in zip(L['caps'], c0, c1):
                        A, ab = a0 + (a1 - a0) * x, b0 + (b1 - b0) * x - a0 - (a1 - a0) * x; t = np.clip((P - A) @ ab / (ab @ ab), 0, 1); d = P - A - t[:, None] * ab; l = np.linalg.norm(d, axis=1) + 1e-12; m = l < ra + (rb - ra) * t + cf['pad'] + .03
                        if m.any(): n = d[m] / l[m, None]; q[m] -= n * np.minimum(0, np.einsum('ij,ij->i', q[m], n))[:, None]
                    P += q; old += q * guide.STILL
                Q = P.copy(); C.curtain(P, cf['gap'], .0025); old += P - Q; touch = []      # its own walls: put right, not thrown (a push that counted as speed would keep the cloth boiling)
                q, _, _, far = L['by']; d = P[q] - (b0_ + (b1_ - b0_) * x); l = np.linalg.norm(d, axis=1) + 1e-12; P[q] -= d * np.maximum(0, 1 - far / l)[:, None]      # by the armhole: guided by the seam, freer with every row
                for nt, u0, wt in L['held']:                                  # it slides along the arm only so far, then holds on: the top of the cloth, the more the nearer to the fold over the arm
                    i_ = 0 if nt == 'up' else 1; A, B_ = c0[i_][0] + (c1[i_][0] - c0[i_][0]) * x, c0[i_][1] + (c1[i_][1] - c0[i_][1]) * x; ax = nrm(B_ - A); q = L['top' + nt]; back = u0 - cf['slip'] - (P[q] - A) @ ax; m = back > 0
                    if m.any(): P[q[m]] += ax * (np.minimum(back[m], .003) * wt[m])[:, None]
                if len(L['cuff']) and cf['bare'] < 1 and up_ > .05:                     # a raised arm keeps its sleeve up to the wrist, as drawn: the cuff, where it lies on the forearm, slides back only `bare` of it
                    A_, B2 = c0[1][0] + (c1[1][0] - c0[1][0]) * x, c0[1][1] + (c1[1][1] - c0[1][1]) * x; ab = B2 - A_; ln = np.linalg.norm(ab); ax_ = ab / max(ln, 1e-9); q = L['cuff']; u = (P[q] - A_) @ ax_; rad = np.linalg.norm(P[q] - A_ - u[:, None] * ax_, axis=1); on = (rad < L['caps'][1][5] + cf['pad'] + .03) & (u > -.03)
                    short = (1 - cf['bare']) * ln - u; m = on & (short > 0)
                    if m.any(): P[q[m]] += ax_ * np.minimum(short[m], .004)[:, None] * (.5 * up_ * (1. - .8 * (bd0 + (bd1 - bd0) * x)))
                lost = np.zeros(C.n, bool); HA, HB = (a + (b - a) * x for a, b in zip(h0, h1))
                if k % H.EVERY == 0: stray = H.astray(P, C.F, HA, HB); H.look(C.F, P, HA, HB, cf['pad'])
                for q, g in stray: g = g * H.STEP * w[q]; P[q] += g; old[q] += g; lost[q[np.abs(g).sum(1) > .3 * H.STEP]] = True      # a wall on the wrong side of her arm: over it, not thrown
                for (_, _, _, _, ra, rb), (a0, b0), (a1, b1) in [z for i, z in enumerate(zip(L['caps'], c0, c1)) if i != 2]:      # the arm inside it
                    A, A0, D, D0 = a0 + (a1 - a0) * x, a0 + (a1 - a0) * xp, (b0 + (b1 - b0) * x), (b0 + (b1 - b0) * xp); ab = D - A; t = np.clip((P - A) @ ab / (ab @ ab), 0, 1); c = A + t[:, None] * ab; d = P - c; l = np.linalg.norm(d, axis=1) + 1e-12; r = ra + (rb - ra) * t + cf['pad']; m = (l < r) & free & ~lost      # (on its way back it may pass: pushed out of the arm on the side it has slipped to, it would never get there)
                    if m.any(): g, dp = side(d[m], l[m], was[m] - A0 - t[m, None] * (D0 - A0), r[m]); n = g / dp[:, None]; dp = dp[:, None]; P[m] += g; cm = (c - (A0 + t[:, None] * (D0 - A0)))[m]; s.rub(P, old, m, n, dp, cm, cf['rub']); touch.append((np.flatnonzero(m), n, cm / h))
                z = H.push(P, was, HA, HB, *(a + (b - a) * xp for a, b in zip(h0, h1)), cf['pad'], lost)
                if z is not None: q, g, k_, t = z; g = g * w[q]; l = np.linalg.norm(g, axis=1, keepdims=True); n = g / np.maximum(l, 1e-12); cm = ((h1[0] - h0[0])[k_] * (1 - t)[:, None] + (h1[1] - h0[1])[k_] * t[:, None]) / sub; P[q] += g; s.rub(P, old, q, n, l, cm, cf['rub']); touch.append((q, n, cm / h))      # the hand
                p, d = s.pen(P, T0, T1, x); dp = p + cf['pad'] + cf['gap'] * sm(np.einsum('ij,ij->i', N, d) * 2) - L['allow']; m = (dp > 0) & free; g = d * np.minimum(np.maximum(dp, 0), .004)[:, None]      # the robe, the sash, the skirt; the wall that looks away from them lies on the one that looks at them
                for i_, n, _ in touch: g[i_] *= 1 - sm(np.einsum('ij,ij->i', d[i_], n) / -.3)[:, None]      # cloth between her arm and her body stays there, pressed: pushed off the robe all the same, that wall climbed over her arm and tore open on it
                if m.any(): q = np.minimum(dp[m], .004)[:, None]; P[m] += g[m]; s.rub(P, old, m, d[m], q, go * h, cf['rub'] * .6); touch.append((np.flatnonzero(m), d[m], go))
                Vn = (P - old) / h; V = Vn
                for i_, n, vc in touch: V[i_] -= n * np.maximum(0, np.einsum('ij,ij->i', V[i_] - vc, n))[:, None]      # what a contact pushed out does not fly off
                sp = np.linalg.norm(V - go, axis=1, keepdims=True); V = go + (V - go) * np.minimum(1, cf['vmax'] / np.maximum(sp, 1e-9)); V[pins] = (p1 - p0) * fps
            p0, c0, b0_, h0 = p1, c1, b1_, h1; out[f] = P
        return out

    def raised(s, L, M):
        (b0, p0, _, p1, _, _) = L['caps'][0]; d = M[b0, :, :3] @ (p1 - p0); u = d[2] / max(np.linalg.norm(d), 1e-9); return float(sm((u + .1) / .8))
    def reach(s, L, M):
        """How much longer the sleeve may be with its arm where it is: drawn sleeves stay at the wrist of a raised arm, a real one, sewn to the robe low at her side, would bare the forearm. 1 with the arm down."""
        return 1. + s.cf['reach'] * s.raised(L, M)

    @staticmethod
    def rub(P, old, m, n, dp, go, mu):
        """Cloth drags on what it lies on: sideways slip against it, less up to friction times the push."""
        d = P[m] - old[m] - go; t = d - n * np.einsum('ij,ij->i', d, n)[:, None]; l = np.linalg.norm(t, axis=1, keepdims=True); P[m] -= t * np.minimum(1, mu * dp / np.maximum(l, 1e-12))

    def pinned(s, L, M): q = L['pins']; return lbs(L['V'][q], L['I'][q], L['W'][q], M)

    def fit(s, L, X, film=None): G, L['made'] = steady.fit(L, X, LEAN, s.cf['fit'], film, THICK); return G

    def lead(s, M, n):
        """n frames from the modelled pose into pose M, every joint turning about itself (blended in a straight line an arm would cut through its own sleeve and leave it knotted)."""
        E = np.concatenate([M, np.repeat([[[0, 0, 0, 1.]]], len(M), 0)], 1); P = E @ s.rest; out = np.zeros((n,) + M.shape); order = sorted(range(len(M)), key=lambda b: s.deepness(b))
        rel = {b: (np.linalg.inv(s.rest[s.par[b]]) @ s.rest[b] if s.par[b] >= 0 else s.rest[b]) for b in order}; loc = {b: np.linalg.inv(rel[b]) @ (np.linalg.inv(P[s.par[b]]) @ P[b] if s.par[b] >= 0 else P[b]) for b in order}
        for i in range(n):
            w = sm(i / (n * .72)); Q = np.zeros_like(P)
            for b in order: a = np.eye(4); a[:3, :3] = part_turn(loc[b][:3, :3], w); a[:3, 3] = loc[b][:3, 3] * w; Q[b] = (Q[s.par[b]] if s.par[b] >= 0 else np.eye(4)) @ rel[b] @ a
            out[i] = (Q @ s.ri)[:, :3]
        return out

    def deepness(s, b): return 0 if s.par[b] < 0 else 1 + s.deepness(s.par[b])

    def run(s, Ms, fps=30, pre=0, loop=0, sub=None, warm=None, takes=None, guide=None, each=None, only=None, trunk=None):
        """Ms: bone matrices (posed times rest inverse, world) frame by frame, the first `pre` only to settle. Returns for each later frame {bone index: 3 x 4}; a loop of
        `loop` frames comes back to where it began. takes: {part: which take}, see TAKES. each: {'L': {...}}: one side's own values of CF, and the take it begins with (moves.sleeve). only: these parts alone. trunk: a file, where her robe and skirt are
        in every frame: worked out by the first sleeve, a sixth of its time, and the same for all takes."""
        Ms = np.asarray(Ms, float)[:, :, :3]; cf = s.cf; warm = cf['warm'] if warm is None else warm
        if loop and pre >= loop and pre < cf['pre']:                   # a loop goes round until it repeats itself
            b = s.spine[0]; hp = lambda M: M[b, :, :3] @ s.rest[b][:3, 3] + M[b, :, 3]; go = hp(Ms[loop]) - hp(Ms[0]); m = int(math.ceil((cf['pre'] - pre) / loop)); ext = []
            for j in range(m, 0, -1): c = Ms[:loop].copy(); c[..., 3] -= go * j; ext.append(c)
            Ms = np.concatenate(ext + [Ms]); pre += m * loop
        A = np.concatenate([s.lead(Ms[0], warm), Ms]);      # from the modelled pose into the first one, then a moment to come to rest
        try: TR = pickle.load(open(trunk, 'rb')) if trunk else None
        except (OSError, EOFError): TR = None
        if TR is None:
            TR = [s.trunk(M) for M in A]
            if trunk: pickle.dump(TR, open(f'{trunk}.{os.getpid()}', 'wb')); os.replace(f'{trunk}.{os.getpid()}', trunk)
        n_out = len(Ms) - pre; out = [{} for _ in range(n_out)]; s.deep = 0.; s.X = {}; keep, s.cf = cf, dict(cf, sub=sub or cf['sub']); cf = s.cf
        for L in s.sl:
            if only and L['part'] not in only: continue
            own = dict((each or {}).get('L' if L['sd'] == 'left' else 'R', {})); tk = (takes or {}).get(L['part'], 0) + int(own.pop('take', 0)); s.cf = dict(cf, **own)
            X = s.fall(L, A, TR, fps, TAKES[tk % len(TAKES)], guide.at(TRUST[tk % len(TRUST)]) if guide else None, [None if i < warm else (i - warm - pre) % loop if loop else max(0, i - warm - pre) for i in range(len(A))])[warm:]; Y = X[pre:]; Mp = Ms[pre:]; tr = TR[warm + pre:]
            if loop and pre >= loop:                                    # the cycle before and this one differ by almost nothing once it has settled: one fades into the other, and the loop closes
                b = s.spine[0]; hp = lambda M: M[b, :, :3] @ s.rest[b][:3, 3] + M[b, :, 3]; Z = X[pre - loop:pre] + hp(Ms[pre]) - hp(Ms[pre - loop]); s.drift = float(np.abs(Z - Y[:loop]).max()); w = np.linspace(0, 1, loop, endpoint=False)[:, None, None]; Y = Y[:loop] * (1 - w) + Z * w
            n = len(Y); film = steady.Film(s, L, Mp[:n], tr[:n], bool(loop)); film.K = np.array([s.reach(L, M) for M in Mp[:n]]); Y, d = film.settle(Y); s.deep = max(s.deep, d); s.X[L['part']] = Y; G = s.fit(L, Y, film)
            for f in range(len(Y)):
                for k, b in enumerate(L['ib']): out[f][b] = G[f, k]
        s.cf = keep; return out

    def local(s, out, M):
        """The solved bones as their own pose channels: {name: 4 x 4 basis} against their posed parents."""
        W = {}; E = lambda a: np.vstack([a, [0, 0, 0, 1.]])
        for b, m in out.items():
            p = s.par[b]; pm = E(out[p]) if p in out else E(M[p][:3]); W[s.names[b]] = s.ri[b] @ np.linalg.inv(pm) @ E(m) @ s.rest[b]
        return W

def rehearsal(S, fps=30):
    """Bone matrices of a warm-up that shows the cloth what arms do: hang, swing to and fro, reach out and up, fold, drop. Both arms, not quite together."""
    def turn(axis, deg): a = nrm(np.array(axis, float)); c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + s * K + (1 - c) * K @ K
    def about(R, p): return np.concatenate([R, (p - R @ p)[:, None]], 1)
    key = [(0, 0, 0, 0), (26, 14, 0, 8), (38, 12, 34, 22), (50, 12, -30, 6), (62, 12, 36, 40), (74, 10, -28, 8), (90, -48, 10, 12), (104, -95, 5, 35), (116, -60, 30, 95), (130, -70, 0, 60), (146, 16, 5, 6), (160, 4, 62, 95), (176, -10, 70, 100), (192, 14, 0, 8)]      # frame; down beside the body, forward, elbow (degrees from the modelled pose)
    T = np.array(key, float); E = lambda a: np.vstack([a, [0, 0, 0, 1.]]); out = []; kids = {}
    for i, p in enumerate(S.par): kids.setdefault(p, []).append(i)
    def below(b): r = [b]; [r.extend(below(c)) for c in kids.get(b, [])]; return r
    for f in range(int(T[-1, 0]) + 8):
        M = np.repeat(np.eye(4)[None], len(S.names), 0)
        for sd, sg, lag in (('left', 1, 0), ('right', -1, 5)):
            t = max(0., f - lag); i = int(np.clip(np.searchsorted(T[:, 0], t) - 1, 0, len(T) - 2)); u = sm((t - T[i, 0]) / (T[i + 1, 0] - T[i, 0])); d, w, e = T[i, 1:] + (T[i + 1, 1:] - T[i, 1:]) * u; up, fo = S.bi[sd + 'UpperArm'], S.bi[sd + 'LowerArm']; a, b = S.rest[up][:3, 3], S.rest[fo][:3, 3]; ax = nrm(b - a); hinge = nrm(np.cross(ax, [0, -1., 0]))
            A = E(about(turn([1, 0, 0], -w) @ turn([0, 1, 0], sg * d), a)); F = A @ E(about(turn(hinge, e), b))
            for j in below(up): M[j] = A
            for j in below(fo): M[j] = F
        out.append(M[:, :3])
    return np.array(out)

def settle(arm, info, objs, frames=34):
    """A still pose: let the sleeves come to rest in it (lab, poses)."""
    from mathutils import Matrix
    S = Sleeves(arm, info, objs)
    if not S.on: return
    M = matrices(arm, S); o = S.run([M] * (frames + 1), pre=frames, sub=12)[0]
    for n, m in S.local(o, M).items(): arm.pose.bones[n].matrix_basis = Matrix(m.tolist())

def matrices(arm, S): return np.array([np.array(arm.pose.bones[n].matrix) @ S.ri[i] for i, n in enumerate(S.names)])
