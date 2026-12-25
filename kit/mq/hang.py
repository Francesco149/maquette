"""Long hair over a body that has changed. Hair is no skin: laid on a larger chest by the bend of the space (fit.Field) a lock swells with it. Here each lock is a cord: its middle line goes out with what it lies on, and the lock is laid along the new line at its old length, so it keeps its width and thickness and its tip ends higher (over a small chest: lower).
Locks that lie together take one way together, or a bundle would spread like the skin under it. What sits on a lock (a tie, a ribbon, the brush of a braid) goes with it in one piece."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from mathutils import Vector
from mq import fit as K
NODES, TOGETHER = 96, .035                                                # points on a middle line; how far locks share their way (m)

def unit(X): return X / np.maximum(np.linalg.norm(X, axis=1), 1e-12)[:, None]
def turned(a, b, O):
    """Offsets O turned the shortest way from direction a to direction b (Rodrigues), each by its own."""
    v = np.cross(a, b); c = (a * b).sum(1)[:, None]; return O * c + np.cross(v, O) + v * (v * O).sum(1)[:, None] / np.maximum(1 + c, .05)

class Lock:
    """One connected piece as a cord: its middle line C from the root on, how far along it each point lies (s) and its offset from there (off). Along is the slowest wave of the mesh (Fiedler), which runs through a tube or a strip ring by ring."""
    def __init__(k, V, E):
        n = len(V); w = 1 / np.maximum(np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1), 1e-5); M = np.zeros((n, n)); M[E[:, 0], E[:, 1]] = M[E[:, 1], E[:, 0]] = w; f = np.linalg.eigh(np.diag(M.sum(1)) - M)[1][:, 1]
        o = f.argsort(kind='stable'); m = max(n // 12, 1); f = f * (-1 if V[o[:m], 2].mean() > V[o[-m:], 2].mean() else 1); t = np.arccos(np.clip(np.where(f > 0, f / max(f.max(), 1e-12), f / max(-f.min(), 1e-12)), -1, 1)) / np.pi; k.V = V      # that wave is a cosine: root 0, tip 1
        g = int(np.clip(n // 12, 2, 7)); B = lambda t: np.polynomial.chebyshev.chebvander(2 * t - 1, g); k.C = B(np.linspace(0, 1, NODES)) @ np.linalg.lstsq(B(t), V, rcond=None)[0]      # one plain curve through all points; waves and a curl at the end are offsets from it and go along unbent
        k.sheet = k.C[0, 2] - k.C[-1, 2] < .45 * np.ptp(V[:, 2])            # wider than long, or no way down in it: no cord
        if k.sheet: k.C = V; return
        k.s0 = k.far(k.C); k.s = np.interp(t, np.linspace(0, 1, NODES), k.s0); k.T = k.along(k.C); up = np.where(k.T[NODES * 6 // 10:, 2] > -.15)[0]; k.s = np.minimum(k.s, k.s0[NODES * 6 // 10 + up[0]]) if len(up) else k.s      # a tip that curls up keeps its curl: it goes in one piece from where it turns
        k.off = V - k.at(k.s, k.s0, k.C); k.turn = float(1 - K.smooth((np.percentile(np.linalg.norm(k.off, axis=1), 90) - .04) / .03))      # a wide sheet is not turned: its far edges would swing out
    @staticmethod
    def far(P): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    @staticmethod
    def at(s, S, P): return np.stack([np.interp(s, S, P[:, i]) for i in range(3)], 1)
    def along(k, P):
        """Directions of a line, evened out over a tenth of it: a lock bends, it does not kink."""
        d = np.gradient(P, axis=0); m = NODES // 20; q = np.pad(d, ((m, m), (0, 0)), 'edge'); return unit(np.stack([np.convolve(q[:, i], np.hanning(2 * m + 3)[1:-1], 'valid') for i in range(3)], 1))
    def lay(k, D):
        """The points with the middle line moved by D: every point as far along the new line as it was along the old. A line that has become shorter goes on, downward."""
        if k.sheet: return k.V + D
        if np.abs(D).max() < 1e-6: return k.V.copy()
        N = k.C + D; S = k.far(N); T = k.along(N); more = k.s0[-1] - S[-1]
        if more > 0: e = unit(T[-1:] + [0, 0, -min(.5, 8 * more)])[0]; N = np.r_[N, [N[-1] + e * (more + .01)]]; S = np.r_[S, S[-1] + more + .01]; T = np.r_[T, T[-1:]]
        return k.V + (k.at(k.s, S, N) - k.at(k.s, k.s0, k.C)) + k.turn * (turned(unit(k.at(k.s, k.s0, k.T)), unit(k.at(k.s, S, T)), k.off) - k.off)

def pieces(V, E):
    """Which connected piece each point belongs to."""
    return connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(V),) * 2), directed=False)[1]

def buried(skin, cloth, X, gap=.004, reach=.035):
    """How far each point is short of lying free on her: in skin, under cloth, and which way is out. Out is away from the skin, not a cloth's normal: collars and hems have an inner side that faces her, and hair by their normals was sent through them."""
    C, N, d = K.closest(skin, X, .2); u = np.where((d > .002)[:, None], unit(X - C), N); deep = np.where(d < gap, gap - np.nan_to_num(d), 0.); over = np.zeros(len(X))
    for i in np.where(~np.isnan(d))[0] if cloth else ():
        v = Vector(u[i]); p = Vector(X[i]) - v * gap; far = 0.
        for _ in range(8):                                                # the outermost layer near her counts
            h = cloth.ray_cast(p + v * far, v, reach - far)
            if h[0] is None: break
            over[i] = far + h[3]; far = over[i] + 1e-4
            if far >= reach: break
    return np.maximum(deep, over), u

def hang(V, E, low, field, was, now):
    """V, E: all hair points and edges, on the new bones, before the flesh. low: where the head ends. field(X): how the skin's flesh moves the space there. was: how deep each point lay in skin or cloth before the change; now(X): how deep points lie now, and which way is out (buried). -> new points."""
    lab = pieces(V, E); ramp = lambda X: K.smooth((low - .01 - X[:, 2]) / .04)[:, None]; Y = V.copy(); L, ride = [], []
    if not (V[:, 2] < low - .01).any(): return Y
    for c in range(lab.max() + 1):
        i = np.where(lab == c)[0]; X = V[i]
        if not ramp(X).any(): continue
        if ramp(X[X[:, 2].argmax()][None])[0, 0] > .5: ride.append(i); continue      # begins below the head: it sits on something
        at = np.full(len(V), -1); at[i] = np.arange(len(i)); L.append((i, Lock(X, at[E[lab[E[:, 0]] == c]])))
    if not L: return Y + field(V) * ramp(V)
    C = np.vstack([k.C for _, k in L]); cut = np.cumsum([0] + [len(k.C) for _, k in L]); kd = cKDTree(C); near = kd.query_ball_point(C, 2.5 * TOGETHER); a = np.repeat(np.arange(len(C)), [len(q) for q in near]); b = np.concatenate(near).astype(int); w = np.exp(-(np.linalg.norm(C[a] - C[b], axis=1) / TOGETHER) ** 2); G = coo_matrix((w, (a, b)), shape=(len(C),) * 2).tocsr(); G = G.multiply(1 / G.sum(1)).tocsr()
    R = ramp(C); D = G @ field(C) * R; own = np.concatenate([i for i, _ in L]); was = was[own]
    lay = lambda: np.vstack([k.lay(D[p:q]) for (_, k), p, q in zip(L, cut, cut[1:])])
    P = lay(); hold = ramp(V[own])[:, 0]; hold = hold * (1 - K.smooth(was[cKDTree(V[own]).query(V[own], k=min(24, len(own)))[1]].max(1) / .01 - .3))      # a lock made to go through a bow stays in it
    for it in range(8):                                                    # off her skin and clothes, at least as it was: again the lines go, not the points
        d, m = now(P); need = np.maximum(d - was, 0) * hold
        q = need > 5e-4
        if not q.any(): break
        M = C + D; d, j = cKDTree(P[q]).query(M, k=min(24, int(q.sum()))); d, j = d.reshape(len(M), -1), j.reshape(len(M), -1); f = need[q][j] * K.smooth(1.3 * (1 - d / .07)); g = f.argmax(1); r = np.arange(len(M)); D = D + 1.2 * (G @ (m[q][j[r, g]] * f[r, g][:, None])) * R; P = lay()
    Y[own] = P
    if ride:
        kd = cKDTree(V[own]); link = [cKDTree(V[i]) for i in ride]; n = len(ride); t = np.array([[link[x].query(V[ride[y]])[0].min() < .006 for y in range(n)] for x in range(n)]); g = connected_components(coo_matrix(t), directed=False)[1]
        for c in range(g.max() + 1): i = np.concatenate([ride[x] for x in np.where(g == c)[0]]); j = np.unique(kd.query(V[i], k=min(6, len(own)))[1]); Y[i] = K.rigid(V[own][j], P[j], 1., 1.)(V[i]) if len(j) > 3 else V[i] + (P[j] - V[own][j]).mean(0)      # a knot, its loops and ends: one piece
    return Y
