"""The cloth of a whole clip at once, so that nothing it needs (threads of one length, two walls in order, no arm or robe through it) is put right in one frame alone.

Why: the falling cloth is smooth, but repairing and fitting it frame by frame is not. Each frame found its own answer, and a sleeve changed its shape for a frame or two: up to 100 mm for a
point, 20 mm for a patch, in an idle whose cloth moved by 5. So time is one more thread here: every point is tied to itself a frame earlier and later (as seen from the arm that carries
it), and all the frames are solved together, sweep by sweep. The same holds for the bones that carry the cloth: each is fitted with its neighbours in time.
Arrays are points x frames x 3."""
import math
import numpy as np

def sm(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def nrm(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
dot = lambda a, b: np.einsum('...i,...i->...', a, b)

PACE = .006; LOOSE = .12; SWEEPS = 70; TIE = .9; REACH = .022; MOST = .007; PITS = .06; FLIP = 50.; GIVE = .5, .4, 1.; CROOKED = .045                 # how much a point may change its pace from frame to frame as seen from its arm (body heights), and the share of the arm's own change it may have on top; sweeps;
# a bone's tie to itself in the frames beside (against its cloth); the size of a bone for that; the furthest the fit is pushed off the cloth to clear a contact; how far from the armhole the
# cloth is kept fair; degrees a bone may turn in a frame before it counts as having changed its mind;
# how far into an arm (of its thickness) cloth may be pressed by the body behind it, from how straight behind on, and fully from where
CLOSE = .014; APART = .0035; BULGE = .002; NEARS = 4.; GAIN = 2.2; WIDE = .012; TAUT = 1.4      # lining to lining (Film.meet): how near counts, how far apart they stay, how far what lies between two sides of a crease bulges out; in the fit: how much more such points count, how hard and how far they are pushed, and how long that may draw a thread

def press(dn, r, most, give, lo, hi):
    """How far her clothes may push cloth that lies on a capsule of her arm (r: where it lies, dn: the push against the way out of the arm). Between an arm and the body there is less room than cloth and pads need: behind the arm it gives into it a little, beside that it stays
    where it is. Pushed on regardless, that wall climbs over the arm and tears open on it."""
    c = np.maximum(-dn, 1e-3); return np.maximum(give * r * np.clip((c - lo) / (hi - lo), 0, 1), most * (1 - sm(c / .3)))

class Film:
    """One sleeve L of the Sleeves S over the frames Ms (trunks TR), a loop or not."""
    def __init__(s, S, L, Ms, TR, loop):
        from scipy import sparse
        s.L, s.C, s.cf = L, L['C'], S.cf; n = s.n = len(Ms); V = L['V']; C = s.C; i = np.arange(n); s.pv, s.nx = ((i - 1) % n, (i + 1) % n) if loop else (np.maximum(i - 1, 0), np.minimum(i + 1, n - 1)); s.loop = loop
        s.mid = np.ones(n) if loop else ((i > 0) & (i < n - 1)) * 1.                    # a clip's first and last frame have one neighbour: nothing to compare
        s.at = S.above(L, Ms).transpose(1, 0, 2); s.free = (C.w > 0)[:, None, None] * 1.; s.allow = L['allow'][:, None]
        turn = lambda b, p: np.einsum('fij,j->fi', Ms[:, b, :, :3], p) + Ms[:, b, :, 3]; s.caps = [(turn(b, p), turn(c, q), ra, rb) for i, (b, p, c, q, ra, rb) in enumerate(L['caps']) if i != 2]; s.H = L['hand']; s.HA, s.HB = (x.transpose(1, 0, 2) for x in s.H.ends(Ms)); s.ways = None      # upper arm, forearm, the crook of the elbow; the hand by itself, bone by bone
        s.pin = np.array([S.pinned(L, M) for M in Ms]).transpose(1, 0, 2); q, _, _, far = L['by']; s.byq, s.byt, s.far = q, np.array([S.by(L, M) for M in Ms]).transpose(1, 0, 2), far[:, None]
        z = max(len(t['R']) for t in TR); R = np.zeros((n, z) + TR[0]['R'].shape[1:]); c = np.zeros((n, z, 2)); s.nz = np.array([len(t['R']) for t in TR]); s.z0 = np.array([t['z0'] for t in TR]); s.dz = S.DZ
        for f, t in enumerate(TR): R[f, :s.nz[f]] = t['R']; c[f, :s.nz[f]] = t['c']
        s.R, s.c = R, c
        hip = turn(S.spine[0], S.rest[S.spine[0]][:3, 3]); arm = np.maximum.reduce([s.acc((p - hip)[None])[0] for p in (s.caps[1][0], s.caps[1][1])]); s.cap = PACE + LOOSE * s.even(np.maximum.reduce([arm, arm[s.pv], arm[s.nx]])[None, :, None], 1)[0, :, 0]      # how fast the arm itself changes pace (elbow and wrist, against her hips)
        def share(rows, signs, m): return sparse.coo_matrix((np.repeat(np.array(signs, float), m), (np.concatenate(rows), np.tile(np.arange(m), len(rows)))), shape=(C.n, m)).tocsr()
        w = C.wall; A = share((w, C.tw[w]), (1, -1), len(w)); s.A = sparse.diags(1 / np.maximum(np.asarray(abs(A).sum(1)).ravel(), 1)) @ A; a, b, _ = C.fold; s.B = share((a, b, C.tw[a], C.tw[b]), (-1, 1, -1, 1), len(a))      # what pushes on which points
        F = C.F; s.FV = sparse.coo_matrix((np.ones(F.size), (F.T.ravel(), np.tile(np.arange(len(F)), 4))), shape=(C.n, len(F))).tocsr()
        E = C.E; G = sparse.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(C.n, C.n)).tocsr() + sparse.identity(C.n); s.near = sparse.diags(1 / np.asarray(G.sum(1)).ravel()) @ G; G = G - sparse.identity(C.n); s.ring = sparse.diags(1 / np.maximum(np.asarray(G.sum(1)).ravel(), 1)) @ G; s.pit = (1 - sm(C.along / PITS)) * (len(C.pins) > 0)
    def by(s, A, X): return (A @ X.reshape(len(X), -1)).reshape(A.shape[0], *X.shape[1:])
    def normal(s, P): F = s.C.F; return nrm(s.by(s.FV, np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 1]])))
    def acc(s, Z): return np.linalg.norm(Z[:, s.nx] - 2 * Z + Z[:, s.pv], axis=-1) * s.mid
    def even(s, X, k=1):
        """A push felt a frame earlier and later."""
        for _ in range(k): X = .25 * X[:, s.pv] + .5 * X + .25 * X[:, s.nx]
        return X

    def pull(s, P, h=1 / 540):
        """Threads back to their length (as Cloth.pull, every frame at once)."""
        for bs, soft in s.C.sets:
            al = (s.cf[soft] if soft else 0.) / (h * h)
            for a, b, l0, wa, wb, w in bs:
                d = P[b] - P[a]; l = np.sqrt(dot(d, d)) + 1e-12; l0 = l0[:, None] * getattr(s, 'K', np.ones(s.n))[None, :]; c = (l - l0) / (w + al)[:, None]
                if soft == 'bend': lo = s.cf['crease'] * l0; c = np.where(l < lo, np.minimum(c, (l - lo) / w[:, None]), c)
                g = d * (c / l)[..., None]; P[a] += g * wa[:, None, None]; P[b] -= g * wb[:, None, None]

    def curtain(s, P, gap, most=.004):
        """The two walls in order (as Cloth.curtain)."""
        C = s.C; v, tw = C.wall, C.tw; M = (P + P[tw]) / 2
        if len(v):
            n = s.normal(M)[v]; d = P[v] - P[tw[v]]; h = dot(d, n); th = C.thick[:, None]; lo = np.minimum(gap, .85 * th); hi = 1.7 * th + .012; e = np.maximum(0, lo - h) - np.maximum(0, h - hi) * .3; t = d - h[..., None] * n
            P += s.by(s.A, n * (np.clip(e, -most, most) * .5)[..., None] - t * .06) * s.free
        a, b, l0 = C.fold
        if len(a):
            d = M[b] - M[a]; l = np.linalg.norm(d, axis=-1) + 1e-12; e = np.clip(.8 * l0[:, None] - l, 0, most); k = s.by(abs(s.B), (e > 0)[..., None] * 1.); P += s.by(s.B, d * (e / l * .5)[..., None]) / np.maximum(k, 1) * s.free

    def meet(s, P, all=True):
        """Where two pieces of the sleeve lie on each other lining to lining, whichever points these are (front and back, or the two sides of a crease): cloth slides, and the pairs of `curtain` say nothing by the armhole or between the threads. Every face in nine
        points, each with the nearest that looks the other way in its frame. Lining to lining, and not cloth to cloth as in a tuck, tells what lies between the two along the cloth: it bulges outward.
        all: look everywhere; else only where anything was near the last time."""
        from scipy.spatial import cKDTree
        F, n = s.C.F, s.n; m = 9 * len(F)
        if not hasattr(s, 'V9'):
            u = (np.arange(3) + .5) / 3; a, b = (x.ravel() for x in np.meshgrid(u, u)); s.G = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1); s.V9 = np.einsum('gk,fki->fgi', s.G, s.L['V'][F]).reshape(-1, 3); s.V_ = cKDTree(s.L['V']); s.lr = np.repeat(s.C.side[F].mean(1), 9)
        X = np.einsum('gk,fkni->fgni', s.G, P[F]).reshape(m, n, 3); N = np.repeat(nrm(np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 1]])), 9, 0) * CLOSE; ks = []
        if all: s.hot = [np.arange(m)] * n
        for f in range(0, n, 2):                                          # (after the first look only what was anywhere near; what is found in one frame is tried in the next as well)
            h = s.hot[f]; A = np.hstack([X[h, f], N[h, f]]); d, j = cKDTree(A, balanced_tree=False, compact_nodes=False).query(A * (1, 1, 1, -1, -1, -1), distance_upper_bound=CLOSE * (1.6 if all else 1)); i = np.flatnonzero(d < CLOSE); ks.append(np.stack([h[i], h[j[i]], np.full(len(i), f)]))
            if all: near = np.zeros(m, bool); i = np.flatnonzero(np.isfinite(d)); near[i] = near[j[i]] = True; s.hot[f] = np.flatnonzero(near)
        i, j, f = np.concatenate(ks, 1); rest = np.linalg.norm(s.V9[i] - s.V9[j], axis=1); k = rest > .01; i, j, f, rest = i[k], j[k], f[k], rest[k]; r = s.V_.query((s.V9[i] + s.V9[j]) / 2)[1]
        walls = (s.lr[i] * s.lr[j] < 0) & (np.minimum(abs(s.lr[i]), abs(s.lr[j])) > .1); k = walls | (dot(s.normal(P)[r, f], P[r, f] - (X[i, f] + X[j, f]) / 2) > BULGE); i, j, f, rest = i[k], j[k], f[k], rest[k]; k = f + 1 < n; i, j, f, rest = np.r_[i, i[k]], np.r_[j, j[k]], np.r_[f, f[k] + 1], np.r_[rest, rest[k]]
        return F[i // 9] * n + f[:, None], F[j // 9] * n + f[:, None], s.G[i % 9], s.G[j % 9], np.minimum(APART, .5 * rest)[:, None]

    def often(s, met):
        """The share of the frames in which a point lies there."""
        c = np.zeros(s.C.n * s.n); c[np.r_[met[0].ravel(), met[1].ravel()]] = 1; return c.reshape(-1, s.n).mean(1)

    def taut(s, P):
        """No thread drawn out to more than TAUT of its length: over a sharply bent elbow pushes add up."""
        for a, b, l0, wa, wb, w in s.C.sets[0][0]: d = P[b] - P[a]; l = np.sqrt(dot(d, d)) + 1e-12; g = d * (np.maximum(0, l - TAUT * l0[:, None]) / w[:, None] / l)[..., None]; P[a] += g * wa[:, None, None]; P[b] -= g * wb[:, None, None]

    def apart(s, P, met, most=.004):
        """Each on its own side, by as much as two linings are thick: one that has come out through the other shows its lining."""
        A, B, ga, gb, lo = met; Q = P.reshape(-1, 3); at = lambda F, g: np.einsum('kj,kji->ki', g, Q[F]); way = lambda F: nrm(np.cross(Q[F[:, 2]] - Q[F[:, 0]], Q[F[:, 3]] - Q[F[:, 1]])); na, nb = way(A), way(B); m = nrm(na - nb); x = at(A, ga) - at(B, gb); h = dot(x, m)[:, None]
        k = np.flatnonzero((dot(na, nb) < -.2) & (h < lo)[:, 0] & (np.linalg.norm(x - h * m, axis=1) < .008))
        if not len(k): return
        e = np.minimum(lo - h, most)[k] * .5 * m[k]; N = len(Q); w = np.zeros(N); q = np.zeros((N, 3))
        for F, g, sg in ((A[k], ga[k], 1), (B[k], gb[k], -1)):
            for j in range(4): w += np.bincount(F[:, j], g[:, j], N); q += np.stack([np.bincount(F[:, j], g[:, j] * sg * e[:, c], N) for c in range(3)], 1)
        P += (q / np.maximum(w, 1e-9)[:, None]).reshape(P.shape) * 1.6 * s.free

    def pen(s, P):
        """How deep in the trunk, and the level way out (as Sleeves.pen)."""
        DZ, NTH = s.dz, s.R.shape[2]; f = np.arange(s.n)[None]; k = np.clip((P[..., 2] - s.z0) / DZ, 0, s.nz - 1.001); i = k.astype(int); a = k - i; i1 = np.minimum(i + 1, s.nz - 1); c = s.c[f, i] * (1 - a[..., None]) + s.c[f, i1] * a[..., None]
        d = P[..., :2] - c; r = np.hypot(d[..., 0], d[..., 1]); t = np.arctan2(d[..., 1], d[..., 0]) / (2 * math.pi) * NTH; j = np.floor(t).astype(int); b = t - j; j0, j1 = j % NTH, (j + 1) % NTH
        Rr = (s.R[f, i, j0] * (1 - b) + s.R[f, i, j1] * b) * (1 - a) + (s.R[f, i1, j0] * (1 - b) + s.R[f, i1, j1] * b) * a; out = P[..., 2] < s.z0 - DZ
        return np.where(out, -1., Rr - r), np.concatenate([d / np.maximum(r, 1e-6)[..., None], np.zeros(d.shape[:2] + (1,))], 2)

    def clear(s, P, most=.006):
        """Off the arm, the hand and her clothes; on the side of the arm it belongs to. Every push is felt in the frames beside. -> how deep a point still sat in her clothes"""
        N = s.normal(P); on = []
        for k, (a, b, ra, rb) in enumerate(s.caps):
            ab = b - a; t = np.clip(dot(P - a, ab) / dot(ab, ab), 0, 1); d = P - a - t[..., None] * ab; l = np.linalg.norm(d, axis=-1) + 1e-12; r = ra + (rb - ra) * t + s.cf['pad']; m = np.nonzero(l < r); d, l, r = d[m], l[m], r[m]; g, w = s.out(d, l, r, s.ways[k][m] if s.ways else None); P[m] += g * s.free[m[0], 0]; k == 1 and on.append((m, g / w[:, None], r))
        if s.ways: s.look(P) if s.tick % 24 == 0 else None; s.tick += 1; s.hand(P, on)
        p, d = s.pen(P); dp = p + s.cf['pad'] + s.cf['gap'] * sm(dot(N, d) * 2) - s.allow; far = np.full(dp.shape, 9.)
        for m, n, r in on: far[m] = np.minimum(far[m], press(dot(d[m], n), r, most, *GIVE))
        far[far > 8] = most
        P += d * np.clip(dp, 0, far)[..., None] * s.free; P[s.L['tied']] = s.pin
        return float(np.maximum(0, p - s.allow)[(s.C.w > 0) & ((s.C.along > PITS) | (len(s.C.pins) == 0))].max(initial=0.))      # (in the armpit there is never room, and nobody looks)

    @staticmethod
    def out(d, l, r, n0):
        """Out of a capsule, to the side the cloth fell on (n0): evened out over time a wall may have got across the arm."""
        n = d / l[:, None]; g = n * (r - l)[:, None]
        if n0 is not None: h = dot(d, n0); g = np.where((h < 0)[:, None], n0 * (r - h)[:, None], g)
        return g, np.linalg.norm(g, axis=1) + 1e-12

    def way(s, P, a, b): ab = b - a; t = np.clip(dot(P - a, ab) / dot(ab, ab), 0, 1); return P - a - t[..., None] * ab
    def sides(s, X):
        """Which side of her arm the cloth fell on; X itself is kept for the bones of the hand."""
        s.fell = X; s.tick = 0; return [nrm(s.way(X, a, b)) for a, b, _, _ in s.caps]

    def look(s, P):
        """The points and middles of faces near each bone of the hand, frame by frame, and the side of it they fell on."""
        F = s.C.F; n = len(P); mid = lambda P: np.concatenate([P, (P[F[:, 0]] + P[F[:, 1]] + P[F[:, 2]] + P[F[:, 3]]) / 4]); Z = mid(P); lo, hi = np.minimum(s.HA, s.HB).min(0) - .035, np.maximum(s.HA, s.HB).max(0) + .035; i, f = np.nonzero(((Z > lo) & (Z < hi)).all(-1)); K = []
        for k in range(s.H.n): d = s.way(Z[i, f], s.HA[k, f], s.HB[k, f]); m = np.flatnonzero((d * d).sum(1) < (s.H.r[k] + s.cf['pad'] + s.H.NEAR) ** 2); K.append((np.full(len(m), k), i[m], f[m]))
        k, i, f = (np.concatenate(x) for x in zip(*K)); o = np.argsort(i >= n, kind='stable'); k, i, f = k[o], i[o], f[o]; nv = int((i < n).sum()); a = s.HA[k, f]; ab = s.HB[k, f] - a; Y = mid(s.fell)[i, f]; s.by_ = (k, i[:nv], f, F[i[nv:] - n], a, ab, dot(ab, ab), nrm(s.way(Y, a, a + ab)))

    def hand(s, P, on):
        """Off palm, thumb and fingers (as Hand.push, every frame at once)."""
        k, i, f, F, a, ab, l2, n0 = s.by_
        if not len(k): return
        nv, n, fr = len(i), len(P), P.shape[1]; Q = P.reshape(-1, 3); v = i * fr + f[:nv]; F = F * fr + f[nv:, None]; X = np.concatenate([Q[v], (Q[F[:, 0]] + Q[F[:, 1]] + Q[F[:, 2]] + Q[F[:, 3]]) / 4]); d = X - a; t = np.clip(dot(d, ab) / l2, 0, 1); d -= t[:, None] * ab; l = np.sqrt(dot(d, d)) + 1e-12; r = s.H.r[k] + s.cf['pad']; m = np.flatnonzero(l < r)
        if not len(m): return
        g, w = s.out(d[m], l[m], r[m], n0[m]); m0 = m; b = m >= nv; at = np.r_[v[m[~b]], F[m[b] - nv].T.ravel()]; j = np.r_[np.flatnonzero(~b), np.tile(np.flatnonzero(b), 4)]; W = np.bincount(at, w[j], n * fr); q = np.flatnonzero(W > 0); g = np.stack([np.bincount(at, g[j, c] * w[j], n * fr)[q] for c in range(3)], 1) / W[q, None]; m = (q // fr, q % fr); P[m] += g * s.free[m[0], 0]; rr = np.zeros(n * fr); rr[at] = r[m0][j]; on.append((m, nrm(g), rr[q]))

    def fair(s, P, k=.6):
        """Cloth crushed past what cloth does (a face turned over against its neighbours: its lining would show) is drawn toward the points round it; so is, always, the cloth right by the armhole: a sleeve
        is cut for an arm held out, and under a lowered one there is more of it than room."""
        F = s.C.F; n = nrm(np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 1]])); N = s.normal(P); c = np.min([dot(n, N[F[:, j]]) for j in range(4)], 0); w = np.minimum(1, s.near @ np.minimum(1, s.FV @ sm((.45 - c) / .5)) * 1.5)
        w = np.maximum(s.even(w[..., None])[..., 0], s.pit[:, None] * .8); P += (k * w)[..., None] * (s.by(s.ring, P) - P) * s.free

    def seam(s, P): d = P[s.byq] - s.byt; l = np.linalg.norm(d, axis=-1) + 1e-12; P[s.byq] -= d * np.maximum(0, 1 - s.far / l)[..., None]

    def time(s, P, k=.7):
        """The thread through time: where a point changes its pace by more than it may, it and the cloth round it move toward the mean of the frames beside."""
        Z = P - s.at; a = s.acc(Z) / s.cap; a = np.maximum.reduce([a, a[:, s.pv], a[:, s.nx]]); w = s.near @ (s.near @ sm(a - .8)); w = np.maximum(w, sm(a - 1)) * s.mid; Z += (k * w)[..., None] * ((Z[:, s.pv] + Z + Z[:, s.nx]) / 3 - Z)
        if not s.loop and s.n > 3:
            for e, i, j in ((0, 1, 2), (-1, -2, -3)): Z[:, e] += (k * w[:, i])[:, None] * (2 * Z[:, i] - Z[:, j] - Z[:, e])      # the ends have one neighbour: on from the two frames beside
        P[:] = Z + s.at; P[s.L['tied']] = s.pin

    def settle(s, X, sweeps=SWEEPS):
        """X: frames x points x 3, the cloth as it fell. -> the same, steady and in order."""
        P = X.transpose(1, 0, 2).copy(); P[s.L['tied']] = s.pin; s.ways = s.sides(P); P = s.even(P - s.at, 2) + s.at; deep = 0.
        for i in range(sweeps):
            if i % 15 == 10: met = s.meet(P, i == 10)
            s.pull(P); s.fair(P); s.curtain(P, s.cf['gap']); i >= 10 and s.apart(P, met); s.seam(P); deep = s.clear(P); s.time(P); s.time(P) if i > sweeps - 6 else None
        return P.transpose(1, 0, 2), deep

def fit(L, X, lean, sweeps, film=None, thick=0., rounds=16, tie=TIE):
    """Bones that carry the cloth X (frames x points x 3): weighted Procrustes, each bone in turn on what the others leave over; with a film (a clip, not single poses) tied to itself in the
    frames beside. The open edge counts more, it is what one sees. Each point counts twice, the second a little way in along the normal: so the bones carry the cloth's direction too, and its
    lining stays on its own side. Then what the bones made of it is put right where it touches and fitted again. -> (frames x bones x 3 x 4, the cloth as they carry it)"""
    C = L['C']; w, free, n, V = L['w'], L['free'], len(X), L['V']; K = w.shape[1]; m = len(free); R = np.zeros((n, K, 3, 3)); T = np.zeros((n, K, 3)); P = X.transpose(1, 0, 2); both = lambda P, N: np.concatenate([P[free], P[free] - N[free] * lean])
    V_, w_ = both(V, C.normal(V)), np.vstack([w[free]] * 2); crook = np.exp(-(np.linalg.norm(V[free] - L['el'], axis=1) / CROOKED) ** 2) if film and 'el' in L else np.zeros(m); im = L['imp'][free] * (1 + 4 * crook); imp = np.r_[im, .6 * im]; most = (MOST + .02 * crook)[:, None, None]; idx = [np.flatnonzero(w_[:, k] > 1e-4) for k in range(K)]      # over a sharply bent elbow bones cut the corner, and the elbow comes out: those points count more, and are pushed further
    if film: H = np.array([w_[i, k] @ V_[i] / w_[i, k].sum() + REACH * e for k, i in enumerate(idx) for e in np.vstack([np.eye(3), -np.eye(3)])]).reshape(K, 6, 3); at = np.array([film.at[free][i[i < m]].mean(0) for i in idx])      # each bone as six points round its middle, seen from its arm
    def solve(k, Y, ww, p, tie):                                         # Y: points x frames x 3
        if tie and film: g = np.einsum('fij,hj->hfi', R[:, k], H[k]) + T[:, k] - at[k]; Y = np.concatenate([Y, .5 * (g[:, film.pv] + g[:, film.nx]) + at[k]]); p = np.vstack([p, H[k]]); ww = np.r_[ww, np.full(6, tie * ww.sum() / 6)]
        S_ = ww.sum(); pc = ww @ p / S_; yc = np.einsum('v,vfi->fi', ww, Y) / S_; U, _, Vt = np.linalg.svd((Y - yc).transpose(1, 2, 0) @ (ww[:, None] * (p - pc))); d = np.sign(np.linalg.det(U @ Vt)); U[:, :, 2] *= d[:, None]; r = U @ Vt; R[:, k] = r; T[:, k] = yc - np.einsum('fij,j->fi', r, pc)
    def carry(k, Q):
        """Two answers fit a folded patch about as well, half a turn apart, and frames on their own do not agree on one: where a bone turns by more than FLIP in a frame, it is handed on from the frame that fits best,
        both ways, each frame starting from its neighbour's answer. (Easing cannot mend it: it only squeezes the turn into fewer frames.)"""
        r = R[:, k]; nb = np.arange(n) if film.loop else np.arange(1, n); turn = np.degrees(np.arccos(np.clip((np.einsum('fij,fij->f', r[nb], r[nb - 1]) - 1) / 2, -1, 1)))
        if turn.max(initial=0.) < FLIP: return
        i = idx[k]; ww = w_[i, k] * imp[i]; p = V_[i]; Y = Q[i]; left = np.einsum('v,vf->f', ww, np.linalg.norm(np.einsum('fij,vj->vfi', r, p) + T[:, k] - Y, axis=2)); f0 = int(left.argmin()); pp = np.vstack([p, H[k]]); w2 = np.r_[ww, np.full(6, 2. * ww.sum() / 6)]; S_ = w2.sum(); pc = w2 @ pp / S_
        for step, count in ((1, n // 2 if film.loop else n - 1 - f0), (-1, (n - 1) // 2 if film.loop else f0)):
            f = f0
            for _ in range(count):
                g = f; f = (f + step) % n; y = np.vstack([Y[:, f], H[k] @ R[g, k].T + T[g, k] - at[k][g] + at[k][f]]); yc = w2 @ y / S_; U, _, Vt = np.linalg.svd((y - yc).T @ (w2[:, None] * (pp - pc))); U[:, 2] *= np.sign(np.linalg.det(U @ Vt)); R[f, k] = U @ Vt; T[f, k] = yc - R[f, k] @ pc
    part = lambda k, i: ((V_[i] @ R[:, k].transpose(0, 2, 1)).transpose(1, 0, 2) + T[:, k]) * w_[i, k][:, None, None]
    def sweep(Q, A, count, firm=0.):
        for c in range(count):                                            # firm: at first the tie rules, so a bone with two good answers takes the same one in every frame
            for k in range(K): i = idx[k]; wk = w_[i, k]; own = part(k, i); solve(k, (Q[i] - A[i] + own) / wk[:, None, None], wk ** 2 * imp[i], V_[i], tie * (1 + firm * (1 - c / count) ** 2)); A[i] += part(k, i) - own
        return A
    Q = both(P, np.stack([C.normal(x) for x in X], 1)); [solve(k, Q[i], w_[i, k] * imp[i], V_[i], 0) for k, i in enumerate(idx)]; [carry(k, Q) for k in range(K) if film and n > 2]; A = np.zeros_like(Q)
    for k, i in enumerate(idx): A[i] += part(k, i)
    A = sweep(Q, A, sweeps, 12.); Y = P.copy()
    more = np.zeros_like(Q[:m]); wide = np.zeros_like(more); cap = lambda D, most: D * np.minimum(1, most / np.maximum(np.linalg.norm(D, axis=2, keepdims=True), 1e-9))
    if film: imp = imp * np.tile(1 + NEARS * film.often(film.meet(P))[free] * (1 - np.minimum(1, 2 * crook)), 2)      # where two linings lie on each other a few millimetres decide which of them shows (the elbow has its own say)
    for z in range(rounds if film else 0):
        Y[free] = A[:m]; Z = Y.copy(); film.curtain(Z, 2 * thick + .0025); film.tick = 0; film.clear(Z); d = film.even(Z - Y)[free]; Y = Z.copy(); met = met if z % 2 else film.meet(Z, False); [film.apart(Z, met) for _ in range(3)]; film.taut(Z); film.clear(Z); film.apart(Z, met); [film.taut(Z) for _ in range(3)]; o = film.even(Z - Y)[free]
        if max(np.abs(d).max(), np.abs(o).max()) < 5e-4: break
        more = cap(more + d * 1.3, most); wide = cap(wide + o * GAIN, WIDE); q = more + wide; A = sweep(Q + np.concatenate([q, q]), A, 3)      # never more than so much in all: pushed on and on by what it cannot obey, a bone turns over
    Y[free] = A[:m]; e = np.linalg.norm(A[:m] - P[free], axis=2); L['err'] = (float(np.sqrt((e ** 2).mean())), float(np.percentile(e, 99)), float(e.max())); return np.concatenate([R, T[..., None]], 3), Y.transpose(1, 0, 2)

def ease(D, out, loop, pace=.045, sweeps=60):
    """Hanging bones over a whole clip. D: frames x bones x 3, where each points; out (a skirt's columns, as seen from the hips): bones x 3, its way out. A foot that passes under the hips turns a column's aim round in one
    frame; so each opens a frame early and closes a frame late for what comes through (the furthest out of the three), then no bone changes its pace by more than `pace` (radians a frame)."""
    n = len(D); i = np.arange(n); pv, nx = ((i - 1) % n, (i + 1) % n) if loop else (np.maximum(i - 1, 0), np.minimum(i + 1, n - 1)); three = np.stack([D[pv], D, D[nx]])
    if out is not None: k = np.einsum('sfbi,bi->sfb', three, out).argmax(0); D = np.take_along_axis(three, k[None, ..., None], 0)[0]; D = nrm(D[pv] + 2 * D + D[nx])
    for _ in range(sweeps):
        a = np.linalg.norm(D[nx] - 2 * D + D[pv], axis=2) / pace * (1. if loop else ((i > 0) & (i < n - 1))[:, None]); a = np.maximum.reduce([a, a[pv], a[nx]]); w = sm(a - .6)
        if w.max() < .02: break
        D = nrm(D + (.7 * w)[..., None] * ((D[pv] + D + D[nx]) / 3 - D))
    return D
