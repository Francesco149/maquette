"""How a bare face is shaped between the front and the side, in numbers: what no picture of the reference shows and what goes wrong first. numpy only, on triangles, so that Face (geom.py) can
ask while it is being built and the check (inspect_mesh.py) asks the finished model the same.
Lengths in half face widths W, heights 0 = chin, 1 = eye line; `turn` is the far side of the face seen from 40 degrees, the outline every three-quarter picture shows."""
import math
import numpy as np
YAW = 40
Z = np.round(np.arange(.1, 1.61, .05), 2)

def cut(T, z):
    """The segments (n, 2, 2: x and y) in which the plane at height z cuts the triangles."""
    d = T[:, :, 2] - z; s = d > 0; k = s.any(1) & ~s.all(1); T, d, s = T[k], d[k], s[k]
    if not len(T): return np.zeros((0, 2, 2))
    i = np.where(s.sum(1) == 1, s.argmax(1), (~s).argmax(1)); a = np.arange(len(T)); out = []
    for o in (1, 2): j = (i + o) % 3; t = d[a, i] / (d[a, i] - d[a, j]); out.append(T[a, i, :2] + t[:, None] * (T[a, j, :2] - T[a, i, :2]))
    return np.stack(out, 1)
def deep(S, x):
    """The front-most y of a cut at x (nan: nothing there)."""
    a, b = S[:, 0], S[:, 1]; k = (np.minimum(a[:, 0], b[:, 0]) <= x) & (np.maximum(a[:, 0], b[:, 0]) >= x); a, b = a[k], b[k]
    if not len(a): return np.nan
    t = (x - a[:, 0]) / np.where(np.abs(b[:, 0] - a[:, 0]) < 1e-12, 1, b[:, 0] - a[:, 0]); return float((a[:, 1] + np.clip(t, 0, 1) * (b[:, 1] - a[:, 1])).min())

def shape(T, W, chin, H, cx=None):
    """T: triangles (n, 3, 3) of skin, lips and mouth. Everything is measured from the face's own middle, wherever the head stands."""
    T = T[(T[:, :, 2].min(1) < chin + 1.9 * H) & (T[:, :, 2].max(1) > chin - .02 * H)]; cx = (T[:, :, 0].min() + T[:, :, 0].max()) / 2 if cx is None else cx
    T = (T - [cx, 0, chin]) / [W, W, H]; c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW)); C = {z: cut(T, z + 1e-4) for z in Z.tolist()}
    m = np.array([np.fmin(deep(C[z], .004), deep(C[z], -.004)) for z in Z.tolist()]); k = np.isnan(m); m = np.interp(Z, Z[~k], m[~k]); mid = dict(zip(Z.tolist(), m.tolist())); ny = m[Z < .97].min(); near = {z: q[(q[:, :, 1] < ny + 1.6).all(1)] for z, q in C.items()}      # not the neck, not the back of a head
    far = lambda z, g: -(near[z][:, :, 0] * g * c + near[z][:, :, 1] * s).min() if len(near[z]) else np.nan      # g: which way she turns
    turn = {g: np.array([far(z, g) for z in Z.tolist()]) for g in (1, -1)}; axis = np.array([-mid[z] * s for z in Z.tolist()]); at = lambda v, z: float(np.interp(z, Z, v))
    side = lambda f: [f(turn[1]), f(turn[-1])]; back = lambda z, x: (lambda q: float(np.mean(q) - mid[z]) if q else np.nan)([v for v in (deep(C[z], x), deep(C[z], -x)) if v == v])
    def corner(v):                                                     # the sharpest turn of the far outline between chin and eye, over a stretch of .16 W either side
        k = Z <= .9; P = np.stack([v[k], Z[k] * H / W], 1); P = P[~np.isnan(P[:, 0])]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; f = lambda q: np.stack([np.interp(q, L, P[:, i]) for i in (0, 1)], 1)
        q = np.arange(.16, L[-1] - .16, .02); d = f(q) - f(q - .16), f(q + .16) - f(q); a = [np.arctan2(e[:, 0], e[:, 1]) for e in d]; return float(np.degrees(np.abs(a[1] - a[0])).max()) if len(q) else 0.
    # room: from the middle line to the far outline at the mouth; bump: the far cheek standing out again below the eye; corner: of the far jaw; brow, mouth: how fast the face turns back at the forehead and beside the mouth
    return dict(mid=mid, turn=turn, room=min(side(lambda v: at(v - axis, .5))), bump=max(side(lambda v: max(at(v, z) for z in (.45, .5, .55, .6, .65, .7, .75)) - at(v, 1.))), corner=max(side(corner)),
                brow={x: back(1.45, x) for x in (.2, .4, .6, .8, .9)}, mouth=back(.5, .6) - back(.5, .25),
                line=[[(cx * c - v * W), (cx * c + mid[z] * s * W), chin + z * H] for z, v in zip(Z.tolist(), turn[1].tolist())])

def seen(T, az, el, at, w, res=260):
    """Which triangle each pixel of a small picture shows (-1: none): straight on from (az, el), w wide round `at`."""
    a, e = math.radians(az), math.radians(el); Q = T - np.asarray(at); X = (Q @ [math.cos(a), math.sin(a), 0] / w + .5) * res; Y = (.5 - Q @ [-math.sin(a) * math.sin(e), math.cos(a) * math.sin(e), math.cos(e)] / w) * res; D = Q @ [math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]
    ids = np.full((res, res), -1); top = np.full((res, res), -1e9); x0, y0, x1, y1 = (np.clip(v, 0, res - 1).astype(int) for v in (X.min(1), Y.min(1), X.max(1) + 1, Y.max(1) + 1)); A = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
    for i in np.where((X.max(1) > 0) & (X.min(1) < res) & (Y.max(1) > 0) & (Y.min(1) < res) & (np.abs(A) > 1e-9))[0]:
        x, y = np.meshgrid(np.arange(x0[i], x1[i] + 1) + .5, np.arange(y0[i], y1[i] + 1) + .5); b = ((x - X[i, 0]) * (Y[i, 2] - Y[i, 0]) - (y - Y[i, 0]) * (X[i, 2] - X[i, 0])) / A[i]; c = ((X[i, 1] - X[i, 0]) * (y - Y[i, 0]) - (Y[i, 1] - Y[i, 0]) * (x - X[i, 0])) / A[i]
        d = D[i, 0] + b * (D[i, 1] - D[i, 0]) + c * (D[i, 2] - D[i, 0]); s = np.s_[y0[i]:y1[i] + 1, x0[i]:x1[i] + 1]; k = (b >= 0) & (c >= 0) & (b + c <= 1) & (d > top[s]); top[s][k] = d[k]; ids[s][k] = i
    return ids

def wall(V, F, eye):
    """The faces of a shell that go back into the eye's socket: from its open edge there inwards, as long as they stand edge-on to the front. eye: the eye plate's points."""
    N = np.array([np.cross(V[q[1]] - V[q[0]], V[q[-1]] - V[q[0]]) for q in F]); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-15; ed = {}
    for i, q in enumerate(F):
        for a, b in zip(q, [*q[1:], q[0]]): ed.setdefault((min(a, b), max(a, b)), []).append(i)
    lo, hi = eye.min(0) - .15 * np.ptp(eye, 0), eye.max(0) + .15 * np.ptp(eye, 0); ok = lambda i: abs(N[i, 1]) < .6 and all(lo[k] < V[F[i]][:, k].mean() < hi[k] for k in (0, 2)); todo = [i for e in ed.values() if len(e) == 1 for i in e if ok(i)]; got = set(todo)
    while todo:
        i = todo.pop(); q = F[i]
        for a, b in zip(q, [*q[1:], q[0]]):
            for j in ed[(min(a, b), max(a, b))]:
                if j not in got and ok(j): got.add(j); todo.append(j)
    return got

def eyes(T, kind, eye):
    """The far eye at 40 degrees, the worse side. T: all triangles of the face, kind: 0 skin and lines, 1 white, 2 iris, 3 skin in the socket, 4 socket in another colour; eye {1: her left, -1: her right}: (middle, width).
    iris: how much of its iris shows beside the near one's; skin: the share of skin where one looks into it."""
    iris, skin = [], []
    for g in (1, -1): far, near = (np.bincount(np.where((i := seen(T, YAW * g, 0, eye[e][0], eye[e][1] * 1.25)) < 0, 0, kind[i]).ravel(), minlength=5) for e in (-g, g)); iris.append(far[2] / max(near[2], 1)); skin.append(far[3] / max(far[1:].sum(), 1))
    return dict(iris=float(min(iris)), skin=float(max(skin)))
