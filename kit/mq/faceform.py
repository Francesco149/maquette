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
    T = (T - [cx, 0, chin]) / [W, W, H]; c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW)); C = {z: cut(T, z + 1e-4) for z in Z}
    m = np.array([np.fmin(deep(C[z], .004), deep(C[z], -.004)) for z in Z]); k = np.isnan(m); m = np.interp(Z, Z[~k], m[~k]); mid = dict(zip(Z, m)); ny = m[Z < .97].min(); near = {z: q[(q[:, :, 1] < ny + 1.6).all(1)] for z, q in C.items()}      # not the neck, not the back of a head
    far = lambda z, g: -(near[z][:, :, 0] * g * c + near[z][:, :, 1] * s).min() if len(near[z]) else np.nan      # g: which way she turns
    turn = {g: np.array([far(z, g) for z in Z]) for g in (1, -1)}; axis = np.array([-mid[z] * s for z in Z]); at = lambda v, z: float(np.interp(z, Z, v))
    side = lambda f: [f(turn[1]), f(turn[-1])]; back = lambda z, x: float(np.nanmean([deep(C[z], x), deep(C[z], -x)]) - mid[z])
    def corner(v):                                                     # the sharpest turn of the far outline between chin and eye, over a stretch of .16 W either side
        k = Z <= .9; P = np.stack([v[k], Z[k] * H / W], 1); P = P[~np.isnan(P[:, 0])]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; f = lambda q: np.stack([np.interp(q, L, P[:, i]) for i in (0, 1)], 1)
        q = np.arange(.16, L[-1] - .16, .02); d = f(q) - f(q - .16), f(q + .16) - f(q); a = [np.arctan2(e[:, 0], e[:, 1]) for e in d]; return float(np.degrees(np.abs(a[1] - a[0])).max()) if len(q) else 0.
    return dict(ny=ny, mid=mid, turn=turn, room=min(side(lambda v: at(v - axis, .5))), bump=max(side(lambda v: max(at(v, z) for z in (.45, .5, .55, .6, .65, .7, .75)) - at(v, 1.))), corner=max(side(corner)),
                dent=max(side(lambda v: at(v, 1.45) - at(v, 1.))), brow={x: back(1.45, x) for x in (.4, .6, .8)}, cheek={x: back(.7, x) for x in (.4, .6, .8)}, low={x: back(.35, x) for x in (.2, .4, .6)}, flat={(z, x): back(z, x) - back(z, .25) for z in (.35, .5, .7, 1.3, 1.45) for x in (.6, .8)})
