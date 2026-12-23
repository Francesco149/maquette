"""A full-size body's soft shapes and the cloth over them (geom.body builds the trunk they grow on).
  bust(BODY, ...)    two breasts with loops of their own round each, cut into the trunk's grid
  swell(BODY, ...)   a volume that pushes the skin out and flows into it: seat, hips, belly, a thigh, a calf
  mark(BODY, ...)    says that a place is soft: the rig gives it a bone that swings (a bust by itself; the others: RIG = dict(soft=dict(seat=.7)))
  drape(BODY, ...)   cloth that hangs on her instead of clinging: over the bust it spans the hollow and falls from the highest point
HER LEFT is given, the right side is its mirror."""
import math
import numpy as np
from . import geom
from .geom import A, Part, _hole, _consistent, other
API = ['bust', 'swell', 'mark', 'drape']
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))

def mark(p, name, root, tip, r):
    """name 'bust.L', 'seat.L', 'thigh.L' or 'belly': root = where the soft part hangs on her frame, tip = its furthest point, r = how far it reaches round the line between them."""
    p.soft = getattr(p, 'soft', {}); p.soft[name] = dict(root=[float(x) for x in root], tip=[float(x) for x in tip], r=float(r))
    if name[-2:] == '.L': p.soft[other(name)] = dict(root=[-float(root[0]), *map(float, root[1:])], tip=[-float(tip[0]), *map(float, tip[1:])], r=float(r))
    return p

def swell(p, at, r, soft=.12, name=None, root=None):
    """The skin becomes the outside of itself and of an egg (centre at, half sizes r = (x, y, z)), with a fillet `soft` wide (in r) between them. Off the middle it is done on both sides.
    name marks it as soft; root: where it hangs (by itself the egg's own centre, its tip straight out from the trunk's axis)."""
    at, r = A(at), A(r)
    for sg in (1, -1) if at[0] else (1,):
        c = at * [sg, 1, 1]; own = p.v[:, 0] * sg >= -1e-9 if at[0] else np.ones(len(p.v), bool); d = (p.v - c) / r; q = np.linalg.norm(d, axis=1) + 1e-9
        k = own & (q < 1 + 5 * soft); t = 1 + soft * np.log1p(np.exp(np.clip((q[k] - 1) / soft, -40, 40)))
        n = c + d[k] / q[k][:, None] * t[:, None] * r; mid = np.abs(p.v[k][:, 0]) < 1e-9; n[mid, 0] = 0; p.v[k] = n      # the middle line stays the middle line
    if name: ax = A([at[0], at[1], 0]) if abs(at[1]) > .3 * abs(at[0]) else A([at[0], 0, 0]); ax = ax / (np.linalg.norm(ax) + 1e-9); mark(p, name, at if root is None else root, at + ax * r * [1, 1, 0], float(max(r)) * 1.15)
    return p

def _depth(P2, V, F):
    from .expr import drop, tris                                          # the front-most surface under front-picture points; past her side: where her side is
    P2 = A(P2); T = tris(F)
    for _ in range(40):
        y = drop(P2, V, T)
        if not np.isnan(y).any(): break
        P2 = np.where(np.isnan(y)[:, None], P2 * [.98, 1], P2)
    return y

def bust(p, at, r, out, rows, cols=(0, 6), sag=.22, splay=.12, upper=.5, rho=(1., .87, .68, .47), name='bust.L'):
    """Two breasts on a body(): at = (x, z) the middle of HER LEFT one's base in the front picture, r = (rx, rz) the base's half sizes, out = how far it stands out.
    rows = (from, to): which of the torso rings it lies between, counted from the bottom; cols: which columns from the front middle: a block of the grid is taken out and filled with rings round the breast and a
    small grid on its tip. sag: how far it sinks (in rz), splay: how far it points outwards (in rx), upper: how gently its upper side falls in (0 a ball, 1 a long slope). Both share the middle line: the cleavage."""
    G = p.grid; n = len(G[0]); (i0, i1), (j0, j1) = rows, cols; nr, nc = i1 - i0, j1 - j0; V0, F0 = p.v.copy(), [list(f) for f in p.f]; V, UV, F = list(p.v), list(p.uv), None; gone = set(); new = []; tip = None
    Ft = [f for f in F0 if not any(i in p.arms for i in f)]; zs, xs = zip(*[(V0[r[j1]][2], V0[r[j1]][0]) for r in G[i0:i1 + 1]]); side = lambda z: .96 * float(np.interp(z, zs, xs))      # the block's outer edge at that height: the base stays inside it
    for sg in (1, -1):
        g = [[G[i][(sg * j) % n] for j in range(n)] for i in range(len(G))]; gone |= {frozenset((g[i][j], g[i][j + 1], g[i + 1][j + 1], g[i + 1][j])) for i in range(i0, i1) for j in range(j0, j1)}
        rim = _hole(None, g, i0, i1, j0, j1); k = len(rim); sq = lambda i, j: (2 * j / nc - 1, 2 * i / nr - 1); dsk = lambda a, b: (a * math.sqrt(1 - b * b / 2), b * math.sqrt(1 - a * a / 2))
        per = [(0, j) for j in range(nc)] + [(i, nc) for i in range(nr)] + [(nr, j) for j in range(nc, 0, -1)] + [(i, 0) for i in range(nr, 0, -1)]; D = A([dsk(*sq(*q)) for q in per]); uc = A(UV)[rim].mean(0)
        def put(d, uv):
            a, b = d; q = min(1., math.hypot(a, b)); e = .52 + upper * max(0., b) / max(q, 1e-6); h = max(0., 1 - q * q) ** e; z = at[1] + r[1] * b; x = max(at[0] + (min(r[0], side(z) - at[0]) if a > 0 else r[0]) * a, .0006); y = _depth(A([[x, z]]), V0, Ft)[0]
            x += splay * r[0] * h; z -= sag * r[1] * h ** 1.3; V.append(A([sg * x, y - out * h, z])); UV.append(uv); return len(V) - 1
        prev = rim
        for q in rho:
            cur = [put(d * q, uc + (A(UV[rim[j]]) - uc) * q * .92) for j, d in enumerate(D)]; new += [[prev[j], prev[(j + 1) % k], cur[(j + 1) % k], cur[j]] for j in range(k)]; prev = cur
        s0 = rho[-1]; at_ = {q: v for q, v in zip(per, prev)}; w = A([UV[v] for v in rim]); cu = lambda i, j: uc + (A(UV[g[i0][j0 + j]]) * (1 - i / nr) + A(UV[g[i1][j0 + j]]) * (i / nr) - uc) * s0 * .92
        for i in range(1, nr):
            for j in range(1, nc): at_[(i, j)] = put(A(dsk(*sq(i, j))) * s0, cu(i, j))
        new += [[at_[(i, j)], at_[(i, j + 1)], at_[(i + 1, j + 1)], at_[(i + 1, j)]] for i in range(nr) for j in range(nc)]
        if sg > 0: tip = min((V[v] for v in at_.values()), key=lambda q: q[1])
    p.f = [f for f in F0 if frozenset(f) not in gone] + new; used = sorted({i for f in p.f for i in f}); m = {a: i for i, a in enumerate(used)}; p.v, p.uv, p.f = A(V)[used], A(UV)[used], [[m[i] for i in f] for f in p.f]; _consistent(p)
    p.grid = [[m.get(i) for i in row] for row in G]; p.arms = {m[i] for i in p.arms if i in m}; k0 = getattr(p, 'kept', None) or {i: i for i in range(len(V0))}; p.ends = {k: [m[k0[i]] for i in r] for k, r in p.ends.items()}; p.kept = {i: i for i in range(len(p.v))}; y0 = float(_depth(A([at]), V0, Ft)[0])
    return mark(p, name, (at[0] * .92, y0 + .012, at[1] + .30 * r[1]), tip, max(r) * 1.12)

def _hull(P):
    P = sorted(set(map(tuple, np.round(P, 6)))); out = []
    for Q in (P, P[::-1]):
        h = []
        for q in Q:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0: h.pop()
            h.append(q)
        out += h[:-1]
    return A(out)

def drape(src, name, levels, edge=None, seg=32, lined=True, thick=.003, wind=0., mat='cloth', texel=1.0, skip=None, armhole=None):
    """Cloth round her trunk (and legs, for a skirt), top to bottom: levels = [(z, gap, hang), ...]. At each height it spans her outline there (the hollow between the breasts, between the legs, stays a hollow under it) with `gap` of air;
    hang (0..1): how much of the way it falls straight down from the ring above instead of coming back in to her: under a bust .6-.9 loose, .2 fitted, 0 a corset.
    edge: None a closed tube; else a function z -> (a0, a1), degrees round her from the front toward her left, where the cloth begins and ends at that height: (25, 335) a jacket worn open, (30, 415) a skirt wrapped over itself, its
    end coming back below the slit. wind: how much further out the end lies than the beginning (what laps over). lined: a second layer inside, for all cloth one can look into. skip(x, y, z): faces left out (a neckline).
    armhole = (y, z, ry, rz): an egg seen from her side; the cloth ends on it. A little smaller than the arm's root, and the sleeve begun a finger's width inside the trunk: both overlap, and nothing opens when she lifts the arm."""
    T = [f for f in src.f if not any(i in src.arms for i in f)]; V = src.v; R = []; cy = None; up = None
    for z, gap, hang in levels:
        P = []; z = z + 1e-7                                               # never exactly on a ring of hers
        for f in T:
            q = V[f]
            for a, b in zip(q, np.roll(q, -1, 0)):
                if (a[2] - z) * (b[2] - z) < 0: t = (z - a[2]) / (b[2] - a[2]); P.append(a[:2] + (b[:2] - a[:2]) * t)
        if len(P) < 3: raise ValueError(f'drape {name}: nothing of her at z {z}')
        H = _hull(A(P)); cy = (H[:, 1].min() + H[:, 1].max()) / 2 if cy is None else cy; a0, a1 = edge(z) if edge else (0., 360.); th = np.radians(np.linspace(a0, a1, seg + 1)); th = th if edge else th[:-1]; D = np.stack([np.sin(th), -np.cos(th)], 1); C = A([0, cy]); rad = np.full(len(th), 1e-3)
        for p, q in zip(H, np.roll(H, -1, 0)):                            # how far out the outline lies in each direction
            e = q - p; den = D[:, 0] * e[1] - D[:, 1] * e[0]; ok = np.abs(den) > 1e-12; den = np.where(ok, den, 1); w = p - C; t = (w[0] * e[1] - w[1] * e[0]) / den; s = (w[0] * D[:, 1] - w[1] * D[:, 0]) / den; rad = np.maximum(rad, np.where(ok & (s > -1e-6) & (s < 1 + 1e-6), t, 0))
        rad = rad + gap; full = lambda x: np.interp(np.degrees(x) % 360, up[0], up[1])
        if up is not None: rad = np.maximum(rad, rad + (full(th) - rad) * hang)
        g = np.degrees(th) % 360; o = np.argsort(g); up = (np.r_[g[o] - 360, g[o], g[o] + 360], np.tile(rad[o], 3)); rad = rad + wind * np.linspace(0, 1, len(th)); R.append(np.c_[C + D * rad[:, None], np.full(len(th), z)])
    R = A(R); m, n = R.shape[:2]; N = np.cross(np.roll(R, -1, 1) - np.roll(R, 1, 1) if not edge else np.gradient(R, axis=1), np.gradient(R, axis=0)); N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-12; out = R - A([0, cy, 0]); N = N * np.sign((N * out * [1, 1, 0]).sum(2, keepdims=True)); I = R - N * thick; X = np.vstack([R.reshape(-1, 3), I.reshape(-1, 3)]); F = []; k = m * n
    for i in range(m - 1):
        for j in range(n if not edge else n - 1): f = [i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j]; F += [] if skip and skip(*X[f].mean(0)) else [f]
    if armhole:                                                            # faces inside the egg go; the points left on the cut's edge move onto it
        c, e = A(armhole[:2]), A(armhole[2:]); q = lambda P: np.linalg.norm((P[..., 1:] - c) / e, axis=-1); far = np.abs(X[:, 0]) > .3 * np.abs(X[:, 0]).max(); hole = {tuple(f) for f in F if far[f].all() and q(X[f].mean(0)) < 1}; cut = {i for f in hole for i in f}; F = [f for f in F if tuple(f) not in hole]
        for i in cut & {i for f in F for i in f}: d = X[i, 1:] - c; d = c + d / max(q(X[i]), 1e-6) - X[i, 1:]; X[i, 1:] += d; X[i + k, 1:] += d
    ed = {(a, b) for f in F for a, b in zip(f, f[1:] + f[:1])}; rim = [(a, b) for a, b in ed if (b, a) not in ed]; nl = len(F) if lined else 0; F = ([[a + k, d + k, c + k, b + k] for a, b, c, d in F] if lined else []) + F + [[b, a, a + k, b + k] for a, b in sorted(rim)]      # the lining first: it shares the cloth's texture, and the cloth paints over it
    al = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=2).max(1))]; per = float(np.linalg.norm(np.diff(R, axis=1), axis=2).sum(1).max()); u = np.arange(n) / (n if not edge else n - 1) * per; uv = np.array([(u[j], al[i]) for i in range(m) for j in range(n)]); uv = np.vstack([uv, uv])
    p = Part(name, X, F, uv, mat, texel=texel); _consistent(p)
    p.lined = nl                                                           # its first faces are lining: the checks look at the cloth alone
    if not edge: p.wrap = (n, per)
    e = p.v - [0, cy, 0]; f = p.f[0]; nv = np.cross(p.v[f[1]] - p.v[f[0]], p.v[f[2]] - p.v[f[0]])      # the first face looks at her if there is a lining, away from her if not
    if (nv[:2] * e[f].mean(0)[:2]).sum() * (-1 if lined else 1) < 0: p.flip()
    p.sym = name if not edge else None; return p
