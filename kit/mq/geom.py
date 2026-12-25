"""maquette geometry: every function returns a Part made of quads whose loops already run where a rig needs them.
World frame (the same as the reference pictures): height 1, feet at z=0, the character faces -Y, +X is HER LEFT
(the right side of the front picture). Smaller y = nearer the viewer in the front view.
"""
import math
import numpy as np

A = lambda v: np.asarray(v, float)
PARTS = {}
SCALE = {'face': 1.}                                                    # how small her face is beside a chibi's (Face sets it): the hair's breadths by which lashes, irises and ink lie over each other follow it

class Part:
    """v: verts (n,3); f: faces (lists, quads); uv: per vertex (n,2) in world-size units; mat: texture group."""
    def __init__(s, name, v, f, uv, mat='body', sym=None, texel=1.0, kind='solid', add=True):
        s.name, s.v, s.f, s.uv, s.mat, s.texel, s.kind = name, A(v).reshape(-1, 3), [list(map(int, q)) for q in f], A(uv).reshape(-1, 2), mat, texel, kind
        s.sym = sym; s.joints = {}; s.grid = None
        used = sorted({i for q in s.f for i in q})
        if len(used) < len(s.v) and len(s.uv) == len(s.v):             # nothing loose is ever kept
            m = {a: i for i, a in enumerate(used)}; s.v, s.uv, s.f, s.kept = s.v[used], s.uv[used], [[m[i] for i in q] for q in s.f], m
        if add: PARTS[name] = s
    def move(s, d): s.v = s.v + A(d); return s
    def bend(s, fn): s.v = A([fn(*p) for p in s.v]); return s          # any free-form edit: fn(x,y,z) -> (x,y,z)
    def nudge(s, at, d, r):                                            # soft proportional grab, like Blender's O key
        w = np.clip(1 - np.linalg.norm(s.v - A(at), axis=1) / r, 0, 1); w = w * w * (3 - 2 * w)
        s.v = s.v + w[:, None] * A(d); return s
    def flip(s): s.f = [q[::-1] for q in s.f]; return s
    def mirror(s, name=None):                                          # the other side; shares the texture space
        m = Part(name or other(s.name), s.v * [-1, 1, 1], [q[::-1] for q in s.f], s.uv, s.mat, texel=s.texel, kind=s.kind)
        m.sym = s.name; m.joints = {other(k): (A(c) * [-1, 1, 1], r) for k, (c, r) in s.joints.items()}
        for k in ('wrap', 'shell', 'hinges', 'cut'):                   # a tube's seam, a sleeve's lining, a hand's knuckles and texture seams: the same on both sides
            if hasattr(s, k): setattr(m, k, getattr(s, k))
        return m

def other(n):
    return n[:-2] + {'.L': '.R', '.R': '.L'}[n[-2:]] if n[-2:] in ('.L', '.R') else n + '.R'

def curve(pts, n):
    """Catmull-Rom through pts (any dimension), n samples at even arc length."""
    P = A(pts); P = P[:, None] if P.ndim == 1 else P
    if len(P) == 2: return P[0] + (P[1] - P[0]) * np.linspace(0, 1, n)[:, None]
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); d = []
    for i in range(1, len(Q) - 2):
        t = np.linspace(0, 1, 24, endpoint=i == len(Q) - 3)[:, None]; a, b, c, e = Q[i - 1:i + 3]
        d.append(.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3))
    D = np.vstack(d); k = min(3, D.shape[1]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D[:, :k], axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, D[:, j]) for j in range(D.shape[1])], 1)

def table(pairs):
    p = sorted(pairs); x, y = A([a for a, _ in p]), A([b for _, b in p])
    def f(t):                                                          # monotone cubic: no overshoot between traced points
        t = np.clip(t, x[0], x[-1]); i = np.clip(np.searchsorted(x, t, side='right') - 1, 0, len(x) - 2)
        h = np.diff(x); d = np.diff(y) / h; m = np.r_[d[0], np.where(d[1:] * d[:-1] > 0, 2 * d[1:] * d[:-1] / np.where(d[1:] + d[:-1] == 0, 1, d[1:] + d[:-1]), 0), d[-1]]
        u = (t - x[i]) / h[i]
        return (2*u**3-3*u**2+1)*y[i] + (u**3-2*u**2+u)*h[i]*m[i] + (-2*u**3+3*u**2)*y[i+1] + (u**3-u**2)*h[i]*m[i+1]
    return f

def ring(c, rx, front, back, seg, axis=None, sq=2.0, up=(0, -1, 0)):
    """One cross-section: rx sideways, front towards the viewer, back away. sq 2 = ellipse, 3-4 = boxier.
    Vertex 0 = front middle, then towards +X. axis = the direction the tube runs (None: straight up)."""
    t = A(axis if axis is not None else (0, 0, 1)); t = t / np.linalg.norm(t)
    F = A(up) - t * np.dot(A(up), t); F = F / np.linalg.norm(F); S = np.cross(F, t)
    S = S if S[0] >= 0 or abs(S[0]) < 1e-6 else -S
    a = np.arange(seg) * 2 * math.pi / seg; co, si = np.cos(a), np.sin(a)
    e = 2 / sq; cx, sx = np.sign(co) * abs(co) ** e, np.sign(si) * abs(si) ** e
    return A(c) + F * (np.where(co > 0, front, back) * cx)[:, None] + S * (rx * sx)[:, None]

def _loft(rings, cap0, cap1):
    n = len(rings[0]); V = np.vstack(rings); F = []
    for i in range(len(rings) - 1):
        for j in range(n): k = (j + 1) % n; F.append([i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j])
    def cap(o, rev):                                                   # a grid cap: quads, no fan
        q = [[o + j, o + j + 1, o + n - j - 2, o + n - j - 1] for j in range(0, n // 2 - 1)]
        return [x[::-1] for x in q] if rev else q
    if cap0: F += cap(0, True)
    if cap1: F += cap(len(V) - n, False)
    return V, F

def _orient(v, f, seeds=None):
    """Outward normals for a closed-ish shell: the signed volume about its own centre decides."""
    c = v.mean(0); vol = 0
    for q in f:
        p = v[q] - c
        for i in range(1, len(q) - 1): vol += np.dot(p[0], np.cross(p[i], p[i + 1]))
    return f if vol >= 0 else [q[::-1] for q in f]

def tube(name, rings, seg=12, caps=(False, False), mat='body', texel=1.0, sq=2.0, up=(0, -1, 0), axis=None):
    """rings = [(x, y, z, rx, front, back), ...] along a limb, torso, sleeve, skirt, shoe. Rings lie across the path;
    axis=(0,0,1) keeps them level (torsos, skirts). Put three close rings at every elbow, knee, wrist and ankle."""
    R = A([list(r) + [r[-1]] * (6 - len(r)) for r in rings]); C = R[:, :3]
    T = np.gradient(C, axis=0) if len(C) > 2 else np.repeat((C[-1:] - C[:1]), len(C), 0)
    rr = [ring(C[i], *R[i, 3:6], seg, axis if axis is not None else T[i], sq, up) for i in range(len(R))]
    V, F = _loft(rr, *caps)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    per = np.mean([np.linalg.norm(np.roll(r, -1, 0) - r, axis=1).sum() for r in rr])
    uv = np.array([[(j / seg) * per, L[i]] for i in range(len(rr)) for j in range(seg)])
    p = Part(name, V, _orient(V, F), uv, mat, texel=texel); p.wrap = (seg, per); p.rings = rr
    return p

def _hole(F, idx, i0, i1, j0, j1):
    """The rim of a rectangular block of grid cells, in order (idx[i][j] = vertex)."""
    return [idx[i0][j] for j in range(j0, j1)] + [idx[i][j1] for i in range(i0, i1)] + [idx[i1][j] for j in range(j1, j0, -1)] + [idx[i][j0] for i in range(i1, i0, -1)]

def body(name, torso, arm, leg, mat='body', seg=20, shoulder=(1, 4), texel=1.0, joints=None, sq=2.2, heads=2.7):
    """One connected body: torso rings bottom to top [(z, y, rx, front, back), ...], HER LEFT arm and leg as
    [(x, y, z, rx, front, back), ...] from the trunk outwards; mirrored. The arm leaves the torso grid between torso
    rings shoulder[0] and shoulder[1] counted from the top (a 4-cell-wide hole), the legs split at the crotch:
    no seam or cut anywhere a joint bends. arm=None: the kit's own arm through the marked joints, for a figure of so many heads (limbs.py); hand('hand.L', BODY) then grows out of it
    (two torso rows open, as in shoulder=(4, 6), make the arm twelve-sided like the hand). leg=None: the kit's own leg too; leg=dict(front=[(z, inner x, outer x), ...]): as wide as the front view shows it, and the side the kit's. joints = {'elbow.L': (x,y,z,radius), ...} marks what the deform gate bends."""
    if leg is None or isinstance(leg, dict): leg = limbs.leg(*(joints[k + '.L'] for k in ('hip', 'knee', 'ankle')), **{'heads': heads, 'top': torso[0], **(leg or {})})
    if arm is None: kn = (joints.get('knee.L') or leg[len(leg) // 2])[2]; t = min(leg, key=lambda r: abs(r[2] - (leg[0][2] + kn) / 2)); arm = limbs.arm(*(joints[k + '.L'] for k in ('shoulder', 'elbow', 'wrist')), heads, thigh=(2 * t[3] + t[4] + t[-1]) / 4)      # what a sleeve hides follows from the thigh
    n = seg; assert n % 4 == 0; hf = n // 2; m = len(torso)
    V = [ring((0, y, z), rx, f, b, n, None, sq) for z, y, rx, f, b in torso]; V = list(np.vstack(V)); UV = []
    per = 2 * math.pi * np.mean([t[2] for t in torso])
    for z, *_ in torso: UV += [((j if j <= hf else n - j) / n * per, z) for j in range(n)]
    idx = [[i * n + j % n for j in range(n)] for i in range(m)]; F = []
    a1, a0 = m - 1 - shoulder[0], m - 1 - shoulder[1]; q = n // 4; jl = range(q - 2, q + 2); jr = range(3 * q - 2, 3 * q + 2)
    for i in range(m - 1):
        for j in range(n):
            if a0 <= i < a1 and (j in jl or j in jr): continue
            F.append([idx[i][j], idx[i][(j + 1) % n], idx[i + 1][(j + 1) % n], idx[i + 1][j]])
    def limb(rim, path, side, uo):
        P = A([list(p) + [p[-1]] * (6 - len(p)) for p in path]) * [side, 1, 1, 1, 1, 1]; C = P[:, :3]; k = len(rim)
        base = np.array([V[r] for r in rim]); T = np.gradient(np.vstack([base.mean(0), C]), axis=0)[1:]
        turn = lambda q, t: np.cross(q - q.mean(0), np.roll(q, -1, 0) - q.mean(0)).sum(0) @ t
        prev = rim; L = 0; pc = base.mean(0); R = []
        for i in range(len(C)):                                        # each ring starts where the rim does: no twist
            r = ring(C[i], *P[i, 3:6], k, T[i], 2.0)
            if turn(r, T[i]) < 0: r = r[-np.arange(k) % k]             # every ring runs round the limb the same way: where a path rises before it falls (a slim figure's shoulder) one ran backwards and the arm came out inside out
            if i == 0:
                pb = base - base.mean(0); best = None
                for o in range(k):
                    for d in (1,) if turn(base, T[0]) > 0 else (-1,):
                        rr = r[(o + d * np.arange(k)) % k]; e = ((rr - rr.mean(0) - pb) ** 2).sum()
                        if best is None or e < best[0]: best = (e, o, d)
            r = r[(best[1] + best[2] * np.arange(k)) % k]; R.append(r); L += np.linalg.norm(C[i] - pc); pc = C[i]
            o = len(V); V.extend(r); pr = 2 * math.pi * P[:, 3].mean()
            UV.extend([(uo + (min(j, k - j)) / k * pr * 2, 2 + L) for j in range(k)]); cur = list(range(o, o + k))
            for j in range(k): F.append([prev[j], prev[(j + 1) % k], cur[(j + 1) % k], cur[j]])
            prev = cur
        return range(len(V) - k * len(C), len(V)), prev
    rl = _hole(F, idx, a0, a1, q - 2, q + 2); rr_ = [(_i // n) * n + (n - _i % n) % n for _i in rl]
    ends = {}
    aL, ends['arm.L'] = limb(rl, arm, 1, 0); aR, ends['arm.R'] = limb(rr_, arm, -1, 0)
    k = 3; cz = torso[0][0]; f0, b0 = V[idx[0][0]], V[idx[0][hf]]       # the crotch strip, front to back
    cr = []
    for i in range(1, k + 1):
        t = i / (k + 1); p = f0 * (1 - t) + b0 * t; p = p - A([0, 0, math.sin(math.pi * t) * .35 * torso[0][2]]); cr.append(len(V)); V.append(p); UV.append((per * .5 * t, cz - .02))
    ends['crotch'] = cr; ll = idx[0][0:hf + 1] + cr[::-1]; lr = [0] + [n - j for j in range(1, hf)] + [hf] + cr[::-1]
    _, ends['leg.L'] = limb(ll, leg, 1, 1.2); _, ends['leg.R'] = limb(lr, leg, -1, 1.2)
    V = A(V); s = Part(name, V, F, UV, mat, texel=texel); _consistent(s); s.sym = name; s.ends = ends; s.heads = heads
    m_ = getattr(s, 'kept', None) or {i: i for i in range(len(V))}; s.grid = [[m_.get(i) for i in r] for r in idx]; s.arms = {m_[i] for i in (*aL, *aR)}      # what flesh.py builds on: the trunk's grid, and which points are arms
    for jn, v in (joints or {}).items():
        s.joints[jn] = (A(v[:3]), v[3])
        if jn[-2:] == '.L': s.joints[other(jn)] = (A(v[:3]) * [-1, 1, 1], v[3])
    return s

def close(s, *ends):
    """A limb's open end closed with a grid of quads: close(BODY, 'leg.L', 'leg.R') after rings that turn into a bare foot (body(leg=dict(foot=[...])))."""
    m = getattr(s, 'kept', None) or {}
    for e in ends:
        r = [m.get(i, i) for i in s.ends[e]]; n = len(r); assert n % 2 == 0, f'{e}: a ring of {n} does not close in quads'; s.f += [[r[j], r[j + 1], r[n - j - 2], r[n - j - 1]] for j in range(n // 2 - 1)]
    _consistent(s); return s

def _consistent(s):
    """Make the winding agree across shared edges, then face outwards."""
    em = {}
    for i, q in enumerate(s.f):
        for a, b in zip(q, q[1:] + q[:1]): em.setdefault((min(a, b), max(a, b)), []).append(i)
    seen = [False] * len(s.f)
    for r in range(len(s.f)):
        if seen[r]: continue
        seen[r] = True; st = [r]; comp = [r]
        while st:
            i = st.pop(); q = s.f[i]
            for a, b in zip(q, q[1:] + q[:1]):
                for j in em[(min(a, b), max(a, b))]:
                    if seen[j]: continue
                    w = s.f[j]
                    if any(x == a and y == b for x, y in zip(w, w[1:] + w[:1])): s.f[j] = w[::-1]
                    seen[j] = True; st.append(j); comp.append(j)
        o = _orient(s.v, [s.f[i] for i in comp])
        for i, q in zip(comp, o): s.f[i] = q

# ---------------------------------------------------------------- the face
# Depth in half face widths W, height in units where 0 = chin, 1 = eye centre. Averages over four professional models
# (CRAFT.md "The face in numbers"); trace your reference's own profile and outline over them.
PROFILE = {'chibi': [(0, .25), (.1, .18), (.2, .13), (.3, .09), (.4, .05), (.5, .035), (.6, .07), (.7, .115), (.8, .14), (.95, .155), (1.1, .135), (1.25, .10), (1.5, .055), (1.8, .035), (2.0, .05), (2.3, .12), (2.7, .30)],
           'full':  [(0, .36), (.1, .29), (.2, .22), (.3, .165), (.4, .12), (.5, .085), (.6, .12), (.7, .165), (.8, .19), (.95, .18), (1.1, .14), (1.25, .115), (1.5, .15), (1.8, .28), (2.0, .46), (2.3, .8)]}
PROFILE = {k: [(z, y * 1.15) for z, y in v] for k, v in PROFILE.items()}     # measured with the ears in the width
OUTLINE = {'chibi': [(0, .12), (.1, .36), (.2, .54), (.3, .65), (.4, .73), (.5, .79), (.6, .84), (.8, .91), (1.0, .96), (1.2, .99), (1.5, 1.0), (1.8, .98), (2.1, .95), (2.7, .8)],
           'full':  [(0, .12), (.1, .34), (.2, .50), (.3, .60), (.4, .69), (.5, .77), (.6, .83), (.8, .91), (1.0, .96), (1.2, 1.0), (1.5, 1.0), (1.8, .92), (2.1, .75), (2.3, .5)]}
CROSS = table([(-.1, .01), (0, 0), (.1, .01), (.25, .042), (.4, .085), (.55, .135), (.7, .20), (.82, .275), (.92, .37), (1, .52)])
# The face beside its middle line: depth behind the nose tip at 0, .2, .4 ... 1 half widths from the middle, for heights from under the chin to the hairline. The same four models and one more, cut
# in slices: from the cheekbone to the mouth the cheek is nearly one upright plane, and neither the nose nor the dip at the eyes reaches it. That is what a face at three quarters lives on
CHEEK = {'chibi': [(0, .27, .33, .41, .51, .62, .75), (.1, .22, .285, .365, .46, .57, .70), (.2, .175, .235, .31, .405, .52, .65), (.3, .14, .19, .26, .355, .47, .60), (.45, .105, .15, .22, .31, .43, .57), (.6, .09, .135, .20, .29, .415, .555),
                   (.8, .095, .135, .20, .285, .405, .545), (1., .115, .15, .205, .285, .40, .53), (1.2, .11, .14, .19, .265, .37, .49), (1.4, .085, .115, .165, .235, .33, .45), (1.6, .055, .085, .13, .195, .285, .41), (1.8, .045, .075, .12, .185, .285, .41), (2.1, .06, .09, .14, .21, .32, .45), (2.7, .30, .33, .38, .45, .56, .70)]}
CHEEK['full'] = [(0, .38, *[v + .10 for v in CHEEK['chibi'][0][2:]])] + [(z, *[v + d for v in r]) for (z, *r), d in zip(CHEEK['chibi'][1:], (.09, .075, .06, .04, .035, .035, .035, .035, .06, .14, .28, .58, .8))]

class Face:
    """The face mask: chin to hairline, ear to ear, open behind (hair and neck hide it). All quads, loops round the eyes.
      W half width at the eye line without ears, chin / eye: their heights z, nose_y: the nose tip's y (side picture)
      eye: HER LEFT eye opening as front-picture points [(x, z), ...] going round it, a star shape seen from its middle
      profile [(z, y)], outline [(z, x)]: traced world coordinates replacing the preset where the reference shows them. The profile shapes the middle only: nose, bridge and mouth fade out beside it,
        the cheeks are planes of their own (CHEEK) that hold at three quarters whatever the side picture draws
      nose: how far the small nose bump stands out, in W; muzzle: how far to the side it (or an animal's muzzle) reaches, in W; hair: z of the hairline edge (hidden under the hair)
      cheek: fuller (+) or hollower (-) cheeks, in W: one number or [(z, number), ...], up to .06; tuck: how far the shell slips in under the hair behind the temples, in W
      depth: how fast the face turns to the side, 1 as measured on good models, .85 to 1.15"""
    def __init__(s, W, chin, eye_z, nose_y, eye, kind='chibi', profile=None, outline=None, nose=.05, nose_z=None, hair=None, depth=1.0, cols=13, socket=.10, name='face', mat='face', texel=2.0, cheek=0., muzzle=.13, tuck=.05):
        s.W, s.chin, s.H, s.ny = W, chin, eye_z - chin, nose_y; SCALE['face'] = min(1., W / .115)
        s.prof = table([((z - chin) / s.H, (y - nose_y) / W) for z, y in profile] if profile else [(z, y) for z, y in zip(np.interp([z for z, _ in PROFILE[kind]], [0, .5, .95, 9], [0, (nose_z - chin) / s.H if nose_z else .5, .95, 9]), [y for _, y in PROFILE[kind]])])      # the average profile, its nose at hers
        s.out = table([((z - chin) / s.H, x / W) for z, x in outline] if outline else OUTLINE[kind])
        s.nose = nose; s.nz = (nose_z - chin) / s.H if nose_z else .56; s.top = ((hair - chin) / s.H) if hair else 2.3; s.muzzle = muzzle; s.tuck = tuck
        s.depth = min(max(depth, .85), 1.15)
        if s.depth != depth: print(f'NOTE Face: depth {depth} held at {s.depth}: a face that turns away faster loses its far eye and cheek at three quarters. Where the side picture draws the eye further back, let the plate and the lash go there')
        ck = np.broadcast_to(cheek, ()) if np.isscalar(cheek) else None; s.full = (lambda h: float(np.clip(ck, -.06, .06)) + 0 * h) if ck is not None else (lambda f: lambda h: np.clip(f(h), -.06, .06))(table([((z - chin) / s.H, v) for z, v in cheek]))
        s.rails = [table([(r[0], r[1 + j]) for r in CHEEK[kind]]) for j in range(6)]
        h = np.linspace(1.3, min(1.9, s.top), 9); k = np.linspace(.12, .4, 9); up, lo = (float(np.median(s.prof(q) - s.rails[0](q))) for q in (h, k)); s.off = np.clip([lo, up], -.06, .08)      # a head set further back behind a long nose, or a chin that recedes: the cheeks follow, so far
        if max(up, lo) > .13: print(f'NOTE Face: the profile lies {max(up, lo):.2f} W deeper than on good models ({"forehead" if up > lo else "chin"}); the cheeks follow by {max(s.off):.2f}: at three quarters they would fall away')
        q = np.linspace(0, .62, 60); J = np.r_[np.c_[np.linspace(0, s.out(0.), 8)[:-1], np.zeros(7)], np.c_[s.out(q), q]]      # the jaw line from the chin's middle up to below the ear, by its length, the corners at the chin rounded
        for _ in range(3):
            J = curve(J, 60); K_ = np.vstack([J[1] * [-1, 1], J, 2 * J[-1:] - J[-2:-1]])
            for _ in range(4): K_[1:-1] = (K_[:-2] + 2 * K_[1:-1] + K_[2:]) / 4; K_[0] = K_[2] * [-1, 1]; K_[-1] = 2 * K_[-2] - K_[-3]
            J = K_[1:-1] - [0, K_[1, 1]]
        s.jaw = [table(list(zip(np.linspace(0, 1, 60), J[:, i]))) for i in (0, 1)]
        s.eye = A(eye); s._build(cols, socket, name, mat, texel)
    turn = 1.                                                          # less while a strip is laid: without all of the last turn into the side a lash's wing stands off and shows past the far cheek, as it is drawn
    def y(s, x, z):
        """The skin's depth under a front-picture point (world units): put brows, lashes and the mouth on it."""
        x, z = np.broadcast_arrays(A(x), A(z)); h = (z - s.chin) / s.H; a = abs(x) / s.W; o = np.maximum(s.out(h), .05); a = np.minimum(a, o); k = np.clip((h - .3) / .9, 0, 1); off = s.off[0] + (s.off[1] - s.off[0]) * k * k * (3 - 2 * k)
        R = np.stack(np.broadcast_arrays(*[f(h) for f in s.rails])); R = np.concatenate([R[1:2], R, 2 * R[-1:] - R[-2:-1]]); u = np.broadcast_to(a / .2, R.shape[1:]); i = np.clip(u.astype(int), 0, 4); t = u - i; p, q, r, e = (np.take_along_axis(R, (i + j)[None], 0)[0] for j in range(4))
        c = .5 * (2 * q + (r - p) * t + (2 * p - 5 * q + 4 * r - e) * t ** 2 + (3 * q - p - 3 * r + e) * t ** 3); m = s.rails[0](h)      # the cheek planes, and their own middle
        k = np.clip((h - 1.5) / .4, 0, 1); off = off + np.maximum(s.prof(h) - m - off, 0) * k * k * (3 - 2 * k)      # the crown falls back as a whole
        k = np.clip(1 - h / .25, 0, 1); off = off + np.clip(s.prof(h) - m - off, -.12, .12) * k * k * (3 - 2 * k)      # and the chin stands where hers does, without a nub in its middle
        d = s.prof(h) - m - off; band = np.exp(-((h - s.nz) / .17) ** 2); w = s.muzzle * band + .32 * (1 - band)      # what the profile has beyond them: the nose narrow, brow and chin broad
        g = np.clip((a / o - .72) / .28, 0, 1); edge = .20 * (1 - np.sqrt(np.maximum(1 - g * g, 0))) * np.clip(h / .35, 0, 1)                                # round into the side
        b = s.nose * np.exp(-(a / .075) ** 2 - ((h - s.nz) / .10) ** 2)
        return s.ny + s.W * (m + off + (c - m) * s.depth + d * np.exp(-(a / w) ** 2) + edge * s.depth * s.turn - b - s.full(h) * np.clip(a / .4, 0, 1) ** 2)
    def reform(s, rows):
        """Deeper (+) or nearer (-), in W: rows [(height 0 chin 1 eye line, change at 0, .2, .45, .7 and 1 half widths from the middle), ...], as ./mq.sh head prints them. From here on y() has it in it; eyes, lashes,
        brows, mouth and hair that stand already go along, the back of the head stays. Nothing moves in the front picture."""
        R = A(rows); f = [table(list(zip(R[:, 0], c))) for c in R[:, 1:].T]; N = A([0, .2, .45, .7, 1.]); y0 = s.y; cx = float(s.part.v[:, 0].min() + s.part.v[:, 0].max()) / 2
        def d(x, z):
            x, z = np.broadcast_arrays(A(x), A(z)); a = np.clip(abs(x - cx) / s.W, 0, 1); h = np.clip((z - s.chin) / s.H, R[0, 0], R[-1, 0]); D = np.stack([g(h) for g in f]); i = np.clip(np.searchsorted(N, a, 'right') - 1, 0, 3); t = (a - N[i]) / (N[i + 1] - N[i]); t = t * t * (3 - 2 * t) * .5 + t * .5
            return s.W * (np.take_along_axis(D, i[None], 0)[0] * (1 - t) + np.take_along_axis(D, i[None] + 1, 0)[0] * t)
        s.y = lambda x, z: y0(x, z) + d(x, z); up = lambda V: A(V) + np.stack([0 * V[:, 0], d(V[:, 0], V[:, 2]) * np.clip((1.25 - (V[:, 1] - s.ny) / s.W) / .5, 0, 1) * np.clip((2.1 - (V[:, 2] - s.chin) / s.H) / .6, 0, 1) * np.clip(((V[:, 2] - s.chin) / s.H + .5) / .4, 0, 1), 0 * V[:, 0]], 1)
        for p in PARTS.values():
            if p.name != 'body' and not p.name.startswith('hand'): p.v = up(A(p.v))
        s.rim = up(A(s.rim)); s.rim_y = s.rim[:, 1].max(); return s
    def hair(s, rows, also=()):
        """The hair (and the parts named in `also`: a soft hat, a hood) deeper (+) or nearer (-), in W: rows [(height 0 chin 1 eye line, change at 0, .5, 1, 1.5 and 2 half widths from the middle), ...], as ./mq.sh head prints them:
        the far outline at three quarters comes to where it is drawn, the front picture stays, the back of the head too; the wing of a lash that lies over the hair goes along. The last line of the part file that makes the hair."""
        R = A(rows); cx = float(s.part.v[:, 0].min() + s.part.v[:, 0].max()) / 2; N = A([0, .5, 1, 1.5, 2])
        for p in PARTS.values():
            lash = p.name.startswith('lash')
            if p.name in also or lash or ('hair' in p.name or p.mat == 'hair') and p.mat not in ('face', 'eye', 'mouth') and 'ear' not in p.name.split('.')[0].split('_'):
                V = A(p.v); a = np.clip(abs(V[:, 0] - cx) / s.W, 0, 2); h = np.clip((V[:, 2] - s.chin) / s.H, R[0, 0], R[-1, 0]); C = np.stack([np.interp(h, R[:, 0], c) for c in R[:, 1:].T]); i = np.clip(np.searchsorted(N, a, 'right') - 1, 0, 3); t = (a - N[i]) / .5; k = np.arange(len(V))
                p.v = V + np.c_[0 * a, s.W * (C[i, k] * (1 - t) + C[i + 1, k] * t) * np.clip((2.8 - (V[:, 1] - s.ny) / s.W) / 1.4, 0, 1) * (np.clip((a - .5) / .25, 0, 1) if lash else 1), 0 * a]
        return s
    def _S(s, u, v):
        """Grid coordinates to the surface. u: 0 middle, .8 the front outline, 1 the ear line; v: 0 jaw line, 1 hairline."""
        u, v = A(u), A(v); f = np.minimum(u / .8, 1); w = np.clip((u - .8) / .2, 0, 1)
        jaw = s.jaw[1](f); zj = np.where(w > 0, jaw + .12 * w, jaw); ze = zj + (s.top - zj) * v
        fx = np.sin(f * math.pi / 2) ** .92 * (1 - v * 0) ; o = s.out(ze)
        xj = np.where(f < .999, s.jaw[0](f), o); k = np.clip(v / .22, 0, 1); k = k * k * (3 - 2 * k)
        m = np.clip((f - .45) / .45, 0, 1); m = m * m * (3 - 2 * m); x = (xj * (1 - k) + o * fx * k) * (1 - m) + o * ((1 - k) + fx * k) * m; x = x * s.W;      # near the ears a column keeps its place on the outline, or the jaw's corner gets a ledge
        x = np.minimum(x, o * s.W); x = np.where(f <= 0, 0, x)
        z = s.chin + ze * s.H; b = np.clip(1 - v / .05, 0, 1) * np.clip(f / .3, 0, 1); y = s.y(x + (o * s.W - x) * b, z); y = y + w * s.W * (.55 - .1 * v); x = x * (1 - s.tuck * w * w)
        return np.stack([x, y, z], -1)
    def _build(s, cols, socket, name, mat, texel):
        G = 121; gu, gv = np.meshgrid(np.linspace(0, .8, G), np.linspace(.0, 1, G)); D = s._S(gu, gv)
        def inv(p):
            e = (D[..., 0] - p[0]) ** 2 + (D[..., 2] - p[1]) ** 2; i, j = np.unravel_index(e.argmin(), e.shape); u, v = gu[i, j], gv[i, j]
            for _ in range(6):
                q = s._S(u, v); du = (s._S(u + 1e-3, v) - q) / 1e-3; dv = (s._S(u, v + 1e-3) - q) / 1e-3
                M = np.array([[du[0], dv[0]], [du[2], dv[2]]]); r = A([p[0] - q[0], p[1] - q[2]])
                try: d = np.linalg.solve(M, r)
                except np.linalg.LinAlgError: break
                u, v = np.clip(u + np.clip(d[0], -.05, .05), 0, .8), np.clip(v + np.clip(d[1], -.05, .05), 0, 1)
            return u, v
        E = s.eye; EC = A([inv(p) for p in E]); lo, hi = EC.min(0), EC.max(0); c = (lo + hi) / 2; pad = (hi - lo) * .20
        ul, uh, vl, vh = lo[0] - pad[0], min(hi[0] + pad[0], .80), lo[1] - pad[1], hi[1] + pad[1]
        ul = max(ul, .05); na, nb = 5, 5                                # cells across and up the eye block
        nu = max(2, round((ul) / .085)); U = list(np.linspace(0, ul, nu + 1)) + list(np.linspace(ul, uh, na + 1)[1:])
        U += list(np.linspace(uh, 1, max(3, round((1 - uh) / .1)) + 1)[1:]); nlo = max(4, round(vl / .04)); hiN = max(3, round((1 - vh) / .11))
        Vv = list(np.linspace(0, vl, nlo + 1)) + list(np.linspace(vl, vh, nb + 1)[1:]) + list(np.linspace(vh, 1, hiN + 1)[1:])
        i0, j0 = nlo, nu; pu, pv, f, fl = [], [], [], []; idx = [[0] * len(U) for _ in Vv]
        for i, v in enumerate(Vv):
            for j, u in enumerate(U): idx[i][j] = len(pu); pu.append(u); pv.append(v)
        for i in range(len(Vv) - 1):
            for j in range(len(U) - 1):
                if i0 <= i < i0 + nb and j0 <= j < j0 + na: continue
                f.append([idx[i][j], idx[i][j + 1], idx[i + 1][j + 1], idx[i + 1][j]])
        rim = _hole(f, idx, i0, i0 + nb, j0, j0 + na); RP = A([(pu[r], pv[r]) for r in rim])
        EE = np.vstack([EC, EC[:1]]); cc = EC.mean(0); cont = []       # where the opening crosses each spoke
        sc = A([uh - ul, vh - vl])
        for p in RP:
            d = (p - cc) / sc; best = None
            for a, b in zip(EE, EE[1:]):
                a_, b_ = (a - cc) / sc, (b - cc) / sc; M = np.array([d, a_ - b_]).T
                if abs(np.linalg.det(M)) < 1e-12: continue
                t, w = np.linalg.solve(M, a_)
                if t > 0 and -1e-6 <= w <= 1 + 1e-6 and (best is None or t > best): best = t
            cont.append(cc + d * (best or .7) * sc)
        cont = A(cont); prev = rim; k = len(rim)
        for t in (.45, .80, 1.0):
            o = len(pu); q = RP * (1 - t) + cont * t; pu += list(q[:, 0]); pv += list(q[:, 1]); cur = list(range(o, o + k))
            f += [[prev[j], prev[(j + 1) % k], cur[(j + 1) % k], cur[j]] for j in range(k)]; prev = cur
        P = s._S(A(pu), A(pv)); s.rim = P[prev].copy(); s.rim_y = s.rim[:, 1].max()
        uv = np.stack([A(pu) * s.W * 1.75, A(pv) * s.top * s.H], 1); cen = uv[prev].mean(0)
        for sh, d in ((.994, .45), (.988, 1.0)):                       # the socket's wall; Expr carries it back to the eye plate, wherever that lies, and makes it a part of the eye
            o = len(P); b = s.rim.mean(0); q = b + (s.rim - b) * [sh, 1, sh]; q[:, 1] = s.rim[:, 1] + socket * s.W * d
            P = np.vstack([P, q]); uv = np.vstack([uv, cen + (uv[prev] - cen) * (1 - .04 * d)]) if d < 1 else np.vstack([uv, cen + (uv[o - k:o] - cen) * .95]); cur = list(range(o, o + k))
            f += [[prev[j], prev[(j + 1) % k], cur[(j + 1) % k], cur[j]] for j in range(k)]; prev = cur
        jr = idx[0]; J = P[jr]; prev = jr                                # under the jaw, back to the neck: a small roll first, then one plane that rises to the ears, no keel under the chin
        tgt = np.stack([J[:, 0] * .6, np.maximum(J[:, 1], s.ny + s.W * 1.02), np.maximum(J[:, 2] + .03 * s.H, s.chin + (.25 + .5 * J[:, 0] / s.W) * s.H)], 1)
        for t in (.12, .5, 1):
            o = len(P); q = J + (tgt - J) * np.stack([t ** 1.6 + 0 * J[:, 0], t + 0 * J[:, 0], t ** 1.5 + 0 * J[:, 0]], 1); P = np.vstack([P, q]); uv = np.vstack([uv, uv[jr] - [0, t * s.W * .6]]); cur = list(range(o, o + len(jr)))
            f += [[cur[j], cur[j + 1], prev[j + 1], prev[j]] for j in range(len(jr) - 1)]; prev = cur
        n = len(P); on = abs(P[:, 0]) < 1e-9; mp = np.zeros(n, int); V = list(P); UV = list(uv * [1, 1])
        for i in range(n):
            if on[i]: mp[i] = i
            else: mp[i] = len(V); V.append(P[i] * [-1, 1, 1]); UV.append(uv[i] * [-1, 1])
        F = f + [[mp[i] for i in q[::-1]] for q in f]; F = [[int(x) for x in q] for q in F]
        s.part = Part(name, V, F, UV, mat, texel=texel, kind='face'); p = s.part; p.sym = name
        kp = getattr(p, 'kept', None) or {i: i for i in range(n)}; p.grid = [[kp.get(mp[i]) for i in r[:0:-1]] + [kp.get(i) for i in r] for r in idx]      # rows from the jaw up, columns from her right to her left: where Expr cuts the mouth
        c = p.v.mean(0); q = p.f[len(p.f) // 4]; nrm = np.cross(p.v[q[1]] - p.v[q[0]], p.v[q[2]] - p.v[q[0]])
        _consistent(p); m = min(range(len(p.f)), key=lambda i: p.v[p.f[i]][:, 1].mean()); q = p.f[m]; nrm = np.cross(p.v[q[1]] - p.v[q[0]], p.v[q[2]] - p.v[q[0]])
        if nrm[1] > 0: p.flip()
    def plate(s, name, pts=None, back=.055, grow=1.14, dish=.02, mat='eye', texel=3.0, n=7):
        """The eye itself: a nearly flat plate inside the socket (white and iris painted on it). pts: its outline in the
        front picture (default: the opening, a little larger). Flat eyes are what keeps an anime eye on model from the side."""
        E = A(pts) if pts is not None else s.eye; c = (E.min(0) + E.max(0)) / 2; h = (E.max(0) - E.min(0)) / 2 * grow
        g = np.linspace(-1, 1, n); V, F, UV = [], [], []; ym = s.y(*c)
        e = h[0] * .6; slope = float(s.y(c[0] + e, c[1]) - s.y(c[0] - e, c[1])) / (2 * e); e = h[1] * .6; sz = float(s.y(c[0], c[1] + e) - s.y(c[0], c[1] - e)) / (2 * e)
        for a in g:
            for b in g:
                x, z = b * math.sqrt(1 - a * a / 2) * h[0], a * math.sqrt(1 - b * b / 2) * h[1]; r2 = (x / h[0]) ** 2 + (z / h[1]) ** 2
                y = max(ym + back * s.W + slope * x * .85 + sz * z * .85 - dish * s.W * (r2 - .5), float(s.y(c[0] + x, c[1] + z)) + .5 * back * s.W)      # behind the skin everywhere: at the outer corner the face turns away faster than a flat plate
                V.append((c[0] + x, y, c[1] + z)); UV.append((x + h[0], z + h[1]))
        for i in range(n - 1):
            for j in range(n - 1): k = i * n + j; F.append([k, k + 1, k + n + 1, k + n])
        p = Part(name, V, F, UV, mat, texel=texel, kind='decal'); return p
    def strip(s, name, line, width, lift=.012, mat='face', texel=2.0, taper=(.15, .15), n=None, thick=0):
        """A thin ribbon on the skin along front-picture points: upper lash, crease, brow. width: one number or one per
        point; lift: how far it floats off the skin, in W (brows 0.02-0.04: they must show through the bangs' gap)."""
        L = A(line); w = np.broadcast_to(A(width), (len(L),)); n = n or max(6, 2 * len(L)); Q = curve(np.c_[L, w], n); T = np.gradient(Q[:, :2], axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; N = np.stack([-T[:, 1], T[:, 0]], 1)
        t = np.linspace(0, 1, n); tp = np.minimum(1, np.minimum(taper[0] + t / .25, taper[1] + (1 - t) / .25)); V, F, UV = [], [], []; ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[:, :2], axis=0), axis=1))]; s.turn = .35
        for i in range(n):
            for k in (-.5, 0, .5):
                x, z = Q[i, :2] + N[i] * k * Q[i, 2] * tp[i]; V.append((x, s.y(x, z) - (lift + (.006 if k == 0 else 0)) * s.W, z)); UV.append((ln[i], (k + .5) * Q[:, 2].max()))
        s.turn = 1.
        for i in range(n - 1):
            for k in range(2): a = i * 3 + k; F.append([a, a + 1, a + 4, a + 3])
        p = Part(name, V, F, UV, mat, texel=texel, kind='decal'); return _front(p)
    def patch(s, name, box, lift=.008, mat='mouth', texel=3.0, n=(6, 4)):
        """A small sheet on the skin (x0, z0, x1, z1): the mouth, swapped by moving its UVs from cell to cell."""
        x0, z0, x1, z1 = box; V = []; UV = []; F = []
        for i in range(n[1] + 1):
            for j in range(n[0] + 1):
                x, z = x0 + (x1 - x0) * j / n[0], z0 + (z1 - z0) * i / n[1]; V.append((x, s.y(x, z) - lift * s.W, z)); UV.append((x - x0, z - z0))
        for i in range(n[1]):
            for j in range(n[0]): a = i * (n[0] + 1) + j; F.append([a, a + 1, a + n[0] + 2, a + n[0] + 1])
        return _front(Part(name, V, F, UV, mat, texel=texel, kind='decal'))
    def ear(s, name, at=None, size=None, tilt=.25, mat='face'):
        """HER LEFT ear: a dished leaf, 1.0 eye heights tall, from the eye line down to the nose."""
        h = size or s.H * .95; c = A(at) if at is not None else A([s.W * .93, s.ny + s.W * .98, s.chin + s.H * .82]); V, F, UV = [], [], []
        prof = [(.0, .35, .0), (.55, .62, .10), (.95, .95, .30), (1.0, 1.0, .22), (.62, .66, .12), (.3, .35, .14)]; n = 10
        for r, (a, b, o) in enumerate(prof):
            for j in range(n):
                t = 2 * math.pi * j / n; y = math.cos(t) * h * .33 * b * (1 + .25 * math.sin(t)); z = math.sin(t) * h * .5 * b
                V.append(c + A([o * h * .38 + max(0, y) * .45, y + z * tilt, z])); UV.append((j / n * h, r * h * .15))
        for r in range(len(prof) - 1):
            for j in range(n): k = (j + 1) % n; F.append([r * n + j, r * n + k, (r + 1) * n + k, (r + 1) * n + j])
        o = (len(prof) - 1) * n; F += [[o + j, o + j + 1, o + n - j - 2, o + n - j - 1] for j in range(n // 2 - 1)]
        p = Part(name, V, F, UV, mat, texel=1.5); _consistent(p); return p

def _front(p):
    q = p.f[len(p.f) // 2]; n = np.cross(p.v[q[1]] - p.v[q[0]], p.v[q[2]] - p.v[q[0]])
    return p.flip() if n[1] > 0 else p

# ---------------------------------------------------------------- hair
class Skull:
    """The head's inner ball that hair sits on: centre, half width rx, front ry0, back ry1, top, bottom (half heights). p over 2: the upper half fuller at its shoulders than an ellipse."""
    def __init__(s, c, rx, front, back, up, down, p=2.): s.c = A(c); s.r = (rx, front, back, up, down); s.p = p
    def at(s, az, el, lift=0):
        """A point over the skull: az degrees round the head (0 front, 90 her left, 180 back), el 90 = the crown."""
        a, e = math.radians(az), math.radians(el); rx, f, b, u, d = s.r; D = A([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
        R = A([rx, f if D[1] < 0 else b, u if D[2] > 0 else d]) + lift; k = (math.cos(e) ** s.p + D[2] ** s.p) ** (-1 / s.p) if D[2] > 0 and s.p != 2 and el < 89.99 else 1.; return s.c + D * R * k
    def front(s, x, z, lift=0, side=-1):
        """The skull's surface under a front-picture point (side=1: a back-picture point)."""
        rx, f, b, u, d = s.r; t = abs(z - s.c[2]) / ((u if z > s.c[2] else d) + lift); q = (1 - t ** 2 if z <= s.c[2] or s.p == 2 else max(1 - t ** s.p, 0) ** (2 / s.p)) - (x / (rx + lift)) ** 2
        return A([x, s.c[1] + side * ((f if side < 0 else b) + lift) * math.sqrt(max(q, 0)), z])
    def cap(s, name='hair_cap', hem=None, lift=.0, seg=24, rows=8, mat='hair', start=-70):
        """The hair mass over the skull. hem = [(az, el), ...] for az 0..180: how far down it comes at each side
        (high in front: the bangs cover there). Open below, its rim rolls in."""
        h = table(hem or [(0, 50), (60, 30), (90, -10), (120, -35), (180, -45)]); V, F, UV = [], [], []
        for i in range(rows + 2):
            for j in range(seg):
                az = 360 * j / seg; aa = az if az <= 180 else 360 - az; e0 = float(h(aa)); t = min(i, rows) / rows
                e = 90 - (90 - e0) * (.06 + .94 * t); p = s.at(az, e, lift - (.02 if i > rows else 0)); V.append(p); UV.append((aa / 180 * s.r[0] * 3.2, -t * s.r[3] * 2))
        for i in range(rows + 1):
            for j in range(seg): k = (j + 1) % seg; F.append([i * seg + j, i * seg + k, (i + 1) * seg + k, (i + 1) * seg + j])
        F += [[j, j + 1, seg - j - 2, seg - j - 1] for j in range(seg // 2 - 1)]
        p = Part(name, V, F, UV, mat); _consistent(p); p.sym = name; return p

def lock(name, guide, width, thick=.35, out=None, n=None, taper=(.75, .08), mat='hair', peak=.35, texel=1.0, ridge=.35):
    """One strand of hair: a closed, curved blade along guide [(x,y,z), ...] root to tip. width at its widest (at
    `peak` of the length), thick = depth / width, out = the point the blade turns its back to (the skull's centre).
    Six-sided with a centre ridge, so it has a lit side and a shaded side from any angle; the root hides in the cap."""
    G = A(guide); n = n or max(6, 3 * len(G)); C = curve(G, n); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    o = A(out) if out is not None else A([0, 0, G[0, 2]]); t = np.linspace(0, 1, n); V, F, UV = [], [], []
    w = width * np.where(t < peak, taper[0] + (1 - taper[0]) * np.sin(t / peak * math.pi / 2), taper[1] + (1 - taper[1]) * np.cos(np.clip((t - peak) / (1 - peak), 0, 1) * math.pi / 2) ** .8)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; N0 = None
    for i in range(n):
        d = C[i] - o; d = d - T[i] * np.dot(d, T[i]); ln = np.linalg.norm(d); d = d / ln if ln > 1e-6 else N0
        if N0 is not None: d = N0 * .6 + d * .4; d -= T[i] * np.dot(d, T[i]); d /= np.linalg.norm(d)
        N0 = d; S = np.cross(T[i], d); h = w[i] * thick
        for x, y in ((0, .5 + ridge), (.36, .42), (.5, 0), (.3, -.3), (-.3, -.3), (-.5, 0), (-.36, .42)): V.append(C[i] + S * x * w[i] + d * y * h)
        UV += [(abs(x) * width * 1.2 + (width if q in (3, 4) else 0), L[i]) for q, x in enumerate((0, .36, .5, .3, -.3, -.5, -.36))]
    k = 7
    for i in range(n - 1):
        for j in range(k): F.append([i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j])
    o = (n - 1) * k; F += [[o, o + 1, o + 2, o + 5], [o, o + 5, o + 6], [o + 2, o + 3, o + 4, o + 5]]
    p = Part(name, V, F, UV, mat, texel=texel); _consistent(p); return p

def shell(src, name, pick, off, mat='body', texel=1.0):
    """Cloth lying on a part: the faces whose centre passes pick(x,y,z), pushed out by off along the normals, same loops
    (so it deforms with what is under it). Good for sleeves, socks, gloves, tops; give a skirt or coat its own tube."""
    N = np.zeros_like(src.v)
    for q in src.f: p = src.v[q]; N[q] += np.cross(p[2] - p[0], p[3] - p[1]) if len(q) == 4 else np.cross(p[1] - p[0], p[2] - p[0])      # both diagonals: the same on either side of a symmetric body
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; fs = [q for q in src.f if pick(*src.v[q].mean(0))]; used = sorted({i for q in fs for i in q}); m = {a: i for i, a in enumerate(used)}
    V = src.v[used] + N[used] * off; F = [[m[i] for i in q] for q in fs]; UV = src.uv[used]; ed = {}
    for q in F:
        for a, b in zip(q, q[1:] + q[:1]): ed[(a, b)] = 1
    rim = [(a, b) for a, b in ed if (b, a) not in ed]; o = len(V); inn = {}
    for a, b in rim:                                                   # a folded hem: cloth has an edge, not a paper cut
        for i in (a, b):
            if i not in inn: inn[i] = o + len(inn)
        F.append([b, a, inn[a], inn[b]])
    if inn: I = list(inn); V = np.vstack([V, src.v[[used[i] for i in I]] - N[[used[i] for i in I]] * off * .3]); UV = np.vstack([UV, UV[I]])
    p = Part(name, V, F, UV, mat, texel=texel); p.sym = name if src.sym == src.name and abs(V[:, 0].min() + V[:, 0].max()) < 1e-4 else None; return p      # one sleeve is not symmetric, a bodice is

def sleeve(name, hole, over, under, edge, arm, rows=9, ease=.008, gap=.005, open=.016, lean=0., thick=.002, mat='cloth', texel=1.0):
    """A wide sleeve the way it is sewn: flat cloth folded over the arm, closed along the underside, OPEN along its whole outer edge, lined, with a thin hem.
    The front picture is its pattern. Traced there, (x, z): over = the upper outline, shoulder to cuff; under = the lower one, armpit to the bottom corner; edge = the
    open edge, cuff to corner (every drawing that shows it long and straight means an opening that long, whatever a side view makes of it).
    hole: the armhole, N points (N a multiple of 4), 0 = top of the shoulder, then down the front and up the back: the robe's own edge, so the two can be sewn.
    arm: [(x, y, z, radius), ...] shoulder to wrist. ease: room round the arm; gap: half the space between the hanging walls; open: the same in the middle of the edge;
    lean: how far back the corner hangs. part.shell = n: vertices 0..n-1 are the cloth, n..2n-1 its lining point for point (the rig needs that)."""
    H = A(hole); N = len(H); h = N // 2; M = rows - 1; ar = A(arm); q = np.linspace(0, 1, h + 1); s = np.linspace(0, 1, rows)
    al = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ar[:, :3], axis=0), axis=1))]; al /= al[-1]; q = q ** 1.25; ay = np.interp(s, al, ar[:, 1]); r = np.interp(s, al, ar[:, 3]) + ease      # q: columns closer together round the arm
    O, U, E = curve([H[0][[0, 2]]] + [tuple(p) for p in over], rows), curve([H[h][[0, 2]]] + [tuple(p) for p in under], rows), curve(edge, 200); E = np.stack([np.interp(q, np.linspace(0, 1, 200), E[:, k]) for k in (0, 1)], 1); E[0], E[-1] = O[-1], U[-1]
    R = np.zeros((rows, N, 3)); ss = s[:, None, None]; qq = q[None, :, None]
    for sd in (0, 1):                                                  # the front panel, then the back one: a patch between the four traced lines
        J = np.arange(h + 1) if sd == 0 else (N - np.arange(h + 1)) % N; P = H[J]; g = P[:, [0, 2]]
        X = (1 - ss) * g[None] + ss * E[None] + (1 - qq) * O[:, None] + qq * U[:, None] - ((1 - ss) * (1 - qq) * O[0] + ss * (1 - qq) * O[-1] + (1 - ss) * qq * U[0] + ss * qq * U[-1])
        d = np.r_['1', np.zeros((rows, 1)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), axis=1)]; L = d[:, -1:]; rr = r[:, None]      # depth below the fold
        w = np.where(d < rr, np.sqrt(np.maximum(0, 2 * rr * d - d * d)), gap + (rr - gap) * np.clip(1 - (d - rr) / (2.6 * rr), 0, 1) ** 1.6)
        w = np.maximum(w, np.where(d > rr, open * np.sin(np.pi * np.clip(d / L, 0, 1)) ** .7 * s[:, None] ** 3, 0)); w *= np.clip((L - d) / (1.5 * gap), 0, 1) ** .5      # the edge gapes a little; the seam closes
        y = ay[:, None] + lean * (d / np.maximum(L[-1], 1e-9)) ** 1.5 * np.sin(s * np.pi / 2)[:, None] + (-1 if sd == 0 else 1) * w
        b = np.clip(s / .4, 0, 1)[:, None]; b = b * b * (3 - 2 * b); y = P[None, :, 1] * (1 - b) + y * b                                      # from the robe's round armhole to flat cloth
        R[:, J, 0], R[:, J, 1], R[:, J, 2] = X[..., 0], y, X[..., 1]
    n = rows * N; dj = np.roll(R, -1, 1) - np.roll(R, 1, 1); di = np.gradient(R, axis=0); nr = np.cross(dj, di); nr /= np.linalg.norm(nr, axis=2, keepdims=True) + 1e-12
    if np.sum(nr[M // 2] * (R[M // 2] - R[M // 2].mean(0))) < 0: nr = -nr
    V, F = _loft(list(R), False, False); F = _orient(V, F); V = np.vstack([V, (R - nr * thick).reshape(-1, 3)]); k = M * N; turn = F[0] != [0, 1, N + 1, N]
    rim = [[k + j, k + (j + 1) % N, n + k + (j + 1) % N, n + k + j] for j in range(N)]; F += [f[::-1] for f in rim] if turn else rim
    F += [[a + n, d + n, c + n, b + n] for a, b, c, d in F[:M * N]]          # the lining's quads split along the same diagonal as the cloth's: the two never cross
    al_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=2).mean(1))]; ac = np.r_[0, np.cumsum(np.linalg.norm(np.roll(R, -1, 1) - R, axis=2).mean(0))]
    uv = np.array([(ac[j], v) for v in al_ for j in range(N)] + [(ac[j], 2 * al_[-1] + thick - v) for v in al_ for j in range(N)])
    p = Part(name, V, F, uv, mat, texel=texel, kind='sleeve'); p.wrap = (N, ac[-1]); p.shell = n; p.rows = R; p.cuff = float(al_[-1]); p.around = ac; return p

from . import limbs                                                    # the arm and the hand (they are made of what is above)
from .limbs import arm, leg, hand, weld
