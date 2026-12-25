"""The shapes of a hand, solved for this hand: how far its fingers bend until their tips lie in the palm, how they close up side by side, where the thumb lies across them.
Angles taken over from another hand make a claw: short fingers do not reach, fingers spread at rest stay spread and curl each in a plane of its own, and a thumb bent only in its own plane sticks straight out of the fist.
rig.py calls solve() once a character (into rig.json `shapes`); clip.py and library.py pose by put(). Look at them: ./mq.sh hands.
A shape says where each bone of a finger points, in the hand's own frame: lean (toward the thumb, degrees) and bend (0 along the hand, 90 straight out of the palm) of its three bones; and the thumb: across the palm, toward the
fingers, twist, its two joints. `rest` is the hand as it was modelled."""
import math
import numpy as np
from mathutils import Quaternion, Vector, Matrix
from mathutils.bvhtree import BVHTree
from . import deps                                                       # SciPy
from scipy import ndimage
FI = ('Index', 'Middle', 'Ring', 'Little'); SG = ('Proximal', 'Intermediate', 'Distal'); TH = ('Metacarpal', 'Proximal', 'Distal')
NAMES = ('fist', 'point', 'v', 'pinch', 'thumbup', 'flat', 'open', 'unfurl', 'cup', 'soft', 'grip', 'penhold', 'pinch_ball', 'palm_ball')
unit = lambda v: v / max(math.sqrt(v @ v), 1e-9)
def cross(a, b): return np.array((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]))

def swell(fat, bend): u = min(1., max(0., bend / 165.)); return 1 + (fat - 1) * u * u * (3 - 2 * u)
def rot_(ax, deg):
    a = math.radians(deg); u = unit(ax); K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]]); return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K

class Hand:
    """Her left hand at rest, as capsules: joints, how thick each finger is, where the palm's skin lies."""
    def __init__(s, B, mesh=None):
        h = lambda b, e='head_local': np.array(getattr(B['left' + b], e)); s.w = h('Hand'); m = h('MiddleProximal') - s.w; s.L = np.linalg.norm(m); s.m = m / s.L; a = h('IndexProximal') - h('LittleProximal'); s.pal = unit(np.cross(s.m, a)); s.pal = s.pal if (h('ThumbDistal', 'tail_local') - s.w) @ s.pal > 0 else -s.pal
        s.a = np.cross(s.pal, s.m); s.a = s.a if a @ s.a > 0 else -s.a    # forward along the hand, out of the palm, toward the thumb
        s.j = {f: [h(f + g) for g in (SG if f != 'Thumb' else TH)] + [h(f + 'Distal', 'tail_local')] for f in ('Thumb',) + FI}; s.lx = {g: np.array(B['leftThumb' + g].matrix_local.to_3x3())[:, 0] for g in TH}; s.ly = np.array(B['leftThumbMetacarpal'].matrix_local.to_3x3())[:, 1]; s.r = {}; s.floor = s.L * .16
        s.d = {f: [unit(q - p) for p, q in zip(J, J[1:])] for f, J in s.j.items()}; s.F0 = {f: [s.frame(d) for d in s.d[f]] for f in FI}
        if mesh:
            gi = {g.index: g.name for g in mesh.vertex_groups}; own = {}
            for v in mesh.data.vertices:
                if v.groups: own.setdefault(gi[max(v.groups, key=lambda x: x.weight).group], []).append(np.array(v.co))
            for f in ('Thumb',) + FI:
                d = []
                for k, g in enumerate(SG if f != 'Thumb' else TH):
                    P = np.array(own.get('left' + f + g, [])); p0, p1 = s.j[f][k], s.j[f][k + 1]
                    if len(P) and not (f == 'Thumb' and k == 0): u = unit(p1 - p0); q = P - p0; d += list(np.linalg.norm(q - (q @ u)[:, None] * u, axis=1))
                s.r[f] = float(np.percentile(d, 55)) if d else s.L * .09
            P = np.array(own.get('leftHand', []))
            if len(P): q = P - s.w; on = (q @ s.m > .35 * s.L) & (q @ s.m < .95 * s.L); s.floor = float(np.percentile((q @ s.pal)[on], 85)) if on.sum() > 3 else s.floor
        for f in ('Thumb',) + FI: s.r.setdefault(f, s.L * .09)
        s.fat = float(np.clip(np.median([(s.j[f][0] - s.j[g][0]) @ s.a / (s.r[f] + s.r[g]) for f, g in zip(FI, FI[1:])]) * 1.04, 1., 1.32))      # slim fingers on a wide palm leave gaps in a fist: they swell as they close
    def frame(s, d):
        """A finger bone's frame from where it points: along it, its palm side, its side."""
        n = s.pal - d * (s.pal @ d); b = math.degrees(math.atan2(d @ s.pal, d @ s.m)); n = -math.sin(math.radians(b)) * s.m + math.cos(math.radians(b)) * s.pal; n = unit(n - d * (n @ d)); return np.array((d, n, cross(d, n))).T
    def toward(s, lean, bend): l, b = math.radians(lean), math.radians(bend); return (s.m * math.cos(b) + s.pal * math.sin(b)) * math.cos(l) + s.a * math.sin(l)
    def said(s, d): return math.degrees(math.asin(max(-1., min(1., d @ s.a)))), math.degrees(math.atan2(d @ s.pal, d @ s.m))
    def rest(s, f): q = [s.said(d) for d in s.d[f]]; return [x[0] for x in q] + [x[1] for x in q]
    def finger(s, f, x):
        P = [s.j[f][0]]; g = swell(s.fat, x[4])
        for k in range(3): P.append(P[-1] + s.toward(x[k], x[3 + k]) * np.linalg.norm(s.j[f][k + 1] - s.j[f][k]) * g)
        return np.array(P)
    def turns(s, f, x):
        """Its three bones' turns, each relative to the one before, in the rest frame's axes."""
        out, D0 = [], np.eye(3)
        for k in range(3): D = s.frame(s.toward(x[k], x[3 + k])) @ s.F0[f][k].T; out.append(D0.T @ D); D0 = D
        return out
    def thumb_turns(s, x): return [rot_(s.m, x[0]) @ rot_(s.pal, x[1]) @ rot_(s.ly, x[2]), rot_(s.lx['Proximal'], -x[3]), rot_(s.lx['Distal'], -x[4])]
    def thumb(s, x):
        R = np.eye(3); P = [s.j['Thumb'][0]]
        for k, q in enumerate(s.thumb_turns(x)): R = R @ q; P.append(P[-1] + R @ (s.j['Thumb'][k + 1] - s.j['Thumb'][k]))
        return np.array(P)

def seg(a, b, c, d, n=7):
    """How near two bones come (points along both: near enough for fingers)."""
    t = np.linspace(0, 1, n)[:, None]; A, B = a + (b - a) * t, c + (d - c) * t; return float(np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).min())
def down(f, x, step, lo, hi, rounds=60):
    """The lowest place of f near x, one angle at a time with ever smaller steps."""
    x = np.array(x, float); step = np.array(step, float); best = f(x)
    for _ in range(rounds):
        moved = False
        for i in range(len(x)):
            for g in (1, -1):
                y = x.copy(); y[i] = min(hi[i], max(lo[i], y[i] + g * step[i])); q = f(y)
                if q < best - 1e-12: x, best, moved = y, q, True; break
        if not moved: step *= .55
        if step.max() < .7: break
    return x

class Skin:
    """Her left hand's real surface, posed without Blender's help: what touches, what sinks in, where light shows through."""
    def __init__(s, H, mesh):
        s.H = H; me = mesh.data; s.nt = unit(cross(H.d['Thumb'][2], H.lx['Distal'])); s.V = np.array([v.co for v in me.vertices]); s.F = np.array([[p.vertices[0], p.vertices[i], p.vertices[i + 1]] for p in me.polygons for i in range(1, len(p.vertices) - 1)]); gi = {g.index: g.name for g in mesh.vertex_groups}
        s.B = [(f, k) for f in ('Thumb',) + FI for k in range(3)]; ix = {'left' + f + (TH if f == 'Thumb' else SG)[k]: i + 1 for i, (f, k) in enumerate(s.B)}; W = np.zeros((len(s.V), 16))
        for i, v in enumerate(me.vertices):
            for g in v.groups: W[i, ix.get(gi[g.group], 0)] += g.weight
        s.W = W / np.maximum(W.sum(1), 1e-9)[:, None]; s.own = s.W.argmax(1); s.at = {f: [np.where(s.own == 1 + 3 * i + k)[0] for k in range(3)] for i, f in enumerate(('Thumb',) + FI)}; s.palm = np.where(s.own == 0)[0]
        th = s.W[:, 1:4].sum(1); on = th[s.F] < .5; s.rest_f = s.F[on.all(1)]; rim = np.unique(s.F[on.any(1) & ~on.all(1)]); s.rim = np.isin(s.rest_f, rim).any(1); s.tv = np.where(s.W[:, 2:4].sum(1) > .6)[0]      # the thumb's own flesh, and everything that is not thumb
        s.memo = {}
    def digit(s, f, x):
        """One digit's joints and its three bones' turns and shifts; kept, since a search moves one finger at a time."""
        key = (f, *x)
        if key not in s.memo:
            if len(s.memo) > 20000: s.memo.clear()
            H = s.H; th = f == 'Thumb'; P = H.thumb(x) if th else H.finger(f, x); g = 1. if th else swell(H.fat, x[4]); R = np.eye(3); M, T = [], []
            for k, q in enumerate(H.thumb_turns(x) if th else H.turns(f, x)): R = R @ q; M.append(R * g); T.append(P[k] - M[k] @ H.j[f][k])
            s.memo[key] = P, np.array(M), np.array(T), R
        return s.memo[key]
    def pose(s, x):
        M = np.zeros((16, 3, 3)); T = np.zeros((16, 3)); M[0] = np.eye(3); s.J = {}; x = [float(v) for v in x]
        for i, f in enumerate(('Thumb',) + FI): P, m, t, R = s.digit(f, tuple(x[24:29] if i == 0 else x[6 * i - 6:6 * i])); s.J[f] = P; M[1 + 3 * i:4 + 3 * i] = m; T[1 + 3 * i:4 + 3 * i] = t; s.Rt = R if i == 0 else s.Rt
        W = s.W @ M.reshape(16, 9); return (W.reshape(-1, 3, 3) @ s.V[:, :, None])[:, :, 0] + s.W @ T
    def pad(s, X, f, k=2):
        """The middle of a finger's soft side at its last bone, and which way it faces."""
        a, b = s.J[f][k], s.J[f][k + 1]; c = X[s.at[f][k]]; d = unit(b - a); o = c.mean(0); n = s.J[f].mean(0) - o; n = n - d * (n @ d)
        if f == 'Thumb': n = s.Rt @ s.nt
        n = unit(n) if np.linalg.norm(n) > .02 * s.H.L else unit(s.H.pal - d * (s.H.pal @ d)); return o + n * (((c - o) @ n).max()), n
    def dent(s, X):
        """How deep the thumb lies in the fingers and the palm, and how far it is from touching (its last bone)."""
        t = BVHTree.FromPolygons(X.tolist(), s.rest_f.tolist()); sd = []
        for i in s.tv: co, n, k, d = t.find_nearest(Vector(X[i])); sd.append(d if s.rim[k] or (Vector(X[i]) - co).dot(n) > 0 else -d)      # beside its own root it is always `in` the palm
        sd = np.array(sd); last = np.isin(s.tv, s.at['Thumb'][2]); return sd, float(sd[last].min()) if last.any() else 0.
    def holes(s, X, d, n=44):
        """Light through the hand seen along d: the share of its picture that is background with hand all round."""
        x = unit(cross(d, s.H.m if abs(d @ s.H.m) < .9 else s.H.a)); y = cross(d, x); T = BVHTree.FromPolygons(X.tolist(), s.F.tolist()); u, v = X @ x, X @ y; px = max(np.ptp(u), np.ptp(v)) / n; far = (X @ d).max() + .1; D = Vector(-d); on = np.zeros((n + 3, n + 3), bool)
        for i in range(1, n + 2):
            o = d * far + x * (u.min() + (i - .5) * px)
            for j in range(1, n + 2): on[i, j] = T.ray_cast(Vector(o + y * (v.min() + (j - .5) * px)), D)[0] is not None
        lab, k = ndimage.label(~on); return float(((lab > 0) & (lab != lab[0, 0])).sum() / on.sum())

# lean (toward the thumb) and the three bends one after the other of each finger; the thumb: across, toward the fingers, twist, its two joints. Found by eye against films of a chibi with the kit's kind of hand: where solve() starts from
SEED = dict(
    fist=((-5, 85, 107, 59), (-2, 94, 103, 58), (5, 87, 107, 59), (17, 107, 101, 57), (11, 8, 57, 48, 65)), open=((19, -3, 3, 2), (1, -4, 4, 2), (-15, -3, 12, -6), (-33, 0, 6, 3), (-24, 4, 0, -6, 9)), unfurl=((12, 0, 3, 2), (2, -3, 6, 2), (-8, -1, 11, -5), (-20, 2, 9, 2), (-18, 6, 0, -4, 11)),
    flat=((-9, 0, 3, 3), (-5, 0, 5, 1), (0, 1, 8, -4), (9, 1, 7, 3), (-33, -12, -26, -9, -3)), soft=((-2, 10, 15, 8), (-4, 16, 20, 10), (-5, 21, 28, 9), (1, 27, 24, 16), (-7, -10, -12, 7, -4)), cup=((-5, 34, 29, 16), (-4, 35, 36, 16), (-3, 38, 42, 16), (7, 42, 42, 19), (9, -5, 9, 13, 16)),
    pinch=((-4, 49, 56, 32), (-1, 34, 45, 28), (-3, 30, 40, 16), (3, 22, 32, 14), (26, 16, 69, 23, 36)), grip=((14, 16, 14, 8), (0, 74, 84, 52), (2, 78, 86, 54), (8, 82, 86, 54), (22, 4, 35, 22, 28)), penhold=((22, 48, 62, 34), (4, 24, 22, 12), (2, 28, 26, 14), (6, 32, 30, 16), (24, 6, 45, 18, 26)),
    palm_ball=((3, 8, 8, 5), (0, 6, 8, 5), (-3, 9, 9, 5), (-7, 13, 11, 7), (-20, 0, -14, -2, 6)))
SEED['point'] = ((0, -2, 4, 2),) + SEED['fist'][1:4] + ((14, 4, 59, 46, 71),); SEED['v'] = ((14, -3, 4, 2), (-19, -4, 4, 1)) + SEED['fist'][2:4] + ((22, 4, 55, 50, 50),); SEED['thumbup'] = SEED['fist'][:4] + ((-24, 34, 4, -6, 9),)
def full(seed): return np.array([q for l, *b in seed[:4] for q in (l, l, l, *np.cumsum(b))] + list(seed[4]), float)

class Racket:
    """A handle (half width, half thickness, length) and a blade (radius, half thickness), in hand lengths; `at` the handle's middle, `along` toward the blade, `face` out of the forehand side."""
    size = dict(handle=(.080, .065, .57), blade=(.43, .032))
    def __init__(s, at, along, face, U, handle, blade): s.at, s.along = at, unit(along); s.face = unit(face - s.along * (face @ s.along)); s.M = np.stack([np.cross(s.face, s.along), s.face, s.along], 1); s.U = U; s.h = np.array(handle) * (1, 1, .5) * U; s.b = np.array(blade) * U
    def sd(s, X):
        q = (X - s.at) @ s.M; r = s.h[1] * .7; d = np.abs(q) - s.h + r; box = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - r
        e = np.stack([np.hypot(q[:, 0], q[:, 2] - s.h[2] - s.b[0] * .97) - s.b[0], np.abs(q[:, 1]) - s.b[1]], 1); return np.minimum(box, np.linalg.norm(np.maximum(e, 0), axis=1) + np.minimum(e.max(1), 0))
class Ball:
    size = dict(r=.115)
    def __init__(s, at, r, U): s.at, s.r, s.M = at, r * U, np.eye(3)
    def sd(s, X): return np.linalg.norm(X - s.at, axis=1) - s.r

def solve(B, mesh, holds=None):
    """Every named shape for this hand, and where what it holds lies in it: ({name: 29 angles}, {name: {at, along, face, size}}).
    What she can hold: `grip` a racket held shakehand (three fingers round the handle, the forefinger along the blade's back, the thumb on its face), `penhold` (thumb and forefinger meet in front of the handle, three fingers behind the blade), `pinch_ball` (a ball
    between the thumb and two fingers), `palm_ball` (a ball lying on the open palm, for a serve). holds = {name: sizes} in body heights changes what is held: grip=dict(handle=(half width, half thickness, length), blade=(radius, half thickness), lean=degrees between
    fingers and handle), pinch_ball=dict(r=...). Without it a real racket (28 x 23 x 100 mm, blade 150) and a real ball (40 mm) for a hand of 175 mm.
    The second dictionary goes into rig.json `holds`: at (the handle's or ball's middle), along (from the handle to the blade), face (out of the forehand side), as they lie at her LEFT hand in rest; held(C, 'R', 'grip') gives the matrix for the pose she is in."""
    H = Hand(B, mesh); K = Skin(H, mesh); U = H.L + sum(np.linalg.norm(q - p) for p, q in zip(H.j['Middle'], H.j['Middle'][1:])); S = {'rest': np.array([v for f in FI for v in H.rest(f)] + [0.] * 5)}; holds = holds or {}; R = H.r
    LO, HI = np.array([-35, -12, -6, -8] * 4 + [-40, -45, -40, -14, -10.]), np.array([35, 112, 118, 82] * 4 + [100, 60, 80, 70, 85.]); G = lambda x: np.array([q for i in range(4) for q in (x[4 * i],) * 3 + tuple(np.cumsum(x[4 * i + 1:4 * i + 4]))] + list(x[16:21]))      # 21 numbers a person thinks in -> 29 angles
    seed = lambda n: np.array([v for r in SEED[n] for v in r], float); plane = lambda P: (P - H.w) @ H.pal
    def side(J, tight=1., last=1.):
        """Neighbours side by side: they touch and do not cross."""
        c = 0.
        for f, g in zip(FI, FI[1:]):
            for k in (1, 2, 3): d = (J[f][k] - J[g][k]) @ H.a / (R[f] + R[g]) - .97; c += (d * d if d > 0 else 6 * d * d) * (1. if k < 3 else .5) * (last if g == 'Little' else 1.)
        return c * tight
    def lows(X, f):
        """How deep a bent finger's tip lies in the palm's plane, in hand lengths (below 0: in it)."""
        return (plane(X[K.at[f][2]]).min() - H.floor) / U
    def fit(x, free, cost, step=9., closing=False):
        """Only the numbers `free` move; each pays for leaving the shape it started from."""
        x = np.array(x, float); free = list(free); z0 = x[free].copy(); stay = np.array([12. if i == 12 else 5. if i % 4 == 0 else (6. if len(free) > 12 else 1.5) if i > 12 else .7 for i in free]) if closing else np.where(np.array(free) == 12, 6., 1.)      # a fist closes by its bends; the little finger's lean is what rounds the outside of the hand
        def f(z): y = x.copy(); y[free] = z; return cost(y) + 1.6e-4 * float((stay * (z - z0) ** 2).sum())
        x[free] = down(f, z0, [step] * len(free), LO[free], HI[free]); return x
    def thumbs(X, near=-.004, deep=.008, w=6e3):
        sd, d = K.dent(X); return w * ((d / U - near) ** 2 + .6 * float((np.minimum(sd / U + deep, 0) ** 2).sum()))
    fingers, thumb = range(16), range(16, 21)
    # the closed fist: tips pressed into the palm, no light through it from the thumb's side, then the thumb laid across from outside
    def fist(y):
        X = K.pose(G(y)); c = side(K.J, .6, .2) + sum(3e3 * min(0., lows(X, f) + .025) ** 2 + 1.5e3 * max(0., lows(X, f) + .004) ** 2 for f in FI[:3] if lows(X, f) < .12)      # (the palm falls away under the little finger)
        for f in FI: P = K.J[f]; c += 8 * min(0., seg(P[0], P[1], P[2], P[3]) / (2 * R[f]) - .8) ** 2
        return c + 110. * (K.holes(X, H.a) + .5 * K.holes(X, unit(H.a + .35 * H.pal)))
    def lay(f, t):
        """The thumb rests on the closed fingers from outside, its tip over the middle bone of finger f."""
        def cost(y): X = K.pose(G(y)); a, b = K.J[f][1:3]; o = K.J[f].mean(0); m = a + (b - a) * t; n = unit((m - o) - unit(b - a) * ((m - o) @ unit(b - a))); return thumbs(X) + 45. * float(((K.J['Thumb'][3] - m - n * (R[f] + R['Thumb'] * .45)) ** 2).sum()) / U ** 2
        return cost
    F = fit(seed('fist'), fingers, fist, 7., True)
    for n, own, on in (('fist', (), ('Middle', .55)), ('point', (0,), ('Middle', .5)), ('v', (0, 1), ('Ring', .5)), ('thumbup', (), None)):
        y = F.copy(); y[16:] = seed(n)[16:]
        for i in own: y[4 * i:4 * i + 4] = seed(n)[4 * i:4 * i + 4]
        if own: y = fit(y, [i for i in range(4 * len(own), 16) if i % 4], fist, 9., True)        # with a finger gone the next ones close the hand by themselves
        S[n] = G(y if n == 'thumbup' else fit(y, thumb, lay(*on)))
    for n in ('flat', 'cup', 'soft', 'open', 'unfurl'):                    # fingers together (or apart) as they are meant, the thumb through nothing
        y = seed(n); tight = dict(flat=.8, cup=.15, soft=.04).get(n, 0)
        if tight: y = fit(y, [0, 4, 8, 12], lambda y: (K.pose(G(y)), side(K.J, tight))[1], 5.)
        S[n] = G(fit(y, thumb, (lambda y: thumbs(K.pose(G(y)), .003, .004)) if n == 'flat' else lambda y: 6e2 * float((np.minimum(K.dent(K.pose(G(y)))[0] / U + .006, 0) ** 2).sum()), 5.))
    def pinch(y): X = K.pose(G(y)); (p, u), (q, v) = K.pad(X, 'Thumb'), K.pad(X, 'Index'); return 2.5e3 * float(((p - q) ** 2).sum()) / U ** 2 + .35 * (1 + u @ v) + .15 * thumbs(X, deep=.008) + side(K.J, .05)
    N = fit(seed('pinch'), [0, 1, 2, 3, *thumb], pinch); S['pinch'] = G(N); SEED_ = {'pinch_ball': N + np.array([0, -8, -8, -4, -4, 6, 0, -4] + [0, 14, 12, 4] * 2 + [-8, 0, 0, -4, -6.])}; X = K.pose(G(SEED_['pinch_ball'])); middle = (K.pad(X, 'Thumb')[0] + .5 * K.pad(X, 'Index')[0] + .5 * K.pad(X, 'Middle')[0]) / 2
    # what she holds: fingers close until they touch it, none goes into it; the thing itself gives way a little
    def hold(n, make, touch, more=lambda X, th: 0., free=range(21), grow=((1.,),)):
        y0 = SEED_[n] if n in SEED_ else seed(n); free = list(free); z0 = np.r_[y0[free], 0, 0, 0]; V_ = np.arange(len(K.V))
        def cost(z):
            y = y0.copy(); y[free] = z[:-3]; X = K.pose(G(y)); th = thick(make(z[-3:] * .004 * U)); sd = th.sd(X) / U; c = 2.5e3 * float((np.minimum(sd + .006, 0) ** 2).sum()) / 2
            for f, ks in touch: c += 2.5e3 * float(np.maximum(min(sd[K.at[f][k]].min() for k in ks) - .001, 0) ** 2)
            return c + 1.5e3 * max(0., sd[K.palm].min()) ** 2 * (n in ('grip', 'palm_ball')) + side(K.J, .25) + 4e2 * float((np.minimum(K.dent(X)[0] / U + .008, 0) ** 2).sum()) + more(X, th) + 1.6e-4 * float(((z - z0) ** 2).sum())
        best = None
        for way in grow:                                                   # straight away, or round a handle that starts thin and swells (the fingers are round it before it is in their way): whichever ends better
            z = z0
            for g_ in way:
                def thick(th):
                    if g_ < 1: th.h = th.h * (g_, g_, 1)
                    return th
                z = down(cost, z, [9. if g_ == way[0] else 5.] * len(free) + [6.] * 3, np.r_[LO[free], [-30] * 3], np.r_[HI[free], [30] * 3])
            q = cost(z); best = (q, z) if best is None or q < best[0] else best
        z = best[1]
        y = y0.copy(); y[free] = z[:-3]; S[n] = G(y); th = make(z[-3:] * .004 * U); return th
    def out(n, th, own): held_[n] = dict(**{k: [round(float(q), 5) for q in v] for k, v in (('at', th.at), ('along', th.M[:, 2]), ('face', th.M[:, 1]))}, size={k: [round(float(q * U), 5) for q in np.atleast_1d(v)] for k, v in own.items()})
    held_ = {}; given = lambda n, kind: {k: tuple(np.atleast_1d(holds[n][k]) / U) if k in holds.get(n, {}) else np.atleast_1d(v) for k, v in kind.size.items()}; at = lambda x, y, z: H.w + (H.m * x + H.a * y + H.pal * z) * U; fl = H.floor / U; ix = H.j['Index'][0]; iy = (ix - H.w) @ H.a / U
    behind = lambda X, th, fs: sum(max(0., ((X[np.r_[K.at[f][1], K.at[f][2]]] - th.at) @ th.face).max() + th.b[1]) ** 2 for f in fs) / U ** 2      # these fingers lie at the blade's back
    def grip(X, th):                                                       # the thumb on the blade's face, the three fingertips round to the front of the handle
        front = sum(min(0., ((K.pad(X, f)[0] - th.at) @ th.face - th.h[1] * .5) / U) ** 2 for f in FI[1:]) + behind(X, th, FI[:1]); return 60. * float(((K.pad(X, 'Thumb')[0] - th.at - th.M @ (0, th.h[1], th.h[2] * .95)) ** 2).sum()) / U ** 2 + 400. * front
    q = given('grip', Racket); l = math.radians(holds.get('grip', {}).get('lean', 60)); u = H.m * math.cos(l) + H.a * math.sin(l)
    out('grip', hold('grip', lambda o: Racket(at(.45, 0, fl + q['handle'][1]) + H.pal * o[2] + H.m * o[0], u, H.pal, U, **q), [('Middle', (1,)), ('Middle', (2,)), ('Ring', (1,)), ('Ring', (2,)), ('Little', (1, 2)), ('Index', (1, 2)), ('Thumb', (2,))], grip, grow=((1.,), (.4, .75, 1.))), q)
    q = given('penhold', Racket); u = H.toward(-10, 31); n_ = H.toward(0, 121)
    sx_ = 1. if np.cross(n_, u) @ H.a > 0 else -1.
    def pen(X, th): return sum(60. * float(((K.pad(X, f)[0] - th.at - th.M @ (sx * sx_ * th.h[0] * .55, th.h[1], th.h[2] * .95)) ** 2).sum()) / U ** 2 for f, sx in (('Thumb', 1), ('Index', -1))) + 700. * behind(X, th, FI[1:])
    out('penhold', hold('penhold', lambda o: Racket(at(.48, iy + R['Index'] / U + q['handle'][0] * .9, .05) + o @ np.stack([H.m, H.a, H.pal]), u, n_, U, **q), [('Index', (2,)), ('Thumb', (2,)), ('Middle', (1, 2)), ('Ring', (1, 2))], pen), q)
    q = given('pinch_ball', Ball); T3 = ('Thumb', 'Index', 'Middle')
    def between(X, th):                                                    # the thumb across from the two fingers, all three with their soft side on the ball
        p = [K.pad(X, f) for f in T3]; c = [unit(o - th.at) for o, _ in p]; return 1.2 * float(((c[0] + unit(c[1] + c[2])) ** 2).sum()) + .6 * sum(1 + float(q @ n) for q, (_, n) in zip(c, p)) + 40. * sum((np.linalg.norm(o - th.at) - th.r) ** 2 for o, _ in p) / U ** 2
    out('pinch_ball', hold('pinch_ball', lambda o: Ball(middle + o @ np.stack([H.m, H.a, H.pal]), q['r'][0], U), [('Index', (2,)), ('Middle', (2,)), ('Thumb', (2,))], between), q)
    q = given('palm_ball', Ball); out('palm_ball', hold('palm_ball', lambda o: Ball(at(.42, 0, fl + q['r'][0]) + H.pal * o[2], q['r'][0], U), [], free=[1, 5, 9, 13]), q)
    return {**{n: [round(float(v), 2) for v in x] for n, x in S.items()}, 'fat': [round(H.fat, 3)]}, held_
def facts(B, mesh, T, holds):
    """What can be measured about her shapes, a line each: light through a closed hand, how deep the thumb lies in a finger, whether what she holds is touched and not pierced (thousandths of the hand's length). Past the limits it says LOOK."""
    H = Hand(B, mesh); K = Skin(H, mesh); H.fat = T.get('fat', [H.fat])[0]; U = H.L + sum(np.linalg.norm(q - p) for p, q in zip(H.j['Middle'], H.j['Middle'][1:])); out = []
    for n, x in T.items():
        if n in ('fat', 'rest'): continue
        X = K.pose(np.array(x)); sd, d = K.dent(X); q = []; bad = False
        if n in ('fist', 'point', 'v'): h = 100 * K.holes(X, H.a, 70); q.append(f'light through it {h:.1f}%'); bad |= h > 1.
        deep = max(0., -sd.min() / U * 1000); q.append(f'thumb {deep:.0f} deep in the hand'); bad |= deep > 40
        if n in (holds or {}):
            h = holds[n]; z = {k: v for k, v in h['size'].items()}; A_ = lambda k: np.array(h[k]); th = Ball(A_('at'), z['r'][0], 1.) if 'r' in z else Racket(A_('at'), A_('along'), A_('face'), 1., z['handle'], z['blade']); s_ = th.sd(X) / U * 1000
            gap = {f: round(max(0., float(min(s_[i] for k in (1, 2) for i in K.at[f][k])))) for f in ('Thumb',) + FI}; q.append(f'{max(0., -s_.min()):.0f} deep in what she holds, off it: ' + ' '.join(f'{f.lower()} {g}' for f, g in gap.items())); bad |= s_.min() < -30
        out.append(f"{'LOOK ' if bad else ''}{n}: " + ', '.join(q))
    return out
def mine(T, own):
    """Shapes set by eye, over the solved ones: ANIM = dict(hands=dict(fist=dict(Index=(lean, b1, b2, b3), Thumb=(across, to the fingers, twist, j1, j2)))) in clips.py; the bends joint by joint."""
    for n, d in (own or {}).items():
        x = list(T.get(n, T['soft']))
        for f, v in d.items():
            if f == 'Thumb': x[24:29] = list(v)
            else: i = 6 * FI.index(f); x[i:i + 6] = [v[0]] * 3 + [v[1], v[1] + v[2], v[1] + v[2] + v[3]]
        T[n] = x
def ready(C):
    """The shapes of a character rigged before there were any."""
    import bpy
    m = [o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith('hand') and sum(v.co.x for v in o.data.vertices) > 0]; C.RIGI['shapes'], C.RIGI['holds'] = solve(C.B, m[0]) if m and 'leftThumbMetacarpal' in C.B else ({}, {}); return C.RIGI['shapes']

def tuck(B, mesh, cuff):
    """The thumb in a cuff that holds the hand (a knitted sleeve over half of it): along the palm inside it, tip out at the opening beside the fingers. Spread, as a hand is modelled, it stood out through the knit in every frame.
    cuff: its points at rest, on her left (the right hand's mirrored). -> the thumb's five numbers, or None where the cuff ends before the thumb begins."""
    H = Hand(B, mesh); X = np.array(cuff) - H.w; u = X @ H.m; rt = H.r['Thumb'] * .9; u0, u1 = u.min(), u.max(); c = X.mean(0); c = c - H.m * (c @ H.m); q = X - c - u[:, None] * H.m; R = np.linalg.norm(q, axis=1); q = q / R[:, None]; t = np.linspace(0, 1, 6)[:, None]
    def inside(P):
        """How far the thumb stands out of the cuff, point by point along it."""
        S = np.vstack([a + (b - a) * t for a, b in zip(P, P[1:])]) - H.w; v = S @ H.m; r = S - c - v[:, None] * H.m; l = np.linalg.norm(r, axis=1); n = r / np.maximum(l, 1e-6)[:, None]; near = np.where(n @ q.T > .85, 0, 9.) + np.abs(np.clip(v, u0, u1)[:, None] - u[None]) * .5 + R[None]; return S + H.w, np.where(v < u1 + .3 * rt, l + rt - near.min(1), -1.)      # before the cuff too: there it would stand out through the slack sleeve
    if inside(H.thumb([0] * 5))[1].max() < .3 * rt: return None
    bars = [(H.w, H.j[f][0], H.floor) for f in FI] + [(a, b, H.r[f]) for f in FI[:2] for a, b in zip(H.j[f], H.j[f][1:])]
    def cost(x):
        S, o = inside(H.thumb(x)); S = S[3:]; k = 0.
        for a, b, r in bars: d = b - a; w = np.clip((S - a) @ d / (d @ d), 0, 1)[:, None]; k += float((np.maximum(0, r + rt * .8 - np.linalg.norm(S - a - w * d, axis=1)) ** 2).sum())
        return (3. * float((np.maximum(0, o + .1 * rt) ** 2).sum()) + k) / rt ** 2 + .15 * float(((np.array(x) / 60.) ** 2).sum())
    lim = np.array([70., 70., 50., 45., 50.]); best = min((down(cost, s, [14] * 5, -lim, lim) for s in ([0] * 5, [30, 20, 0, 0, 0], [-30, 20, 0, 0, 0], [30, -20, 0, 10, 10], [-30, -20, 0, 10, 10], [50, 0, 20, 0, 0])), key=cost); print(f'CUFF holds her thumb: it stood out {inside(H.thumb([0] * 5))[1].max() * 1000:.0f} mm, tucked in {max(0., inside(H.thumb(best))[1].max()) * 1000:.1f}, {np.round(best).astype(int).tolist()}'); return [round(float(v), 2) for v in best]

def held(C, sd, name):
    """Where the thing she holds in the shape `name` is now, armature space: a 4 x 4 matrix whose origin is the handle's (or ball's) middle, z along the handle toward the blade, y out of the forehand side. The right hand is the left one's mirror image."""
    h = C.RIGI['holds'][name]; z, y = np.array(h['along']), np.array(h['face']); M = Matrix(np.vstack([np.c_[np.stack([np.cross(y, z), y, z], 1), h['at']], [0, 0, 0, 1]]).tolist()); g = Matrix.Diagonal((-1, 1, 1, 1)); M = M if sd == 'L' else g @ M @ g
    b = C.SIDES[sd][0] + 'Hand'; return C.P[b].matrix @ C.B[b].matrix_local.inverted() @ M

def put(C, sd, v, curls, spread=0.):
    """The fingers of one hand: the named shapes as far as they are keyed (shapeL.fist 0..1), the keyed curls for the rest. curls: five of them (thumb first), already with everything keyed on top: 0 the hand as modelled, about 85 its own fist;
    between, fingers come together as they bend and the thumb goes the way of the fist."""
    nm, g = C.SIDES[sd]; T = C.RIGI.get('shapes'); T = ready(C) if T is None else T; P, B = C.P, C.B
    if not T:                                                              # no such hand: each finger about its own axis
        for i, f in enumerate(('Thumb',) + FI):
            for j, sg in enumerate(TH if f == 'Thumb' else SG):
                if curls[i]: C.rot(C.arm, nm + f + sg, 'lx', -curls[i] * (.4 if f == 'Thumb' and j == 0 else .8 if j == 2 else 1))
            if spread and i: C.rot(C.arm, nm + f + SG[0], 'lz', spread * (2.5 - i) * .5 * g)
        return
    H = hand_of(B); fist, rest = np.array(T['fist']), np.array(T['rest']); x = rest.copy()
    for i in range(4): u = min(1.1, max(-.2, curls[i + 1] / 85.)); x[6 * i:6 * i + 6] = rest[6 * i:6 * i + 6] + (fist[6 * i:6 * i + 6] - rest[6 * i:6 * i + 6]) * u; x[6 * i:6 * i + 3] += spread * (1.5 - i) * .5
    x[24:29] = fist[24:29] * min(1.1, max(-.25, curls[0] / 44.)); w = {n: max(0., v(f'shape{sd}.{n}')) for n in T if n != 'fat'}; s = sum(w.values())
    if s > 1e-4: k = min(1., s); x = x * (1 - k) + sum(np.array(T[n]) * (q / s) for n, q in w.items() if q > 0) * k
    if sd in (C.RIGI.get('tucked') or {}): k = min(1., sum(q for n, q in w.items() if n.startswith('hold_') or n in ('grip', 'penhold', 'pinch_ball', 'palm_ball'))); x[24:29] = x[24:29] * k + np.array(C.RIGI['tucked'][sd]) * (1 - k)      # the cuff has it, whatever the hand does, unless she holds something
    def lay(b, R):
        q = Matrix(R.tolist()).to_quaternion(); q = q if g > 0 else Quaternion((q.w, q.x, -q.y, -q.z)); bn = B[b].matrix_local.to_3x3().to_quaternion(); P[b].rotation_quaternion = bn.inverted() @ q @ bn      # the right hand is the left one's mirror image
    for i, f in enumerate(FI):
        for k, R in zip(SG, H.turns(f, x[6 * i:6 * i + 6])): lay(nm + f + k, R)
        P[nm + f + SG[0]].scale = (swell(T['fat'][0], x[6 * i + 4]),) * 3
    for k, R in zip(TH, H.thumb_turns(x[24:29])): lay(nm + 'Thumb' + k, R)
_H = {}
def hand_of(B):
    k = B['leftHand'].as_pointer()
    if k not in _H: _H[k] = Hand(B)
    return _H[k]
