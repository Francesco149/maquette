"""The shapes of a hand, solved for this hand: how far its fingers bend until their tips lie in the palm, how they close up side by side, where the thumb lies across them.
Angles taken over from another hand make a claw: short fingers do not reach, fingers spread at rest stay spread and curl each in a plane of its own, and a thumb bent only in its own plane sticks straight out of the fist.
rig.py calls solve() once a character (into rig.json `shapes`); clip.py and library.py pose by put(). Look at them: ./mq.sh hands.
A shape says where each bone of a finger points, in the hand's own frame: lean (toward the thumb, degrees) and bend (0 along the hand, 90 straight out of the palm) of its three bones; and the thumb: across the palm, toward the
fingers, twist, its two joints. `rest` is the hand as it was modelled."""
import math
import numpy as np
from mathutils import Quaternion, Vector, Matrix
FI = ('Index', 'Middle', 'Ring', 'Little'); SG = ('Proximal', 'Intermediate', 'Distal'); TH = ('Metacarpal', 'Proximal', 'Distal')
NAMES = ('fist', 'point', 'v', 'pinch', 'flat', 'open', 'cup', 'soft', 'thumbup')
unit = lambda v: v / max(np.linalg.norm(v), 1e-9)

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
        n = s.pal - d * (s.pal @ d); b = math.degrees(math.atan2(d @ s.pal, d @ s.m)); n = -math.sin(math.radians(b)) * s.m + math.cos(math.radians(b)) * s.pal; n = unit(n - d * (n @ d)); return np.stack([d, n, np.cross(d, n)], 1)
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
        if step.max() < .3: break
    return x

def solve(B, mesh=None):
    """Every named shape for this hand: {name: 29 angles}."""
    H = Hand(B, mesh); L = H.L; plane = lambda P: (P - H.w) @ H.pal; R0 = {f: H.rest(f) for f in FI}; full = lambda lean, b: [lean] * 3 + list(np.cumsum(b))
    def close(bend, tight=1.):
        """These bends (a joint each), the fingers brought together until neighbours touch; a tip that would go into the palm stops on it."""
        out = {}
        for f in FI:
            b = np.array(bend[f], float)
            for _ in range(40):
                P = H.finger(f, full(0, b))
                if min(plane(P[2]), plane(P[3])) >= H.floor + .8 * H.r[f] or b[1] < 20: break
                b *= (.99, .975, .955)
            out[f] = b
        def cost(x):
            P = [H.finger(f, full(x[i], out[f])) for i, f in enumerate(FI)]; c = 0.
            for i in range(3):
                for k in (1, 2, 3): d = (P[i][k] - P[i + 1][k]) @ H.a / (H.r[FI[i]] + H.r[FI[i + 1]]) - .97; c += (d * d if d > 0 else 6 * d * d) * (1. if k < 3 else .5)      # side by side, in their order
            return c * tight + 3e-5 * float(x @ x) + 6e-5 * x[1] ** 2
        x = down(cost, [0.] * 4, [8] * 4, [-30] * 4, [30] * 4); return {f: full(float(x[i]), out[f]) for i, f in enumerate(FI)}
    def outer(P, k): u = unit(P[k + 1] - P[k]); n = P[k:k + 2].mean(0) - P.mean(0); n = n - u * (n @ u) - H.a * (n @ H.a); return unit(n)      # the outside of a bent finger at bone k
    over = lambda F, f, k, t, out=1.: (lambda P: P[k] + (P[k + 1] - P[k]) * t + outer(P, k) * (H.r[f] + H.r['Thumb']) * out)(H.finger(f, F[f]))
    def lay(F, aim, start=(40, 10, 0, 20, 20), reach=1.):
        """The thumb, its pad on `aim` (a point), going through no finger and not into the palm."""
        Q = {f: H.finger(f, F[f]) for f in FI}; rt = H.r['Thumb']
        def cost(x):
            P = H.thumb(x); c = reach * (np.linalg.norm(P[3] - aim) / L) ** 2 * 40
            for f in FI:
                for k in (0, 1, 2):
                    for q in (1, 2): d = seg(P[q], P[q + 1], Q[f][k], Q[f][k + 1]) / (rt + H.r[f]) - .95; c += 14 * d * d if d < 0 else 0.
            for q in (1, 2, 3): d = (plane(P[q]) - H.floor - .5 * rt) / L; c += 60 * d * d if d < 0 and (P[q] - H.w) @ H.a < .45 * L else 0.
            return c + 1.2e-5 * (x[0] ** 2 * .4 + x[1] ** 2 * .5 + x[2] ** 2 + (x[3] - 18) ** 2 + (x[4] - 22) ** 2)
        lo, hi = (-25, -45, -60, -12, -8), (110, 60, 60, 65, 80); best = min((down(cost, s_, [16, 12, 14, 12, 12], lo, hi) for s_ in (start, (70, 0, 20, 30, 30), (30, 25, -20, 10, 30), (60, -25, 0, 40, 20), (85, 10, 0, 10, 45))), key=cost); return [float(v) for v in best]
    fist = {f: (82, 96, 60) for f in FI}; S = {'rest': dict(R0, Thumb=[0.] * 5)}; straight = lambda lean: full(lean, (2, 4, 3))
    F = close(fist); S['fist'] = dict(F, Thumb=lay(F, over(F, 'Index', 1, .9) * .5 + over(F, 'Middle', 1, .5) * .5))
    G = dict(F, Index=straight(2)); S['point'] = dict(G, Thumb=lay(G, over(G, 'Middle', 1, .5)))
    G = dict(F, Index=straight(13), Middle=straight(-11)); S['v'] = dict(G, Thumb=lay(G, over(G, 'Ring', 1, .4)))
    S['thumbup'] = dict(F, Thumb=lay(F, H.j['Thumb'][0] + unit(H.a + H.m * .3 + H.pal * .1) * np.linalg.norm(H.j['Thumb'][3] - H.j['Thumb'][0]), start=(0, -10, 0, 0, 0)))
    C = close({'Index': (50, 58, 30), 'Middle': (40, 44, 24), 'Ring': (33, 38, 20), 'Little': (28, 34, 18)}, .5); P = H.finger('Index', C['Index']); S['pinch'] = dict(C, Thumb=lay(C, P[3] + unit(P[0] - P[3]) * (H.r['Index'] + H.r['Thumb']) * .9, start=(45, 20, 0, 10, 25), reach=3.))
    C = close({f: (32, 34, 22) for f in FI}); P = H.finger('Index', C['Index']); S['cup'] = dict(C, Thumb=lay(C, P[1] + H.pal * .25 * L + H.a * .16 * L, start=(35, 15, 0, 10, 15), reach=.5))
    C = close({f: (2, 5, 3) for f in FI}); P = H.finger('Index', C['Index']); S['flat'] = dict(C, Thumb=lay(C, P[1] + H.a * (H.r['Index'] + H.r['Thumb']) * 1.15 + H.pal * .06 * L, start=(0, 15, 0, 5, 5)))
    S['open'] = {**{f: straight((16, 4, -9, -22)[i]) for i, f in enumerate(FI)}, 'Thumb': [0., 0., 0., -4., 0.]}
    C = close({'Index': (12, 17, 10), 'Middle': (18, 22, 13), 'Ring': (23, 26, 15), 'Little': (26, 28, 16)}, .25); P = H.finger('Index', C['Index']); S['soft'] = dict(C, Thumb=lay(C, P[1] + H.pal * .28 * L + H.a * .32 * L, start=(20, 10, 0, 8, 10), reach=.4))
    return {**{n: flat(d) for n, d in S.items()}, 'fat': [round(H.fat, 3)]}
def flat(d): return [round(float(v), 2) for f in FI for v in d[f]] + [round(float(v), 2) for v in d['Thumb']]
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
    m = [o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith('hand') and sum(v.co.x for v in o.data.vertices) > 0]; C.RIGI['shapes'] = solve(C.B, m[0] if m else None) if 'leftThumbMetacarpal' in C.B else {}; return C.RIGI['shapes']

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
