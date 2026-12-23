"""An arm and a hand that need no session of their own: what two characters' worth of looking found, as numbers relative to her size, for any figure from 2.5 to 7 heads.
  ARM = arm(shoulder, elbow, wrist, heads=2.7)      rings for body(); body(arm=None, joints=...) does it by itself
  hand('hand.L', BODY)                              grows out of that arm: same twelve points, same slope, where the forearm points
  apart(BODY)                                       her texture: no two places on one texel (build.py calls it)
What was wrong before and is right here: the forearm is fullest a third below the elbow and tapers all the way; the wrist is round, not a ribbon; the heel of the hand is as deep as the wrist; the knuckles step down and in toward the little
finger; the thumb grows out of a ball. All of it is `heads`: a chibi's hand is short, round and thick, a full-size one is long in the palm and slim in the fingers."""
import numpy as np
from . import geom as G
A = G.A
FI = ('Index', 'Middle', 'Ring', 'Little')
def tall(heads): return float(np.clip((heads - 2.7) / 3.8, -.1, 1.1))      # 0 a chibi of 2.7 heads, 1 a figure of 6.5
def mix(a, b, t): return A(a) * (1 - t) + A(b) * t
def hand_size(heads): return .081 + .021 * tall(heads)                     # wrist to middle fingertip, in body heights
WRIST = ((.187, .180), (.143, .121))                                       # half width and half depth at the wrist, in hand lengths: (chibi, full size)

UPPER = [(.09, 1.60, 1.86), (.33, 1.44, 1.70), (.67, 1.25, 1.56), (.88, 1.10, 1.42), (1., 1.08, 1.37)]      # along the upper arm: how much thicker than the wrist, chibi and full size
FORE = [(.12, 1.155, 1.43), (.30, 1.25, 1.55), (.56, 1.19, 1.36), (.80, 1.085, 1.12), (.92, 1.025, 1.035), (1., 1., 1.)]
def upper(thigh, heads): return float(np.clip(1 + .35 * (thigh / .041 - 1) * np.clip(tall(heads) * 2, 0, 1), .9, 1.5))      # the upper arm goes with the thigh, a third as much: thigh = its half width and half depth halfway to the knee, their mean; .041 is a slender one's
def arm(shoulder, elbow, wrist, heads=2.7, wide=1.0, size=None, thigh=None):
    """HER LEFT arm as rings for body(), from the trunk outwards: the three joints (x, y, z), how many heads tall she is, `wide` how full the arm is above the wrist, size the hand's length if it is not the usual one,
    thigh how thick hers is halfway to the knee (a radius): a sleeve hides the upper arm, the thigh says how full it is."""
    S, E, W = (A(p)[:3] for p in (shoulder, elbow, wrist)); t = tall(heads); w, d = mix(*WRIST, t) * (size or hand_size(heads)); full = upper(thigh, heads) if thigh else 1.; out = []
    for up, P, Q, T in ((True, S, E, UPPER), (False, E, W, FORE)):
        f = G.table([(u, mix(a, b, t)) for u, a, b in T]); us = sorted([r[0] for r in T] + (([.5] if up else [.43, .68]) if t > .4 else []))      # a long limb needs a ring more to stay round
        for x in us:
            k = float(f(x)); k = 1 + (k - 1) * wide; c = P + (Q - P) * x; k *= 1 + (full - 1) * float(np.interp(x, (.7, 1.), (1., .5)) if up else np.interp(x, (0, .45), (.5, 0))); r = w * k; e = (w if up else w + (d - w) * x) * k; deep = 1.12 if up and x < .2 else 1.03      # as deep as wide; only the wrist of a full-size figure is a little flat
            out.append((c[0], c[1] - (0 if up else .05 * w * np.sin(np.pi * x)), c[2], r, e * deep, e * deep))
    return [tuple(float(v) for v in r) for r in out]

# ---- the hand's chart, in hand lengths: along the hand, across toward the thumb, out of its back. Four rings of twelve from the thumb's edge of the back round by the little finger to the palm.
PALM = A([[(.001, .167, .087), (.004, .099, .153), (.005, .003, .178), (.005, -.093, .157), (.004, -.162, .094), (.002, -.189, .006), (0, -.166, -.088), (-.003, -.098, -.152), (-.005, -.005, -.175), (-.005, .092, -.155), (-.004, .162, -.093), (-.002, .189, -.006)],
          [(.144, .171, .086), (.149, .103, .148), (.155, .005, .171), (.151, -.092, .150), (.148, -.167, .085), (.148, -.196, -.005), (.154, -.172, -.094), (.160, -.102, -.152), (.160, -.005, -.163), (.146, .098, -.172), (.128, .173, -.122), (.116, .199, -.016)],
          [(.358, .228, .082), (.346, .120, .137), (.333, -.002, .140), (.321, -.131, .114), (.296, -.210, .048), (.296, -.226, -.031), (.296, -.208, -.114), (.309, -.124, -.151), (.321, .005, -.142), (.333, .133, -.156), (.367, .223, -.136), (.412, .248, -.009)],
          [(.495, .233, .104), (.499, .125, .117), (.505, -.006, .096), (.465, -.136, .058), (.404, -.208, 0), (.383, -.226, -.071), (.404, -.193, -.134), (.456, -.122, -.124), (.489, .003, -.087), (.493, .138, -.069), (.490, .240, -.045), (.495, .257, .035)]])
WEB = A([(.520, .138, .042), (.525, -.002, .011), (.488, -.131, -.032)])
KNOTS = (0, .15, .36, .47, .58, .775, .89, .965, 1.); FLESH = [(5.35, 5.75), (5.1, 5.35), (5.0, 5.15), (4.8, 4.95), (4.45, 4.8), (4.25, 4.6), (3.2, 3.6), (1.35, 1.6)]      # a finger's stations from its root, three round the middle joint; half width and half depth there, in hundredths / 1.23
DIGIT = dict(Index=dict(root=(.506, .195, .040), tip=(.957, .267, .015), z=(.052, .037), k=.99, bow=.005), Middle=dict(root=(.519, .065, .026), tip=(1., .080, -.036), z=(.026, -.007), k=1.015, bow=.002),
             Ring=dict(root=(.500, -.064, .002), tip=(.946, -.081, -.091), z=(-.021, -.058), k=.96, bow=-.004), Little=dict(root=(.412, -.176, -.058), tip=(.874, -.243, -.149), z=(-.097, -.116), k=.86, bow=-.007))
FULL_TIP = dict(Index=.925, Middle=1., Ring=.940, Little=.800)             # how far each finger reaches at full size: less of a round fan than a chibi's
BALL = A([[(.358, .283, .036), (.242, .274, .063), (.202, .253, -.039), (.223, .256, -.168), (.333, .267, -.158), (.414, .283, -.047)], [(.402, .329, .003), (.315, .380, .008), (.275, .368, -.090), (.295, .330, -.180), (.375, .303, -.172), (.435, .302, -.076)]])      # the thumb's ball, two rings
THUMB = [(.380, .400, -.101, 6.19, 6.2), (.414, .440, -.111, 5.75, 6.0), (.453, .472, -.122, 5.25, 5.45), (.500, .494, -.131, 5.05, 5.45), (.535, .505, -.136, 4.55, 5.), (.565, .513, -.147, 3.35, 3.7), (.592, .519, -.154, 1.3, 1.5)]
SECTION = ((.55, .86), (-.55, .86), (-1, 0), (-.57, -.85), (.57, -.85), (1, 0))      # six points round a finger: a flatter nail side

def hand(name, wrist, aim=None, palm_up=None, size=None, heads=2.7, mat='body', texel=1.0, slim=1.0, thumb=1.0, finger=(1, 1, 1, 1)):
    """HER LEFT hand. wrist = the body (its arm ends where the hand begins: the two are fitted to each other), or a point (x, y, z). aim = where the fingers point (as the forearm does), palm_up = the normal of the BACK of the hand (up and a
    little forward), size = wrist to middle fingertip (by heads). slim: how thick the fingers are; thumb, finger = how long, against the usual. Four fingers and a thumb, 24 rings, all quads. It knows its own knuckles: the rig puts the bones there."""
    B = wrist if isinstance(wrist, G.Part) else None; J = B.joints if B else {}; W = A(J['wrist.L'][0] if B else wrist)[:3]; heads = getattr(B, 'heads', heads) if B else heads; t = tall(heads); size = size or hand_size(heads)
    a = A(aim) if aim is not None else W - A(J['elbow.L'][0]) if B else A((.78, -.02, -.63)); a = a / np.linalg.norm(a); u = A(palm_up if palm_up is not None else (.63, -.32, .78)); u = u - a * (a @ u); u /= np.linalg.norm(u); s = np.cross(a, u); s = -s if s[1] > 0 else s
    # her proportions: the chart is a chibi's; a full-size hand is narrower, flatter, longer in the palm
    w_, d_ = mix(*WRIST, t) / A(WRIST[0]); ky = lambda x: np.interp(x, (0, .15, .35, .5), (w_, mix(1, .73, t), mix(1, .78, t), mix(1, .80, t))); kz = lambda x: np.interp(x, (0, .15, .35, .5), (d_, mix(1, .68, t), mix(1, .72, t), mix(1, .72, t))); kx = float(mix(1, 1.045, t)); kw = float(mix(1, .70, t)) * slim / 100 / .81
    chart = lambda P: np.stack([P[:, 0] * kx, P[:, 1] * ky(P[:, 0]), P[:, 2] * kz(P[:, 0])], 1)
    V = [p for r in PALM for p in chart(r)] + list(chart(WEB)); UV = [(j / 12 * 1.3, p[0]) for r in PALM for j, p in enumerate(r)] + [((j + 1) / 12 * 1.3, .52) for j in range(3)]; F = []; H = {}; cut = {}      # cut: faces with texture corners of their own, where a ring closes and where a finger leaves the palm
    for i in range(3):
        for j in range(12):
            if i == 1 and j >= 10: continue                                # the thumb's hole
            k = (j + 1) % 12; F.append([12 * i + j, 12 * i + k, 12 * i + 12 + k, 12 * i + 12 + j])
            if j == 11: cut[frozenset(F[-1])] = {v: (UV[v][0] + 1.3 * (v % 12 == 0), UV[v][1]) for v in F[-1]}
    def ring_(c, d, w, h, side):
        n = A([0, 0, 1.]) - d * d[2]; n /= np.linalg.norm(n); q = np.cross(n, d) * side; return [c + q * x * w + n * y * h for x, y in SECTION]
    def grow(hole, rings, row):
        prev = hole; uv = lambda j, i: (.36 * row + j / 6 * .32, .62 + .065 * i)
        for i, r in enumerate(rings):
            cur = list(range(len(V), len(V) + 6)); V.extend(r); UV.extend(uv(j, i) for j in range(6))
            for j in range(6): k = (j + 1) % 6; F.append([prev[j], prev[k], cur[k], cur[j]]); cut[frozenset(F[-1])] = {prev[j]: uv(j, i - 1), prev[k]: uv(j + 1, i - 1), cur[k]: uv(j + 1, i), cur[j]: uv(j, i)}
            prev = cur
        for q in ((0, 1, 2, 5), (5, 2, 3, 4)): F.append([prev[j] for j in q]); cut[frozenset(F[-1])] = {prev[j]: (.36 * row + .16 + SECTION[j][0] * .04, .62 + .065 * len(rings) + SECTION[j][1] * .03) for j in q}
        return len(V) - 6 * len(rings)
    edge = [47, 48, 49, 50, 41]                                            # thumb's side, three webs, little side
    for i, f in enumerate(FI):
        D = DIGIT[f]; r = chart(A([D['root']]))[0]; tip = chart(A([D['tip']]))[0]; tip[0] = r[0] + (mix(D['tip'][0], FULL_TIP[f], t) - r[0]) * finger[i]; z1, z2 = (float(chart(A([(.5, 0, z)]))[0, 2]) for z in D['z']); T = A(KNOTS)
        C = np.stack([r[0] + (tip[0] - r[0]) * T, r[1] + (tip[1] - r[1]) * T + D['bow'] * np.sin(np.pi * T), G.table([(0, r[2]), (.47, z1), (.775, z2), (1, tip[2])])(T)], 1); d = np.gradient(C, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
        R = [ring_(C[k + 1], d[k + 1], w * D['k'] * kw, h * D['k'] * kw, 1) for k, (w, h) in enumerate(FLESH)]; hole = [36 + i, 37 + i, edge[i + 1], 45 - i, 46 - i, edge[i]]
        R[0] = [.55 * p + .45 * (.53 * V[h] + .47 * q) for p, h, q in zip(R[0], hole, R[1])]      # the skin rolls over the knuckle into the web
        if f == 'Little':                                                  # the outside of the hand turns down and in: no corner beside a fist
            for q, k in ((R[0], 1.), (R[1], .5)):
                for j, (y, z) in zip((1, 2, 3), ((.016, -.024), (.022, -.011), (.016, -.001))): q[j] = q[j] + A([0, y, z]) * k * ky(.5)
        o = grow(hole, R, i); at = lambda k: list(range(o + 6 * k, o + 6 * k + 6)); H[f] = [hole + at(0) + at(0), at(2), at(4), at(7)]
    for i in range(3):                                                     # the webs: rounded back into the palm, the knuckles standing over them
        o = 51 + 48 * i
        for j, k, l in ((o + 1, o + 48, 37 + i), (o + 3, o + 52, 45 - i)): V[l] = .82 * V[l] + .09 * (V[j] + V[k]); V[l][0] -= .009; V[l][2] += (.007, .005, .001)[i] if j == o + 1 else -.005
        for j, y in ((o + 2, .003), (o + 53, -.003)): V[j] = .72 * V[j] + .28 * V[48 + i]; V[j][1] += y
    base = chart(BALL.reshape(-1, 3)); root = base.mean(0); kt = thumb * float(mix(1, .97, t)); C = root + (A([r[:3] for r in THUMB]) * (1, float(ky(.4)), float(kz(.4))) - root) * kt; d = np.gradient(np.vstack([base[6:].mean(0), C]), axis=0)[1:]; d /= np.linalg.norm(d, axis=1)[:, None]
    o = grow([24, 12, 23, 22, 34, 35], [list(base[:6]), list(base[6:])] + [ring_(c, e, w * kw, h * kw, -1) for c, e, (_, _, _, w, h) in zip(C, d, THUMB)], 4); at = lambda k: list(range(o + 6 * k, o + 6 * k + 6)); H['Thumb'] = [[12, 22, 23], at(0) + at(1), at(4), at(8)]
    V = A(V) * size; p = G.Part(name, W + V @ np.stack([a, s, u]), F, A(UV) * size, mat, texel=texel); G._consistent(p); p.hinges = H; p.frame = dict(at=W, along=a, side=s, up=u, size=size); p.cut = {k: {v: A(c) * size for v, c in d.items()} for k, d in cut.items()}; p.wrist = list(range(12)); p.heads = heads
    if B: weld(B, p)
    return p

def weld(body, h):
    """The forearm runs into the hand: its last ring lies on the hand's first, and the one before continues the hand's slope."""
    for sx, m in (('.L', 1), ('.R', -1)):
        e = body.ends.get('arm' + sx)
        if e is None or len(e) != 12: continue                             # body(shoulder=...) leaves two rows open for an arm of twelve points
        e = A([body.kept[i] for i in e] if hasattr(body, 'kept') else e).astype(int); P = h.v * (m, 1, 1); q = min(((k * np.arange(12) + j) % 12 for k in (1, -1) for j in range(12)), key=lambda q: ((P[q] - body.v[e]) ** 2).sum())
        gap = np.linalg.norm(body.v[e].mean(0) - body.v[e - 12].mean(0)); slope = (P[q] - P[q + 12]) / np.linalg.norm(P[:12].mean(0) - P[12:24].mean(0)); body.v[e] = P[q]; body.v[e - 12] = .5 * body.v[e - 12] + .5 * (P[q] + slope * gap)

def apart(body, gap=.012):
    """The texture of a body(): the trunk's two halves side by side, each limb an island of its own, opened along its inner line; no place shares a texel with another, so paint that only one side has (or only the front of an arm)
    stays there. Which half a face belongs to is read off the rings, never off where it stands: a neck may lean over the middle. build.py does it by itself, unless the part has a `cut` of its own."""
    n = len(body.grid[0]); kept = getattr(body, 'kept', None); mid = {kept.get(i) if kept else i for i in body.ends['crotch']}; M = {}; F, uv = body.f, body.uv; limb = [any(uv[i, 1] >= 2 for i in q) for q in F]
    for r in body.grid:
        for j, i in enumerate(r):
            if i is not None: M[i] = 0 if j in (0, n // 2) else 1 if j < n // 2 else -1
    def grow(lab, faces, wall):                                        # labels run over shared edges (the list grows as it is read), never through a wall
        E = {}
        for k in faces:
            for a, b in zip(F[k], F[k][1:] + F[k][:1]):
                if not wall(a, b): E.setdefault(frozenset((a, b)), []).append(k)
        todo = [k for k in faces if lab[k]]
        for k in todo:
            for e in zip(F[k], F[k][1:] + F[k][:1]):
                for o in E.get(frozenset(e), ()):
                    if not lab[o]: lab[o] = lab[k]; todo.append(o)
    half = [int(np.sign(sum(M.get(i, 0) for i in q))) * (not l) for q, l in zip(F, limb)]; middle = lambda i: i in mid or M.get(i, 1) == 0; grow(half, range(len(F)), lambda a, b: middle(a) and middle(b))
    lo, hi = np.min([uv[q, 0].min() for q, l in zip(F, limb) if not l]), np.max([uv[q, 0].max() for q, l in zip(F, limb) if not l]); x = hi + gap; base = min(uv[i, 1] for q, l in zip(F, limb) if not l for i in q); cut = {frozenset(q): {i: A([uv[i, 0] if h > 0 else 2 * lo - gap - uv[i, 0], uv[i, 1]]) for i in q} for q, h, l in zip(F, half, limb) if not l}
    for leg in (True, False):
        for h in (1, -1):
            K = [k for k in range(len(F)) if limb[k] and half[k] == h and (max(uv[i, 0] for i in F[k] if uv[i, 1] >= 2) >= 1.2 - 1e-9) == leg]; U = {i: uv[i].copy() for k in K for i in F[k] if uv[i, 1] >= 2}
            if not K: continue
            first = min(u[1] for u in U.values()); u0, u1 = min(u[0] for u in U.values()), max(u[0] for u in U.values())
            for k in K:                                                # where the limb leaves the trunk: the rim lies in the limb's own chart, a face's length before its first ring
                for a, b in zip(F[k], F[k][1:] + F[k][:1]):
                    for a, b in ((a, b), (b, a)):
                        if uv[a, 1] < 2 <= uv[b, 1]: U[a] = A([uv[b, 0], first - np.linalg.norm(body.v[a] - body.v[b])])
            edge = lambda i: 0 if U[i][0] < u0 + 1e-7 else 1 if U[i][0] > u1 - 1e-7 else None; two = {k: 0 for k in K}; two[K[0]] = 1; grow(two, K, lambda a, b: edge(a) is not None and edge(a) == edge(b)); v0 = min(u[1] for u in U.values())
            for k in K: cut[frozenset(F[k])] = {i: A([x + (U[i][0] - u0 if two[k] else 2 * u1 - u0 - U[i][0]), base + U[i][1] - v0]) for i in F[k]}
            x += 2 * (u1 - u0) + gap
    body.cut = cut; return body
