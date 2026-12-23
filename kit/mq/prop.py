"""What she holds: a racket, a fan, a slipper. A thing of its own, on a bone of its own under the hand, that a clip shows or hides (c.hold) and a film shows where her hand is, and how it is turned, better than any skin does.
In model.py, in the thing's own frame: the middle of the grip at 0, the handle up +z to the business end, the side her palm looks to at -y (shakehand: the forehand):
  racket('racket')                                          a table tennis racket, painted: a building block; or your own parts, then
  hold('slipper', [SOLE, STRAP], hand='R', grip='shake', plate=('slipper_sole', 'slipper_top'))
plate: two flat parts, the side of her palm first, that look unlike each other: what a film is read by (filmprop.py) and where a ball is hit (c.mark). rig.py lays the thing into her hand and closes her fingers on it (rig()): the hand's shape hold_NAME."""
import math
import numpy as np
A = np.array; API = ['racket', 'ball', 'hold']; HELD = {}
GRIP = dict(shake=(25., 0., .95), fan=(8., 0., .9), hammer=(0., 0., .95), pen=(78., 0., .75), palm=(0., 0., .55)); SAME = dict(shake='grip', pen='penhold', palm='palm_ball')      # how the handle lies in the hand: from across the palm (0, up past the thumb) toward along the fingers (90); turned about itself; how far along the palm (1: the knuckles). palm: it lies on the open hand. SAME: what hands.py calls that grip, when it has solved it

def hold(name, parts, hand='R', grip='shake', plate=None, colors=None):
    """These parts are one thing, held in that hand. grip: a name in GRIP, or its three numbers. colors: what its two plates are called in a film's text, when they must keep their own."""
    from mq import geom
    for p in parts: (geom.PARTS[p] if isinstance(p, str) else p).held = name
    nm = [p if isinstance(p, str) else p.name for p in parts]; HELD[name] = dict(parts=nm, hand=hand, how=grip if isinstance(grip, str) else '', grip=list(GRIP[grip] if isinstance(grip, str) else grip), plate=[p if isinstance(p, str) else p.name for p in plate or []], colors=colors); return HELD[name]

def capped(V, F, ring, up):
    """A flat end closed with quads round a middle point of its own (an even ring); up: the ring runs the way its outside looks."""
    c = len(V); V.append(tuple(np.mean([V[i] for i in ring], 0))); R = ring + ring[:1]; F += [[c, *(R[i:i + 3] if up else R[i:i + 3][::-1])] for i in range(0, len(ring), 2)]

def racket(name='racket', r=.080, handle=.10, thick=.0105, front='#d3283a', back='#26262e', wood='#deb478', hand='R', grip='shake', mat='cloth'):
    """A table tennis racket for a hand of a chibi's size (r: the blade's radius; a grown figure's is about .048): blade and handle, a rubber on either side."""
    from mq import geom, paint
    zc = handle * .52 + r * 1.02; n = 28; an = [2 * math.pi * i / n for i in range(n)]; R = lambda k, y: [(r * k * math.sin(a), y, zc - r * 1.05 * k * math.cos(a)) for a in an]; t = r * .075; uv = lambda V: [(v[0], v[2] + (0 if v[1] < 0 else 3 * r)) for v in V]
    V = R(.93, -t * .6) + R(1, -t * .5) + R(1, t * .5) + R(.93, t * .6); F = [[k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i] for k in range(3) for i in range(n)]; F = [f[::-1] for f in F]; capped(V, F, list(range(n)), True); capped(V, F, list(range(3 * n, 4 * n)), False)
    B = geom.Part(name, V, F, uv(V), mat); m = 10; H = []; G = []
    for z, w, d in ((-.48, 1.22, 1.1), (-.42, 1.3, 1.15), (-.1, 1., 1.), (.35, 1.05, 1.), (.52, 1.5, .85), (.70, 2.6, .5)): H += [(thick * w * math.cos(2 * math.pi * i / m), thick * d * .92 * math.sin(2 * math.pi * i / m), z * handle) for i in range(m)]
    G = [[k * m + i, k * m + (i + 1) % m, (k + 1) * m + (i + 1) % m, (k + 1) * m + i] for k in range(5) for i in range(m)]; capped(H, G, list(range(m)), False); capped(H, G, list(range(5 * m, 6 * m)), True); HD = geom.Part(name + '_grip', H, G, [(math.atan2(v[1], v[0]) * thick, v[2]) for v in H], mat); P = []
    for s, q, c in ((-1, '_front', front), (1, '_back', back)):          # a rubber: a plate with an edge, a finger wide short of the handle
        W = R(.955, s * t * .5) + R(.955, s * t * 1.5) + R(.90, s * t * 1.75); E = [[k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i] for k in range(2) for i in range(n)]; E = [f[::-s] for f in E]; capped(W, E, list(range(2 * n, 3 * n)), s < 0); p = geom.Part(name + q, W, E, uv(W), mat); paint.fill(p, c); P.append(p)
    paint.fill(B, wood); paint.fill(HD, wood); hold(name, [B, HD, *P], hand, grip, P); return B

def ball(name='ball', r=.024, color='#ffffff', hand='L', mat='cloth'):
    """A ball lying on her open palm, for a serve: c.hold('ball', end=20), c.mark('toss', 20), and from there it is the game's."""
    from mq import geom, paint
    n, m = 14, 8; V = [(0, 0, -r)] + [(r * math.sin(math.pi * j / m) * math.cos(2 * math.pi * i / n), r * math.sin(math.pi * j / m) * math.sin(2 * math.pi * i / n), -r * math.cos(math.pi * j / m)) for j in range(1, m) for i in range(n)] + [(0, 0, r)]; at = lambda j, i: 1 + (j - 1) * n + i % n; e = len(V) - 1
    F = [[0, at(1, i + 1), at(1, i)] for i in range(n)] + [[at(j, i), at(j, i + 1), at(j + 1, i + 1), at(j + 1, i)] for j in range(1, m - 1) for i in range(n)] + [[at(m - 1, i), at(m - 1, i + 1), e] for i in range(n)]; p = geom.Part(name, V, F, [(v[0] + (0 if v[1] < 0 else 2.2 * r), v[2]) for v in V], mat); paint.fill(p, color); hold(name, [p], hand, 'palm'); return p

# ------------------------------------------------------------ into her hand (rig.py)
def moments(V, F):
    """The middle of a flat part and how it spreads (its area's second moments): seen from anywhere, its picture has the same two, projected."""
    a = m = 0.; C = np.zeros((3, 3))
    for f in F:
        for i in range(1, len(f) - 1): p = V[[f[0], f[i], f[i + 1]]]; w = np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) / 2; c = p.mean(0); a += w; m = m + w * c; C += w * (p.T @ p + 9 * np.outer(c, c)) / 12
    m = m / a; return m, C / a - np.outer(m, m), a

def lay(H, info, V, F):
    """Where the thing lies in her left hand at rest, and that hand closed on it: (its frame, the hand's 29 angles)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mq.hands import FI, unit, seg, down
    ang, turn, along = info['grip']; a = math.radians(ang); z = unit(H.a * math.cos(a) + H.m * math.sin(a)); y = -unit(H.pal - z * (H.pal @ z)); t = math.radians(turn); y = y * math.cos(t) + np.cross(z, y) * math.sin(t); x = np.cross(y, z); T0 = BVHTree.FromPolygons(V.tolist(), F)
    o = Vector((0, 0, 0)); d = Vector(A([x, y, z]) @ -H.pal); h = T0.ray_cast(o + d * .2, -d)[0]; deep = h.length if h else .01      # how thick it is toward the palm, at the grip
    M = np.eye(4); M[:3, :3] = np.stack([x, y, z], 1); M[:3, 3] = H.w + H.m * H.L * along + H.pal * (H.floor + deep); R = M[:3, :3]; near = lambda p: (lambda q: ((Vector(q) - n[0]).length * (1 if (Vector(q) - n[0]).dot(n[1]) > 0 else -1)) if (n := T0.find_nearest(Vector(q)))[0] else 1.)(R.T @ (p - M[:3, 3]))
    def gap(P, r, k, ts=(.25, .6, 1.)): return [near(P[k] + (P[k + 1] - P[k]) * u) - r for u in ts]
    full = lambda x: [x[0]] * 3 + list(np.cumsum(x[1:])); S = {}
    for i, f in enumerate(FI):                                             # each finger closes until it lies on the thing, all along
        def cost(x):
            P = H.finger(f, full(x)); c = 2e-7 * ((x[0] - (3 - 2 * i)) ** 2 * 4 + (x[2] - x[1]) ** 2 * .3 + (x[3] - .6 * x[2]) ** 2)
            for k, w in ((0, .0), (1, 1.), (2, 1.6)):
                for g in gap(P, H.r[f], k): q = g / H.L; c += (12 * q * q if q < 0 else w * q * q)
            for q in P[2:]: e = ((q - H.w) @ H.pal - H.floor - .7 * H.r[f]) / H.L; c += 8 * e * e if e < 0 else 0.
            return c
        S[f] = min((down(cost, s, [6, 14, 14, 12], [-14, -5, 0, 0], [14, 95, 112, 75]) for s in ([0, 40, 50, 30], [0, 70, 80, 45], [0, 80, 40, 20], [0, 30, 90, 50])), key=cost)
    Q = {f: H.finger(f, full(S[f])) for f in FI}; rt = H.r['Thumb']; over = (Q['Index'][2] + Q['Middle'][2]) / 2
    def cost(x):
        P = H.thumb(x); c = .5 * (np.linalg.norm(P[3] - over) / H.L) ** 2 + 1.2e-6 * (x[0] ** 2 * .4 + x[1] ** 2 * .5 + x[2] ** 2 + (x[3] - 18) ** 2 + (x[4] - 22) ** 2)
        for k, w in ((1, .3), (2, 1.5)):
            for g in gap(P, rt, k): q = g / H.L; c += 12 * q * q if q < 0 else w * q * q
        for f in FI:
            for k in range(3):
                for q in (1, 2): e = seg(P[q], P[q + 1], Q[f][k], Q[f][k + 1]) / (rt + H.r[f]) - .95; c += 3 * e * e if e < 0 else 0.
        return c
    th = min((down(cost, s, [16, 12, 14, 12, 12], (-25, -45, -60, -12, -8), (110, 60, 60, 65, 80)) for s in ((40, 10, 0, 20, 20), (70, 0, 20, 30, 30), (30, 25, -20, 10, 30), (85, 10, 0, 10, 45), (10, 0, 0, 5, 5))), key=cost)
    tips = {f: min(min(gap(Q[f], H.r[f], k)) for k in (1, 2)) for f in FI} | {'Thumb': min(gap(H.thumb(th), rt, 2))}; return M, [round(float(v), 2) for f in FI for v in full(S[f])] + [round(float(v), 2) for v in th], {f: round(1000 * g, 1) for f, g in tips.items()}

def snug(H, K, M, V, F, shape, how):
    """The hand closed on the thing as it IS. hands.solve() knows a box and a disc; a thick cork handle or the heel of a slipper is neither, and fingers that found no blade stood in the air. Every finger lies on it with its last two bones, none goes in; the forefinger along a blade only if there is one under it;
    at the back of a penhold the fingers are curled. The thing may slip a tenth of a hand toward where it is held best, it does not turn. Returns (its frame, the 29 angles, how far each finger is from it in hand lengths)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mq.hands import FI, SEED, TH, down
    T = BVHTree.FromPolygons(V.tolist(), F); R, U = M[:3, :3], H.L + sum(np.linalg.norm(q - p) for p, q in zip(H.j['Middle'], H.j['Middle'][1:])); D = ('Thumb',) + FI; big = float(np.ptp(V, 0).max())
    def sd(P, o):
        out = []
        for q in (P - M[:3, 3] - o) @ R: c, n, _, d = T.find_nearest(Vector(q)); out.append(d if (Vector(q) - c).dot(n) > 0 else -d)
        return np.array(out) / U
    x0 = np.array(shape, float); bends = lambda x, i: [x[6 * i], x[6 * i + 3], x[6 * i + 4] - x[6 * i + 3], x[6 * i + 5] - x[6 * i + 4]]
    def lay_(x, i, y):
        x = np.array(x)
        if i < 0: x[24:29] = y
        else: x[6 * i:6 * i + 3] = y[0]; x[6 * i + 3:6 * i + 6] = np.cumsum(y[1:])
        return x
    at = {f: [np.concatenate([K.at[f][1], K.at[f][2]]), K.at[f][1], K.at[f][2]] for f in D}
    def off(x, o): X = K.pose(x); return {f: [float(sd(X[at[f][k]], o).min()) for k in (1, 2)] for f in D}
    def cost(x, o, f, y0, i):
        X = K.pose(x); a = sd(X[at[f][1]], o); b = sd(X[at[f][2]], o); c = 900 * max(0., b.min() - .004) ** 2 + 500 * max(0., a.min() - .01) ** 2 + 1200 * float((np.minimum(np.r_[a, b] + .012, 0) ** 2).sum()) / 3
        y = x[24:29] if i < 0 else np.array(bends(x, i)); c += 1.2e-5 * float(((y - y0) ** 2).sum())
        for g in D:                                                        # beside its neighbours, not through them
            if g != f:
                for p in (1, 2):
                    for q in (1, 2): e = float(np.linalg.norm((K.J[f][p] + K.J[f][p + 1] - K.J[g][q] - K.J[g][q + 1]) / 2)) / (H.r[f] + H.r[g]) - .85; c += 2. * min(0., e) ** 2
        return c
    def closed(o):
        x = x0.copy(); tot = 0.
        for i, f in [(1, 'Middle'), (2, 'Ring'), (3, 'Little'), (0, 'Index'), (-1, 'Thumb')]:
            now = off(x, o)[f]; y = np.array(x[24:29]) if i < 0 else np.array(bends(x, i)); lo, hi = ((-40, -45, -40, -14, -10), (100, 60, 80, 70, 85)) if i < 0 else ((-22, -12, -5, -5), (24, 100, 112, 78)); S = [y]
            if i < 0: S += [np.array(s, float) for s in ((40, 10, 0, 20, 20), (70, 0, 20, 30, 30), (20, 20, 40, 15, 20))]
            elif how == 'pen' and i > 0: S = [np.array((y[0], 58., 74., 40.)), np.array((y[0], 80., 60., 30.)), np.array((y[0], 35., 85., 50.))]
            elif max(now) > .035: S += [np.array((x[6] if i == 0 else y[0], *s), float) for s in ((25, 55, 35), (55, 70, 40), (75, 85, 45), (10, 80, 60))]
            best = min((down(lambda q: cost(lay_(x, i, q), o, f, s, i), s, [8.] * len(s), lo, hi, 25) for s in S), key=lambda q: cost(lay_(x, i, q), o, f, S[0], i)); x = lay_(x, i, best); tot += cost(x, o, f, best, i)
        return tot, x
    ax = np.stack([H.m, H.a, H.pal]); o = np.zeros(3); best = closed(o); step = .06
    for _ in range(2):                                                     # and the thing itself a little this way or that
        for d in [s * a for a in ax for s in (1, -1)]:
            q = o + d * step * U
            if np.linalg.norm(q) > .13 * U or best[0] < .02: continue
            if float(sd(H.w + np.outer(np.linspace(.3, .9, 5), H.m * H.L) + H.pal * H.floor * .6, q).min()) < 0: continue      # not into the palm
            c = closed(q)
            if c[0] < best[0] * .9: best, o = c, q
        step *= .5
    M = M.copy(); g = {f: max(v) for f, v in off(best[1], o).items()}; M[:3, 3] += o; return M, [round(float(v), 2) for v in best[1]], {f: round(v, 3) for f, v in g.items()}

def sizes(HI):
    """How big her own racket is, as hands.solve() wants it: handle (half width, half thickness, length) and blade (radius, half thickness), read off the parts in their own frame. One size a grip: the first thing held that way."""
    import bpy
    out = {}
    for I in HI.values():
        how = SAME.get(I.get('how')); X = [A(o.data.vertices[i].co) * (1 - t) + A(o.data.vertices[j].co) * t for o in (bpy.data.objects[n] for n in I['parts']) for i, j in (e.vertices for e in o.data.edges) for t in (0, .25, .5, .75)]; X = np.abs(np.array(X)) * [1, 1, 0] + np.array(X) * [0, 0, 1]
        if not how or how in out: continue
        if how == 'palm_ball': out[how] = dict(r=float(X[:, 2].max())); continue
        h = -X[:, 2].min(); on = np.abs(X[:, 2]) < .6 * h; off = X[:, 2] > h * 1.4
        if h > 0 and on.any() and off.any(): out[how] = dict(handle=(float(X[on, 0].max()), float(X[on, 1].max()), float(2 * h)), blade=(float(X[off, 0].max()), float(np.percentile(X[off, 1], 95))))
    return out
def rig(arm, HI, hand_mesh, shapes, holds=None):
    """The held things of build.json (HI) onto her rig: a bone prop_NAME under the hand, the parts laid into it, the hand's shape hold_NAME. Returns what clip, film and check need to know of them. holds: grips hands.py has solved itself, {name: at, along, face} at her left hand."""
    import bpy
    from mathutils import Matrix
    from mq.hands import Hand, Skin
    out = {}
    for name, I in HI.items():
        obs = [bpy.data.objects[n] for n in I['parts']]; W = [A([v.co for v in o.data.vertices], float) for o in obs]; g = 1 if I['hand'] == 'L' else -1; s = A([g, 1, 1]); V = np.vstack(W) * s; F = []; k = 0
        for o, w in zip(obs, W): F += [[i + k for i in (p.vertices if g > 0 else reversed(p.vertices))] for p in o.data.polygons]; k += len(w)
        H = Hand(arm.data.bones, hand_mesh); q = (holds or {}).get(SAME.get(I.get('how')))
        if q: z, f = A(q['along'], float), A(q['face'], float); M = np.eye(4); M[:3, :3] = np.stack([np.cross(-f, z), -f, z], 1); M[:3, 3] = q['at']; (M, shape, gaps) = snug(H, Skin(H, hand_mesh), M, V, F, shapes[SAME[I['how']]], I['how'])
        elif I.get('how') == 'palm': M = np.eye(4); M[:3, :3] = np.stack([H.a, -H.pal, H.m], 1); M[:3, 3] = H.w + H.m * H.L * I['grip'][2] + H.pal * (H.floor - V[:, 1].min()); shape, gaps = list(shapes['soft']), {}
        else: M, shape, gaps = lay(H, I, V, F)
        S = np.diag([-1., 1, 1, 1]); M = M if g > 0 else S @ M @ S; shapes['hold_' + name] = shape; b = 'prop_' + name; pa = {'L': 'left', 'R': 'right'}[I['hand']] + 'Hand'
        bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT'); e = arm.data.edit_bones.new(b); e.head = M[:3, 3]; L = float(np.vstack(W)[:, 2].max()) * .6; e.tail = M[:3, 3] + M[:3, 2] * L; e.align_roll(tuple(-M[:3, 1])); e.parent = arm.data.edit_bones[pa]; e.use_deform = True; bpy.ops.object.mode_set(mode='OBJECT')
        for o in obs: o.data.transform(Matrix(M.tolist())); o.vertex_groups.clear(); o.vertex_groups.new(name=b).add(range(len(o.data.vertices)), 1., 'REPLACE'); o.modifiers.new('rig', 'ARMATURE').object = arm; o.parent = arm; o.hide_render = False; o.hide_set(False)
        J = dict(hand=I['hand'], how=I.get('how', ''), bone=b, parts=I['parts'], plate=I['plate'], colors=I['colors'], M=M.round(5).tolist(), gaps=gaps)
        if len(I['plate']) == 2:
            Q = [bpy.data.objects[n].data for n in I['plate']]; mm = []
            for q in Q: X = A([v.co for v in q.vertices], float); n_ = M[:3, 1]; fl = [list(p.vertices) for p in q.polygons if abs(A(p.normal) @ n_) > .8]; mm.append(moments(X, fl))
            J.update(mid=((mm[0][0] + mm[1][0]) / 2).round(5).tolist(), half=round(float(np.linalg.norm(mm[0][0] - mm[1][0]) / 2), 5), cov=((mm[0][1] + mm[1][1]) / 2).tolist(), area=round(float(mm[0][2]), 6), n=(-M[:3, 1]).round(5).tolist())      # at rest, in the room: middle, spread and the way its first plate looks
        out[name] = J; print(f'HELD {name}: in her {I["hand"]} hand, ' + ('each finger from it (shares of her hand; over .05: it stands off): ' + ', '.join(f'{f} {x:g}' for f, x in gaps.items()) if gaps else f'the shape {SAME.get(I.get("how"), "soft")}'))
    return out

# ------------------------------------------------------------ in a clip (clip.py)
def show(C, c, t):
    """The things this clip does not hold now are gone: a bone shrunk to nothing, which any engine plays."""
    for n, I in (C.RIGI.get('held') or {}).items():
        if not any(a <= t <= b for a, b in getattr(c, 'held', {}).get(n, [])): C.P[I['bone']].scale = (.001,) * 3
def place(C, I):
    """Where its middle is now and which way its first plate looks (without plates: the grip, the handle's way)."""
    from mathutils import Vector
    D = C.arm.matrix_world @ C.P[I['bone']].matrix @ C.B[I['bone']].matrix_local.inverted(); m = Vector(I.get('mid') or [r[3] for r in I['M'][:3]]); n = Vector(I.get('n') or [r[2] for r in I['M'][:3]]); return D @ m, (D.to_3x3() @ n).normalized()
def marks(C, c, f):
    """The moments named on this frame: name, frame, the held thing's middle and normal in her own space (feet at 0, she faces -y, heights)."""
    out = []; H = C.RIGI.get('held') or {}
    for n, at, what in getattr(c, 'marks', []):
        if round(at) != f: continue
        w = what or next((k for k in H if k in getattr(c, 'held', {})), None); o = dict(name=n, frame=f + 1, prop=w)
        if w in H: p, d = place(C, H[w]); o.update(at=[round(x, 4) for x in p], normal=[round(x, 4) for x in d])
        out.append(o)
    return out

# ------------------------------------------------------------ in a film (still.py)
INKS = {'red': (222, 40, 46), 'blue': (28, 84, 222), 'yellow': (246, 206, 26), 'green': (22, 168, 72), 'magenta': (226, 32, 168), 'orange': (246, 126, 22), 'violet': (122, 52, 210), 'turquoise': (12, 188, 196)}
def for_film(held, tmp, shoot):
    """Its two plates in the two strong colours that are furthest from everything else in the picture and from each other: a film can only be read by colours that are nowhere else on her. (hold(colors=('red', 'black')) keeps its own.)"""
    import bpy, os
    n, I = held; obs = [bpy.data.objects[q] for q in I['plate']]; J = dict(name=n, hand=I['hand'], plate=I['plate'])
    own = [k for k in I.get('colors') or [] if k in INKS or k == 'black']; own = own if len(set(own)) == 2 else []
    if I.get('colors') and not own: print('NOTE', n, 'colours', I['colors'], 'cannot be told apart in a film (known: ' + ' '.join([*INKS, 'black']) + '): two strong ones are taken for the film')
    if not own:
        for o in obs: o.hide_render = True
        p = tmp + '/ink.png'; shoot(p); im = bpy.data.images.load(p); a = A(im.pixels[:]).reshape(-1, 4)[::7, :3] * 255; bpy.data.images.remove(im); os.remove(p); hue = lambda c: (lambda q: q / max(np.linalg.norm(q), 40.) * min(1., np.linalg.norm(q) / 40.))(A([c[0] - .5 * c[1] - .5 * c[2], .866 * (c[1] - c[2])]))
        H_ = A([hue(c) for c in a[:: max(1, len(a) // 6000)]]); far = {k: float(np.percentile(np.linalg.norm(H_ - hue(c), axis=1), .4)) for k, c in INKS.items()}; x = max(((i, j) for i in INKS for j in INKS if i < j), key=lambda q: min(far[q[0]], far[q[1]]) + .35 * float(np.linalg.norm(hue(INKS[q[0]]) - hue(INKS[q[1]]))))
        for o, k in zip(obs, x):
            c = INKS[k]; m = bpy.data.materials.new('ink_' + k); im = bpy.data.images.new('ink_' + k, 4, 4); im.pixels = [*[v / 255 for v in c], 1.] * 16; t = m.node_tree.nodes.new('ShaderNodeTexImage') if m.node_tree else None
            if t: t.image = im; m.node_tree.nodes.active = t
            o.data.materials.clear(); o.data.materials.append(m); o.hide_render = False
        J.update(colors=list(x), rgb=[INKS[k] for k in x])
    else: J.update(colors=own, rgb=[INKS.get(k, (30, 30, 36)) for k in own])
    print('PROP', n, 'is', ' and '.join(J['colors']), 'in the film'); return J

# ------------------------------------------------------------ checked (anim_check.py)
def shown(K): return {n: I for n, I in (K.info.get('held') or {}).items() if K.P[I['bone']].scale.x > .5}
def cuts(K):
    """What she holds against what she is and wears: {thing: (how long the cut is, through what, where)}. The hand that holds it and its own arm and sleeve are its place."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    out = {}
    for n, I in shown(K).items():
        V, F, k = [], [], 0; g = 1 if I['hand'] == 'L' else -1; sd = '.' + I['hand']
        for q in I['parts']: v, _, f = K.posed(K.bpy.data.objects[q]); V.append(v); F += [tuple(i + k for i in x) for x in f]; k += len(v)
        V = np.vstack(V); T = BVHTree.FromPolygons(V.tolist(), F); lo, hi = V.min(0), V.max(0); best = (0., '', [])
        for o in K.meshes:
            c = K.cls.get(o.name)
            if not K.judged(o.name) or c == 'held' or c == 'sleeve' and o.name.endswith(sd) or o.name.startswith('hand') and o.name.endswith(sd): continue
            v, _, f = K.posed(o)
            if (v.max(0) < lo).any() or (v.min(0) > hi).any(): continue
            P_ = [v[list(f[j])].mean(0) for _, j in T.overlap(K.tree(o))]
            if o.name == 'body': w = [np.array(K.P[('left' if g > 0 else 'right') + b].head) for b in ('LowerArm', 'Hand')]; P_ = [p for p in P_ if np.linalg.norm(p - w[1]) > .05 and np.linalg.norm(p - w[0]) > .05]
            if len(P_) > 1: P_ = np.array(P_); L = float(np.linalg.norm(np.ptp(P_, 0))); best = max(best, (L, o.name, [Vector(p) for p in P_[:60]]), key=lambda x: x[0])
        if best[0]: out[n] = best
    return out
def grasp(K):
    """The fingers on it. A finger lies on it when its last two bones both do, within a twentieth of her hand (the tip alone, or a knuckle passing by, is no grip). Fewer than three, or one sunk in: a fault. One or two that stand off are said (~), with the finger's name."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    N = ('thumb', 'forefinger', 'middle finger', 'ring finger', 'little finger'); out = {}
    for n, I in shown(K).items():
        if I.get('how') == 'palm': continue                                 # it lies on the palm
        o = next((o for o in K.meshes if o.name == 'hand.' + I['hand']), None)
        if o is None: continue
        if o.name not in OWN: gi = {g.index: g.name for g in o.vertex_groups}; own = lambda b: next((2 * i + b.endswith('Distal') for i, f in enumerate(('Thumb', 'Index', 'Middle', 'Ring', 'Little')) if f in b and b.endswith(('Distal', 'Proximal' if i == 0 else 'Intermediate'))), -1); OWN[o.name] = A([own(gi[max(v.groups, key=lambda x: x.weight).group]) if v.groups else -1 for v in o.data.vertices])
        V, F, k = [], [], 0; sd = 'left' if I['hand'] == 'L' else 'right'; hand = sum(K.arm.data.bones[sd + b].length for b in ('Hand', 'MiddleProximal', 'MiddleIntermediate', 'MiddleDistal'))
        for q in I['parts']: v, _, f = K.posed(K.bpy.data.objects[q]); V.append(v); F += [tuple(i + k for i in x) for x in f]; k += len(v)
        T = BVHTree.FromPolygons(np.vstack(V).tolist(), F); H = K.posed(o)[0]; d = np.full(10, 9.)
        for i, w in enumerate(OWN[o.name]):
            if w >= 0 and (h := T.find_nearest(Vector(H[i]), .05))[0] is not None: q = Vector(H[i]) - h[0]; d[w] = min(d[w], q.length * (1 if q.dot(h[1]) > 0 else -1))
        far = d.reshape(5, 2).max(1) / hand; off = [N[i] for i in np.flatnonzero(far > .05)]
        if len(off) > 2: out[n] = f'only {5 - len(off)} fingers lie on it ({", ".join(off)} stand off)'
        elif d.min() < min(-.007, -.07 * hand): out[n] = f'the {N[int(d.argmin()) // 2]} sinks into it'
        elif off: out[n] = f'~{5 - len(off)} fingers lie on it, not the {" and the ".join(off)}'
    return out
OWN = {}

# ------------------------------------------------------------ out with the clip
def stamp(path, clips):
    """The named moments into a GLB: animations[i].extras.marks = [{name, frame, prop, at, normal}] (Blender's exporter drops them). `at` and `normal` as in anim.json: her space, z up, she faces -y; in the file's own axes that is (x, z, -y)."""
    import json, struct
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); hit = 0
    for a in J.get('animations', []):
        m = (clips.get(a['name']) or clips.get(a['name'].removesuffix('_lod')) or {}).get('marks')
        if m: a.setdefault('extras', {})['marks'] = m; hit += 1
    if not hit: return
    j = json.dumps(J, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4); rest = b[20 + n:]; open(path, 'wb').write(struct.pack('<4sII', b'glTF', 2, 20 + len(j) + len(rest)) + struct.pack('<I4s', len(j), b'JSON') + j + rest)
