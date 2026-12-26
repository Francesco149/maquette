"""Clips: the workspace's clips.py (and every clips/*.py after it, in the same names), keyed in channels, turned into baked animation.
  blender -b --disable-autoexec out/rig.blend -P mq/clip.py -- WORKSPACE CLIP      (./mq.sh anim: every clip in a process of its own, side by side)
Writes out/anim/CLIP.blend, CLIP.json (per frame data for anim_check.py) and CLIP.run (what the sleeves need to know): clips never touch each other's files or state. The wide sleeves are still stiff: fall.py lays them.
  ... -- WORKSPACE CLIP --lod   from CLIP.run the simple version, CLIP_lod (./mq.sh merge asks for it where it is missing)
  ... -- WORKSPACE --merge      (./mq.sh merge) puts every baked clip together: out/anim.blend, out/anim.glb (hair, sleeves and
skirt simulated and baked in), out/anim_lod.glb (the cloth only following the body: low-end devices, far away), out/anim.json.

Feet: `plant` says where and when a foot is on the ground; the heel strike, the roll over the toes, the swing to the next plant and
the hip height the legs can reach are worked out from the character's own sole and leg length (foot_goal). `contact` is the older way.

Per frame: channels from the keys (cubic, clamped at extremes, `drag` lag) -> forward pose -> hand IK -> planted feet
(contacts) -> arms pushed out of the body and head (the collision solve) -> skirt clears the legs -> springs -> keys;
then wide sleeves over the whole clip (fall.py, sleeve.py).
The channels and how to key them: ANIM.md."""
import bpy, sys, os, json, math, pickle
import numpy as np
from mathutils import Vector, Quaternion, Matrix
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import motion, sleeve, soft, yield_, steady, library, hands, prop, fall, armfacts, lies, mantle, slip, hems, crossed
from mq.motion import set_world, rest_dir, reset, rot

arm = bpy.data.objects['rig']; P = arm.pose.bones; B = arm.data.bones; RIGI = None
SIDES = {'L': ('left', 1), 'R': ('right', -1)}
class _NS:
    def __getattr__(s, k): return globals()[k]
NS = _NS()                                                                   # this file's names for library.py, whatever Blender calls it
FING = ['Thumb', 'Index', 'Middle', 'Ring', 'Little']
def upd(): bpy.context.view_layer.update()
def wpos(b, end='head'): return arm.matrix_world @ getattr(P[b], end)
def delta(b):
    """The bone's posed rotation relative to its rest, in world terms."""
    return (P[b].matrix.to_3x3() @ B[b].matrix_local.to_3x3().inverted()).to_quaternion()

# ------------------------------------------------------------ the clip language (what clips.py uses)
CLIPS = {}
class Clip:
    def __init__(s, name, frames, loop=False, travel=(0, 0, 0), fps=30):
        if name in CLIPS and name[0] != '_': raise TypeError(f"a clip called '{name}' is made twice: each moves.play or Clip is a clip of its own, and of two with one name only the last would play. Another reading's arm: moves.other(c, 'R', 'ITS_NAME', FROM, TO)")
        s.name, s.frames, s.loop, s.travel, s.fps = name, int(frames), loop, Vector(travel), fps
        s.keys = {}; s.drag = {}; s.ik = {}; s.contacts = {'L': [], 'R': []}; s.springs = {}; s.plants = {'L': [], 'R': []}; s.airs = []; s.layers = []; s.take = None; s.sleeves = {}; s.held = {}; s.marks = []; CLIPS[name] = s
    def key(s, frame, ch=None, ease='auto', root=None, **kw):
        ch = dict(ch or {}); ch.update({k.replace('__', '.'): v for k, v in kw.items()})
        if root is not None:
            for a, v in zip('xyz', root): ch['root.' + a] = v
        for k, v in ch.items(): s.keys.setdefault(k, {})[float(frame)] = (float(v), ease)
        s.soft = {}; return s
    def hand_ik(s, side, ref='chest'): s.ik[side] = ref; return s
    def hold(s, name, start=None, end=None, ease=6):
        """She holds that thing (model.py, prop.py), her fingers closed on it, from frame start to end (default: all through); in a clip that does not say so it is not there."""
        h = (RIGI.get('held') or {}).get(name)
        if not h: raise TypeError(f'nothing called {name} is on her rig (hold() in model.py, then ./mq.sh rig); there is: {sorted(RIGI.get("held") or {})}')
        a, b = -1e6 if start is None else start, 1e6 if end is None else end; s.held.setdefault(name, []).append((a, b)); setattr(s.take, 'holds', True) if s.take else None; k = f"shape{h['hand']}.hold_{name}"
        for f, w in ((max(a - ease, -1), 0. if start is not None else 1.), (max(a, 0), 1.), (min(b, s.frames), 1.), (min(b + ease, s.frames + 1), 0. if end is not None else 1.)): s.key(f, {k: w})
        return s
    def mark(s, name, frame, prop=None):
        """A moment with a name ('hit', 'toss', 'step'): goes out with the clip (anim.json `marks`, the GLB's animation extras), with where the held thing's middle is then and which way it looks."""
        s.marks.append((name, float(frame), prop)); return s
    def contact(s, side, start, end): s.contacts[side].append((int(start), int(end))); return s
    def spring(s, kind, **kw): s.springs[kind] = kw; return s
    def plant(s, side, start, end, at=(0, 0), yaw=0., strike=0., off=0., roll=(3, 4), lift=.03, out=0., drop=8.):
        """The foot stands from frame start to end, `at` = (sideways to her left, back) from where it stands at rest, in body heights.
        strike: toes up (deg) as the heel lands, flat after roll[0] frames; off: heel up (deg) as the toe leaves, over the last
        roll[1] frames. The swing to the next plant rises by `lift`, swings sideways by `out`, toes hanging `drop` deg halfway."""
        s.plants[side].append(dict(a=float(start), b=float(end), at=tuple(at), yaw=yaw, strike=strike, off=off, roll=roll, lift=lift, out=out, drop=drop)); return s
    def stand(s, at=None, yaw=None):
        """Both feet stay on the ground for the whole clip."""
        for sd in 'LR': s.plant(sd, 0, s.frames + 1, at=(at or {}).get(sd, (0, 0)), yaw=(yaw or {}).get(sd, 0.))
        return s
    def air(s, start, end, ease=3.): s.airs.append((float(start), float(end), float(ease))); return s      # off the ground: the keyed legs, eased in and out
    def layer(s, name='fix'):
        """An additive layer: keys on it are added to what the clip already does (a correction without touching its keys)."""
        l = Clip.__new__(Clip); l.name, l.frames, l.loop, l.keys, l.drag = name, s.frames, s.loop, {}, {}; s.layers.append(l); return l
    def add(s, ch=None, **kw):
        """Add constant offsets to channels over the whole clip."""
        ch = dict(ch or {}); ch.update({k.replace('__', '.'): v for k, v in kw.items()}); l = s.layer('add')
        for k, v in ch.items(): l.keys[k] = {0.: (float(v), 'auto')}
        return s

SOFT = 1.3                                                                   # frames: how far a key's corner is rounded
def chan(c, name, t, default=0.):
    """A channel at time t. The keys' own curve stops dead at every extreme and starts with a jolt (its speed is continuous, its acceleration is not); so it is sampled finely once and rounded a little.
    The face is left crisp: a blink lasts three frames."""
    K = c.keys.get(name)
    if not K: return default
    if name.startswith('face.') or len(K) < 2: return keyed(c, name, t)
    T = c.__dict__.setdefault('soft', {}).get(name); H = 4
    if T is None:
        n = c.frames * H; pad = int(SOFT * H * 4); x = np.array([keyed(c, name, i / H) for i in range(-pad, n + pad + 1)]); g = np.exp(-.5 * (np.arange(-pad, pad + 1) / (SOFT * H)) ** 2); T = c.soft[name] = np.convolve(x, g / g.sum(), 'valid')
    t = t % c.frames if c.loop else max(0., min(float(c.frames), t)); i = min(int(t * H), len(T) - 2); f = t * H - i; return float(T[i] * (1 - f) + T[i + 1] * f)

def keyed(c, name, t):
    K = c.keys[name]
    fs = sorted(K); n = len(fs)
    if c.loop:
        t %= c.frames; ext = [(f - c.frames, *K[f]) for f in fs[-2:]] + [(f, *K[f]) for f in fs] + [(f + c.frames, *K[f]) for f in fs[:2]]
    else:
        if t <= fs[0]: return K[fs[0]][0]
        if t >= fs[-1]: return K[fs[-1]][0]
        ext = [(f, *K[f]) for f in fs]
    for i in range(len(ext) - 1):
        f0, v0, _ = ext[i]; f1, v1, e1 = ext[i + 1]
        if f0 <= t <= f1:
            if f1 == f0: return v1
            x = (t - f0) / (f1 - f0)
            if e1 == 'hold': return v0
            if e1 == 'linear': return v0 + (v1 - v0) * x
            def tan(j):
                if j <= 0 or j >= len(ext) - 1: return 0.
                fa, va, _ = ext[j - 1]; fb, vb, _ = ext[j + 1]; v = ext[j][1]
                if (v - va) * (vb - v) <= 0: return 0.                  # an extreme: flat, no overshoot of its own
                return (vb - va) / (fb - fa)
            m0, m1 = tan(i) * (f1 - f0), tan(i + 1) * (f1 - f0)
            if e1 == 'fast': m0 *= 1.6; m1 = 0.
            if e1 == 'slow': m0 = 0.; m1 *= 1.6
            h = x * x; g = h * x
            return (2 * g - 3 * h + 1) * v0 + (g - 2 * h + x) * m0 + (-2 * g + 3 * h) * v1 + (g - h) * m1
    return ext[-1][1]

# ------------------------------------------------------------ rest measures
def dir_of(out, fwd, s):
    o, f = math.radians(out), math.radians(fwd)
    return Vector((s * math.sin(o), -math.sin(f), -math.cos(o) * math.cos(f))).normalized()

def rest_angles(d, s):
    """out and fwd (degrees) of a direction: dir_of's inverse where either is 0, else off by a few degrees (an arm raised to the front by many). The keys of finished clips are tuned on it as it is; library.pose lets no step come of it."""
    return math.degrees(math.atan2(s * d.x, -d.z)), math.degrees(math.atan2(-d.y, (d.x * d.x + d.z * d.z) ** .5))

REST = {}
def measure():
    for sd, (nm, s) in SIDES.items():
        REST['arm' + sd] = rest_angles(rest_dir(arm, nm + 'UpperArm'), s); REST['leg' + sd] = rest_angles(rest_dir(arm, nm + 'UpperLeg'), s)
        d0 = rest_dir(arm, nm + 'UpperArm'); REST['ehinge' + sd] = d0.cross(Vector((0, -1, 0))).normalized()
        l0 = rest_dir(arm, nm + 'UpperLeg'); REST['khinge' + sd] = l0.cross(Vector((0, 1, 0))).normalized()
        f0 = rest_dir(arm, nm + 'Foot'); REST['fhinge' + sd] = f0.cross(Vector((0, 0, 1))).normalized()
        REST['alen' + sd] = (B[nm + 'UpperArm'].length, B[nm + 'LowerArm'].length); REST['llen' + sd] = (B[nm + 'UpperLeg'].length, B[nm + 'LowerLeg'].length)

# ------------------------------------------------------------ hulls and colliders (measured from the mesh at rest)
HULLS = {}; CAPS = []; SLACK = .022
def build_colliders():
    """Torso and head hulls: for each spine bone, the furthest surface at each height and angle round its axis, from
    every part that moves with it (skin, kosode, obi, skirt); above the hips worn cloth counts up to SLACK off the skin (a looser
    flap gives way to an arm). Capsules for the legs and arms from their skin."""
    from mathutils.bvhtree import BVHTree
    info = json.load(open(WS + '/out/rig.json')); cls = info['classes']; acc = {}; F_ = {}; big = info.get('wide') or ()      # (a big bow on her back is no part of this hull: where a bone's own body ends it was taken for a trunk 17 cm wide, and an arm that hung beside it was driven straight out before her. Arms go round it as it is: crossed.Bow)  # F_[bone] = {'tight': faces, 'loose': faces}
    torso = {'hips', 'spine', 'chest', 'upperChest', 'neck'}
    for o in bpy.data.objects:
        if o.type != 'MESH' or o.get('face_mode') == 'swap': continue
        c = cls.get(o.name, 'cloth')
        if c in ('sleeve', 'held') or (c == 'hair') or o.name in mantle.parts(info) or o.name in big: continue
        bb = [v[0] for v in o.bound_box]
        if c == 'cloth' and not (min(bb) < -.02 and max(bb) > .02) and not (info.get('yield') and yield_.solid(o)): continue   # a ribbon's tail or a flower at the side gives way to an arm
        hard = c == 'cloth' and bool(info.get('yield')) and not (min(bb) < -.02 and max(bb) > .02)      # what hangs at one side and is no ribbon: solid all through
        gi = {g.index: g.name for g in o.vertex_groups}; own = {}; was = slip.owners(o)      # (cloth round a slipped edge is in an arm's way as if it had not slipped: its bones follow that very arm)
        for v in o.data.vertices:
            if not v.groups: continue
            b = soft.carrier(was[v.index] if was and was[v.index] else gi[max(v.groups, key=lambda x: x.weight).group], yield_.parents(info))
            if c == 'head': b = 'head'
            elif b.startswith('skirt'): b = 'hips'
            elif b not in torso and not (c == 'skin' and ('Leg' in b or 'Arm' in b)): continue
            own[v.index] = b; acc.setdefault(b, []).append(v.co.copy())
        V = [tuple(v.co) for v in o.data.vertices]
        for p in o.data.polygons:
            for b in {own[i] for i in p.vertices if i in own}:
                if b in torso or b == 'head': F_.setdefault(b, {}).setdefault('loose' if c in ('cloth', 'band') and b != 'hips' and not hard else 'tight', []).append([V[i] for i in p.vertices])
    def cast(polys, Mi, zs, ths):
        """The outermost surface round a bone's axis: rays from outside, one a height and angle."""
        if not polys: return np.full((len(zs), len(ths)), np.nan)
        vs, fs = [], []
        for q in polys: fs.append(tuple(range(len(vs), len(vs) + len(q)))); vs += [Mi @ Vector(v) for v in q]
        T = BVHTree.FromPolygons(vs, fs); H = np.full((len(zs), len(ths)), np.nan)
        for i, z in enumerate(zs):
            for j, th in enumerate(ths):
                u = Vector((math.cos(th), 0, math.sin(th))); h = T.ray_cast(Vector((0, z, 0)) + u * .8, -u, .8)
                if h[0] is not None: H[i, j] = .8 - h[3]
        return H
    for b, pts in acc.items():
        bn = B[b]; X = np.array(pts)
        if b in torso or b == 'head':
            Mi = bn.matrix_local.inverted(); ax = [(Mi @ p).y for p in pts]; z0, z1 = min(ax), max(ax); nz, nt = 28, 24; zs = z0 + (np.arange(nz) + .5) * (z1 - z0) / nz; ths = -math.pi + (np.arange(nt) + .5) * 2 * math.pi / nt
            def hull(move=None):
                T_ = {k: [[move(p) for p in q] for q in Q] if move else Q for k, Q in F_.get(b, {}).items()}; tight, loose = cast(T_.get('tight'), Mi, zs, ths), cast(T_.get('loose'), Mi, zs, ths)
                H = np.fmax(tight, np.where(np.isnan(tight), loose, np.minimum(loose, tight + SLACK)))
                for _ in range(3):                                      # a ray that met nothing takes its neighbours' reach
                    E = np.isnan(H); Hn = np.fmax.reduce([np.roll(H, 1, 1), np.roll(H, -1, 1)]); H[E] = Hn[E]
                return np.nan_to_num(H)
            H = hull(); HULLS[b] = dict(z0=float(z0), z1=float(z1), H=H, S=H, nz=nz, nt=nt); give = [(np.array(B[n].head_local), np.array(B[n].tail_local), d['r'], soft.GIVE[d['kind']]) for n, d in (info.get('soft') or {}).items() if d['parent'] == b and d['kind'] in soft.GIVE and n in B]
            if give:                                                    # S: with every soft part pressed in as far as it goes: what an arm may not pass
                def pressed(p):
                    X = np.array([p]); g = sum((q0 - q1) * k * float(soft.reach(X, dict(root=q0, tip=q1, r=r))[0]) for q0, q1, r, k in give); return tuple(X[0] + g)
                HULLS[b]['S'] = np.minimum(H, hull(pressed))
        else:
            p, q = np.array(bn.head_local), np.array(bn.tail_local); d = q - p; t = np.clip((X - p) @ d / (d @ d), 0, 1)
            CAPS.append(dict(bone=b, r=float(np.percentile(np.linalg.norm(X - p - t[:, None] * d, axis=1), 75))))
    yield_.hulls(NS, HULLS)                                            # and bulky cloth pressed in by the arm that hangs beside it

def hull_pen(p, which=None, pressed=False):
    """How far a world point is inside the body or head hulls (negative: outside), and the outward direction. pressed: soft parts give way to it (arms and hands)."""
    best = (-1, None)
    for b, h in HULLS.items():
        if which and b not in which: continue
        lp = P[b].matrix.inverted() @ (arm.matrix_world.inverted() @ p)          # the point in the bone's own frame
        z = lp.y
        if z < h['z0'] - .004 or z > h['z1'] + .004: continue
        th = math.atan2(lp.z, lp.x); r = math.hypot(lp.x, lp.z)
        u = max(0., min(h['nz'] - 1.001, (z - h['z0']) / (h['z1'] - h['z0'] + 1e-9) * h['nz'] - .5)); w = (th + math.pi) / (2 * math.pi) * h['nt'] - .5; zi, ti = int(u), math.floor(w); u -= zi; w -= ti; H_, n_ = h['S' if pressed else 'H'], h['nt']      # between its cells, not cell by cell: a hand at rest must not feel their borders
        pen = (H_[zi, ti % n_] * (1 - w) + H_[zi, (ti + 1) % n_] * w) * (1 - u) + (H_[zi + 1, ti % n_] * (1 - w) + H_[zi + 1, (ti + 1) % n_] * w) * u - r
        if pen > best[0]:
            out = (arm.matrix_world @ P[b].matrix).to_3x3() @ Vector((lp.x, 0, lp.z)).normalized() if r > 1e-6 else Vector((0, -1, 0))
            best = (pen, out.normalized())
    return best

def cap_of(b): return next((c['r'] for c in CAPS if c['bone'] == b), .02)

# ------------------------------------------------------------ posing
def set_chain(b, turn, side, bend):
    if turn: rot(arm, b, 'z', turn)
    if side: rot(arm, b, 'y', side)
    if bend: rot(arm, b, 'x', bend)

def frame_map(d0, h0, d1, h1):
    A = Matrix((d0, h0, d0.cross(h0))).transposed(); Bm = Matrix((d1, h1, d1.cross(h1))).transposed(); return (Bm @ A.transposed()).to_quaternion()

def set_limb(kind, sd, d, bend, twist=0., hinge=None):
    """Upper bone pointing along world d (twist about it), lower bone bent by `bend` about the limb's hinge."""
    nm, s = SIDES[sd]; up, lo = (nm + 'UpperArm', nm + 'LowerArm') if kind == 'arm' else (nm + 'UpperLeg', nm + 'LowerLeg')
    d0 = rest_dir(arm, up); h0 = REST[('ehinge' if kind == 'arm' else 'khinge') + sd]
    par = 'upperChest' if kind == 'arm' else 'hips'; Qp = delta(par)
    if hinge is None:
        dr = Qp.inverted() @ d; q = d0.rotation_difference(dr); q = Quaternion(dr, math.radians(twist)) @ q; Q = Qp @ q
    else:
        Q = frame_map(d0, h0, d, hinge)
    set_world(arm, up, Q); upd()
    if hinge is not None:                                                # solved: the lower bone exactly where the solve wants it, whatever bend the limb was modelled with
        l0 = rest_dir(arm, lo); hl = (h0 - l0 * h0.dot(l0)).normalized(); set_world(arm, lo, frame_map(l0, hl, Quaternion(hinge, math.radians(bend)) @ d, hinge)); upd(); return
    P[lo].rotation_quaternion = Quaternion((1, 0, 0, 0)); rot(arm, lo, tuple(h0), bend); upd()

def ik2(S, T, a, b, pole, soft=.03):
    D = T - S; L = a + b; ds = soft * L; dist = D.length; u = D.normalized()
    if dist > L - ds: dist = L - ds * math.exp(-(dist - L + ds) / ds)         # soft at full reach: the knee of a nearly straight leg turns ever faster the straighter it is, and pops
    w = (pole - u * pole.dot(u)); w = w.normalized() if w.length > 1e-6 else Vector((0, 0, 1))
    ca = max(-1, min(1, (a * a + dist * dist - b * b) / (2 * a * dist + 1e-9))); E = S + u * a * ca + w * a * math.sqrt(max(0, 1 - ca * ca))
    T2 = S + u * dist; return E, T2

def solve_limb_ik(kind, sd, T, pole, axis=None, soft=.03):
    nm, s = SIDES[sd]; up = nm + ('UpperArm' if kind == 'arm' else 'UpperLeg'); a, b = REST[('alen' if kind == 'arm' else 'llen') + sd]
    S = wpos(up)
    if axis is not None: u_ = (T - S).normalized(); ax = (axis - u_ * axis.dot(u_)).normalized(); pole = u_.cross(ax)      # the hinge itself is given (a clip's): the limb bends about it, nothing flips however it points
    E, T2 = ik2(S, T, a, b, pole, soft); d1 = (E - S).normalized(); dl = (T2 - E).normalized()
    bend = math.degrees(math.atan2(d1.cross(dl).length, d1.dot(dl)))
    wp = pole - d1 * pole.dot(d1); h1 = d1.cross(-wp)                    # the hinge from the pole: steady even with the limb straight
    if axis is not None: h1 = d1.cross(dl) if d1.cross(dl).length > 1e-4 else ax; h1 = h1 if h1.dot(ax) >= 0 else -h1
    if h1.length < 1e-6: h1 = (delta('upperChest' if kind == 'arm' else 'hips') @ REST[('ehinge' if kind == 'arm' else 'khinge') + sd])
    set_limb(kind, sd, d1, bend, hinge=h1.normalized())

HANDS = {}
def hand_skin(sd):
    """Two dozen points spread over the skin of her hand, and as many over a tight sleeve (a jacket's is thicker than the arm in it), each in the frame of the bone that carries it."""
    if sd not in HANDS:
        HANDS[sd] = []; nm, g = SIDES[sd]
        for o in HID_MESH():
            tight = RIGI and RIGI['classes'].get(o.name) == 'sleeve' and o.name not in (RIGI.get('sheets') or {})
            if not (o.name.startswith('hand') or tight) or sum(v.co.x for v in o.data.vertices) * g < 0: continue
            gi = {x.index: x.name for x in o.vertex_groups}; V = np.array([v.co for v in o.data.vertices]); c = [int(V[:, 2].argmin())]; d = np.linalg.norm(V - V[c[0]], axis=1)
            while len(c) < min(26, len(V)): c.append(int(d.argmax())); d = np.minimum(d, np.linalg.norm(V - V[c[-1]], axis=1))
            for i in c:
                gr = [x for x in o.data.vertices[i].groups if gi[x.group] in B]
                b = gi[max(gr, key=lambda x: x.weight).group] if gr else ''
                if b and not (tight and not any(q in b for q in ('LowerArm', 'Elbow', 'Forearm', 'Hand'))): HANDS[sd].append((b, B[b].matrix_local.inverted() @ o.data.vertices[i].co))
    return HANDS[sd]
def HID_MESH(): return [o for o in bpy.data.objects if o.type == 'MESH']

def arm_points(sd, tips=False):
    nm, s = SIDES[sd]; pts = []
    for b, fr, rr in ((nm + 'UpperArm', (.45, .7, 1.), cap_of(nm + 'UpperArm')), (nm + 'LowerArm', (.33, .66, 1.), cap_of(nm + 'LowerArm')), (nm + 'Hand', (.5, 1., 1.8), cap_of(nm + 'Hand'))):
        h, t = wpos(b), wpos(b, 'tail')
        for f in fr: pts.append((h.lerp(t, f), rr))
    if tips: pts += [(arm.matrix_world @ P[b].matrix @ q, .0015) for b, q in hand_skin(sd)[::3]]
    if tips and not HANDS.get(sd): pts += [(wpos(nm + f + g, 'tail'), .005) for f in ('Index', 'Middle', 'Little') for g in ('Intermediate', 'Distal') if nm + f + g in P] + [(wpos(nm + 'Thumb' + g, 'tail'), .009) for g in ('Proximal', 'Distal') if nm + 'Thumb' + g in P]      # a hand hanging at her side curls into her skirt
    return pts

BOW = []
def arm_pen(sd, pad, tips=False):
    worst = 0.
    for p, r in arm_points(sd, tips):
        pen, _ = hull_pen(p, pressed=True); worst = max(worst, pen + r + pad)
    return max(worst, BOW[0].pen(sd) + .002) if BOW else worst

# Contacts. No frame decides anything by itself: where arm or hand would be inside her, a slow curve over the whole clip moves it (Gleicher's motion displacement maps: a correction may not be faster than
# what it corrects). A curve cannot fit every frame to the millimetre, and need not: a millimetre in cloth nobody sees, a hand that jumps one everybody.
CURVE = {}; NEED = {}; STUCK = {}; HOLD, EASE = 6, 3.2                                    # (what, side) -> frames x n; what a frame still lacks; frames a correction is held before and after it is needed, and eased

def curve(c, k, t):
    """The correction k at time t."""
    C_ = CURVE.get(k)
    if C_ is None: return None
    n = len(C_); t = t % n if c.loop else max(0., min(n - 1., t)); i = int(t); f = t - i; return C_[i] * (1 - f) + C_[(i + 1) % n if c.loop else min(i + 1, n - 1)] * f

def slow(c, X, HOLD=HOLD, EASE=EASE):
    """The slowest curve that does what every frame asks for (X: frames x n, zero where nothing is asked): as far as the furthest within HOLD frames, in the direction they ask for together, eased."""
    n = len(X); md = 'wrap' if c.loop else 'edge'
    def blur(Y, sg): w = int(math.ceil(sg * 3)); g = np.exp(-.5 * (np.arange(-w, w + 1) / sg) ** 2); g /= g.sum(); return np.stack([np.convolve(np.pad(Y[:, i], w, mode=md), g, 'valid') for i in range(Y.shape[1])], 1)
    m = np.linalg.norm(X, axis=1)
    if m.max() < 1e-9: return X
    m = np.max([np.pad(m, HOLD, mode=md)[i:i + n] for i in range(2 * HOLD + 1)], 0); d = blur(X, HOLD); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12); return blur(d * m[:, None], EASE)

def need_arm(sd, out, fwd, twist, bend, pad, put, tips=False):
    """The smallest change of out and fwd that takes the arm out of body and head, found finely (degrees); (0, 0): none."""
    put(out, fwd)
    if arm_pen(sd, pad, tips) <= 0: return 0., 0.
    sg = 1 if fwd - REST['arm' + sd][1] >= 0 else -1; best = None            # push the way the arm already swings: never flips front to back
    for do, df in ((1, 0), (.8, sg * .6), (.4, sg * .9), (0, sg)) + (((.8, .6), (.4, .9), (0, 1)) if BOW and sg < 0 else ()):      # (back into a bow behind her: less far back)
        lo, hi = 0., None
        for r in (4., 9., 16., 25., 38.):
            put(out + do * r, fwd + df * r)
            if arm_pen(sd, pad, tips) <= 0: hi = r; break
            lo = r
        if hi is None: continue
        for _ in range(5): m = (lo + hi) / 2; put(out + do * m, fwd + df * m); lo, hi = (lo, m) if arm_pen(sd, pad, tips) <= 0 else (m, hi)
        if best is None or hi * (1.15 if do < .5 else 1) < best[0]: best = (hi, do * hi, df * hi)
    return (best[1], best[2]) if best else (0., 0.)

def loose(c, sd, t):
    """No target holds this hand, and it hangs below her elbow."""
    return not (sd in c.ik and chan(c, f'hand{sd}.w', t) > .02) and wpos(SIDES[sd][0] + 'Hand').z < wpos(SIDES[sd][0] + 'LowerArm').z

def solve_arm(c, sd, out, fwd, twist, bend, pad, t, ask):
    nm, s = SIDES[sd]
    def put(o, f): set_limb('arm', sd, delta('upperChest') @ dir_of(o, f, s), bend, twist)
    k = ('arm', sd); d = curve(c, k, t); do, df = (0., 0.) if d is None else (float(d[0]), float(d[1]))
    if ask: NEED.setdefault(k, {})[int(round(t))] = need_arm(sd, out + do, fwd + df, twist, bend, pad, put, tips=loose(c, sd, t))      # a hand that hangs is felt to its fingertips: they curl into her skirt
    put(out + do, fwd + df); return math.hypot(do, df)

def press(sd, k, pad=0.): return max(.0095, BODY.get('press', {}).get(sd, (0., 0.))[k] + pad + .008)
def more(sd, t, d):
    N = NEED.setdefault(('hand', sd), {}); i = int(round(t)); N[i] = tuple(Vector(N.get(i, (0, 0, 0))) + d)

def hand_to(c, sd, t, v, pad, ask, aim=None):
    """The hand to its target (Clip.hand_ik, or aim: how much and the wrist's place in the world, a library clip's touch), starting from the arm as it is."""
    nm, s = SIDES[sd]; w = aim[0] if aim else v(f'hand{sd}.w') if sd in c.ik else 0
    if w > 0:                                                        # the hand to its target, starting from that arm
        ref = 'chest' if aim else c.ik[sd]; T = aim[1] + delta(ref) @ Vector((v(f'hand{sd}.x'), v(f'hand{sd}.y'), v(f'hand{sd}.z'))) if aim else wpos(ref) + delta(ref) @ Vector((v(f'hand{sd}.x'), v(f'hand{sd}.y'), v(f'hand{sd}.z')))
        S0, E0, W0 = wpos(nm + 'UpperArm'), wpos(nm + 'LowerArm'), wpos(nm + 'LowerArm', 'tail')
        ax = (W0 - S0).normalized(); fk = [delta(nm + b).copy() for b in ('UpperArm', 'LowerArm')]
        pole = (E0 - S0) - ax * (E0 - S0).dot(ax)                       # the elbow points where the keyed arm's elbow points (armR.out/.fwd steer it)
        if pole.length < 1e-4: pole = delta('upperChest') @ Vector((s, .5, -.5))
        if (T - S0).length > 1e-4: pole = ax.rotation_difference((T - S0).normalized()) @ pole      # and goes with the arm as it swings to the target: measured against another direction it would change sides on the way up
        k = ('hand', sd); d = curve(c, k, t)
        if d is not None: T = T + delta(ref) @ Vector(d)
        if ask and ask != 'elbow':                                   # how far the target still sits in body, head or hair, as a push seen from the bone it rests on
            T0 = T.copy()
            for _ in range(3):
                pen, od = hull_pen(T0, pressed=True); r = cap_of(nm + 'Hand') + pad
                if od is None or pen + r <= 0: break
                T0 = T0 + od * (pen + r)
            NEED.setdefault(k, {})[int(round(t))] = tuple(delta(ref).inverted() @ (T0 - T) * min(1., w * 1.5))
        ke = ('elbow', sd); a = curve(c, ke, t); ln = (T - S0).normalized(); a = float(a[0]) if a is not None else 0.
        def swing(x):
            solve_limb_ik('arm', sd, T, Quaternion(ln, math.radians(x)) @ pole, soft=.14 if aim else .03)      # (a played clip's touch may lie further off than a short arm reaches, and the elbow snap as it comes back within reach) the target was already moved out of the body and head
            if w < 1:                                                # on the way there and back: between the keyed and the solved arm, rotation by rotation (the two define the elbow's hinge differently: a blended target would snap the roll)
                for b, q0 in zip(('UpperArm', 'LowerArm'), fk): q1 = delta(nm + b); fk_ = q0.slerp(q1 if q0.dot(q1) >= 0 else -q1, w); set_world(arm, nm + b, fk_); upd()
            return max(hull_pen(q, pressed=True)[0] + r + pad for q, r in arm_points(sd)[1:5]) if ask else 0.
        deep = swing(a)
        if ask and w > .3 and deep > press(sd, 0, pad):                          # the hand is right and the elbow inside her (no deeper than at rest, BODY['press'], is not inside): it swings round the line from shoulder to wrist, as little as clears it
            best = (deep, 0.); lim = press(sd, 0, pad) - .0015
            for x in (3, -3, 6, -6, 10, -10, 16, -16, 25, -25, 36, -36) + ((50, -50, 66, -66) if deep > lim + .012 else ()):
                p_ = swing(a + x)
                if p_ <= lim: best = (p_, x); break
                if p_ < best[0] - .002: best = (p_, x)
            best = best if best[0] <= lim or best[0] - lim < .5 * (deep - lim) else (deep, 0.); NEED.setdefault(ke, {})[int(round(t))] = (float(best[1]),); swing(a); STUCK[sd] = best[0]
        else: STUCK[sd] = 0.
        if ask is True and STUCK[sd] > press(sd, 0, pad): more(sd, t, delta(ref).inverted() @ (delta('chest') @ Vector((0, -.93, .36)) * (STUCK[sd] - .006)))      # no swing clears her: the hand comes forward

def swing_elbow(c, sd, t):
    """The elbow armfacts.settle chose, and the hand where it is, turned as it is but for the roll that was too much."""
    x = curve(c, ('swing', sd), t)
    if x is None or np.abs(x).max() < .01: return
    nm, s = SIDES[sd]; upd(); S, E, W = wpos(nm + 'UpperArm'), wpos(nm + 'LowerArm'), wpos(nm + 'Hand'); q, r = Quaternion((W - S).normalized(), math.radians(float(x[0]) * s)), Quaternion((W - E).normalized(), math.radians(-float(x[1]) * s)); D = [(nm + b, delta(nm + b)) for b in ('UpperArm', 'LowerArm', 'Hand')]
    for b, d in D: set_world(arm, b, (r if b.endswith('Hand') else q) @ d); upd()

def pose_frame(c, t, ik=True, contact_lock=None, pad=.004, ask=False):
    def v(n, d=0.):
        x = chan(c, n, t - c.drag.get(n.split('.')[0], 0), d)
        for l in c.layers: x += chan(l, n, t, 0.)
        return x
    reset(arm)
    if c.take: return library.pose(NS, c, t, v, pad, ask, {'fix': {}})     # motion from the library, keys on top of it
    tr = c.travel * ((t % c.frames) / c.frames if c.loop else t / max(1, c.frames)) if c.travel.length else Vector()
    root = Vector((v('root.x'), v('root.y'), v('root.z') - hip_drop(c, t))) + tr + c.travel * CYCLE[0]     # whole cycles walked so far: the springs never see a jump back
    P['hips'].location = B['hips'].matrix_local.to_3x3().inverted() @ root
    for b in ('hips', 'spine', 'chest', 'upperChest', 'neck', 'head'): set_chain(b, v(b + '.turn'), v(b + '.side'), v(b + '.bend'))
    for sd, (nm, s) in SIDES.items():
        up, fw = v(f'shoulder{sd}.up'), v(f'shoulder{sd}.fwd')
        if up: rot(arm, nm + 'Shoulder', (0, -s, 0), up)
        if fw: rot(arm, nm + 'Shoulder', (0, 0, -s), fw)
    upd(); info = {'fix': {}}
    for sd, (nm, s) in SIDES.items():
        o0, f0 = REST['arm' + sd]; out, fwd, tw, bend = v(f'arm{sd}.out', o0), v(f'arm{sd}.fwd', f0), v(f'arm{sd}.twist'), v(f'elbow{sd}')
        info['fix'][sd] = solve_arm(c, sd, out, fwd, tw, bend, pad, t, ask)   # the keyed arm, kept out of the body
        if ik: hand_to(c, sd, t, v, pad, ask)
        P[nm + 'LowerArm'].rotation_quaternion = P[nm + 'LowerArm'].rotation_quaternion @ Quaternion((0, 1, 0), math.radians(v(f'forearm{sd}.twist')))
        hb, hs = v(f'hand{sd}.bend'), v(f'hand{sd}.side')
        if hb: rot(arm, nm + 'Hand', 'lx', -hb)
        if hs: rot(arm, nm + 'Hand', 'lz', hs)
        allc, spread = v(f'fingers{sd}.curl'), v(f'fingers{sd}.spread')
        hands.put(NS, sd, v, [v(f'{f.lower()}{sd}.curl', allc if f != 'Thumb' else allc * .5) for f in FING], spread)
        if ask and ik and sd in c.ik and v(f'hand{sd}.w') > .3:          # the hand as it is held now: fingers that would sink into her cheek take the whole hand with them (a hand laid on her sash may press it)
            upd(); deep = max((hull_pen(arm.matrix_world @ P[b].matrix @ x, pressed=True) for b, x in hand_skin(sd)), key=lambda r: r[0], default=(-1, None))
            if deep[1] is not None and deep[0] > press(sd, 1): more(sd, t, delta(c.ik[sd]).inverted() @ (deep[1] * (deep[0] - .006)))
        swing_elbow(c, sd, t)
        # legs
        o0, f0 = REST['leg' + sd]
        set_limb('leg', sd, delta('hips') @ dir_of(v(f'leg{sd}.out', o0), v(f'leg{sd}.fwd', f0), s), v(f'knee{sd}'), v(f'leg{sd}.twist'))
        g = foot_goal(c, sd, t) if c.plants[sd] else None
        if g:                                                            # the foot by plan: the leg reaches for it, the sole turned as it rolls
            T, pitch, yaw, w, flat = g; T = T + c.travel * CYCLE[0]; nm_ = nm + 'Foot'; fk = wpos(nm + 'LowerLeg', 'tail'); upd()
            kp = delta(nm_).copy(); fb = v(f'foot{sd}'); A = fk.lerp(T, w)
            solve_limb_ik('leg', sd, A, Quaternion((0, 0, 1), math.radians(yaw + v(f'knee{sd}.turn'))) @ delta('hips') @ Vector((SIDES[sd][1] * .12, -1, .1)))
            q = Quaternion((0, 0, 1), math.radians(yaw)) @ Quaternion(REST['fhinge' + sd], math.radians(pitch)); kq = delta('hips') @ Quaternion(REST['fhinge' + sd], math.radians(fb))
            set_world(arm, nm_, kq.slerp(q, w)); upd()
            tb = v(f'toes{sd}') - (pitch * .85 * w if pitch < 0 and FOOT[sd]['flex'] else 0)
            if tb: rot(arm, nm + 'Toes', tuple(REST['fhinge' + sd]), tb)
            info.setdefault('plant', {})[sd] = w > .99 and flat; info.setdefault('down', {})[sd] = any(p['a'] <= t <= p['b'] for p in plants_of(c, sd)); continue
        if contact_lock and contact_lock.get(sd) is not None:
            T, wl = contact_lock[sd]
            if wl > 0:
                A = wpos(nm + 'LowerLeg', 'tail').lerp(T, wl); solve_limb_ik('leg', sd, A, delta('hips') @ Vector((0, -1, .15)))
        fb, tb = v(f'foot{sd}'), v(f'toes{sd}')
        P[nm + 'Foot'].rotation_quaternion = Quaternion((1, 0, 0, 0))
        if fb: rot(arm, nm + 'Foot', tuple(REST['fhinge' + sd]), fb)
        wl = contact_lock[sd][1] if contact_lock and contact_lock.get(sd) is not None else 0
        if wl > 0:                                                       # a planted foot lies flat on the ground (its keyed roll kept), blended in and out
            upd(); qk = delta(nm + 'Foot'); qf = Quaternion(REST['fhinge' + sd], math.radians(fb)); set_world(arm, nm + 'Foot', qk.slerp(qf, wl)); upd()
        if tb: rot(arm, nm + 'Toes', tuple(REST['fhinge' + sd]), tb)
    upd(); motion.helpers(arm); return info

# ------------------------------------------------------------ feet by plan
FOOT = {}; DROP = {}; BODY = {}
def measure_feet():
    """Each sole from the mesh at rest: heel, tip and ball from the ankle, whether the shoe bends at the toes; and the measures presets use."""
    cls = json.load(open(WS + '/out/rig.json'))['classes']
    for sd, (nm, sg) in SIDES.items():
        an = B[nm + 'LowerLeg'].tail_local.copy(); pts = []; toe = 0; tot = 0; shoes = [n for n, k in cls.items() if k == 'shoe' and n in bpy.data.objects and bpy.data.objects[n].data.vertices[0].co.x * sg > 0]
        for o in bpy.data.objects:
            if o.type != 'MESH' or o.get('face_mode') == 'swap' or (shoes and o.name not in shoes): continue      # in a shoe the foot's own toes do not count: the shoe is stiff
            gi = {g.index: g.name for g in o.vertex_groups}
            for v in o.data.vertices:
                if v.co.z > an.z or not v.groups: continue
                b = gi[max(v.groups, key=lambda x: x.weight).group]
                if b in (nm + 'Foot', nm + 'Toes'): pts.append(v.co - an); toe += b.endswith('Toes'); tot += 1
        X = np.array(pts) if pts else np.array([[0, .02, -an.z], [0, -.05, -an.z]]); z0 = X[:, 2].min(); sole = X[X[:, 2] < z0 + .022]; flat = X[X[:, 2] < z0 + .005]
        flex = tot > 0 and toe > tot * .08; heel = Vector((0, flat[:, 1].max(), z0)); tip = Vector((0, flat[:, 1].min(), z0)); ball = B[nm + 'Toes'].head_local - an; ball = Vector((0, ball.y, z0))
        rest = sole if not flex else sole[sole[:, 1] >= ball.y - .002]
        FOOT[sd] = dict(an=an, h=-float(z0), heel=heel, toe=ball if flex else tip, flex=flex, sole=[Vector(p) for p in (rest if len(rest) else sole)])
    J = lambda b: B[b].head_local; hems = [v.co.z for n, k in cls.items() if k == 'skirt' and n in bpy.data.objects for v in bpy.data.objects[n].data.vertices]; BODY['hem'] = min(hems) if hems else .3
    BODY['wide'] = bool(RIGI and RIGI.get('sheets')); BODY.update(leg=sum(REST['llenL']), arm=sum(REST['alenL']), upper=REST['alenL'][0] / sum(REST['alenL']), hip=J('hips').z, ankle=FOOT['L']['an'].x, foot=(FOOT['L']['heel'] - FOOT['L']['toe']).length, shoulder=J('leftUpperArm').x, joint=tuple(J('leftUpperArm') - J('chest')),
                head=B['head'].length, neck=J('head').z, armL=REST['armL'], legL=REST['legL'])

def front_at(x, z, only=None):
    """How far forward (y) her clothes (or only those of one class) reach at (x, z) at rest."""
    from mathutils.bvhtree import BVHTree
    best = None
    for o in bpy.data.objects:
        if o.type != 'MESH' or o.get('face_mode') == 'swap' or o.get('mat') in ('hair', 'face', 'eye', 'mouth') or o.name.startswith('sleeve') or RIGI['classes'].get(o.name) == 'held' or only and RIGI['classes'].get(o.name) != only: continue
        T = BVHTree.FromPolygons([v.co for v in o.data.vertices], [tuple(p.vertices) for p in o.data.polygons]); h = T.ray_cast(Vector((x, -1, z)), Vector((0, 1, 0)), 1.)
        if h[0] is not None and (best is None or h[0].y < best): best = h[0].y
    return best

def measure_hang():
    """How far from the body (deg) the upper arm must hang for arm and hand to clear her clothes: a slim skirt lets them hang at 25, a flared one needs 45."""
    need = 10.; cls = json.load(open(WS + '/out/rig.json'))['classes']; bag = []
    for n, k in cls.items():                                              # what hangs from her arm comes along: a wide sleeve must clear the skirt, not just the arm in it
        if k != 'sleeve' or n not in bpy.data.objects: continue
        o = bpy.data.objects[n]; gi = {g.index: g.name for g in o.vertex_groups}
        if sum(v.co.x for v in o.data.vertices) < 0 or n in (RIGI.get('sheets') or {}): continue      # a hanging sheet gives way to the skirt by itself
        for v in list(o.data.vertices)[::2]:
            if v.groups: b = gi[max(v.groups, key=lambda g: g.weight).group]; bag.append(('leftLowerArm' if b.startswith('sleeve') else b, v.co.copy()))
    def bag_in():
        M = {b: P[b].matrix @ B[b].matrix_local.inverted() for b in {b for b, _ in bag} if b in P}; q = [hull_pen(M[b] @ co, ('hips',))[0] for b, co in bag if b in M]; return sum(x > .006 for x in q) / max(1, len(q))
    near = bool(BODY.get('yield')); hangs = {}                            # clothes that give way: she stands in them as she would without; each arm for itself (a bag on one side)
    for sd in 'LR' if near else 'L':
        hangs[sd] = 10.
        for f in (0, 8) if near else (-12, 6, 24):
            for o in range(10, 60, 2):
                reset(arm); upd(); set_limb('arm', sd, delta('upperChest') @ dir_of(o, f, SIDES[sd][1]), 28, 0)
                if arm_pen(sd, .004 if near else .012) <= 0 and (near or not bag or bag_in() < .05): break
            hangs[sd] = max(hangs[sd], o)
    need = min(hangs.values()); BODY['hangs'] = hangs
    reset(arm); upd(); BODY['hang'] = float(need)
    # places a hand can go to (offsets from a bone, for hand_ik): the lapel, halfway between the chin's shadow and the breastbone and a little to her left; the hand's own length
    b = P['upperChest'].head; z = B['head'].head_local.z - (B['head'].head_local.z - B['upperChest'].head_local.z) * .5; h = HULLS.get('upperChest') or HULLS.get('chest')
    y = min((r_ for r_ in (front_at(x_, z) for x_ in (.012, .02, .028)) if r_ is not None), default=b.y - .07)
    cb = P['chest'].head; BODY['lapel'] = (.02, y - cb.y, z - cb.z); zs = B['spine'].tail_local.z; ys = min((q_ for q_ in (front_at(x_, zs) for x_ in (.02, .035, .05)) if q_ is not None), default=cb.y - .07); BODY['sash'] = (.035, ys - cb.y, zs - cb.z); hd = B['leftHand']; h_ = BODY['hand'] = hd.length * 1.75
    BODY['lap'] = min([ys] + [y_ for y_ in (front_at(x_, zs - k_ * h_, 'skirt') for x_ in (.01, .03) for k_ in (.6, .9, 1.2)) if y_ is not None]) - cb.y      # how far forward her skirt comes where folded hands lie, wrist to fingertips

def eased(x): x = max(0., min(1., x)); return x * x * (3 - 2 * x)

def sole_at(sd, at, yaw, pitch):
    """The ankle when the foot stands at `at` turned by pitch: it tips over its heel (toes up) or over its toes (heel up), the lowest
    point of the sole exactly on the ground."""
    F = FOOT[sd]; qy = Quaternion((0, 0, 1), math.radians(yaw)); q = qy @ Quaternion(REST['fhinge' + sd], math.radians(pitch)); piv = F['heel'] if pitch > 0 else F['toe']
    A = Vector((F['an'].x + at[0], F['an'].y + at[1], F['h']))
    P_ = A + qy @ piv - q @ piv; P_.z = -min((q @ p).z for p in F['sole']); return P_

def plants_of(c, sd):
    L = sorted(c.plants[sd], key=lambda p: p['a'])
    if not c.loop: return L
    return [dict(p, a=p['a'] + k * c.frames, b=p['b'] + k * c.frames, at=(p['at'][0] + k * c.travel.x, p['at'][1] + k * c.travel.y)) for k in (-1, 0, 1, 2) for p in L]

def foot_goal(c, sd, t):
    """Where the ankle goes at time t (the current cycle's frame), the sole's pitch and yaw, how much the plan rules the leg, flat on the ground or not."""
    L = plants_of(c, sd)
    def stance(p, t):
        if p['b'] - p['a'] >= c.frames: return 0.                        # stands all the time
        r0, r1 = p['roll']; on = p['strike'] * (1 - eased((t - p['a']) / r0)) if r0 else 0.; of = p['off'] * eased((t - p['b'] + r1) / r1) ** 1.3 if r1 else 0.
        return on - of
    for p in L:
        if p['a'] <= t <= p['b']:
            pt = stance(p, t); return sole_at(sd, p['at'], p['yaw'], pt), pt, p['yaw'], 1., abs(pt) < .5
    prev = [p for p in L if p['b'] < t]; nxt = [p for p in L if p['a'] > t]
    if not prev or not nxt:
        p = (prev[-1:] or nxt[:1])[0]; return sole_at(sd, p['at'], p['yaw'], 0.), 0., p['yaw'], 1., True
    p, q = prev[-1], nxt[0]; x = (t - p['b']) / (q['a'] - p['b']); A0 = sole_at(sd, p['at'], p['yaw'], -p['off']); A1 = sole_at(sd, q['at'], q['yaw'], q['strike'])
    e = .85 * eased(x) + .15 * x; T = A0.lerp(A1, e); pk = math.sin(math.pi * x ** .8) ** 1.35;      # it slows before it lands
    T.z += p['lift'] * pk; T.x += SIDES[sd][1] * p['out'] * math.sin(math.pi * x)
    K = [(0, -p['off']), (.22, -p['off'] * 1.12), (.62, -p['drop']), (1, q['strike'])]; pt = K[-1][1]   # the toe trails, hangs, then lifts for the heel
    for (x0, v0), (x1, v1) in zip(K, K[1:]):
        if x <= x1: pt = v0 + (v1 - v0) * eased((x - x0) / (x1 - x0)); break
    yw = p['yaw'] + (q['yaw'] - p['yaw']) * eased(x); w = 1.
    qq = Quaternion((0, 0, 1), math.radians(yw)) @ Quaternion(REST['fhinge' + sd], math.radians(pt)); low = T.z + min((qq @ s).z for s in FOOT[sd]['sole'])
    want = .004 * min(1., 6 * x, 6 * (1 - x)); up_ = (want - low) / .003; T.z += .003 * (math.log1p(math.exp(up_)) if up_ < 20 else up_) * min(1., 8 * x, 8 * (1 - x))      # the swing never scrapes the ground, and is not lifted off it with a jerk
    for a, b, r in c.airs:
        if a < t < b:                                                    # they leave with the speed of the body, then the keyed legs take over, and meet the landing the same way
            w0, w1 = 1 - eased((t - a) / r), 1 - eased((b - t) / r); w = max(w0, w1); T = (A0 + root_at(c, t) - root_at(c, a)) if w0 >= w1 else (A1 + root_at(c, t) - root_at(c, b)); pt = -p['off'] if w0 >= w1 else q['strike']
    return T, pt, yw, w, False

def root_at(c, t): return Vector((chan(c, 'root.x', t), chan(c, 'root.y', t), chan(c, 'root.z', t) - hip_drop(c, t)))

def hip_drop(c, t):
    """How much lower than keyed the hips must be at t for the standing legs to reach the ground (solved once a clip, smoothed)."""
    D = DROP.get(c.name)
    if D is None or not len(D): return 0.
    if c.loop: t %= c.frames; i = int(t); return D[i] + (D[(i + 1) % len(D)] - D[i]) * (t - i)
    t = max(0., min(len(D) - 1., t)); i = min(len(D) - 2, int(t)) if len(D) > 1 else 0; return D[i] + (D[min(i + 1, len(D) - 1)] - D[i]) * (t - i)

def solve_hips(c):
    """The drop per frame, held a frame either side and blurred, so the hips sink smoothly into a long step."""
    DROP.pop(c.name, None)
    if c.take: D = library.reach(NS, c); DROP[c.name] = slow(c, np.stack([D], 1), 2, 2.)[:, 0]; return float(D.max())
    if not (c.plants['L'] or c.plants['R']): return 0.
    n = c.frames + (0 if c.loop else 1); D = np.zeros(n); Lm = {sd: sum(REST['llen' + sd]) * .975 for sd in SIDES}
    for f in range(n):
        pose_frame(c, f)
        for sd, (nm, _) in SIDES.items():
            g = foot_goal(c, sd, f) if c.plants[sd] else None
            if not g or g[3] < .99 or not any(p['a'] <= f <= p['b'] for p in plants_of(c, sd)): continue
            S = wpos(nm + 'UpperLeg'); T = g[0]; h2 = Lm[sd] ** 2 - (S.x - T.x) ** 2 - (S.y - T.y) ** 2; top = T.z + math.sqrt(max(h2, 1e-6)); D[f] = max(D[f], S.z - top)
    DROP[c.name] = slow(c, np.stack([D], 1), 2, 2.)[:, 0]; return float(D.max())

def face_parts(): return [o for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and 'fit' not in o.data.shape_keys.key_blocks]   # `fit` (rig.py slim) is the body's, not an expression

LIDS = ('angry', 'sad', 'deadpan', 'relaxed', 'surprised', 'eyeHalf', 'eyeAngry', 'eyeSad', 'eyeFlat', 'eyeWide', 'eyeShock')
def face(c, t, objs):
    """The expression keys at time t. Lids are shut once: a smile shuts them, then a blink shuts what is left, then whatever narrows or widens an eye has what is left of it open. Shut twice they fold out past the eye."""
    v = lambda n: max(0., min(1., chan(c, 'face.' + n, t, 0.))); joy = v('happy'); ej = min(v('eyeJoy'), 1 - joy); bl = {n: min(v(n), 1 - joy - ej) for n in ('blink', 'blinkLeft', 'blinkRight')}; bl['blinkLeft'], bl['blinkRight'] = (min(bl[n], 1 - joy - ej - bl['blink']) for n in ('blinkLeft', 'blinkRight')); left = 1 - min(1., max((joy + ej) ** 2, bl['blink'])); wide = sum(v(n) for n in LIDS); fit = left / max(1., wide)
    for o in objs:
        for kb in o.data.shape_keys.key_blocks[1:]: n = kb.name; kb.value = ej if n == 'eyeJoy' else bl[n] if n in bl else chan(c, 'face.' + n, t, 0.) * fit if n in LIDS else chan(c, 'face.' + n, t, 0.)

# ------------------------------------------------------------ springs
SPR = {'hair': dict(stiff=.05, damp=.1, grav=1., pad=.008, limit=35), 'sleeve': dict(stiff=.1, damp=.12, grav=.8, pad=.018, limit=50), 'skirt': dict(stiff=.3, damp=.2, grav=.5, pad=.006, limit=25),
       'tail': dict(stiff=.028, damp=.1, grav=0., pad=.006, limit=33, wag=1.2)}      # a tail and a long ear: each bone follows the one before it (Springs.trail), so they bend along their length; wag: how much a tail sways by itself (degrees more at every bone); limit: of each joint
LED = .55                                                                    # how far a third of a frame takes hair and skirt to where the film has them
BEND = 15.                                                                   # so far hair bends freely where it leaves the head or its bone before (degrees), .7 of that more at most; a thin lock that lies on her twice that, a ponytail tears
LIMP = .92                                                                   # a long thin lock has no stiffness to tilt with her head: this much of it hangs as it hung (over.narrow)
DRESSED = .034                                                               # a sleeve round an arm, for the hair
def kind_of(ch): return 'skirt' if ch.startswith('skirt') else ch.split('_')[0]

def chains():
    out = {}
    for b in B:
        if b.name.startswith(('hair', 'sleeve', 'skirt', 'tail_')) and '.' in b.name and not (RIGI and RIGI.get('sheets') and b.name.startswith('sleeve')): out.setdefault(b.name.rsplit('.', 1)[0], []).append(b.name)
    return {k: sorted(v) for k, v in out.items()}

def lock_skin():
    """For each chain of hanging hair the points of the locks it carries, and how much each hangs on her head and on every bone: a lock is wider than its bones, and lies on her with its skin."""
    out = {}
    for o in bpy.data.objects:
        if o.type != 'MESH' or RIGI['classes'].get(o.name) != 'hair': continue
        gi = {g.index: g.name for g in o.vertex_groups}; c = next((n.rsplit('.', 1)[0] for n in gi.values() if n.startswith('hair') and n in B), None)
        if c not in CH: continue
        W = np.array([[sum(g.weight for g in v.groups if gi[g.group] == b) for b in CH[c]] for v in o.data.vertices]); all_ = np.array([max(1e-9, sum(g.weight for g in v.groups)) for v in o.data.vertices]); W /= all_[:, None]; out.setdefault(c, []).append((np.array([v.co for v in o.data.vertices]), np.c_[1 - W.sum(1), W]))
    return {c: (np.vstack([v for v, _ in L]), np.vstack([w for _, w in L])) for c, L in out.items()}

class Springs:
    def __init__(s, conf, film=None, frames=75, loop=False, live=None, flesh=None): s.film = film; s.flesh = flesh; s.locks = s.lay(); s.seen = {}; s.shots = []; s.n = frames; s.loop = loop; s.live = live; s.beat = 2 * math.pi / (frames / max(1, round(frames / 75)) if loop else 75.); s.x = {}; s.p = {}; s.low = {}; s.conf = {k: dict(v, **conf.get(k, {})) for k, v in SPR.items()}
    def lay(s):
        """The hanging hair and what it lies on (lies.py). Not the hulls: the one round her head takes in bun, ribbons and strands, and threw out every lock that begins among them."""
        H = {c: bs for c, bs in CH.items() if kind_of(c) == 'hair'}
        T = lies.Trunk(arm, RIGI, bpy.data.objects, min(B[b].tail_local.z for bs in H.values() for b in bs) - .12) if H else None; return lies.Locks(arm, T, H, lock_skin()) if T and T.F else None
    def sure(s, b):
        if b not in s.seen: s.seen[b] = min(1., 1.5 * float(np.mean([s.film.hangs(b, t)[1] for t in range(0, s.n, 5)])))
        return s.seen[b]
    def fall(s, c, bs, tg, led, D):
        """Where a lock of hair would come to rest now: what lies on her along the way it lies, wherever her skin has taken that; what hangs free, as it was drawn, turned with her head but still tilted for the most part (a ponytail has a tie, and tears if it bends right there); what lay on her and does no more, straight down. The film is believed only for what hangs free, and as far as it is sure over the whole clip."""
        Y = lies.yaw(D); path, lie = s.locks.path(c) if s.locks else (None, [0.] * len(bs)); lay = s.locks.at[c]['lie'] if s.locks else lie; out = [tg[0]]; Q = D; limp = RIGI.get('hair', {}).get(c, {}).get('limp')
        for i, b in enumerate(bs):
            L = (tg[i + 1] - tg[i]).length; d0 = rest_dir(arm, b); d = (D @ d0).lerp((Y @ d0).lerp(Vector((0, 0, -1)), lay[i]), lies.ramp((-d0.z - .1) / .4) * max(.35 + .65 * lay[i], LIMP if limp else 0.)).normalized()
            if led: d = d.lerp(D @ led[i][0], s.sure(b) * (1 - lay[i])).normalized()
            if lie[i] > 0: a, w = s.locks.along(path, out[-1], L); lie[i] *= w; d = d.lerp(a, lie[i]).normalized()
            e = Q @ d0; a = math.degrees(e.angle(d, 0.)); m = BEND * (1 + lay[i])
            if a > m: d = e.slerp(d, (m + .7 * m * math.tanh((a - m) / (.7 * m))) / a)      # a lock bends at a joint, it does not fold: a head thrown back takes its ponytail along
            out.append(out[-1] + d * L); Q = e.rotation_difference(d) @ Q
        return out, lie
    def trail(s, c, bs, X, Xp, cf, t, g):
        """One step of a tail. Every joint pulls its bone back to its rest place on the bone BEFORE it, as that is now, not to where a stiff tail would have it: what the hips do runs down it as a wave, later and larger toward the tip (a professional's tail: the tip bends 2 to 5 times as much as the root, 4 to 9 frames later).
        And it is never quite still: a slow sway of its own, later at every joint, larger where she acts. Ears only trail."""
        p = P[bs[0]].parent.name; Q = delta(p); n = len(bs); own = 0. if p == 'head' else cf['wag'] * (1 + 1.8 * float(np.interp(t, np.arange(len(s.live)), s.live)) if s.live is not None else 1); a = s.beat * t + (1.1 if c.endswith('.R') else 0.); out = [X[0]]
        for i, b in enumerate(bs):
            d = Q @ rest_dir(arm, b); u = (i + .5) / n; side = d.cross(Vector((1, 0, 0)))
            if own and side.length > .1: d = Quaternion(side, math.radians(own * (1.6 + 3.2 * u) * math.sin(a - 2.6 * u))) @ d
            L = B[b].length; tg = X[i] + d * L; nx = X[i + 1] + (X[i + 1] - Xp[i + 1]) * (1 - cf['damp']) + g; nx = nx.lerp(tg, cf['stiff'] * (1.25 - .6 * u)); Xp[i + 1] = X[i + 1]
            dd = (nx - X[i]).normalized(); a_ = d.angle(dd, 0.); lim = math.radians(cf['limit']) * (.6 + .4 * u); soft_ = lim * math.tanh(a_ / lim)      # no stop to hit: ever stiffer toward the limit
            if a_ > 1e-4: dd = d.slerp(dd, soft_ / a_)
            X[i + 1] = X[i] + dd * L; Q = (Q @ rest_dir(arm, b)).rotation_difference(dd) @ Q
    def note(s, t):
        """What the hair must know of this third of a frame, for `hair`: how her head carries it, her trunk, her arms, the film."""
        if s.locks: s.locks.t.pose(skin=False)
        H = {c: bs for c, bs in CH.items() if kind_of(c) == 'hair'}; led = {c: [s.film.hangs(b, t) for b in bs] for c, bs in H.items()} if s.film is not None else {}
        if H: s.shots.append(dict(t=t, D=delta('head'), hips=np.array(arm.matrix_world @ P['hips'].matrix), M=s.locks.t.M if s.locks else None, arms=[(*wpos(nm + b), *wpos(nm + b, 'tail'), cap_of(nm + b)) for nm, _ in SIDES.values() for b in ('UpperArm', 'LowerArm')], at={c: [wpos(bs[0])] + [wpos(b, 'tail') for b in bs] for c, bs in H.items()}, led={c: v for c, v in led.items() if all(v)}))
    def swing(s, q, dt):
        """A third of a frame of the hanging hair with nothing in its way."""
        cf = s.conf['hair']; g = Vector((0, 0, -9.8)); lim = math.radians(cf['limit'])
        if s.locks: s.locks.t.M = q['M']
        for c, tg in q['at'].items():
            led = q['led'].get(c) or []; tg, lie = s.fall(c, CH[c], tg, led, q['D']); X, Xp = s.x.setdefault(c, [x.copy() for x in tg]), s.p.setdefault(c, [x.copy() for x in tg]); X[0] = tg[0]
            for i in range(1, len(X)): nx = X[i] + (X[i] - Xp[i]) * (1 - cf['damp']) + g * cf['grav'] * dt * dt; nx = nx.lerp(tg[i], max(LED * led[i - 1][1] * (1 - lie[i - 1]) if led else 0., cf['stiff'] * (1. if i == 1 else .7), .3 * lie[i - 1])); Xp[i] = X[i]; X[i] = nx
            for i in range(1, len(X)): td, dd = (tg[i] - tg[i - 1]), (X[i] - X[i - 1]).normalized(); L = td.length; td.normalize(); a = td.angle(dd, 0.); X[i] = X[i - 1] + (td.slerp(dd, lim / a).normalized() if a > lim else dd) * L      # inside a cone round where the body carries the bone
    def hair(s, D, dt):
        """All else is known: the hair swings through the clip and is laid on her and round her arms (lies.Settle). D: where each bone points, frame by frame. The skirt some of it lies on is where `steady_chains` has put it, not where it was as it swung: there it jumps."""
        if not s.shots: return
        n = len(D); sk = [i for i, b in enumerate(s.locks.t.names) if b.startswith(('skirt', 'tail_'))] if s.locks else []
        if sk:
            rel = []
            for f in range(n):
                for b, (q, l) in REC[f].items(): P[b].rotation_quaternion = q; P[b].location = l; P[b].scale = SIZE[f].get(b, (1., 1., 1.))
                upd(); s.locks.t.pose(skin=False); rel.append(np.linalg.inv(np.array(arm.matrix_world @ P['hips'].matrix)) @ s.locks.t.M[sk])
            for q in s.shots: x = q['t'] - 2 / 3; f = math.floor(x); u = x - f; a, b = (rel[i % n if s.loop else min(max(i, 0), n - 1)] for i in (f, f + 1)); q['M'][sk] = q['hips'] @ (a * (1 - u) + b * u)      # (a frame is written down after its last third)
        F = []
        for i, q in enumerate(s.shots):
            s.swing(q, dt)
            if len(s.shots) - i <= 3 * n and (len(s.shots) - i) % 3 == 1: F.append((q, {c: np.array(s.x[c]) for c in q['at']}))
        S = lies.Settle(s.locks and s.locks.t, [q['M'] for q, _ in F], [q['arms'] for q, _ in F], s.loop, s.conf['hair']['pad'], DRESSED if 'sleeve' in RIGI['classes'].values() else 0.); H = np.array([q['D'].to_matrix() for q, _ in F])
        for c in F[0][1]:
            Y = S.lay(s.locks.at[c], H, np.array([x[c] for _, x in F])) if s.locks else [x[c] for _, x in F]
            for f, d in enumerate(D): d.update({b: Vector(Y[f][i + 1] - Y[f][i]).normalized() for i, b in enumerate(CH[c])})
    def step(s, dt, t=0.):
        g = Vector((0, 0, -9.8))
        legs = [(wpos(SIDES[sd][0] + b), wpos(SIDES[sd][0] + b, 'tail'), cap_of(SIDES[sd][0] + b)) for sd in SIDES for b in ('UpperLeg', 'LowerLeg')]
        s.note(t)
        for c, bs in CH.items():
            k = kind_of(c); cf = s.conf[k]
            if k == 'hair': continue                                      # once all it lies on is known (hair)
            tg = [wpos(bs[0])] + [wpos(b, 'tail') for b in bs]
            if k == 'skirt':                                              # a skirt too long for a crouch is squashed, as in a drawing: spread outward it stands like a tent
                low = min(1., max(.6, (tg[0].z - .016) / max(tg[0].z - tg[-1].z, 1e-6))); tg = [tg[0]] + [tg[0] + (q - tg[0]) * low for q in tg[1:]]; s.low[c] = low
            led = [s.film.hangs(b, t) for b in bs] if s.film is not None else []; led = led if led and all(led) else []
            if led:                                                       # the film shows how it hangs and swings: followed, not guessed; what is below still keeps it off her
                D = delta('hips'); r = [tg[0]]
                if k == 'skirt':                                          # it may swing in as far as the robe under it lets it, no further
                    o = (tg[0] - wpos('hips')); o.z = 0.; o = (D.inverted() @ o).normalized(); lo_ = (D.inverted() @ (tg[1] - tg[0]).normalized()).dot(o) - .07; e = max(0., lo_ - led[0][0].dot(o)); led = [((d + o * e).normalized(), w_) for d, w_ in led]
                for i, (d, _) in enumerate(led): r.append(r[-1] + D @ d * (tg[i + 1] - tg[i]).length)
                tg = r
            if c not in s.x: s.x[c] = [q.copy() for q in tg]; s.p[c] = [q.copy() for q in tg]
            X, Xp = s.x[c], s.p[c]; X[0] = tg[0]
            if k == 'tail': s.trail(c, bs, X, Xp, cf, t, g * cf['grav'] * dt * dt)
            for i in range(1, len(X)) if k != 'tail' else ():
                nx = X[i] + (X[i] - Xp[i]) * (1 - cf['damp']) + g * cf['grav'] * dt * dt; nx = nx.lerp(tg[i], max(LED * led[i - 1][1] if led else 0., cf['stiff'] * (1. if i == 1 else .7))); Xp[i] = X[i]; X[i] = nx
            for turn in range(2):
                for i in range(1, len(X)):
                    L = (tg[i] - tg[i - 1]).length; d = X[i] - X[i - 1]
                    if d.length > 1e-9 and k != 'tail':               # inside a cone round where the body carries the bone
                        td = (tg[i] - tg[i - 1]).normalized(); dd = d.normalized(); a_ = td.angle(dd, 0.); lim = math.radians(cf['limit'])
                        if a_ > lim: dd = td.slerp(dd, lim / a_)
                        X[i] = X[i - 1] + dd.normalized() * L
                    pen, out = hull_pen(X[i], ('head',) if k == 'skirt' else None)
                    if k == 'tail': pen -= max(0., hull_pen(tg[i])[0] + cf['pad'])      # rooted in her seat or her hair: only what is further in than where she carries it
                    if out is not None and pen + cf['pad'] > 0: X[i] = X[i] + out * (pen + cf['pad'])
                    for a, b, r in (legs if k in ('skirt', 'sleeve') else []):
                        ab = b - a; tt = max(0, min(1, (X[i] - a).dot(ab) / max(ab.length_squared, 1e-9))); cc = a + ab * tt; dd = X[i] - cc
                        if dd.length < r + cf['pad']: X[i] = cc + (dd.normalized() if dd.length > 1e-7 else Vector((0, -1, 0))) * (r + cf['pad'])
            if k == 'skirt' and legs:                                     # a knee comes through between two columns as well as at their joints: at every height the wall lies outside the leg behind it
                h_ = wpos('hips'); o = tg[0] - h_; o.z = 0.; o = o.normalized() if o.length > 1e-6 else Vector((0, -1, 0)); half = math.sin(math.pi / max(3, sum(x.startswith('skirt') for x in CH)))
                for i in range(1, len(X)):
                    for f_ in (.35, .7, 1.):
                        q = X[i - 1].lerp(X[i], f_); more = 0.
                        for a, b, r in legs:
                            u = (a.z - q.z) / max(a.z - b.z, 1e-6)
                            if not -.05 <= u <= 1.05: continue
                            cc = a + (b - a) * u - h_; cc.z = 0.; lat = max(0., abs(cc.cross(o).z) - half * max((q - h_).dot(o), 0.)); R_ = r + cf['pad'] + .004
                            if lat < R_ and cc.dot(o) > -r: more = max(more, cc.dot(o) + math.sqrt(R_ * R_ - lat * lat) - (q - h_).dot(o))
                        if more > 0: X[i] = X[i] + o * min(more / f_, .05)
            if k == 'skirt':                                              # cloth lies on the floor, never in it: what does not fit spreads outward
                for i in range(1, len(X)):
                    lo = .012 + .02 * (len(X) - 1 - i)
                    if X[i].z < lo:
                        L = (tg[i] - tg[i - 1]).length; o = X[i] - wpos('hips'); o.z = 0; o = o.normalized() if o.length > 1e-6 else Vector((0, -1, 0)); dz = max(-L, min(L, lo - X[i - 1].z))
                        X[i] = X[i - 1] + o * math.sqrt(max(0., L * L - dz * dz)) + Vector((0, 0, dz)); Xp[i] = X[i].copy()
            for i, b in enumerate(bs):
                if i: upd()
                want = X[i + 1] - wpos(b)
                if want.length > 1e-7: set_world(arm, b, rest_dir(arm, b).rotation_difference(want.normalized()))
            if c in s.low: P[bs[0]].scale = (1., s.low[c], 1.)
        upd()

# ------------------------------------------------------------ bake
def contact_locks(c, f):
    """For each foot: (where its ankle is pinned, weight) at frame f. Pinned where the forward pose puts it at the contact's
    first frame; a loop's span may run past the end (the next cycle, one `travel` further on)."""
    out = {}
    for sd, spans in c.contacts.items():
        out[sd] = None
        for a, b in spans:
            ff, wrap = f, False
            if c.loop and ff < a and a <= ff + c.frames < b: ff += c.frames; wrap = True
            if not (a <= ff < b): continue
            if (sd, a) not in LOCKS:
                cy = CYCLE[0]; CYCLE[0] = 0; pose_frame(c, a % c.frames if c.loop else a); LOCKS[(sd, a)] = wpos(SIDES[sd][0] + 'LowerLeg', 'tail').copy(); CYCLE[0] = cy
                if c.loop and a >= c.frames: LOCKS[(sd, a)] += c.travel
            T = LOCKS[(sd, a)] - (c.travel if wrap else Vector()) + c.travel * CYCLE[0]
            out[sd] = (T, max(0., min(1., (ff - a + 1) / 2, (b - ff) / 2)))
    return out

ARMS = [nm + b for nm, _ in SIDES.values() for b in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand')]; LOCKS = {}; REC = []; SIZE = []; prevq = {}; CYCLE = [0]; RUN = {}
def solve_pass(c, conf):
    """Where the arms and hands need help, worked out over the whole clip: every frame says what it lacks, the slowest curve that gives it is laid over them, and they are asked again."""
    CURVE.clear(); LOCKS.clear(); c.soft = {}; d = solve_hips(c); n = c.frames + (0 if c.loop else 1); pad = conf.get('arm_pad', .004)
    if d > .004: print(f'NOTE {c.name}: the hips are up to {d * 1000:.0f} mm too high for the legs to reach their plants (lowered by the solve): key root.z lower or shorten the step')
    for i in range(5):
        NEED.clear(); rot = {b: [] for b in ARMS}
        for f in range(n):
            pose_frame(c, f, contact_lock=contact_locks(c, f), pad=pad, ask=True)
            for b in ARMS: rot[b].append(tuple(P[b].rotation_quaternion))
        left = {k: np.array([v.get(f, (0.,) * len(next(iter(v.values())))) for f in range(n)]) for k, v in NEED.items()}; big = {k: float(np.linalg.norm(x, axis=1).max()) for k, x in left.items()}
        if all(b < (.0012 if k[0] == 'hand' else .8) for k, b in big.items()): break
        for k, x in left.items():
            if big[k] > 1e-6: CURVE[k] = slow(c, CURVE.get(k, 0.) + x)
    for k, b in big.items():
        if b > (.006 if k[0] == 'hand' else 4.): print(f'NOTE {c.name}: {"a hand" if k[0] == "hand" else "an arm"} ({k[1]}) stays {b * (1000 if k[0] == "hand" else 1):.0f} {"mm" if k[0] == "hand" else "deg"} inside her somewhere: key it further out')
    for sd, x in armfacts.settle(NS, c, rot).items(): CURVE['swing', sd] = x

def steady_chains(c, D, UP, kinds):
    """The skirt's columns and tails over the whole clip, no frame on its own (steady.ease; the hair was laid so: Springs.hair); back into REC as each bone's own rotation. D: where each bone points (a skirt's as seen from the
    hips), UP: how the bone it hangs from is turned."""
    bs = list(D[0]) if D else []; N = max(1, len({b.split('.')[0] for b in bs if b.startswith('skirt')})); E = {}
    for k in kinds:
        q = [b for b in bs if b.startswith(k)]
        if not q: continue
        th = [2 * math.pi * int(b[5:].split('.')[0]) / N for b in q] if k == 'skirt' else None; X = steady.ease(np.array([[list(d[b]) for b in q] for d in D]), None if th is None else np.array([(math.sin(t), -math.cos(t), 0) for t in th]), c.loop, dict(skirt=.045).get(k, .11)) if k != 'hair' else np.array([[list(d[b]) for b in q] for d in D]); E.update({b: X[:, i] for i, b in enumerate(q)})
    for f, r in enumerate(REC):
        Q = {b: rest_dir(arm, b).rotation_difference(Vector(e[f])) for b, e in E.items()}
        for b in E: p = P[b].parent.name; rl = B[b].matrix_local.to_3x3().to_quaternion(); r[b] = (rl.inverted() @ (Q[p] if p in Q else UP[f][b]).inverted() @ Q[b] @ rl, r[b][1])

def bake(c, conf, springs=True, data=None):
    name = c.name + ('' if springs else '_lod'); arm.animation_data_create(); arm.animation_data.action = None   # no action while simulating: it would be played back over the pose
    film = c.take if getattr(c, 'take', None) and c.take.cloth and 'free' not in c.springs else None; lent = Lent.of(c, c.frames + (0 if c.loop else 1)) if springs else None; flesh = soft.Swing(NS, RIGI, c.springs.get('soft')) if springs else None; sp = Springs(conf.get('springs', {}) | {k: v for k, v in c.springs.items() if k not in ('free', 'soft')}, film, c.frames, c.loop, library.lively(c) if c.take else None, flesh); LOCKS.clear(); sub = 3; n = c.frames + (0 if c.loop else 1)
    pre = c.frames * (1 if c.frames >= 120 else 2) if c.loop else 12; faces = face_parts(); MS = []; HIPS, UPS = [], []; SK = [b.name for b in B if b.name.startswith(('skirt', 'hair', 'tail_')) and '.' in b.name and P[b.name].parent]; rest_i = {b.name: b.matrix_local.inverted() for b in B}
    for i in range(-pre if springs and not lent else 0, n):      # nothing in the simple version remembers a run-up
        f = i % c.frames if c.loop else max(i, 0); CYCLE[0] = i // c.frames if c.loop else 0
        for k in range(sub if springs and not lent else 1):
            t = f + k / sub; cl = contact_locks(c, f); info = pose_frame(c, t, contact_lock=cl, pad=conf.get('arm_pad', .004))
            if lent: lent.put(f); prop.show(NS, c, t); continue
            motion.follow(arm); prop.show(NS, c, t)
            if springs: flesh.step(1 / c.fps / sub, 1. if c.loop else eased((c.frames - t) / 9.)); sp.step(1 / c.fps / sub, max(t, 0.))
            else: motion.hang(arm, .85)
        if i >= 0: hq = {'skirt': delta('hips').inverted(), 'hair': Quaternion()}; HIPS.append({b: hq[b[:5] if b[0] == 's' else 'hair'] @ motion.world_dir(arm, b) for b in SK}); UPS.append({b: hq[b[:5] if b[0] == 's' else 'hair'] @ delta(P[b].parent.name) for b in SK})
        if SLV.on: MS.append([np.array(P[n_].matrix @ rest_i[n_]) for n_ in SLV.names])
        if i < 0: continue
        back = B['hips'].matrix_local.to_3x3().inverted() @ (c.travel * CYCLE[0])
        REC.append({pb.name: (pb.rotation_quaternion.copy(), pb.location - back if pb.name == 'hips' else pb.location.copy()) for pb in P}); SIZE.append({pb.name: tuple(pb.scale) for pb in P if max(abs(x - 1) for x in pb.scale) > 1e-4})
        if data is not None:
            upd() if c.marks else None; data.append(dict(frame=i + 1, marks=prop.marks(NS, c, i), fix=info['fix'], contact={sd: bool(info['plant'][sd]) if sd in info.get('plant', {}) else bool(cl.get(sd) and cl[sd][1] >= .99) for sd in SIDES},
                             down=info.get('down'), ankle={sd: list(wpos(SIDES[sd][0] + 'LowerLeg', 'tail')) for sd in SIDES}, toe={sd: list(wpos(SIDES[sd][0] + 'Toes', 'tail')) for sd in SIDES},
                             root=list(wpos('hips')), top=max((arm.matrix_world @ q).z for pb in P if pb.name in ('leftHand', 'rightHand') or pb.name.startswith('prop_') for q in (pb.head, pb.tail)), rot={pb.name: list(pb.rotation_quaternion) for pb in P if not pb.name.startswith(('hair', 'skirt', 'sleeve', 'tail_')) and not pb.name.endswith(soft.SUF)}))
    if lent: MS = [MS[i % c.frames if c.loop else 0] for i in range(-pre, 0)] + MS if MS else MS      # as long a run-up as in a full bake: the cloth remembers it
    if c.loop and springs and not lent:                                # the springs' last frames ease into the first: a seamless loop
        K = min(6, len(REC) // 3)
        for j in range(K):
            w = (j + 1) / (K + 1); r = REC[len(REC) - K + j]
            for b, (q, l) in r.items():
                if b.startswith(('hair', 'sleeve', 'skirt', 'tail_')) or b.endswith(soft.SUF): q0 = REC[0][b][0]; r[b] = (q.slerp(q0 if q.dot(q0) >= 0 else -q0, w), l.lerp(REC[0][b][1], w))
    if not lent: steady_chains(c, HIPS, UPS, ('skirt', 'tail_')); hems.over(NS, c, REC, SIZE); springs and sp.hair(HIPS, 1 / c.fps / sub); steady_chains(c, HIPS, UPS, ('hair',))
    if springs: yield_.bake(NS, c, REC, SIZE, MS, SLV.names if SLV.on else None, len(MS) - n)
    if os.environ.get('MQ_LEND') and springs and not lent: Lent.keep(os.environ['MQ_LEND'])
    if SLV.on: RUN[name] = dict(Ms=np.array(MS)[:, :, :3], pre=len(MS) - n)      # the sleeves are laid apart from all this, once everything they hang from and rest on is known (fall.py)
    act = bpy.data.actions.new(name); arm.animation_data.action = act
    for i, r in enumerate(REC):
        for b, (q, l) in r.items():
            pb = P[b]; q = q if i == 0 or q.dot(prevq.get(b, q)) >= 0 else -q; prevq[b] = q   # one hemisphere: no flips between keys
            pb.rotation_quaternion = q; pb.keyframe_insert('rotation_quaternion', frame=i + 1)
            if b == 'hips' or b.startswith('sleeve_') or 'Slip' in b or b.endswith(('ElbowHelper', 'KneeHelper', soft.SUF)): pb.location = l; pb.keyframe_insert('location', frame=i + 1)
    for b in {b for r in SIZE for b in r}:                                 # joints and fingers that swell as they fold
        for i, r in enumerate(SIZE): P[b].scale = r.get(b, (1., 1., 1.)); P[b].keyframe_insert('scale', frame=i + 1)
    REC.clear(); SIZE.clear(); prevq.clear()
    for o in faces:                                                    # the face's keys, one action per clip
        if not any(k.startswith('face.') for k in c.keys): break
        kd = o.data.shape_keys; kd.animation_data_create(); fa = bpy.data.actions.new(name + '_' + o.name); kd.animation_data.action = fa
        for i in range(n):
            face(c, i % c.frames if c.loop else i, [o])
            for kb in kd.key_blocks[1:]: kb.keyframe_insert('value', frame=i + 1)
        tr = kd.animation_data.nla_tracks.new(); tr.name = name; tr.strips.new(name, 1, fa); kd.animation_data.action = None
    tr = arm.animation_data.nla_tracks.new(); tr.name = name; tr.strips.new(name, 1, act); arm.animation_data.action = None
    return act, n

class Lent:
    """Hair, skirt and soft parts as the clip's last bake had them, for a candidate that differs in an arm (vary.py): neither is simulated again, and a third of the poses do. MQ_LEND=FILE: written by the first bake, read by the others; and by the full bake of the one that was taken (takes.py), so that its cloth falls as it did on the sheet."""
    def __init__(s, f): D = np.load(f); s.b = [str(x) for x in D['bones']]; s.q, s.s, s.l = D['q'], D['s'], D['l']
    @staticmethod
    def of(c, n):
        f = os.environ.get('MQ_LEND'); L = Lent(f) if f and os.path.exists(f) else None; return L if L and len(L.q) == n and not c.travel.length else None
    def put(s, f):
        for i, b in enumerate(s.b): P[b].rotation_quaternion = s.q[f, i]; P[b].scale = s.s[f, i]; P[b].location = s.l[f, i]
        upd()
    @staticmethod
    def keep(f): bs = sorted(b for b in REC[0] if b.startswith(('hair', 'skirt', 'tail_')) or b.endswith(soft.SUF)); np.savez(f + '.tmp.npz', bones=np.array(bs), q=np.array([[r[b][0] for b in bs] for r in REC]), l=np.array([[r[b][1] for b in bs] for r in REC]), s=np.array([[z.get(b, (1., 1., 1.)) for b in bs] for z in SIZE])); os.replace(f + '.tmp.npz', f)

def deform(on):
    for o in bpy.data.objects:
        for m in getattr(o, 'modifiers', []):
            if m.type == 'ARMATURE': m.show_viewport = on; m.show_render = on

def meshes_out(out):
    """While solving, the meshes leave the view layer: every posing step re-evaluates the scene, and 80 parts make that 5x slower."""
    ms = [o for o in bpy.data.objects if o.type == 'MESH']
    if out:
        HID.update({o.name: o.hide_get() for o in ms if o.name in bpy.context.view_layer.objects})
        for o in ms:
            for c in list(o.users_collection): HOME.setdefault(o.name, []).append(c); c.objects.unlink(o)
    else:
        for o in ms:
            for c in HOME.pop(o.name, []): c.objects.link(o)
        upd()
        for o in ms: o.hide_set(HID.get(o.name, False))
HID = {}; HOME = {}

def only_tracks(names):
    """Rebuild the NLA tracks of the rig and of every face from the baked actions: only these clips. The glTF exporter
    writes every track, muted or not (anim.glb and anim_lod.glb would come out identical)."""
    for ad, suffix in [(arm.animation_data, '')] + [(o.data.shape_keys.animation_data, '_' + o.name) for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and o.data.shape_keys.animation_data]:
        ad.action = None
        for t in list(ad.nla_tracks): ad.nla_tracks.remove(t)
        for n in names:
            act = bpy.data.actions.get(n + suffix)
            if act: t = ad.nla_tracks.new(); t.name = n; t.strips.new(n, 1, act)

def export(path, names):
    only_tracks(names)
    for o in bpy.data.objects:
        try: o.select_set(True)
        except RuntimeError: pass
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_yup=True, export_extras=True, export_morph=True, export_morph_normal=False,
                              export_skins=True, export_animations=True, export_animation_mode='NLA_TRACKS', export_force_sampling=True, export_anim_slide_to_zero=True)

def measure_fold(moves):
    """Where her hands can lie folded (moves.fold): the pose is tried on her, and the hands go forward and up, the elbows out, by the least that takes both arms, wrist to fingertips, out of her clothes.
    None: no room (a wide skirt, short arms): they hang."""
    best = None
    for e, fz, fy in sorted(((e, z, y) for e in (0, 8, 16, 24) for z in (0., .012, .02, .03, .045) for y in (0., -.012, -.024, -.036, -.05)), key=lambda q: q[0] / 10 + q[1] / .009 - q[2] / .015):      # up is the last resort: hands held high are not at rest
       
        BODY['fold'] = (fy, fz, e); CURVE.clear(); c = Clip('_fold', 1); moves.settle(c, 0); pose_frame(c, 0); CLIPS.pop('_fold', None); p = 0.
        for nm, _ in SIDES.values():
            q = [(wpos(nm + b), wpos(nm + b, 'tail'), k * cap_of(nm + b)) for b, k in (('UpperArm', .9), ('LowerArm', .9), ('Hand', .7))] + [(wpos(nm + f + g), wpos(nm + f + g, 'tail'), .004) for f in FING[1:] for g in ('Intermediate', 'Distal') if nm + f + g in P]
            for a, b, r in q: p = max(p, *(hull_pen(a.lerp(b, t))[0] + r for t in (.55, 1.)))
        if best is None or p < best[0] - .0015: best = (p, BODY['fold'])
        if p <= .006: break
    BODY['fold'] = best[1] if best[0] <= .009 else None; CURVE.clear(); BODY['press'] = {}
    if BODY['fold']:                                                     # how deep her arms press her clothes at rest: no arm that does no more than that is in her body
        c = Clip('_fold', 1); moves.settle(c, 0); pose_frame(c, 0); CLIPS.pop('_fold', None); BODY['press'] = {sd: (max(hull_pen(q)[0] + r for q, r in arm_points(sd)[1:5]), max((hull_pen(arm.matrix_world @ P[b].matrix @ x)[0] for b, x in hand_skin(sd)), default=0.)) for sd in SIDES}
    reset(arm); upd()

def load_clips(ws):
    """Run clips.py, then clips/*.py, in one namespace: Clip, the body's measures (BODY, body heights) and the ready moves (mq/moves.py)."""
    import glob
    from mq import moves, adjust; adjust.BODY = BODY
    env = {'Clip': Clip, 'math': math, 'BODY': BODY}; moves.WS = ws; moves.Clip, moves.BODY, moves.chan, moves.ankle_up = Clip, BODY, chan, lambda pitch: sole_at('L', (0, 0), 0., pitch).z; env['moves'] = moves
    BOW[:] = [crossed.Bow(NS, moves._fat(moves._k()))] if RIGI.get('wide') else []; measure_fold(moves)
    for f in [ws + '/clips.py'] + sorted(glob.glob(ws + '/clips/*.py')):
        if os.path.exists(f): exec(compile(open(f).read(), os.path.basename(f), 'exec'), env)
    return env

def merge(ws):
    """Every clip in out/anim/*.json (that clips.py still has) into one file and the two GLBs."""
    out = {}
    for n in CLIPS:
        jf = f'{ws}/out/anim/{n}.json'
        if not os.path.exists(jf): print('NOTE not baked yet:', n); continue
        if not os.path.exists(f'{ws}/out/anim/{n}.gates.json'): print(f'NOTE {n} is only a draft: its sleeves are stiff')
        out.update(json.load(open(jf)))
        with bpy.data.libraries.load(f'{ws}/out/anim/{n}.blend') as (src, dst): dst.actions = [a for a in src.actions if a not in bpy.data.actions]
        if os.path.exists(f'{ws}/out/anim/{n}.lod'):
            with bpy.data.libraries.load(f'{ws}/out/anim/{n}.lod.blend') as (src, dst): dst.actions = [a for a in src.actions if a not in bpy.data.actions]
    arm.animation_data_create(); left = arm.animation_data.action
    for n in out:
        L = f'{ws}/out/anim/{n}'
        if os.path.exists(L + '.lod') and os.path.exists(L + '.gates.json') and RIGI.get('sheets'): fall.put(arm, ws, n, ','.join(f'{p}:{t}' for p, t in json.load(open(L + '.takes.json'))['now'].items()), pickle.load(open(L + '.lod', 'rb')))      # the simple version has the same body: the same sleeves
        [mantle.put(arm, ws, n, True, w_) for w_ in ('bags', 'cuffs', 'mantle', 'riders')]
    arm.animation_data.action = left; reset(arm)
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.data.shape_keys and 'fit' not in o.data.shape_keys.key_blocks: o.data.shape_keys.animation_data_create()
    json.dump(out, open(ws + '/out/anim.json', 'w')); only_tracks(list(out) + [n + '_lod' for n in out])
    for a in bpy.data.actions: a.use_fake_user = True
    bpy.ops.wm.save_as_mainfile(filepath=ws + '/out/anim.blend'); yield_.shed(bpy); export(ws + '/out/anim.glb', list(out)); export(ws + '/out/anim_lod.glb', [n + '_lod' for n in out]); [prop.stamp(ws + f'/out/{q}.glb', out) for q in ('anim', 'anim_lod')]
    print('EXPORTED anim.glb, anim_lod.glb:', ', '.join(f'{n} {d["frames"]}' for n, d in out.items()))

if __name__ == '__main__':
    A = sys.argv[sys.argv.index('--') + 1:]; WS = os.path.abspath(A[0]); want = A[1].split(',') if len(A) > 1 and A[1] and A[1] != '--merge' else None
    RIGI = json.load(open(WS + '/out/rig.json')); SLV = sleeve.Sleeves(arm, RIGI, bpy.data.objects); LOD = '--lod' in A; deform(False); measure(); measure_feet(); build_colliders(); CH = chains(); measure_hang(); conf = load_clips(WS).get('ANIM', {}); hands.mine(RIGI.get('shapes') or hands.ready(NS), conf.get('hands')); os.makedirs(WS + '/out/anim', exist_ok=True)
    bpy.context.scene.render.fps = 30; bpy.context.scene.render.fps_base = 1
    arm['mq_colliders'] = json.dumps(dict(capsules=CAPS, hulls={b: dict(z0=h['z0'], z1=h['z1'], radius=h['H'].round(4).tolist()) for b, h in HULLS.items()}))
    arm['mq_springs'] = json.dumps(dict(chains=CH | {k: v for k, v in RIGI['chains'].items() if k.startswith('sleeve')}, params=SPR, soft={b: dict(d, hz=soft.KIND[d['kind']][1], damp=soft.KIND[d['kind']][2], limit=soft.KIND[d['kind']][3]) for b, d in (RIGI.get('soft') or {}).items()}))
    if '--merge' in A: deform(True); merge(WS); sys.exit(0)
    for name, c in CLIPS.items():
        if want and name not in want: continue
        B_ = f'{WS}/out/anim/{name}'; meshes_out(True)
        if LOD:                                                        # the simple version: the same body as solved before, nothing hangs or swings; merge puts the sleeves of the other on it
            R = pickle.load(open(B_ + '.run', 'rb')); CURVE.update(R['curve']); DROP.update(R['drop']); c.take and c.take.__dict__.update(R['touch']); bake(c, conf, False); bpy.data.libraries.write(B_ + '.lod.blend', {a for a in bpy.data.actions if a.name.startswith(name + '_lod')}, fake_user=True, compress=True)
            pickle.dump(RUN[name + '_lod']['Ms'] if SLV.on else None, open(B_ + '.lod', 'wb')); print(f'LOD {name}'); continue
        solve_pass(c, conf); data = []; bake(c, conf, True, data)
        for _ in range(4):                                             # a hand that sank into her clothes as they really hang
            if not mantle.hands_out(NS, c, RIGI): break
            arm.animation_data.action = None; bpy.data.actions.remove(bpy.data.actions[name]); data.clear(); bake(c, conf, True, data)
        meshes_out(False); t = c.take if getattr(c, 'take', None) and c.take.cloth and 'free' not in c.springs else None
        pickle.dump(RUN.get(name, {}) | dict(curve=dict(CURVE), drop=dict(DROP), touch={k: getattr(c.take, k) for k in ('table', 'now') if hasattr(c.take, k)}, loop=c.frames if c.loop else 0, fps=c.fps, each=c.sleeves, film=t and dict(name=t.name, mirror=t.mirror, own=t.own, when=[float(t.when(f)) for f in range(c.frames + 1)])), open(B_ + '.run', 'wb'))
        json.dump({name: dict(frames=c.frames, loop=c.loop, fps=c.fps, travel=list(c.travel), contacts=c.contacts, marks=[m for d in data for m in d.pop('marks')], held=list(c.held), film=next((n for n in ([os.path.basename(c.take.src).split('.')[0]] if c.take else []) if os.path.exists(f'{WS}/out/film/{n}.fit.npz')), None), **(dict(when=[round(c.take.when(f), 2) for f in range(c.frames + 1)]) if c.take and c.take.tm is not None else {}), data=data)}, open(f'{WS}/out/anim/{name}.json', 'w'))
        deform(True); bpy.ops.wm.save_as_mainfile(filepath=f'{WS}/out/anim/{name}.blend', copy=True); deform(False)
        print(f'BAKED {name}: {c.frames} frames, arm fixes up to {max([max(d["fix"].values()) for d in data] + [0]):.0f} deg')
