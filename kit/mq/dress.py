"""Dressing room: a new character from finished ones. Body and face of one run, hair and outfit of any others, body sliders, colours.
  blender -b --disable-autoexec -P mq/dress.py -- WORKSPACE      (./mq.sh dress)   reads WORKSPACE/look.py, writes out/model.blend, build.json, model.glb
After it the normal steps run on the result: ./mq.sh rig, ./mq.sh anim.

look.py:  LOOK = dict(body='kaede', hair='mei', outfit='kaede',                  # runs (folders beside this workspace) that have out/rig.blend
                      shape=dict(legs=1.1, head=.95, hips=1.08, bust=.5),   # SLIDERS below; 1 = as modelled (bust, belly, seat: 0)
                      tint=dict(hair='#c86a7a'), without=['bow_*'], extra={'mei': ['comb_*']})

Why it works: every model has the same thirteen joints and the same kinds of part, and rig.py gives every vertex of every part its bones.
So one warp moves anything from one skeleton to another: each bone carries its part of the mesh to the new bone's place, length, direction
and thickness, blended by the weights. A slider is the same warp onto the character's own changed skeleton, so clothes, hair and body
change together; an outfit from someone else is warped from her skeleton to this one, then kept off this body at the distance it had."""
import bpy, sys, os, json, math, fnmatch
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

SLIDERS = dict(legs=1., torso=1., arms=1., neck=1., head=1., hands=1., feet=1.,            # lengths and sizes
               shoulders=1., chest=1., waist=1., hips=1., arm_width=1., leg_width=1.,        # widths
               bust=0., belly=0., seat=0., hair_length=1.)                                  # rounds (0..1 and beyond), hair below the chin
TORSO = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'head']
FING = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')
FACE_MATS = {'face', 'eye', 'mouth', 'eyecell', 'mouthcell'}

def A(v): return np.array(v, float)
def unit(v): n = np.linalg.norm(v); return v / n if n > 1e-9 else v

class Source:
    """A finished run: its parts as modelled, the bones of its rig, and each vertex's weights (helpers and chains folded into their bones)."""
    def __init__(s, root, run):
        s.run = run; s.dir = f'{root}/{run}/out'; s.info = json.load(open(s.dir + '/build.json')); s.cls = json.load(open(s.dir + '/rig.json'))['classes']
        with bpy.data.libraries.load(s.dir + '/rig.blend') as (a, b): b.objects = list(a.objects)
        rig = {o.name.rsplit('.0', 1)[0] if o.name.rsplit('.', 1)[-1].isdigit() else o.name: o for o in b.objects if o}; arm = next(o for o in b.objects if o and o.type == 'ARMATURE')
        s.bones = {x.name: (A(x.head_local), A(x.tail_local)) for x in arm.data.bones}; s.W = {}; kds = {}
        for o in b.objects:
            if not o or o.type != 'MESH': continue
            gi = {g.index: fold(arm.data.bones[g.name].parent.name if g.name.startswith('sleeve_') and g.name in arm.data.bones and arm.data.bones[g.name].parent else g.name) for g in o.vertex_groups}; n = o.name if o.name in s.info['parts'] else o.name.rsplit('.', 1)[0]
            kd = KDTree(len(o.data.vertices)); [kd.insert(v.co, v.index) for v in o.data.vertices]; kd.balance()
            kds[n] = (kd, [[(gi[g.group], g.weight) for g in v.groups] for v in o.data.vertices])
        for o in list(b.objects):
            if o: bpy.data.objects.remove(o)
        with bpy.data.libraries.load(s.dir + '/model.blend') as (a, b): b.objects = [n for n in a.objects]
        s.ob = {}
        for o in b.objects:
            if not o or o.type != 'MESH': continue
            n = o.name if o.name in s.info['parts'] else o.name.rsplit('.', 1)[0]
            if n in s.info['parts']: s.ob[n] = o
        for n, o in s.ob.items():
            if n in kds: kd, w = kds[n]; s.W[n] = [w[kd.find(v.co)[1]] for v in o.data.vertices]
            else: s.W[n] = [[('head', 1.)]] * len(o.data.vertices)
        V = np.array([v.co for v in s.ob['body'].data.vertices]); s.body = V; s.radius = {}
        names = [b for b in s.bones if fold(b) == b and not b.endswith(('Helper', 'Twist', 'Soft'))]; D = np.stack([seg_dist(V, *s.bones[b]) for b in names], 1); own = D.argmin(1)
        for i, b in enumerate(names):
            m = own == i
            if m.sum() > 5: s.radius[b] = float(np.median(D[m, i]))
        f = s.info.get('face') or {}; s.face = f

    def slot(s, n):
        """hair | outfit | face | body: what a part belongs to."""
        o = s.ob[n]; m = o.get('mat', '')
        if n == 'body' or n.startswith('hand.') or n.startswith('ear'): return 'body' if not n.startswith('ear') else 'face'
        if m in FACE_MATS: return 'face'
        if m == 'hair' and (n.startswith('hair') or s.cls.get(n) in ('hair', 'head')): return 'hair'
        return 'outfit'

def fold(b):
    """The bone whose move a vertex shares: helpers and twist bones their limb's, hair the head's; a skirt and a hanging sleeve keep frames of their own."""
    if b.endswith('Helper'): sd = 'left' if b.startswith('left') else 'right'; k = b[len(sd):-6]; return sd + {'Shoulder': 'UpperArm', k if k.startswith('Slip') else '': 'UpperArm', 'Elbow': 'LowerArm', 'Knee': 'LowerLeg'}[k]
    if b.endswith('Soft'): return {'Bust': 'chest', 'Seat': 'hips', 'belly': 'spine'}.get(b.replace('left', '').replace('right', '')[:-4]) or b.replace('ThighSoft', 'UpperLeg')
    if b.endswith('ForearmTwist'): return b.replace('ForearmTwist', 'LowerArm')
    if b.startswith('hair'): return 'hair'
    if b.startswith('skirt'): return 'skirt'
    if b.startswith('sleeve_'): return ('left' if 'left' in b else 'right') + 'LowerArm'
    for f in FING:
        if f in b: return ('left' if b.startswith('left') else 'right') + 'Hand'
    return b

def seg_dist(X, p, q):
    d = q - p; t = np.clip((X - p) @ d / (d @ d + 1e-12), 0, 1); return np.linalg.norm(X - p - t[:, None] * d, axis=1)

# ------------------------------------------------------------ the new skeleton
def reshape(src, sh):
    """The character's own bones after the sliders: directions stay, lengths change from the hips out; the feet stay on the floor."""
    B = src.bones; N = {}; L = lambda b: B[b][1] - B[b][0]
    leg = B['leftUpperLeg'][0][2] - B['leftFoot'][0][2]; lift = leg * (sh['legs'] - 1) + B['leftFoot'][0][2] * (sh['feet'] - 1)
    pos = B['hips'][0] + A([0, 0, lift]); k = {'hips': sh['torso'], 'spine': sh['torso'], 'chest': sh['torso'], 'upperChest': sh['torso'], 'neck': sh['neck'], 'head': sh['head']}
    for b in TORSO: N[b] = (pos, pos + L(b) * k[b]); pos = N[b][1]
    for sd in ('left', 'right'):
        base = N['upperChest'][0] + (B[sd + 'Shoulder'][0] - B['upperChest'][0]) * A([sh['shoulders'], 1, sh['torso']]); p = base
        d = L(sd + 'Shoulder') * A([sh['shoulders'], 1, 1]); N[sd + 'Shoulder'] = (p, p + d); p = p + d
        for b, f in ((sd + 'UpperArm', sh['arms']), (sd + 'LowerArm', sh['arms']), (sd + 'Hand', sh['hands'])): N[b] = (p, p + L(b) * f); p = N[b][1]
        p = N['hips'][0] + (B[sd + 'UpperLeg'][0] - B['hips'][0]) * A([sh['hips'], 1, 1])
        for b, f in ((sd + 'UpperLeg', sh['legs']), (sd + 'LowerLeg', sh['legs']), (sd + 'Foot', sh['feet']), (sd + 'Toes', sh['feet'])):
            N[b] = (p, p + L(b) * f); p = N[b][1]
        # feet flat and where they stood, as wide as the hips took them
    return N

WIDTH = {'hips': 'hips', 'spine': 'waist', 'chest': 'chest', 'upperChest': 'chest', 'neck': 'neck', 'UpperArm': 'arm_width', 'LowerArm': 'arm_width', 'UpperLeg': 'leg_width', 'LowerLeg': 'leg_width', 'Shoulder': 'arm_width'}
def own_width(b, sh):
    k = b.replace('left', '').replace('right', ''); return sh.get(WIDTH.get(k, ''), 1.) if k != 'neck' else 1.

def frame(h, t):
    y = unit(t - h); x = unit(np.cross(y, A([0, 1, 0]) if abs(y[1]) < .9 else A([1, 0, 0]))); return np.stack([x, y, np.cross(x, y)], 1)

def transforms(B0, B1, width, head_scale=1., legs=1., hips=1., hair_len=1., chin=None, hair=None):
    """{bone: f(points) -> points}: from bone to bone: place, direction, length along, `width` across. Hand, foot and head keep their shape (one scale)."""
    T = {}
    for b in B0:
        if b not in B1: continue
        (h0, t0), (h1, t1) = B0[b], B1[b]; l0, l1 = np.linalg.norm(t0 - h0), np.linalg.norm(t1 - h1); a = l1 / max(l0, 1e-6); w = width(b)
        R0, R1 = frame(h0, t0), frame(h1, t1)
        if b == 'head' or b.endswith(('Hand', 'Foot', 'Toes')): w = a
        if b in TORSO: R0 = R1 = np.eye(3); S = np.diag([w, w, a])                       # the trunk keeps its upright frame: a chest leans, it does not turn
        else: S = np.diag([w, a, w])
        T[b] = (h0, h1, R1 @ S @ R0.T)
    for sd in ('left', 'right'):                                          # feet stay level, scaled from the ankle so that the sole stands on the floor
        h0, h1 = B0[sd + 'Foot'][0], B1[sd + 'Foot'][0]; T[sd + 'Foot'] = T[sd + 'Toes'] = (h0, h1, np.eye(3) * h1[2] / max(h0[2], 1e-4))
    h0, h1 = B0['hips'][0], B1['hips'][0]; T['skirt'] = (h0, h1, np.diag([width('hips'), width('hips'), legs]))
    T['hair'] = T['head']
    return T

def warp(X, W, T):
    out = np.zeros_like(X); tot = np.zeros(len(X)); by = {}
    for i, ws in enumerate(W):
        for b, w in ws: by.setdefault(b if b in T else 'head', []).append((i, w))
    for b, rows in by.items():
        i = np.array([r[0] for r in rows]); w = np.array([r[1] for r in rows]); h0, h1, M = T[b]; np.add.at(out, i, ((X[i] - h0) @ M.T + h1) * w[:, None]); np.add.at(tot, i, w)
    return np.where(tot[:, None] > 1e-6, out / np.maximum(tot, 1e-9)[:, None], X)

def rounds(X, sh, B, r):
    """Bust, belly and seat as soft pushes through every layer at that place (body and cloth alike)."""
    D = np.zeros_like(X); w = r.get('chest', .05)
    def push(c, rad, d):
        q = np.linalg.norm((X - c) / rad, axis=1); f = np.clip(1 - q, 0, 1); return (f * f * (3 - 2 * f))[:, None] * A(d)
    ch = B['upperChest'][0] * .55 + B['chest'][0] * .45; fy = ch[1] - w
    if sh['bust']:
        for sx in (1, -1): D += push(A([sx * w * .48, fy, ch[2]]), A([w * .85, w * 1.3, w * .8]), A([sx * .1, -1, -.12]) * w * .55 * sh['bust'])
    if sh['belly']: sp = B['spine'][0]; D += push(A([0, sp[1] - w, sp[2]]), A([w * 1.5, w * 1.4, w * 1.2]), A([0, -1, 0]) * w * .5 * sh['belly'])
    if sh['seat']: hp = B['hips'][0]; D += push(A([0, hp[1] + w, hp[2] - w * .2]), A([w * 1.7, w * 1.5, w * 1.2]), A([0, 1, .1]) * w * .55 * sh['seat'])
    return D

# ------------------------------------------------------------ fitting someone else's parts
def tree(V, o): return BVHTree.FromPolygons([tuple(v) for v in V], [tuple(p.vertices) for p in o.data.polygons])

def signed(T, X, reach=.2):
    d = np.full(len(X), np.nan); N = np.zeros_like(X); C = np.zeros_like(X)
    for i, x in enumerate(X):
        co, n, _, _ = T.find_nearest(Vector(x), reach)
        if co is not None: d[i] = (Vector(x) - co).dot(n); N[i] = n; C[i] = co
    return d, N, C

BODYTREE = {}
def keep_off(V, o, d0, T, least=.002, most=.012, rounds_=3, only=None):
    """Move a garment's vertices out until each is at least as far off the body as it was on its own (2 to 12 mm count), moves blurred along the cloth."""
    E = np.array([e.vertices for e in o.data.edges]); want = np.clip(np.nan_to_num(d0, nan=most), least, most); moved = 0.
    for _ in range(rounds_):
        d, N, _ = signed(T, V, .06); need = np.where(np.isnan(d) | (d < -.05), 0, np.clip(want - d, 0, None)); need = need if only is None else np.where(only, need, 0); M = N * need[:, None]; moved = max(moved, float(need.max(initial=0)))
        if len(E):
            for _ in range(4):
                S = np.zeros_like(M); c = np.zeros(len(M)); np.add.at(S, E[:, 0], M[E[:, 1]]); np.add.at(S, E[:, 1], M[E[:, 0]]); np.add.at(c, E.ravel(), 1); avg = S / np.maximum(c, 1)[:, None]
                big = np.linalg.norm(avg, axis=1) > np.linalg.norm(M, axis=1); M = np.where(big[:, None], avg, M)
        V = V + M
    return V, moved

def face_fit(src, dst_src, B1, hs):
    """Someone else's hair onto this head: one scale from the two faces' widths and heights, the ears and the eye line brought together."""
    f0, f1 = src.face, dst_src.face; s_ = (f1['W'] / f0['W'] + f1['H'] / f0['H']) / 2
    ear = lambda S: np.mean([v.co for v in S.ob['ear.L'].data.vertices], 0) if 'ear.L' in S.ob else A([S.face['W'], 0, S.face['chin'] + S.face['H']])
    e0, e1 = A(ear(src)), A(ear(dst_src)); a0 = A([0, (e0[1] + f0['ny']) / 2, f0['chin'] + f0['H']]); a1 = A([0, (e1[1] + f1['ny']) / 2, f1['chin'] + f1['H']])
    h0, h1 = dst_src.bones['head'][0], B1['head'][0]
    return lambda X: ((X - a0) * s_ + a1 - h0) * hs + h1

def tint(o, col):
    """The part's texture in another colour: light and dark kept, the hue and depth of `col`."""
    c = A([int(col[i:i + 2], 16) / 255 for i in (1, 3, 5)]); m = o.data.materials[0]; key = m.name + col
    if key not in TINTED:
        m2 = m.copy(); im = next(n for n in m2.node_tree.nodes if n.type == 'TEX_IMAGE'); src = im.image; px = np.empty(len(src.pixels), np.float32); src.pixels.foreach_get(px); px = px.reshape(-1, 4)
        l = px[:, :3] @ A([.299, .587, .114]); ref = np.median(l[px[:, 3] > .5]); k = (l / max(ref, 1e-3))[:, None]; dark = np.clip(k, 0, 1); lite = np.clip(k - 1, 0, 1)
        px[:, :3] = np.clip(c * dark + (1 - c * dark) * lite * .8, 0, 1); i2 = bpy.data.images.new(src.name + '_' + col[1:], *src.size, alpha=True); i2.pixels.foreach_set(px.astype(np.float32).ravel()); i2.pack(); im.image = i2; TINTED[key] = m2
    o.data.materials[0] = TINTED[key]
TINTED = {}

def main():
    WS = os.path.abspath(sys.argv[sys.argv.index('--') + 1]); env = {}; exec(open(WS + '/look.py').read(), env); K = env['LOOK']; root = os.path.dirname(WS); os.makedirs(WS + '/out', exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True); sh = dict(SLIDERS, **K.get('shape', {})); bad = set(sh) - set(SLIDERS)
    if bad: print('DRESS unknown sliders', bad); sys.exit(1)
    S = {r: Source(root, r) for r in {K['body'], K.get('hair', K['body']), K.get('outfit', K['body']), *K.get('extra', {})}}
    me = S[K['body']]; B1 = reshape(me, sh); own = transforms(me.bones, B1, lambda b: own_width(b, sh), legs=sh['legs']); take = []
    for r, s in S.items():
        for n in s.ob:
            sl = s.slot(n); src = K['body'] if sl in ('body', 'face') else K.get(sl, K['body'])
            if r == src or any(fnmatch.fnmatch(n, p) for p in K.get('extra', {}).get(r, [])): take.append((r, n, sl))
    take = [t for t in take if not any(fnmatch.fnmatch(t[1], p) for p in K.get('without', []))]
    col = bpy.context.scene.collection; moves = {}; newV = {}
    ratio = {r: {b: (me.radius[b] * own_width(b, sh)) / s.radius[b] for b in s.radius if b in me.radius} for r, s in S.items()}
    other = {r: transforms(s.bones, B1, lambda b, r=r: ratio[r].get(b, 1.), legs=(B1['leftUpperLeg'][0][2] - B1['leftFoot'][0][2]) / (s.bones['leftUpperLeg'][0][2] - s.bones['leftFoot'][0][2])) for r, s in S.items() if s is not me}
    def place(r, n, sl, X):
        s = S[r]
        if s is me:
            Y = warp(X, s.W[n], own)
            if sl in ('body', 'outfit'): Y = Y + rounds(Y, sh, B1, me.radius)
        elif sl == 'hair': Y = face_fit(s, me, B1, sh['head'])(X)
        else: Y = warp(X, s.W[n], other[r]); Y = Y + rounds(Y, sh, B1, me.radius)
        if sl == 'hair' and sh['hair_length'] != 1:
            z = B1['head'][0][2]; Y[:, 2] = np.where(Y[:, 2] < z, z + (Y[:, 2] - z) * sh['hair_length'], Y[:, 2])
        return Y
    body_o = me.ob['body']; bodyV = place(K['body'], 'body', 'body', np.array([v.co for v in body_o.data.vertices])); bodyT = tree(bodyV, body_o); faceT = None
    if K.get('hair', K['body']) != K['body']:
        fo = me.ob['face']; faceT = tree(place(K['body'], 'face', 'face', np.array([v.co for v in fo.data.vertices])), fo)
    for r, s in S.items():                                               # names: only what is worn keeps its own
        for n, o in s.ob.items(): o.name = f'src_{r}_{n}'; o.data.name = o.name
    pairs = []; laid = []                                                  # laid: garments placed so far, inside out: (donor verts, donor tree, placed tree)
    def depth(t):
        s = S[t[0]]; o = s.ob[t[1]]
        if t[2] != 'outfit': return (0 if t[2] != 'hair' else 2, 0.)
        d, _, _ = signed(BODYTREE.setdefault(t[0], tree(s.body, s.ob['body'])), np.array([v.co for v in o.data.vertices])[::3]); return (1, float(np.nanmedian(d)) if not np.isnan(d).all() else .2)
    for r, n, sl in sorted(take, key=depth):
        s = S[r]; o = s.ob[n]; X = np.array([v.co for v in o.data.vertices]); keys = o.data.shape_keys
        Y = place(r, n, sl, X); pushed = 0.
        if s is not me and sl == 'outfit':
            d0, _, _ = signed(BODYTREE[r], X); Y, pushed = keep_off(Y, o, d0, bodyT)
            for lo, hi, t0, t1 in laid:                                    # off every garment that lay under it, by what lay between them
                if (X.min(0) > hi + .02).any() or (X.max(0) < lo - .02).any(): continue
                d0, _, _ = signed(t0, X, .03); over = d0 > .0003
                if over.sum() < 4: continue
                Z, p2 = keep_off(Y.copy(), o, np.where(over, d0, np.nan), t1, .003, .012, 3, only=over); Y = Z; pushed = max(pushed, p2)
            if np.ptp(X, 0).max() > .06: laid.append((X.min(0), X.max(0), tree(X, o), tree(Y, o)))
        if s is not me and sl == 'hair' and faceT:
            d0 = np.full(len(Y), .004); front = Y[:, 1] < B1['head'][0][1] - .02; Z, pushed = keep_off(Y.copy(), o, d0, faceT, .003, .004, 2); Y = np.where(front[:, None], Z, Y)
        if keys:
            for kb in keys.key_blocks:
                kX = np.empty(len(X) * 3, np.float32); kb.data.foreach_get('co', kX); kb.data.foreach_set('co', place(r, n, sl, kX.reshape(-1, 3).astype(float)).astype(np.float32).ravel())
        o.data.vertices.foreach_set('co', Y.astype(np.float32).ravel()); o.data.update(); pairs.append((r, n, sl, o, pushed)); newV[(r, n)] = Y
    # long hair off what she wears now: its vertices below the chin, out of the body and clothes
    worn = [(o, newV[(r, n)]) for r, n, sl, o, _ in pairs if sl == 'outfit' and S[r].cls.get(n) in ('cloth', 'skirt', 'band')]
    if K.get('hair', K['body']) != K['body'] or K.get('outfit', K['body']) != K['body']:
        T_ = [tree(v, o) for o, v in worn] + [bodyT]
        for r, n, sl, o, _ in pairs:
            if sl != 'hair': continue
            Y = newV[(r, n)]; low = Y[:, 2] < B1['head'][0][2]
            if not low.any(): continue
            for T in T_:
                Z, _ = keep_off(Y.copy(), o, np.full(len(Y), .004), T, .003, .004, 2); Y = np.where(low[:, None], Z, Y)
            o.data.vertices.foreach_set('co', Y.astype(np.float32).ravel()); o.data.update()
    info = {'parts': {}, 'joints': {}, 'texels': me.info.get('texels', {}), 'expr': me.info.get('expr'), 'tris': 0, 'look': {k: v for k, v in K.items()}}
    used = set()
    for r, n, sl, o, pushed in pairs:
        nn = n if n not in used else f'{n[:-2]}_{r}{n[-2:]}' if n[-2:] in ('.L', '.R') else f'{n}_{r}'; used.add(nn); o.name = nn; o.data.name = nn; col.objects.link(o)
        if o.get('face_mode') == 'swap': o.hide_render = True; o.hide_set(True)
        t = K.get('tint', {}).get(sl) or K.get('tint', {}).get(n)
        if t and (sl != 'hair' or n.startswith('hair')): tint(o, t)
        tr = sum(len(p.vertices) - 2 for p in o.data.polygons); info['tris'] += tr; info['parts'][nn] = dict(tris=tr, mat=o.get('mat', ''), kind=o.get('kind', ''), sym=o.get('sym', ''), slot=sl, of=r)
    for o in [o for o in bpy.data.objects if o.name.startswith('src_')]: bpy.data.objects.remove(o)
    for m in list(bpy.data.materials):
        if m.users == 0: bpy.data.materials.remove(m)
    # joints of the new body
    for j, v in me.info['joints'].items():
        b = {'neck': 'neck', 'shoulder': 'UpperArm', 'elbow': 'LowerArm', 'wrist': 'Hand', 'hip': 'UpperLeg', 'knee': 'LowerLeg', 'ankle': 'Foot'}[j.split('.')[0]]
        if j != 'neck': b = ('left' if j.endswith('.L') else 'right') + b
        h0, h1, M = own[b]; w = {'UpperArm': 'arm_width', 'LowerArm': 'arm_width', 'Hand': 'hands', 'UpperLeg': 'leg_width', 'LowerLeg': 'leg_width', 'Foot': 'feet'}.get(b.replace('left', '').replace('right', ''), 'neck')
        info['joints'][j] = dict(part='body', at=[round(float(x), 4) for x in ((A(v['at']) - h0) @ M.T + h1)], r=v['r'] * (sh[w] if w != 'neck' else 1.))
    f = me.info.get('face')
    if f: h0, h1, _ = own['head']; z = lambda q: float((q - h0[2]) * sh['head'] + h1[2]); info['face'] = dict(f, W=f['W'] * sh['head'], chin=z(f['chin']), H=f['H'] * sh['head'], ny=float((f['ny'] - h0[1]) * sh['head'] + h1[1]))
    json.dump(info, open(WS + '/out/build.json', 'w'), indent=1)
    if not os.path.exists(WS + '/model.py'): open(WS + '/model.py', 'w').write('# dressed from look.py by mq/dress.py: there is no model source here\n')
    bpy.ops.wm.save_as_mainfile(filepath=WS + '/out/model.blend')
    print(f'DRESSED {len(pairs)} parts, {info["tris"]} triangles: body {K["body"]}, hair {K.get("hair", K["body"])}, outfit {K.get("outfit", K["body"])}; moved off the body: '
          + (', '.join(f'{n} {p * 1000:.0f} mm' for _, n, _, _, p in sorted(pairs, key=lambda t: -t[4])[:5] if p > .004) or 'nothing'))

if __name__ == '__main__': main()
