"""What every pixel of her first frame is: the film's start picture is a render of her, so each pixel is a known point of her skin or clothes, carried by known bones.
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/filmpts.py -- CAMERAS.json CLIP FRAME OUT.npz [STEP]
CAMERAS.json: the views of the start picture (name, az, el, size, center, px). Writes, for each view, the pixels (every STEP), their places in space and the bones that carry them, and her skeleton as she stands there."""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector
A = sys.argv[sys.argv.index('--') + 1:]; J = json.load(open(A[0])); clip, fr, out = A[1], int(A[2]), A[3]; step = int(A[4]) if len(A) > 4 else 8
sc = bpy.context.scene; arm = bpy.data.objects['rig']; P = arm.pose.bones; B = arm.data.bones
for ad, suf in [(arm.animation_data, '')] + [(o.data.shape_keys.animation_data, '_' + o.name) for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and o.data.shape_keys.animation_data]:
    for t in ad.nla_tracks: t.mute = True
    ad.action = bpy.data.actions.get(clip + suf)
for o in bpy.data.objects:
    if o.type != 'MESH' or o.get('face_mode') == 'swap' or o.name == 'mq_ground': o.hide_viewport = o.type == 'MESH'
sc.frame_set(fr + 1); sc.frame_set(fr); bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
MAIN = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'head'] + [s + b for s in ('left', 'right') for b in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand', 'UpperLeg', 'LowerLeg', 'Foot', 'Toes')]; MAIN = [b for b in MAIN if b in B]; ix = {b: i for i, b in enumerate(MAIN)}
def main_of(n):
    """A helper, finger or cloth bone counts for the bone of her body it hangs on; hanging cloth and loose hair for none."""
    if n.startswith(('sleeve', 'skirt')) or (n.startswith(('hair', 'tail_')) and '.' in n): return None
    b = B.get(n)
    while b and b.name not in ix: b = b.parent
    return ix[b.name] if b else None
CLOTH = sorted(b.name for b in B if b.name.startswith(('skirt', 'hair')) and '.' in b.name); cx = {b: i for i, b in enumerate(CLOTH)}; RIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(A[0]))), 'rig.json'); SHEET = {k: v['cloth'] for k, v in (json.load(open(RIG)).get('sheets') or {}).items()} if os.path.exists(RIG) else {}      # hanging hair and skirt, each with bones of its own; wide sleeves, sheets of cloth
WC = {}
def loose(o):
    """How much of each point hangs on which bone of hair and skirt."""
    if o.name not in WC:
        gi = {g.index: cx.get(g.name) for g in o.vertex_groups}; W = np.zeros((len(o.data.vertices), len(CLOTH))); t = np.full(len(W), 1e-9)
        for v in o.data.vertices:
            for g in v.groups:
                t[v.index] += g.weight
                if gi.get(g.group) is not None: W[v.index, gi[g.group]] += g.weight
        if o.parent_type == 'BONE' and o.parent_bone in cx: W[:, cx[o.parent_bone]] = 1; t[:] = 1
        WC[o.name] = W / t[:, None]
    return WC[o.name]
WT = {}
def weights(o):
    if o.name not in WT:
        gi = {g.index: main_of(g.name) for g in o.vertex_groups}; W = np.zeros((len(o.data.vertices), len(MAIN) + 1))
        for v in o.data.vertices:
            for g in v.groups: k = gi.get(g.group); W[v.index, len(MAIN) if k is None else k] += g.weight
        if o.parent_type == 'BONE' and o.parent_bone: W[:] = 0; k = main_of(o.parent_bone); W[:, len(MAIN) if k is None else k] = 1
        WT[o.name] = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    return WT[o.name]
D = {}; names = []
for V in J['views']:
    a, e = math.radians(V['az']), math.radians(V['el']); d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))); r = Vector((math.cos(a), math.sin(a), 0)); u = d.cross(r); c = Vector(V['center']); W_, H_ = V['size']; px = V['px']; st = max(4, int(step * (px / 800))) if V.get('name', '').startswith('face') else step; rows = []; C_ = []; S_ = []
    for y in range(st // 2, H_, st):
        for x in range(st // 2, W_, st):
            o = c + r * ((x - W_ / 2) / px) + u * ((H_ / 2 - y) / px); hit, loc, nor, fi, ob, _ = sc.ray_cast(dg, o + d * 5, -d)
            if not hit: continue
            me = ob.data; ob0 = bpy.data.objects[ob.name]; ev = ob.evaluated_get(dg).data; poly = ev.polygons[fi]; vs = [i for i in poly.vertices if i < len(me.vertices)]
            if not vs: continue
            if ob.name not in names: names.append(ob.name)
            q = ob.matrix_world.inverted() @ loc; dd = np.array([1 / max((ev.vertices[i].co - q).length, 1e-5) for i in vs]); dd /= dd.sum(); w = (weights(ob0)[vs] * dd[:, None]).sum(0); C_.append((loose(ob0)[vs] * dd[:, None]).sum(0)); n_ = SHEET.get(ob.name); k4 = np.argsort(-dd)[:4]; S_.append([*([vs[i] % n_ for i in k4] + [0] * (4 - len(k4))), *(list(dd[k4]) + [0.] * (4 - len(k4)))] if n_ and max(vs) < 2 * n_ else [0] * 8); nor = (nor if nor.dot(d) > 0 else -nor).normalized(); rows.append([x, y, *loc, names.index(ob.name), *nor, nor.dot(d), *w])
    for ob0 in [o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith('brow') and not o.hide_viewport]:      # lines too thin for the grid
        ev = ob0.evaluated_get(dg); me = ev.data; W = weights(ob0)
        for i, v_ in enumerate(me.vertices):
            loc = ev.matrix_world @ v_.co; q = loc - c; x, y = W_ / 2 + q.dot(r) * px, H_ / 2 - q.dot(u) * px
            if not (4 < x < W_ - 4 and 4 < y < H_ - 4): continue
            hit, at_, *_ = sc.ray_cast(dg, loc + d * 5, -d)
            if not hit or (at_ - loc).dot(d) > .004: continue
            if ob0.name not in names: names.append(ob0.name)
            rows.append([x, y, *loc, names.index(ob0.name), *d, 1., *W[i]]); C_.append(np.zeros(len(CLOTH))); S_.append([0] * 8)
    R = np.array(rows); n = V['name']; D[n + '_px'] = R[:, :2]; D[n + '_p'] = R[:, 2:5]; D[n + '_ob'] = R[:, 5].astype(int); D[n + '_nv'] = R[:, 6:9]; D[n + '_n'] = R[:, 9]; D[n + '_w'] = R[:, 10:]; D[n + '_c'] = np.array(C_); D[n + '_s'] = np.array(S_, float); D[n + '_cam'] = np.array([*r, *u, *c, px, W_, H_])
M = lambda b: np.array(arm.matrix_world @ P[b].matrix); D['bones'] = np.array(MAIN); D['G0'] = np.stack([M(b) for b in MAIN]); D['tail'] = np.stack([np.array(arm.matrix_world @ P[b].tail) for b in MAIN]); D['rest'] = np.stack([np.array(arm.matrix_world @ B[b].matrix_local) for b in MAIN])
D['cloth'] = np.array(CLOTH); D['cloth_rest'] = np.array([[*(arm.matrix_world @ B[b].head_local), *(arm.matrix_world @ B[b].tail_local)] for b in CLOTH]).reshape(-1, 2, 3); D['cloth_restm'] = np.array([np.array(arm.matrix_world @ B[b].matrix_local) for b in CLOTH]).reshape(-1, 4, 4); D['cloth_G0'] = np.array([M(b) for b in CLOTH]).reshape(-1, 4, 4); D['cloth_par'] = np.array([cx.get(B[b].parent.name, -1 - ix[B[b].parent.name] if B[b].parent.name in ix else -999) for b in CLOTH])      # the bone it hangs from: another of these, or (-1 - i) one of her body
par = []
for b in MAIN:
    q = B[b].parent
    while q and q.name not in ix: q = q.parent
    par.append(ix[q.name] if q else -1)
I = (json.load(open(RIG)).get('held') or {}).get(J.get('prop', {}).get('name')) if os.path.exists(RIG) else None
if I:                                                                    # what she holds: its middle, spread and look in the first frame, on the bone of its hand
    q = np.array(arm.matrix_world @ P[I['bone']].matrix @ B[I['bone']].matrix_local.inverted()); R_ = q[:3, :3]; D['prop_mid'] = R_ @ I['mid'] + q[:3, 3]; D['prop_cov'] = R_ @ np.array(I['cov']) @ R_.T; D['prop_n'] = R_ @ I['n']; D['prop_half'] = I['half']; D['prop_area'] = I['area']; D['prop_hand'] = np.array({'L': 'left', 'R': 'right'}[I['hand']]); D['prop_rgb'] = np.array(J['prop']['rgb']); D['prop_parts'] = np.array(I['parts']); D['prop_name'] = np.array(J['prop']['name'])
D['parent'] = np.array(par); D['objects'] = np.array(names); np.savez_compressed(out, **D); print('POINTS', {V['name']: len(D[V['name'] + '_p']) for V in J['views']}); sys.stdout.flush(); os._exit(0)
