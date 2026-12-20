"""A reference animation, read the way the kit's clips are keyed: a picture sheet and a table of channels (kit/ANIM.md) at 30 fps.
  blender -b --disable-autoexec -P mq/motion_ref.py -- FILE [CLIP] OUTDIR [--map role=bone ...]       (./maquette motion FILE [CLIP] [--out DIR])
FILE: .glb .gltf .vrm .fbx .bvh .blend with a humanoid skeleton (VRM, Mixamo, Unreal, 3ds Max Biped, Rigify and most BVH names are known;
--map tells it the rest). Without CLIP and with several in the file, it lists them. The reference stays yours: it is measured and drawn, never copied."""
import bpy, sys, os, re, math, json
import numpy as np
from mathutils import Vector, Matrix
A = sys.argv[sys.argv.index('--') + 1:]; MAP = {}
while '--map' in A: i = A.index('--map'); k, v = A[i + 1].split('=', 1); MAP[k] = v; del A[i:i + 2]
src = os.path.abspath(A[0]); out = os.path.abspath(A[-1]); want = A[1] if len(A) > 2 else None; ext = os.path.splitext(src)[1].lower(); die = lambda m: (print('MOTION ' + m), sys.stdout.flush(), os._exit(3))
if ext == '.blend': bpy.ops.wm.open_mainfile(filepath=src, use_scripts=False)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True); p = src
    if ext == '.vrm': import shutil, tempfile; p = os.path.join(tempfile.mkdtemp(), 'a.glb'); shutil.copy(src, p)
    if ext in ('.glb', '.gltf', '.vrm'): bpy.ops.import_scene.gltf(filepath=p)
    elif ext == '.fbx': bpy.ops.import_scene.fbx(filepath=p)
    elif ext == '.bvh': bpy.ops.import_anim.bvh(filepath=p, update_scene_fps=True, update_scene_duration=True)
    else: die(f'cannot read {ext}: glb, gltf, vrm, fbx, bvh or blend')
arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
if not arms: die('no skeleton in this file')
arm = max(arms, key=lambda o: len(o.data.bones)); P = arm.pose.bones; sc = bpy.context.scene; ad = arm.animation_data or arm.animation_data_create()
clips = {}
for a in bpy.data.actions:
    if a.frame_range[1] - a.frame_range[0] > 1 and any(x.target_id_type in ('OBJECT', 'UNSPECIFIED') for x in getattr(a, 'slots', [])): clips[a.name] = a      # not the faces' shape keys
if not clips: die('no animation in this file')
if want is None and len(clips) > 1: die('several clips, name one: ' + ', '.join(sorted(clips)))
name = want or next(iter(clips)); hit = [n for n in clips if n == name] or [n for n in clips if name.lower() in n.lower()]
if not hit: die(f'no clip {name}; there are: ' + ', '.join(sorted(clips)))
act = clips[hit[0]]
for t in ad.nla_tracks: t.mute = True
ad.action = act
if getattr(act, 'slots', None) and ad.action_slot is None and len(act.slots): ad.action_slot = next((s for s in act.slots if s.target_id_type in ('OBJECT', 'UNSPECIFIED')), act.slots[0])

# ---- which bone is what
ROLE = {'hips': r'hips?|pelvis|root_?hips?|center|torso_root', 'chest': r'upperchest|upper_chest|chest(_?upper)?|spine_?0?[23]|spine2|spine3|chest2|thorax|spine_?fk_?003', 'neck': r'neck(_?0?1)?|neck1', 'head': r'head',
        'upperArm': r'upper_?arm|up_?arm|arm(?!ature)|shoulder_?joint|humerus', 'lowerArm': r'lower_?arm|fore_?arm|elbow|radius', 'hand': r'hand|wrist', 'upperLeg': r'upper_?leg|up_?leg|thigh|hip_?joint|femur', 'lowerLeg': r'lower_?leg|calf|shin|knee|leg|tibia', 'foot': r'foot|ankle', 'toes': r'toes?(_?base)?|ball|toe_?0'}
def split(n):
    """A bone name without its rig's prefix, and its side."""
    m = re.sub(r'^(mixamorig\d*[:_]|.*:|valvebiped[._]?|bip0*\d*[ _.]|j_bip_|def[-_]|org[-_]|cc_base_|character1_|b_)', '', n.strip(), flags=re.I); s = None
    m = re.sub(r'(?<=[a-z])(?=[A-Z])', '_', m).lower().replace(' ', '_').replace('.', '_').replace('-', '_').replace('bip01_', '')
    for sd, w in (('L', 'left|l'), ('R', 'right|r')):
        q = re.sub(rf'(^|_)({w})(?=_|$)', '_', m, count=1)
        if q != m: s = sd; m = q; break
    return re.sub(r'^c_', '', re.sub(r'_+', '_', m).strip('_')), s
B = {}; parts = {b.name: split(b.name) for b in arm.data.bones}
def find(role, sd=None):
    key = role + (sd or '')
    if key in MAP: return MAP[key] if MAP[key] in P else die(f'--map {key}={MAP[key]}: no such bone')
    for p in ROLE[role].split('|') if role not in ('chest',) else [ROLE['chest']]:
        for n, (m, s) in parts.items():
            if s == sd and re.fullmatch(p.replace('_?', '_?'), m) and n not in B.values(): return n
        for n, (m, s) in parts.items():
            if s == sd and re.fullmatch(p, m.replace('_', '')) and n not in B.values(): return n
for r in ('hips', 'neck', 'head'): B[r] = find(r)
for sd in 'LR':
    for r in ('upperArm', 'lowerArm', 'hand', 'upperLeg', 'lowerLeg', 'foot', 'toes'): B[r + sd] = find(r, sd)
if not B.get('neck') and B.get('head'): B['neck'] = P[B['head']].parent.name if P[B['head']].parent else None
if 'chest' in MAP or not B.get('neck'): B['chest'] = find('chest')
else:                                                                  # what the neck and both arms hang on
    up = lambda n: [x.name for x in P[n].parent_recursive]; com = [n for n in up(B['neck']) if B['upperArmL'] and n in up(B['upperArmL']) and n != B['hips']]; B['chest'] = com[0] if com else find('chest')
miss = [k for k, v in B.items() if not v and not k.startswith('toes')]
if miss: die('cannot tell these bones: ' + ', '.join(miss) + '. Name them with --map role=bone. The file has: ' + ', '.join(list(parts)[:90]))

# ---- some files call another axis up: stand the whole scene on its feet, by how she is posed in the clip and not by the rest pose
f0, f1 = act.frame_range; u = Vector()
for i in range(9): sc.frame_set(int(f0 + (f1 - f0) * i / 8)); bpy.context.view_layer.update(); u += (arm.matrix_world @ P[B['neck']].head - arm.matrix_world @ P[B['hips']].head).normalized()
k = max(range(3), key=lambda i: abs(u[i])); ax = Vector([math.copysign(1, u[k]) if i == k else 0 for i in range(3)])
if abs(u[k]) > 7 and ax.z < .5:
    T_ = ax.rotation_difference(Vector((0, 0, 1))).to_matrix().to_4x4(); print('MOTION the file has another axis up: turned')
    for o in [o for o in bpy.data.objects if o.parent is None]: o.matrix_world = T_ @ o.matrix_world
    bpy.context.view_layer.update()
# ---- the body's own frame: x her left, y back, z up, from the rest pose
M = arm.matrix_world; rest = lambda n: M @ arm.data.bones[n].head_local; now = lambda n, e='head': M @ getattr(P[n], e); V3 = lambda v: Vector(v)
def frame(pos):
    l = pos(B['upperLegL']) - pos(B['upperLegR']); u = Vector((0, 0, 1)); l = (l - u * l.dot(u)).normalized(); return Matrix((l, u.cross(l), u)).transposed()
fps = sc.render.fps / sc.render.fps_base; n = max(2, round((f1 - f0) / fps * 30) + 1); at = lambda i: f0 + (f1 - f0) * i / (n - 1)
def go(i): x = at(i); sc.frame_set(int(math.floor(x)), subframe=x - math.floor(x)); bpy.context.view_layer.update()
down = ((rest(B['footL']) + rest(B['footR'])) / 2 - rest(B['hips'])).normalized(); neck = (rest(B['neck']) - rest(B['hips'])).normalized(); upright = down.z < -.85 and neck.z > .85
go(0); C = frame(rest) if upright else frame(now); Ci = C.transposed(); leg = sum((now(B['upperLeg' + s]) - now(B['lowerLeg' + s])).length + (now(B['lowerLeg' + s]) - now(B['foot' + s])).length for s in 'LR') / 2
Rw = lambda m: (M @ m).to_3x3().normalized(); R0 = {k: Rw(arm.data.bones[v].matrix_local if upright else P[v].matrix) for k, v in B.items() if v}
delta = lambda k: Ci @ (Rw(P[B[k]].matrix) @ R0[k].transposed()) @ C
ang = lambda R: [math.degrees(x) for x in R.to_euler('XYZ')]         # bend, side, turn, as clip.py puts them on
def of(d, s): return math.degrees(math.atan2(s * d.x, -d.z)), math.degrees(math.atan2(-d.y, math.hypot(d.x, d.z)))
COL = ['x', 'y', 'z', 'hip bend', 'hip side', 'hip turn', 'back bend', 'back side', 'back turn', 'look bend', 'look side', 'look turn'] + [f'{k}{s}{e}' for s in 'LR' for k, e in (('arm', '.out'), ('arm', '.fwd'), ('elbow', ''), ('leg', '.out'), ('leg', '.fwd'), ('knee', ''), ('foot', ' pitch'))]
rows = []; spot = {'L': [], 'R': []}; FILM = bool(os.environ.get('MQ_FILM')); feet = {'L': [], 'R': []}; ank = {'L': [], 'R': []}; seg = {}
h0 = Ci @ now(B['hips'])
for i in range(n):
    go(i); H, K, D = delta('hips'), delta('chest'), delta('head'); r = list((Ci @ now(B['hips']) - h0) / leg * 305) + ang(H) + ang(H.transposed() @ K) + ang(K.transposed() @ D)
    for s, g in (('L', 1), ('R', -1)):
        pt = {k: Ci @ now(B[k + s]) for k in ('upperArm', 'lowerArm', 'hand', 'upperLeg', 'lowerLeg', 'foot')}; u, l = pt['lowerArm'] - pt['upperArm'], pt['hand'] - pt['lowerArm']; t, k_ = pt['lowerLeg'] - pt['upperLeg'], pt['foot'] - pt['lowerLeg']
        r += [*of(K.transposed() @ u, g), math.degrees(u.angle(l)), *of(H.transposed() @ t, g), math.degrees(t.angle(k_)), -ang(delta('foot' + s))[0]]
        toe = Ci @ (now(B['toes' + s]) if B.get('toes' + s) else now(B['foot' + s], 'tail')); feet[s].append(min(pt['foot'].z - 0, toe.z + (0 if i else 0))); ank[s].append(pt['foot'] - (Ci @ now(B['hips']))); spot[s].append(tuple(toe))
    rows.append(r)
X = np.array(rows); tr = X[-1, :2] - X[0, :2]; walk = float(np.hypot(*tr)); X[:, 0] -= np.linspace(0, tr[0], n); X[:, 1] -= np.linspace(0, tr[1], n); X[:, 2] -= X[:, 2].max()      # the way she travels apart from how she sways
loop = bool((np.abs(X[0, 2:] - X[-1, 2:]) <= 1.3 * np.abs(np.diff(X[:, 2:], axis=0)).max(0) + 3).all()); spans = {}      # the seam is no bigger a step than the clip's own
for s in 'LR':
    z = np.array(feet[s]); on = z < z.min() + .055 * leg
    if FILM: a_ = np.array([p_[:2] for p_ in spot[s]]); a_ = np.stack([np.convolve(np.pad(x, 2, mode='edge'), np.ones(5) / 5, 'valid') for x in a_.T], 1); v_ = np.hypot(*np.gradient(a_, axis=0).T); st_ = v_ < .009 * leg; e_ = np.flatnonzero(np.diff(np.r_[1, st_.astype(int), 1])); [st_.__setitem__(slice(i_, j_), True) for i_, j_ in zip(e_[::2], e_[1::2]) if np.hypot(*(a_[min(j_, n - 1)] - a_[max(i_ - 1, 0)])) < .05 * leg]; on &= st_      # a foot that slides to a new place, hardly lifted, does not stand (its ball: rising on her toes moves the ankle)
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); spans[s] = [(int(a), int(b) - 1) for a, b in zip(e[::2], e[1::2]) if b - a > 2]
stride = max(max(-(v.y) for v in ank[s]) - min(-(v.y) for v in ank[s]) for s in 'LR') / leg
os.makedirs(out, exist_ok=True); tag = re.sub(r'[^\w-]+', '_', os.path.splitext(os.path.basename(src))[0] + ('_' + name if len(clips) > 1 else '')); pick = sorted({round(i * (n - 1) / 11) for i in range(12)})
L = [f'# {tag}', '', f'{n} frames at 30 fps ({(n - 1) / 30:.2f} s), {"a loop" if loop else "not a loop"}. Reference only: take its timing, spacing and poses, fit them to her body, never its keys one for one.', '',
     f'- travels {walk / 305:.2f} leg lengths over the clip; the feet swing {stride:.2f} leg lengths front to back', *[f'- {"left" if s == "L" else "right"} foot down, frames: ' + (', '.join(f'{a}-{b}' for a, b in spans[s]) or 'never') for s in 'LR'],
     '- x y z: the hips, as `moves.body` takes them (thousandths of her height, scaled to the leg; z 0 = the highest point). hip, back, look: its three angle triples. The rest are channels of ANIM.md' + ('' if upright else '. **The rest pose is not upright: angles count from the first frame**'), '',
     '## Range and timing: who leads, who follows', '', '| channel | min | at | max | at | swing |', '|---|---|---|---|---|---|']
for j, c in enumerate(COL):
    v = X[:, j]
    if np.ptp(v) >= 1.5: L.append(f'| {c} | {v.min():.0f} | {v.argmin()} | {v.max():.0f} | {v.argmax()} | {np.ptp(v):.0f} |')
L += ['', '## Poses', '', '| channel | ' + ' | '.join(f'f{i}' for i in pick) + ' |', '|---' * (len(pick) + 1) + '|'] + [f'| {c} | ' + ' | '.join(f'{X[i, j]:.0f}' for i in pick) + ' |' for j, c in enumerate(COL)]
open(f'{out}/{tag}.md', 'w').write('\n'.join(L) + '\n'); json.dump(dict(fps=30, channels=COL, rows=X.round(2).tolist(), down=spans), open(f'{out}/{tag}.json', 'w'))

# ---- the clip without a body (kit/mq/library.py plays it on any): limbs as directions, the trunk as turns, the feet where they stand in leg lengths, the hands as they are held
def clip_of():
    from mathutils import Quaternion
    q4 = lambda q: [round(x, 4) for x in q]; v3 = lambda v: [round(x, 4) for x in v]; sh = {s: next((b for b in [P[B['upperArm' + s]].parent] if b and b.name != B['chest']), None) for s in 'LR'}; fing = {}
    for s in 'LR':                                                        # her fingers, by what hangs on the hand: three bones each, from the thumb's side to the little one's
        hb = P[B['hand' + s]]; ch = []
        for k in hb.children:
            c = [k]
            while c[-1].children and len(c) < 4: c.append(c[-1].children[0])
            if len(c) >= 3: ch.append([b.name for b in c])
        nm = {f: next((c for c in ch if f in c[-1].lower() or f in c[0].lower()), None) for f in ('thumb', 'index', 'middle', 'ring')}; nm['little'] = next((c for c in ch if 'pinky' in c[0].lower() or 'little' in c[0].lower()), None); fing[s] = {f: c for f, c in nm.items() if c}
    wrist_up = {}; F = []; axis = {}
    def knuck(s, f): return now(fing[s][f][0] if not re.search('meta', fing[s][f][0], re.I) else fing[s][f][1])
    for s in 'LR':                                                        # the elbow's and the knee's hinge, fixed in the upper bone: seen where they are well bent
        for up, lo, en in (('upperArm', 'lowerArm', 'hand'), ('upperLeg', 'lowerLeg', 'foot')):
            a = Vector()
            for i in range(0, n, max(1, n // 24)):
                go(i); u = (now(B[lo + s]) - now(B[up + s])).normalized(); l = (now(B[en + s]) - now(B[lo + s])).normalized(); x = u.cross(l)
                if x.length > .2: a += Rw(P[B[up + s]].matrix).transposed() @ x
            axis[up + s] = a.normalized() if a.length > 1e-3 else None
    gz = min((Ci @ rest(B['foot' + s])).z for s in 'LR'); hr = (Ci @ rest(B['hips'])).z - gz if upright else leg; tz = {s: (Ci @ rest(B['toes' + s])).z - gz if B.get('toes' + s) else 0. for s in 'LR'}
    for i in range(n):
        go(i); H, K, D = delta('hips'), delta('chest'), delta('head'); hp = Ci @ now(B['hips']); r = dict(p=v3([(hp.x - h0.x) / leg, (hp.y - h0.y) / leg, (hp.z - gz - hr) / leg]), hips=q4(H.to_quaternion()), chest=q4(K.to_quaternion()), head=q4(D.to_quaternion()))
        for s, g in (('L', 1), ('R', -1)):
            pt = {k: Ci @ now(B[k + s]) for k in ('upperArm', 'lowerArm', 'hand', 'upperLeg', 'lowerLeg', 'foot')}; u, l = (pt['lowerArm'] - pt['upperArm']).normalized(), (pt['hand'] - pt['lowerArm']).normalized()
            hg = lambda up, fall: (Ci @ (Rw(P[B[up + s]].matrix) @ axis[up + s])).normalized() if axis[up + s] else Vector(fall)
            r['arm' + s] = v3(u) + v3(hg('upperArm', u.cross(Vector((0, -1, 0))))) + [round(math.degrees(u.angle(l)), 1)]
            if sh[s]: r['clav' + s] = q4((K.transposed() @ (Ci @ (Rw(sh[s].matrix) @ (Rw(sh[s].bone.matrix_local if upright else sh[s].matrix)).transposed()) @ C)).to_quaternion())
            f = fing[s]
            if {'index', 'little', 'middle'} <= set(f):
                w = now(B['hand' + s]); m_ = Ci @ (knuck(s, 'middle') - w); across = Ci @ (knuck(s, 'index') - knuck(s, 'little')); pal = (m_.cross(across) * -g).normalized(); r['hand' + s] = v3(m_.normalized()) + v3(pal); cu = []
                for k in ('thumb', 'index', 'middle', 'ring', 'little'):
                    if k not in f: cu.append(0.); continue
                    seg = f[k][-3:] if len(f[k]) < 4 or not re.search('meta', f[k][0], re.I) else f[k][1:4]; d = [(Ci @ (now(b, 'tail') - now(b))).normalized() for b in seg]; pts = [Ci @ now(b) for b in seg]; d = [(pts[1] - pts[0]).normalized(), (pts[2] - pts[1]).normalized(), d[2] if d[2].dot((pts[2] - pts[1]).normalized()) > .2 else (pts[2] - pts[1]).normalized()]; m1 = m_.normalized(); cu.append(round(sum(math.degrees(a.angle(b)) for a, b in (((m1, d[0]), (d[0], d[1])) if k != 'thumb' else ((d[0], d[1]), (d[1], d[2])))) / 2, 1))
                r['fing' + s] = cu
            a = pt['foot']; kn = pt['lowerLeg'] - pt['upperLeg']; ln = (pt['foot'] - pt['upperLeg']).normalized(); kp = kn - ln * kn.dot(ln); kp = kp.normalized() if kp.length > .02 * leg else (Ci @ (Rw(P[B['upperLeg' + s]].matrix) @ axis['upperLeg' + s])).cross(-ln) if axis['upperLeg' + s] else Vector((0, -1, 0))
            r['foot' + s] = v3([(a.x - h0.x) / leg, (a.y - h0.y) / leg, (a.z - gz) / leg]) + q4(delta('foot' + s).to_quaternion()) + v3((Ci @ (Rw(P[B['upperLeg' + s]].matrix) @ axis['upperLeg' + s])).normalized() if axis['upperLeg' + s] else ln.cross(kp).normalized()); toe = Ci @ (now(B['toes' + s]) if B.get('toes' + s) else now(B['foot' + s], 'tail')); r['low' + s] = round(min(a.z - gz, toe.z - gz - tz[s]) / leg, 4)
        F.append(r)
    for k in F[0]:                                                        # one hemisphere, and a flat row a track
        pass
    wid = {s: round((Ci @ rest(B['foot' + s])).x / leg, 4) if upright else None for s in 'LR'}; o_ = (h0 - Ci @ rest(B['hips'])) / leg; return dict(name=tag, frames=n, fps=30, loop=loop, down=spans, **(dict(at=[round(o_.x, 4), round(o_.y, 4)]) if FILM else {}), ankle=wid, arm=round(sum((now(B['upperArm' + s]) - now(B['lowerArm' + s])).length + (now(B['lowerArm' + s]) - now(B['hand' + s])).length for s in 'LR') / 2 / leg, 3), tracks={k: [r.get(k) for r in F] for k in F[0]})
import gzip
with gzip.open(f'{out}/{tag}.clip.gz', 'wt') as fh: json.dump(clip_of(), fh, separators=(',', ':'))

# ---- the pictures: her mesh, or a figure of sticks where the file has none
mesh = [o for o in bpy.data.objects if o.type == 'MESH' and not o.hide_render and (o.find_armature() == arm or o.parent == arm)]
for o in bpy.data.objects:
    if o.type == 'MESH' and o not in mesh: o.hide_render = True
go(0); top = max(now(B['head'], 'tail').z, now(B['head']).z + leg * .2); lowz = min(now(B['footL']).z, now(B['footR']).z); size = (top - lowz) * 1.5
if not mesh:
    J = [('hips', 'chest'), ('chest', 'neck'), ('neck', 'head')] + [(a + s, b + s) for s in 'LR' for a, b in (('upperArm', 'lowerArm'), ('lowerArm', 'hand'), ('upperLeg', 'lowerLeg'), ('lowerLeg', 'foot'))] + [('chest', 'upperArm' + s) for s in 'LR'] + [('hips', 'upperLeg' + s) for s in 'LR'] + [('foot' + s, 'toes' + s) for s in 'LR' if B.get('toes' + s)]
    me = bpy.data.meshes.new('sticks'); so = bpy.data.objects.new('sticks', me); sc.collection.objects.link(so); cols = {'L': (.95, .45, .35, 1), 'R': (.35, .6, .95, 1), '': (.9, .88, .8, 1)}
    def sticks():
        V, F, K_ = [], [], []
        for a, b in J + [('head', None)]:
            p = now(B[a]); q = now(B[b]) if b else p + (p - now(B['neck'])).normalized() * leg * .28; d = q - p
            if d.length < 1e-6: continue
            w = leg * (.10 if not b else .035); x = d.orthogonal().normalized(); y = d.cross(x).normalized(); o_ = len(V); m_ = p + d * .25
            V += [p, *[m_ + (x * math.cos(t) + y * math.sin(t)) * w for t in (0, 1.571, 3.142, 4.712)], q]; F += [(o_, o_ + 1 + i, o_ + 1 + (i + 1) % 4) for i in range(4)] + [(o_ + 5, o_ + 1 + (i + 1) % 4, o_ + 1 + i) for i in range(4)]; K_ += [cols[(b or a)[-1] if (b or a)[-1] in 'LR' else '']] * 6
        me.clear_geometry(); me.from_pydata(V, [], F); me.update(); at_ = me.color_attributes.new('c', 'FLOAT_COLOR', 'POINT'); at_.data.foreach_set('color', np.array(K_, np.float32).ravel()); me.color_attributes.active_color = at_
sc.render.engine = 'BLENDER_WORKBENCH'; sh = sc.display.shading; sh.light = 'STUDIO'; sh.color_type = 'TEXTURE' if mesh else 'VERTEX'; sc.view_settings.view_transform = 'Standard'; sc.render.image_settings.file_format = 'PNG'; sc.render.film_transparent = True; sc.render.resolution_x = sc.render.resolution_y = 300; sc.render.resolution_percentage = 100
cam = bpy.data.objects.new('mqc', bpy.data.cameras.new('mqc')); cam.data.type = 'ORTHO'; cam.data.ortho_scale = size; cam.data.clip_start = size * .01; cam.data.clip_end = size * 40; sc.collection.objects.link(cam); sc.camera = cam; files = []; tmp = f'{out}/.{tag}'; os.makedirs(tmp, exist_ok=True)
for i in pick:
    go(i); c = now(B['hips']).copy(); c.z = (top + lowz) / 2
    if not mesh: sticks()
    for vn, az in (('a', 35), ('b', 0), ('c', 90)):
        t = math.radians(az); d = C @ Vector((math.sin(t), -math.cos(t), .12)).normalized(); cam.location = c + d * size * 8; cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); sc.render.filepath = f'{tmp}/{vn}_{i:04d}.png'; bpy.ops.render.render(write_still=True)
print(f'MOTION {tag}: {n} frames, {"loop" if loop else "one shot"}, {out}/{tag}.md'); print('SHEET ' + ' '.join(f'f{i}={tmp}/{v}_{i:04d}.png' for v in 'abc' for i in pick) if ' ' not in tmp else 'SHEET'); print('TAG', tag)
