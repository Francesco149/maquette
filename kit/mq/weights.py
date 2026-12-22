"""Weight paint, close up: what each key bone moves, as a heat map (blue 0, green, yellow, red 1), framed on the bone.
  blender -b --disable-autoexec out/rig.blend -P mq/weights.py -- WORKSPACE [bone,...]      (./mq.sh rig runs it)
Writes out/look_weights.jpg (two views a bone) and out/look_bone_map.jpg (each vertex in the colour of the bone that
moves it most: the borders between bones, front, back, side and close-ups of shoulder and hip)."""
import bpy, sys, os, colorsys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots

A = sys.argv[sys.argv.index('--') + 1:]; WS = os.path.abspath(A[0]); OUT = WS + '/out/rig'; os.makedirs(OUT, exist_ok=True)
arm = bpy.data.objects['rig']; B = arm.data.bones; sc = bpy.context.scene
obs = [o for o in bpy.data.objects if o.type == 'MESH' and o.get('face_mode') != 'swap']
DEFAULT = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'head', 'leftShoulder', 'leftUpperArm', 'leftLowerArm', 'leftHand', 'leftIndexProximal',
           'leftThumbProximal', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'skirt0.0', 'skirt0.1', 'skirt2.0', 'sleeve_left.0', 'hair_c.0', 'hair_s.L.0', 'leftBustSoft', 'leftSeatSoft', 'leftThighSoft', 'bellySoft']
WANT = A[1].split(',') if len(A) > 1 and A[1] else [b for b in DEFAULT if b in B]

def heat(w):
    w = np.clip(w, 0, 1); stops = np.array([[.05, .1, .55], [.1, .75, .3], [.95, .9, .1], [.9, .08, .05]]); x = w * 3; i = np.minimum(x.astype(int), 2); f = (x - i)[:, None]
    return stops[i] * (1 - f) + stops[i + 1] * f

def paint(fn):
    for o in obs:
        me = o.data; a = me.color_attributes.get('mqw') or me.color_attributes.new('mqw', 'FLOAT_COLOR', 'POINT'); me.color_attributes.active_color = a
        C = fn(o); a.data.foreach_set('color', np.c_[C, np.ones(len(C))].astype(np.float32).ravel())

def weights_of(o, b):
    w = np.zeros(len(o.data.vertices)); g = o.vertex_groups.get(b)
    if g:
        for v in o.data.vertices:
            for x in v.groups:
                if x.group == g.index: w[v.index] = x.weight
    return w

def views_for(b):
    if any(k in b for k in ('Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little')): return {'top': [0, 89], 'under': [0, -89]}
    if 'Leg' in b or 'Foot' in b or b.startswith('skirt'): return {'front': [0, 0], 'side': [90, 0]}
    if b.startswith('hair'): return {'back': [180, 0], 'side': [90, 0]}
    if b.endswith('Soft'): return {'front': [0, 0], 'side': [90, 0]}
    if b in ('hips', 'spine', 'chest', 'upperChest'): return {'front': [0, 0], 'side': [90, 0]}
    return {'front': [0, 0], 'back': [180, 0]}

def frame(b):
    bn = B[b]; h, t = bn.head_local, bn.tail_local; c = (h + t) / 2; L = (t - h).length
    w = .14 if any(k in b for k in ('Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little')) else max(.2, L * 2.6)
    if b.startswith(('hair', 'skirt', 'sleeve')): w = max(w, .4)
    if b == 'head': w = min(.5, L * 1.6)
    return [c.x, c.y, c.z, w]

shots.mode('clay'); sh = sc.display.shading; sh.color_type = 'VERTEX'; sh.show_cavity = False; sh.light = 'STUDIO'; files = []
for b in WANT:
    paint(lambda o: heat(weights_of(o, b)))
    for vn, v in views_for(b).items():
        shots.camera(v, 420, frame(b)); p = f'{OUT}/w_{b}_{vn}.png'; sc.render.filepath = p; bpy.ops.render.render(write_still=True); files.append((p, f'{b} {vn}'))
shots.sheet(f'{WS}/out/look_weights.jpg', [f'{l}={p}' for p, l in files], cols=8, size='300x300', bg='#454f5c')

# which bone owns a vertex: each vertex in the colour of its strongest bone
names = sorted({g.name for o in obs for g in o.vertex_groups}); rng = np.random.default_rng(7)
col = {n: colorsys.hsv_to_rgb((i * .618) % 1, .55 + .4 * rng.random(), .75 + .25 * rng.random()) for i, n in enumerate(names)}
def strongest(o):
    C = np.full((len(o.data.vertices), 3), .3); gi = {g.index: g.name for g in o.vertex_groups}
    for v in o.data.vertices:
        if v.groups: C[v.index] = col[gi[max(v.groups, key=lambda x: x.weight).group]]
    return C
paint(strongest); own = []
for vn, v, fc in (('front', [0, 0], None), ('back', [180, 0], None), ('side', [90, 0], None), ('shoulder', [25, 10], frame('leftUpperArm')[:3] + [.3]),
                  ('hip', [30, 0], [0, 0, B['leftUpperLeg'].head_local.z - .02, .36]), ('hand', [0, 89], frame('leftHand'))):
    shots.camera(v, 600, fc); p = f'{OUT}/own_{vn}.png'; sc.render.filepath = p; bpy.ops.render.render(write_still=True); own.append(p)
shots.sheet(f'{WS}/out/look_bone_map.jpg', own, cols=3, size='520x520', bg='#454f5c')
for p in [p for p, _ in files] + own: os.remove(p)
print(f'WEIGHTS {len(WANT)} bones')
