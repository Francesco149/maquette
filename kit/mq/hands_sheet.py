"""Her hand in every named shape, four sides each (./mq.sh hands [names]): palm, thumb's side, back, between; `arm`: the bare arm at rest and as fist, from four sides, in clay and in colour.   blender -b --disable-autoexec out/rig.blend -P mq/hands_sheet.py -- WORKSPACE OUTDIR [NAMES ...]"""
import bpy, bmesh, math, sys, os, json, types, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots, hands, motion
from mathutils import Matrix, Vector
A = sys.argv[sys.argv.index('--') + 1:]; WS, OUT = os.path.abspath(A[0]), A[1]; arm = bpy.data.objects['rig']; B = arm.data.bones; sc = bpy.context.scene; C = types.SimpleNamespace(arm=arm, P=arm.pose.bones, B=B, SIDES={'L': ('left', 1), 'R': ('right', -1)}, RIGI=json.load(open(WS + '/out/rig.json')), rot=motion.rot); T = C.RIGI.get('shapes') or hands.ready(C)
f = WS + '/clips.py'; src = open(f).read() if os.path.exists(f) else ''; m = re.search(r'^ANIM\s*=', src, re.M)
if m:                                                                      # shapes set by eye
    env = {}
    try: exec('\n'.join(l for l in src.split('\n') if l.startswith(('ANIM', ' ', ')'))), env); hands.mine(T, env['ANIM'].get('hands'))
    except Exception as e: print('HANDS could not read ANIM in clips.py:', e)
names = A[2:] or [n for n in T if n not in ('fat', 'rest')]; bare = names == ['arm']; H = hands.hand_of(B); pal, m_, a = (Vector(x) for x in (H.pal, H.m, H.a)); w = B['leftHand'].head_local
for o in bpy.data.objects:
    if o.type == 'MESH': o.hide_render = not (o.name.startswith('hand.L') or bare and o.name == 'body')
def shot(f, c, d, up, width):
    shots.camera([0, 0], 300, [*c, width]); cam = bpy.data.objects['mqcam']; z = d.normalized(); x = up.cross(z).normalized(); y = z.cross(x); cam.matrix_world = Matrix((x, y, z)).transposed().to_4x4(); cam.location = c + z * 2; near = H.L * (1.2 if bare else 2); cam.data.clip_start, cam.data.clip_end = 2 - near, 2 + (near if bare else 9)      # the arm alone, not the hip behind it
    sc.render.filepath = f'{OUT}/{f}.png'; bpy.ops.render.render(write_still=True)
def look(m): shots.mode(m); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.45, .5, .55)
VIEWS = (('palm', pal), ('thumb side', a), ('back', -pal), ('between', (pal + a * .8 + m_ * .4).normalized())); look('tex')
if bare:                                                               # the arm from elbow to fingertips, relaxed and as a fist: does it swell and taper, is the wrist round?
    e = B['leftLowerArm'].head_local; k = 0
    for n in ('soft', 'fist'):
        motion.reset(arm); hands.put(C, 'L', lambda q, d=0.: 1. if q == 'shapeL.' + n else d, [8, 20, 20, 20, 20]); bpy.context.view_layer.update()
        for m in ('tex', 'clay'):
            look(m)
            for vn, d in (('front', Vector((0, -1, 0))), ('palm', pal), ('thumb side', a), ('back', -pal)): shot(f'{k:02d}_{n} {vn}', e.lerp(w, .8), d, (w - e).normalized(), (w - e).length * 2.1); k += 1
    names = []
def thing(n):
    """What she holds in this shape, plain: handle and blade (red the forehand side, dark the other), or a ball."""
    for o in [o for o in bpy.data.objects if o.name.startswith('held')]: bpy.data.objects.remove(o)
    h = C.RIGI.get('holds', {}).get(n)
    if not h: return
    def add(kind, scale, off, col):
        me = bpy.data.meshes.new('held'); bm = bmesh.new()
        if kind == 'ball': bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=1)
        elif kind == 'disc': bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=1, radius2=1, depth=2)
        else: bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=1.08, radius2=1.08, depth=2)
        bm.to_mesh(me); bm.free(); o = bpy.data.objects.new('held', me); sc.collection.objects.link(o); mt = bpy.data.materials.new('held'); mt.diffuse_color = (*col, 1); im = bpy.data.images.new('held', 4, 4); im.pixels = [*col, 1] * 16
        nt = mt.node_tree; t = nt.nodes.new('ShaderNodeTexImage'); t.image = im; nt.nodes.active = t; me.materials.append(mt); me.uv_layers.new(); o.matrix_world = hands.held(C, 'L', n) @ Matrix.Translation(off) @ Matrix.Rotation(math.pi / 2 if kind == 'disc' else 0, 4, 'X') @ Matrix.Diagonal((*scale, 1))
    z = h['size']
    if 'r' in z: return add('ball', z['r'] * 3, (0, 0, 0), (1, .62, .2))
    (a, b, l), (r, t) = z['handle'], z['blade']; add('stick', (a, b, l / 2), (0, 0, 0), (.62, .42, .24)); c = l / 2 + r * .97
    for k, col in ((.5, (.80, .16, .18)), (-.5, (.16, .15, .18))): add('disc', (r, r, t / 2), (0, t * k, c), col)
L0 = [tuple(v) for v in (pal, m_, a, w)]
for k, n in [(k, n) for k, n in enumerate(names) if n.startswith('hold_')]:      # her own things (prop.py), in the hand that holds them
    h = C.RIGI['held'][n[5:]]; sd = h['hand']; g = -1 if sd == 'R' else 1; pal_, up_, a_, w_ = (Vector((v[0] * g, v[1], v[2])) for v in L0); shown = {o.name: o.hide_render for o in bpy.data.objects if o.type == 'MESH'}
    for o in shown: bpy.data.objects[o].hide_render = not (o.startswith('hand.' + sd) or o in h['parts'])
    motion.reset(arm); hands.put(C, sd, lambda q, d=0.: 1. if q == f'shape{sd}.' + n else d, [8, 20, 20, 20, 20]); bpy.context.view_layer.update()
    for j, (vn, d) in enumerate((('palm', pal_), ('thumb side', a_), ('back', -pal_), ('between', (pal_ + a_ * .8 + up_ * .4).normalized()))): shot(f'{k * 4 + j:02d}_{n} {vn}', w_ + up_ * H.L * .82, d, up_, H.L * 3)
    for o, x in shown.items(): bpy.data.objects[o].hide_render = x
for k, n in enumerate(names):
    if n.startswith('hold_'): continue
    motion.reset(arm); hands.put(C, 'L', lambda q, d=0.: 1. if q == 'shapeL.' + n else d, [8, 20, 20, 20, 20]); bpy.context.view_layer.update(); thing(n); c = w + m_ * H.L * .82
    for j, (vn, d) in enumerate(VIEWS): shot(f'{k * 4 + j:02d}_{n} {vn}', c, d, m_, H.L * 2.15)
print('HANDS', '\nHANDS '.join(hands.facts(B, next(o for o in bpy.data.objects if o.name == 'hand.L'), {n: T[n] for n in names + ['fat'] if n in T and not n.startswith('hold_')}, C.RIGI.get('holds')) if names else ['arm'])); sys.stdout.flush(); os._exit(0)
