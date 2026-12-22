"""Her hand in every named shape, four sides each (./mq.sh hands [names]): palm, thumb's side, back, between.   blender -b --disable-autoexec out/rig.blend -P mq/hands_sheet.py -- WORKSPACE OUTDIR [NAMES ...]"""
import bpy, sys, os, json, types, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots, hands, motion
from mathutils import Matrix, Vector
A = sys.argv[sys.argv.index('--') + 1:]; WS, OUT = os.path.abspath(A[0]), A[1]; arm = bpy.data.objects['rig']; B = arm.data.bones; sc = bpy.context.scene; C = types.SimpleNamespace(arm=arm, P=arm.pose.bones, B=B, SIDES={'L': ('left', 1), 'R': ('right', -1)}, RIGI=json.load(open(WS + '/out/rig.json')), rot=motion.rot); T = C.RIGI.get('shapes') or hands.ready(C)
f = WS + '/clips.py'; src = open(f).read() if os.path.exists(f) else ''; m = re.search(r'^ANIM\s*=', src, re.M)
if m:                                                                      # shapes set by eye
    env = {}
    try: exec('\n'.join(l for l in src.split('\n') if l.startswith(('ANIM', ' ', ')'))), env); hands.mine(T, env['ANIM'].get('hands'))
    except Exception as e: print('HANDS could not read ANIM in clips.py:', e)
for o in bpy.data.objects:
    if o.type == 'MESH': o.hide_render = not o.name.startswith('hand.L')
shots.mode('tex'); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.45, .5, .55); H = hands.hand_of(B); pal, m_, a = (Vector(x) for x in (H.pal, H.m, H.a)); w = B['leftHand'].head_local; L0 = [tuple(v) for v in (pal, m_, a, w)]; names = A[2:] or [n for n in T if n not in ('fat', 'rest')]
for k, n in enumerate(names):
    h = (C.RIGI.get('held') or {}).get(n[5:] if n.startswith('hold_') else ''); sd = h['hand'] if h else 'L'; g = -1 if sd == 'R' else 1; pal, m_, a, w = (Vector((v[0] * g, v[1], v[2])) for v in L0)      # a thing she holds: the hand that holds it, with it
    for o in bpy.data.objects:
        if o.type == 'MESH': o.hide_render = not (o.name.startswith('hand.' + sd) or h and o.name in h['parts'])
    motion.reset(arm); hands.put(C, sd, lambda q, d=0.: 1. if q == f'shape{sd}.' + n else d, [8, 20, 20, 20, 20]); bpy.context.view_layer.update(); c = w + m_ * H.L * .75
    for j, (vn, d) in enumerate((('palm', pal), ('thumb side', a), ('back', -pal), ('between', (pal + a * .8 + m_ * .4).normalized()))):
        shots.camera([0, 0], 260, [*c, H.L * (2.6 if h else 1.9)]); cam = bpy.data.objects['mqcam']; z = d.normalized(); x = m_.cross(z).normalized(); y = z.cross(x); cam.matrix_world = Matrix((x, y, z)).transposed().to_4x4(); cam.location = c + z * 2; sc.render.filepath = f'{OUT}/{k * 4 + j:02d}_{n} {vn}.png'; bpy.ops.render.render(write_still=True)
print('HANDS', ', '.join(names)); sys.stdout.flush(); os._exit(0)
