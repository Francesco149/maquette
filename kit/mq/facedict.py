"""Her own eyes in every state she has, from dead ahead: what faceread.py compares a film with.
  blender -b --disable-autoexec out/rig.blend -P mq/facedict.py -- WORKSPACE      -> out/film/eyes/*.png, out/film/eyes.json"""
import bpy, sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots
A = sys.argv[sys.argv.index('--') + 1:]; WS = os.path.abspath(A[0]); OUT = WS + '/out/film/eyes'; os.makedirs(OUT, exist_ok=True); arm = bpy.data.objects['rig']; arm.animation_data_clear(); sc = bpy.context.scene
for b in arm.pose.bones: b.rotation_quaternion = (1, 0, 0, 0); b.location = (0, 0, 0); b.scale = (1, 1, 1)
for o in bpy.data.objects:
    if o.type == 'MESH': o.hide_render = o.get('face_mode') == 'swap' or not (o.get('mat') in ('face', 'eye', 'mouth', 'hair'))
keys = [k for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys for k in o.data.shape_keys.key_blocks[1:] if k.name != 'fit']; have = {k.name for k in keys}
h, t = arm.data.bones['head'].head_local, arm.data.bones['head'].tail_local; R = (t - h).length / 2; c = (h + t) / 2; ir = bpy.data.objects.get('iris.L'); ez = sum(v.co.z for v in ir.data.vertices) / len(ir.data.vertices) if ir else c.z - .3 * R; box = [-.95 * R, .95 * R, ez - .62 * R, ez + .5 * R]; S = 1000 / min(1., sum(abs(v.co.x) for v in ir.data.vertices) / len(ir.data.vertices) / .06 if ir else 1.)      # as many pixels across a small face as across a chibi's
at = json.load(open(WS + '/out/film/cams.json')).get('at_rest', {'happy': .17}) if os.path.exists(WS + '/out/film/cams.json') else {'happy': .17}; at = {k: v for k, v in at.items() if k in have}; REST = {k: v for k, v in at.items() if k in ('happy', 'relaxed', 'angry', 'sad', 'surprised', 'deadpan', 'irisSmall') or k.startswith(('eye', 'blink'))}; LOOK = {k: v for k, v in at.items() if k.startswith('look')}      # as she stands in the film's first frame
lids = [REST] + [{k: v} for k in ('eyeHalf', 'eyeAngry', 'eyeSad', 'eyeFlat', 'eyeWide', 'eyeShock') for v in (.5, 1.)]; look = [{}] + [{k: .8} for k in ('lookLeft', 'lookRight', 'lookUp', 'lookDown')]
D = [{**l, **(g or (LOOK if l is REST else {}))} for l in lids for g in (look if l is REST or 1. in l.values() and not {'eyeShock', 'eyeWide'} & set(l) else [{}])] + [{**l, 'irisSmall': v} for l in (REST, {'eyeWide': 1.}, {'eyeShock': 1.}, {'eyeShock': .6}) for v in (.5, 1.)] + [{'blink': v} for v in (.3, .55, .8, 1.)] + [{'eyeJoy': v} for v in (.4, .7, 1.)] + [{'eyeJoy': .5, 'blink': .5}]
BR = [{**REST, **LOOK, **b} for b in [{k: v for k, v in at.items() if k.startswith('brow')}] + [{k: v} for k in ('browAngry', 'browSad') for v in (.4, .7, 1.)] + [{k + 'Left': v, k + 'Right': v} for k in ('browUp', 'browDown') for v in (.5, 1.)] + [{'browAngry': 1., 'browDownLeft': v, 'browDownRight': v} for v in (.4, .8)] + [{'browSad': 1., 'browUpLeft': .5, 'browUpRight': .5}, {'browSad': .7, 'browDownLeft': .5, 'browDownRight': .5}]]
D = [d for d in D if set(d) <= have]; n_eyes = len(D); D += [d for d in BR if set(d) <= have]; shots.mode('tex'); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.62, .68, .72)
W, H = round((box[1] - box[0]) * S), round((box[3] - box[2]) * S); shots.camera([0, 0], 100, [(box[0] + box[1]) / 2, 0, (box[2] + box[3]) / 2, max(W, H) / S]); sc.render.resolution_x, sc.render.resolution_y = W, H
for i, d in enumerate(D):
    for k in keys: k.value = d.get(k.name, 0.)
    sc.render.filepath = f'{OUT}/{i:03d}.png'; bpy.ops.render.render(write_still=True)
json.dump(dict(box=box, S=S, size=[W, H], rest=at, states=D[:n_eyes], brows=D[n_eyes:]), open(WS + '/out/film/eyes.json', 'w')); print('EYES', len(D)); sys.stdout.flush(); os._exit(0)
