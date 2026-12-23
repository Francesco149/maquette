"""Her first frame for a film, from three cameras at once (./mq.sh film-start [CLIP]): from the front, from her side, and her face close to, one picture, how she stands at the start of CLIP (default idle).
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/still.py -- WORKSPACE CLIP     ->  out/film/view_*.png (start.png is put together from them), out/film/cams.json
Without a rig (out/model.blend, ./mq.sh film-look) she stands as she was built.
An image-to-video model given this picture keeps the three in step: they are the same body at the same moment, and it goes on treating them so, whatever the text says. From the first frame on every pixel is a known point of her (filmpts.py)."""
import bpy, sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots, prop
A = sys.argv[sys.argv.index('--') + 1:]; OUT = os.path.abspath(A[0]) + '/out/' + (A[2] if len(A) > 2 else 'film'); clip = A[1]; os.makedirs(OUT, exist_ok=True); sc = bpy.context.scene; arm = bpy.data.objects.get('rig'); P = arm.pose.bones if arm else None
VIEWS = [('front', 20, 5, 480, 896), ('side', 90, 5, 480, 896), ('face', 12, 2, 640, 896)]
for ad, suf in [] if not arm else [(arm.animation_data, '')] + [(o.data.shape_keys.animation_data, '_' + o.name) for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and o.data.shape_keys.animation_data]:
    for t in ad.nla_tracks: t.mute = True
    ad.action = bpy.data.actions.get(clip + suf)
for o in bpy.data.objects:
    if o.type == 'MESH' and (o.get('face_mode') == 'swap' or o.name == 'mq_ground'): o.hide_render = True
shots.mode('tex'); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.62, .68, .72); sc.frame_set(2); sc.frame_set(1); bpy.context.view_layer.update()
from mathutils import Vector
RIG = os.path.abspath(A[0]) + '/out/rig.json'; HELD = [(n, I) for n, I in (json.load(open(RIG)).get('held') or {}).items() if P[I['bone']].scale.x > .5 and len(I['plate']) == 2] if arm and os.path.exists(RIG) else []; hold = HELD[0] if HELD else None
if hold:                                                                 # she holds something and will swing it: room over her head and to all sides, and the second camera on the side of the hand that holds it, where her body never hides it
    g = -1 if hold[1]['hand'] == 'R' else 1; VIEWS = [('front', 20 * g, 5, 640, 896), ('side', 90 * g, 5, 560, 896), ('face', 12 * g, 2, 400, 896)]
if arm: h = P['hips'].head.copy(); hd = (P['head'].head + P['head'].tail) / 2; r = (P['head'].tail - P['head'].head).length / 2
else: f = bpy.data.objects['face']; chin = min((f.matrix_world @ v.co).z for v in f.data.vertices); r = (1 - chin) / 2; h = Vector((0, 0, .5)); hd = Vector((0, 0, 1 - r))      # not rigged yet: as she was built (film-look)
J = dict(clip=clip, views=[], at_rest={k.name: round(k.value, 3) for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys for k in o.data.shape_keys.key_blocks[1:] if k.name != 'fit' and abs(k.value) > .01}); x = 0      # at_rest: the face she starts with: all that is read off the film is read from there
if hold: J['prop'] = prop.for_film(hold, OUT, lambda p: (shots.camera([VIEWS[0][1], 5], 400, [h.x, h.y, .5, 1.3]), setattr(sc.render, 'filepath', p), bpy.ops.render.render(write_still=True)))      # its two sides in colours nothing else of her has
for n, az, el, W, H in VIEWS:
    face = n == 'face'; tall = (4.2 if hold else 3.1) * r * H / W if face else 1.5 if hold else 1.22; c = [hd.x, hd.y, hd.z - .12 * r] if face else [h.x, h.y, .67 if hold else .5]; shots.camera([az, el], H, [*c, tall]); sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.filepath = f'{OUT}/view_{n}.png'; bpy.ops.render.render(write_still=True); J['views'].append(dict(name=n, az=az, el=el, size=[W, H], center=c, px=H / tall, box=[x, 0, W, H], face=face)); x += W
json.dump(J, open(OUT + '/cams.json', 'w'), indent=1); print('STILL', OUT + '/start.png'); sys.stdout.flush(); os._exit(0)
