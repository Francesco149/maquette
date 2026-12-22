"""One hand followed through a clip, close to (./mq.sh hand CLIP FILM L|R): Blender's half. hand_sheet.py puts the film beside it.
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/handcam.py -- SPEC.json     SPEC: {clip, side, arm, frames, size, wide, views (the film's cameras), own (names), out, part: [i, n]}
Through the film's cameras, and from cameras that turn with the hand: on the palm, on its back, from the thumb's edge, onto the fingertips, the fingers always up: there a kink, a twisted wrist or a finger through another cannot hide.
Writes facts.json too: every frame of the clip, how wrist and fingers are bent, where the hand is."""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Matrix, Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots, handfacts
S = json.load(open(sys.argv[sys.argv.index('--') + 1])); sc = bpy.context.scene; arm = bpy.data.objects['rig']; P = arm.pose.bones; B = arm.data.bones; out = S['out']; nm = {'L': 'left', 'R': 'right'}[S['side']]; g = 1 if S['side'] == 'L' else -1; clip = S['clip']; I, N_ = S['part']
for ad, suf in [(arm.animation_data, '')] + [(o.data.shape_keys.animation_data, '_' + o.name) for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and o.data.shape_keys.animation_data]:
    for t in ad.nla_tracks: t.mute = True
    ad.action = bpy.data.actions.get(clip + suf)
for o in bpy.data.objects:
    if o.type == 'MESH' and (o.get('face_mode') == 'swap' or o.name == 'mq_ground'): o.hide_render = True
END = int(bpy.data.actions[clip].frame_range[1]); M = arm.matrix_world; H = lambda n: M @ P[nm + n].head
def go(f): sc.frame_set(min(max(1, f + 1), END)); bpy.context.view_layer.update()
if I == 0: json.dump(handfacts.facts(arm, S['side'], go, range(END)), open(out + '/facts.json', 'w'))
shots.mode('tex'); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.62, .68, .72); shots.camera([0, 0], S['size'], [0, 0, .5, 1]); cam = bpy.data.objects['mqcam']
def shoot(c, d, up, name, near):
    z = d.normalized(); y = (up - z * up.dot(z)).normalized(); cam.matrix_world = Matrix.Translation(c + z * 5) @ Matrix((y.cross(z), y, z)).transposed().to_4x4(); cam.data.ortho_scale = S['wide']; cam.data.clip_start = 5 - .09 if near else .1; sc.render.resolution_x = sc.render.resolution_y = S['size']; sc.render.filepath = f'{out}/{name}.png'; bpy.ops.render.render(write_still=True)
own_ = [o for o in bpy.data.objects if o.type == 'MESH' and not o.hide_render]; mine = [o for o in own_ if o.name.startswith(('hand', 'body')) or o.name.startswith('sleeve') and o.name.endswith(S['side'])]      # round the hand: the hands, the arm, its sleeve; the rest would only be slices of her
def only(L):
    for o in own_: o.hide_render = o not in L
for f in S['frames'][I::N_]:
    go(f); m, p, t = handfacts.axes(H('Hand'), H, g); c = H('LowerArm').lerp(H('Hand'), .62) if S['arm'] else H('Hand').lerp(H('MiddleProximal'), .72)
    only(own_)
    for V in S['views']: a, e = math.radians(V['az']), math.radians(V['el']); shoot(c, Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))), Vector((0, 0, 1)), f"{V['name']}_{f:04d}", False)
    only(mine)
    for n in S['own']: d, up = {'palm': (p, m), 'back': (-p, m), 'thumb edge': (t, m), 'fingertips': (m, -p)}[n]; shoot(c, d, up, f'{n}_{f:04d}', True)
sys.stdout.flush(); os._exit(0)
