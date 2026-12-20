"""The clip through the film's own cameras, at the film's moments (./mq.sh beside CLIP FILM [what] [frames]): Blender's half. beside_sheet.py puts the film above it.
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/beside.py -- WORKSPACE CLIP CAMERAS.json SPEC.json     SPEC: {what, frames, wide, size, film: {view: {frame: [x, y]}}}
what: body, face, handL, handR, or a bone. A window that follows a part follows it in the clip and in the film each, so that shapes compare; how far the two are apart is printed."""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots
A = sys.argv[sys.argv.index('--') + 1:]; WS, clip = os.path.abspath(A[0]), A[1]; J = json.load(open(A[2])); S = json.load(open(A[3])); sc = bpy.context.scene; arm = bpy.data.objects['rig']; P = arm.pose.bones; out = f'{WS}/out/film/beside'; os.makedirs(out, exist_ok=True)
for ad, suf in [(arm.animation_data, '')] + [(o.data.shape_keys.animation_data, '_' + o.name) for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and o.data.shape_keys.animation_data]:
    for t in ad.nla_tracks: t.mute = True
    ad.action = bpy.data.actions.get(clip + suf)
for o in bpy.data.objects:
    if o.type == 'MESH' and (o.get('face_mode') == 'swap' or o.name == 'mq_ground'): o.hide_render = True
shots.mode('tex'); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.62, .68, .72); R = {}
for V in J['views']:
    if V['name'] not in S['views']: continue
    a, e = math.radians(V['az']), math.radians(V['el']); d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))); r = Vector((math.cos(a), math.sin(a), 0)); u = d.cross(r); c = Vector(V['center']); W, H = V['size']
    for f in S['frames']:
        sc.frame_set(min(f + 1, int(bpy.data.actions[clip].frame_range[1]))); bpy.context.view_layer.update(); w = S['what']
        if w == 'body': C, wide, size = c, max(W, H) / V['px'], (W * S['size'] // H, S['size'])
        else:
            b = {'handL': 'leftHand', 'handR': 'rightHand', 'face': 'head'}.get(w, w); p = arm.matrix_world @ (P[b].head.lerp(P[b].tail, 1.05 if 'Hand' in b else .34 if b == 'head' else .5)); q = p - c; C = c + r * q.dot(r) + u * q.dot(u); wide, size = S['wide'], (S['size'], S['size'])
            on = lambda x: [W / 2 + (x - c).dot(r) * V['px'], H / 2 - (x - c).dot(u) * V['px']]; R.setdefault(V['name'], {})[f] = on(p) + (on(arm.matrix_world @ P[b.replace('Hand', 'LowerArm')].head) + on(arm.matrix_world @ P[b].head) if 'Hand' in b else [])      # and her forearm, elbow to wrist
        shots.camera([V['az'], V['el']], 100, [*C, wide]); sc.render.resolution_x, sc.render.resolution_y = size; sc.render.filepath = f"{out}/{V['name']}_{f:04d}.png"; bpy.ops.render.render(write_still=True)
json.dump(R, open(out + '/where.json', 'w')); sys.stdout.flush(); os._exit(0)
