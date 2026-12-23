"""The files someone else opens, in one go (a run spent two hours making these by hand).   ./mq.sh deliver [NAME]
  blender -b --disable-autoexec out/anim.blend -P mq/deliver.py -- WORKSPACE NAME
out/play/NAME.glb        for any viewer: the clips (no _lod), the blend-shape face only, textures inside
out/play/NAME.blend      press Space: the clips one after another on one timeline, markers with their names
out/play/reel_*.png      frames of the reel (mq.sh makes out/play/NAME.mp4): idle, walk three times round across the floor, the rest once
out/play/check.txt       the GLB read back: largest distance of any bone from the baked one over every clip's frames (must be < 0.2 mm)
The game's own files stay out/anim.glb and out/anim_lod.glb (both faces, collider and spring data in extras)."""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots
A = sys.argv[sys.argv.index('--') + 1:]; WS = os.path.abspath(A[0]); NAME = A[1] if len(A) > 1 and A[1] else 'character'; OUT = WS + '/out/play'; os.makedirs(OUT, exist_ok=True)
PART = [int(x) for x in A[2].split('/')] if len(A) > 2 else None                                # --reel share i/n
J = json.load(open(WS + '/out/anim.json')); arm = bpy.data.objects['rig']; sc = bpy.context.scene; sc.render.fps = 30; sc.render.fps_base = 1
order = [c for c in ('idle', 'walk', 'run', 'jump', 'greet') if c in J] + [c for c in J if c not in ('idle', 'walk', 'run', 'jump', 'greet')]; reps = {c: 3 if J[c]['loop'] and any(J[c]['travel']) else 1 for c in order}
for o in [o for o in bpy.data.objects if o.type == 'MESH' and o.get('face_mode') == 'swap']: bpy.data.objects.remove(o)
ads = [(arm.animation_data, '')] + [(o.data.shape_keys.animation_data, '_' + o.name) for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and o.data.shape_keys.animation_data]
def tracks(f):
    for ad, suf in ads:
        ad.action = None
        for t in list(ad.nla_tracks): ad.nla_tracks.remove(t)
        f(ad, suf)
def single(ad, suf):
    for n in order:
        act = bpy.data.actions.get(n + suf)
        if act: t = ad.nla_tracks.new(); t.name = n; t.strips.new(n, 1, act)
def length(n): return J[n]['frames'] + (0 if J[n]['loop'] else 1)
if not PART:
    tracks(single)
    for o in bpy.data.objects: o.select_set(o.type in ('MESH', 'ARMATURE'))
    bpy.ops.export_scene.gltf(filepath=f'{OUT}/{NAME}.glb', export_format='GLB', use_selection=True, export_yup=True, export_extras=True, export_morph=True, export_morph_normal=False, export_skins=True,
                              export_animations=True, export_animation_mode='NLA_TRACKS', export_force_sampling=True, export_anim_slide_to_zero=True)
    from mq import prop; prop.stamp(f'{OUT}/{NAME}.glb', J); ref = {}
    def play(a, name, off):
        a.animation_data_create() if not a.animation_data else None
        for t in a.animation_data.nla_tracks: t.mute = True
        a.animation_data.action = bpy.data.actions.get(name)
    bones = [b.name for b in arm.data.bones if not b.name.startswith(('hair', 'skirt', 'tail_'))]           # the sleeves too: they are keyed in place as well as turned
    for n in order:
        arm.animation_data.action = bpy.data.actions[n]
        for f in range(1, length(n) + 1, 3): sc.frame_set(f); bpy.context.view_layer.update(); ref[(n, f)] = [arm.matrix_world @ arm.pose.bones[b].head for b in bones]
    before = set(bpy.data.objects); acts = set(bpy.data.actions); bpy.ops.import_scene.gltf(filepath=f'{OUT}/{NAME}.glb'); new = [o for o in bpy.data.objects if o not in before]; a2 = next(o for o in new if o.type == 'ARMATURE'); worst = (0, '')
    na = {}
    for x in bpy.data.actions:
        if x not in acts:
            for n in order:
                if x.name == n or x.name.startswith(n + '.') or x.name.startswith(n + '_rig'): na.setdefault(n, x)
    for n in order:
        if n not in na: worst = (9, n + ' missing'); continue
        a2.animation_data_create(); [setattr(t, 'mute', True) for t in a2.animation_data.nla_tracks]; a2.animation_data.action = na[n]
        if hasattr(a2.animation_data, 'action_suitable_slots') and a2.animation_data.action_slot is None and a2.animation_data.action_suitable_slots: a2.animation_data.action_slot = a2.animation_data.action_suitable_slots[0]
        for f in range(1, length(n) + 1, 3):
            sc.frame_set(f - 1); bpy.context.view_layer.update()
            d = max((a2.matrix_world @ a2.pose.bones[b].head - p).length for b, p in zip(bones, ref[(n, f)])); worst = max(worst, (d, f'{n} frame {f}'))
    for o in new: bpy.data.objects.remove(o)
    msg = f'READBACK largest bone distance {worst[0] * 1000:.3f} mm ({worst[1]}): {"ok" if worst[0] < .0002 else "FAIL"}'; open(OUT + '/check.txt', 'w').write(msg + '\n'); print(msg)
# the timeline: clips one after another
T = []; t0 = 1
for n in order:
    for k in range(reps[n]): T.append((n, k, t0)); t0 += length(n)
end = t0 - 1
if not PART:
    def line(ad, suf):
        t = ad.nla_tracks.new(); t.name = 'reel'
        for n, k, s in T:
            act = bpy.data.actions.get(n + suf)
            if act: st = t.strips.new(f'{n} {k + 1}', s, act); st.extrapolation = 'NOTHING'; st.blend_type = 'REPLACE'
    tracks(line); sc.frame_start, sc.frame_end = 1, end
    for m in list(sc.timeline_markers): sc.timeline_markers.remove(m)
    for n, k, s in T:
        if k == 0: sc.timeline_markers.new(n, frame=s)
    sc.frame_set(1); bpy.ops.wm.save_as_mainfile(filepath=f'{OUT}/{NAME}.blend', copy=True)
    open(OUT + '/reel.txt', 'w').write('\n'.join(f'{s} {n}' for n, k, s in T if k == 0)); print(f'DELIVERED out/play/{NAME}.glb, {NAME}.blend: ' + ', '.join(f'{n} {length(n)}' for n in order) + f'; reel {end} frames')
else:
    shots.mode('tex'); shots.ink(); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.36, .42, .48); sc.render.image_settings.color_mode = 'RGB'
    me = bpy.data.meshes.new('floor'); N = 30; S = .12; me.from_pydata([((i - N / 2) * S, (j - N / 2) * S, -.0008) for i in range(N + 1) for j in range(N + 1)], [], [(i * (N + 1) + j, (i + 1) * (N + 1) + j, (i + 1) * (N + 1) + j + 1, i * (N + 1) + j + 1) for i in range(N) for j in range(N)])
    fl = bpy.data.objects.new('floor', me); sc.collection.objects.link(fl)
    for k, c in enumerate(((.60, .66, .70, 1), (.55, .61, .66, 1))): m = bpy.data.materials.new(f'fl{k}'); m.diffuse_color = c; me.materials.append(m)
    for p in me.polygons: p.material_index = (p.index // N + p.index % N) % 2
    H = max(v.co.z for o in bpy.data.objects if o.type == 'MESH' and o.name != 'floor' for v in o.data.vertices); VIEWS = ([35, 8], [0, 4], [90, 2]); sc.render.resolution_percentage = 100
    for n, k, s in T:
        arm.animation_data.action = bpy.data.actions[n]
        for ad, suf in ads[1:]: ad.action = bpy.data.actions.get(n + suf)
        for f in range(1, length(n) + 1):
            g = s + f - 1
            if g % PART[1] != PART[0]: continue
            sc.frame_set(f); bpy.context.view_layer.update(); tr = Vector(J[n]['travel']); go = (k - (reps[n] - 1) / 2) * tr if reps[n] > 1 else Vector(); arm.location = go; bpy.context.view_layer.update()
            c = Vector((0, 0, H * .5)) + (go + tr * ((f - 1) / J[n]['frames']) if reps[n] > 1 else Vector())
            for i, v in enumerate(VIEWS): shots.camera(v, 640, [c.x, c.y, c.z + .03, H * 1.22]); sc.render.resolution_y = 720; sc.render.filepath = f'{OUT}/reel_{i}_{g:05d}.png'; bpy.ops.render.render(write_still=True)
            arm.location = (0, 0, 0)
