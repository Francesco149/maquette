"""A candidate as the film's cameras see it, for vary.py to measure and to lay under the film: Blender's half.
  blender -b --disable-autoexec CANDIDATE/out/anim/CLIP.blend -P mq/varyshot.py -- SPEC.json
SPEC: {clip, out, facts (write facts_L.json, facts_R.json: every frame, handfacts.py), body: {frames, k, views}: her whole, k times the film's size, cells: [{side, view, frames, size, wide}]: close to, the window following the wrist}"""
import bpy, sys, os, json, math
from mathutils import Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots, handfacts
S = json.load(open(sys.argv[sys.argv.index('--') + 1])); sc = bpy.context.scene; arm = bpy.data.objects['rig']; clip, out = S['clip'], S['out']; os.makedirs(out, exist_ok=True)
for ad, suf in [(arm.animation_data, '')] + [(o.data.shape_keys.animation_data, '_' + o.name) for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and o.data.shape_keys.animation_data]:
    for t in ad.nla_tracks: t.mute = True
    ad.action = bpy.data.actions.get(clip + suf)
for o in bpy.data.objects:
    if o.type == 'MESH' and (o.get('face_mode') == 'swap' or o.name == 'mq_ground'): o.hide_render = True
END = int(bpy.data.actions[clip].frame_range[1])
def go(f): sc.frame_set(min(max(1, f + 1), END)); bpy.context.view_layer.update()
F = {}
if S.get('facts'):
    ms = [(o, o.hide_viewport) for o in bpy.data.objects if o.type == 'MESH']
    for o, _ in ms: o.hide_viewport = True                               # bones only: ten times faster
    for s in 'LR': F[s] = handfacts.facts(arm, s, go, range(END)); json.dump(dict(rest=[[*v] for v in handfacts.rest(arm, s)], frames=F[s]), open(f'{out}/facts_{s}.json', 'w'))
    for o, h in ms: o.hide_viewport = h
if S.get('body') or S.get('cells'):
    shots.mode('tex'); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.62, .68, .72); jobs = {}
    if S.get('body'):
        for f in S['body']['frames']: jobs.setdefault(f, []).extend(('body', v, None) for v in S['body']['views'])
    for c in S.get('cells', []):
        for f in c['frames']: jobs.setdefault(f, []).append(('cell', c['view'], c))
    for f in sorted(jobs):
        go(f)
        for kind, V, c in jobs[f]:
            a, e = math.radians(V['az']), math.radians(V['el']); r = Vector((math.cos(a), math.sin(a), 0)); d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))); u = d.cross(r); o = Vector(V['center'])
            if kind == 'body': C, wide, size, name = o, max(V['size']) / V['px'], [round(x * S['body']['k']) for x in V['size']], f"body_{V['name']}_{f:04d}"
            else:
                q = F[c['side']][min(f, END - 1)]; w, l = Vector(q['wrist']), Vector(q['el']); p = w + (l - w).normalized() * c['back'] - o; C, wide, size, name = o + r * p.dot(r) + u * p.dot(u), c['wide'], [c['size']] * 2, f"cell_{c['side']}_{V['name']}_{f:04d}"
            shots.camera([V['az'], V['el']], 100, [*C, wide]); sc.render.resolution_x, sc.render.resolution_y = size; sc.render.filepath = f'{out}/{name}.png'; bpy.ops.render.render(write_still=True)
print('SHOT', clip); sys.stdout.flush(); os._exit(0)
