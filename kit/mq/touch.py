"""Where the parts of a clip meet, close to (./mq.sh touch CLIP; every full bake makes it): arms, hands, sleeves, what she holds, hanging hair against all they could go through, each at its worst moment and from the side it shows best.
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/touch.py -- WORKSPACE CLIP OUTDIR [CELLS]      -> OUTDIR/NN_*.png, one a place
It judges nothing and no gate reads it: a sleeve lies on a hip and nobody minds. It chooses what is looked at. Measured on faults that were known: of nine in clips a reader found none on the sheets of whole bodies, however hard it thought, and all nine in pictures
like these. Skin before skin has no line between and looks sunk in: only what really crosses comes in here."""
import bpy, sys, os, re, json, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots
A = sys.argv[sys.argv.index('--') + 1:]; WS, clip, OUT = os.path.abspath(A[0]), A[1], A[2]; CELLS = int(A[3]) if len(A) > 3 else 8; os.makedirs(OUT, exist_ok=True)
sc = bpy.context.scene; arm = bpy.data.objects['rig']; info = json.load(open(WS + '/out/rig.json')); cls = info['classes']
for ad, suf in [(arm.animation_data, '')] + [(o.data.shape_keys.animation_data, '_' + o.name) for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and o.data.shape_keys.animation_data]:
    for t in ad.nla_tracks: t.mute = True
    ad.action = bpy.data.actions.get(clip + suf)
END = int(bpy.data.actions[clip].frame_range[1]); J = json.load(open(f'{WS}/out/anim/{clip}.json')).get(clip, {}) if os.path.exists(f'{WS}/out/anim/{clip}.json') else {}
obs = [o for o in bpy.data.objects if o.type == 'MESH' and o.get('face_mode') != 'swap' and o.name != 'mq_ground' and not o.hide_render]
for o in bpy.data.objects:
    if o.type == 'MESH' and o not in obs: o.hide_render = True
SIDE = {'left': 'L', 'right': 'R'}

def groups(o):
    """-> the group of each face: arms from the elbow down apart from the trunk, everything else by what the rig says it is"""
    k = cls.get(o.name, 'cloth'); n = len(o.data.polygons); s = '.L' if o.name.endswith('.L') else '.R' if o.name.endswith('.R') else ''
    if o.name.startswith('hand.'): return ['arm' + s] * n
    if o.name == 'body':
        nm = {g.index: g.name for g in o.vertex_groups}; own = []
        for v in o.data.vertices: g = max(v.groups, key=lambda g: g.weight, default=None); b = nm[g.group] if g else ''; own.append('arm.' + SIDE[b[:4] if b.startswith('left') else b[:5]] if any(x in b for x in ('LowerArm', 'Forearm', 'ElbowHelper', 'Hand')) and b.startswith(('left', 'right')) else 'upper arm.' + SIDE[b[:4] if b.startswith('left') else b[:5]] if ('UpperArm' in b or 'Shoulder' in b) and b.startswith(('left', 'right')) else 'leg' if 'Leg' in b or 'Knee' in b or 'Foot' in b else 'body')
        return [max(set(q := [own[i] for i in p.vertices]), key=q.count) for p in o.data.polygons]
    return [{'held': 'held', 'hair': 'lock ' + o.name, 'head': 'hair on her head' if o.name.startswith('hair') else 'head', 'skirt': 'skirt', 'sleeve': 'sleeve' + s, 'shoe': 'shoe'}.get(k, 'clothes')] * n
G = {o.name: groups(o) for o in obs}; NAMES = sorted({g for v in G.values() for g in v}); MOVE = [g for g in NAMES if g.startswith(('arm', 'upper', 'held', 'lock', 'sleeve'))]; GRIP = {h['hand'] for h in (info.get('held') or {}).values()} if J.get('held') else set()

def surfaces():
    dg = bpy.context.evaluated_depsgraph_get(); V, F = {g: [] for g in NAMES}, {g: [] for g in NAMES}
    for o in obs:
        e = o.evaluated_get(dg); me = e.to_mesh(); n = len(me.vertices); co = np.empty(3 * n); me.vertices.foreach_get('co', co); M = np.array(e.matrix_world); co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; g = G[o.name]
        if len(me.polygons) == len(g):
            for k in set(g): b = len(V[k]); V[k].extend(map(tuple, co)); F[k].extend([b + i for i in p.vertices] for p, q in zip(me.polygons, g) if q == k)
        e.to_mesh_clear()
    return {k: (BVHTree.FromPolygons(V[k], F[k]), np.array([np.mean([V[k][i] for i in f], 0) for f in F[k]])) for k in NAMES if F[k]}

def meets(a, b):
    """Is it worth knowing that these two cross? Not what grows from the other: hair out of hair, an arm out of its shoulder."""
    k, j = (re.split(r'[ .]', g)[0] for g in (a, b))
    if k == 'lock': return j in ('body', 'clothes', 'skirt', 'upper', 'leg')
    if k == 'held': return j != 'lock' and j != 'upper'
    if k == 'sleeve': return j in ('body', 'clothes', 'skirt', 'head', 'leg') or j == 'sleeve' and a < b
    if k == 'upper': return j == 'clothes' or j == 'sleeve'
    return j not in ('upper', 'held', 'arm') or j == 'arm' and a < b                      # arm: from the elbow down
def pairs(): return [(a, b) for a in MOVE for b in NAMES if a != b and meets(a, b)]
P = pairs(); arm.data.pose_position = 'REST'; bpy.context.view_layer.update(); S = surfaces(); REST = {p: {i for i, _ in S[p[0]][0].overlap(S[p[1]][0])} for p in P if p[0] in S and p[1] in S}; arm.data.pose_position = 'POSE'
hits = []
for f in range(1, END + 1, 2 if END < 100 else 3):
    sc.frame_set(f); bpy.context.view_layer.update(); S = surfaces()
    for a, b in REST:
        T = sorted({i for i, _ in S[a][0].overlap(S[b][0])} - REST[a, b])                 # what crosses as she is built is no matter of the clip
        if T: hits.append((a, b, f, S[a][1][T]))
AZ = [-90, -60, -35, -10, 10, 35, 60, 90, 145, 180, 215]; dirs = [Vector((math.sin(math.radians(a)) * .98, -math.cos(math.radians(a)) * .98, .17)) for a in AZ]
best = {}
for a, b, f, C in hits:                                                  # how long the crossing is, before anybody asks whether it is seen
    n = float(np.linalg.norm(np.ptp(C, 0))); best.setdefault((a, b), []).append((n, f, C))
found = []
for (a, b), L in best.items():
    for n, f, C in sorted(L, key=lambda x: -x[0])[:3]:
        sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get(); Q = C[:: max(1, len(C) // 24)]; see = []
        for d in dirs: see.append(sum(1 for q in Q if not sc.ray_cast(dg, Vector(q) + d * .012, d, distance=3)[0]) / len(Q))
        k = int(np.argmax(see)); found.append((n * see[k], n, see[k], f, a, b, AZ[k], C.mean(0).tolist(), len(L)))
found.sort(key=lambda x: -x[0]); took = []; kind = lambda x: tuple(re.split(r'[_.\d]', g)[0] for g in x[4:6]); grips = [next((x for x in found if x[4] == 'held' and x[5] == 'arm.' + s), None) for s in sorted(GRIP)]; grips = [g for g in grips if g]
for x in found:                                                          # at most two of a kind, none twice from the same moment and place, a grip in any case
    if len(took) < CELLS - len(grips) and x[0] > .004 and x not in grips and sum(kind(y) == kind(x) for y in took) < 2 and all((x[4], x[5]) != (y[4], y[5]) and (abs(x[3] - y[3]) > 6 or math.dist(x[7], y[7]) > .08) for y in took + grips): took.append(x)
took += grips; say = lambda g: g.replace('lock ', '').replace('arm.', 'arm ').replace('sleeve.', 'sleeve ').replace('body', 'her skin').replace('held', 'what she holds'); shots.mode('tex'); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.62, .68, .72)
for i, x in enumerate(took): sc.frame_set(x[3]); shots.camera([x[6], 10], 900, [*x[7], min(.36, max(.17, x[1] * 2.2))]); sc.render.filepath = f"{OUT}/{i:02d}_{x[3]} {say(x[4])}, {say(x[5])}.png"; bpy.ops.render.render(write_still=True)
print('TOUCH', clip, '; '.join(f'{x[3]} {say(x[4])}, {say(x[5])}' for x in took)); sys.stdout.flush(); os._exit(0)
