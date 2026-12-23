"""The body under the clothes, where nobody looks until a sleeve slides: how thick each limb is along its length, what an elbow and a knee keep when they fold, and a sheet of it (out/look_body.jpg).
  blender -b --disable-autoexec out/model.blend -P mq/bare.py -- WORKSPACE      (./mq.sh check, and ./mq.sh bare after a draft: folded as the rig will)
On a rig poses.py calls it: the same sheet and limits with her real weights, and slimmed as the rig slims her under her clothes."""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Matrix, Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots, motion
LIMIT = dict(elbow=.75, point=.85, hinge=.88)      # the elbow against the forearm; folded: how far the point of the joint reaches and how wide its hinge stays, against straight
unit = lambda v: v / (np.linalg.norm(v) + 1e-12)

def cut(V, E, c, n, r):
    """Where the edges E pass the plane through c across n, no further than r from c."""
    a, b = E.T; s = (V - c) @ n; m = s[a] * s[b] < 0; t = (s[a[m]] / (s[a[m]] - s[b[m]]))[:, None]; P = V[a[m]] * (1 - t) + V[b[m]] * t; return P[np.linalg.norm(P - c, axis=1) < r]
def thick(P, n):
    if len(P) < 6: return 0.
    u = unit(np.cross(n, (.3, .5, .8))); w = np.cross(n, u); W = [np.ptp(P @ (u * math.cos(q) + w * math.sin(q))) for q in np.linspace(0, math.pi, 24, endpoint=False)]; return (min(W) + max(W)) / 2
def limbs(V, E, J, R):
    """Her left limbs straight: mean thickness at places along them, in body heights."""
    E = E[(V[E, 0] > 0).all(1)]; out = {}
    for name, p, q, T, r in (('upper', 'shoulder', 'elbow', (.6, .75), 'elbow'), ('elbow', 'shoulder', 'elbow', (.99,), 'elbow'), ('fore', 'elbow', 'wrist', (.2, .33, .45), 'elbow'), ('wrist', 'elbow', 'wrist', (.96,), 'elbow'), ('thigh', 'hip', 'knee', (.5,), 'hip'), ('knee', 'hip', 'knee', (.99,), 'hip'), ('calf', 'knee', 'ankle', (.2, .3, .4), 'hip'), ('ankle', 'knee', 'ankle', (.96,), 'hip')):
        p, q = J[p], J[q]; n = unit(q - p); out[name] = round(max(thick(cut(V, E, p + (q - p) * t, n, R[r] * 2.4), n) for t in T), 4)
    return out
def fold(V, E, e, d1, d2, R, straight=None):
    """At a folded joint: how far its point reaches from the bone, and how wide it is along the hinge; against the same places of the straight limb."""
    ax = unit(np.cross(d1, d2)); out = unit(d1 - d2); P = cut(V, E, e, unit(d1 + d2), R * 2.4)
    if len(P) < 6: return None
    if straight is None: return float(((P - e) @ out).max()), float(np.ptp(P @ ax))
    return float(((P - e) @ out).max()) / straight[0], float(np.ptp(P @ ax)) / straight[1]

def draw(ws, bend, tag=''):
    """Bare and in clay from four sides; an arm and a leg straight, at 90 and at 130 degrees, edge-on to the fold: and once painted. bend(joint, degrees) poses her and says where to look: (joint, hinge)."""
    keep = {o.name: o.hide_render for o in bpy.data.objects}; pre = ws + '/out/bare_'; F = []; r = bpy.context.scene.render
    for o in bpy.data.objects:
        if o.type == 'MESH': o.hide_render = not (o.name == 'body' or o.name.startswith('hand.'))
    def shot(name, view, focus, m='clay'): shots.mode(m); shots.camera(view, 560, focus); r.filepath = f'{pre}{len(F)}.png'; bpy.ops.render.render(write_still=True); F.append(f'{name}={r.filepath}')
    bend(None, 0)
    for n, a in (('front', 0), ('three quarters', 40), ('side', 90), ('back', 180)): shot('bare, ' + n + tag, (a, 0), (0, 0, .45, .98))
    for j, w in (('elbow', .34), ('knee', .52)):
        for d, m in ((0, 'clay'), (90, 'clay'), (130, 'clay'), (90, 'tex')): c, ax = bend(j, d); shot(f'{j} {d}', (math.degrees(math.atan2(ax[0], -ax[1])), math.degrees(math.asin(max(-1, min(1, ax[2]))))), (*c, w), m)
    bend(None, 0); shots.sheet(ws + '/out/look_body.jpg', F, 4, '560x560')
    for f in F: os.remove(f.split('=', 1)[1])
    for o in bpy.data.objects: o.hide_render = keep.get(o.name, o.hide_render)
EDGE = lambda d1, d2, j: (lambda ax: ax if ax[0] > 0 else -ax)(unit(np.cross(d1, d2)))      # seen from outside, along the hinge

def on_model(ws):
    """The model has no bones yet: each joint folds by itself, weights along the limb and the kit's own helper bone in the middle."""
    info = json.load(open(ws + '/out/build.json')); J = {k[:-2]: np.array(v['at']) for k, v in info['joints'].items() if k.endswith('.L')}; R = {k[:-2]: v['r'] for k, v in info['joints'].items() if k.endswith('.L')}; b = bpy.data.objects.get('body')
    if b is None or any(k not in J for k in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')): return None
    obs = [o for o in bpy.data.objects if o.type == 'MESH' and (o is b or o.name == 'hand.L')]; X = {o.name: np.array([v.co for v in o.data.vertices]) for o in obs}; E = np.array([e.vertices for e in b.data.edges])
    def bend(j, deg):
        put(X)
        if j is None: return
        up, lo = ('shoulder', 'wrist') if j == 'elbow' else ('hip', 'ankle'); e = J[j]; d1, d2 = unit(e - J[up]), unit(J[lo] - e); fw = np.array((0, -1. if j == 'elbow' else 1., 0)); fw = fw - d2 * (fw @ d2); ax = unit(np.cross(d2, fw)); s = R[j] * 1.6; mid = unit(d1 + d2)
        T = lambda a: np.array(Matrix.Rotation(math.radians(a), 3, Vector(ax))); q = T(deg); d2_ = q @ d2; out = unit(d1 - d2_) if deg > 1 else -unit(fw); k, o = motion.fold(deg); L = np.linalg.norm(J[lo] - e); Y = {}
        for n, V in X.items():
            v = V - e; u = v @ mid; side = v - u[:, None] * mid; own = (V[:, 0] > 0) & (np.linalg.norm(side, axis=1) < R[j] * 3) & (u > -np.linalg.norm(e - J[up]) * .8) if n == 'body' else np.ones(len(V), bool); w = np.clip(u / s * .5 + .5, 0, 1); w = w * w * (3 - 2 * w); f = np.clip(1 - np.abs(u) / s, 0, 1); f = f * f * (3 - 2 * f) * (.52 + .28 * (side @ -unit(fw)) / (np.linalg.norm(side, axis=1) + 1e-9))
            h = v @ T(deg / 2).T; h = h + (h - (h @ ax)[:, None] * ax - (h @ unit(d1 + d2_))[:, None] * unit(d1 + d2_)) * k + out * o * R[j]; g = (v * (1 - w)[:, None] + (v @ q.T) * w[:, None]) * (1 - f)[:, None] + h * f[:, None]; Y[n] = np.where(own[:, None], e + g, V)
        put(Y); return e, EDGE(d1, d2_, j) if deg > 1 else EDGE(d1, fw, j)
    def put(Y):
        for o in obs: o.data.vertices.foreach_set('co', Y[o.name].astype(np.float32).ravel()); o.data.update()
    rep = limbs(X['body'], E, J, R); draw(ws, bend); put(X); return rep

def on_rig(ws, arm, info, picture=True):
    """What poses.py adds to the rig's faults, as (part, pose, how much, text, cure)."""
    b = bpy.data.objects.get('body'); B = arm.data.bones; H = lambda n, e='head_local': np.array(getattr(B[n], e)); bones = dict(shoulder='leftUpperArm', elbow='leftLowerArm', wrist='leftHand', hip='leftUpperLeg', knee='leftLowerLeg', ankle='leftFoot')
    if b is None or any(n not in B for n in bones.values()): return []
    J = {k: H(n) for k, n in bones.items()}; R = {k: B[n].length for k, n in (('elbow', 'leftElbowHelper'), ('knee', 'leftKneeHelper'))}; R['hip'] = R['knee'] * 1.6; E = np.array([e.vertices for e in b.data.edges]); G = {g.index: g.name for g in b.vertex_groups}; rows = []
    def verts(): bpy.context.view_layer.update(); o = b.evaluated_get(bpy.context.evaluated_depsgraph_get()); V = np.array([v.co for v in o.to_mesh().vertices]); o.to_mesh_clear(); return V
    def own(*names): w = np.array([sum(x.weight for x in v.groups if G[x.group] in names) for v in b.data.vertices]) > .5; return E[w[E].all(1)]
    def bend(j, deg):
        motion.reset(arm)
        if j is None: bpy.context.view_layer.update(); motion.helpers(arm); bpy.context.view_layer.update(); return
        up, lo = ('shoulder', 'wrist') if j == 'elbow' else ('hip', 'ankle'); d1, d2 = unit(J[j] - J[up]), unit(J[lo] - J[j]); fw = np.array((0, -1. if j == 'elbow' else 1., 0)); ax = unit(np.cross(d2, fw)); pb = arm.pose.bones[bones[j]]; rl = pb.bone.matrix_local.to_quaternion(); q = Matrix.Rotation(math.radians(deg), 3, Vector(ax)); pb.rotation_quaternion = rl.inverted() @ q.to_quaternion() @ rl
        bpy.context.view_layer.update(); motion.helpers(arm); bpy.context.view_layer.update(); d2 = np.array(q) @ d2; bend.d = d1, d2; return J[j], EDGE(d1, d2 if deg > 1 else fw, j)
    bend(None, 0); T = limbs(verts(), E, J, R); sheets = any(s['side'] == 'left' for s in (info.get('sheets') or {}).values()); tight = not sheets and any(np.linalg.norm(np.array([v.co for v in bpy.data.objects[n].data.vertices]) - J['elbow'], axis=1).min() < R['elbow'] * 1.8 for n, k in (info.get('kinds') or {}).items() if k.split(':')[0] in ('suit', 'sleeve', 'cloth') and n in bpy.data.objects)      # in a tight sleeve or a suit nobody sees her elbow, and the rig slims it
    if not tight and T['fore'] and T['elbow'] < LIMIT['elbow'] * T['fore']: rows.append(('body', 'arms_down', 100 * (1 - T['elbow'] / T['fore']), f"the elbow is {T['elbow'] / T['fore']:.2f} as thick as the forearm below it (at least {LIMIT['elbow']}): it looks pinched where the sleeve slides back", 'a fuller elbow in model.py: limbs.arm does it; look at out/look_body.jpg'))
    for j, lo in (('elbow', 'LowerArm'), ('knee', 'LowerLeg')):
        up = {'elbow': 'UpperArm', 'knee': 'UpperLeg'}[j]; M = own('left' + up, 'left' + lo, f'left{j.title()}Helper', 'leftForearmTwist', 'leftThighSoft'); d1, d2 = unit(J[j] - J['shoulder' if j == 'elbow' else 'hip']), unit(J['wrist' if j == 'elbow' else 'ankle'] - J[j]); bend(None, 0); V0 = verts()
        for deg in (90, 130):
            bend(j, deg); V = verts(); ax, out = unit(np.cross(*bend.d)), -np.array((0, -1. if j == 'elbow' else 1., 0)); mid = unit(d1 + d2); out = unit(out - mid * (out @ mid)); P = cut(V0, M, J[j], mid, R[j] * 2.4)
            if len(P) < 6: break
            s = fold(V, M, J[j], *bend.d, R[j], (float(((P - J[j]) @ out).max()), float(np.ptp(P @ ax))))
            if s and (s[0] < LIMIT['point'] or s[1] < LIMIT['hinge']): rows.append(('body', f'{j} at {deg} degrees', 100 * (1 - min(s)), f'the point of the {j} reaches {s[0]:.2f} as far from the bone as straight (at least {LIMIT["point"]}), and it is {s[1]:.2f} as wide (at least {LIMIT["hinge"]}): the fold is pinched', f'its weights: no paint across the {j}; three loops at the joint in model.py (CRAFT.md)'))
            print(f'BARE {j} {deg}: point {s[0]:.2f}, hinge {s[1]:.2f} of straight' if s else f'BARE {j} {deg}: not to be measured')
    print('BARE ' + ', '.join(f'{k} {v * 1000:.0f}' for k, v in T.items()) + ' (thousandths of her height)'); picture and draw(ws, bend, ', as the rig wears her'); bend(None, 0); return rows

if __name__ == '__main__':
    ws = os.path.abspath(sys.argv[sys.argv.index('--') + 1]); T = on_model(ws); json.dump(T, open(ws + '/out/bare.json', 'w'))
    print('BARE ' + (', '.join(f'{k} {v * 1000:.0f}' for k, v in T.items()) + ' (thousandths of her height; out/look_body.jpg)' if T else 'no body with marked joints'))
