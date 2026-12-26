"""The rig's test poses: renders, and how far each part's edges stretch or squash in each pose.
  blender -b --disable-autoexec out/rig.blend -P mq/poses.py -- WORKSPACE [pose,...] [--stats: numbers only] [--share I/N: every Nth pose] ['{"focus":[x,y,z,w],"views":{..},"mode":"clay","stiff":1}']
Writes out/rig/pose_<name>_<view>.png, out/rig/bones_*.png, and what was measured (rig_check.py puts the shares together); look_rig.jpg is put together by mq.sh."""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector, Matrix
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots, motion, sleeve, mantle, yield_, rig_check, bare
from mq.motion import mirror

WS = os.path.abspath(sys.argv[sys.argv.index('--') + 1]); OUT = WS + '/out/rig'; os.makedirs(OUT, exist_ok=True)
RIGI = json.load(open(WS + '/out/rig.json')); arm = bpy.data.objects['rig']; obs = [o for o in bpy.data.objects if o.type == 'MESH']

POSES = {
    'arms_down': (mirror({'leftUpperArm': [('y', 38)], 'leftLowerArm': [('x', -10)]}), (0, 0, 0)),
    'arms_up':   (mirror({'leftShoulder': [('y', -15)], 'leftUpperArm': [('y', -95)], 'leftLowerArm': [('y', -20)]}), (0, 0, 0)),
    'stride':    ({'leftUpperLeg': [('x', -35)], 'leftLowerLeg': [('x', 30)], 'rightUpperLeg': [('x', 25)], 'rightLowerLeg': [('x', 20)],
                   'leftUpperArm': [('y', 35), ('x', 30)], 'rightUpperArm': [('y', -35), ('x', -30)], 'leftLowerArm': [('x', -25)], 'rightLowerArm': [('x', -25)],
                   'spine': [('z', 6)], 'head': [('z', -6)]}, (0, 0, -.01)),
    'cheeks':    (mirror({'leftUpperArm': [('y', 55), ('z', -70)], 'leftLowerArm': [('x', -100), ('z', 20)], 'leftHand': [('x', 20)], 'head': [('y', 8)]}), (0, 0, 0)),
    'crouch':    (mirror({'leftUpperLeg': [('x', -70)], 'leftLowerLeg': [('x', 110)], 'leftFoot': [('x', -40)], 'spine': [('x', 20)], 'chest': [('x', 10)],
                          'leftUpperArm': [('y', 20), ('x', 40)], 'head': [('x', -20)]}), (0, 0, -.09)),
    'kick':      ({'leftUpperLeg': [('x', -85)], 'leftLowerLeg': [('x', 20)], 'rightUpperLeg': [('x', 10)], 'spine': [('x', -10)],
                   'leftUpperArm': [('y', -30)], 'rightUpperArm': [('y', 30)], 'head': [('z', 25), ('x', 10)]}, (0, 0, 0)),
    'fists':     (mirror({**{f'left{f}{s}': [('lx', -70)] for f in ('Index', 'Middle', 'Ring', 'Little') for s in ('Proximal', 'Intermediate', 'Distal')},
                          'leftThumbProximal': [('lx', -40)], 'leftThumbDistal': [('lx', -40)], 'leftUpperArm': [('y', 30)], 'leftLowerArm': [('x', -90)], 'head': [('x', 15)]}), (0, 0, 0)),
    'twist':     ({'spine': [('z', 20)], 'chest': [('z', 15)], 'neck': [('z', 15)], 'head': [('z', 25), ('y', -12)], 'hips': [('y', 6)],
                   'leftUpperArm': [('y', 60)], 'rightUpperArm': [('y', -10), ('x', -50)], 'rightLowerArm': [('x', -60)]}, (0, 0, 0)),
    'overhead':  ({'rightShoulder': [('y', 15)], 'rightUpperArm': [('y', 80), ('x', -20)], 'rightLowerArm': [('x', 80)], 'leftUpperArm': [('y', -50), ('z', -40)], 'leftLowerArm': [('x', -20)],
                   'spine': [('z', -15), ('x', -8)], 'chest': [('z', -12), ('x', -6)], 'head': [('z', 15), ('x', -10)], 'leftUpperLeg': [('x', -20)], 'leftLowerLeg': [('x', 15)], 'rightUpperLeg': [('x', 12)], 'rightLowerLeg': [('x', 15)]}, (0, 0, 0)),
    'lunge':     ({'rightUpperLeg': [('x', -85), ('y', 12)], 'rightLowerLeg': [('x', 85)], 'leftUpperLeg': [('x', 42), ('y', -8)], 'leftLowerLeg': [('x', 25)], 'leftFoot': [('x', 20)], 'spine': [('x', 18), ('z', 10)], 'chest': [('x', 8)],
                   'rightUpperArm': [('y', -20), ('z', 70)], 'rightLowerArm': [('x', -25)], 'leftUpperArm': [('y', -10), ('z', 45)], 'head': [('x', -20)]}, (0, 0, -.1)),
    'across':    (mirror({'leftUpperArm': [('y', 50), ('z', -80)], 'leftLowerArm': [('x', -45), ('z', -75)], 'spine': [('x', 5)]}), (0, 0, 0)),
}
PITS = ('arms_up', 'across', 'overhead')
VIEWS = {'front': [0, 0], 'q': [40, 10], 'side': [90, 0]}

def edges(o):
    return np.array([e.vertices for e in o.data.edges])

REST = {o.name: (edges(o), np.array([v.co for v in o.data.vertices])) for o in obs}

def strain():
    dg = bpy.context.evaluated_depsgraph_get(); out = {}
    for o in obs:
        if o.hide_render: continue
        E, V0 = REST[o.name]
        if not len(E): continue
        me = o.evaluated_get(dg).to_mesh(); V = np.array([v.co for v in me.vertices]); o.evaluated_get(dg).to_mesh_clear()
        if len(V) != len(V0): continue
        l0 = np.linalg.norm(V0[E[:, 0]] - V0[E[:, 1]], axis=1); l1 = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1); ok = l0 > 1e-4
        if ok.sum() < 10: continue
        r = l1[ok] / l0[ok]; out[o.name] = (round(float(np.percentile(r, 99.5)), 2), round(float(np.percentile(r, .5)), 2))
    return out

def bones_view():
    """The skeleton over the see-through clay model."""
    sc = bpy.context.scene; made = []
    for b in arm.data.bones:
        h, t = arm.matrix_world @ b.head_local, arm.matrix_world @ b.tail_local; d = t - h; L = d.length
        if L < 1e-5: continue
        me = bpy.data.meshes.new('bv'); r = max(L * .12, .0012)
        V = [(0, 0, 0), (r, r, L * .2), (-r, r, L * .2), (-r, -r, L * .2), (r, -r, L * .2), (0, 0, L)]; F = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1), (5, 2, 1), (5, 3, 2), (5, 4, 3), (5, 1, 4)]
        me.from_pydata(V, [], F); o = bpy.data.objects.new('bv', me); sc.collection.objects.link(o)
        o.matrix_world = Matrix.Translation(h) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        n = b.name; o.color = (.9, .1, .1, 1) if n.startswith(('skirt', 'hair', 'sleeve', 'tail_')) else (.1, .3, .95, 1) if any(f in n for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Little')) else (.05, .6, .1, 1)
        made.append(o)
    shots.mode('id'); sh = sc.display.shading; sh.show_xray = True; sh.xray_alpha = .25
    for o in obs: o.color = (.85, .85, .85, 1)
    for n, v in {'front': [0, 0], 'side': [90, 0]}.items():
        shots.camera(v, 900); sc.render.filepath = f'{OUT}/bones_{n}.png'; bpy.ops.render.render(write_still=True)
    for hs, x in (('L', 1), ('R', -1)):
        hb = arm.data.bones[('left' if x > 0 else 'right') + 'Hand'].head_local
        shots.camera([90 * x, 60], 700, [hb.x + .03 * x, hb.y, hb.z - .01, .11]); sc.render.filepath = f'{OUT}/bones_hand{hs}.png'; bpy.ops.render.render(write_still=True)
    sh.show_xray = False
    for o in made: bpy.data.objects.remove(o)

A = sys.argv[sys.argv.index('--') + 1:]; STATS = '--stats' in A; SHARE = [int(x) for x in A.pop(A.index('--share') + 1).split('/')] if '--share' in A else [0, 1]; A = [a for a in A if a != '--share']; A = [a for a in A if a != '--stats']; want = A[1].split(',') if len(A) > 1 and A[1] else list(POSES)
Z = json.loads(A[2]) if len(A) > 2 else None                          # a close-up: {"focus": [x, y, z, width], "views": {...}, "res": 700}
if Z: VIEWS = Z.get('views', VIEWS)
elif not STATS and not SHARE[0]: bones_view()
rep = {}; CK = rig_check.Check(arm, RIGI, obs, WS) if not Z and want == list(POSES) else None; want = want[SHARE[0]::SHARE[1]]; SHARE[0] and CK and CK.rows.clear()      # what is so at rest is said once
for n in want:
    P, root = POSES[n]; motion.pose(arm, P, root); Z and Z.get('stiff') or (yield_.still(arm, RIGI, WS), sleeve.settle(arm, RIGI, bpy.data.objects), mantle.still(arm, RIGI)); bpy.context.view_layer.update(); rep[n] = strain()
    if CK: CK.look(n, rep[n])
    if not STATS: shots.run(None, f'{OUT}/{"zoom" if Z else "pose"}_{n}', dict(mode=Z.get('mode', 'tex') if Z else 'tex', res=Z.get('res', 700) if Z else 520, views=VIEWS, focus=Z and Z.get('focus')))
    if n in PITS and not STATS and not Z:                                 # both armholes close to, from in front and from the side: seam, lining and skin tear here first
        shots.ink(); q = {f'{OUT}/pit_{n}_{s}{v}.png': ([a * g, 8], [*(arm.matrix_world @ arm.pose.bones[sd + 'UpperArm'].head.lerp(arm.pose.bones[sd + 'UpperArm'].tail, .25)), 2.7 * abs(arm.data.bones['leftUpperArm'].head_local.x)]) for sd, s, g in (('left', 'L', 1), ('right', 'R', -1)) if sd + 'UpperArm' in arm.pose.bones for v, a in (('front', 20), ('side', 75))}; shots.many(q, 460); shots.ink(False)
JOINTS = {'elbow 130': ({'leftLowerArm': [('x', -130)]}, 'leftLowerArm'), 'knee 110': ({'leftUpperLeg': [('x', -70)], 'leftLowerLeg': [('x', 110)]}, 'leftLowerLeg'),
          'arm raised': ({'leftUpperArm': [('y', -95)]}, 'leftUpperArm'), 'wrist twist 90': ({'leftHand': [('ly', 90)]}, 'leftHand')}
def joint_volume():
    """How much the skin round a joint keeps its size when it bends (1.0 = all of it) and how hard its worst edges squash."""
    skin = [o for o in obs if o.name in ('body', 'hand.L')]; motion.reset(arm); bpy.context.view_layer.update()
    R0 = {o.name: posed_v(o) for o in skin}; out = {}
    for name, (pose, b) in JOINTS.items():
        jh = arm.data.bones[b].head_local; L = arm.data.bones[b].length; motion.pose(arm, pose); worst = (9, 9)
        for o in skin:
            V0 = R0[o.name]; m = np.linalg.norm(V0 - np.array(jh), axis=1) < L * .35
            if m.sum() < 6: continue
            V = posed_v(o); s0 = np.linalg.norm(V0[m] - V0[m].mean(0), axis=1).mean(); s1 = np.linalg.norm(V[m] - V[m].mean(0), axis=1).mean()
            E = REST[o.name][0]; E = E[m[E[:, 0]] & m[E[:, 1]]]; r = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) / np.maximum(np.linalg.norm(V0[E[:, 0]] - V0[E[:, 1]], axis=1), 1e-6)
            worst = min(worst, (round(float(s1 / s0), 2), round(float(np.percentile(r, 2)), 2)))
        out[name] = worst; print(f'JOINT {name:15s} keeps {worst[0]}x of its size, worst squash {worst[1]}')
    return out

def posed_v(o):
    dg = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg); me = e.to_mesh(); V = np.array([v.co for v in me.vertices]); e.to_mesh_clear(); return V

jv = joint_volume() if not Z and not SHARE[0] else {}
if CK and not SHARE[0]: [CK.add('limb', *r) for r in bare.on_rig(WS, arm, RIGI, not STATS)]
json.dump(dict(poses=rep, joints=jv, **(dict(rows=CK.rows) if CK else {})), open(f'{OUT}/share{SHARE[0]}.json', 'w')); sys.stdout.flush(); os._exit(0)
