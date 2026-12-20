"""A solved film (filmfit.py) onto her bones, as a clip the kit can play.
  blender -b --disable-autoexec out/rig.blend -P mq/filmclip.py -- WORKSPACE FIT.npz NAME     -> out/film/NAME.blend, one action NAME at 30 frames a second
Her trunk, head, arms and hands as solved, her legs bent so that hips and feet both are where the film has them. tools/motion.sh then reads it as any other reference, mq/keep.py adds what her hands touch."""
import bpy, sys, os, math
import numpy as np
from mathutils import Matrix, Quaternion, Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
A = sys.argv[sys.argv.index('--') + 1:]; WS = os.path.abspath(A[0]); F = np.load(A[1]); name = A[2]; arm = bpy.data.objects['rig']; P, B = arm.pose.bones, arm.data.bones; sc = bpy.context.scene
from mq.motion import reset, set_world
bones = [str(b) for b in F['bones']]; ix = {b: i for i, b in enumerate(bones)}; G = F['G']; R0 = F['rest']; T = len(G); fps = float(F['fps']); n = round((T - 1) / fps * 30) + 1
ad = arm.animation_data_create()
for t in list(ad.nla_tracks): t.mute = True
for a in list(bpy.data.actions): bpy.data.actions.remove(a)
act = bpy.data.actions.new(name); ad.action = act; sc.render.fps = 30; sc.frame_start, sc.frame_end = 0, n - 1
Q = {b: [Matrix(G[t, i, :3, :3].tolist()).to_quaternion() @ Matrix(R0[i, :3, :3].tolist()).to_quaternion().inverted() for t in range(T)] for b, i in ix.items()}      # turns from the rest pose, in the room
for q in Q.values():
    for a, b in zip(q, q[1:]):
        if a.dot(b) < 0: b.negate()
at = lambda b, x: Q[b][int(x)].slerp(Q[b][min(int(x) + 1, T - 1)], x - int(x)); pt = lambda b, x: Vector((G[int(x), ix[b], :3, 3] * (1 - x + int(x)) + G[min(int(x) + 1, T - 1), ix[b], :3, 3] * (x - int(x))).tolist())
upd = lambda: bpy.context.view_layer.update(); UP = [b for b in bones if 'Leg' not in b and 'Toes' not in b and 'Foot' not in b]
leg = {s: ((B[s + 'LowerLeg'].head_local - B[s + 'UpperLeg'].head_local).length, (B[s + 'Foot'].head_local - B[s + 'LowerLeg'].head_local).length) for s in ('left', 'right')}; short = 0.
def aim(b, d0, d1, h):
    """A leg bone along d1, its knee axis on h."""
    f = lambda d, k: (lambda d, k: Matrix((d, k, d.cross(k))).transposed())(d.normalized(), (k - d.normalized() * k.dot(d.normalized())).normalized()); return (f(d1, h) @ f(d0, Vector((1, 0, 0))).transposed()).to_quaternion()
for i in range(n):
    x = min(T - 1., i / 30 * fps); reset(arm); P['hips'].location = B['hips'].matrix_local.to_3x3().inverted() @ (pt('hips', x) - B['hips'].head_local); upd()
    for b in UP: set_world(arm, b, at(b, x)); upd()
    for s in ('left', 'right'):
        H, A_ = P[s + 'UpperLeg'].head.copy(), pt(s + 'Foot', x); v = A_ - H; L1, L2 = leg[s]; D = v.length; far = (L1 + L2) * .9995; short = max(short, D - far); D = min(D, far); u = v.normalized(); hp = at('hips', x); k = hp @ Vector((1, 0, 0)); k = (k - u * k.dot(u)).normalized(); fw = k.cross(u) * -1; fw = fw if fw.dot(hp @ Vector((0, -1, 0))) > 0 else -fw
        c = max(-1., min(1., (L1 * L1 + D * D - L2 * L2) / (2 * L1 * D))); K = H + u * (L1 * c) + fw * (L1 * math.sqrt(max(0., 1 - c * c))); E = H + u * D
        for b, p, q in ((s + 'UpperLeg', H, K), (s + 'LowerLeg', K, E)): set_world(arm, b, aim(b, B[b].tail_local - B[b].head_local, q - p, k)); upd()
        set_world(arm, s + 'Foot', at(s + 'Foot', x)); upd()
    for b in UP + [s + q for s in ('left', 'right') for q in ('UpperLeg', 'LowerLeg', 'Foot')]: P[b].keyframe_insert('rotation_quaternion', frame=i)
    P['hips'].keyframe_insert('location', frame=i)
err = []
for i in range(0, n, 10):
    sc.frame_set(i); upd(); x = min(T - 1., i / 30 * fps); err.append(max((P[b].head - pt(b, x)).length for b in ('leftHand', 'rightHand', 'head', 'leftFoot', 'rightFoot')))
out = f'{WS}/out/film/{name}.blend'; bpy.ops.wm.save_as_mainfile(filepath=out, copy=True); print(f'FILMCLIP {name}: {n} frames at 30; hands, head and feet within {max(err) * 1000:.1f} thousandths of the film; legs too short by {max(0, short) * 1000:.0f}'); sys.stdout.flush(); os._exit(0)
