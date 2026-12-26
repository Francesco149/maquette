"""Pose lab: many candidate poses in one picture, before any of them is keyed.   ./mq.sh lab [FILE]   (default lab.py)
The file holds TRY = {'name': {channel: value, ...}, ...}; optional BASE = ('walk', 12) starts every pose from that clip's frame 12,
VIEWS = {'q': [35, 8], 's': [90, 0]}, FOCUS = [x, y, z, width] (default the whole figure). Channels as in clips.py; the feet stand
where they stand at rest unless BASE is a clip. Writes out/look_lab.jpg: one column a pose, one row a view; and prints per pose how
far the arm solve had to move each arm (0: it is clear of body, head and hair as keyed) and the gap left between arms and body."""
import bpy, sys, os
from mathutils import Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import mq.clip as C
from mq import motion, shots, mantle, yield_
A = sys.argv[sys.argv.index('--') + 1:]; WS = os.path.abspath(A[0]); C.WS = WS; import json; from mq import sleeve; C.RIGI = json.load(open(WS + '/out/rig.json'))
C.deform(False); C.measure(); C.measure_feet(); C.build_colliders(); C.CH = C.chains(); C.measure_hang(); conf = C.load_clips(WS).get('ANIM', {})
env = {'BODY': C.BODY}; exec(open(os.path.join(WS, A[1] if len(A) > 1 else 'lab.py')).read(), env)
V = env.get('VIEWS', {'q': [35, 8], 's': [90, 0]}); F = env.get('FOCUS'); base = env.get('BASE'); pad = conf.get('arm_pad', .004)
for o in bpy.data.objects:
    if o.type == 'MESH' and o.get('face_mode') == 'swap': o.hide_render = True
shots.mode('tex'); sc = bpy.context.scene; sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.27, .31, .37)
faces = C.face_parts()
for i, (name, ch) in enumerate(env['TRY'].items()):
    C.CURVE.clear(); C.LOCKS.clear(); C.DROP.clear(); c = C.Clip('_lab', 2, loop=False); t = 0
    if base:
        b = C.CLIPS[base[0]]; c = C.Clip('_lab', b.frames, loop=b.loop, travel=b.travel); c.keys = dict(b.keys); c.drag = dict(b.drag); c.plants = b.plants; c.airs = b.airs; c.contacts = b.contacts; c.ik = b.ik; c.layers = list(b.layers); t = base[1]
        for k in ch: c.layers = [l for l in c.layers if k not in l.keys]
    else: c.stand()
    for k, v in ch.items(): c.keys[k] = {0.: (float(v), 'auto')}
    C.solve_hips(c); C.CYCLE[0] = 0
    for _ in range(3):                                                    # one pose: what it lacks, given at once
        C.NEED.clear(); info = C.pose_frame(c, t, contact_lock=C.contact_locks(c, t), pad=pad, ask=True); n_ = c.frames + (0 if c.loop else 1); C.CURVE.update({k: C.np.tile(C.np.array(list(v.values())[0], float) + (C.CURVE[k][0] if k in C.CURVE else 0.), (n_, 1)) for k, v in C.NEED.items()})
    info = C.pose_frame(c, t, contact_lock=C.contact_locks(c, t), pad=pad); motion.follow(C.arm); motion.hang(C.arm, .85); C.upd(); yield_.still(C.arm, C.RIGI, WS); sleeve.settle(C.arm, C.RIGI, bpy.data.objects); mantle.still(C.arm, C.RIGI); C.upd()
    gap = {sd: -C.arm_pen(sd, 0) * 1000 for sd in C.SIDES}
    print(f'LAB {name}: ' + ', '.join(f'{sd} moved {info["fix"][sd]:.0f} deg, gap {gap[sd]:.0f} mm' for sd in C.SIDES))
    C.deform(True)
    for o in faces: C.face(c, t, [o])
    r = C.wpos('hips')
    for vn, v in V.items(): shots.camera(v, 520, F or [r.x, r.y, .5, 1.15]); sc.render.filepath = f'{WS}/out/lab/{i:02d}_{name}_{vn}.png'; bpy.ops.render.render(write_still=True)
    C.deform(False)
