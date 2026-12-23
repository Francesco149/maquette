"""A finished clip of hers into the library, for anybody.   ./maquette keep LABEL CLIP [NAME]   (after tools/motion.sh wrote the clip without a body: limbs as directions, feet, trunk, fingers)
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/keep.py -- WORKSPACE CLIP FILE.clip.gz
Adds what directions alone lose on another body. touch: where a palm rests on trunk or head, as a place on that surface (height, angle round the bone, clearance in hands), so it lands on the same place of somebody else's; pair: how two hands
lie against each other; face: her expressions."""
import bpy, sys, os, json, gzip, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import mq.clip as C
from mq import library
A = sys.argv[sys.argv.index('--') + 1:]; WS, clip, path = os.path.abspath(A[0]), A[1], A[2]; C.WS = WS; C.RIGI = json.load(open(WS + '/out/rig.json')); sc = bpy.context.scene; arm = C.arm; faces = C.face_parts()
def use(name):
    for ad, suf in [(arm.animation_data, '')] + [(o.data.shape_keys.animation_data, '_' + o.name) for o in faces if o.data.shape_keys.animation_data]:
        for t in ad.nla_tracks: t.mute = True
        ad.action = bpy.data.actions.get(name + suf) if name else None
    if not name:
        for pb in C.P: pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0)
    bpy.context.view_layer.update()
use(None); C.measure(); C.build_colliders(); use(clip); J = json.load(gzip.open(path, 'rt')); n = J['frames']; f0 = int(round(bpy.data.actions[clip].frame_range[0])); X = {'L': [], 'R': []}; D = []; F = {}; hand = library.hand_of(C)
fall = lambda x, a, b: 1 - float(library.sm(np.float64(min(1., max(0., (x - a) / (b - a))))))        # 1 up to a, 0 from b
for i in range(n):
    sc.frame_set(f0 + i); bpy.context.view_layer.update(); m = {sd: library.palm(C, sd) for sd in 'LR'}
    for sd in 'LR':
        r = []
        for part in ('trunk', 'head'): q = library.place(C, m[sd], part); r += [np.nan] * 4 + [0.] if q is None else [q[0], q[1], q[2], q[3] / hand, fall(q[3] / hand, .4, 1.1)]
        X[sd].append(r)
    d = C.delta('chest').inverted() @ (m['R'] - m['L']) / hand; D.append([*d, fall(d.length, .75, 1.6), 0.])
    for o in faces:
        for kb in o.data.shape_keys.key_blocks[1:]: F.setdefault(kb.name, np.zeros(n))[i] = max(F[kb.name][i] if kb.name in F else 0., kb.value)
for sd in 'LR':
    T = np.array(X[sd], float)
    for a in (0, 5):                                                     # its place over that surface goes on where it touches nothing (with no weight); beyond what was measured of her: the nearest it had
        ok = np.flatnonzero(~np.isnan(T[:, a]))
        if len(ok): near = ok[np.abs(np.arange(n)[:, None] - ok[None]).argmin(1)]; m_ = np.isnan(T[:, a]); T[m_, a:a + 4] = T[near[m_], a:a + 4]; T[m_, a + 4] = 0.
        else: T[:, a:a + 5] = (0, 1, 0, 1, 0)
    J['tracks']['touch' + sd] = T.round(4).tolist()
J['tracks']['pair'] = np.array(D).round(4).tolist(); J['face'] = {k: v.round(3).tolist() for k, v in F.items() if v.max() - v.min() > .02 or v.max() > .05}; film = f'{WS}/out/film/{clip}.face.json'; J['face'] = json.load(open(film))['face'] if os.path.exists(film) else J['face']; cl = f'{WS}/out/film/{clip}.cloth.json'; J.update(json.load(open(cl)) if os.path.exists(cl) else {}); J['own'] = True; J['film'] = os.path.exists(f'{WS}/out/film/{clip}.fit.npz'); J['name'] = os.path.basename(path)[:-8]
with gzip.open(path, 'wt') as fh: json.dump(J, fh, separators=(',', ':'))
w = {sd: np.array(J['tracks']['touch' + sd]) for sd in 'LR'}; print(f"KEPT {J['name']}: {n} frames; touching trunk L {np.mean(w['L'][:, 4] > .5):.0%} R {np.mean(w['R'][:, 4] > .5):.0%}, head L {np.mean(w['L'][:, 9] > .5):.0%} R {np.mean(w['R'][:, 9] > .5):.0%}, hands together {np.mean(np.array(D)[:, 3] > .5):.0%}; face {', '.join(J['face'])}"); sys.stdout.flush(); os._exit(0)
