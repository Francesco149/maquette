"""Her face as a map: for every place on its front (x, z at rest) how far forward the skin is, and what each expression key does to lids, brows and mouth.
  blender -b --disable-autoexec out/rig.blend -P mq/facemap.py -- WORKSPACE     -> out/film/face.npz
With it a film of her face is unrolled onto her own (mq/faceread.py): always from dead ahead, however the head turns."""
import bpy, sys, os
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
A = sys.argv[sys.argv.index('--') + 1:]; WS = os.path.abspath(A[0]); arm = bpy.data.objects['rig']; os.makedirs(WS + '/out/film', exist_ok=True)
for b in arm.pose.bones: b.rotation_quaternion = (1, 0, 0, 0); b.location = (0, 0, 0); b.scale = (1, 1, 1)
if arm.animation_data: arm.animation_data.action = None
obs = [o for o in bpy.data.objects if o.type == 'MESH' and o.get('face_mode') != 'swap' and o.data.shape_keys]; D = {}; names = []
for o in obs:
    K = o.data.shape_keys.key_blocks; b = np.empty(len(o.data.vertices) * 3); K[0].data.foreach_get('co', b); b = b.reshape(-1, 3); names.append(o.name); D[o.name + '|v'] = b; D[o.name + '|f'] = np.array([i for p in o.data.polygons for i in (list(p.vertices) + [-1, -1, -1, -1])[:4]], int).reshape(-1, 4)
    for k in K[1:]:
        if k.name == 'fit': continue
        c = np.empty_like(b.ravel()); k.data.foreach_get('co', c); d = c.reshape(-1, 3) - b
        if np.abs(d).max() > 1e-6: D[f'{o.name}|{k.name}'] = d
face = max(obs, key=lambda o: len(o.data.vertices)); face = next((o for o in obs if o.name == 'face'), face); skin = [face] + [o for o in obs if o.name == 'mouth_lips']; V, F_ = [], []
for o in skin: F_ += [tuple(i + len(V) for i in p.vertices) for p in o.data.polygons]; V += [Vector(v) for v in D[o.name + '|v']]      # with her lips: the face alone is cut open there, a ray met the back of her head, and a film's mouth came out torn in two
T = BVHTree.FromPolygons(V, F_); h, t = arm.data.bones['head'].head_local, arm.data.bones['head'].tail_local; R = (t - h).length / 2; c = (h + t) / 2
xs = np.linspace(-1.15 * R, 1.15 * R, 47); zs = np.linspace(c.z - 1.35 * R, c.z + .6 * R, 41); Y = np.full((len(zs), len(xs)), np.nan)
for i, z in enumerate(zs):
    for j, x in enumerate(xs):
        q = T.ray_cast(Vector((x, -2, z)), Vector((0, 1, 0)))
        if q[0] is not None: Y[i, j] = q[0].y
Y[Y > c.y] = np.nan
for _ in range(60):                                                        # beyond the cheek: as far back as the nearest skin
    m = np.isnan(Y)
    if not m.any(): break
    for ax in (0, 1):
        for s in (1, -1):
            q = np.roll(Y, s, ax); k = np.isnan(Y) & ~np.isnan(q)
            if ax == 0: k[0 if s == 1 else -1] = False
            else: k[:, 0 if s == 1 else -1] = False
            Y[k] = q[k]
np.savez_compressed(WS + '/out/film/face.npz', names=np.array(names), face=face.name, xs=xs, zs=zs, y=Y, R=R, c=np.array(c), head=np.array(arm.data.bones['head'].matrix_local), **D); print('FACEMAP', face.name, len(names), 'parts', [n for n in names][:40]); sys.stdout.flush(); os._exit(0)
