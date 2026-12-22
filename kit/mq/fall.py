"""The wide sleeves of a clip whose body is baked: laid apart from it, so that another take costs one sleeve and nothing else.
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/fall.py -- WORKSPACE CLIP PART:TAKE,...          the cloth falls (sleeve.py) -> out/anim/CLIP.takes/PART.TAKE.npz
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/fall.py -- WORKSPACE CLIP PART:TAKE,... --put    these takes into CLIP.blend (--lay --put: both)
clip.py left what a sleeve needs to know in out/anim/CLIP.run: every bone in every frame, the run-up included. Two sleeves know nothing of each other: they fall side by side, and so do two takes of one."""
import json, os, pickle, sys
import numpy as np
from types import SimpleNamespace
from mathutils import Matrix
pairs = lambda w: [(p, int(t)) for p, _, t in (x.rpartition(':') for x in w.split(',') if x)]
def run_of(ws, clip): return pickle.load(open(f'{ws}/out/anim/{clip}.run', 'rb'))
def sleeves(arm, ws):
    import bpy
    from mq import sleeve
    return sleeve.Sleeves(arm, json.load(open(ws + '/out/rig.json')), bpy.data.objects)

def lay(arm, ws, clip, what):
    from mq import sleeve
    S = sleeves(arm, ws); R = run_of(ws, clip); f = R['film']; take = f and SimpleNamespace(name=f['name'], mirror=f['mirror'], own=f['own'], when=lambda i: f['when'][int(i)]); D = f'{ws}/out/anim/{clip}.takes'; os.makedirs(D, exist_ok=True)
    g = sleeve.Guide.of(ws, take, S, R['fps']); T = dict(pairs(what)); O = S.run(R['Ms'], R['fps'], R['pre'], R['loop'], takes=T, guide=g, each=R['each'], only=T, trunk=None if len(T) == len(S.sl) else D + '/trunk')
    for part, t in T.items():
        b = sorted(int(b) for L in S.sl if L['part'] == part for b in L['ib']); p = f'{D}/{part}.{t}'
        np.savez(p + '.part.npz', b=b, G=np.array([[o[k] for k in b] for o in O]), deep=S.deep, led=g is not None); os.replace(p + '.part.npz', p + '.npz'); print(f'LAID {part} take {t}', flush=True)

def put(arm, ws, clip, what, lod=None):
    """The bones that carry the cloth, keyed in place of the stiff ones. lod: into the simple version instead (its bones, frame by frame: the same cloth on them). -> what there is to say about it"""
    import bpy
    if not what: return []
    S = sleeves(arm, ws); R = run_of(ws, clip); T = [np.load(f'{ws}/out/anim/{clip}.takes/{p}.{t}.npz') for p, t in pairs(what)]; P = arm.pose.bones; ad = arm.animation_data; keep = ad.action
    ad.action = bpy.data.actions[clip if lod is None else clip + '_lod']; was = {}
    for i, M in enumerate(R['Ms'][R['pre']:] if lod is None else lod):
        for n, m in S.local({int(b): g for D in T for b, g in zip(D['b'], D['G'][i])}, M).items():
            l, q, _ = Matrix(m.tolist()).decompose(); q = q if i == 0 or q.dot(was.get(n, q)) >= 0 else -q; was[n] = q; P[n].rotation_quaternion = q; P[n].location = l; P[n].keyframe_insert('rotation_quaternion', frame=i + 1); P[n].keyframe_insert('location', frame=i + 1)
    ad.action = keep; say = []
    d = max(float(D['deep']) for D in T); say.append(f"NOTE {clip}: sleeves {'led by the film' if all(D['led'] for D in T) else 'simulated alone' + (' (the film has no sleeve guide: ./mq.sh film again)' if R['film'] else '')}"); d > .03 and say.append(f'NOTE {clip}: a sleeve still sits {d * 1000:.0f} mm inside the robe or skirt: key that arm a little further out')
    return say

if __name__ == '__main__':
    import bpy
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); A = sys.argv[sys.argv.index('--') + 1:]; ws, clip = os.path.abspath(A[0]), A[1]; what = A[2] if len(A) > 2 and not A[2].startswith('--') else ''; arm = bpy.data.objects['rig']
    if '--put' not in A or '--lay' in A: lay(arm, ws, clip, what); sys.stdout.flush()
    if '--put' not in A: os._exit(0)
    print('\n'.join(put(arm, ws, clip, what))); bpy.context.preferences.filepaths.save_version = 0; bpy.ops.wm.save_as_mainfile(filepath=f'{ws}/out/anim/{clip}.blend', copy=True); print('PUT', what)
