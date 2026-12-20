"""Her first frame for a film (./mq.sh film-start [CLIP]): how she stands at the start of CLIP (default idle), flat as painted, on a plain ground, with a camera the kit remembers.
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/still.py -- WORKSPACE CLIP     ->  out/film/start.png, out/film/camera.json
  ... -- WORKSPACE CLIP NAME   ->  out/film/CLIP_FRAME.png: the clip at the film NAME's moments, through the same camera (./mq.sh film-beside)
An image-to-video model acts from this picture; mq/film.py reads the film back in her own measures, because camera, body and first pose are known."""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots
A = sys.argv[sys.argv.index('--') + 1:]; OUT = os.path.abspath(A[0]) + '/out/film'; clip = A[1]; os.makedirs(OUT, exist_ok=True); sc = bpy.context.scene; arm = bpy.data.objects['rig']; P = arm.pose.bones; W, H = 480, 832; AZ, EL, TALL, MID = 20, 5, 1.22, .5
for ad, suf in [(arm.animation_data, '')] + [(o.data.shape_keys.animation_data, '_' + o.name) for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and o.data.shape_keys.animation_data]:
    for t in ad.nla_tracks: t.mute = True
    ad.action = bpy.data.actions.get(clip + suf)
for o in bpy.data.objects:
    if o.type == 'MESH' and (o.get('face_mode') == 'swap' or o.name in ('mq_ground',)): o.hide_render = True
shots.mode('tex'); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.62, .68, .72); film = json.load(open(OUT + '/' + A[2] + '.json')) if len(A) > 2 else None; sc.frame_set(2); sc.frame_set(1); bpy.context.view_layer.update(); h = P['hips'].head.copy()
if film: h = Vector(json.load(open(OUT + '/camera.json'))['center'])
shots.camera([AZ, EL], H, [h.x, h.y, MID, TALL])
if film:
    d = 1 if film.get('full') else 2; sc.render.resolution_x, sc.render.resolution_y = W // d, H // d       # full: for a video of both
    for f in film['show']: sc.frame_set(min(f + 1, int(sc.frame_end))); sc.render.filepath = f'{OUT}/{clip}_{f:04d}.png'; bpy.ops.render.render(write_still=True)
    print('STILLS', len(film['show'])); sys.stdout.flush(); os._exit(0)
sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.filepath = OUT + '/start.png'; bpy.ops.render.render(write_still=True)
a, e = math.radians(AZ), math.radians(EL); d = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]); r = np.array([math.cos(a), math.sin(a), 0.]); u = np.cross(d, r); c = np.array([h.x, h.y, MID]); px = H / TALL
def at(q): q = np.array(q) - c; return [round(float(W / 2 + q @ r * px), 1), round(float(H / 2 - q @ u * px), 1)]
K = lambda b: list(P[b].head); J = dict(clip=clip, size=[W, H], px=px, right=r.tolist(), up=u.tolist(), toward=d.tolist(), center=c.tolist(), chest=K('chest'), hands={s: at((P[n + 'Hand'].head + P[n + 'MiddleProximal'].head) / 2) for s, n in (('L', 'left'), ('R', 'right'))}, hand3={s: [round(float(x), 4) for x in (P[n + 'Hand'].head + P[n + 'MiddleProximal'].head) / 2] for s, n in (('L', 'left'), ('R', 'right'))}, head=at((P['head'].head + P['head'].tail) / 2), headr=round(float((P['head'].tail - P['head'].head).length * px / 2), 1))
# what a small change of hers looks like, for film.py to know it again: her head and back turned a little, one at a time, and her faces
import mq.clip as C
EY = [P[b] for b in ('leftEye', 'rightEye') if b in P]; J['eyes'] = [at(b.head) for b in EY]
keys = [k for o in C.face_parts() for k in o.data.shape_keys.key_blocks[1:]]; base = {b.name: (b.rotation_quaternion.copy(), b.location.copy()) for b in P}; fb = [k.value for k in keys]; J['face0'] = {k.name: round(k.value, 3) for k in keys if k.value > .01}
for ad in [arm.animation_data] + [o.data.shape_keys.animation_data for o in C.face_parts()]:
    if ad: ad.action = None
TURN = dict(look=(('neck', .27), ('head', .73)), back=(('spine', .22), ('chest', .48), ('upperChest', .30))); PROBE = [(g, i, v) for g, vs in (('look', (12, 12, 16)), ('back', (14, 9, 14))) for i, v in enumerate(vs)] + [('face', n_, 1.) for n_ in ('blink', 'happy', 'aa', 'surprised')]; J['probes'] = []
for g, i, val in PROBE:
    for b in P: b.rotation_quaternion, b.location = base[b.name]
    for k, x in zip(keys, fb): k.value = x
    if g == 'face':
        hit = [k for k in keys if k.name == i]
        if not hit: continue
        for k in keys: k.value = 0.
        for k in hit: k.value = val
        nm = i
    else:
        nm = f'{g}_{i}'
        for b, w in TURN[g]: C.set_chain(b, *[val * w if j == i else 0. for j in (2, 1, 0)])        # (turn, side, bend)
    bpy.context.view_layer.update(); sc.render.filepath = f'{OUT}/probe_{nm}.png'; bpy.ops.render.render(write_still=True); J['probes'].append([nm, val])
json.dump(J, open(OUT + '/camera.json', 'w'), indent=1); print('STILL', OUT + '/start.png')
