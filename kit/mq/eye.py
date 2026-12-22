"""One moment of a clip, close to, from six sides, and the facts about it (./mq.sh eye CLIP FRAME what): what a whole-body sheet never shows.
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/eye.py -- WORKSPACE CLIP FRAME|all WHAT [WIDE]      -> out/eye/*.png
WHAT: handL, handR, hands, face, or any bone. Printed: which way the palm faces, how the fingers are held, what each fingertip and the palm touch or how far they are from the nearest thing, and by how much to move the hand to touch it.
With `all`: what each hand touches, frame by frame, over the whole clip."""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots
A = sys.argv[sys.argv.index('--') + 1:]; OUT = A.pop(A.index('--out') + 1) if '--out' in A else None; A = [a for a in A if a != '--out']; WS, clip, fr, what = os.path.abspath(A[0]), A[1], A[2], A[3] if len(A) > 3 else 'hands'; sc = bpy.context.scene; arm = bpy.data.objects['rig']; P = arm.pose.bones; OUT = OUT or WS + '/out/eye'; os.makedirs(OUT, exist_ok=True)
for ad, suf in [(arm.animation_data, '')] + [(o.data.shape_keys.animation_data, '_' + o.name) for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and o.data.shape_keys.animation_data]:
    for t in ad.nla_tracks: t.mute = True
    ad.action = bpy.data.actions.get(clip + suf)
END = int(bpy.data.actions[clip].frame_range[1]) if clip in bpy.data.actions else int(sc.frame_end); obs = [o for o in bpy.data.objects if o.type == 'MESH' and o.get('face_mode') != 'swap' and o.name != 'mq_ground']
def group(n):
    for k, g in (('hair', 'her hair'), ('ear', 'her ear'), ('face', 'her face'), ('mouth', 'her face'), ('hand.', 'the other hand'), ('sleeve', 'a sleeve'), ('body', 'her skin'), ('hakama', 'her skirt'), ('skirt', 'her skirt'), ('obi', 'her sash'), ('bow', 'her sash'), ('belt', 'her belt')):
        if n.startswith(k): return g
    return n.split('.')[0]
def go(f): sc.frame_set(min(max(1, f + 1), END)); bpy.context.view_layer.update()
SIDE = {'L': 'left', 'R': 'right'}; FI = ('Thumb', 'Index', 'Middle', 'Ring', 'Little'); H = lambda n: arm.matrix_world @ P[n].head; T = lambda n: arm.matrix_world @ P[n].tail
rad = {}
def tips(s): return [(f, T(SIDE[s] + f + 'Distal')) for f in FI if SIDE[s] + f + 'Distal' in P] + [('palm', (H(SIDE[s] + 'Hand') + H(SIDE[s] + 'MiddleProximal')) / 2)]
def trees(s):
    dg = bpy.context.evaluated_depsgraph_get(); R = []; c = (H(SIDE[s] + 'Hand') + T(SIDE[s] + 'Hand')) / 2; own = 1 if s == 'L' else -1
    for o in obs:
        bb = [o.matrix_world @ Vector(b) for b in o.bound_box]; sx = sum(v.co.x for v in o.data.vertices[:40])
        if o.name.startswith(('hand', 'sleeve', 'tabi', 'zori')) and (('.L' in o.name) == (s == 'L')): continue      # not her own hand and sleeve
        if o.name == 'body': continue
        ev = o.evaluated_get(dg); me = ev.data; V = [ev.matrix_world @ v.co for v in me.vertices]; N = np.array(V); lo, hi = N.min(0), N.max(0)
        if any(c[i] < lo[i] - .09 or c[i] > hi[i] + .09 for i in range(3)): continue
        R.append((o.name, BVHTree.FromPolygons(V, [tuple(p.vertices) for p in me.polygons])))
    return R
def free(p, B):
    """Nothing between this point and the open air on at least one side: then it is not in anything, whatever the nearest surface's back says (thin cloth, bows)."""
    return any(all(t.ray_cast(p + Vector(d) * .001, Vector(d), .5)[0] is None for _, t in B) for d in ((0, -1, 0), (.6, -.8, 0), (-.6, -.8, 0), (1, 0, 0), (-1, 0, 0), (0, -.6, -.8), (0, -.6, .8)))
def near(s, B):
    """For every fingertip and the palm: the nearest part, how far its skin is from it (below 0: in it), and the way there."""
    out = []
    for n, p in tips(s):
        best = None
        for name, t in B:
            q = t.find_nearest(p, .12)
            if q[0] is not None and (best is None or q[3] < best[2]): best = (n, group(name), q[3], q[0] - p, q[1])
        if best:
            skin = .0045 if n != 'palm' else .012; inside = best[3].dot(best[4]) > 0 and best[2] < .03 and not free(p, B); d = -best[2] - skin if inside else best[2] - skin; out.append((best[0], best[1], d, best[3]))
    return out
if fr == 'all':
    n = END - 1
    for s in 'LR':
        seq = []
        for f in range(0, n + 1, 3):
            go(f); N = near(s, trees(s)); hit = sorted({g for _, g, d, _ in N if d < .004}); close = min(N, key=lambda r: r[2], default=None); seq.append((f, ', '.join(hit) if hit else f'nothing (nearest {close[1]}, {close[2] * 1000:.0f})' if close and close[2] < .05 else 'nothing near'))
        runs = []
        for f, x in seq:
            k = x.split(' (')[0]
            if runs and runs[-1][2].split(' (')[0] == k: runs[-1][1] = f
            else: runs.append([f, f, x])
        print(f'EYE {clip}: the {SIDE[s]} hand touches: ' + '; '.join(f'{a}-{b}: {x}' for a, b, x in runs if b - a >= 3 or len(runs) < 6))
    sys.stdout.flush(); os._exit(0)
f = int(fr); go(f); W = {'handL': ['handL'], 'handR': ['handR'], 'hands': ['handL', 'handR']}.get(what, [what]); wide = float(A[4]) if len(A) > 4 else .13 if 'hand' in what else .3 if what == 'face' and bpy.data.objects['rig'].data.bones['head'].length > .25 else .17 if what == 'face' else .3
for o in bpy.data.objects:
    if o.type == 'MESH' and o not in obs: o.hide_render = True
shots.mode('tex'); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.62, .68, .72)
toward = lambda v: ', '.join(n for n, d in (('forward (to the viewer)', -v.y), ('back', v.y), ('up', v.z), ('down', -v.z), ('to her left', v.x), ('to her right', -v.x)) if d > .42) or 'between'
for w in W:
    if w in ('handL', 'handR'):
        s = w[-1]; nm = SIDE[s]; c = (H(nm + 'Hand') + T(nm + 'Hand') * 2) / 3; m = (H(nm + 'MiddleProximal') - H(nm + 'Hand')).normalized(); a = H(nm + 'IndexProximal') - H(nm + 'LittleProximal'); pal = m.cross(a).normalized() * (1 if s == 'L' else -1); th = T(nm + 'ThumbDistal') - H(nm + 'Hand'); g = 1 if s == 'L' else -1
        curl = []
        for x in FI: j = [nm + x + q for q in (('Proximal', 'Intermediate', 'Distal') if x != 'Thumb' else ('Metacarpal', 'Proximal', 'Distal'))]; d = [(T(b) - H(b)).normalized() for b in j]; curl.append(f'{x.lower()} {math.degrees(m.angle(d[0])) + math.degrees(d[0].angle(d[1])) + math.degrees(d[1].angle(d[2])):.0f}')
        print(f'EYE {clip} frame {f}, {nm} hand: fingers point {toward(m)}; the palm faces {toward(pal)}; bent in all (deg; straight 10-30, relaxed 60-110, fist 220+): ' + ', '.join(curl))
        N = near(s, trees(s))
        print('   ' + '; '.join(f'{n} ' + (f'touches {x}' if -.004 < d < .004 else f'{-d * 1000:.0f} deep in {x}' if d <= -.004 else f'{d * 1000:.0f} from {x}') for n, x, d, _ in N) + '   (thousandths of her height)')
        tip = [r for r in N if r[0] in ('Index', 'Middle', 'Ring')]
        if tip and min(r[2] for r in tip) > .004: r = min(tip, key=lambda r: r[2]); v = r[3] * (1 - .0045 / max(r[3].length, 1e-6)); ch = arm.matrix_world.to_3x3() @ (P['chest'].matrix.to_3x3() @ P['chest'].bone.matrix_local.to_3x3().inverted()); q = ch.inverted() @ v; print(f"   to touch {r[1]}: moves.turn(c, {f - 4}, {f + 4}, '{s}', x={q.x * g:.3f}, y={q.y:.3f}, z={q.z:.3f})   # on top of what the arm does")
        V = [('front', Vector((0, -1, .1))), ('threequarter', Vector((.6 * g, -1, .15))), ('side', Vector((g, 0, .1))), ('behind', Vector((.5 * g, 1, .2))), ('palm', pal), ('back of it', -pal)]
    else:
        b = 'head' if w == 'face' else w; c = arm.matrix_world @ P[b].head.lerp(P[b].tail, .3 if b == 'head' else .5); V = [(n, Vector((math.sin(math.radians(a)), -math.cos(math.radians(a)), e))) for n, a, e in (('front', 0, .05), ('threequarter', 35, .1), ('other side', -35, .1), ('side', 90, .05), ('from below', 10, -.5), ('from above', 10, .8))]
        if w == 'face': print(f'EYE {clip} frame {f}, face: ' + (', '.join(f'{k} {v:.2f}' for k, v in sorted({kb.name: round(kb.value, 2) for o in obs if o.data.shape_keys for kb in o.data.shape_keys.key_blocks[1:] if kb.value > .04 and kb.name != 'fit'}.items())) or 'at rest'))
    for i, (n, d) in enumerate(V):
        d = d.normalized(); az, el = math.degrees(math.atan2(d.x, -d.y)), math.degrees(math.asin(max(-1, min(1, d.z)))); shots.camera([az, el], 420, [*c, wide]); sc.render.resolution_x = sc.render.resolution_y = 420; cam = bpy.data.objects['mqcam']; cam.data.clip_start = 5 - .085 if n in ('palm', 'back of it') else .1; sc.render.filepath = f"{OUT}/{W.index(w)}{i}_{w} {f} {n}.png"; bpy.ops.render.render(write_still=True)
sys.stdout.flush(); os._exit(0)
