"""Checks and pictures for one baked clip (./mq.sh anim runs it after clip.py, one process a clip, side by side).
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/anim_check.py -- WORKSPACE CLIP [--fast | --draw I/N | --trail]   (mq.sh runs the check, the drawing in shares and the trail side by side)
Writes out/anim/CLIP.md (each fault with frames and place; mq.sh joins them into out/anim_report.md) and CLIP.gates.json, and:
  out/look_anim_<clip>.jpg   12 frames, 3/4, front and side
  out/look_trail_<clip>.jpg  onion skin and the paths of head, hands, hips and toes: spacing and arcs
  out/look_worst_<clip>.jpg  close-ups of the worst frames, red dots where something is wrong
  out/anim/<clip>/           every frame, 3/4, front and side, for the video (mq.sh makes out/anim/<clip>.mp4)
The checks:
  seen      the legs a skirt hides at rest (2.5 cm in from its edges) must not come into sight: rays from it to eight cameras
            round her in every frame, so a crossing nobody can see is no fault and one seen only from dead ahead is
  covered   the same judged on the surface (vertices and face points out through the garment over them): says where
  sleeve    arm skin with a sleeve over it at rest keeps it over it, where a camera can see (a lining faces the arm, so `covered` cannot tell)
  through   cloth does not pass through other cloth: no more of a sleeve sits inside the robe, sash or skirt than at rest (an early rig had half a bag in
            the hakama with every other check green), nor does the hanging hair
  hang      the bag of a wide sleeve hangs: its corner stays below the arm, not out sideways or up, for more than a few frames
  inside    arm and hand vertices must not go deeper into the torso or head than at rest (the hulls clip.py measures)
  feet      a planted foot does not slide (> 1.5 mm a frame), sink or float; no foot below the ground
  floor     no cloth goes into the ground (6 mm): a hem in a crouch spreads or bunches
  pops      no bone turns much faster in one frame than its usual pace (14 deg; a leg 26 while its foot is off the ground), no sleeve's corner jerks; a loop's last
            frame meets its first
  stretch   edges stretch at most 2.6x (worst 0.5%) in any frame; a hanging sleeve 3.1x (its bag gathers and opens at the elbow); a skirt 3.2x (its columns part over the legs;
            4.2x where it spreads on the floor)
Notes (not gates, for judging life): head lag behind the hips, how much the body moves, still stretches."""
import bpy, bmesh, sys, os, json, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots
import mq.clip as C

A = sys.argv[sys.argv.index('--') + 1:]; WS = os.path.abspath(A[0]); DRAW = [int(x) for x in A[A.index('--draw') + 1].split('/')] if '--draw' in A else None
if DRAW: A.remove(A[A.index('--draw') + 1])
WANT = [a for a in A[1:] if a and not a.startswith('--')]; WANT = WANT[0].split(',') if WANT else None
OUT = WS + '/out'; C.WS = WS; arm = C.arm; P = C.P; sc = bpy.context.scene
info = json.load(open(OUT + '/rig.json')); cls = info['classes']; AJ = {}
for n_ in WANT: AJ.update(json.load(open(f'{OUT}/anim/{n_}.json')))
meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.get('face_mode') != 'swap']
GARMENT = [o for o in meshes if cls.get(o.name) in ('cloth', 'skirt', 'sleeve', 'band')]
CHECKED = [o for o in meshes if cls.get(o.name) in ('skin', 'cloth', 'skirt', 'band') and not o.name.startswith('hand') and not (cls.get(o.name) in ('cloth', 'band') and max(o.dimensions) < .1)]   # small ornaments move rigidly
def covers(o): return [g for g in GARMENT if g.name != o.name and (cls.get(g.name) != 'sleeve' or cls.get(o.name) == 'skin')]   # a sleeve covers only the arm
C.measure(); C.build_colliders()

def use(name):
    """Play one clip (None: the rest pose): its action on the rig and on every face."""
    ad = arm.animation_data
    for tr in ad.nla_tracks: tr.mute = True
    ad.action = bpy.data.actions.get(name) if name else None
    for o in meshes:
        kd = o.data.shape_keys
        if kd and kd.animation_data:
            for tr in kd.animation_data.nla_tracks: tr.mute = True
            kd.animation_data.action = bpy.data.actions.get(f'{name}_{o.name}') if name else None
    if not name:
        for pb in P: pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0)

POSED = {}; FACESOF = {}
def posed(o):
    """Where a part's vertices are now, their normals and its faces; worked out once a frame."""
    k = (arm.animation_data.action.name if arm.animation_data and arm.animation_data.action else None, sc.frame_current)
    if POSED.get('k') != k: POSED.clear(); POSED['k'] = k
    if o.name not in POSED:
        dg = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg); me = e.to_mesh(); n = len(me.vertices); V = np.empty(n * 3, np.float32); N = np.empty(n * 3, np.float32)
        me.vertices.foreach_get('co', V); me.vertex_normals.foreach_get('vector', N)
        if o.name not in FACESOF: FACESOF[o.name] = [tuple(p.vertices) for p in me.polygons]
        e.to_mesh_clear(); M = np.array(o.matrix_world); POSED[o.name] = (V.reshape(-1, 3).astype(float) @ M[:3, :3].T + M[:3, 3], N.reshape(-1, 3), FACESOF[o.name])
    return POSED[o.name]

RIMS = {}; RIMKD = {}
def rims(g):
    if g.name not in RIMS:
        bm = bmesh.new(); bm.from_mesh(g.data); RIMS[g.name] = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.is_boundary]; bm.free()
    return RIMS[g.name]

def rim_tree(g, V):
    """Points along a garment's open edges (hems, cuffs, a band's borders) where it is now."""
    from scipy.spatial import cKDTree
    E = rims(g); RIMKD[g.name] = cKDTree(np.vstack([V[a] * (1 - t) + V[b] * t for a, b in E for t in (0, .25, .5, .75)])) if E else None

def near_rim(g, co, r=.004):
    """Within r of an open edge inside and outside are not well defined: such points are not judged."""
    kd = RIMKD.get(g.name); return kd is not None and kd.query(np.array(co))[0] < r

def near_rims(g, C_, r=.004):
    kd = RIMKD.get(g.name); return np.zeros(len(C_), bool) if kd is None or not len(C_) else kd.query(np.asarray(C_), distance_upper_bound=r)[0] < r

TREES = {}
def tree(o):
    k = (arm.animation_data.action.name if arm.animation_data and arm.animation_data.action else None, sc.frame_current)
    if TREES.get('k') != k: TREES.clear(); TREES['k'] = k
    if o.name not in TREES: TREES[o.name] = make_tree(o)
    return TREES[o.name]

def make_tree(o):
    V, N, F = posed(o)
    if o in GARMENT: rim_tree(o, V)                                        # the open edges where this garment is now
    return BVHTree.FromPolygons([tuple(v) for v in V], F)

def coverage():
    """At rest: the vertices of skin and cloth that lie just inside a garment (signed distance to its nearest surface,
    away from its hems), and which garment that is."""
    use(None); sc.frame_set(1); bpy.context.view_layer.update(); cov = {}; T = {g.name: tree(g) for g in GARMENT}
    for o in CHECKED:
        V, _, _ = posed(o); rows = []
        for i, v in enumerate(V):
            best = None
            for g in covers(o):
                co, n, fi, d = T[g.name].find_nearest(Vector(v), .02)
                if co is None or near_rim(g, co): continue
                if (Vector(v) - co).dot(n) < -.0005 and (best is None or d < best[1]): best = (g.name, d)
            if best: rows.append((i, best[0]))
        if rows: cov[o.name] = rows
    crossings(cov, rest=True)                                           # faces that already cross at rest are not the motion's fault
    base = exposed(cov, raw=True)                                       # whatever already counts at rest is no fault of the motion
    for n, idx in base.items(): cov[n] = [r for r in cov[n] if r[0] not in idx]
    return cov

HIDDEN = {}; LOOK = [(a, e) for a in range(0, 360, 30) for e in (-15, 8, 35)]
def ray_dir(a, e):
    a, e = math.radians(a), math.radians(e); return Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))

def scene_tree():
    Vs, Fs, off = [], [], 0
    for o in meshes:
        V, _, F = posed(o); Vs.append(V); Fs += [tuple(i + off for i in f) for f in F]; off += len(V)
    return BVHTree.FromPolygons([tuple(v) for v in np.vstack(Vs)], Fs)

def hidden_at_rest():
    """The faces of the legs and hips no camera can see at rest (36 directions), kept only where they lie 2.5 cm inside what shows: a hem
    that swings may show its border, never more. Not the arms (a sleeve is open) nor cloth (an arm or the hair uncovers it)."""
    from scipy.spatial import cKDTree
    use(None); sc.frame_set(1); bpy.context.view_layer.update(); T = scene_tree(); D = [ray_dir(a, e) for a, e in LOOK]
    for o in [o for o in CHECKED if cls.get(o.name) == 'skin']:
        V, _, F = posed(o); C_ = np.array([V[list(f)].mean(0) for f in F]); vis = np.array([any(T.ray_cast(Vector(c) + d * .0006, d, 3.)[0] is None for d in D) for c in C_])
        gi = {g.index: g.name for g in o.vertex_groups}; leg = np.array([bool(v.groups) and any(k in gi[max(v.groups, key=lambda x: x.weight).group] for k in ('Leg', 'hips')) for v in o.data.vertices])
        vis |= ~np.array([all(leg[i] for i in f) for f in F])
        hid = np.where(~vis)[0]
        if vis.any() and len(hid): d = cKDTree(C_[vis]).query(C_[hid])[0]; hid = hid[d > .025]
        if len(hid): HIDDEN[o.name] = [(list(F[i])) for i in hid]

def seen_now():
    """{camera angle: visible area in mm2 on a 1 m figure, points} of what was hidden at rest: rays from five points a face to eight cameras."""
    T = scene_tree(); out = {}
    for n, faces in HIDDEN.items():
        V, _, _ = posed(bpy.data.objects[n])
        for f in faces:
            P_ = V[f]; c = P_.mean(0); ar = .5 * np.linalg.norm(np.cross(P_[2 % len(f)] - P_[0], P_[-1] - P_[1 % len(f)])) * 1e6; pts = [c] + [(c + p) / 2 for p in P_]; nv = np.cross(P_[1] - P_[0], P_[2] - P_[0])
            for a, e in CAMS:
                d = ray_dir(a, e)
                if cls.get(n) == 'skin' and d.dot(Vector(nv)) <= 0: continue
                hit = [p for p in pts if T.ray_cast(Vector(p) + d * .0006, d, 3.)[0] is None]
                if hit: r = out.setdefault((a, n), [0., []]); r[0] += ar * len(hit) / len(pts); r[1] += hit
    return {k: v for k, v in out.items() if v[0] >= 25.}

FACES = {}; FBASE = {}; SEEN = {}
CAMS = [(0, 0), (35, 8), (90, 0), (145, 8), (180, 0), (-35, 8), (-90, 0), (-145, 8)]
def visible(pts):
    """The points some camera can see: a ray toward the camera from just in front of the point meets nothing (hair,
    a sleeve, another garment). Built once a frame over every shown mesh."""
    import math as m
    f = bpy.context.scene.frame_current
    if SEEN.get('f') != f:
        Vs, Fs, off = [], [], 0
        for o in meshes:
            if o.hide_render: continue
            V, _, F = posed(o); Vs.append(V); Fs += [tuple(i + off for i in fc) for fc in F]; off += len(V)
        SEEN.clear(); SEEN['f'] = f; SEEN['t'] = BVHTree.FromPolygons([tuple(v) for v in np.vstack(Vs)], Fs)
    T = SEEN['t']; dirs = [Vector((m.sin(m.radians(a)) * m.cos(m.radians(e)), -m.cos(m.radians(a)) * m.cos(m.radians(e)), m.sin(m.radians(e)))) for a, e in CAMS]
    return [p for p in pts if any(T.ray_cast(Vector(p) + d * .0006, d, 3.)[0] is None for d in dirs)]   # 0.6 mm: the next layer of a pleat may be that close

def face_points(o, V):
    """Points across a part's covered faces (centre and edge middles): a coarse part pokes through between its vertices."""
    out = []
    for fi, vs, g in FACES.get(o.name, []):
        P = V[vs]; c = P.mean(0); out.append((fi, 0, c, g))
        for k in range(len(vs)): out.append((fi, k + 1, (P[k] + P[(k + 1) % len(vs)]) / 2, g))
    return out

def crossings(cov, rest=False):
    """Face points out through the garment over them by 1.2 mm more than at rest, away from its open edges, and seen
    from outside (a ray along the garment's normal meets no other garment)."""
    T = {g.name: tree(g) for g in GARMENT}; out = {}
    if rest:
        for o in CHECKED:
            if o.name not in cov: continue
            cv = {i: g for i, g in cov[o.name]}; FACES[o.name] = []
            for p in o.data.polygons:
                gs = {cv.get(v) for v in p.vertices} - {None}                # a face that tucks under a garment's edge counts too
                if gs: FACES[o.name].append((p.index, list(p.vertices), tuple(sorted(gs))))
    for o in CHECKED:
        if not FACES.get(o.name): continue
        V, _, _ = posed(o); bad = []; rim_tree(o, V)                     # the part's own open edges (a hem tucked under a band) are not judged either
        pts = face_points(o, V); C0 = np.array([p[2] for p in pts]); own = near_rims(o, C0); hit = {}
        if not rest: own |= np.array([(FBASE.get((o.name, p[0], p[1])) or 0) >= -.0005 for p in pts])      # only what sat inside at rest can come out
        for gg in {g for p in pts for g in p[3]}:                        # nearest point on each garment, then its open edges in one query
            idx = [i for i, p in enumerate(pts) if gg in p[3] and not own[i]]; res = [T[gg].find_nearest(Vector(C0[i]), .015) for i in idx]
            ok = [j for j, r in enumerate(res) if r[0] is not None]; nr = near_rims(bpy.data.objects[gg], [res[j][0] for j in ok])
            for j, e in zip(ok, nr):
                if not e: hit[(idx[j], gg)] = ((Vector(C0[idx[j]]) - res[j][0]).dot(res[j][1]), res[j][1])
        for i, (fi, k, c, gs) in enumerate(pts):
            if own[i]: continue
            sd = 1e9; n = None; g = gs[0]                                  # outside all the garments that cover this face
            for gg in gs:
                h = hit.get((i, gg))
                if h is None: sd = None; break
                if h[0] < sd: sd, n, g = h[0], h[1], gg
            if rest: FBASE[(o.name, fi, k)] = sd; continue                  # None: not judged here (near an edge, nothing close)
            if sd is None: continue
            b0 = FBASE.get((o.name, fi, k))
            if b0 is not None and b0 < -.0005 and sd > .0012 and sd - b0 > .0025:            # inside the garment at rest, clearly out through it now
                hidden = any(T[h.name].ray_cast(Vector(c) + n * .0006, n, .015)[0] is not None for h in covers(o) if h.name != g)
                if not hidden: bad.append(c)
        if not rest and len(bad) >= 5:
            bad = visible(bad)                                             # hidden behind hair or a sleeve from every side: nobody sees it
            if len(bad) >= 5: out[o.name + ' (between vertices)'] = np.array(bad)   # a few stray points are contact, not a poke
    return out

def exposed(cov, raw=False):
    """Vertices out through the garment that covered them, still close to it (1.5 cm: a hem swinging away is not a fault),
    and seen from outside: nothing else covers them along their normal (a leg through the hakama's inner wall is hidden)."""
    T = {g.name: tree(g) for g in GARMENT}; out = {}; ALL = None
    for o in CHECKED:
        if o.name not in cov: continue
        V, N, _ = posed(o); bad = []; rows = [(i, g, T[g].find_nearest(Vector(V[i]), .015)) for i, g in cov[o.name]]; rows = [r for r in rows if r[2][0] is not None and (Vector(V[r[0]]) - r[2][0]).dot(r[2][1]) > .0012]
        rows = [r for r in rows if not near_rims(bpy.data.objects[r[1]], [r[2][0]])[0]]
        for i, g, _ in rows:
            nv = Vector(N[i]); hidden = False
            for h in covers(o):
                if T[h.name].ray_cast(Vector(V[i]) + nv * .0006, nv, .015)[0] is not None: hidden = True; break
            if not hidden: bad.append(i)
        if raw: out[o.name] = set(bad)
        elif len(bad) >= (3 if cls.get(o.name) == 'skin' else 5):
            seen = visible(list(V[bad]))
            if len(seen) >= (3 if cls.get(o.name) == 'skin' else 5): out[o.name] = np.array(seen)
    return out

SHOES = [o for o in meshes if cls.get(o.name) == 'shoe']
TRUNKS = [o for o in meshes if cls.get(o.name) in ('cloth', 'band', 'skirt') and max(o.dimensions) >= .1]; LOOSE = [o for o in meshes if cls.get(o.name) == 'sleeve']; THRU = {}
def deep_in(rest=False):
    """{sleeve: (share of its surface inside the trunk's clothes, how deep, the points)}: a point is inside when the nearest cloth's outside looks away from it
    and a level ray outward meets that cloth again. What already was inside at rest (the armhole) does not count."""
    out = {}; T = {g.name: tree(g) for g in TRUNKS}; ctr = arm.matrix_world @ P['hips'].head
    for o in LOOSE:
        V = posed(o)[0]; k = np.arange(0, len(V), max(1, len(V) // 400)); bad = {}
        for i in k:
            p = Vector(V[i]); best = 0.
            for t in T.values():
                h = t.find_nearest(p, .06)
                if h[0] is None or (p - h[0]).dot(h[1]) >= 0: continue
                u = Vector((p.x - ctr.x, p.y - ctr.y, 0)); u = u.normalized() if u.length > 1e-6 else Vector((0, -1, 0)); r = t.ray_cast(p + u * 1e-4, u, .2)
                if r[0] is not None and r[1].dot(u) > 0: best = max(best, h[3])
            if best > .004: bad[int(i)] = best
        if rest: THRU[o.name] = set(bad); continue
        bad = {i: d for i, d in bad.items() if i not in THRU.get(o.name, ())}; seen = [i for i in bad]
        if bad: out[o.name] = (len(bad) / len(k), max(bad.values()), V[seen])
    return out

def hanging():
    """Degrees between straight down and the line from the arm to the corner of each wide sleeve."""
    out = {}
    for n, sh in (info.get('sheets') or {}).items():
        c = P[f"{sh['name']}{len(C.sleeve.COLS)}.1"].tail; a = P[f"{sh['name']}{len(C.sleeve.COLS)}.0"].head; d = c - a; out[n] = math.degrees(math.acos(max(-1., min(1., -d.z / max(d.length, 1e-6)))))
    for n in [k for k in ('sleeve.L', 'sleeve.R') if not info.get('sheets') and k in cls]:                # an older rig: its two-bone chain
        b = [x for x in (('sleeve_left.0', 'sleeve_left.1') if n.endswith('L') else ('sleeve_right.0', 'sleeve_right.1')) if x in P]
        if b: d = P[b[1]].tail - P[b[0]].head; out[n] = math.degrees(math.acos(max(-1., min(1., -d.z / max(d.length, 1e-6)))))
    return out
SLV = {}
def B_(b): return arm.data.bones[b]

def over(T, v, n):
    """Is there a sleeve wall over this point of skin: along its normal, or (a seam, an edge) along one of four directions leaning off it?"""
    n = Vector(n); t = n.orthogonal().normalized(); u = n.cross(t); v = Vector(v)
    return any(T.ray_cast(v + d * .0004, d.normalized(), .14)[0] is not None for d in (n, n + t * .35, n - t * .35, n + u * .35, n - u * .35))

def in_sleeve():
    """{arm part: [(vertex, sleeve)]}: arm skin with sleeve over it at rest."""
    use(None); sc.frame_set(1); bpy.context.view_layer.update(); T = {g.name: tree(g) for g in GARMENT if cls.get(g.name) == 'sleeve'}
    for o in [o for o in meshes if cls.get(o.name) == 'skin']:
        V, N, _ = posed(o); gi = {g.index: g.name for g in o.vertex_groups}; sg = {g: np.sign(posed(bpy.data.objects[g])[0][:, 0].mean()) for g in T}
        if o.name != 'body': continue                                       # the hand and wrist show through the cuff
        arm_v = []; end = {}                                               # how far down the arm each side's sleeve reaches (1: the wrist): skin near its own hem may show
        for sd, sn in (('left', 1), ('right', -1)):
            h, t = np.array(B_(sd + 'UpperArm').head_local), np.array(B_(sd + 'LowerArm').tail_local); d = t - h; S = [((posed(bpy.data.objects[g])[0] - h) @ d / (d @ d)).max() for g in T if sg[g] == sn]; end[sd] = min(.82, max(S, default=1.) - .1)
        for v in V:
            sd = 'left' if v[0] > 0 else 'right'; h, t = np.array(B_(sd + 'UpperArm').head_local), np.array(B_(sd + 'LowerArm').tail_local); d = t - h; f = (v - h) @ d / (d @ d); arm_v.append(0 < f < end[sd] and np.linalg.norm(v - h - f * d) < np.linalg.norm(d) * .3)
        for i in range(len(V)):
            for g in T:
                if arm_v[i] and sg[g] == np.sign(V[i, 0]) and over(T[g], V[i], N[i]): SLV.setdefault(o.name, []).append((i, g)); break

def out_of_sleeve():
    """Arm skin that had its sleeve over it, has not any more, and can be seen."""
    T = {g.name: tree(g) for g in GARMENT if cls.get(g.name) in ('sleeve', 'cloth')}; out = {}
    for n, rows in SLV.items():
        V, N, _ = posed(bpy.data.objects[n]); bad = [V[i] for i, g in rows if not over(T[g], V[i], N[i]) and not any(over(t, V[i], N[i]) for t in T.values())]      # at the armhole the robe may take over
        if len(bad) >= 2:
            bad = visible(bad)
            if len(bad) >= 2: out[n] = np.array(bad)
    return out

ARMV = {}; SOLID = [o for o in meshes if cls.get(o.name) in ('cloth', 'skirt', 'band', 'head') and max(o.dimensions) > .12]
def arm_verts():
    """Arm and hand skin vertices away from the shoulder, with how deep they sit in the hulls at rest."""
    for o in [o for o in meshes if cls.get(o.name) == 'skin']:           # by place, not by weight: hidden skin follows the cloth's bones
        idx = []
        for v in o.data.vertices:
            sd = 'left' if v.co.x > 0 else 'right'; h, e, w = C.B[sd + 'UpperArm'].head_local, C.B[sd + 'LowerArm'].head_local, C.B[sd + 'LowerArm'].tail_local
            if o.name.startswith('hand'): idx.append(v.index); continue
            for a, b, t0 in ((h, e, .45), (e, w, 0.)):
                d = b - a; t = (v.co - a).dot(d) / d.length_squared
                if t0 < t < 1.1 and (v.co - a - d * t).length < d.length * .4: idx.append(v.index); break
        if idx: ARMV[o.name] = np.array(idx)
    use(None); bpy.context.view_layer.update(); base = {}
    for n, idx in ARMV.items():
        V, _, _ = posed(bpy.data.objects[n]); base[n] = np.array([max(0., C.hull_pen(Vector(V[i]))[0]) for i in idx])
    return base

def inside(base):
    out = {}
    for n, idx in ARMV.items():
        V, _, _ = posed(bpy.data.objects[n]); pen = np.array([C.hull_pen(Vector(V[i]))[0] for i in idx]) - base[n]
        m = pen > .003
        for k in np.where(m)[0]:                                          # the hull only suspects: the point must lie behind a real surface too
            d = [(Vector(V[idx[k]]) - r[0]).dot(r[1]) for r in (tree(g).find_nearest(Vector(V[idx[k]]), .06) for g in SOLID) if r[0] is not None]; pen[k] = -min(d, default=0.); m[k] = pen[k] > .004
        if m.sum() >= 3: out[n] = (V[idx[m]], float(pen[m].max()))
    return out

EDGES = {o.name: np.array([e.vertices for e in o.data.edges]) for o in CHECKED + [o for o in meshes if cls.get(o.name) in ('sleeve', 'hair')]}
REST = {}; HID_E = {}
def hidden_edges():
    """Skin under a sleeve follows the sleeve (rig.py under): its stretch is nobody's concern."""
    for n, rows in SLV.items():
        s_ = {i for i, _ in rows}
        if n in EDGES: HID_E[n] = np.array([a in s_ or b in s_ for a, b in EDGES[n]])

def lining_edges():
    """Nor is a sleeve's lining: the edges whose faces look at another wall of the same sleeve."""
    for o in [o for o in meshes if cls.get(o.name) == 'sleeve']:
        V, _, F = posed(o); T = tree(o); ext = set()
        for p in o.data.polygons:
            c = V[list(p.vertices)].mean(0); n = p.normal
            if T.ray_cast(Vector(c) + n * 2e-4, n, .25)[0] is None: ext |= set(p.vertices)
        HID_E[o.name] = np.array([a not in ext or b not in ext for a, b in EDGES[o.name]])

def sewn_edges():
    """Nor the robe's seam allowance at a wide sleeve: it goes with the sleeve and spans to the robe like a gusset (rig.py sewn_on)."""
    for o in [o for o in meshes if cls.get(o.name) == 'cloth' and o.name in EDGES and len(EDGES[o.name])]:
        gi = {g.index: g.name for g in o.vertex_groups}; s_ = {v.index for v in o.data.vertices if sum(g.weight for g in v.groups if gi[g.group].startswith('sleeve_')) > .3}
        if s_: h = np.array([a in s_ or b in s_ for a, b in EDGES[o.name]]); HID_E[o.name] = HID_E.get(o.name, np.zeros(len(h), bool)) | h

def stretch():
    out = {}
    for n, E in EDGES.items():
        if not len(E): continue
        V, _, _ = posed(bpy.data.objects[n]); l1 = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1); l0 = REST[n]; ok = l0 > 1e-4
        ok &= ~HID_E.get(n, np.zeros(len(E), bool)); r = np.percentile(l1[ok] / l0[ok], 99.5) if ok.any() else 1.; out[n] = float(r)
    return out

def ang(q0, q1):
    d = abs(sum(a * b for a, b in zip(q0, q1))); return math.degrees(2 * math.acos(min(1, d)))

def motion_checks(name, J):
    faults, notes = [], []; D = J['data']; n = len(D)
    for sd in ('L', 'R'):
        run = []
        for i in range(1, n):
            if D[i]['contact'][sd] and D[i - 1]['contact'][sd]:
                a, b = Vector(D[i - 1]['ankle'][sd]), Vector(D[i]['ankle'][sd]); sl = (Vector((b.x, b.y, 0)) - Vector((a.x, a.y, 0))).length
                if sl > .0015: run.append((D[i]['frame'], sl))
        if run: faults.append(('feet', f'{name}: the {"left" if sd == "L" else "right"} foot slides while planted, frames {run[0][0]}-{run[-1][0]}, up to {max(r[1] for r in run) * 1000:.1f} mm a frame', [r[0] for r in run]))
        low = [d['frame'] for d in D if min(d['toe'][sd][2], d['ankle'][sd][2] - .03) < -.004] if not D[0].get('down') else []      # planned feet: the shoes themselves are looked at (floor)
        if low: faults.append(('feet', f'{name}: the {"left" if sd == "L" else "right"} foot goes below the ground, frames {low[0]}-{low[-1]}', low))
    gap = [abs(d['ankle']['L'][0] - d['ankle']['R'][0]) for d in D]; st = [abs(b - a) for a, b in zip(gap, gap[1:])]
    if st and max(st) > .014 * max(1., sum(C.REST['llenL']) / .305): faults.append(('feet', f'{name}: the feet jump {"apart" if gap[st.index(max(st)) + 1] > gap[st.index(max(st))] else "together"} by {max(st) * 1000:.0f} mm between frames {st.index(max(st)) + 1} and {st.index(max(st)) + 2}', [st.index(max(st)) + 1]))
    bones = list(D[0]['rot']); sp = {b: [ang(D[i - 1]['rot'][b], D[i]['rot'][b]) for i in range(1, n)] for b in bones}
    if J['loop']:
        for b in bones: sp[b].append(ang(D[-1]['rot'][b], D[0]['rot'][b]))
    for b, s in sp.items():
        s = np.array(s); med = np.median(s) + 1.5; lim = np.full(len(s), 14.); sd = 'L' if b.startswith('left') else 'R'
        if any(k in b for k in ('Leg', 'Foot', 'Toes', 'Knee')) and D[0].get('down'):      # a leg may snap just as its foot leaves or meets the ground, and in the air
            for i in range(len(s)):
                if not all(D[k % n]['down'][sd] for k in range(i - 2, i + 4)): lim[i] = 26.
        for i in np.where((s > lim) & (s > 3.5 * med))[0]:
            faults.append(('pops', f'{name}: {b} jumps {s[i]:.0f} deg between frames {i + 1} and {(i + 1) % n + 1} (its usual pace {med:.1f})', [int(i) + 1])); break
    fixes = [max(d['fix'].values()) for d in D]
    if max(fixes) > 20: notes.append(f'the arm solve moved an arm up to {max(fixes):.0f} deg (frames {[d["frame"] for d, f in zip(D, fixes) if f > 20][:6]}): key that arm further from the body so the solve does not decide the pose')
    sv = lambda b: np.array(sp.get(b, [0]))
    hp, hd = sv('hips') + sv('spine') + sv('chest'), sv('head') + sv('neck')
    if len(hp) > 8 and hp.std() > 0 and hd.std() > 0:
        lags = range(0, 6); cc = [np.corrcoef(np.roll(hp, l), hd)[0, 1] for l in lags]; notes.append(f'head follows the body {int(np.argmax(cc))} frames late (overlap; 0 reads stiff, 2-4 is usual for chibi)')
    still = [d['frame'] for i, d in enumerate(D[1:]) if sum(sp[b][i] for b in bones) < .4]
    if len(still) > n * .25: notes.append(f'{len(still)} of {n} frames have almost no motion: a held pose still needs a little life (breath, a settle)')
    rng = {b: max(sp[b]) for b in ('hips', 'chest', 'head') if b in sp}; notes.append('fastest turn a frame: ' + ', '.join(f'{b} {v:.1f} deg' for b, v in rng.items()))
    return faults, notes

def marker_set(pts):
    made = []
    for p in pts[:400]:
        me = bpy.data.meshes.new('mk'); bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=.0035); bm.to_mesh(me); bm.free()
        o = bpy.data.objects.new('mk', me); o.location = Vector(p); sc.collection.objects.link(o); mat = bpy.data.materials.get('mkred') or bpy.data.materials.new('mkred')
        mat.diffuse_color = (1, 0, 0, 1); me.materials.append(mat); o.show_in_front = True; made.append(o)
    return made

def ground():
    if 'mq_ground' in bpy.data.objects: return
    me = bpy.data.meshes.new('mq_ground'); N = 24; S = .1; V = []; F = []
    for i in range(N + 1):
        for j in range(N + 1): V.append(((i - N / 2) * S, (j - N / 2) * S - .6, -.0005))
    for i in range(N):
        for j in range(N): F.append((i * (N + 1) + j, (i + 1) * (N + 1) + j, (i + 1) * (N + 1) + j + 1, i * (N + 1) + j + 1))
    me.from_pydata(V, [], F); o = bpy.data.objects.new('mq_ground', me); sc.collection.objects.link(o)
    for k, p in enumerate(me.polygons):
        m = bpy.data.materials.get('g%d' % (k % 2)) or bpy.data.materials.new('g%d' % (k % 2)); m.diffuse_color = (.47, .52, .58, 1) if k % 2 == (k // N) % 2 else (.42, .47, .53, 1)
        if len(me.materials) < 2: me.materials.append(m)
        p.material_index = (k + k // N) % 2

def cam(view, res, c, w=1.4):
    shots.camera(view, res, [c.x, c.y, c.z, w])

def render(path, view, res, c, w=1.4):
    cam(view, res, c, w); sc.render.filepath = path; bpy.ops.render.render(write_still=True)

VIEW3 = {'q': [35, 8], 'f': [0, 5], 's': [90, 0]}                           # what every sheet and video shows: 3/4, dead ahead, side
CLOSE = {'c': [35, 8], 'd': [-35, 8], 'e': [0, 5]}                          # and the sheet close to: sleeves, hands and sash from both sides and dead ahead (at full figure a sleeve through a skirt is four pixels)
def stage():
    """Flat textured drawing, the swap face hidden, the ground in."""
    shots.mode('tex'); sc.render.film_transparent = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.color = (.27, .31, .37)
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.get('face_mode') == 'swap': o.hide_render = True
    ground()

def draw():
    """This process's share of the frames: every Nth, three views each."""
    stage()
    for name, J in AJ.items():
        use(name); n = J['frames'] + (0 if J['loop'] else 1); os.makedirs(f'{OUT}/anim/{name}', exist_ok=True); sc.frame_set(2)
        for f in [f for f in range(1, n + 1) if f % DRAW[1] == DRAW[0]]:
            sc.frame_set(f); bpy.context.view_layer.update(); c = Vector(J['data'][f - 1]['root']); c = Vector((c.x, c.y, .5))
            for v, a in VIEW3.items(): render(f'{OUT}/anim/{name}/{v}_{f:04d}.png', a, 520, c)
            if f in {round(1 + i * (n - 1) / 11) for i in range(12)}:
                for v, a in CLOSE.items(): render(f'{OUT}/anim/{name}/{v}_{f:04d}.png', a, 520, Vector((c.x, c.y, J['data'][f - 1]['root'][2] + .11)), .66)

def rest_lean(n):
    """How far from straight down it was modelled (a shawl spread over the arms is not a bag)."""
    X = (info.get('sheets') or {}).get(n, {}).get('X0'); d = np.array(X[-1][-1]) - np.array(X[-1][0]) if X else np.array([0, 0, -1.]); return math.degrees(math.acos(max(-1., min(1., -d[2] / max(np.linalg.norm(d), 1e-6)))))

def run():
    stage(); use(None); bpy.context.view_layer.update()
    for n, E in EDGES.items():
        V, _, _ = posed(bpy.data.objects[n]); REST[n] = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) if len(E) else np.zeros(0)
    cov = coverage(); hidden_at_rest(); in_sleeve(); hidden_edges(); lining_edges(); sewn_edges(); base = arm_verts(); deep_in(True); report = []; gates = {}
    for name, J in AJ.items():
        if WANT and name not in WANT: continue
        use(name); n = J['frames'] + (0 if J['loop'] else 1); D = J['data']; os.makedirs(f'{OUT}/anim/{name}', exist_ok=True)
        faults, notes = motion_checks(name, J); per = {}; worst = []; tips = []
        for f in range(1, n + 1):
            sc.frame_set(f); bpy.context.view_layer.update(); pts = []
            if f == 1: sc.frame_set(2); sc.frame_set(1); bpy.context.view_layer.update()   # a fresh action evaluates late once
            for part, bad in list(exposed(cov).items()) + list(crossings(cov).items()):
                per.setdefault(('covered', part), []).append(f)
            for g in GARMENT + SHOES:
                z = posed(g)[0][:, 2]; below = z < -.006
                if below.sum() >= 3: per.setdefault(('floor', g.name), []).append((f, float(-z.min()))); pts += list(posed(g)[0][below])
            for part, bad in out_of_sleeve().items(): per.setdefault(('sleeve', part), []).append((f, len(bad))); pts += list(bad)
            for part, (sh_, dp, bad) in deep_in().items():
                if sh_ > .03 or dp > .02: per.setdefault(('through', part), []).append((f, sh_, dp)); pts += list(bad)
            for part, a_ in hanging().items():
                if a_ > max(62, rest_lean(part) + 32): per.setdefault(('hang', part), []).append((f, a_))
            for (a, part), (ar, bad) in seen_now().items(): per.setdefault(('seen', f'{part} from {a} deg'), []).append((f, ar)); pts += bad
            for part, (bad, pen) in inside(base).items():
                per.setdefault(('inside', part), []).append((f, pen)); pts += list(bad)
            st = stretch()
            for part, r in st.items():
                sk_ = cls.get(part) == 'skirt'; lim = (3.1 if part in (info.get('sheets') or {}) else 2.6) if not sk_ else 4.2 if posed(bpy.data.objects[part])[0][:, 2].min() < .02 else 3.2      # a skirt parts over the legs, and spreads where it lies on the floor
                if r > lim: per.setdefault(('stretch', part), []).append((f, r))   # a skirt on columns: 3.2
            tips.append([[list(q - P['upperChest'].head) for q in (P[f"{sh['name']}{k + 1}.1"].tail, P[f"{sh['name']}{k + 1}t"].head)] for sh in (info.get('sheets') or {}).values() for k in range(len(C.sleeve.COLS))])
            worst.append((len(pts), f, pts))
            c = Vector(D[f - 1]['root']); c = Vector((c.x, c.y, .5))
        if tips and tips[0]:                                               # the corners of the sleeves move smoothly: no sudden change of pace that the arm did not make (2.5 times its own), the loop's seam included
            X = np.array(tips + (tips[:2] if J['loop'] else [])) * 1000; ac = np.linalg.norm(np.diff(X, 2, axis=0), axis=3); arm_ = ac[..., 1]; ac = ac[..., 0]; arm_ = np.max([np.roll(arm_, j, 0) for j in (0, 1, 2)], 0); ac = np.where(ac > 2.5 * arm_, ac, 0.); ty = np.median(np.linalg.norm(np.diff(X[:, :, 0], 2, axis=0), axis=2), 0) + 1.; nm = [f'{p_} column {k + 1}' for p_ in info['sheets'] for k in range(len(C.sleeve.COLS))]
            for k in range(ac.shape[1]):
                i = int(ac[:, k].argmax())
                if ac[i, k] > 16 and ac[i, k] > 7 * ty[k]: faults.append(('pops', f'{name}: the corner of {nm[k]} jerks between frames {i + 1} and {(i + 2) % n + 1} ({ac[i, k]:.0f} mm a frame faster; usually {ty[k]:.0f})', [i + 1]))
        for (k, part), fr in per.items():
            if k == 'covered': faults.append(('covered', f'{name}: {part} shows through what covers it at rest, frames {fr[0]}-{fr[-1]} ({len(fr)} frames)', fr))
            if k == 'seen': faults.append(('seen', f'{name}: {part} (0 front, 90 her left) shows though it is hidden at rest, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), most at {max(fr, key=lambda x: x[1])[0]} ({max(p for _, p in fr):.0f} mm2)', [x for x, _ in fr]))
            if k == 'floor': faults.append(('floor', f'{name}: {part} goes into the ground, frames {fr[0][0]}-{fr[-1][0]}, up to {max(p for _, p in fr) * 1000:.0f} mm', [x for x, _ in fr]))
            if k == 'sleeve': faults.append(('sleeve', f'{name}: the arm ({part}) shows through its sleeve, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), worst at {max(fr, key=lambda x: x[1])[0]}', [x for x, _ in fr]))
            if k == 'through': faults.append(('through', f'{name}: {part} passes through the robe, sash or skirt, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), worst at {max(fr, key=lambda x: x[1])[0]}: {max(x[1] for x in fr) * 100:.0f}% of it, up to {max(x[2] for x in fr) * 1000:.0f} mm deep', [x[0] for x in fr]))
            if k == 'hang' and len(fr) > 5: faults.append(('hang', f'{name}: {part} does not hang, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), up to {max(x[1] for x in fr):.0f} deg off straight down', [x[0] for x in fr]))
            if k == 'inside': faults.append(('inside', f'{name}: {part} goes into the body or head, frames {fr[0][0]}-{fr[-1][0]}, up to {max(p for _, p in fr) * 1000:.0f} mm', [x for x, _ in fr]))
            if k == 'stretch': faults.append(('stretch', f'{name}: {part} stretches {max(r for _, r in fr):.1f}x, frames {fr[0][0]}-{fr[-1][0]}', [x for x, _ in fr]))
        gates[name] = {k: sum(1 for f in faults if f[0] == k) == 0 for k in ('seen', 'covered', 'sleeve', 'through', 'hang', 'inside', 'feet', 'floor', 'pops', 'stretch')}
        report += [f'## {name} ({J["frames"]} frames{", loop" if J["loop"] else ""})', ''] + [f'- FAIL {k}: {m}' for k, m, _ in faults] + [f'- note: {m}' for m in notes] + ['']
        worst.sort(key=lambda w: -w[0]); shots_w = []
        for k, (cnt, f, pts) in enumerate(worst[:3]):
            if cnt == 0: break
            sc.frame_set(f); bpy.context.view_layer.update(); c = Vector(np.mean(pts, 0)); mk = marker_set(pts)
            for v in ([35, 8], [-35, 8], [90, 0]):
                pth = f'{OUT}/anim/w_{name}_{f:04d}_{v[0]}.png'; render(pth, v, 520, c, .32); shots_w.append(pth)
            for o in mk: bpy.data.objects.remove(o)
        if shots_w: shots.sheet(f'{OUT}/look_worst_{name}.jpg', shots_w, cols=3, size='420x420', bg='#454f5c'); [os.remove(p) for p in shots_w]
        print(f'CHECKED {name}: ' + ', '.join(f'{k} {"ok" if v else "FAIL"}' for k, v in gates[name].items()))
    n_ = '+'.join(gates); open(f'{OUT}/anim/{n_}.md', 'w').write('\n'.join(report) + '\n'); json.dump(gates, open(f'{OUT}/anim/{n_}.gates.json', 'w'), indent=1)

def trail(name, n, D):
    """Onion skin of eight frames under the paths of head, hands, hips and toes (a dot every frame: spacing)."""
    R = [Vector(d['root']) for d in D]; c = sum(R, Vector()) / len(R); c = Vector((c.x, c.y, .5)); span = max((r - c).length for r in R) * 2 + 1.3
    pick = [int(x) for x in np.linspace(1, n, 8)]; views = {'q': [35, 8], 's': [90, 0]}; outs = []
    for vn, v in views.items():
        acc = None; cam(v, 700, c, span); camo = sc.camera
        for k, f in enumerate(pick):
            sc.frame_set(f); sc.render.filepath = f'/tmp/mqtrail_{os.getpid()}.png'; sc.render.film_transparent = True; bpy.ops.render.render(write_still=True); sc.render.film_transparent = False
            im = bpy.data.images.load(sc.render.filepath); a = np.array(im.pixels[:]).reshape(im.size[1], im.size[0], 4); bpy.data.images.remove(im)
            al = .25 + .75 * (k == len(pick) - 1) if k != len(pick) - 1 else 1.
            if acc is None: acc = np.zeros_like(a); acc[..., :3] = (.27, .31, .37); acc[..., 3] = 1
            acc[..., :3] = acc[..., :3] * (1 - a[..., 3:4] * (al if k < len(pick) - 1 else 1)) + a[..., :3] * a[..., 3:4] * (al if k < len(pick) - 1 else 1)
        H, W = acc.shape[:2]
        cols = {'head': (1, .85, .2), 'leftHand': (1, .3, .3), 'rightHand': (.3, .6, 1), 'hips': (.9, .9, .9), 'leftToes': (1, .5, .8), 'rightToes': (.4, 1, .8)}
        for b, col in cols.items():
            pts = []
            for f in range(1, n + 1):
                sc.frame_set(f); bpy.context.view_layer.update(); p = arm.matrix_world @ (P[b].tail if b != 'head' else P[b].head.lerp(P[b].tail, .5))
                q = world_to_camera_view(sc, camo, p); pts.append((q.x * W, q.y * H))
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                for t in np.linspace(0, 1, 12):
                    x, y = int(x0 + (x1 - x0) * t), int(y0 + (y1 - y0) * t)
                    if 0 <= x < W and 0 <= y < H: acc[y, x, :3] = col
            for x, y in pts:
                x, y = int(x), int(y); acc[max(0, y - 2):y + 3, max(0, x - 2):x + 3, :3] = col
        im = bpy.data.images.new('trail', W, H); im.pixels[:] = acc.ravel(); pth = f'{OUT}/anim/trail_{name}_{vn}.png'; im.filepath_raw = pth; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im); outs.append(pth)
    shots.sheet(f'{OUT}/look_trail_{name}.jpg', outs, cols=2, size='700x700', bg='#454f5c')

if DRAW: draw()
elif '--trail' in A:
    stage(); bpy.data.objects['mq_ground'].hide_render = True
    for n_, J_ in AJ.items(): use(n_); trail(n_, J_['frames'] + (0 if J_['loop'] else 1), J_['data'])
else: run()
