"""Checks and pictures for one baked clip (./mq.sh anim runs it after clip.py, one process a clip, side by side).
  blender -b --disable-autoexec out/anim/CLIP.blend -P mq/anim_check.py -- WORKSPACE CLIP [--draft | --only SLEEVE --with SLEEVE:TAKE,... | --draw I/N | --trail]   (takes.py runs the check, mq.sh the drawing in shares and the trail side by side)
  --draft   the motion before any cloth is laid: all that is not the wide sleeves' (they hang there stiff, in the way of the light but not judged) and needs no flat pictures; what changes slowly every third frame
  --only    one sleeve, in a take of it that is not in the blend yet (--with, fall.py): what a sleeve can do wrong and nothing else; the flat pictures only if nothing was found without them
Writes out/anim/CLIP.md (each fault with frames and place; mq.sh joins them into out/anim_report.md), CLIP.faults.json (the same for takes.py) and CLIP.gates.json (not for a draft), and:
  out/look_anim_<clip>.jpg   12 frames, 3/4, front and side
  out/look_trail_<clip>.jpg  onion skin and the paths of head, hands, hips and toes: spacing and arcs
  out/look_worst_<clip>.jpg  close-ups of the worst frames, red dots where something is wrong
  out/look_flicker_<clip>.jpg  the moments where something changes most from one frame to the next, five frames in a row each (flicker.py)
  out/look_time_<clip>.jpg  time as a picture: a strip of pixels through head, hands and feet, frame after frame (slice.py): what snaps is a step
  out/anim/<clip>/           every frame, 3/4, front and side, and close to from both sides, for the videos (mq.sh makes out/anim/<clip>.mp4 and <clip>_close.mp4)
The checks:
  seen      the legs a skirt hides at rest (2.5 cm in from its edges), and the tail of a robe tucked into it, must not come into sight: rays from
            them to eight cameras round her in every frame, so a crossing nobody can see is no fault and one seen only from dead ahead is
  covered   the same judged on the surface (vertices and face points out through the garment over them): says where; and no leg stands out through a skirt, however far off it the skirt hung (crossed.py)
  sleeve    the arm does not come through its sleeve (a lining faces the arm, so `covered` cannot tell), other than through its open edge; a wide sleeve may slide down a raised arm and bare it
            and no skin (a thumb, a forearm, the other hand) crosses the cloth of a wide sleeve away from its open edge, where one sees it, for more than three frames: that a hand has left by the opening
            and lies on the cloth is right, that its surface goes through the cloth never is. Three frames or less are a note
  lining    nowhere round her does one look through a wide sleeve: where its back would show there is lining or the arm, not her clothes or the air; and no lining shows
            outside but through its open edge
  through   cloth does not pass through other cloth: no more of a sleeve sits inside the robe, sash or skirt than at rest (an early rig had half a bag in
            the hakama with every other check green), nor does the hanging hair
  hair      a lock that lay on her still does: it does not float in front of her nor stand out level for longer than a swing lasts, nor sink into her (lies.py; from the front nobody sees it)
  hang      a wide sleeve has weight: its lowest corner does not stay above the wrist for more than a third of a second
  arm       no shoulder, forearm or wrist turns past what a joint can (armfacts.py)
  inside    arm and hand vertices must not go deeper into the torso or head than at rest (the hulls clip.py measures), bare skin or clothes; no arm goes through what she wears elsewhere: a bow on her back, a belt, a pouch (crossed.py)
  feet      a planted foot does not slide (> 1.5 mm a frame), sink or float; no foot below the ground
  floor     no cloth goes into the ground (6 mm): a hem in a crouch spreads or bunches
  pops      no bone turns much faster in one frame than its usual pace (20 deg; a leg 26 while its foot is off the ground), no sleeve's corner jerks; a loop's last
            frame meets its first
  flicker   nothing takes another shape, shows another side or flashes up for a frame or two (flicker.py; out/look_flicker_<clip>.jpg: five frames in a row round the worst moments)
  held      what she holds goes through no body, face, hair or clothes, and at least three fingers lie on it without sinking in (prop.py)
  stretch   edges stretch at most 2.6x (worst 0.5%) in any frame; a hanging sleeve 3.1x (its bag gathers and opens at the elbow); a skirt 3.2x (its columns part over the legs;
            4.2x where it spreads on the floor)
Notes (not gates, for judging life): head lag behind the hips, how much the body moves, still stretches."""
import bpy, bmesh, sys, os, json, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import shots, flicker, prop, fall, soft, armfacts, lies, crossed
import mq.clip as C

A = sys.argv[sys.argv.index('--') + 1:]; WS = os.path.abspath(A[0]); DRAW = [int(x) for x in A[A.index('--draw') + 1].split('/')] if '--draw' in A else None
arg = lambda k: A.pop(A.index(k) + 1) if k in A else None; DRAW and arg('--draw'); ONLY, WITH = arg('--only'), arg('--with'); TO = arg('--to'); DRAFT = '--draft' in A; LIGHT = bool(os.environ.get('MQ_LIGHT')); FLAT = not DRAFT and not LIGHT
WANT = [a for a in A[1:] if a and not a.startswith('--')]; WANT = WANT[0].split(',') if WANT else None
OUT = WS + '/out'; C.WS = WS; arm = C.arm; P = C.P; sc = bpy.context.scene
info = json.load(open(OUT + '/rig.json')); cls = info['classes']; AJ = {}
for n_ in WANT: AJ.update(json.load(open(f'{OUT}/anim/{n_}.json')))
meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.get('face_mode') != 'swap']
SHEETS = info.get('sheets') or {}
def judged(n): return n == ONLY if ONLY else not (DRAFT and n in SHEETS)      # a wide sleeve before its cloth is laid is a stiff thing; and one take of a sleeve says nothing new about the rest
GARMENT = [o for o in meshes if cls.get(o.name) in ('cloth', 'skirt', 'sleeve', 'band')]
CHECKED = [o for o in meshes if cls.get(o.name) in ('skin', 'cloth', 'skirt', 'band') and not o.name.startswith('hand') and not (cls.get(o.name) in ('cloth', 'band') and max(o.dimensions) < .1)]   # small ornaments move rigidly
def covers(o): return [g for g in GARMENT if g.name != o.name and (cls.get(g.name) != 'sleeve' or cls.get(o.name) == 'skin') and judged(g.name) and not (cls.get(o.name) == 'skirt' and (info.get('kinds') or {}).get(g.name) == 'suit')]   # a sleeve covers only the arm; shorts cover no skirt
C.measure(); C.build_colliders(); BIG = max(1., sum(C.REST['llenL']) / .305); TALL = C.B['head'].length < .25      # long legs swing a hem further; a small head is out of the close-ups' frame if they are framed for a chibi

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
        if g.get('lined'):                                                 # sewn to its lining it has no open edge: the cloth's own border is one all the same
            n = {}; [n.__setitem__(k, n.get(k, 0) + 1) for p in list(g.data.polygons)[g['lined']:] for k in p.edge_keys]; RIMS[g.name] = [k for k, c in n.items() if c == 1]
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
    return BVHTree.FromPolygons(V.tolist(), F[o.get('lined', 0):])      # inside and outside are told by the cloth, not by its lining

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

OPEN = []; HIDDEN = {}; LOOK = [(a, e) for a in range(0, 360, 30) for e in (-15, 8, 35)]
def ray_dir(a, e):
    a, e = math.radians(a), math.radians(e); return Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))

def scene_tree():
    if not any(o.hide_render for o in meshes) and not visible([]) and SEEN['of']: return SEEN['t']      # the same tree
    Vs, Fs, off = [], [], 0
    for o in meshes:
        V, _, F = posed(o); Vs.append(V); Fs += [tuple(i + off for i in f) for f in F]; off += len(V)
    return BVHTree.FromPolygons(np.vstack(Vs).tolist(), Fs)

def hidden_at_rest():
    """The faces of the legs and hips no camera can see at rest (36 directions), kept only where they lie 2.5 cm inside what shows: a hem
    that swings may show its border, never more. Not the arms (a sleeve is open) nor cloth (an arm or the hair uncovers it)."""
    from scipy.spatial import cKDTree
    use(None); sc.frame_set(1); bpy.context.view_layer.update(); T = scene_tree(); D = [ray_dir(a, e) for a, e in LOOK]
    for o in [o for o in CHECKED if cls.get(o.name) == 'skin']:
        V, _, F = posed(o); C_ = np.array([V[list(f)].mean(0) for f in F]); vis = np.array([any(T.ray_cast(Vector(c) + d * .0006, d, 3.)[0] is None for d in D) for c in C_])
        gi = {g.index: g.name for g in o.vertex_groups}; leg = np.array([bool(v.groups) and any(k in gi[max(v.groups, key=lambda x: x.weight).group] for k in ('Leg', 'hips', 'SeatSoft', 'ThighSoft')) for v in o.data.vertices])
        vis |= ~np.array([all(leg[i] for i in f) for f in F])
        hid = np.where(~vis)[0]
        if vis.any() and len(hid): d = cKDTree(C_[vis]).query(C_[hid])[0]; hid = hid[d > .025 * BIG]
        for g in [g for g in GARMENT if cls[g.name] == 'skirt']:            # a slit or a wrap: leg to be seen well above the hem already as she stands
            hem = posed(g)[0][:, 2].min()
            if any(c[2] > hem + .03 and v for c, v in zip(C_, vis)) and g not in OPEN: OPEN.append(g)
        if len(hid): HIDDEN[o.name] = [(list(F[i])) for i in hid]
    SK = [g for g in GARMENT if cls[g.name] == 'skirt']; TS = {g.name: tree(g) for g in SK}
    for o in [o for o in CHECKED if SK and cls.get(o.name) == 'cloth']:     # a robe's tail tucked into a skirt: its hem is an open edge, which `covered` does not judge, and came out through the deepest pleat of a leaning skirt with every check green
        V, _, F = posed(o); C_ = np.array([V[list(f)].mean(0) for f in F]); N_ = [Vector(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])).normalized() for f in F]; vis = np.array([any(n.dot(d) > 0 and T.ray_cast(Vector(c) + d * .0006, d, 3.)[0] is None for d in D) for c, n in zip(C_, N_)])
        gi = {g.index: g.name for g in o.vertex_groups}; leg = [bool(v.groups) and any(k in gi[max(v.groups, key=lambda x: x.weight).group] for k in ('Leg', 'Foot', 'Toe')) for v in o.data.vertices]      # not socks: a step shows them
        under = lambda c, n: any(h[0] is not None and h[1].dot(n) > 0 for h in (t.ray_cast(Vector(c) + n * .0003, n, .03) for t in TS.values()))
        hid = np.array([i for i, (c, n) in enumerate(zip(C_, N_)) if not vis[i] and not all(leg[j] for j in F[i]) and under(c, n)], int)
        if vis.any() and len(hid): d = cKDTree(C_[vis]).query(C_[hid])[0]; hid = hid[d > .025 * BIG]
        if len(hid): HIDDEN[o.name] = [list(F[i]) for i in hid]

def spread(P_):
    """Five points of a leg's face; nine of a quad of cloth: what shows of it in a pleat is a strip."""
    c = P_.mean(0); return [c] + [(c + p) / 2 for p in P_]
def spread9(P_):
    return [(P_[0] * (1 - u) + P_[1] * u) * (1 - v) + (P_[3] * (1 - u) + P_[2] * u) * v for u in (.08, .5, .92) for v in (.08, .5, .92)] if len(P_) == 4 else spread(P_)

def seen_now():
    """{camera angle: visible area in mm2 on a 1 m figure, points} of what was hidden at rest: rays from points on each face to eight cameras."""
    if not HIDDEN: return {}
    T = scene_tree(); out = {}; D_ = [ray_dir(a, e) for a, e in CAMS]
    for n, faces in HIDDEN.items():
        V, _, _ = posed(bpy.data.objects[n]); c0, c1, c2, cz = (V[[f[i % len(f)] for f in faces]] for i in (0, 1, 2, -1)); AR = .5 * np.linalg.norm(np.cross(c2 - c0, cz - c1), axis=1) * 1e6; to = np.cross(c1 - c0, c2 - c0) @ np.array(D_).T > 0; cloth = cls.get(n) != 'skin'
        for j in np.flatnonzero(to.any(1)):
            P_ = V[faces[j]]; ar = AR[j]; pts = spread9(P_) if cloth else spread(P_)
            for (a, e), d, on in zip(CAMS, D_, to[j]):
                if not on: continue
                hit = [p for p in pts if T.ray_cast(Vector(p) + d * .0006, d, 3.)[0] is None]
                if hit and OPEN and not cloth: hit = [p for p in hit if any(h[0] is not None and (Vector(p) - h[0]).dot(h[1]) > .0012 for h in (tree(g).find_nearest(Vector(p), .04) for g in OPEN))]      # through a slit one may look in: a fault is only the leg that has come out through the cloth
                if hit and cloth: hit = [p for p in hit if any(h[0] is not None and (Vector(p) - h[0]).dot(h[1]) > .0002 and not near_rim(g, h[0], .006) for g in GARMENT if cls[g.name] == 'skirt' for h in [tree(g).find_nearest(Vector(p), .03)])]      # beside a slit the robe may show more than at rest
                if hit: r = out.setdefault((a, n), [0., []]); r[0] += ar * len(hit) / len(pts); r[1] += hit
    return {k: v for k, v in out.items() if v[0] >= 25. * BIG ** 2}

FACES = {}; FBASE = {}; SEEN = {}
CAMS = [(0, 0), (35, 8), (90, 0), (145, 8), (180, 0), (-35, 8), (-90, 0), (-145, 8)]
def visible(pts, out=None):
    """The points some camera can see: a ray toward the camera from just in front of the point meets nothing (hair,
    a sleeve, another garment). Built once a frame over every shown mesh. out: seen from this side alone (a normal for each point)."""
    import math as m
    f = (arm.animation_data.action.name if arm.animation_data and arm.animation_data.action else None, sc.frame_current)
    if SEEN.get('f') != f:
        Vs, Fs, off = [], [], 0; own = []
        for o in meshes:
            if o.hide_render: continue
            V, _, F = posed(o); Vs.append(V); own += [(o.name, k) for k in range(len(F))]; Fs += [tuple(i + off for i in fc) for fc in F]; off += len(V)
        SEEN.clear(); SEEN['f'] = f; SEEN['t'] = BVHTree.FromPolygons(np.vstack(Vs).tolist(), Fs); SEEN['of'] = own
    T = SEEN['t']; dirs = [Vector((m.sin(m.radians(a)) * m.cos(m.radians(e)), -m.cos(m.radians(a)) * m.cos(m.radians(e)), m.sin(m.radians(e)))) for a, e in CAMS]
    return [p for i, p in enumerate(pts) if any((out is None or d.dot(out[i]) > .1) and T.ray_cast(Vector(p) + d * .0006, d, 3.)[0] is None for d in dirs)]   # 0.6 mm: the next layer of a pleat may be that close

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
BARE = {}
def bare():
    """Her trunk's own skin where it is now (soft.trunk): (tree, which of its faces are clear of neck and armholes)."""
    o = bpy.data.objects.get('body')
    if o is None: return None
    if 'F' not in BARE: BARE['F'], BARE['ok'] = soft.trunk(o)
    k = (arm.animation_data.action.name if arm.animation_data and arm.animation_data.action else None, sc.frame_current)
    if BARE.get('k') != k: BARE['k'] = k; BARE['t'] = BVHTree.FromPolygons(posed(o)[0].tolist(), BARE['F'])
    return BARE['t'], BARE['ok']
def in_skin(p, far=.06):
    """How deep this point is under the skin of her trunk (0: outside, or too near an armhole to say)."""
    T = bare(); h = T[0].find_nearest(Vector(p), far) if T else (None,); return max(0., -(Vector(p) - h[0]).dot(h[1])) if h[0] is not None and T[1][h[2]] else 0.
TRUNKS = [o for o in meshes if cls.get(o.name) in ('cloth', 'band', 'skirt') and o.name not in (info.get('mantle') or {}).get('parts', ()) and max(o.dimensions) >= .1]; LOOSE = [o for o in meshes if cls.get(o.name) == 'sleeve' and judged(o.name)]; THRU = {}
def deep_in(rest=False):
    """{sleeve: (share of its surface inside the trunk's clothes, how deep, the points)}: a point is inside when the nearest cloth's outside looks away from it
    and a level ray outward meets that cloth again; or under her bare skin. What already was inside at rest (the armhole) does not count."""
    out = {}; T = {g.name: tree(g) for g in TRUNKS}; ctr = arm.matrix_world @ P['hips'].head
    for o in LOOSE:
        V = posed(o)[0]; k = np.arange(0, len(V), max(1, len(V) // 400)); bad = {}
        for i in k:
            p = Vector(V[i]); best = in_skin(p)
            for t in T.values():
                h = t.find_nearest(p, .06)
                if h[0] is None or (p - h[0]).dot(h[1]) >= 0: continue
                u = Vector((p.x - ctr.x, p.y - ctr.y, 0)); u = u.normalized() if u.length > 1e-6 else Vector((0, -1, 0)); r = t.ray_cast(p + u * 1e-4, u, .2)
                if r[0] is not None and r[1].dot(u) > 0: best = max(best, h[3])
            if best > .004: bad[int(i)] = best
        if rest:
            THRU[o.name] = set(bad)
            if o.name not in (info.get('sheets') or {}): THRU[o.name] |= {int(i) for i in k if any(t.find_nearest(Vector(V[i]), .02)[0] is not None for t in T.values())}      # a tight sleeve's edge lies under the jacket it is sewn to, a little more or less of it as she lifts the arm
            continue
        bad = {i: d for i, d in bad.items() if i not in THRU.get(o.name, ())}; seen = [i for i in bad]
        if bad: out[o.name] = (len(bad) / len(k), max(bad.values()), V[seen])
    return out

TUBES = {n: sh for n, sh in SHEETS.items() if sh['tube']}                  # sleeves round the arm; cloth without an armhole (a shawl over the arms) has no inside to look into, and lies as it was laid
def hanging():
    """Degrees between straight down and the line from the open edge's top (on the arm) to its lowest corner, for each wide sleeve."""
    out = {}
    for n, sh in TUBES.items(): V = posed(bpy.data.objects[n])[0]; d = V[sh['corner']] - V[sh['cuff']]; out[n] = math.degrees(math.acos(max(-1., min(1., -d[2] / max(np.linalg.norm(d), 1e-6)))))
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

def round_arm(T, p, sd):
    """Is the sleeve still round the arm at this point of skin? From the arm's axis beside it, eight ways out: most must meet cloth. A wide sleeve slides down a raised arm and leaves it bare: no fault."""
    up, lo = P[sd + 'UpperArm'], P[sd + 'LowerArm']; best = None
    for a, b in ((up.head, up.tail), (lo.head, lo.tail)):
        d = b - a; t = max(0., min(1., (p - a).dot(d) / d.length_squared)); c = a + d * t
        if best is None or (p - c).length < best[0]: best = ((p - c).length, c, d.normalized())
    _, c, d = best; u = d.orthogonal().normalized(); w = d.cross(u); return sum(T.ray_cast(c, u * math.cos(k * math.pi / 4) + w * math.sin(k * math.pi / 4), .2)[0] is not None for k in range(8)) >= 6

HEM = {}; HEMS = {}
def at_hem(g, v, r=.025):
    """Skin this near a wide sleeve's open edge may show."""
    if g not in HEM: m = info['sheets'][g]['cloth']; Q = info['sheets'][g]['quads']; HEM[g] = sorted({i for L in C.sleeve.loops_of(Q) if not set(L) & set(info['sheets'][g]['pins']) for i in L}) or [info['sheets'][g]['corner']]
    return np.linalg.norm(posed(bpy.data.objects[g])[0][HEM[g]] - np.array(v), axis=1).min() < r

def out_of_sleeve():
    """{sleeve: arm skin that had it over itself, has come out through it, and can be seen}."""
    T = {g.name: tree(g) for g in GARMENT if cls.get(g.name) in ('sleeve', 'cloth')}; out = {}; loose = info.get('sheets') or {}; bad = {}
    for n, rows in SLV.items():
        V, N, _ = posed(bpy.data.objects[n])
        for i, g in rows:
            if not judged(g) or over(T[g], V[i], N[i]) or any(over(t, V[i], N[i]) for t in T.values()): continue      # at the armhole the robe may take over
            if g not in loose or not at_hem(g, V[i]) and round_arm(T[g], Vector(V[i]), loose[g]['side']): bad.setdefault(g, []).append(V[i])
    for g, v in bad.items():
        if len(v) >= 2: v = visible(v)
        if len(v) >= 2 and g in TUBES:                                   # a short wide sleeve is open to the shoulder: the arm one sees through its open edge is where it belongs
            X = np.array(v); W = posed(bpy.data.objects[g])[0]; on = np.zeros(len(X), bool)
            for a, e in CAMS:
                d = ray_dir(a, e); k = np.flatnonzero([not on[i] and SEEN['t'].ray_cast(Vector(p) + d * .0006, d, 3.)[0] is None for i, p in enumerate(X)])
                if len(k): on[k[~in_mouth(g, W, d, X[k])]] = True
            v = X[on]
        if len(v) >= 2: out[g] = np.array(v)
    return out

CROSS = {}; LIMB = {}; DEEP_ = {}
def limb_of(o):
    """What of her each point of skin is: ('left', 'thumb'), ('right', 'forearm') ..."""
    if o.name not in LIMB:
        gi = {g.index: g.name for g in o.vertex_groups}; out = []
        for v in o.data.vertices:
            b = gi[max(v.groups, key=lambda x: x.weight).group] if v.groups else ''; k = next((w for q, w in (('Thumb', 'thumb'), ('Index', 'fingers'), ('Middle', 'fingers'), ('Ring', 'fingers'), ('Little', 'fingers'), ('Hand', 'hand'), ('LowerArm', 'forearm'), ('Forearm', 'forearm'), ('Elbow', 'elbow'), ('UpperArm', 'upper arm'), ('Shoulder', 'shoulder')) if q in b), None)
            out.append((('left' if b.startswith('left') else 'right') if k else '', k or 'body'))
        LIMB[o.name] = out
    return LIMB[o.name]

def pierced(rest=False):
    """{sleeve: [(point, what of her, the cloth's normal there)]}: where edges of skin cross the cloth of a wide sleeve and a camera sees it, or edges of the cloth the skin (a forearm's are long); not within 4 mm of its
    open edge, nor deep inside by the shoulder (sleeve.DEEP: nobody looks there; its own upper arm lies there in the tucks, `out_of_sleeve` judges that), nor where they cross as modelled."""
    from scipy.spatial import cKDTree
    out = {}
    for g, sh in SHEETS.items():
        if not judged(g): continue
        ob = bpy.data.objects[g]; V, _, F = posed(ob); m = sh['cloth']; F = F[ob.get('lined', 0):]; lo, hi = V[:m].min(0), V[:m].max(0); T = tree(ob); hits = []
        for o in meshes:
            if cls.get(o.name) != 'skin' or o.hide_render: continue
            W, _, Fo = posed(o)
            if (W.min(0) > hi).any() or (W.max(0) < lo).any(): continue
            both = tree(o).overlap(T); edges = lambda F, K: {(min(a, b), max(a, b)) for k in K for a, b in zip(F[k], F[k][1:] + F[k][:1])}
            for i, j in edges(Fo, {k for k, _ in both}):
                p = Vector(W[i]); d = Vector(W[j]) - p; l = d.length; h = T.ray_cast(p, d / l, l) if l > 1e-6 else (None,)
                if h[0] is not None: hits.append((h[0], limb_of(o)[i if d.dot(h[1]) < 0 else j], h[1], h[2]))      # (of an edge the end that is out)
            for i, j in edges(F, {k for _, k in both}):
                p = Vector(V[i]); d = Vector(V[j]) - p; l = d.length; h = tree(o).ray_cast(p, d / l, l) if l > 1e-6 else (None,)
                if h[0] is not None: k = T.find_nearest(h[0]); hits.append((h[0], limb_of(o)[Fo[h[2]][0]], k[1], k[2]))
        if rest: CROSS[g] = {h[3] for h in hits}; continue
        if g not in DEEP_: DEEP_[g] = C.sleeve.Cloth(np.array([v.co for v in ob.data.vertices])[:m], [list(f) for f in sh['quads']], np.array(sh['pins'], int)).along if sh['tube'] else np.ones(m)
        hits = [h for h in hits if h[1] != (sh['side'], 'upper arm') and h[3] not in CROSS.get(g, ()) and DEEP_[g][[i for i in F[h[3]] if i < m]].min(initial=9.) > C.sleeve.DEEP * np.percentile(DEEP_[g], 98)]
        if len(hits) < 3: continue
        if g not in HEMS: pin = set(sh['pins']); HEMS[g] = np.array([(a, b) for L in C.sleeve.loops_of(sh['quads']) for a, b in zip(L, L[1:] + L[:1]) if not (a in pin and b in pin)]).reshape(-1, 2)
        E = HEMS[g]; far = cKDTree(np.vstack([V[E[:, 0]] * (1 - t) + V[E[:, 1]] * t for t in (0, .25, .5, .75)])).query(np.array([h[0] for h in hits]))[0] > .004 if len(E) else np.ones(len(hits), bool)
        hits = [h for h, k in zip(hits, far) if k and visible([h[0]], [h[2]])]; X = np.array([h[0] for h in hits]).reshape(-1, 3)
        if len(hits) >= 3 and np.linalg.norm(X.max(0) - X.min(0)) >= .01: out[g] = [h[:3] for h in hits]
    return out

def pierce_words(name, g, fr):
    """The frames in which skin goes through sleeve g, as faults (longer than three frames) and notes: what of her, through which wall, and what to do. fr: [(frame, hits, walls)]"""
    from collections import Counter
    runs = []; faults, notes = [], []
    for x in fr: runs[-1].append(x) if runs and x[0] - runs[-1][-1][0] <= 3 else runs.append([x])
    for r in runs:
        who = Counter(h[1] for x in r for h in x[1]); (sd, k), _ = who.most_common(1)[0]; also = [q for q, n in who.most_common(3)[1:] if n > .25 * who[(sd, k)]]; wall = Counter(w for x in r for w in x[2]).most_common(1)[0][0]; top = max(r, key=lambda x: len(x[1]))[0]; a, b = r[0][0], r[-1][0]
        what = ' and '.join(f'{q[0]} {q[1]}'.strip() for q in [(sd, k)] + also); own = sd == SHEETS[g]['side']; t = f'{name}: the {what} {"come" if also or k == "fingers" else "comes"} through the {wall} of {g}{"" if own else " from outside"}, frames {a}-{b} ({len(r)} frames), worst at {top}'
        if len(r) <= 3: notes.append(t + ': too short to count'); continue
        faults.append(('sleeve', t + (f': turn or shift that {"hand" if k in ("thumb", "fingers", "hand") else "arm"} away from the cloth there (facing, aim, crook), or let the sleeve fall another way (moves.sleeve take=1)' if own else ': lay that hand on the sleeve, not in it (offset)'), [x[0] for x in r]))
    return faults, notes

def wall_of(n, g):
    """Which wall of sleeve g looks this way, as seen from her."""
    d = (arm.matrix_world.to_3x3() @ P['hips'].matrix.to_3x3() @ B_('hips').matrix_local.to_3x3().inverted()).inverted() @ n; k = max(range(3), key=lambda i: abs(d[i])); return (('inner side', 'outer side') if k == 0 else ('front', 'back') if k == 1 else ('underside', 'top'))[int(d[k] * (-1 if k == 0 and SHEETS[g]['side'] == 'right' else 1) > 0)]

ARMV = {}; SOLID = [o for o in meshes if cls.get(o.name) in ('cloth', 'skirt', 'band', 'head') and max(o.dimensions) > .12 and o.name not in (info.get('mantle') or {}).get('parts', ())]      # a cape or a wide collar lies on her arms: under it an arm is where it belongs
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
            d = [(Vector(V[idx[k]]) - r[0]).dot(r[1]) for r in (tree(g).find_nearest(Vector(V[idx[k]]), .06) for g in SOLID) if r[0] is not None]; pen[k] = max(-min(d, default=0.), in_skin(V[idx[k]])); m[k] = pen[k] > .004
        if m.sum() >= 3: out[n] = (V[idx[m]], float(pen[m].max()))
    return out

EDGES = {o.name: np.array([e.vertices for e in o.data.edges]) for o in CHECKED + [o for o in meshes if cls.get(o.name) in ('sleeve', 'hair')] if judged(o.name)}
REST = {}; HID_E = {}
def hidden_edges():
    """Skin under a sleeve follows the sleeve (rig.py under): its stretch is nobody's concern."""
    for n, rows in SLV.items():
        s_ = {i for i, _ in rows}
        if n in EDGES: HID_E[n] = np.array([a in s_ or b in s_ for a, b in EDGES[n]])

def lining_edges():
    """Nor is a sleeve's lining: the edges whose faces look at another wall of the same sleeve."""
    for o in LOOSE:
        V, _, F = posed(o); T = tree(o); ext = set()
        for p in o.data.polygons:
            c = V[list(p.vertices)].mean(0); n = p.normal
            if T.ray_cast(Vector(c) + n * 2e-4, n, .25)[0] is None: ext |= set(p.vertices)
        HID_E[o.name] = np.array([a not in ext or b not in ext for a, b in EDGES[o.name]]); sh = (info.get('sheets') or {}).get(o.name)
        if sh:                                                           # a wide sleeve: the cloth layer only, and not the ring by the armhole, crushed in the armpit where nobody looks
            K = C.sleeve.Cloth(V[:sh['cloth']], [list(f) for f in sh['quads']], np.array(sh['pins'], int)); m = sh['cloth']; HID_E[o.name] = np.array([a >= m or b >= m or min(K.along[a], K.along[b]) < .03 for a, b in EDGES[o.name]])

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
        s = np.array(s); med = np.median(s) + 1.5; lim = np.full(len(s), 20.); sd = 'L' if b.startswith('left') else 'R'
        if any(k in b for k in ('Leg', 'Foot', 'Toes', 'Knee')) and D[0].get('down'):      # a leg may snap just as its foot leaves or meets the ground, and in the air
            for i in range(len(s)):
                if not all(D[k % n]['down'][sd] for k in range(i - 2, i + 4)): lim[i] = 26.
        for m in J.get('marks', []):                                      # 140 degrees in five frames, eased, is 52 in the fastest
            if m['name'] == 'hit': i = np.arange(len(s)); lim[(i > m['frame'] - 15) & (i < m['frame'] + 8)] = 55. if any(k in b for k in ('Arm', 'Hand', 'Shoulder', 'Elbow')) else 30.
        for i in np.where((s > lim) & (s > 3.5 * med))[0]:
            faults.append(('pops', f'{name}: {b} jumps {s[i]:.0f} deg between frames {i + 1} and {(i + 1) % n + 1} (its usual pace {med:.1f})', [int(i) + 1])); break
    faults += armfacts.faults(name, C.B, D, info, J.get('film')); fixes = [max(d['fix'].values()) for d in D]
    if max(fixes) > 20: notes.append(f'the arm solve moved an arm up to {max(fixes):.0f} deg (frames {[d["frame"] for d, f in zip(D, fixes) if f > 20][:6]}): key that arm further from the body so the solve does not decide the pose')
    sv = lambda b: np.array(sp.get(b, [0]))
    hp, hd = sv('hips') + sv('spine') + sv('chest'), sv('head') + sv('neck')
    if len(hp) > 8 and hp.std() > 0 and hd.std() > 0:
        lags = range(0, 6); cc = [np.corrcoef(np.roll(hp, l), hd)[0, 1] for l in lags]; notes.append(f'head follows the body {int(np.argmax(cc))} frames late (overlap; 0 reads stiff, 2-4 is usual)')
    S = sum(np.array(sp[b]) for b in bones if not any(k in b for k in ('Leg', 'Foot', 'Toes', 'Knee', 'Helper', 'Twist'))); S = np.convolve(np.pad(S, 2, mode='edge'), np.ones(5) / 5, 'valid'); on = np.flatnonzero(np.r_[True, S > 1.2, True]); gap = np.diff(on) - 1; i = int(gap.argmax())
    if gap[i] >= 20: notes.append(f'she stands like a photograph in frames {on[i] + 1}-{on[i] + gap[i]} (trunk, head and arms turn by less than 1.2 degrees a frame, all together): end the clip before (end=), or give the hold a breath (moves.breathe(c))')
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

def framing(J):
    """The middle's height and the width of a clip's whole-figure pictures, one for all its frames: a racket swung high in a leap stays in the picture."""
    t = max(d.get('top', 0) for d in J['data']) + .07; w = max(1.4, t + .16); return (.5, 1.4) if t < 1.2 else (t - w / 2, w)

def draw():
    """This process's share of the frames: every Nth, three views each."""
    stage()
    for name, J in AJ.items():
        use(name); n = J['frames'] + (0 if J['loop'] else 1); os.makedirs(f'{OUT}/anim/{name}', exist_ok=True); sc.frame_set(2); high, wide = framing(J)
        for f in [f for f in range(1, n + 1) if f % DRAW[1] == DRAW[0]]:
            sc.frame_set(f); bpy.context.view_layer.update(); c = Vector(J['data'][f - 1]['root']); c = Vector((c.x, c.y, .5))
            near = [c.x, c.y, J['data'][f - 1]['root'][2] + (.68 - C.B['hips'].head_local.z if TALL else .11), .66]; at = lambda v: f'{OUT}/anim/{name}/{v}_{f:04d}.png'
            shots.many({at(v): (a, [c.x, c.y, high, wide]) for v, a in VIEW3.items()} | {at(v): (a, near) for v, a in CLOSE.items() if v != 'e' or f in {round(1 + i * (n - 1) / 11) for i in range(12)}}, 520)      # close to: both sides in every frame (CLIP_close.mp4: what flickers is small), dead ahead for the sheet

CLOTH = {}
def drawn(p, d, part, skip=8):
    """What one sees at a point, looking along -d: the first surface that is drawn there. A wide sleeve is one-sided: its backs are not. -> (object's name, its face) or None (nothing: the background)"""
    T, own = SEEN['t'], SEEN['of']; q = Vector(p) + d * 3.
    for _ in range(skip):
        h = T.ray_cast(q, -d, 6.)
        if h[0] is None: return None
        o, f = own[h[2]]
        if o not in TUBES or h[1].dot(d) > 0: return o, f
        q = h[0] - d * 1e-5
    return None

MOUTH = {}; SHOWS = 1.5e-4                                                 # lining outside: so much of it in one patch, square body heights as the camera sees it, is a fault (40 pixels, 6 x 7, of a figure 520 high)
def in_mouth(n, V, d, Q, behind=False):
    """Which of the points Q (lining, or the arm), all of which show from direction d, one sees through the sleeve's open edge. As the camera has it, the edge goes round such a point; one it does not go round lies outside: its wall has come out
    through another. (An edge folded over itself may go round it once each way: then what is spanned by the edge lies in front of it.) Within 3 mm of the edge it counts as in.
    behind: only what lies behind the opening, seen through it."""
    if n not in MOUTH: pin = set(TUBES[n]['pins']); MOUTH[n] = [L for L in C.sleeve.loops_of(TUBES[n]['quads']) if not set(L) & pin]
    r = Vector((0, 0, 1)).cross(d).normalized(); B = np.array([r, d.cross(r)]).T; q = Q @ B; turns = np.zeros(len(Q), int); near = np.full(len(Q), 9.); front = np.zeros(len(Q), bool)
    for L in MOUTH[n]:
        P_ = V[L]; a = (P_ @ B)[None] - q[:, None]; b = np.roll(a, -1, 1); e = b - a; x = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]; up, dn = (a[..., 1] <= 0) & (b[..., 1] > 0) & (x > 0), (a[..., 1] > 0) & (b[..., 1] <= 0) & (x < 0); turns += up.sum(1) - dn.sum(1)
        near = np.minimum(near, np.linalg.norm(a + e * np.clip(-(a * e).sum(2) / np.maximum((e * e).sum(2), 1e-12), 0, 1)[..., None], axis=2).min(1)); T = BVHTree.FromPolygons(P_.tolist() + [P_.mean(0).tolist()], [(i, (i + 1) % len(L), len(L)) for i in range(len(L))])
        front |= np.array([T.ray_cast(Vector(p), d, 3.)[0] is not None for p in Q])
    return front & (turns != 0) & (near > .003) if behind else (turns != 0) | front | (near < .003)

def patch(X, A):
    """The largest patch among points that show, each standing for an area: (its area, its points)."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    k = cKDTree(X).query_pairs(.009, output_type='ndarray'); lab = connected_components(coo_matrix((np.ones(len(k)), (k[:, 0], k[:, 1])), shape=(len(X),) * 2), directed=False)[1]; w = np.bincount(lab, A); i = int(w.argmax()); return w[i], X[lab == i]

def see_through():
    """Where one can look through a wide sleeve (its material is one-sided: the back of cloth or lining is not drawn). From each camera, at places where the cloth shows its back: there must be lining, or
    more of the sleeve, or the arm in it; never her clothes, her hair or the air behind. And lining shows through the open edge only: a patch of it anywhere else is a wall that has come out through another."""
    out = {}; TUCK.clear(); dirs = [Vector((math.sin(math.radians(a)) * math.cos(math.radians(e)), -math.cos(math.radians(a)) * math.cos(math.radians(e)), math.sin(math.radians(e)))) for a, e in CAMS]; visible([])
    for n, sh in [q for q in TUBES.items() if judged(q[0])]:
        o = bpy.data.objects[n]; m = sh['cloth']; W = np.array(posed(o)[0]); V = W[:m]
        if n not in CLOTH:
            K = C.sleeve.Cloth(np.array([v.co for v in o.data.vertices])[:m], [list(f) for f in sh['quads']], np.array(sh['pins'], int)); I = np.array([p.vertices[:] for p in o.data.polygons if min(p.vertices) >= m], int).reshape(-1, 3); R_ = np.array([v.co for v in o.data.vertices])[:m]
            CLOTH[n] = K, I[~C.sleeve.plain(R_, I - m, K.along, np.percentile(K.along, 98), sh.get('tuck', 0))]      # the lining that is painted as such
        K, I = CLOTH[n]; fc = V[K.F].mean(1); fn = np.cross(V[K.F[:, 2]] - V[K.F[:, 0]], V[K.F[:, 3]] - V[K.F[:, 1]]); fa = np.linalg.norm(fn, axis=1) / 2; fn = C.sleeve.nrm(fn); deep = K.along[K.F].min(1); bad = []
        T_ = W[I]; mid = (T_ + np.roll(T_, -1, 1)) / 2; T_ = np.concatenate([np.stack([T_[:, i], mid[:, i], mid[:, i - 1]], 1) for i in range(3)] + [mid]); ln = np.cross(T_[:, 1] - T_[:, 0], T_[:, 2] - T_[:, 0]) / 2; lc = T_.mean(1)      # each of its triangles in four
        for d in dirs:
            look = fn @ np.array(d); one = []
            for i in np.flatnonzero((look < -.3) & (deep > .02)):         # the cloth's back: what shows here?
                s_ = drawn(fc[i], d, n)
                if s_ is None or not (s_[0] == n or cls.get(s_[0]) == 'skin'):
                    h = SEEN['t'].ray_cast(Vector(fc[i]) + d * .0004, d, 3.)          # in front of it nothing else, or it does not matter
                    if h[0] is None: one.append(Vector(fc[i]))
            if len(one) >= 6: bad += one                                # a hole one sees is several faces wide from one place; a single one is a silhouette
            ar = ln @ np.array(d); k = np.flatnonzero(ar > 0); k = k[[clear_to(lc[i], d) for i in k]] if len(k) else k; k = k[~in_mouth(n, V, d, lc[k])] if len(k) else k
            if len(k):
                w, X = patch(lc[k], ar[k]); SIZE[n] = max(SIZE.get(n, 0.), w)
                if w >= SHOWS: bad += [Vector(x) for x in X]
            ar = fn @ np.array(d) * fa; k = np.flatnonzero(ar > 0); k = k[in_mouth(n, V, d, fc[k], True)] if len(k) else k; k = k[[clear_to(fc[i], d) for i in k]] if len(k) else k      # the cloth's own outside in there: the wall by her side has folded into the mouth
            if len(k):
                TUCK[n] = max(TUCK.get(n, 0.), patch(fc[k], ar[k])[0])
        if bad: out[n] = np.array(bad)
    return out

SIZE = {}; TUCK = {}; TUCKED = 3.2e-4                                    # a note, no gate: clips nobody minded have up to 3.0 of it (the best under 1.7), a short sleeve that puckers 3.4 to 4.1
def clear_to(p, d):
    """Does the camera see this point? What a one-sided sleeve turns its back to it with is not in the way."""
    T, own = SEEN['t'], SEEN['of']; q = Vector(p) + d * 2e-5
    for _ in range(8):
        h = T.ray_cast(q, d, 3.)
        if h[0] is None: return True
        if own[h[2]][0] not in TUBES or h[1].dot(d) > 0: return False
        q = h[0] + d * 1e-5
    return False

def rest_lean(n):
    """How far from straight down it was modelled (a shawl spread over the arms is not a bag)."""
    sh = info['sheets'][n]; V = bpy.data.objects[n].data.vertices; d = np.array(V[sh['corner']].co - V[sh['cuff']].co); return math.degrees(math.acos(max(-1., min(1., -d[2] / max(np.linalg.norm(d), 1e-6)))))

def run():
    stage(); use(None); bpy.context.view_layer.update()
    for n, E in EDGES.items():
        V, _, _ = posed(bpy.data.objects[n]); REST[n] = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) if len(E) else np.zeros(0)
    # MQ_LIGHT: a candidate of vary.py differs in an arm: what the robe and the skirt cover is as it was, only sleeves, hands and flicker are looked at
    REST_ = not (LIGHT or ONLY); cov = coverage() if REST_ else {}; REST_ and hidden_at_rest(); in_sleeve(); hidden_edges(); lining_edges(); base = {} if ONLY else arm_verts(); ME = sys.modules['__main__']; TR = None if ONLY else crossed.Trims(ME); TR and TR.now(True); HE = crossed.Hems(ME) if REST_ else None; deep_in(True); pierced(True); report = []; gates = {}; LAST = {}; SL = {n: sh for n, sh in SHEETS.items() if judged(n)}
    HAIR = [o for o in meshes if cls.get(o.name) == 'hair' and any(g.name.startswith('hair') for g in o.vertex_groups)] if REST_ else []; ON = lies.Trunk(arm, info, meshes, min(v.co.z for o in HAIR for v in o.data.vertices) - .1) if HAIR else None; LAY = lies.Watch(ON, HAIR) if ON and ON.F else None
    if WITH: fall.put(arm, WS, WANT[0], WITH)
    def half(f, fn, *a):
        if f % (3 if DRAFT else 2 if LIGHT else 1) == 1 % (3 if DRAFT else 2 if LIGHT else 1) or fn not in LAST: LAST[fn] = fn(*a)      # every other frame will do for a candidate, every third for a draft
        return LAST[fn]
    for name, J in AJ.items():
        if WANT and name not in WANT: continue
        use(name); FL = flicker.Flicker(sys.modules['__main__']); FL.frame = framing(J); n = J['frames'] + (0 if J['loop'] else 1); D = J['data']; os.makedirs(f'{OUT}/anim/{name}', exist_ok=True)
        faults, notes = motion_checks(name, J); per = {}; worst = []; tips = []; lay = []; tucked = {}; TUCK.clear()
        for f in range(1, n + 1):
            sc.frame_set(f); bpy.context.view_layer.update(); pts = []
            if f == 1: sc.frame_set(2); sc.frame_set(1); bpy.context.view_layer.update()   # a fresh action evaluates late once
            for part, bad in list(half(f, exposed, cov).items()) + list(half(f, crossings, cov).items()) if cov else []:
                per.setdefault(('covered', part), []).append(f)
            for g in [g for g in GARMENT + SHOES if judged(g.name)]:
                z = posed(g)[0][:, 2]; below = z < -.006
                if below.sum() >= 3: per.setdefault(('floor', g.name), []).append((f, float(-z.min()))); pts += list(posed(g)[0][below])
            for part, bad in half(f, out_of_sleeve).items() if LOOSE else []: per.setdefault(('sleeve', part), []).append((f, len(bad))); pts += list(bad)
            for part, bad in half(f, pierced).items() if SL else []: per.setdefault(('pierce', part), []).append((f, bad, [wall_of(h[2], part) for h in bad])); pts += [h[0] for h in bad]
            for part, (sh_, dp, bad) in half(f, deep_in).items():
                if sh_ > .03 or dp > .02 and len(bad) > 2: per.setdefault(('through', part), []).append((f, sh_, dp)); pts += list(bad)
            for part, bad in half(f, see_through).items() if SL else []: per.setdefault(('lining', part), []).append((f, len(bad))); pts += list(bad)
            for part, a_ in TUCK.items():
                if a_ >= TUCKED: tucked.setdefault(part, []).append((a_, f))
            for part, a_ in [q for q in hanging().items() if judged(q[0])]:
                if a_ > max(105, rest_lean(part) + 60): per.setdefault(('hang', part), []).append((f, a_))
            for (a, part), (ar, bad) in half(f, seen_now).items(): per.setdefault(('seen', f'{part} from {a} deg'), []).append((f, ar)); pts += bad
            for part, (bad, pen) in inside(base).items() if not ONLY else []:
                per.setdefault(('inside', part), []).append((f, pen)); pts += list(bad)
            for (sd_, part), hit in half(f, TR.now).items() if TR else []: per.setdefault(('trim', sd_, part), []).append((f, hit)); pts += [h[0] for h in hit]
            for part, (dp, at_) in half(f, HE.now).items() if HE else []: per.setdefault(('hem', part), []).append((f, dp)); pts += list(at_)
            st = stretch()
            for part, r in st.items():
                sk_ = cls.get(part) == 'skirt'; lim = (3.1 if part in (info.get('sheets') or {}) else 2.6) if not sk_ else 4.2 if posed(bpy.data.objects[part])[0][:, 2].min() < .02 else 3.2      # a skirt parts over the legs, and spreads where it lies on the floor
                if r > lim: per.setdefault(('stretch', part), []).append((f, r))   # a skirt on columns: 3.2
            for h_, (cut, at_, bad) in prop.cuts(sys.modules['__main__']).items() if not ONLY else []:
                if cut > .018: per.setdefault(('held', h_, at_), []).append((f, cut)); pts += bad
            for h_, m_ in prop.grasp(sys.modules['__main__']).items() if not ONLY else []: per.setdefault(('grasp' if m_[0] != '~' else 'loose', h_, m_), []).append(f)
            FL.look()
            if LAY: ON.pose(); lay.append(LAY.look({o.name: posed(o)[0] for o in HAIR}))
            if not ONLY: FL.snap()
            tips.append([[list(Vector(posed(bpy.data.objects[n_])[0][i_]) - P['upperChest'].head) for i_ in sh['watch']] + [list(P[sh['side'] + 'LowerArm'].tail - P['upperChest'].head)] for n_, sh in SL.items()])
            worst.append((len(pts), f, pts))
            c = Vector(D[f - 1]['root']); c = Vector((c.x, c.y, .5))
        if tips and tips[0]:                                               # cloth moves smoothly: no point of a sleeve changes its pace in one frame by far more than it usually does or the arm just did, the loop's seam included
            m_ = max(len(q) for q in tips[0]); X = np.array([[q[:-1] + [q[0]] * (m_ - len(q)) + q[-1:] for q in t] for t in tips + (tips[:2] if J['loop'] else [])]) * 1000;      # two sleeves need not have as many points
            ac = np.linalg.norm(np.diff(X, 2, axis=0), axis=3); hand = ac[..., -1:]; hand = np.max([np.roll(hand, j, 0) for j in (-1, 0, 1, 2)], 0); ac = ac[..., :-1]; ty = np.median(ac, 0) + 1.
            for q_, p_ in enumerate(SL):
                over = np.where((ac[:, q_] > 22) & (ac[:, q_] > 2.2 * hand[:, q_]) & (ac[:, q_] > 5 * ty[q_]), ac[:, q_], 0); i, k = np.unravel_index(int(over.argmax()), over.shape)
                if over[i, k] > 0: faults.append(('pops', f'{name}: {p_} jerks between frames {i + 1} and {(i + 2) % n + 1} ({over[i, k]:.0f} mm a frame faster; usually {ty[q_, k]:.0f})', [i + 1]))
            notes.append('sleeves change pace by at most ' + ', '.join(f'{ac[:, q_].max():.0f} mm a frame ({p_}; the hand {hand[:, q_].max():.0f})' for q_, p_ in enumerate(SL)))
        if ONLY:                                                         # a take with a fault is taken again whatever flashes up in it
            if any(ONLY in f[1] for f in faults) or any(len(v) > dict(lining=2, hang=10, pierce=3).get(k[0], 0) for k, v in per.items()): FL.views = {}
            for f in range(1, n + 1) if FL.views else []: sc.frame_set(f); bpy.context.view_layer.update(); FL.snap()
        ff, fn, moments = FL.judge(J['loop'], [m['frame'] - 1 for m in J.get('marks', []) if m['name'] == 'hit']); faults += [('flicker', f'{name}: {t}', fr) for t, fr in ff]; notes += fn
        for t, fr, f, p_ in LAY.faults(lay) if LAY else []: faults.append(('hair', f'{name}: {t}', fr)); worst += [(1000, f, [p_])] if p_ is not None else []      # look_worst shows it from the side
        hits = [m['frame'] - 1 for m in J.get('marks', []) if m['name'] == 'hit'] if J.get('held') and not J['loop'] else []; hf, hn = FL.strike(hits); faults += [('hit', f'{name}: {t}', fr) for t, fr in hf]; notes += hn
        for (k, h_, x_), fr in [(k, v) for k, v in per.items() if len(k) == 3]:
            del per[(k, h_, x_)]
            if k == 'trim': who = [w for _, h in fr for _, w in h]; (faults.append if len(fr) > 2 else lambda q: notes.append(q[1] + ': too short to count'))(('inside', f'{name}: her {h_} {max(set(who), key=who.count)} goes through {x_}, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), worst at {max(fr, key=lambda q: len(q[1]))[0]}', [q[0] for q in fr])); continue
            if k == 'grasp': faults.append(('held', f'{name}: {h_}: {x_}, frames {fr[0]}-{fr[-1]} ({len(fr)} frames)', fr))
            elif k == 'loose': notes.append(f'{h_}: {x_[1:]}, frames {fr[0]}-{fr[-1]} ({len(fr)} frames)')
            else: faults.append(('held', f'{name}: {h_} cuts through {x_}, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), worst at {max(fr, key=lambda x: x[1])[0]}: {max(x[1] for x in fr) * 1000:.0f} mm of it', [x for x, _ in fr]))
        for part in [p_ for k, p_ in per if k == 'pierce']: a_, b_ = pierce_words(name, part, per.pop(('pierce', part))); faults += a_; notes += b_
        for (k, part), fr in per.items():
            if k == 'covered': faults.append(('covered', f'{name}: {part} shows through what covers it at rest, frames {fr[0]}-{fr[-1]} ({len(fr)} frames)', fr))
            if k == 'seen': faults.append(('seen', f'{name}: {part} (0 front, 90 her left) shows though it is hidden at rest, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), most at {max(fr, key=lambda x: x[1])[0]} ({max(p for _, p in fr):.0f} mm2)', [x for x, _ in fr]))
            if k == 'hem': (faults.append if len(fr) > 1 else lambda q: notes.append(q[1] + ': too short to count'))(('covered', f'{name}: a leg stands out through {part}, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), worst at {max(fr, key=lambda x: x[1])[0]}, up to {max(x[1] for x in fr) * 1000:.0f} mm', [x[0] for x in fr]))
            if k == 'floor': faults.append(('floor', f'{name}: {part} goes into the ground, frames {fr[0][0]}-{fr[-1][0]}, up to {max(p for _, p in fr) * 1000:.0f} mm', [x for x, _ in fr]))
            if k == 'sleeve': faults.append(('sleeve', f'{name}: the arm shows through {part}, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), worst at {max(fr, key=lambda x: x[1])[0]}', [x for x, _ in fr]))
            if k == 'lining' and len(fr) > 2: faults.append(('lining', f'{name}: one looks through {part}: her clothes or the air show where its lining should, or its lining shows outside, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), worst at {max(fr, key=lambda x: x[1])[0]}', [x for x, _ in fr]))
            if k == 'through': faults.append(('through', f'{name}: {part} passes through her, the robe, sash or skirt, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), worst at {max(fr, key=lambda x: x[1])[0]}: {max(x[1] for x in fr) * 100:.0f}% of it, up to {max(x[2] for x in fr) * 1000:.0f} mm deep', [x[0] for x in fr]))
            if k == 'hang' and len(fr) > 10: faults.append(('hang', f'{name}: {part} does not hang, frames {fr[0][0]}-{fr[-1][0]} ({len(fr)} frames), up to {max(x[1] for x in fr):.0f} deg off straight down', [x[0] for x in fr]))
            if k == 'inside': faults.append(('inside', f'{name}: {part} goes into the body or head, frames {fr[0][0]}-{fr[-1][0]}, up to {max(p for _, p in fr) * 1000:.0f} mm', [x for x, _ in fr]))
            if k == 'stretch': faults.append(('stretch', f'{name}: {part} stretches {max(r for _, r in fr):.1f}x, frames {fr[0][0]}-{fr[-1][0]}', [x for x, _ in fr]))
        notes += [f"{name}: in the mouth of {p_} one sees the sleeve's own outside: its wall beside her has folded in, {len(v)} frames, most at {max(v)[1]}. Look; more room under that arm (out), or another fall" for p_, v in tucked.items() if len(v) > 2]
        if ONLY: faults = [f for f in faults if ONLY in f[1]]
        json.dump(faults, open(f'{OUT}/anim/{TO or name}.faults.json', 'w'), default=int)
        if ONLY: return
        no = ('sleeve', 'lining', 'through', 'hang') if DRAFT and SHEETS else ()
        gates[name] = {k: sum(1 for f in faults if f[0] == k) == 0 for k in ('seen', 'covered', 'sleeve', 'lining', 'through', 'hang', 'hair', 'arm', 'inside', 'feet', 'floor', 'pops', 'flicker', 'stretch') + (('held',) if J.get('held') else ()) + (('hit',) if hits else ()) if k not in no}
        report += [f'## {name} ({J["frames"]} frames{", loop" if J["loop"] else ""}{": a DRAFT, no sleeve was laid or judged" if no else ": a draft" if DRAFT else ""})', ''] + [f'- FAIL {k}: {m}' for k, m, _ in faults] + [f'- note: {m}' for m in notes] + ['']
        worst.sort(key=lambda w: -w[0]); shots_w = []; w_ = set(); worst = [w for w in worst if not (w[1] in w_ or w_.add(w[1]))]      # a frame once: two locks at fault in the same one ended the check, and the clip was never filmed
        for k, (cnt, f, pts) in enumerate(worst[:3]):
            if cnt == 0 or DRAFT or LIGHT or TO: break                      # (a take of one sleeve is only scored)
            sc.frame_set(f); bpy.context.view_layer.update(); c = Vector(np.mean(pts, 0)); mk = marker_set(pts)
            for v in ([35, 8], [-35, 8], [90, 0]):
                pth = f'{OUT}/anim/w_{name}_{f:04d}_{v[0]}.png'; render(pth, v, 520, c, .32); shots_w.append(pth)
            for o in mk: bpy.data.objects.remove(o)
        if shots_w and not DRAFT: shots.sheet(f'{OUT}/look_worst_{name}.jpg', shots_w, cols=3, size='420x420', bg='#454f5c'); [os.remove(p) for p in shots_w]
        if FLAT: FL.sheet(name, moments); FL.tracks(name)
        print(f'CHECKED {name}: ' + ', '.join(f'{k} {"ok" if v else "FAIL"}' for k, v in gates[name].items()) + (f'. A draft: its sleeves are not laid yet ({", ".join(no)} not judged), nor is what flashes up in a picture' if no else ''))
    n_ = '+'.join(gates); open(f'{OUT}/anim/{n_}.md', 'w').write('\n'.join(report) + '\n')
    if not DRAFT: json.dump(gates, open(f'{OUT}/anim/{n_}.gates.json', 'w'), indent=1)      # a draft has no gates to show: nobody shall take it for a clip that passed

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
