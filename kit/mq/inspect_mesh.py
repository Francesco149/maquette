"""Everything ./mq check needs from the built model: renders, mesh faults, the face's depth profile, the bend test.
  blender -b --disable-autoexec -P mq/inspect_mesh.py -- WORKSPACE [model.blend]   -> out/check/*.png, out/check/mesh.json"""
import bpy, bmesh, sys, os, json, math
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import shots, faceform
a = sys.argv[sys.argv.index('--') + 1:]; WS = os.path.abspath(a[0]); src = a[1] if len(a) > 1 else WS + '/out/model.blend'
OUT = WS + '/out/check'; os.makedirs(OUT, exist_ok=True); task = json.load(open(WS + '/ref/task.json'))
info = json.load(open(WS + '/out/build.json')) if os.path.exists(WS + '/out/build.json') else {'joints': {}, 'face': None, 'parts': {}}
shots.load(src); ob = [o for o in bpy.data.objects if o.type == 'MESH']; rep = {'parts': {}, 'faults': []}
FULL = task.get('kind') == 'full'; QUICK = bool(os.environ.get('MQ_QUICK')); fault = lambda p, t, n=1: rep['faults'].append([p, t, n])

def mesh_faults():
    tris = 0
    for o in ob:
        bm = bmesh.new(); bm.from_mesh(o.data); kind = o.get('kind', 'solid'); n = o.name; nf = len(bm.faces)
        t = sum(len(f.verts) - 2 for f in bm.faces); tris += t * (o.get('face_mode') != 'swap'); q = sum(len(f.verts) == 4 for f in bm.faces); ng = sum(len(f.verts) > 4 for f in bm.faces)
        if ng: fault(n, 'ngons (more than 4 sides)', ng)
        if nf and q / nf < .9 and not task.get('tris_ok'): fault(n, f'only {q / nf:.0%} quads (need 90%)', nf - q)
        x = sum(len(e.link_faces) > 2 for e in bm.edges);  x and fault(n, 'edges shared by 3+ faces', x)
        x = sum(not v.link_faces for v in bm.verts); x and fault(n, 'loose vertices', x)
        size = max(o.dimensions) or 1
        tiny = 1e-9 * (min(1., (info['face'] or {'W': 1.})['W'] / .115) ** 2 if o.get('mat') in ('face', 'eye', 'mouth') else 1.); x = sum(f.calc_area() < tiny for f in bm.faces); x and fault(n, 'faces with no area', x)
        b = bm.copy(); k = len(b.verts); bmesh.ops.remove_doubles(b, verts=b.verts, dist=2e-5); x = k - len(b.verts); x and fault(n, 'vertices on top of each other (weld them)', x); b.free()
        x = sum(1 for e in bm.edges if len(e.link_faces) == 2 and not e.is_contiguous); x and fault(n, 'neighbouring faces wound opposite ways', x)
        x = sum(1 for f in bm.faces if len(f.verts) == 4 and (f.verts[0].co - f.verts[2].co).length > 0 and max(e.calc_length() for e in f.edges) / max(min(e.calc_length() for e in f.edges), 1e-9) > 14); x > max(6, nf * .08) and fault(n, 'needle faces (sides over 14:1)', x)
        fold = 0                                                        # a fold inside a smooth surface: crumpled geometry
        for e in bm.edges:
            if len(e.link_faces) == 2 and e.calc_face_angle(0) > math.radians(115): fold += 1
        if kind == 'solid' and not n.startswith('hair') and fold > max(4, len(bm.edges) * .04): fault(n, 'edges folded over 115 degrees', fold)
        if not o.data.uv_layers: fault(n, 'no UVs')
        hi = [v for v in bm.verts if len(v.link_edges) > 5]; len(hi) > max(2, nf * .03) and fault(n, 'poles with 6+ edges', len(hi))
        rep['parts'][n] = dict(tris=t, quads=q, faces=nf, islands=0); bm.free()
        if any(abs(s - 1) > 1e-4 for s in o.matrix_world.to_scale()) or any(abs(r) > 1e-4 for r in o.matrix_world.to_euler()): fault(n, 'transform not applied')
    rep['tris'] = tris

def cloud():
    """The surface for unseen.py: every triangle with its part and its place in the texture."""
    V, T, U, P, n = [], [], [], [], 0; ps = [o for o in ob if not o.get('held') and o.get('face_mode') != 'swap' and o.data.uv_layers]
    for i, o in enumerate(ps):
        m = o.data; m.calc_loop_triangles(); k = len(m.loop_triangles); v, t, l, u = np.empty(len(m.vertices) * 3), np.empty(k * 3, int), np.empty(k * 3, int), np.empty(len(m.loops) * 2)
        m.vertices.foreach_get('co', v); m.loop_triangles.foreach_get('vertices', t); m.loop_triangles.foreach_get('loops', l); m.uv_layers[0].data.foreach_get('uv', u); V.append(v.reshape(-1, 3)); T.append(t.reshape(-1, 3) + n); U.append(u.reshape(-1, 2)[l].reshape(-1, 3, 2)); P.append(np.full(k, i)); n += len(m.vertices)
    np.savez(OUT + '/mesh.npz', v=np.vstack(V).astype('f4'), t=np.vstack(T), uv=np.vstack(U).astype('f4'), part=np.concatenate(P), names=np.array([o.name for o in ps]), mats=np.array([o.get('mat', '') for o in ps]))

def symmetry():
    for o in ob:
        if o.get('sym', '') != o.name: continue
        V = np.array([v.co for v in o.data.vertices]); key = {tuple(np.round(v, 4)) for v in V}
        miss = sum(all((round(-v[0] + dx, 4), round(v[1], 4), round(v[2] , 4)) not in key for dx in (0, 1e-4, -1e-4)) for v in np.round(V, 4))
        if miss > len(V) * .02: fault(o.name, 'vertices without a mirror twin (part is meant to be symmetric)', miss)

def loops():
    """Edge loops at each joint: rings crossing the limb within one joint radius either side."""
    J = info['joints']; chain = {'elbow': ('shoulder', 'wrist'), 'knee': ('hip', 'ankle')}; rep['loops'] = {}
    for j, d in J.items():
        base = j.split('.')[0]
        if base not in chain: continue
        side = '.' + j.split('.')[1]; p, c = J.get(chain[base][0] + side), J.get(chain[base][1] + side)
        if not (p and c) or d['part'] not in bpy.data.objects: continue
        at = Vector(d['at']); ax = (Vector(c['at']) - Vector(p['at'])).normalized(); r = d['r']; s = []
        for v in bpy.data.objects[d['part']].data.vertices:
            q = v.co - at; t = q.dot(ax)
            if abs(t) < r * 1.1 and (q - ax * t).length < r * 1.8: s.append(t)
        s.sort(); k = 0; last = -9
        for t in s:
            if t - last > r * .18: k += 1; last = t
        rep['loops'][j] = k
        if k < 3: fault(d['part'], f'{j}: {k} edge loops at the joint (need 3 or more)')

def arms():
    """Her left forearm in slices from elbow to wrist: how wide and how deep (rep['arm'], judged in gates.py). A film shows a wrist like a ribbon or an arm like a pipe on the first day; no silhouette against an A-pose drawing does."""
    J = info['joints']; b = bpy.data.objects.get('body'); rep['arm'] = None
    if not b or 'elbow.L' not in J or 'wrist.L' not in J: return
    e, w = (np.array(J[k]['at']) for k in ('elbow.L', 'wrist.L')); d = w - e; L = np.linalg.norm(d); d /= L; out = []; M = []
    for o in (b, bpy.data.objects.get('hand.L')):
        if o: V = np.array([v.co for v in o.data.vertices]); M.append((V, np.array([q.vertices for q in o.data.edges]), (V - e) @ d / L))
    across = np.cross(d, (0, 1, 0)); across /= np.linalg.norm(across); deep = np.cross(d, across)
    for u in (.12, .2, .3, .4, .5, .6, .7, .8, .9, .97, 1.04):                 # the last one is the hand's own: the ribbon often begins there
        if u > 1 and len(M) < 2: continue
        V, E, t = M[u > 1]
        a, c = t[E[:, 0]], t[E[:, 1]]; m = (a - u) * (c - u) < 0; k = ((u - a[m]) / (c[m] - a[m]))[:, None]; P = V[E[m, 0]] * (1 - k) + V[E[m, 1]] * k - e - d * u * L; P = P[np.linalg.norm(P, axis=1) < J['elbow.L']['r'] * 2.2]      # not the hip beside it
        if len(P) < 5: continue
        X = np.stack([P @ across, P @ deep], 1); W = [np.ptp(X @ (math.cos(q), math.sin(q))) for q in np.linspace(0, math.pi, 24, endpoint=False)]; out.append([u, float(min(W)), float(max(W)), float(np.ptp(X[:, 0])), *(e + d * u * L).tolist()])
    rep['arm'] = dict(at=out, across=across.tolist()) if len(out) > 5 and out[-1][0] > .9 else None

def folds():
    """Folds that are geometry: sharp lines running down a part, counted over its height (a pleat has two or more)."""
    rep['folds'] = {}
    for pre, want in task.get('folds', {}).items():
        E, zs = [], []
        for o in ob:
            if not o.name.startswith(pre): continue
            bm = bmesh.new(); bm.from_mesh(o.data); c = sum((v.co for v in bm.verts), Vector()) / max(len(bm.verts), 1); zs += [v.co.z for v in bm.verts]
            for e in bm.edges:
                if len(e.link_faces) != 2: continue
                p, q = e.verts[0].co, e.verts[1].co; m = (p + q) / 2 - c; m.z = 0; n = e.link_faces[0].normal + e.link_faces[1].normal
                if abs(p.z - q.z) > .5 * (p - q).length and e.calc_face_angle(0) > math.radians(25) and n.dot(m) > -.2 * n.length * m.length: E.append(abs(p.z - q.z))
            bm.free()
        k = round(sum(E) / max(max(zs) - min(zs), 1e-6), 1) if zs else 0; rep['folds'][pre] = k
        if k < want: fault(pre, f'only {k} fold lines are geometry (need {want}): painted folds vanish in clay and in motion')

def details():
    """Close-ups of what nobody looks at: hands and every small ornament, seen from outside; and ornaments that sink into what they sit on."""
    small, big = [], []
    for o in ob:
        V = [v.co for v in o.data.vertices]; lo, hi = [min(v[i] for v in V) for i in range(3)], [max(v[i] for v in V) for i in range(3)]
        if o.get('mat') in ('face', 'eye', 'mouth', 'eyecell', 'mouthcell') or o.name.startswith('hair'): continue
        (small if max(b - a for a, b in zip(lo, hi)) < .16 else big).append((o, Vector([(a + b) / 2 for a, b in zip(lo, hi)]), max(b - a for a, b in zip(lo, hi))))
    G = []
    for o, c, s in sorted(small, key=lambda t: -t[2]):
        g = next((g for g in G if (g[0] - c).length < .07), None)
        if g: g[1] = max(g[1], s + 2 * (g[0] - c).length); g[2].append(o.name)
        else: G.append([c, s, [o.name]])
    rep['sunk'] = {}; T = [(o, BVHTree.FromPolygons([v.co for v in o.data.vertices], [list(f.vertices) for f in o.data.polygons])) for o, _, _ in big]
    for o, c, s in small:
        out = Vector((c.x, c.y, 0)).normalized() if Vector((c.x, c.y, 0)).length > .02 else Vector((0, -1, 0)); F = [f for f in o.data.polygons if f.normal.dot(out) > .4]
        hid = [f for f in F if any((h := t.ray_cast(f.center + out * 1e-4, out, .03))[0] is not None for _, t in T)]
        a = sum(f.area for f in F); k = sum(f.area for f in hid) / a if a else 0
        if k > .12: rep['sunk'][o.name] = round(k, 2)
    for i, (c, s, names) in enumerate(G[:14]):
        az = math.degrees(math.atan2(c.x, -c.y)) if math.hypot(c.x, c.y) > .02 else 0; az = math.copysign(35, c.x) if any(n.startswith('hand') for n in names) else az; f = [c.x, c.y, c.z, max(s * 1.35, .07)]
        for m in ('tex', 'clay'): shots.run(None, f'{OUT}/detail_{m}', dict(mode=m, res=420, focus=f, views={f'{i:02d}': [az, 8]}))
    rep['details'] = [g[2] for g in G[:14]]
    h = [0, .02, task['face_focus'][2] - .02, .62]
    if FULL and any(o.name.startswith('hair') for o in ob): V = np.array([v.co for o in ob if o.name.startswith('hair') for v in o.data.vertices]); lo, hi = V.min(0), V.max(0); h = [0, .02, float(lo[2] + hi[2]) / 2, float(max(hi - lo)) * 1.12]      # her hair, not a chibi's head
    shots.run(None, OUT + '/hair', dict(mode='clay', res=560, focus=h, views={f'{i}': [i * 45, 12] for i in range(8)}))

def tris_(o): o.data.calc_loop_triangles(); return o.data.loop_triangles
def eye_numbers():
    """What is seen of the far eye at three quarters, and how much of it is skin (faceform.eyes)."""
    P = [o for o in ob if o.get('mat') in ('face', 'eye', 'mouth') and o.get('face_mode') != 'swap' and not o.name.startswith(('ear', 'hair', 'brow'))]; plate = [o for o in P if o['mat'] == 'eye' and not o.name.startswith('iris')]; F = bpy.data.objects[info['face']['part']]; T, K, eye = [], [], {}
    pts = lambda o: np.array([v.co for v in o.data.vertices]); cx = np.mean([pts(F)[:, 0].min(), pts(F)[:, 0].max()])
    for o in plate: V = pts(o); eye[1 if V[:, 0].mean() > cx else -1] = ((V.min(0) + V.max(0)) / 2, float(np.ptp(V, 0).max()), V)
    if len(eye) < 2 or len(P) < 5: return {}
    def paint(o):                                                      # the painted colour of every face
        im = next(n.image for n in o.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE'); w, h = im.size; a = np.zeros(w * h * 4, np.float32); im.pixels.foreach_get(a); uv = np.array([np.mean([o.data.uv_layers[0].data[l].uv for l in p.loop_indices], 0) for p in o.data.polygons]); return a.reshape(h, w, 4)[(uv[:, 1] * h).astype(int).clip(0, h - 1), (uv[:, 0] * w).astype(int).clip(0, w - 1), :3]
    skin = np.median(paint(F), 0)
    for o in P:
        t = tris_(o); V = pts(o); k = np.zeros(len(o.data.polygons), int)
        if o in plate: k[:] = 1
        elif o['mat'] == 'eye': k[:] = 2
        elif o.name.startswith('socket'): k = np.where(np.abs(paint(o) - skin).max(1) < .08, 3, 4)
        elif o == F: k[sorted(set().union(*(faceform.wall(V, [list(p.vertices) for p in o.data.polygons], e[2]) for e in eye.values())))] = 3
        T.append(np.array([V[list(x.vertices)] for x in t])); K.append(k[[x.polygon_index for x in t]])
    return {k: round(v, 3) for k, v in faceform.eyes(np.concatenate(T), np.concatenate(K), eye).items()}

def face_numbers():
    F = info.get('face'); rep['face'] = None
    if not F or F['part'] not in bpy.data.objects: return
    Ts = []                                                            # the face and the mouth's own parts (expr.py cuts them out of it)
    for n in (F['part'], 'mouth_lips', 'mouth_in'):
        if n in bpy.data.objects: bm = bmesh.new(); bm.from_mesh(bpy.data.objects[n].data); Ts.append(BVHTree.FromBMesh(bm))
    W, H = F['W'], F['H']; X = [v.co.x for v in bpy.data.objects[F['part']].data.vertices]; cx = (min(X) + max(X)) / 2      # her own middle: a drawn head may stand beside the world's
    def hit(x, z):
        ys = [h[0].y for h in (T.ray_cast(Vector((cx + x * W + 1e-5, -3, F['chin'] + z * H)), Vector((0, 1, 0))) for T in Ts) if h[0] is not None]; return min(ys) if ys else None
    mid = {round(z * .1, 1): hit(0, z * .1 + .002) for z in range(1, 23)}; ok = {z: y for z, y in mid.items() if y is not None and z <= .9}
    if not ok: return
    nz = min(ok, key=ok.get); n0 = min(hit(0, nz + d) or 9 for d in (-.08, -.05, -.02, 0, .02, .05, .08)); g = lambda x, z: (lambda y: None if y is None else round((y - n0) / W, 3))(hit(x, z))
    form = faceform.shape(np.concatenate([np.array([[bpy.data.objects[n].data.vertices[i].co for i in t.vertices] for t in tris_(bpy.data.objects[n])]) for n in (F['part'], 'mouth_lips', 'mouth_in') if n in bpy.data.objects]), W, F['chin'], H, cx)
    rep['face'] = dict(cx=float(cx), nose_z=nz, H_over_W=round(H / W, 3), profile={str(z): g(0, z) for z in (.1, .2, .3, .4, .7, .8, 1.0, 1.2, 1.4, 1.6, 1.8)},
                       across={str(k): round(v, 3) for k, v in form['brow'].items() if v == v}, form={k: round(float(form[k]), 3) for k in ('room', 'bump', 'corner', 'mouth') if form[k] == form[k]}, line=form['line'], cheek={str(x): (lambda a, b: None if a is None or b is None else round(a - b, 3))(g(x, .3), g(0, .3)) for x in (.2, .4)})

def bend():
    """A throwaway skeleton from the marked joints, smoothed distance weights, four poses. Nothing here ships."""
    J = {k: Vector(v['at']) for k, v in info['joints'].items()}; rad = {k: v['r'] for k, v in info['joints'].items()}; need = ['neck', 'shoulder.L', 'elbow.L', 'wrist.L', 'hip.L', 'knee.L', 'ankle.L']
    if any(n not in J for n in need): rep['bend'] = None; fault('joints', 'missing: ' + ', '.join(n for n in need if n not in J)); return
    B = [('spine', (J['hip.L'] + J['hip.R']) / 2, J['neck'], max(rad['shoulder.L'] * 2, .05), None)]
    for s in '.L', '.R':
        B += [('uarm' + s, J['shoulder' + s], J['elbow' + s], rad['elbow' + s], 'spine'), ('farm' + s, J['elbow' + s], J['wrist' + s] + (J['wrist' + s] - J['elbow' + s]) * .9, rad['elbow' + s], 'uarm' + s),
              ('thigh' + s, J['hip' + s], J['knee' + s], rad['knee' + s] * 1.2, 'spine'), ('shin' + s, J['knee' + s], J['ankle' + s] + (J['ankle' + s] - J['knee' + s]) * .3, rad['knee' + s], 'thigh' + s)]
    nz = J['neck'].z; arm = np.array([.25]); R = {}
    def rot(p, ax, deg): return Matrix.Translation(p) @ Matrix.Rotation(math.radians(deg), 4, ax) @ Matrix.Translation(-p)
    M = {'spine': Matrix.Identity(4)}
    for s, sg in (('.L', 1), ('.R', -1)):
        M['uarm' + s] = rot(J['shoulder' + s], 'Y', -55 * sg) if sg > 0 else rot(J['shoulder' + s], 'Y', 30)
        d = (J['wrist' + s] - J['elbow' + s]).normalized(); ax = d.cross(Vector((0, -1, 0))).normalized(); M['farm' + s] = M['uarm' + s] @ rot(J['elbow' + s], ax, 95)
        M['thigh' + s] = rot(J['hip' + s], 'X', -70 if sg > 0 else 20); M['shin' + s] = M['thigh' + s] @ rot(J['knee' + s], 'X', 95 if sg > 0 else 35)
    worst = {}
    for o in ob:
        V = np.array([v.co for v in o.data.vertices]); n = len(V); W = np.zeros((n, len(B) + 1))
        for k, (nm, p, q, r, par) in enumerate(B):
            p_, q_ = np.array(p), np.array(q); d = q_ - p_; t = np.clip(((V - p_) @ d) / (d @ d), 0, 1); W[:, k] = 1 / (np.linalg.norm(V - p_ - t[:, None] * d, axis=1) / r + .05) ** 5
        head = np.clip((V[:, 2] - nz) / (rad['neck'] * .6) + .5, 0, 1); grp = o.get('mat') in ('hair', 'face', 'eye', 'mouth', 'eyecell', 'mouthcell')
        if grp: head[:] = 1
        for s in ('.L', '.R'):                                         # a limb never pulls the other side
            for k, b in enumerate(B):
                if b[0].endswith(s): W[(V[:, 0] < -.004) if s == '.L' else (V[:, 0] > .004), k] = 0
        W[:, :-1] /= W[:, :-1].sum(1)[:, None] + 1e-12; W[:, :-1] *= (1 - head)[:, None]; W[:, -1] = head; E = np.array([e.vertices for e in o.data.edges])
        if len(E) == 0: continue
        if not grp:
            deg = np.bincount(E.ravel(), minlength=n)[:, None] + 1e-9
            for _ in range(5): S = np.zeros_like(W); np.add.at(S, E[:, 0], W[E[:, 1]]); np.add.at(S, E[:, 1], W[E[:, 0]]); W = W * .5 + S / deg * .5
        mats = np.array([np.array(M[b[0]]) for b in B] + [np.eye(4)]); H = np.c_[V, np.ones(n)]; P = np.einsum('nb,bij,nj->ni', W / W.sum(1)[:, None], mats, H)[:, :3]
        l0 = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1); l1 = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1); ok = l0 > 1e-4
        if ok.sum() > 20 and not grp: worst[o.name] = round(float(np.percentile(l1[ok] / l0[ok], 99)), 2)
        o.data.vertices.foreach_set('co', P.astype(np.float32).ravel()); o.data.update()
    rep['bend'] = worst
    for n, w in worst.items():
        if w > 3.2: fault(n, f'bend test: worst 1% of edges stretch {w}x (limit 3.2)')
    shots.run(None, OUT + '/bend_clay', dict(mode='clay', res=700, views={'front': [0, 0], 'q': [40, 10], 'side': [90, 0]})); shots.run(None, OUT + '/bend_tex', dict(mode='tex', res=700, views={'q': [40, 10]}))

mesh_faults(); QUICK or cloud(); ob = [o for o in ob if not o.get('held')]; symmetry(); loops(); arms(); folds(); face_numbers(); rep['face'] and rep['face']['form'].update(eye_numbers()); QUICK or details()
V4 = {'front': [0, 0], 'side': [90, 0], 'back': [180, 0]}
if 'q' in task['views']: V4['q'] = task['views']['q']
fc = task['face_focus']
shots.run(None, OUT + '/tex', dict(mode='tex', res=1024, views=V4)); shots.run(None, OUT + '/face', dict(mode='tex', res=768, focus=fc, views={'front': [0, 0], 'side': [90, 0], **{'q' + k: [task.get('face_q', {}).get('yaw', 40) + d, 0] for k, d in ((('', 0), ('_less', -5), ('_more', 5)) if 'face_q' in task else (('', 0),))}, **{f'round{i}': v for i, v in enumerate(([-40, 0], [70, 0], [30, -28], [-30, -28]))}}))      # round about: what no drawing shows, unseen.py
shots.run(None, OUT + '/clay', dict(mode='clay', res=700, views={'front': [0, 0], 'q': [40, 0], 'side': [90, 0], 'backq': [215, 10]}))
hidden = [o for o in ob if not o.hide_render and not (o.get('mat') in ('face', 'eye', 'mouth') and not o.name.startswith('hair'))]      # the bare head: what hair and collar hide is what turns wrong
for o in hidden: o.hide_render = True
bf = [*fc[:3], fc[3] * .8] if not rep['face'] else [rep['face']['cx'], info['face']['ny'] + .5 * info['face']['W'], info['face']['chin'] + .8 * info['face']['H'], info['face']['W'] * 2.9]
shots.run(None, OUT + '/faceclay', dict(mode='clay', res=700, focus=bf, views={'front': [0, 0], 'q': [40, 0], 'side': [90, 0], 'low': [25, -25]})); shots.run(None, OUT + '/bare', dict(mode='tex', res=768, focus=bf, views={'q': [40, 0], 'far': [55, 0], 'low': [-25, -25]})); rep['bare'] = bf
for o in hidden: o.hide_render = False
TURN = {f'{i:02d}': [i * 30, 0] for i in range(12)}; TURN.update({'hi': [35, 35], 'lo': [-35, -20]})
if not QUICK: shots.run(None, OUT + '/turn', dict(mode='tex', res=420, views=TURN))
if FULL and not QUICK: shots.run(None, OUT + '/upper', dict(mode='tex', res=560, focus=[0, 0, .78, .50], views={f'{i}': [i * 45, 6] for i in range(8)}))
for m in ('id', 'cull'):
    for k, o in enumerate(ob): k += 1; o.color = ((k % 11) / 11 * .9 + .1, (k // 11 % 11) / 11 * .9 + .1, (k * 7 % 13) / 13 * .9 + .1, 1)
    shots.run(None, OUT + '/' + m, dict(mode=m, res=700, views={'front': [0, 0], 'q': [40, 0], 'side': [90, 0], 'back': [180, 0], 'ql': [-40, 0]}))
tmp = list(bpy.data.objects)
if not QUICK: shots.mode('wire'); shots.run(None, OUT + '/wire', dict(mode='wire', res=900, views={'q': [35, 0]})); bpy.context.scene.render.resolution_x = 900; shots.run(None, OUT + '/facewire', dict(mode='id', res=10, views={})); shots.mode('wire'); bpy.context.scene.display.shading.color_type = 'OBJECT'
for n, v in () if QUICK else (('front', [0, 0]), ('q', [40, 0])): shots.camera(v, 900, fc); bpy.context.scene.render.filepath = f'{OUT}/facewire_{n}.png'; bpy.ops.render.render(write_still=True)
for o in list(bpy.data.objects):
    if o not in tmp or o.type != 'MESH': bpy.data.objects.remove(o) if o.type == 'MESH' else None
ob = [o for o in bpy.data.objects if o.type == 'MESH' and not o.get('held')]; bend();      # what she holds bends with nobody
json.dump(rep, open(OUT + '/mesh.json', 'w'), indent=1)
