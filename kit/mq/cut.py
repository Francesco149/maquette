"""A finished character taken apart into items that fit a frame: once a character, then wear.py puts any of them on anybody of that frame.
  blender -b --disable-autoexec -P mq/cut.py -- frame RUN CUTS.py LIB          her body becomes the frame of her kind (LIB/KIND/frame): CUTS.BASE names its parts, default body and hands
  blender -b --disable-autoexec -P mq/cut.py -- take WORKSPACE KIND SLOT/NAME LIB      a part made on the frame itself (PART.md), built with ./mq.sh build: nothing to fit, it only gets weights
  blender -b --disable-autoexec -P mq/cut.py -- items RUN CUTS.py LIB [SLOT/NAME ...]      her items, or only these

CUTS.py: KIND = 'chibi'; ITEMS = {'top/kosode': ['kosode', 'sleeve.*'], ...} (slot/name: patterns of part names); STIFF = [[patterns], ...] one line a piece that keeps its shape; LAYER = {'top/kosode': 1} where the slot's own order is wrong; CAGE = {'hair/x': {'top': {'up': -8}}}, how a piece is bent for this frame (cage.py); CROWN = {'hair/x': 'hair_top/x'}, the piece that closes hair made under a hat; JAW = {'face/x': {'rows': ..., 'line': ...}}, a rounder lower face for this frame (jaw.py).
LIB/KIND/SLOT/NAME/item.blend: the parts at the frame's own shape, weights by bone, shape keys, their piece of the texture; item.json: slot, which points of the frame it hides (`covers`, the frame's own numbering), stiff pieces, measures, faults seen while cutting."""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mq import dress as D
from mq import fit as K, jaw as J
A = np.array
HEAD = ('face', 'ears', 'ears_worn', 'face_worn', 'hair', 'hat', 'hair_ornament')
WHOLE = {'eyecell', 'mouthcell'}                                          # the swap face moves its UVs from cell to cell: that picture stays whole

def put(o, X):
    o.data.vertices.foreach_set('co', X.astype(np.float32).ravel()); o.data.update()
def through(o, f):
    """The part and every shape key of it by the same map of space."""
    ks = o.data.shape_keys
    if ks:
        for kb in ks.key_blocks: X = np.empty(len(o.data.vertices) * 3, np.float32); kb.data.foreach_get('co', X); kb.data.foreach_set('co', f(X.reshape(-1, 3).astype(float)).astype(np.float32).ravel())
        X = np.empty(len(o.data.vertices) * 3, np.float32); ks.reference_key.data.foreach_get('co', X); put(o, X.reshape(-1, 3))
    else: put(o, f(K.xyz(o)))
def weigh(o, W):
    o.vertex_groups.clear(); g = {}
    for i, w in enumerate(W):
        for b, x in w: g.setdefault(b, {}).setdefault(round(x, 4), []).append(i)
    for b, r in g.items():
        v = o.vertex_groups.new(name=b)
        for x, I in r.items(): v.add(I, x, 'ADD')

def crop(obs):
    """Each material's picture cut down to what these parts use; places that lie on each other stay one place."""
    by = {}
    for o in obs: by.setdefault(o.data.materials[0], []).append(o)
    for m, L in by.items():
        t = next(n for n in m.node_tree.nodes if n.type == 'TEX_IMAGE'); im = t.image; w, h = im.size; m2 = m.copy(); t2 = next(n for n in m2.node_tree.nodes if n.type == 'TEX_IMAGE')
        for o in L: o.data.materials[0] = m2
        if m.name.split('.')[0] in WHOLE: continue
        UV = {o: np.empty(len(o.data.loops) * 2, np.float32) for o in L}; box = []
        for o in L: o.data.uv_layers[0].data.foreach_get('uv', UV[o]); UV[o] = UV[o].reshape(-1, 2) * [w, h]; box.append([*np.floor(UV[o].min(0) - 3), *np.ceil(UV[o].max(0) + 3)])
        R = []; todo = [b for b in box]                                   # boxes that touch become one
        while todo:
            b = todo.pop(); hit = next((r for r in R if b[0] < r[2] and r[0] < b[2] and b[1] < r[3] and r[1] < b[3]), None)
            if hit: R.remove(hit); todo.append([min(b[0], hit[0]), min(b[1], hit[1]), max(b[2], hit[2]), max(b[3], hit[3])])
            else: R.append(b)
        R = [[max(0, int(r[0])), max(0, int(r[1])), min(w, int(r[2])), min(h, int(r[3]))] for r in R]; R.sort(key=lambda r: r[1] - r[3]); W2 = max(max(r[2] - r[0] for r in R), int(math.sqrt(sum((r[2] - r[0]) * (r[3] - r[1]) for r in R)) * 1.08)); W2 = (W2 + 3) // 4 * 4; x = y = row = 0; at = []
        for r in R:
            a, b = r[2] - r[0], r[3] - r[1]
            if x + a > W2: x, y, row = 0, y + row, 0
            at.append((x, y)); x += a; row = max(row, b)
        H2 = (y + row + 3) // 4 * 4; px = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(px); px = px.reshape(h, w, 4); out = np.zeros((H2, W2, 4), np.float32)
        for r, (x, y) in zip(R, at): out[y:y + r[3] - r[1], x:x + r[2] - r[0]] = px[r[1]:r[3], r[0]:r[2]]
        i2 = bpy.data.images.new(im.name.split('.')[0], W2, H2, alpha=True); i2.pixels.foreach_set(out.ravel()); i2.pack(); t2.image = i2
        for o, b in zip(L, box):
            j = next(j for j, r in enumerate(R) if r[0] <= max(b[0], 0) and r[1] <= max(b[1], 0) and r[2] >= min(b[2], w) and r[3] >= min(b[3], h)); d = A(at[j]) - A(R[j][:2]); o.data.uv_layers[0].data.foreach_set('uv', ((UV[o] + d) / [W2, H2]).astype(np.float32).ravel())

def keep(obs, path, info):
    os.makedirs(path, exist_ok=True)
    for o in obs: o.animation_data_clear(); o.parent = None; [o.modifiers.remove(x) for x in list(o.modifiers)]
    bpy.data.libraries.write(path + '/item.blend', set(obs), compress=True); json.dump(info, open(path + '/item.json', 'w'), indent=1)

def covers(skin, V, F, far=.022):
    """Points of the frame that lie under this cloth on all sides and well inside its edge: they may go, nobody sees them, and nothing of her pokes out there."""
    T = K.tree(V, F); N = np.zeros_like(skin.V); r = np.random.default_rng(1)
    for f in skin.F: p = skin.V[f]; N[f] += np.cross(p[2] - p[0], p[-1] - p[1])
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; hit = np.zeros(len(skin.V), bool)
    for i, (v, n) in enumerate(zip(skin.V, N)):
        s = Vector(v - n * .012); ok = True                                # from under the skin: cloth that cuts a little into her still covers her
        for j in range(6):
            d = n if j == 0 else n + r.normal(size=3) * .45; d = d / np.linalg.norm(d)
            if T.ray_cast(s, Vector(d), far + .012)[0] is None: ok = False; break
        hit[i] = ok
    covers.n = int(hit.sum())
    for _ in range(1): i, j = skin.E.T; out = hit.copy(); out[i] &= hit[j]; out[j] &= hit[i]; hit = out
    return hit

def frame(run, cuts, lib):
    S = K.Run(run); base = cuts.get('BASE', ['body', 'hand.*']); obs = [o for n, o in S.ob.items() if K.match(n, base)]; f = S.face
    for o in obs: weigh(o, S.W[next(n for n, x in S.ob.items() if x is o)])
    sk = K.Skull(f, cuts['KIND']); hem = D.np.interp; V, F = [], []; n, rows = 32, 12      # the scalp: under every hairstyle, in its colour
    for i in range(rows + 1):
        for j in range(n): az = 2 * math.pi * j / n; a = abs((az + math.pi) % (2 * math.pi) - math.pi) / math.pi * 180; e0 = np.interp(a, (0, 40, 70, 100, 180), (38, 24, -6, -40, -52)); e = math.radians(90 - (90 - e0) * (.05 + .95 * i / rows)); V.append([math.sin(az) * math.cos(e), -math.cos(az) * math.cos(e), math.sin(e)])
    V = sk.back(A(V) * .985)
    for i in range(rows): F += [[i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n] for j in range(n)]
    F += [[j, j + 1, n - j - 2, n - j - 1] for j in range(n // 2 - 1)]; me = bpy.data.meshes.new('scalp'); me.from_pydata(V.tolist(), [], F); me.update(); me.shade_smooth(); o = bpy.data.objects.new('scalp', me); o['mat'] = 'hair'; o['kind'] = 'solid'; o['sym'] = 'scalp'
    im = bpy.data.images.new('scalp', 8, 8, alpha=True); im.pixels.foreach_set(np.ones(256, np.float32)); im.pack(); m = bpy.data.materials.new('scalp'); nt = m.node_tree; nt.nodes.clear(); a, b, c = (nt.nodes.new('ShaderNode' + x) for x in ('OutputMaterial', 'Emission', 'TexImage')); c.image = im; nt.links.new(c.outputs[0], b.inputs[0]); nt.links.new(b.outputs[0], a.inputs[0]); me.materials.append(m)
    me.uv_layers.new(name='UVMap'); weigh(o, [[('head', 1.)]] * len(V)); names = [next(n for n, x in S.ob.items() if x is q) for q in obs]
    for q, n in zip(obs, names): q.name = n
    crop(obs); path = f"{lib}/{cuts['KIND']}/frame"; keep(obs + [o], path, dict(kind=cuts['KIND'], run=os.path.basename(run), parts=names, points={n: len(q.data.vertices) for q, n in zip(obs, names)}, face=f, joints=S.info['joints'], bones={b: [h.tolist(), t.tolist()] for b, (h, t) in S.bones.items()}, soft=S.info.get('soft', {}), hands=S.info.get('hands', {}), texels=S.info.get('texels', {})))
    print(f"FRAME {cuts['KIND']} from {os.path.basename(run)}: {sum(len(q.data.vertices) for q in obs)} points, scalp {len(V)}")

class Frame:
    """The frame as the cutter and the dresser see it."""
    def __init__(s, lib, kind):
        s.info = json.load(open(f'{lib}/{kind}/frame/item.json')); s.bones = {b: (A(h), A(t)) for b, (h, t) in s.info['bones'].items()}; s.face = s.info['face']; s.ob = load(f'{lib}/{kind}/frame/item.blend'); s.skull = K.Skull(s.face, kind)
        V, F, W, own = [], [], [], []
        for n in s.info['parts']:
            o = s.ob[n]; k = sum(map(len, V)); X = K.xyz(o); V.append(X); F += [[i + k for i in p.vertices] for p in o.data.polygons]; W += weights(o); own += [(n, i) for i in range(len(X))]
        s.skin = K.Skin(np.vstack(V), F, W, own, s.bones)

def load(path):
    with bpy.data.libraries.load(path) as (a, b): b.objects = list(a.objects)
    return {n: o for n, o in zip(a.objects, b.objects)}
def weights(o): g = {x.index: x.name for x in o.vertex_groups}; return [[(g[q.group], q.weight) for q in v.groups] or [('hips', 1.)] for v in o.data.vertices]

def items(run, cuts, lib, only):
    S = K.Run(run); F = Frame(lib, cuts['KIND']); self_ = F.info['run'] == os.path.basename(run); sk = S.skin(('body', 'hand.*')) ; T = K.carry(S, F, sk, F.skin); P, R = K.onto(sk, F.skin, T); fld = K.Field(sk, R); hf = K.headfit(S.face, F.face)
    hair = [n for it, p in cuts['ITEMS'].items() if it.startswith('hair/') for n in S.ob if K.match(n, p)]; hr = (lambda X: X) if self_ else K.hairfit(S.face, F.face, F.skull)
    if not self_: _, _, d = K.closest(F.skin.tree(), P); print(f"BODY {os.path.basename(run)} on the {cuts['KIND']} frame: her skin lies on it within {np.nanpercentile(abs(d), 95) * 1000:.1f} mm (95 of 100 points), bent by up to {np.linalg.norm(R, axis=1).max() * 1000:.0f} mm; head {hr.k:.2f} of its size")
    # all her cloth together, a last time off the frame's skin: item by item, a shirt and what is tucked over it would part
    CL = [n for it, p in cuts['ITEMS'].items() if it.split('/')[0] not in HEAD + ('tail', 'held', 'neck', 'nails', 'shoes') for n in S.ob if K.match(n, p)]; bones = {n: (lambda Q, w=S.W[n]: D.warp(Q, w, T)) for n in CL}; off = {}; skirts = {n for n in CL if S.rig.get('kinds', S.cls).get(n) == 'skirt' or S.cls.get(n) == 'skirt'}; bend = lambda n, x: fld.at(x, S.W[n]) * ([1, 1, 0] if n in skirts else 1)      # a skirt goes in and out, its hem stays level
    if CL and not self_:
        X0 = [K.xyz(S.ob[n]) for n in CL]; Y0 = np.vstack([bones[n](x) + bend(n, x) for n, x in zip(CL, X0)]); _, _, d0 = K.closest(sk.tree(), np.vstack(X0), .05); want = np.clip(np.nan_to_num(d0, nan=.004), .002, .014); G = K.girdle(F.skin); hang = np.concatenate([np.full(len(x), n in skirts) for n, x in zip(CL, X0)]); Y1 = Y0; k = 0; most = 0.
        for _ in range(2): Y1, m1 = K.clear(Y1, [F.skin.tree()], want, reach=.045, wide=.016, rounds=5); Y1, m2 = K.clear(Y1, [G], want, reach=.06, wide=.03, rounds=4, only=hang) if hang.any() else (Y1, 0.); most = max(most, m1, m2)
        order = dict(under=0, socks=1, bottom=2, dress=2, top=3, waist=4, arm=4); lv = [next(cuts.get('LAYER', {}).get(it, order.get(it.split('/')[0], 0)) for it, p in cuts['ITEMS'].items() if K.match(n, p)) for n in CL]; ks = np.cumsum([0] + [len(x) for x in X0]); L0 = [Y1[a:b] for a, b in zip(ks, ks[1:])]
        L1, far = K.layers(X0, L0, [[tuple(p.vertices) for p in S.ob[n].data.polygons] for n in CL], lv, sk.tree(), F.skin.tree(), None, {i for i, n in enumerate(CL) if any(K.match(n, p) for p in cuts.get('STIFF', []))}); Y1 = np.vstack(L1); most = max(most, far); print(f'LAYERS of {os.path.basename(run)} kept apart by up to {far * 1000:.0f} mm')
        for n, x in zip(CL, X0): off[n] = (Y1 - Y0)[k:k + len(x)] * ([1, 1, 0] if n in skirts else 1); k += len(x)
        print(f'CLOTH {len(CL)} parts together off her skin by up to {most * 1000:.0f} mm')
    layer = dict(under=0, socks=1, bottom=2, dress=2, top=3, shoes=3, waist=4, neck=4, arm=4, hat=5)
    for it, pats in cuts['ITEMS'].items():
        slot, name = it.split('/'); names = [n for n in S.ob if K.match(n, pats)]
        if only and it not in only or slot == 'held': continue
        X = {n: K.xyz(S.ob[n]) for n in names}; info = dict(slot=slot, name=name, kind=cuts['KIND'], of=os.path.basename(run), layer=cuts.get('LAYER', {}).get(it, layer.get(slot, 0)), faults=[]); obs = [S.ob[n] for n in names]; move = {}
        if self_: move = {n: (lambda Q: Q) for n in names}
        elif slot in ('face', 'ears', 'ears_worn', 'face_worn'): move = {n: hf for n in names}
        elif slot in ('hair', 'hat', 'hair_ornament'): move = {n: hr for n in names}
        elif slot == 'shoes':                                             # by the ankle, one size; a thick sole lifts her
            for n in names:
                sd = 'left' if n.endswith('.L') or n[-2:] != '.R' and X[n][:, 0].mean() > 0 else 'right'; a, b = S.bones[sd + 'Foot'][0], F.bones[sd + 'Foot'][0]; ln = lambda B: np.linalg.norm(B[sd + 'LowerLeg'][1] - B[sd + 'LowerLeg'][0]); r = f'{sd}LowerLeg'; q = F.skin.radius[r] / sk.radius[r] if r in F.skin.radius and r in sk.radius else 1.; k = float(np.clip(q, .85, 1.15)); move[n] = lambda Q, a=a, b=b, k=k: (Q - a) * k + b
        else:
            for n in names:
                f = lambda Q, w=S.W[n], o=off.get(n, 0.): D.warp(Q, w, T) + (fld.at(Q, w) * ([1, 1, 0] if slot not in HEAD and n in skirts else 1)) + o; move[n] = f
        for pats_ in cuts.get('STIFF', []):
            g = [n for n in names if K.match(n, pats_)]
            if g and not self_ and os.environ.get('MQ_SAY'): a_, b_, c_ = (np.vstack(q) for q in ([X[n] for n in g], [move[n](X[n]) for n in g], [bones[n](X[n]) if n in bones else X[n] for n in g])); ang = lambda R: round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 1); print('STIFF', g[:3], 'bones turn', ang(K.turn(a_, c_)[0]), 'cloth turns', ang(K.turn(a_, b_)[0]), 'size', np.ptp(a_, 0).round(3), np.ptp(b_, 0).round(3), np.ptp(c_, 0).round(3))
            if g and not self_: r = K.rigid(np.vstack([X[n] for n in g]), np.vstack([move[n](X[n]) for n in g]), by=np.vstack([bones[n](X[n]) for n in g]) if all(n in bones for n in g) else None); [move.__setitem__(n, r) for n in g]
        for n, o in zip(names, obs): through(o, move[n]); weigh(o, S.W[n])
        Y = [K.xyz(o) for o in obs]
        if cuts.get('CAGE', {}).get(it): info['cage'] = cuts['CAGE'][it]      # how it is bent on every head of this frame (cage.py), a look's own cage on top
        if cuts.get('CROWN', {}).get(it): info['crown'] = cuts['CROWN'][it]      # it was made under a hat: the hair_top that closes it
        if slot == 'hair': U = np.linalg.norm(F.skull.unit(np.vstack(Y)), axis=1); info['skull'] = [round(float(x), 3) for x in np.percentile(U, [2, 50, 98])]      # where it lies against the frame's skull (1: on it); wear.py lays it on the skull of the face it is worn with
        if slot in ('hair', 'hat', 'hair_ornament'): info['W'] = S.face['W'] * (1. if self_ else F.face['H'] / S.face['H'])      # how wide a face it was made round
        if slot == 'shoes': info['open'] = it in cuts.get('OPEN', []); info['lift'] = round(max(0., -min(y[:, 2].min() for y in Y)), 4)
        if slot not in HEAD + ('tail', 'held', 'neck', 'nails'):
            V, Q, k = [], [], 0; stiff = [n for p in cuts.get('STIFF', []) for n in names if K.match(n, p)]
            for n, o, y in zip(names, obs, Y):
                if n in stiff and slot != 'shoes': continue
                V.append(y); Q += [[i + k for i in p.vertices] for p in o.data.polygons]; k += len(y)
            if V:
                V = np.vstack(V); _, _, d = K.closest(F.skin.tree(), V, .05); bad = np.nan_to_num(d, nan=1.) < -.0015; h = covers(F.skin, V, Q); c = {}
                for (n, i), x in zip(F.skin.own, h):
                    if x: c.setdefault(n, []).append(i)
                info['covers'] = c; info['inside'] = [int(bad.sum()), len(V), round(float(-np.nanmin(d)) * 1000, 1)]
        info['stiff'] = [g for p in cuts.get('STIFF', []) if (g := [n for n in names if K.match(n, p)])]; crop(obs); info['tris'] = sum(len(p.vertices) - 2 for o in obs for p in o.data.polygons); info['parts'] = {}
        for n, o in zip(names, obs): info['parts'][n] = {k: S.info['parts'][n].get(k) for k in ('mat', 'kind', 'sym')}; o.name = n
        if slot == 'face': info['face'] = {k: v for k, v in S.face.items()}; q = S.face; g = hf(A([[q['W'], q['ny'], q['chin']], [0, q['ny'], q['chin'] + q['H']]])); info['face'] = dict(part=q['part'], W=float(g[0, 0]), chin=float(g[0, 2]), H=float(g[1, 2] - g[0, 2]), ny=float(g[0, 1])) if not self_ else dict(q); info['expr'] = S.info.get('expr')
        if cuts.get('JAW', {}).get(it):                                    # after all else: its rows are measured on the frame, from the chin and eye line she has there
            j = cuts['JAW'][it]; f0 = info['face']; go = J.bend(j['rows'], f0, j.get('under')); o = obs[names.index(f0['part'])]; [through(q, go) for q in obs]; far = max(np.linalg.norm(K.xyz(q) - y, axis=1).max() for q, y in zip(obs, Y)) * 1000; info['jaw'] = {k: v for k, v in j.items() if k != 'line'}; n = 0; more = J.soften(o, f0, j['soft']) if j.get('soft') else 0; info['tris'] += more
            if j.get('line'): from mq.wear import main_colour; n = J.unline(o, j['line'], main_colour([o]), f0)
            print(f"JAW {it}: rounder by up to {far:.0f} mm, {more} triangles more, {n} texels of its painted line off")
        info['kinds'] = {n: w for n, w in S.rig.get('kinds', S.cls).items() if n in names and w in ('head', 'hair', 'shoe', 'band', 'skirt', 'sleeve', 'cloth', 'suit', 'tight', 'tail', 'span') or n in names and w.split(':')[0] in ('on', 'over', 'tail')}; keep(obs, f"{lib}/{cuts['KIND']}/{it}", info)
        print(f"ITEM {it}: {len(names)} parts, {info['tris']} triangles" + (f", {info['inside'][0]} of {info['inside'][1]} points inside her, the worst {info['inside'][2]} mm; hides {sum(map(len, info['covers'].values()))} of her ({covers.n} before its edge)" if 'inside' in info else '') + (f", lifts her {info['lift'] * 1000:.0f} mm" if info.get('lift') else ''))

def take(ws, kind, it, lib):
    F = Frame(lib, kind); slot, name = it.split('/'); info = json.load(open(ws + '/out/build.json')); ob = {n: o for n, o in load(ws + '/out/model.blend').items() if n in info['parts']}; kd = K.cKDTree(F.skin.V); out = dict(slot=slot, name=name, kind=kind, of='made:' + name, layer=dict(under=0, socks=1, bottom=2, dress=2, top=3, shoes=3, waist=4, neck=4, arm=4, hat=5).get(slot, 0), stiff=[], faults=[], W=F.face['W'], params=info.get('params', {}), parts={n: {k: v.get(k) for k in ('mat', 'kind', 'sym')} for n, v in info['parts'].items()}, tris=info['tris'])
    for n, o in ob.items(): X = K.xyz(o); weigh(o, [[('head', 1.)]] * len(X) if slot in HEAD + ('hair_top',) else [F.skin.W[i] for i in kd.query(X)[1]]); o.name = n
    if slot in ('hair', 'hair_top'): U = np.linalg.norm(F.skull.unit(np.vstack([K.xyz(o) for o in ob.values()])), axis=1); print(f'HAIR lies {U.min():.3f} to {U.max():.3f} from the middle of the egg (1 is its surface; under 1.0 it is inside the scalp)')
    if slot not in HEAD + ('hair_top', 'tail', 'held', 'neck', 'nails'):
        V, Q, k = [], [], 0
        for o in ob.values(): y = K.xyz(o); V.append(y); Q += [[i + k for i in p.vertices] for p in o.data.polygons]; k += len(y)
        c = {}; [c.setdefault(n, []).append(i) for (n, i), x in zip(F.skin.own, covers(F.skin, np.vstack(V), Q)) if x]; out['covers'] = c
    from mq.rig import Rig; from types import SimpleNamespace as NS; conf = Rig.model_conf(NS(ws=ws)); out['kinds'] = {n: w for n, w in conf.get('classes', {}).items() if n in ob}      # RIG = dict(classes={...}, open=True) in its model.py: what a piece is to the rig, where the rig would take it for something else; a shoe her toes are seen in
    if slot == 'shoes': out['open'] = bool(conf.get('open'))
    crop(list(ob.values())); keep(list(ob.values()), f'{lib}/{kind}/{it}', out); print(f"ITEM {it}: {len(ob)} parts, {info['tris']} triangles; parameters: {', '.join(out['params']) or 'none'}")

if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:]; bpy.ops.wm.read_factory_settings(use_empty=True); e = {}
    if a[0] == 'take': take(os.path.abspath(a[1]), a[2], a[3], os.path.abspath(a[4])); sys.exit()
    exec(open(a[2]).read(), e); run = os.path.abspath(a[1]); lib = os.path.abspath(a[3])
    frame(run, e, lib) if a[0] == 'frame' else items(run, e, lib, a[4:])
