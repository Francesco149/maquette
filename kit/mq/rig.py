"""Rig: a VRM-named skeleton and smooth weights for every part of a built model, with no ML and no hand work.
  blender -b --disable-autoexec out/model.blend -P mq/rig.py -- WORKSPACE      (./mq.sh rig)
Writes out/rig.blend, out/rig.glb, out/rig.json (bones, chains, classes, weight faults).

Where the bones come from: the joints the body marks (build.json `joints`), the hands' own shape (fingertips are the
far ends of the hand's surface from the wrist, knuckles are where a finger's cross-section widens into the palm), the
feet's shoe parts, the face (head pivot under the chin).
What each part is, sort.py says from its shape and place (`RIG = dict(classes={'part': 'word'})` overrides). How the parts are weighted:
  skin   the body and the hands: heat weights solved on the surface (Baran & Popovic 2007), each vertex heated by
         the nearest bone it can see, so an arm never pulls the torso beside it and a finger never its neighbour
  head   face, eyes, mouth, ears, hair that stays on the skull: all on the head
  cloth  copies the weights of the skin under it, then smoothed over its own edges so it never tears; worn on the trunk no arm moves it
  suit   trousers, shorts, overalls: the same with every limb it goes round, and the skin under it goes with it
  tight  a skirt or dress that clings: with the thighs under it, half and half between them
  tail   a tail, a hanging ear: a chain of its own from where it is rooted
  on     stiff: on one bone, or with the spot of the part it sits on · over: bends with the part it lies on · span: held at both ends
  sleeve cloth on one arm: a tight one copies that arm; a wide one is cloth with bones of its own (sleeve.py)
  skirt  cloth round both legs: a ring of chains off the hips (they follow the legs and swing, see anim.py)
  hair   hair hanging below the head: chains off the head, grouped by where they hang (back, sides)
  shoe   anything worn on the foot and no higher than the ankle: rigid on the foot
  band   a sash, belt or bow round the waist: one stiff piece with whatever is tucked into it
What lies together moves together (layers()): outer cloth and lining, the walls of a pleat, both sides of a sewn seam get the same
weights because weights are blurred through space, not only along a part's own edges. an early run found most of this by hand (30 patches
of `RIG['paint']`, two hours); these rules are that work made general.
Every vertex gets at most four bones, weights summing to one."""
import bpy, bmesh, sys, os, json, math, hashlib, pickle
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mq import soft, yield_
from mq import sort, mantle, rider
from mq import over
from mq.motion import THIGH
from mq import sleeve as SL                                              # brings SciPy along (deps.py)
from mq import fasten, slip
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy.sparse.csgraph import dijkstra

HUM = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'head']
FING = ['Thumb', 'Index', 'Middle', 'Ring', 'Little']
SEG = {'Thumb': ['Metacarpal', 'Proximal', 'Distal']}
for f in FING[1:]: SEG[f] = ['Proximal', 'Intermediate', 'Distal']
HEADMATS = {'face', 'eye', 'mouth', 'eyecell', 'mouthcell'}
SIDE, BONE, CHAINS = .05, .085, 10                                       # locks no further from each other than this all the way down hang on one chain; a bone of it is about this long; no more chains than this, else the nearest share one

def side(s): return 'left' if s == '.L' else 'right'

class Rig:
    def __init__(s, ws):
        s.ws = ws; s.info = json.load(open(ws + '/out/build.json')); s.J = {k: Vector(v['at']) for k, v in s.info['joints'].items()}
        s.R = {k: v['r'] for k, v in s.info['joints'].items()}; s.bones = {}; s.parent = {}; s.chains = {}; s.cls = {}; s.faults = []
        s.ob = {o.name: o for o in bpy.data.objects if o.type == 'MESH' and not o.get('held')}; s.conf = s.model_conf()

    def model_conf(s):
        """RIG = dict(...) in clips.py (else model.py), read without running the file."""
        f = s.ws + '/clips.py' if os.path.exists(s.ws + '/clips.py') and '\nRIG = ' in open(s.ws + '/clips.py').read() else s.ws + '/model.py'
        src = '\n' + open(f).read(); i = src.find('\nRIG = ')
        if i < 0: return {}
        j = src.find('\n', i + 1); depth = 0; k = i + 7
        while k < len(src):
            depth += src[k] in '([{'; depth -= src[k] in ')]}'; k += 1
            if depth == 0 and src[k - 1] in ')]}': break
        return eval(src[i + 7:k], {'dict': dict, 'math': math})

    def V(s, n): o = s.ob[n]; return np.array([v.co for v in o.data.vertices])

    # ------------------------------------------------------------ classes
    def tri(s, n): return np.array([[p.vertices[0], p.vertices[i], p.vertices[i + 1]] for p in s.ob[n].data.polygons for i in range(1, len(p.vertices) - 1)], int).reshape(-1, 3)

    def classify(s):
        """kind: what sort.py calls each part, in full; cls: what the rest of the kit needs to know of it."""
        s.sorted = sort.sort({n: (s.V(n), s.tri(n), o.get('mat', '')) for n, o in s.ob.items()}, s.info, s.conf.get('classes')); s.kind = dict(s.sorted.kind)
        for n, k in list(s.kind.items()):
            w, _, x = k.partition(':'); end = s.end_of(n)
            s.cls[n] = {'suit': 'cloth', 'tight': 'cloth', 'on': 'cloth', 'span': 'cloth', 'tail': 'hair', 'over': 'hair' if s.kind.get(end, '').startswith('tail') else 'cloth'}.get(w, w)
            if end in s.kind and s.kind[end] == 'head' and w in ('on', 'over'): s.cls[n] = 'head'; s.kind[n] = 'head'
        for n in s.conf.get('classes', {}):
            if n not in s.ob: s.faults.append(f'RIG classes: no part {n}')

    def end_of(s, n):
        """What a piece sits on in the end: a card on a board on a skirt."""
        for _ in range(9):
            w, _, x = s.kind.get(n, '').partition(':')
            if w not in ('on', 'over') or x == n: return n
            n = x
        return n

    def word(s, n): return s.kind.get(n, '').split(':')[0]

    # ------------------------------------------------------------ skeleton
    def add(s, name, head, tail, parent, roll_to=(0, -1, 0)):
        s.bones[name] = (Vector(head), Vector(tail), Vector(roll_to)); s.parent[name] = parent

    def skeleton(s):
        J, R = s.J, s.R; B = s.V('body'); face = s.info.get('face') or {}
        cy = lambda z: float(np.median(B[np.abs(B[:, 2] - z) < .01][:, 1])) if (np.abs(B[:, 2] - z) < .01).sum() > 3 else 0.
        hipz = (J['hip.L'].z + J['hip.R'].z) / 2; neckz = J['neck'].z; sz = J['shoulder.L'].z
        pivot = neckz + R['neck'] * .5                                  # the head turns on the top of the neck
        zs = [hipz, hipz + (sz - hipz) * .22, hipz + (sz - hipz) * .5, hipz + (sz - hipz) * .8, sz + (pivot - sz) * .35, pivot]
        P = [Vector((0, cy(z), z)) for z in zs]
        top = max(o.bound_box[i][2] + o.location.z for o in s.ob.values() for i in range(8))
        for i, n in enumerate(HUM[:-1]): s.add(n, P[i], P[i + 1], HUM[i - 1] if i else None)
        s.add('head', P[-1], Vector((0, P[-1].y, top)), 'neck')
        for sx in '.L', '.R':
            sd = side(sx); sh = J['shoulder' + sx]; el = J['elbow' + sx]; wr = J['wrist' + sx]
            s.add(sd + 'Shoulder', Vector((sh.x * .2, sh.y, sz + (pivot - sz) * .2)), sh, 'upperChest')
            s.add(sd + 'UpperArm', sh, el, sd + 'Shoulder'); s.add(sd + 'LowerArm', el, wr, sd + 'UpperArm')
            s.hand(sx)
            hp = J['hip' + sx]; kn = J['knee' + sx]; an = J['ankle' + sx]
            s.add(sd + 'UpperLeg', hp, kn, 'hips'); s.add(sd + 'LowerLeg', kn, an, sd + 'UpperLeg')
            s.foot(sx)

    def foot(s, sx):
        """Ball and tip of the foot from the lowest parts on that side (shoes, socks, else the body)."""
        sd = side(sx); an = s.J['ankle' + sx]; sg = 1 if sx == '.L' else -1
        pts = [s.V(n) for n in s.ob if s.cls.get(n) in ('cloth', 'skin', 'shoe') and n != 'body' and (s.V(n)[:, 2].max() < an.z + s.R['ankle' + sx] * 4) and np.sign(s.V(n)[:, 0].mean()) == sg]
        B = s.V('body'); pts.append(B[(B[:, 2] < an.z + .01) & (np.sign(B[:, 0]) == sg)]); P = np.vstack([p for p in pts if len(p)])
        tip = P[P[:, 1].argmin()]; ln = an.y - tip[1]; ball = Vector((an.x + (tip[0] - an.x) * .7, an.y - ln * .72, max(P[:, 2].min() + .012, an.z * .35)))
        s.add(sd + 'Foot', an, ball, sd + 'LowerLeg', (0, 0, 1)); s.add(sd + 'Toes', ball, Vector((ball.x + (tip[0] - an.x) * .3, tip[1], ball.z)), sd + 'Foot', (0, 0, 1))

    def hand(s, sx):
        """Fingertips: far points of the hand surface from the wrist; knuckles: where the cross-section widens."""
        sd = side(sx); n = 'hand' + sx; o = s.ob[n]; V = s.V(n); wr = s.J['wrist' + sx]
        E = np.array([e.vertices for e in o.data.edges]); L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        G = sparse.coo_matrix((np.r_[L, L], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(V),) * 2).tocsr()
        seed = np.argsort(np.linalg.norm(V - np.array(wr), axis=1))[:8]; D = dijkstra(G, indices=seed, min_only=True)
        size = D.max(); known = s.info.get('hands', {}).get(n)
        if known: chain = {f: [np.array(p) for p in known[f]] for f in FING}; knuck = {f: c[0] for f, c in chain.items()}      # the kit's own hand (limbs.py) knows its knuckles
        else:
            found = s.find_fingers(n, V, E, G, D, size, wr)
            if not found: return s.add(sd + 'Hand', wr, Vector(V.mean(0)) + (Vector(V.mean(0)) - wr) * .3, sd + 'LowerArm')
            chain, knuck = found
        thumb = chain['Thumb'][3]
        mid = np.mean([knuck[f] for f in FING[1:]], 0)
        back = np.cross(knuck['Index'] - knuck['Little'], mid - np.array(wr)); back /= np.linalg.norm(back)   # the palm's plane: wrist and knuckles
        if np.dot(back, thumb - mid) > 0: back = -back                 # the thumb folds toward the palm, so the back faces away from it
        s.add(sd + 'Hand', wr, Vector(mid), sd + 'LowerArm', back)
        for f in FING:
            pts = chain[f]; prev = sd + 'Hand'
            for i, sg in enumerate(SEG[f]):
                nm = sd + f + sg; s.add(nm, pts[i], pts[i + 1], prev, back); prev = nm
        s.hand_info = getattr(s, 'hand_info', {}); s.hand_info[sx] = dict(size=float(size), back=back.tolist())

    def find_fingers(s, n, V, E, G, D, size, wr):
        """Anybody else's hand: fingertips are the far points of its surface from the wrist, knuckles where the cross-section widens."""
        tips = []
        for _ in range(5):                                             # farthest-first, each far from the tips found
            ok = np.ones(len(V), bool)
            for t in tips: ok &= dijkstra(G, indices=t) > size * .32
            if not ok.any(): break
            tips.append(int(np.argmax(np.where(ok, D, -1))))
        if len(tips) < 5: s.faults.append(f'{n}: found {len(tips)} fingertips, need 5'); return None
        a = V.mean(0) - np.array(wr); a /= np.linalg.norm(a)
        reach = [np.dot(V[t] - wr, a) for t in tips]; th = tips[int(np.argmin(reach))]; rest = [t for t in tips if t != th]
        sv = V[th] - V.mean(0); sv -= a * np.dot(sv, a); sv /= np.linalg.norm(sv)
        rest.sort(key=lambda t: -np.dot(V[t], sv))                     # index next to the thumb
        order = [th] + rest; DT = np.array([dijkstra(G, indices=t) for t in order]); lab = DT.argmin(0)
        web = {}                                                       # the web between two fingers: the highest point where their regions meet
        for a_ in range(4):
            m = (lab[E[:, 0]] == a_) & (lab[E[:, 1]] == a_ + 1) | (lab[E[:, 0]] == a_ + 1) & (lab[E[:, 1]] == a_)
            if m.any(): web[a_] = float(D[E[m].ravel()].max())
        knuck = {}; chain = {}
        for fi, (f, t) in enumerate(zip(FING, order)):
            ws = [web[k] for k in (fi - 1, fi) if k in web]
            if f == 'Thumb': L = D[t] * .85                                # the thumb runs from near the wrist (its metacarpal is in the palm)
            else: L = max(D[t] * .3, (D[t] - (np.mean(ws) if ws else D[t] * .45)) * 1.12)
            Dt = DT[fi]; band = L / 10; mine = lab == fi; cen = []
            for d in np.linspace(0, L, 11)[1:]:
                m = mine & (np.abs(Dt - d) < band * .6)
                if m.sum() < 3: m = np.abs(Dt - d) < band
                if m.sum() < 1: m = np.argsort(np.abs(Dt - d))[:4]
                cen.append(V[m].mean(0))
            base = cen[-1]; tipc = V[t] - (V[t] - cen[0]) * .3; knuck[f] = base
            line = np.array([base] + cen[-2::-1] + [tipc]); cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            at = lambda f_: np.array([np.interp(f_ * cum[-1], cum, line[:, i]) for i in range(3)])
            fr = (0, .48, .76, 1) if f != 'Thumb' else (0, .4, .72, 1)
            chain[f] = [at(x) for x in fr]
        return chain, knuck

    # ------------------------------------------------------------ chains (hair, sleeves, skirt)
    def chain(s, name, pts, parent, n_roll=(0, -1, 0)):
        names = []
        for i in range(len(pts) - 1):
            nm = f'{name}.{i}'; s.add(nm, pts[i], pts[i + 1], parent if i == 0 else names[-1], n_roll); names.append(nm)
        s.chains[name] = names; return names

    def hair_chains(s):
        """Locks that hang side by side all the way share a chain; what hangs in front of a shoulder and what hangs behind it do not, however near they begin. What is tied into a lock further down (a braid's ribbon and brush) hangs from it, and a cord round several makes one of them.
        As many bones as a chain is long: where a lock leaves her breast it wants a joint, three spread over all of it cut that corner."""
        parts = [n for n, c in s.kind.items() if c == 'hair']
        if not parts: return
        root = s.J['neck'].z + s.R['neck'] * 1.5; s.hair = {}; V = {n: s.V(n) for n in parts}; low = {n: v[v[:, 2] < root] for n, v in V.items()}; parts = [n for n in parts if len(low[n]) >= 4]
        if not parts: return
        def middle(X, z, w): m = np.abs(X[:, 2] - z) < w; return X[m].mean(0) if m.any() else X[np.abs(X[:, 2] - z).argsort()[:4]].mean(0)
        def apart(a, b):
            """How far two locks are from each other at most, over the heights both have."""
            A, B = low[a], low[b]; hi, lo = min(A[:, 2].max(), B[:, 2].max()), max(A[:, 2].min(), B[:, 2].min()); w = .012 if hi - lo > .01 else .015; return max(np.linalg.norm(middle(A, z, w) - middle(B, z, w)) for z in (np.linspace(hi - .005, lo + .005, 5) if hi - lo > .01 else [(hi + lo) / 2]))
        own = [n for n in parts if V[n][:, 2].max() > root - .04] or parts; D = {(a, b): apart(a, b) for a in own for b in own if a < b}; G = [[n] for n in own]
        while len(G) > 1:
            d, i, j = min((max(D[min(a, b), max(a, b)] for a in A for b in C), i, j) for i, A in enumerate(G) for j, C in enumerate(G) if i < j)
            if d > SIDE and len(G) <= CHAINS: break
            G[i] += G.pop(j)
        for n in sorted((n for n in parts if n not in own), key=lambda n: -V[n][:, 2].max()):
            X = V[n][V[n][:, 2] > V[n][:, 2].max() - .02]; d = [min(np.sort(sort.KD(V[m]).query(X)[0])[:3].mean() for m in g) for g in G]; i = int(np.argmin(d)); tied = [j for j in range(len(G)) if j != i and max(d[i], d[j]) < .006]; G[i] += [n]; [G[i].extend(G[j]) for j in tied]; G = [g for j, g in enumerate(G) if j not in tied]
        for g in sorted(G):
            X = np.vstack([low[n] for n in g]); c = X.mean(0); phi = math.degrees(math.atan2(c[0], c[1])); nm = 'hair_c' if abs(phi) < 18 else 'hair_b' if abs(phi) < 55 else 'hair_s' if abs(phi) < 120 else 'hair_f'; sd = '' if nm == 'hair_c' else '.L' if phi > 0 else '.R'
            nm = next(q for q in (nm + str(i or '') + sd for i in (0, *range(2, 99))) if q not in s.hair); lo = X[:, 2].min(); tied = [low[n] for n in g if n not in own]; cord = over.narrow(X, root, tied, np.vstack([np.zeros((0, 3))] + [low[n] for q in G if q is not g for n in q])); J, end = cord or (list(np.linspace(root, lo, int(np.clip(math.ceil((root - lo) / BONE), 2, 5)) + 1)), False); pts = [Vector((*middle(X, z, max(.015, (root - lo) / (2.7 * len(J) - 2.7)))[:2], z)) for z in J]
            pts[0] = Vector((pts[0].x * .8, pts[0].y * .8, root)); s.chain(nm, pts, 'head'); s.hair[nm] = dict(parts=g, root=root, zmin=lo, z=[float(z) for z in J], tied=end, limp=bool(cord) and not end, cord=bool(cord))

    def arm_axis_dist(s, X, sx):
        sd = side(sx); d = np.full(len(X), 9.)
        for b in (sd + 'UpperArm', sd + 'LowerArm'):
            p, q = np.array(s.bones[b][0]), np.array(s.bones[b][1]); t = np.clip(((X - p) @ (q - p)) / ((q - p) @ (q - p)), 0, 1)
            d = np.minimum(d, np.linalg.norm(X - p - t[:, None] * (q - p), axis=1))
        return d

    def arm_round(s, sx):
        """The arm as the cloth feels it: three radii (shoulder, elbow, wrist) with straight walls between them, as marked and never less than her skin and 3 thousandths of air: a full arm in a cloth that knows only a slim one comes through it."""
        sh, el, wr = s.R['shoulder' + sx] * 1.08, s.R['elbow' + sx] * .96, s.R['wrist' + sx] * 1.4; X = s.V('body'); sd = side(sx); r = {}
        for b, T in (('UpperArm', (.4, .55, .7, .85, 1.)), ('LowerArm', (.12, .3, .45))):
            p, q = (np.array(v) for v in s.bones[sd + b][:2]); t = (X - p) @ (q - p) / ((q - p) @ (q - p)); d = np.linalg.norm(X - p - t[:, None] * (q - p), axis=1)
            for u in T: m = (np.abs(t - u) < .09) & (d < 2.2 * s.R['elbow' + sx]); r[b, u] = float(np.percentile(d[m], 80)) + .003 if m.sum() > 5 else 0.
        el = max(el, r['UpperArm', 1.], *((v - u * wr) / (1 - u) for (b, u), v in r.items() if b == 'LowerArm')); sh = max(sh, *(min((v - u * el) / (1 - u), sh * 1.3) for (b, u), v in r.items() if b == 'UpperArm' and u < .8)); return [sh, el, wr]

    def sew(s, n, top):
        """A wide sleeve's cloth made ready to move (on rig.blend; the model keeps its own): one layer fine enough to fold, its lining the same points a hair further in, a hem (sleeve.py)."""
        o = s.ob[n]; me = o.data; V = s.V(n); P_ = me.polygons; F = [list(p.vertices) for p in P_]; uv = me.uv_layers.active; UV = [[tuple(uv.data[i].uv) if uv else (0., 0.) for i in p.loop_indices] for p in P_]; k = int(o.get('shell', 0))
        inner = [min(f) >= k for f in F] if k else s.inner_faces(n, [(p.center.copy(), p.normal.copy(), list(p.vertices)) for p in P_], BVHTree.FromPolygons([tuple(v) for v in V], F))
        raw = V, F, UV, inner, np.array(top), k; X, F, UV, m, hole, tube = SL.prepare(*raw); Q = [f for f in F if max(f) < m]
        if s.grip(X[:m], Q, hole, '.L' if V[:, 0].mean() > 0 else '.R'): X, F, UV, m, hole, tube = SL.prepare(*raw, shut=True); Q = [f for f in F if max(f) < m]
        F, UV = SL.split(X, F, UV, m); nw = bpy.data.meshes.new(n); nw.from_pydata(X.tolist(), [], F); nw.update(); l = nw.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.vstack([np.array(u) for u in UV]).astype(np.float32).ravel())
        for mt in me.materials:                                          # one-sided: where a tight fold pushes the lining out through the cloth (or the other way round) its back is not drawn, and one sees what belongs there
            one = bpy.data.materials.get(mt.name + '_sleeve') or mt.copy(); one.name = mt.name + '_sleeve'; one.use_backface_culling = tube; nw.materials.append(one)
        nw.shade_smooth(); o.data = nw; o['shell'] = m; return X[:m], Q, hole, tube

    def armhole(s, X, F, hole, on=.006, deep=.05):
        """A sleeve whose open end is tucked in under the armhole (a hoodie, a jacket) is sewn where it meets the robe's edge, and all it has further in goes along: held by its own end only, the edge hung free and she stood in a hole up to the armpit with her arms up. One that ends on the edge (a kimono's) stays as it is."""
        from scipy.spatial import cKDTree
        P = [np.zeros((0, 3))]
        for t in s.tops():
            V = s.V(t); P += [V[a] + (V[b] - V[a]) * u for L in SL.loops_of([list(p.vertices) for p in s.ob[t].data.polygons]) for a, b in [(np.array(L), np.array(L[1:] + L[:1]))] for u in (0., .25, .5, .75)]
        P = np.vstack(P)
        if not len(P) or not len(hole): return hole
        d = cKDTree(P).query(X)[0]
        if np.median(d[hole]) < .004: return hole
        a = dijkstra(SL.graph(X, F)[2], directed=False, indices=hole).min(0); m = np.flatnonzero((d < on) & (a < deep))
        if (d[m] < .0015).sum() < 8: return hole                             # (only near it: a sleeve beside a robe, sewn at its own end)
        return sorted(set(hole) | {int(i) for i in np.flatnonzero(a <= a[m][cKDTree(X[m]).query(X)[1]] + 1e-6)})

    def grip(s, X, F, hole, sx):
        """The cuff of a wide sleeve that ends in a narrow ring round the wrist or the hand: knitted or buttoned, it holds on there, and goes with them. As loose cloth it crumpled and the fingers came through it. -> its points, none for an open sleeve."""
        el, wr = (np.array(s.bones[side(sx) + 'LowerArm'][k]) for k in (0, 1)); ln = np.linalg.norm(wr - el); ax = (wr - el) / ln; u = (X - el) @ ax; r = np.linalg.norm(X - el - u[:, None] * ax, axis=1); R = s.R['wrist' + sx]
        for L in SL.loops_of(F):
            if set(L) & set(hole) or r[L].mean() > 2.4 * R or r[L].max() > 3.2 * R or u[L].mean() < .6 * ln: continue
            return [int(i) for i in np.flatnonzero((u > u[L].max() - max(.022, 1.2 * R)) & (r < 1.45 * r[L].mean())) if i not in set(hole)]
        return []

    def sleeve_chains(s):
        """A wide sleeve is cloth with bones of its own, spread over it (sleeve.py); a tight one follows its arm."""
        s.sleeve = {}; s.sheets = {}; s.sheet_w = {}; s.sheet_D = {}; s.grips = {}
        for n, c in s.cls.items():
            if c != 'sleeve': continue
            V = s.V(n); sx = '.L' if V[:, 0].mean() > 0 else '.R'; sd = side(sx); a0, el, wr = s.bones[sd + 'UpperArm'][0], s.bones[sd + 'LowerArm'][0], s.bones[sd + 'LowerArm'][1]; wide = (bool(s.ob[n].get('shell', 0)) or SL.wide(V, a0, el, wr, s.R['elbow' + sx])) and not mantle.short(s, V, sx); s.sleeve[n] = dict(side=sx, chain=None, sheet=wide)
            if wide and yield_.rolled(s, n, a0, el, wr): wide = s.sleeve[n]['sheet'] = False; s.sleeve[n]['rolled'] = True
            if not wide: continue
            X, F, hole, tube = s.sew(n, a0); hole = s.armhole(X, F, hole); X = slip.join(s, n, X, F, hole); at, D = SL.bones(X, F, hole, int(s.conf.get('cloth', {}).get('bones', SL.K_BONES))); nm = f'sleeve_{sd}' + ('' if not any(v['side'] == sd for v in s.sheets.values()) else 'b'); y, z = SL.frame(X, F, at); names = [f'{nm}{k + 1:02d}' for k in range(len(at))]
            for k, i in enumerate(at): p = Vector(X[i]); near = lambda q, r: (p - q - (r - q) * max(0., min(1., (p - q).dot(r - q) / (r - q).length_squared))).length; s.add(names[k], p, p + Vector(y[k]) * .025, sd + ('UpperArm' if near(a0, el) < near(el, wr) else 'LowerArm'), Vector(z[k]))
            edge = [i for L in SL.loops_of(F) if not set(L) & set(hole) for i in L] or list(range(len(X))); s.chains[nm] = names; s.sheet_w[n] = SL.weights(D); s.sheet_D[n] = D; s.sheets[n] = dict(side=sd, name=nm, tube=tube, tuck=SL.TUCK, bones=names, cloth=len(X), quads=F, pins=list(hole), grip=s.grip(X, F, hole, sx), corner=int(min(edge, key=lambda i: X[i][2])), cuff=int(max(edge, key=lambda i: X[i][2])), watch=[int(i) for i in sorted(edge)[::max(1, len(edge) // 12)]] + [int(i) for i in at[::3]],
                arm=s.arm_round(sx))
            if s.sheets[n]['grip']: s.grips[sx[1:]] = np.array(X)[s.sheets[n]['grip']] * [1 if sx == '.L' else -1, 1, 1]

    def skirt_chains(s, N=8):
        s.skirt = {}
        for n, c in s.cls.items():
            if c != 'skirt': continue
            V = s.V(n); top = min(V[:, 2].max() - .015, s.J['hip.L'].z + .36 * (s.J['shoulder.L'].z - s.J['hip.L'].z)); held = [s.V(m)[:, 2].min() for m, k in s.kind.items() if k == 'band' and s.V(m)[:, 2].min() - .01 < top < s.V(m)[:, 2].max() + .03]; top = min([top] + [z + .008 for z in held]); hem = V[:, 2].min(); ang = np.arctan2(V[:, 0], -V[:, 1])
            rad = np.hypot(V[:, 0], V[:, 1] - s.bones['hips'][0].y)
            names = []
            for k in range(N):
                th = 2 * math.pi * k / N; da = np.abs((ang - th + math.pi) % (2 * math.pi) - math.pi) < math.pi / N
                pts = []
                for z in (top, (top + hem) / 2, hem):
                    m = da & (np.abs(V[:, 2] - z) < .02); r_ = np.percentile(rad[m], 70) if m.sum() > 2 else rad[da].max()
                    r_ = r_ * .95; pts.append(Vector((math.sin(th) * r_, s.bones['hips'][0].y - math.cos(th) * r_, z)))
                nm = f'skirt{k}'; s.chain(nm, pts, 'hips', (math.sin(th), -math.cos(th), 0)); names.append(nm)
            s.skirt[n] = dict(chains=names, top=float(top), hem=float(hem), N=N)

    def tail_chains(s):
        """A tail, a long ear: bones along its middle, from where it is rooted to its tip, on the bone of her trunk (or head) nearest its root."""
        s.tails = {}
        for n, k in s.kind.items():
            if not k.startswith('tail'): continue
            said = k.partition(':')[2]; q = s.sorted.strung.get(n) or s.sorted.reach(n, [m for m in s.ob if m != n and s.end_of(m) != n and not m.startswith('hand') and s.word(m) not in ('tail', 'hair')]); V = s.V(n)
            if q is None: s.faults.append(f'{n}: too small for a chain'); continue
            N = int(np.clip(round(q['length'] / max(q['thick'] * 1.6, .035)), 2, 6)); us = np.linspace(0, 1, N + 1); P = [V[np.abs(q['u'] - u) <= max(.5 / N * .7, np.sort(np.abs(q['u'] - u))[min(3, len(V) - 1)])].mean(0) for u in us]; P[0] = V[q['u'] < .06].mean(0); P[-1] = V[q['u'] > .94].mean(0)
            b = said if said in s.bones else min(('hips', 'spine', 'chest', 'upperChest') if P[0][2] < s.J['neck'].z else ('head',), key=lambda b: abs((s.bones[b][0].z + s.bones[b][1].z) / 2 - P[0][2]))
            s.chain('tail_' + n, [Vector(p) for p in P], b); s.tails[n] = dict(u=q['u'], parent=b, off=q['off'])

    def tail_weights(s):
        for n, t in s.tails.items():
            ch = s.chains['tail_' + n]; N = len(ch); x = t['u'] * N; W = np.stack([np.clip(1 - np.abs(np.clip(x, .5, N - .5) - (k + .5)), 0, 1) for k in range(N)], 1); f = np.clip(1 - t['u'] / .1, 0, 1)[:, None]      # its root stays with her
            s.weights[n] = ([t['parent']] + ch, np.hstack([f, W * (1 - f)]))

    # ------------------------------------------------------------ weights
    def build_armature(s):
        bad = [n for n, (h, t, r) in s.bones.items() if not all(map(math.isfinite, list(h) + list(t)))]
        if bad: raise RuntimeError(f'bones at no place: {bad}')
        a = bpy.data.armatures.new('rig'); s.arm = bpy.data.objects.new('rig', a); bpy.context.scene.collection.objects.link(s.arm)
        bpy.context.view_layer.objects.active = s.arm; bpy.ops.object.mode_set(mode='EDIT')
        for n, (h, t, r) in s.bones.items():
            b = a.edit_bones.new(n); b.head, b.tail = h, t
            if (t - h).length < 1e-4: b.tail = h + Vector((0, 0, .005))
            b.align_roll(r)
        for n, p in s.parent.items():
            if p: a.edit_bones[n].parent = a.edit_bones[p]; a.edit_bones[n].use_connect = False
        bpy.ops.object.mode_set(mode='OBJECT')

    def girth(s):
        """How thick her thighs really are, at five places from hip to knee (motion.follow lifts a short skirt by it)."""
        out = []; X = np.vstack([s.V(n) for n, k in s.kind.items() if n == 'body' or k == 'suit'])
        for t in THIGH:
            r = []
            for sx, sg in (('.L', 1), ('.R', -1)): p, q = np.array(s.J['hip' + sx]), np.array(s.J['knee' + sx]); u = (X - p) @ (q - p) / ((q - p) @ (q - p)); d = np.linalg.norm(X - p - u[:, None] * (q - p), axis=1); m = (np.abs(u - t) < .1) & (d < 2.2 * s.R['hip' + sx]) & (np.sign(X[:, 0]) == sg); r.append(np.percentile(d[m], 85) if m.sum() > 3 else s.R['hip' + sx])
            out.append(float(np.mean(r)))
        s.arm['mq_girth'] = out

    def segs(s, names):
        return np.array([s.bones[n][0] for n in names]), np.array([s.bones[n][1] for n in names])

    def seg_dist(s, X, names):
        P, Q = s.segs(names); D = Q - P; L2 = (D * D).sum(1) + 1e-12
        t = np.clip(np.einsum('nk,bk->nb', X, D) - (P * D).sum(1)[None], 0, None) / L2[None]; t = np.clip(t, 0, 1)
        C = P[None] + t[..., None] * D[None]; return np.linalg.norm(X[:, None] - C, axis=2), C

    def skin_weights(s):
        """Heat weights over the body and both hands as one surface (the hands stitched to the wrists)."""
        names = ['body'] + [n for n, c in s.cls.items() if c == 'skin' and n != 'body']
        Vs, Fs, off = [], [], 0; s.skin_index = {}
        for n in names:
            me = s.ob[n].data; V = s.V(n); F = []
            for p in me.polygons:
                v = list(p.vertices); F += [[v[0], v[i], v[i + 1]] for i in range(1, len(v) - 1)]
            Vs.append(V); Fs.append(np.array(F) + off); s.skin_index[n] = (off, off + len(V)); off += len(V)
        V = np.vstack(Vs); F = np.vstack(Fs); n = len(V)
        # cotangent Laplacian with lumped mass
        I, Jx, W = [], [], []; M = np.zeros(n)
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            u = V[F[:, a]] - V[F[:, c]]; w = V[F[:, b]] - V[F[:, c]]; cr = np.linalg.norm(np.cross(u, w), axis=1) + 1e-12
            cot = np.clip((u * w).sum(1) / cr, 0, 8) * .5; I += [F[:, a], F[:, b]]; Jx += [F[:, b], F[:, a]]; W += [cot, cot]
            M += np.bincount(F[:, c], cr / 6, n)
        # stitch: a hand's open wrist to the body's nearest vertices
        bo = s.skin_index["body"]
        from scipy.spatial import cKDTree
        kd = cKDTree(V[bo[0]:bo[1]])
        for nm in names[1:]:
            lo, hi = s.skin_index[nm]; d, j = kd.query(V[lo:hi]); m = d < .006; ii = np.arange(lo, hi)[m]; jj = j[m] + bo[0]
            I += [ii, jj]; Jx += [jj, ii]; W += [np.full(m.sum(), 4.), np.full(m.sum(), 4.)]
        I, Jx, W = map(np.concatenate, (I, Jx, W)); A = sparse.coo_matrix((W, (I, Jx)), shape=(n, n)).tocsr(); L = sparse.diags(np.asarray(A.sum(1)).ravel()) - A
        bones = [b for b in s.bones if not any(b.startswith(c) for c in s.chains) and not b.endswith(('Eye', 'Helper', 'Twist', 'Soft'))]
        Dd, C = s.seg_dist(V, bones)
        # visibility: the straight line from the vertex to the bone must not leave the surface it starts on
        bvh = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(f) for f in F]); nb = np.argsort(Dd, axis=1)
        near = np.full(n, -1); hx = s.J['hip.L'].x
        allow = np.ones((n, len(bones)), bool)
        for k, b in enumerate(bones):                                  # a limb never reaches across the middle
            if b.startswith('left'): allow[V[:, 0] < -.003, k] = False
            if b.startswith('right'): allow[V[:, 0] > .003, k] = False
            if 'Shoulder' in b or 'UpperArm' in b:                         # a large bust is nearer to the collarbone than to the spine, and belongs to the chest all the same
                for m, d in s.info.get('soft', {}).items():
                    if m.startswith('bust'): allow[soft.reach(V, d) > .1, k] = False
        for i in range(n):
            for k in nb[i]:
                if not allow[i, k]: continue
                p = Vector(V[i]); q = Vector(C[i, k]); d = q - p; ln = d.length
                if ln < 1e-5: near[i] = k; break
                hit = bvh.ray_cast(p + d * (1e-4 / ln), d, ln - 2e-4)
                if hit[0] is None: near[i] = k; break
            if near[i] < 0: near[i] = next(k for k in nb[i] if allow[i, k])
        dmin = Dd[np.arange(n), near]; H = 1. / np.maximum(dmin, 1e-3) ** 2
        solve = factorized((L + sparse.diags(M * H)).tocsc()); Wt = np.zeros((n, len(bones)))
        for k in range(len(bones)):
            rhs = M * H * (near == k)
            if rhs.any(): Wt[:, k] = solve(rhs)
        Wt = np.clip(Wt, 0, None)
        for sd in ('left', 'right'):                                       # fingers move the hand from the palm on; the wrist is the forearm's and the hand's: a thumb that curls does not dent it
            if sd + 'Hand' not in bones: continue
            a, b = (np.array(p) for p in s.bones[sd + 'Hand'][:2]); fi = [k for k, n_ in enumerate(bones) if n_.startswith(sd) and any(x in n_ for x in ('Thumb', 'Index', 'Middle', 'Ring', 'Little'))]; t = (V - a) @ (b - a) / ((b - a) @ (b - a)); f = np.clip((t - .04) / .34, 0, 1); f = f * f * (3 - 2 * f); lost = (Wt[:, fi] * (1 - f)[:, None]).sum(1); Wt[:, fi] *= f[:, None]; Wt[:, bones.index(sd + 'Hand')] += lost
        s.skin = dict(V=V, F=F, bones=bones, W=Wt, kd=kd)
        for nm in names:
            lo, hi = s.skin_index[nm]; s.weights[nm] = (bones, Wt[lo:hi])

    def transfer(s, X, only=None, N=None):
        """Weights of the nearest point on the skin, interpolated over its triangle; with N (the cloth's normals) of the nearest that looks the same way: a suit's flank is her flank's, not the arm's hanging beside it."""
        sk = s.skin; V, F, W = sk['V'], sk['F'], sk['W']
        if only is not None:
            keep = np.isin(F, np.where(only)[0]).all(1); F = F[keep]
        bvh = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(f) for f in F]); out = np.zeros((len(X), W.shape[1])); dist = np.zeros(len(X))
        for i, x in enumerate(X):
            co, nrm, fi, d = bvh.find_nearest(Vector(x))
            if N is not None and nrm.dot(Vector(N[i])) < .1: co, nrm, fi, d = min((h for h in bvh.find_nearest_range(Vector(x), d * 2 + .02) if h[1].dot(Vector(N[i])) > .3), key=lambda h: h[3], default=(co, nrm, fi, d))
            f = F[fi]; a, b, c = (Vector(V[j]) for j in f)
            from mathutils.geometry import barycentric_transform
            bc = barycentric_transform(co, a, b, c, Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
            out[i] = W[f[0]] * bc[0] + W[f[1]] * bc[1] + W[f[2]] * bc[2]; dist[i] = d
        return out, dist

    def copy_part(s, X, src):
        """Weights of the nearest point on another (already weighted) part, and the distance to it."""
        o = s.ob[src]; V = s.V(src); F = [list(p.vertices) for p in o.data.polygons]; T = np.array([[f[0], f[i], f[i + 1]] for f in F for i in range(1, len(f) - 1)])
        _, W = s.weights[src]; bvh = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(t) for t in T]); out = np.zeros((len(X), W.shape[1])); dist = np.zeros(len(X))
        from mathutils.geometry import barycentric_transform
        for i, x in enumerate(X):
            co, nrm, fi, d = bvh.find_nearest(Vector(x)); t = T[fi]; a, b, c = (Vector(V[j]) for j in t)
            bc = barycentric_transform(co, a, b, c, Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
            out[i] = W[t[0]] * bc[0] + W[t[1]] * bc[1] + W[t[2]] * bc[2]; dist[i] = d
        return out, dist

    def outward(s, n):
        """The normals of a suit, or nothing where it has a lining (which looks the other way everywhere)."""
        N = np.array([v.normal for v in s.ob[n].data.vertices]); d, j = s.skin['kd'].query(s.V(n)); B_ = np.array([v.normal for v in s.ob['body'].data.vertices]); return N if (np.einsum('ij,ij->i', N, B_[j]) > 0).mean() > .7 else None

    def smooth(s, n, W, it=6, keep=None):
        E = np.array([e.vertices for e in s.ob[n].data.edges])
        if not len(E): return W
        deg = np.bincount(E.ravel(), minlength=len(W))[:, None] + 1e-9
        for _ in range(it):
            S = np.zeros_like(W); np.add.at(S, E[:, 0], W[E[:, 1]]); np.add.at(S, E[:, 1], W[E[:, 0]]); Wn = W * .5 + S / deg * .5
            if keep is not None: Wn[keep] = W[keep]
            W = Wn
        return W

    def ease(s, n, W, over=.1, it=80):
        """Where a suit changes from one limb to the next within a crease (a low armpit), the change is spread: going over whole from one bone to another takes `over` of the way at least, or the fold is torn out into a spike."""
        E = np.array([e.vertices for e in s.ob[n].data.edges]); X = s.V(n); L = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) + 1e-6; deg = np.bincount(E.ravel(), minlength=len(W))[:, None] + 1e-9
        for _ in range(it):
            bad = np.abs(W[E[:, 0]] - W[E[:, 1]]).sum(1) > 2 * L / over
            if not bad.any(): break
            m = np.zeros(len(W), bool); m[E[bad].ravel()] = True; S = np.zeros_like(W); np.add.at(S, E[:, 0], W[E[:, 1]]); np.add.at(S, E[:, 1], W[E[:, 0]]); W = np.where(m[:, None], W * .5 + S / deg * .5, W)
        return W

    def eased(s):
        """And under a belt a suit is the belt's all the same."""
        for n, k in s.kind.items():
            if k == 'suit': names, W = s.weights[n]; s.weights[n] = (names, s.ease(n, W / (W.sum(1, keepdims=True) + 1e-12)))
        s.tuck(('suit',))
        for n in [n for n in s.conf.get('smooth', {}) if s.kind.get(n) == 'suit']: names, W = s.weights[n]; s.weights[n] = (names, s.smooth(n, W, int(s.conf['smooth'][n])))      # here, before the skin under it learns from it
        for r in [r for r, k in s.kind.items() if k[3:] in s.bones and s.sorted.why[r].startswith('a ring')]:      # and what a collar's or a cuff's ring lies on is held by it
            for n in [n for n, k in s.kind.items() if k == 'suit']:
                b = s.kind[r][3:]; f = np.clip((2 if b in HUM else 1.4) - s.sorted.near(s.V(n), [r]) / .02, 0, 1); names, W = s.weights[n]; names = list(names)
                if f.max() < .05: continue
                if b not in names: names.append(b); W = np.hstack([W, np.zeros((len(W), 1))])
                f = f * f * (3 - 2 * f); W = W / (W.sum(1, keepdims=True) + 1e-12) * (1 - f)[:, None]; W[:, names.index(b)] += f; s.weights[n] = (names, W)

    def cloth_weights(s):
        sk = s.skin; bones = sk['bones']; bi = {b: i for i, b in enumerate(bones)}; dom = sk['W'].argmax(1)
        order = sorted(s.cls.items(), key=lambda kv: kv[1] != 'skirt')
        for n, c in order:
            X = s.V(n)
            if c == 'head': s.weights[n] = (['head'], np.ones((len(X), 1))); continue
            if c == 'shoe': s.weights[n] = ([side('.L' if X[:, 0].mean() > 0 else '.R') + 'Foot'], np.ones((len(X), 1))); continue
            if c == 'band':                                                 # on the spine bone nearest its middle
                zc = X[:, 2].mean(); b = min(('hips', 'spine', 'chest'), key=lambda k: abs((s.bones[k][0].z + s.bones[k][1].z) / 2 - zc)); s.band = dict(bone=b, lo=min(getattr(s, 'band', {}).get('lo', 9), X[:, 2].min()), hi=max(getattr(s, 'band', {}).get('hi', -9), X[:, 2].max()))
                s.weights[n] = ([b], np.ones((len(X), 1))); continue
            w = s.word(n)
            if w == 'on' and s.kind[n][3:] in s.bones: s.weights[n] = ([s.kind[n][3:]], np.ones((len(X), 1))); continue
            if w in ('on', 'over', 'span', 'tail'): continue               # after everything they sit on (mount)
            if c not in ('cloth', 'sleeve', 'skirt'): continue
            only = None
            if c == 'sleeve':
                sd = side(s.sleeve[n]['side']); arm = [bi[b] for b in bones if b.startswith(sd) and ('Arm' in b or 'Shoulder' in b or 'Hand' in b or any(f in b for f in FING))]
                only = np.isin(dom, arm) | np.isin(dom, [bi['upperChest'], bi['chest']]) & (np.abs(sk['V'][:, 0]) > s.J['shoulder.L'].x * .6)
            top_ = w == 'cloth' and s.on_trunk(X) or w in ('skirt', 'tight') and s.dress(X)
            if top_:                                                        # worn on the trunk: no arm moves it, only the collarbone at the armhole
                only = np.isin(dom, [bi[b] for b in HUM if b in bi and b != 'head'] + [bi[b] for b in ('leftShoulder', 'rightShoulder') if b in bi])
            if w == 'tight': only = np.isin(dom, [bi[b] for b in bi if b in HUM and b != 'head' or b.endswith(('Shoulder', 'UpperLeg', 'LowerLeg'))])
            if c == 'skirt' and not top_: only = np.isin(dom, [bi[b] for b in ('hips', 'spine', 'chest') if b in bi])   # the legs move it through its chains only
            W, dist = s.transfer(X, only, s.outward(n) if w == 'suit' else None)
            if top_:
                for sd in ('left', 'right'):
                    for b in [b for b in bones if b.startswith(sd) and ('Arm' in b or 'Hand' in b)]: W[:, bi[sd + 'Shoulder']] += W[:, bi[b]]; W[:, bi[b]] = 0
            tight = dist < .004                  # tight cloth (socks, sleeves at the wrist) keeps the skin's weights exactly
            if w == 'tight':                                                # one wall in front of two legs: what is between them belongs to both, or a step tears it down the middle
                r_ = np.clip(X[:, 0] / (1.8 * s.J['hip.L'].x) + .5, 0, 1); r_ = r_ * r_ * (3 - 2 * r_)
                for b in ('UpperLeg', 'LowerLeg'): both = W[:, bi['left' + b]] + W[:, bi['right' + b]]; W[:, bi['left' + b]] = both * r_; W[:, bi['right' + b]] = both * (1 - r_)
                tight = np.zeros(len(X), bool)
            W = s.smooth(n, W, 16 if w == 'suit' else 8 if w != 'cloth' else 4, keep=tight if c != 'skirt' else None); names = list(bones)
            if w == 'cloth':                                                # worn on a skirt: copy the skirt where it is nearer than the skin
                for sn in getattr(s, 'skirt', {}):
                    sk2 = s.skirt[sn]
                    if X[:, 2].min() < sk2['hem'] + (sk2['top'] - sk2['hem']) * .4: continue      # socks and shoes under the hem
                    if s.on_trunk(X) and X[:, 2].min() > sk2['top'] - .01: continue      # a short jacket ends above the skirt and has nothing to do with it
                    Ws, ds = s.copy_part(X, sn); _, dk = s.skin['kd'].query(X)
                    m = ds < np.minimum(dk, .012)
                    if m.any():
                        sn_names, _ = s.weights[sn]; new = [b for b in sn_names if b not in names]; W = np.hstack([W, np.zeros((len(X), len(new)))]); names += new; W[m] = 0; W[np.ix_(np.where(m)[0], [names.index(b) for b in sn_names])] = Ws[m]
            if w == 'cloth' and getattr(s, 'skirt', None) and X[:, 2].max() > max(v['top'] for v in s.skirt.values()) - .05:   # tucked into a skirt: no leg moves it
                tz = max(v['top'] for v in s.skirt.values()) + .03; legs = np.array([('Leg' in b or 'Foot' in b or 'Toes' in b) for b in bones])
                legs = np.r_[legs, np.zeros(W.shape[1] - len(legs), bool)]
                g = np.clip((tz - X[:, 2]) / .03, 0, 1); W[:, legs] *= (1 - g)[:, None]; W /= W.sum(1, keepdims=True) + 1e-12
            if c == 'sleeve':                                                # the bag rides the upper arm and eases to the forearm round the elbow, never the hand
                sd = side(s.sleeve[n]['side']); p0, p1 = (np.array(v) for v in s.bones[sd + 'UpperArm'][:2]); p2 = np.array(s.bones[sd + 'LowerArm'][1]); La, Lb = np.linalg.norm(p1 - p0), np.linalg.norm(p2 - p1)
                ax = (p2 - p0) / np.linalg.norm(p2 - p0); t = (X - p0) @ ax / np.linalg.norm(p2 - p0) * (La + Lb); g = np.clip((t - La * .72) / (La * .28 + Lb * .42), 0, 1); g = g * g * (3 - 2 * g)
                names = [sd + 'UpperArm', sd + 'LowerArm']; W = np.stack([1 - g, g], 1)
                if n in s.sheets: names, W = list(s.sheets[n]['bones']), np.vstack([s.sheet_w[n]] * 2)   # cloth of its own
                if n not in s.sheets: W = s.smooth(n, W, 4)
            if c == 'skirt':
                sk_ = s.skirt[n]; top, hem, N = sk_['top'], sk_['hem'], sk_['N']; ang = np.arctan2(X[:, 0], -X[:, 1]) % (2 * math.pi)
                f = np.clip((top - X[:, 2]) / ((top - hem) * .12), 0, 1); f = f * f * (3 - 2 * f); Wc = np.zeros((len(X), N * 2)); names_c = []
                t = np.clip((top - X[:, 2]) / (top - hem), 0, 1)
                for k, ch in enumerate(sk_['chains']):
                    da = np.abs((ang - 2 * math.pi * k / N + math.pi) % (2 * math.pi) - math.pi); wa = np.clip(1 - da / (2 * math.pi / N), 0, 1)
                    w2 = np.clip((t - .25) / .5, 0, 1); Wc[:, 2 * k] = wa * (1 - w2); Wc[:, 2 * k + 1] = wa * w2; names_c += s.chains[ch]
                W = W * np.array([not ('Leg' in b or 'Foot' in b or 'Toes' in b) for b in bones])[None]; W /= W.sum(1, keepdims=True) + 1e-12
                W = np.hstack([W * (1 - f)[:, None], Wc * f[:, None]]); names += names_c; W = s.smooth(n, W, 3)
            s.weights[n] = (names, W)

    def along(s, X, ch):
        """Weights along a chain: each vertex between the two nearest bone middles."""
        P, Q = s.segs(ch); D, _ = s.seg_dist(X, ch); W = 1 / (D / D.min(1, keepdims=True).clip(1e-4) + 1e-3) ** 6
        return W / W.sum(1, keepdims=True)

    def hair_weights(s):
        if not getattr(s, 'hair', None): return
        of = {n: g for g, h in s.hair.items() for n in h['parts']}
        for n in s.cls:
            if s.kind[n] != 'hair': continue
            X = s.V(n)
            if n not in of: s.weights[n] = (['head'], np.ones((len(X), 1))); continue
            h = s.hair[of[n]]; ch = s.chains[of[n]]; hf = np.clip((X[:, 2] - h['root']) / .03 + .5, 0, 1); hf = hf * hf * (3 - 2 * hf)      # a lock follows its own chain only: neighbours swinging apart never tear it
            W = over.along(X[:, 2], h['z'], h['tied']); s.weights[n] = (['head'] + ch, np.c_[hf, W * (1 - hf)[:, None]])

    def on_trunk(s, X):
        return X[:, 0].min() < -.02 and X[:, 0].max() > .02 and s.J['hip.L'].z < X[:, 2].max() < s.J['neck.L' if 'neck.L' in s.J else 'neck'].z + .06 and X[:, 2].max() > s.J['shoulder.L'].z - .08

    def tops(s):
        """What sleeves are sewn to and her breast lies in: cloth worn on the trunk, and a dress in one piece, whose word is `skirt` because it goes round both legs."""
        return [n for n, k in s.kind.items() if n not in s.mantle.get('parts', ()) and (k == 'cloth' and s.on_trunk(s.V(n)) or k in ('skirt', 'tight') and s.dress(s.V(n)))]

    def dress(s, X):
        """Does a skirt go on up to her breast and arms, and lie on her there? By her own height from hip to shoulder: a chibi's hakama ends a hand under them; a blanket over her shoulders is no dress."""
        z = s.J['shoulder.L'].z; h = z - s.J['hip.L'].z; up = X[X[:, 2] > z - .5 * h]
        return s.on_trunk(X) and X[:, 2].max() > z - .33 * h and len(up) > 3 and float(np.median(s.skin['kd'].query(up)[0] if getattr(s, 'skin', None) else sort.KD(s.V('body')).query(up)[0])) < .035

    def armholes(s, own=.33, cap=.9, amount=.87):
        """A sleeve is sewn to its robe: both edges ride the collarbone together, the sleeve easing to the arm's own weights within `cap`
        or where it ends (a short sleeve must leave with the arm, and the skin under it follows the sleeve), the robe to the trunk's within `own` (arm lengths; swept on eight poses)."""
        La = sum((s.bones[b][1] - s.bones[b][0]).length for b in ('leftUpperArm', 'leftLowerArm')); own, cap = own * min(La, 2.9 * s.J['shoulder.L'].x), min(cap * La, 1.6 * s.J['shoulder.L'].x)      # long arms do not make a wider seam: at full size it would reach her breastbone, and a tight sleeve's elbow would hang on her collarbone
        from scipy.spatial import cKDTree
        trunk = s.tops()
        for n, c in list(s.cls.items()):
            if c != 'sleeve' or not trunk: continue
            X = getattr(s, 'unjoined', {}).get(n, s.V(n)); sd = side(s.sleeve[n]['side']); b = sd + 'Shoulder'; B_ = np.vstack([s.V(t) for t in trunk]); d, _ = cKDTree(B_).query(X); seam = X[d < .007]
            if len(seam) < 4: continue
            seam = seam[seam[:, 2] > np.percentile(seam[:, 2], 30)]; kd = cKDTree(seam)
            for t, r in [(n, min(cap, float(kd.query(X)[0].max())))] * (n not in s.sheets) + [(t, own) for t in trunk]:
                Y = s.V(t); f = np.clip(1 - kd.query(Y)[0] / r, 0, 1); f = f * f * (3 - 2 * f) * amount; names, W = s.weights[t]; names = list(names)
                if b not in names: names.append(b); W = np.hstack([W, np.zeros((len(W), 1))])
                W = W / (W.sum(1, keepdims=True) + 1e-12) * (1 - f)[:, None]; W[:, names.index(b)] += f; s.weights[t] = (names, W)

    def allowance(s):
        """What the robe carries on into a wide sleeve (its seam allowance) goes: the sleeve is sewn to the robe's edge point for point, and left there it would be part of the trunk
        that the arm and the cloth keep clear of."""
        from scipy.spatial import cKDTree
        for n, sh in s.sheets.items():
            sl = BVHTree.FromPolygons([tuple(x) for x in s.V(n)], [list(p.vertices) for p in s.ob[n].data.polygons]); inside = lambda f: sl.ray_cast(f.calc_center_median() + f.normal * 1e-4, f.normal, .12)[0] is not None      # only what the sleeve hides: beside a full body the front of the robe lies past the armhole too
            X = getattr(s, 'unjoined', {}).get(n, s.V(n))[sh['pins']]; kd = cKDTree(X); c, ax = X.mean(0), np.array(s.bones[sh['side'] + 'UpperArm'][1] - s.bones[sh['side'] + 'UpperArm'][0])
            for t in s.tops():
                V = s.V(t); d = kd.query(V)[0]
                if (d < .0015).sum() < 4: continue
                bm = bmesh.new(); bm.from_mesh(s.ob[t].data); bm.verts.ensure_lookup_table(); past = lambda v: d[v.index] > .0015 and d[v.index] < .035 and (V[v.index] - c) @ ax > 0
                for _ in range(3):
                    cut = {f for v in bm.verts if v.is_boundary and past(v) for f in v.link_faces if any(d[w.index] < .0015 or past(w) for w in f.verts) and inside(f)}
                    if not cut or len(cut) > len(sh['pins']) * 2: break
                    bmesh.ops.delete(bm, geom=list(cut), context='FACES')
                bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS'); bm.to_mesh(s.ob[t].data); bm.free(); s.ob[t].data.update()

    def sewn_on(s):
        """A wide sleeve's armhole is sewn to the robe: the same weights as the robe's edge it lies on (or the upper arm's, where there is no robe)."""
        from scipy.spatial import cKDTree
        robe = [(n, cKDTree(s.V(n))) for n in s.tops()]; seam = slip.seams(s)
        for n, sh in s.sheets.items():
            X = s.V(n); names, W = s.weights[n]; names = list(names); W = W.copy(); m = sh['cloth']
            for i in sh['pins']:
                w = {}; best = min(((*kd.query(X[i], 2)[0], t, kd.query(X[i], 2)[1]) for t, kd in robe), default=None, key=lambda r: r[0])
                on = seam(X[i])
                if on: w = on
                elif best and best[0] < .03:
                    for dk, j in (((best[0], best[3][0]), (best[1], best[3][1])) if best[0] > 1e-3 else ((best[0], best[3][0]),)):      # between two points of the robe's edge: something of both
                        for b, x in zip(s.weights[best[2]][0], s.weights[best[2]][1][j]): w[b] = w.get(b, 0) + x / (dk + 1e-6)
                else: w = dict(zip(s.slipped[n]['bones'], slip.carried(s.slipped[n], X[i:i + 1])[0])) if n in s.slipped else {sh['side'] + 'UpperArm': 1.}
                tot = sum(w.values())
                for b in w:
                    if b not in names: names.append(b); W = np.hstack([W, np.zeros((len(W), 1))])
                for j in (i, i + m):
                    W[j] = 0
                    for b, x in w.items(): W[j, names.index(b)] = x / tot
            if sh.get('grip'):                                             # the cuff: the forearm's as far as the wrist, the hand's past it
                g = np.array(sh['grip']); el, wr = (np.array(s.bones[sh['side'] + 'LowerArm'][k]) for k in (0, 1)); ln = np.linalg.norm(wr - el); R = s.R['wrist' + ('.L' if sh['side'] == 'left' else '.R')]; h = np.clip(((X[g] - el) @ (wr - el) / ln - ln + .6 * R) / (1.6 * R), 0, 1); h = h * h * (3 - 2 * h)
                for b, x in ((sh['side'] + 'LowerArm', 1 - h), (sh['side'] + 'Hand', h)):
                    if b not in names: names.append(b); W = np.hstack([W, np.zeros((len(W), 1))])
                for k in (g, g + m): W[k] = 0; W[k, names.index(sh['side'] + 'LowerArm')] = 1 - h; W[k, names.index(sh['side'] + 'Hand')] = h
            s.weights[n] = (names, W)

    def known(s, what, *of):
        """A rig is made ten times over while its words are found, and two things in it take most of the time and hardly ever change: what the sleeves learn in the rehearsal, and the shapes of her hand. Kept by what they follow from (out/rig/WHAT.pickle). -> (what is known or None, a way to keep it)"""
        h = hashlib.sha1(); [h.update(np.round(np.asarray(x, float), 5).tobytes() if isinstance(x, np.ndarray) else repr(x).encode()) for x in of]; h = h.hexdigest(); p = f'{s.ws}/out/rig/{what}.pickle'
        def keep(x):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, 'wb') as f: pickle.dump((h, x), f)
        try:
            with open(p, 'rb') as f: k, x = pickle.load(f)
            return (x if k == h else None), keep
        except (OSError, ValueError, EOFError, pickle.UnpicklingError): return None, keep

    def rehearse(s):
        """The cloth of a wide sleeve tried out before there is any clip: the arms swing, reach, go up and fold, the cloth falls (sleeve.py), and each point learns which bones carry it best."""
        if not s.sheets: return
        S = SL.Sleeves(s.arm, dict(sheets=s.sheets, classes=s.cls, cloth=s.conf.get('cloth', {})), s.ob); Ms = TR = None
        for L in S.sl:
            code = [open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f)).read() for f in ('sleeve.py', 'steady.py', 'soft.py')]; got, keep = s.known('rehearsal_' + L['part'], *code, s.V(L['part']), L['w'], *s.held_by(S), *[x for n, c in sorted(s.cls.items()) if (c in ('cloth', 'band', 'skirt') or n == 'body') and s.end_of(n) == n for x in (n, s.V(n))], s.conf.get('cloth', {}))      # how the robe beside it is weighted matters little here: the arms move, she stands
            if got is not None: s.learnt(L, *got); continue
            if Ms is None: Ms = SL.rehearsal(S); TR = [S.trunk(M) for M in Ms]
            X = S.fall(L, Ms, TR, 30)[30::2]; D = s.sheet_D[L['part']]; w = L['w']
            def solve(w_): L['w'] = w_; return S.fit(L, X)
            solve(w); e0 = L['err'][0]; C = L['C']; w = SL.learn(w, D, L['V'], X, L['V'] - C.normal(L['V']) * SL.LEAN, np.array([P - C.normal(P) * SL.LEAN for P in X]), solve, L['free']); solve(w); keep((w, L['err'][0], e0)); s.learnt(L, w, L['err'][0], e0)

    def held_by(s, S): k = [i for i, b in enumerate(S.names) if not b.startswith(('tail_', 'hair', 'skirt'))]; return [S.names[i] for i in k], S.rest[k]
    def learnt(s, L, w, e, e0):
        sh = s.sheets[L['part']]; o = s.ob[L['part']]; n = sh['cloth']
        for k, b in enumerate(sh['bones']):
            g = o.vertex_groups.get(b) or o.vertex_groups.new(name=b); g.remove([int(i) for i in L['free']] + [int(i) + n for i in L['free']])
            for i in L['free']:
                if w[i, k] > 1e-4: g.add([int(i), int(i) + n], float(w[i, k]), 'REPLACE')
        print(f"CLOTH {L['part']}: {n} points on {len(sh['bones'])} bones, carried to {e * 1000:.1f} mm (before learning {e0 * 1000:.1f})")

    def ornaments(s):
        """A small thing worn on a garment (a brooch, a clasp, a flower, a bow) moves as one piece with the spot it sits on."""
        big = [n for n, c in s.cls.items() if c in ('cloth', 'skirt', 'sleeve', 'band', 'shoe') and not s.small(n)]
        if not big: return
        from scipy.spatial import cKDTree
        T = {n: cKDTree(s.V(n)) for n in big}
        for n in s.cls:                                                    # a ribbon or sash end hanging over a skirt lies on it and goes with it, every point with the cloth under it
            if s.kind[n] != 'cloth' or not getattr(s, 'skirt', None) or s.on_trunk(s.V(n)): continue
            X = s.V(n); sk = min(s.skirt, key=lambda m: np.median(T[m].query(X)[0]) if m in T else 9)
            if X[:, 2].min() < s.skirt[sk]['hem'] - .12 or X[:, 2].max() > s.J['shoulder.L'].z or np.median(T[sk].query(X)[0]) > .05: continue
            if np.median(T[sk].query(X)[0]) > np.median(s.skin['kd'].query(X)[0]): continue
            W, _ = s.copy_part(X, sk); s.weights[n] = (list(s.weights[sk][0]), s.smooth(n, W, 3))

    def mount(s):
        """What sits on something: stiff, with the mean of the spot it touches; bending, point by point with what it lies on; held at both ends, from the one spot to the other. Last of all, when what it sits on has its weights."""
        from scipy.spatial import cKDTree
        done = {n for n in s.kind if s.word(n) not in ('on', 'over', 'span')}
        def spot(X, b, most=4):                                                  # the mean weights of b where X lies closest to it
            D = s.sorted.D[b]; dd = sort.KD(X).query(D)[0]; at = D[dd <= max(np.percentile(dd, 2), dd.min() + .003)]; names, _ = s.weights[b]; W, _ = s.copy_part(at[:: max(1, len(at) // 60)], b); limb = lambda q: q[:4] if q.startswith(('left', 'right')) else 'trunk'; L = np.array([limb(names[k]) + ('Leg' if 'Leg' in names[k] or 'Foot' in names[k] else '') for k in W.argmax(1)]); one = max(set(L), key=list(L).count)
            w = W[L == one].mean(0, keepdims=True); w[0, np.argsort(-w[0])[most:]] = 0; return names, w / w.sum()      # of a pouch between hip and hanging sleeve only the hip
        def put(n):
            if n in done or n in s.under_way: return
            s.under_way.add(n); X = s.V(n); w, _, x = s.kind[n].partition(':')
            if w == 'span':
                q = s.sorted.reach(n, [m for m in s.ob if m != n and s.sorted.size[m] > .2 * s.sorted.size[n] and not m.startswith('hand') and s.cls[m] not in ('head', 'hair')]); near = []
                for e in (q['u'] < .08, q['u'] > .92):
                    m = min((m for m in s.ob if m != n and s.cls[m] not in ('head', 'hair', 'held') and s.word(m) != 'span'), key=lambda m: s.sorted.tree(m).query(X[e])[0].mean()); put(m); near.append(spot(X[e], m, 2))      # a point holds four bones, two an end (and so do the sockets it ends in)
                names = list(dict.fromkeys(near[0][0] + near[1][0])); W = np.zeros((2, len(names)))
                for i, (nm, v) in enumerate(near): W[i, [names.index(b) for b in nm]] = v[0]
                f = np.clip(q['u'] * 1.2 - .1, 0, 1)[:, None]; s.weights[n] = (names, W[0] * (1 - f) + W[1] * f)
            elif x in s.bones: s.weights[n] = ([x], np.ones((len(X), 1)))
            elif x not in s.ob or x == n: s.faults.append(f'{n}: {s.kind[n]}? no bone and no part of that name'); s.weights[n] = (['hips'], np.ones((len(X), 1)))
            else:
                put(x); g = [m for m in next((q for q in s.info.get('solid', []) if n in q), s.sorted.group.get(n, (n,))) if s.kind.get(m) == s.kind[n]]      # small things that touch are one: a bow's loops each with the spot nearest to it went two ways
                if w == 'over': W, _ = s.copy_part(X, x); s.weights[n] = (list(s.weights[x][0]), s.smooth(n, W, 2))
                else: names, W = spot(np.vstack([s.V(m) for m in g]), x, 4 if s.cls[x] in ('skirt', 'hair') else 2); s.weights[n] = (list(names), np.repeat(W, len(X), 0))
            done.add(n)
        s.under_way = set(); [put(n) for n in s.kind]
        for n in [n for n in s.kind if s.word(n) == 'on' and s.kind.get(s.end_of(n)) == 'suit']:      # puffy cloth gives way under a pouch or a clasp, and stays under it
            t = s.end_of(n); f = np.clip(1.4 - s.sorted.near(s.V(t), [n]) / .012, 0, 1); names, W = list(s.weights[t][0]), s.weights[t][1]
            if not f.any(): continue
            nn, w = s.weights[n]; W = W / (W.sum(1, keepdims=True) + 1e-12) * (1 - f)[:, None]
            for b, x in zip(nn, w[0]):
                if b not in names: names.append(b); W = np.hstack([W, np.zeros((len(W), 1))])
                W[:, names.index(b)] += f * x
            s.weights[t] = (names, W)

    def small(s, n): return s.word(n) in ('on', 'over', 'span', 'tail')

    def tuck(s, only=None):
        """Cloth under the band is held by it: all of it inside the band's height, fading out within 3 cm above and below."""
        if not getattr(s, 'band', None): return
        b, lo, hi = s.band['bone'], s.band['lo'], s.band['hi']
        for n, c in s.cls.items():
            if c not in ('cloth', 'skirt') or s.small(n) or only and s.kind[n] not in only: continue
            X = s.V(n); z = X[:, 2]
            if z.max() < lo or z.min() > hi: continue
            fd = .03 if not only else .02; g = np.clip(np.minimum((z - lo) / fd + 1, (hi - z) / fd + 1), 0, 1); g = g * g * (3 - 2 * g)
            if s.kind[n] == 'cloth' and z.min() > s.J['knee.L'].z: g = np.where(z < hi, 1., g)                 # a jacket's tail under the band hangs from it
            if s.kind[n] == 'suit': g = g * np.clip(2.5 - s.sorted.near(X, [m for m, k in s.kind.items() if k == 'band']) / .013, 0, 1)      # only what is under it: the arms hang at the same height
            if c == 'skirt' and s.skirt[n]['top'] < lo + .012: g = np.where(z < hi, np.clip((z - lo) / .008, 0, 1), g)      # it swings from the belt's lower edge
            elif c == 'skirt': g = np.where(z > lo, g, 0) * np.clip((z - (hi - .03)) / .03 + 1, 0, 1)   # a skirt turns on its waist, under the band
            names, W = s.weights[n]; names = list(names)
            if b not in names: names.append(b); W = np.hstack([W, np.zeros((len(W), 1))])
            W = W / (W.sum(1, keepdims=True) + 1e-12) * (1 - g)[:, None]; W[:, names.index(b)] += g; s.weights[n] = (names, W)

    def layers(s, r=.011, seam=.014):
        """Blur the weights of cloth through space: every vertex takes the mean of all vertices of its own part within r (both layers of a
        sleeve, the walls of a pleat, the two sides of a divided skirt's centre), and where two garments touch (a sewn armhole, a collar
        on its robe) of both within `seam` of the touching place, so nothing opens between them."""
        from scipy.spatial import cKDTree
        P_ = [n for n, c in s.cls.items() if c in ('cloth', 'sleeve', 'skirt') and not s.small(n) and n not in getattr(s, 'sheets', {})]      # a wide sleeve is cloth of its own
        if not P_: return
        bones = sorted({b for n in P_ for b in s.weights[n][0]}); bi = {b: i for i, b in enumerate(bones)}; Xs = [s.V(n) for n in P_]; off = np.r_[0, np.cumsum([len(x) for x in Xs])]
        X = np.vstack(Xs); part = np.concatenate([np.full(len(x), i) for i, x in enumerate(Xs)]); W = np.zeros((len(X), len(bones)))
        for i, n in enumerate(P_): nm, w = s.weights[n]; w = w / (w.sum(1, keepdims=True) + 1e-12); np.add.at(W.T, [bi[b] for b in nm], np.zeros((len(nm), len(X)))); W[np.ix_(range(off[i], off[i + 1]), [bi[b] for b in nm])] += w
        kd = cKDTree(X); touch = np.zeros(len(X), bool)
        for a, b in kd.query_pairs(.004):
            if part[a] != part[b] and s.cls[P_[part[a]]] != 'skirt' and s.cls[P_[part[b]]] != 'skirt': touch[a] = touch[b] = True
        nt = cKDTree(X[touch]) if touch.any() else None; near = np.full(len(X), 9.)
        if nt is not None: near = nt.query(X)[0]
        pr = kd.query_pairs(seam, output_type='ndarray'); d = np.linalg.norm(X[pr[:, 0]] - X[pr[:, 1]], axis=1); same = part[pr[:, 0]] == part[pr[:, 1]]; one = np.array([s.kind[P_[p]] == 'suit' and s.outward(P_[p]) is not None for p in range(len(P_))])[part[pr[:, 0]]]      # a suit without a lining: the sleeve only lies against its flank
        sk_ = np.array([s.cls[P_[p]] == 'skirt' for p in part]); sew = (~same) & (near[pr[:, 0]] < seam) & (near[pr[:, 1]] < seam) & ~sk_[pr[:, 0]] & ~sk_[pr[:, 1]]
        k = np.where(same & (d < r) & ~one, np.exp(-(d / (r * .6)) ** 2), np.where(sew, np.exp(-(d / (seam * .6)) ** 2), 0)); m = k > 0; i, j, k = pr[m, 0], pr[m, 1], k[m]
        n = len(X); A = sparse.coo_matrix((np.r_[k, k, np.ones(n)], (np.r_[i, j, np.arange(n)], np.r_[j, i, np.arange(n)])), shape=(n, n)).tocsr(); A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        for _ in range(3): W = A @ W
        slv = np.array([s.cls[P_[p]] == 'sleeve' for p in part])              # a turned lining tears out first: its layers get more of it
        for _ in range(4): W = np.where(slv[:, None], A @ W, W)
        for i, n in enumerate(P_): s.weights[n] = (list(bones), W[off[i]:off[i + 1]])

    def lift_inner(s, up=.024):
        """What hangs inside a skirt (its lining between the legs) is cut shorter than the hem: nobody sees it, and in a crouch it would be first in the floor."""
        for n, sk in getattr(s, 'skirt', {}).items():
            X = s.V(n); cy = s.bones['hips'][0].y; z = X[:, 2]; th = np.arctan2(X[:, 0], -(X[:, 1] - cy)); r = np.hypot(X[:, 0], X[:, 1] - cy); low = z < sk['hem'] + .05; me = s.ob[n].data
            if low.sum() < 12: continue
            for i in np.where(low)[0]:
                da = np.abs((th - th[i] + math.pi) % (2 * math.pi) - math.pi) < .35; R_ = np.percentile(r[low & da], 85)
                if r[i] < R_ * .62: me.vertices[i].co.z += up * (1 - (z[i] - sk['hem']) / .05)
            me.update()

    def inner_faces(s, n, polys, T):
        """Which faces of a sleeve are its lining: they look at the arm and see it. Outer cloth inside a fold may look the same way, but the fold's
        other lip stands between (without this those faces are lost: holes with the lining showing). polys: [(centre, normal, vertices)]; T: the sleeve's own tree.
Two coarse layers a millimetre apart cross, so a third of the faces have the other layer right in front of them and can say nothing: their neighbours
        decide. Scored on Kaede, whose lining is painted blue: every face right but three at the cuff's rim."""
        sx = '.L' if s.V(n)[:, 0].mean() > 0 else '.R'; lab = []; ev = []; k = np.arange(48) + .5; ph = np.arccos(1 - 2 * k / 48); th = math.pi * (1 + 5 ** .5) * k; D = [Vector((math.cos(a) * math.sin(b), math.sin(a) * math.sin(b), math.cos(b))) for a, b in zip(th, ph)]
        for c, nrm_, _ in polys:
            best = None
            for a, b in (('shoulder', 'elbow'), ('elbow', 'wrist')):
                p, q = s.J[a + sx], s.J[b + sx]; d = q - p; t = max(0., min(1., (c - p).dot(d) / d.length_squared)); v = p + d * t - c
                if best is None or v.length < best.length: best = v
            x = best.normalized().dot(nrm_) > .05 and T.ray_cast(c + nrm_ * 4e-4, best.normalized(), max(1e-4, best.length - .004))[0] is None; free = []; hit = 0; back = 0
            for d in D:
                if d.dot(nrm_) < .15: continue
                h = T.ray_cast(c + nrm_ * 3e-4, d, .3); free.append(h[3] if h[0] is not None else .3); hit += h[0] is not None; back += h[0] is not None and h[1].dot(d) > 0
            sealed = float(np.median(free)) < .006 and back > .5 * len(free); lab.append(2 if sealed else int(x)); ev.append(4 * (hit / max(1, len(free)) - .5) + (1. if x else -.3))      # shut in on most sides, and in sight of the arm
        at = {}; N = [p[1] for p in polys]                               # neighbours decide together, but not across an edge where the surface turns back on itself (a hem)
        for i, (_, _, vs) in enumerate(polys):
            for k in range(len(vs)): at.setdefault(frozenset((vs[k], vs[k - 1])), []).append(i)
        adj = [[] for _ in polys]; [(adj[e[0]].append(e[1]), adj[e[1]].append(e[0])) for e in at.values() if len(e) == 2 and N[e[0]].dot(N[e[1]]) > 0]
        m = len(polys); S, K = m, m + 1; I, J_, C_ = [], [], []            # a minimum cut: each face's own evidence (up to 30) against parting it from a smooth neighbour (25 an edge), so one
        for i in range(m):                                                 # face that bridges cloth and lining is cut and a patch misjudged inside a fold is not
            if lab[i] < 2: I.append(S if ev[i] > 0 else i); J_.append(i if ev[i] > 0 else K); C_.append(1 + int(10 * abs(ev[i])))
            for b in adj[i]: I.append(i); J_.append(b); C_.append(25)
        from scipy.sparse.csgraph import maximum_flow, breadth_first_order
        G = sparse.csr_matrix((np.array(C_, np.int32), (I, J_)), shape=(m + 2, m + 2)); res = G - maximum_flow(G, S, K).flow; res.data = np.maximum(res.data, 0); res.eliminate_zeros()
        near = set(breadth_first_order(res, S, return_predecessors=False).tolist()); lab = [int(i in near) for i in range(m)]
        return [x == 1 for x in lab]

    def trim_lining(s, keep=.04):
        """A sleeve's inner layer is kept only where the cuff shows it: deeper in it is never seen, and two coarse layers a millimetre apart
        flash through each other in every fold. (On rig.blend; the model keeps its own.)"""
        for n, c in s.cls.items():
            if c != 'sleeve' or n in s.sheets: continue
            o = s.ob[n]; bm = bmesh.new(); bm.from_mesh(o.data); T = BVHTree.FromBMesh(bm); bm.faces.ensure_lookup_table(); bm.normal_update()
            inner = s.inner_faces(n, [(f.calc_center_median(), f.normal.copy(), [v.index for v in f.verts]) for f in bm.faces], T)
            rim = [v.co.copy() for v in bm.verts if len({inner[f.index] for f in v.link_faces}) == 2]
            if not rim or not any(inner): bm.free(); continue
            from mathutils.kdtree import KDTree
            kd = KDTree(len(rim)); [kd.insert(co, i) for i, co in enumerate(rim)]; kd.balance(); ax = s.J['wrist' + ('.L' if n.endswith('.L') else '.R')]
            far = lambda f: (f.calc_center_median() - ax).length; cut = [f for f in bm.faces if inner[f.index] and (far(f) > keep * 3.1 or far(f) > keep * 2.2 and kd.find(f.calc_center_median())[2] > keep * .35)]
            bmesh.ops.delete(bm, geom=cut, context='FACES'); bm.to_mesh(o.data); bm.free(); o.data.update()

    def lining(s):
        """A sleeve's inner layer moves exactly as the outer cloth over it: what faces another wall of the same sleeve is lining, and takes the
        weights of the nearest point of the outside; and it lies 3 mm deeper, because two coarse layers a millimetre apart cross in any fold.
        Both ease off toward the cuff, where the layers meet."""
        from scipy.spatial import cKDTree
        for n, c in s.cls.items():
            if c != 'sleeve' or n in s.sheets: continue
            V = s.V(n); P_ = s.ob[n].data.polygons; T = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(p.vertices) for p in P_]); out = []; inn = np.zeros(len(V), bool); ext = np.zeros(len(V), bool)
            for p, i_ in zip(P_, s.inner_faces(n, [(p.center.copy(), p.normal.copy(), list(p.vertices)) for p in P_], T)):
                (inn if i_ else ext)[list(p.vertices)] = True
                if not i_: out.append(list(p.vertices))
            idx = np.where(inn & ~ext)[0]
            if not len(out) or not len(idx): continue
            O = BVHTree.FromPolygons([tuple(v) for v in V], out); names, W = s.weights[n]; W = W.copy(); from_ = []
            for i in idx:
                co, _, fi, _ = O.find_nearest(Vector(V[i])); f = out[fi]; w = np.array([1 / (np.linalg.norm(V[j] - np.array(co)) + 1e-5) ** 2 for j in f]); from_.append((w / w.sum()) @ W[f])
            both = np.where(inn & ext)[0]; rim = cKDTree(V[both]).query(V[idx])[0] if len(both) else np.full(len(idx), 1.); e = np.clip((rim - .003) / .015, 0, 1); e = e * e * (3 - 2 * e)
            W[idx] = np.array(from_) * e[:, None] + W[idx] * (1 - e)[:, None]; s.weights[n] = (names, W); me = s.ob[n].data
            for i, k in zip(idx, e): me.vertices[i].co = me.vertices[i].co + me.vertices[i].normal * float(.003 * k)
            me.update()

    def turned_in(s, r=.06, deep=.0025):
        """Round an armhole the inside of a lined robe moves point for point with the outside over it and lies a little deeper: the front of the armpit is the sharpest fold there is, and in it a layer a millimetre behind comes out as a sliver of lining."""
        from scipy.spatial import cKDTree
        seams = [s.V(n)[s.sheets[n]['pins']] if n in s.sheets else s.V(n) for n, c in s.cls.items() if c == 'sleeve']; trunk = s.tops()
        if not seams or not trunk: return
        robe = cKDTree(np.vstack([s.V(n) for n in trunk])); seams = np.vstack([q[robe.query(q)[0] < .007] for q in seams])
        if len(seams) < 4: return
        for n in trunk:
            me = s.ob[n].data; V = s.V(n); P_ = me.polygons; d = cKDTree(seams).query(V)[0]; k = s.skin['kd'].query(V)[1]; to = s.skin['V'][k] - V; N = np.array([v.normal for v in me.vertices]); inn = np.einsum('ij,ij->i', N, to) > .3 * np.linalg.norm(to, axis=1); out = [list(p.vertices) for p in P_ if not inn[list(p.vertices)].any()]
            idx = np.flatnonzero(inn & (d < r))
            if not len(idx) or not out: continue
            O = BVHTree.FromPolygons([tuple(v) for v in V], out); names, W = s.weights[n]; W = W.copy(); W0 = W.copy()
            for i in idx:
                co, nr, fi, l = O.find_nearest(Vector(V[i]), .012)
                if co is None or nr.dot(Vector(N[i])) > -.3 or l < 2e-4: continue      # nothing lies over it, or it is the turned edge itself
                f = out[fi]; w = np.array([1 / (np.linalg.norm(V[j] - np.array(co)) + 1e-5) ** 2 for j in f]); e = float(np.clip((r - d[i]) / (.4 * r), 0, 1)); W[i] = W0[i] * (1 - e) + (w / w.sum()) @ W0[f] * e; me.vertices[i].co += Vector(N[i]) * deep * e
            s.weights[n] = (names, W); me.update()

    def under(s, reach=.06):
        """Skin nobody sees copies the cloth right over it, so the two can never part: along the line from the bone through the skin, the
        first garment within `reach` (all of its weights where it lies close, fading to the skin's own). Not under a skirt (its columns
        swing) and not at the wrist, where the arm shows."""
        X = s.V('body'); names, W = s.weights['body']; names = list(names); g = np.zeros(len(X))
        bl = [b for b in s.bones if not any(b.startswith(c) for c in s.chains) and not b.endswith(('Helper', 'Twist', 'Soft'))]; dom = s.seg_dist(X, bl)[0].argmin(1)
        G = [(n, BVHTree.FromPolygons([tuple(v) for v in s.V(n)], [tuple(p.vertices) for p in s.ob[n].data.polygons])) for n, c in s.cls.items() if (c in ('cloth', 'sleeve', 'band') or c == 'skirt' and s.V(n)[:, 2].max() > s.skirt[n]['top'] + .05) and (not s.small(n) or s.kind[n][3:] in s.bones and s.sorted.why[n].startswith('a ring'))]
        if not G: return
        hits = {}; off = np.zeros(len(X))
        for i, x in enumerate(X):
            b = bl[dom[i]]
            leg = 'Leg' in b
            if 'Foot' in b or 'Toes' in b or leg and not any(s.kind[n] in ('suit', 'band', 'tight') for n, _ in G): continue
            p, q = np.array(s.bones[b][0]), np.array(s.bones[b][1]); d = q - p; t = np.clip((x - p) @ d / (d @ d), 0, 1); u = x - p - t * d; ln = np.linalg.norm(u)
            if ln < 1e-5: continue
            u = Vector(u / ln); best = None; pit = 'UpperArm' in b and (t < .22 or ln > s.R['elbow.L'] * 1.35); top = pit and u.z > -.35      # on top and in front of the shoulder it may be the sleeve's, in the armpit it is the trunk's
            if pit: b = 'chest'                           # the armpit and the side below it belong to the trunk
            for n, T in G:
                if s.kind[n] == 'skirt' and (b not in HUM or x[2] < s.skirt[n]['top'] + .02): continue      # a skirt worn up to her chest is a dress there
                if leg and s.kind[n] not in ('suit', 'band', 'tight') or 'Arm' in b and s.kind[n] in ('band', 'on:neck', 'on:upperChest'): continue
                if s.kind[n] != 'suit' and not leg and not (top and s.cls[n] == 'sleeve' and n not in s.sheets) and (s.cls[n] == 'sleeve') == (b in HUM or 'Shoulder' in b) and any(s.cls[m] == 'sleeve' for m, _ in G): continue      # the trunk follows the jacket, the arm its sleeve
                h = T.ray_cast(Vector(x) + u * 1e-4, u, reach)
                if h[0] is not None and s.kind[n] == 'suit' and h[1].dot(u) < 0: continue      # its other tube, from outside
                if h[0] is not None and (best is None or h[3] < best[1]): best = (n, h[3], h[0])
            if best is None and (b in HUM or 'Shoulder' in b) and b not in ('head', 'neck'):      # at an open armhole the line meets nothing: the nearest jacket
                for n, T in G:
                    if s.kind[n] == 'skirt' and x[2] < s.skirt[n]['top'] + .02 or s.cls[n] == 'sleeve' and not (top and n not in s.sheets) or s.small(n): continue      # at the shoulder a tight sleeve's own top counts as well: skin under it that kept to the jacket would stick out as she lifts the arm
                    q_ = T.find_nearest(Vector(x), reach * .6)
                    if q_[0] is not None and (best is None or q_[3] < best[1]): best = (n, q_[3], q_[0])
            if 'Arm' in b: off[i] = 1. if 'Lower' in b else np.clip((t - .4) / .2, 0, 1)
            if best is None: continue
            f = min(1., (reach - best[1]) / (reach * .4))
            if s.kind[best[0]] == 'suit' and best[1] < reach * .75: f = 1.
            if 'LowerArm' in b: f *= float(np.clip((.85 - t) / .25, 0, 1))
            if 'Hand' in b or any(k in b for k in FING): f = 0.
            if best[0] in s.sheets: f = 0.                                  # a hanging sleeve moves round its arm
            if f > 0: hits.setdefault(best[0], []).append((i, np.array(best[2]), f, best[1]))
        for n, rows in hits.items():
            nn, _ = s.weights[n]; Wc, _ = s.copy_part(np.array([r[1] for r in rows]), n); nn, Wc, much = mantle.held(s, n, nn, Wc)
            for b in nn:
                if b not in names: names.append(b); W = np.hstack([W, np.zeros((len(W), 1))])
            idx = [names.index(b) for b in nn]
            for (i, _, f, _), w, k in zip(rows, Wc, much): f *= k; W[i] *= (1 - f); W[i, idx] += w / (w.sum() + 1e-12) * f; g[i] = f
        if 'suit' in s.kind.values(): hum = [k for k, b in enumerate(names) if b in HUM]; W[:, hum] *= (1 - off)[:, None]; W /= W.sum(1, keepdims=True) + 1e-12      # a low armpit's cloth is half the trunk's; the elbow inside it is not
        ring = g > 0                                                       # ease the border between copied and own weights over a few rings of hidden skin
        S = s.smooth('body', W, 2); suited = np.zeros(len(X), bool); suited[[r[0] for n, rows in hits.items() for r in rows if r[2] > .95 and (s.kind[n] == 'suit' or r[3] < .005)]] = True; s.suited = np.zeros(len(X), bool); s.suited[[r[0] for n, rows in hits.items() if s.kind[n] == 'suit' for r in rows if r[2] > .95]] = True; W = np.where(ring[:, None] & ~suited[:, None], S, W); s.weights['body'] = (names, W); bands = [n for n, k in s.kind.items() if k == 'band']
        if bands:                                                          # a bare belly goes with the belt right beside it, and is itself again a thumb's width on: or it folds over the belt and hides it
            d = s.sorted.near(X, bands); f = np.clip(1 - d / .035, 0, 1); f = f * f * (3 - 2 * f) * (g == 0) * np.array([bl[k] in HUM for k in dom]); b = s.band['bone']
            if b not in names: names.append(b); W = np.hstack([W, np.zeros((len(W), 1))])
            W = W / (W.sum(1, keepdims=True) + 1e-12) * (1 - f)[:, None]; W[:, names.index(b)] += f; s.weights['body'] = (names, W)

    def slim(s, keep=.62, fade=.035):
        """Arms slim down inside wide sleeves, what a suit hides steps back, as the shape key `fit` (on in the rig; a bare outfit turns it off). Not the legs under a skirt: at two thirds, whole again near the hem, they had
        a knee like a wrist and a calf by the ankle, and every slit, step and swing shows them; full legs came through no skirt in the clips tried, and where a robe is cut too close `skin` and `covered` say so."""
        s.suited = getattr(s, 'suited', np.zeros(len(s.V('body')), bool)) | yield_.inside(s)
        if not getattr(s, 'sleeve', None) and 'suit' not in s.kind.values() and not s.soft and not s.give: return
        o = s.ob['body']; X = s.V('body'); Y = X.copy(); bl = [b for b in s.bones if not any(b.startswith(c) for c in s.chains) and not b.endswith(('Helper', 'Twist', 'Soft'))]; names = bl; dom = s.seg_dist(X, bl)[0].argmin(1)
        for n, sl in getattr(s, 'sleeve', {}).items():                     # the arm inside its sleeve, full again toward the cuff
            sd = side(sl['side']); V = s.V(n); a0, a1 = np.array(s.bones[sd + 'UpperArm'][0]), np.array(s.bones[sd + 'LowerArm'][1]); La = np.linalg.norm(np.array(s.bones[sd + 'UpperArm'][1]) - a0); ax = (a1 - a0) / np.linalg.norm(a1 - a0)
            cuff = np.percentile((V - a0) @ ax, 97); neck = np.percentile((V - a0) @ ax, 3)
            hem, ease_ = (.045, fade) if n not in s.cuffs else (min(.018, .2 * (cuff - neck)), min(.022, .25 * (cuff - neck)))      # a short sleeve is soon over: measured like a long one, the arm in it was slim nowhere, and came through where its cloth hangs on it
            long = float(np.clip((cuff - 1.3 * La) / (.5 * La), 0, 1))         # one that ends by the wrist never bares the elbow: a full arm in it only pushes the lining out through its folds
            for b in (sd + 'UpperArm', sd + 'LowerArm'):
                m = np.array([names[d] == b for d in dom]); p, q = np.array(s.bones[b][0]), np.array(s.bones[b][1]); d = q - p; t = np.clip((X[m] - p) @ d / (d @ d), 0, 1); C = p + t[:, None] * d; u = (X[m] - a0) @ ax; mine = np.linalg.norm(X[m] - C, axis=1) < s.R['elbow' + sl['side']] * 1.5 if n not in getattr(s, 'sheets', {}) else np.ones(m.sum(), bool)      # her ribs are nearer to a long arm than to the spine: drawn toward it they would come out at the side
                g = np.clip((cuff - (.015 if sl.get('rolled') else hem) - u) / ease_, 0, 1) * np.clip((u - max(neck, 0) - .01) / .025, 0, 1) * mine; g = g * g * (3 - 2 * g); sm_ = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)); lo = .90 - .07 * long; k_ = keep - .04 if not getattr(s, 'sheets', None) else lo + (.97 - lo - .03 * long) * sm_((t - .2) / .3) - (.97 - lo - .03 * long) * sm_((t - .55) / .4) if b.endswith('UpperArm') else lo + (1 - lo) * sm_(t / .5); Y[m] = C + (X[m] - C) * (1 - (1 - k_) * g)[:, None]      # a simulated sleeve slides back when the arm goes up: from the middle of the forearm on she is as she was modelled; a little slimmer round the elbow, where bones cannot fold cloth as sharply as it bends, and no more: it bares the upper arm too, and at two thirds the elbow was thinner than the wrist
        in_ = getattr(s, 'suited', np.zeros(len(X), bool))
        if in_.any():                                                      # inside a suit nobody sees her: she steps back toward her bones, or a low armpit drags her out through the waist; whole again where the suit ends
            from scipy.spatial import cKDTree
            A = cKDTree(X[~in_]).query(X)[0] if (~in_).any() else np.full(len(X), 1.); g = np.clip((A - .012) / fade, 0, 1) * in_; P_, Q_ = s.segs(bl); p, q = P_[dom], Q_[dom]; t = np.clip(((X - p) * (q - p)).sum(1) / ((q - p) ** 2).sum(1), 0, 1); C = p + t[:, None] * (q - p); Z = C + (X - C) * (1 - (.45 if s.give else .32) * g)[:, None]; near = np.linalg.norm(Z - C, axis=1) < np.linalg.norm(Y - C, axis=1); Y[near] = Z[near]
        tight = [n for n, c in s.cls.items() if c == 'sleeve' and n not in getattr(s, 'sheets', {})]; T = [BVHTree.FromPolygons([tuple(v) for v in s.V(n)], [tuple(p.vertices) for p in s.ob[n].data.polygons]) for n in s.tops()] if tight or s.soft else []; bust = np.max([np.zeros(len(X))] + [soft.reach(X, d) for m, d in s.info.get('soft', {}).items() if soft.name(m) in s.soft and m.startswith('bust')], 0) > .1
        if T:                                                              # round the seam of a tight sleeve two garments pull at one skin: under both, away from their edges, it steps back a little; and so does a breast that moves in its cloth
            T += [BVHTree.FromPolygons([tuple(v) for v in s.V(n)], [tuple(p.vertices) for p in s.ob[n].data.polygons]) for n in tight]; N = np.array([v.normal for v in o.data.vertices]); near = np.min([np.linalg.norm(X - np.array(s.J['shoulder' + sx]), axis=1) for sx in ('.L', '.R')], 0) < .8 * s.J['shoulder.L'].x * bool(tight); in_ = np.zeros(len(X))
            for i in np.flatnonzero(near | bust): in_[i] = any(t.ray_cast(Vector(X[i]) + Vector(N[i]) * 1e-4, Vector(N[i]), .03)[0] is not None for t in T)
            E = np.array([e.vertices for e in o.data.edges]); n_ = np.bincount(E.ravel(), minlength=len(X)) + 1e-9; m_ = (np.bincount(E[:, 0], in_[E[:, 1]], len(X)) + np.bincount(E[:, 1], in_[E[:, 0]], len(X))) / n_; far = sort.KD(X[in_ == 0]).query(X)[0] if (in_ == 0).any() else np.full(len(X), 1.); more = .006 * bust * np.clip((far - .022) / .02, 0, 1)      # deep under the cloth of a breast nobody misses a finger's width of it
            nm, W_ = s.weights['body']; lift = W_[:, [nm.index(b) for b in ('leftUpperArm', 'rightUpperArm') if b in nm]].sum(1) / (W_.sum(1) + 1e-12); more = np.maximum(more, .009 * near * np.clip((lift - .3) / .4, 0, 1))      # a robe worn off the shoulder lies on an arm it does not go with: lifted, that arm came out through it
            Y -= N * ((.0045 + more) * in_ * np.clip((m_ - .2) / .4, 0, 1))[:, None]
        Y -= np.array([v.normal for v in o.data.vertices]) * yield_.back(s)[:, None]
        if not o.data.shape_keys: o.shape_key_add(name='Basis', from_mix=False)
        k = o.shape_key_add(name='fit', from_mix=False); k.data.foreach_set('co', Y.astype(np.float32).ravel()); k.value = 1.

    def overrides(s):
        """RIG['paint']: (part, (x, y, z), radius, bone, amount): pull the weights inside the sphere toward that bone
        (amount 1 = all of it at the centre, fading to nothing at the radius). RIG['smooth']: {part: rounds}."""
        for part, c, r, bone, amt in s.conf.get('paint', []):
            if part not in s.weights or bone not in s.bones: s.faults.append(f'paint: no part {part} or bone {bone}'); continue
            names, W = s.weights[part]
            if bone not in names: names = names + [bone]; W = np.hstack([W, np.zeros((len(W), 1))])
            X = s.V(part); a = np.clip(1 - np.linalg.norm(X - np.array(c), axis=1) / r, 0, 1) * amt; a = a * a * (3 - 2 * a)
            W = W / (W.sum(1, keepdims=True) + 1e-12) * (1 - a)[:, None]; W[:, names.index(bone)] += a; s.weights[part] = (names, W)
        for part, it in s.conf.get('smooth', {}).items():
            if part in s.weights and s.kind.get(part) != 'suit': names, W = s.weights[part]; s.weights[part] = (names, s.smooth(part, W, int(it)))

    def helpers(s):
        """Helper bones against skinning collapse (motion.helpers drives them): at the elbow and knee a bone that turns half as
        far as the lower limb holds the joint's ring open; in the forearm a bone that takes half the wrist's twist stops the
        candy-wrapper. They take a share of the weights the limb's own bones had, never from other parts."""
        J, R = s.J, s.R; add = []; X = s.V('body')
        for sx in '.L', '.R':
            sd = side(sx)
            for up, lo, jn, nm in (('Shoulder', 'UpperArm', 'shoulder', 'Shoulder'), ('UpperArm', 'LowerArm', 'elbow', 'Elbow'), ('UpperLeg', 'LowerLeg', 'knee', 'Knee')):
                h = Vector(J[jn + sx]); d = (s.bones[sd + up][1] - s.bones[sd + up][0]).normalized()
                src = (sd + up, sd + lo) + (('upperChest',) if nm == 'Shoulder' else ())
                v = X - np.array(h); u = v @ np.array(d); r = np.linalg.norm(v - u[:, None] * np.array(d), axis=1); m = (np.abs(u) < R[jn + sx] * .5) & (r < R[jn + sx] * 2) & (X[:, 0] * h.x > 0); r = min(R[jn + sx], float(np.percentile(r[m], 80))) if nm != 'Shoulder' and m.sum() > 5 else R[jn + sx]      # an elbow or a knee: as thick as the skin is, whatever was marked: by that its point comes out
                s.add(sd + nm + 'Helper', h, h + d * r, sd + up, s.bones[sd + up][2]); add.append((sd + nm + 'Helper', 'joint', h, R[jn + sx] * 1.6, src))
            a, b = s.bones[sd + 'LowerArm'][0], s.bones[sd + 'LowerArm'][1]
            s.add(sd + 'ForearmTwist', a.lerp(b, .5), b, sd + 'LowerArm', s.bones[sd + 'LowerArm'][2]); add.append((sd + 'ForearmTwist', 'twist', a, b, (sd + 'LowerArm',)))
        s.helper_spec = add

    def helper_weights(s):
        rest = lambda b: np.array(sum(((s.bones[k][1] - s.bones[k][0]).normalized() for k in (b.replace('ElbowHelper', 'UpperArm').replace('KneeHelper', 'UpperLeg'), b.replace('ElbowHelper', 'LowerArm').replace('KneeHelper', 'LowerLeg'))), Vector()).normalized())
        for hb, kind, p, q, src in s.helper_spec:
            for n, (names, W) in list(s.weights.items()):
                cols = [names.index(b) for b in src if b in names]
                if not cols: continue
                X = s.V(n); own = W[:, cols].sum(1)
                if kind == 'joint':
                    if hb.endswith('ShoulderHelper'): d, top = np.linalg.norm(X - np.array(p), axis=1), .5
                    else:                                              # an elbow or a knee: by how far along the limb (the skin is a radius from the joint: by the straight way it got a fifth of the bone and folded flat), much of it on the point of the joint, little in the crook, which closes
                        a = rest(hb); v = X - np.array(p); d = np.abs(v @ a); v = v - (v @ a)[:, None] * a; b = np.array((0, 1. if 'Elbow' in hb else -1., 0)); b = b - a * (a @ b); top = .52 + .28 * (v @ b) / (np.linalg.norm(v, axis=1) * np.linalg.norm(b) + 1e-9)
                    f = np.clip(1 - d / q, 0, 1); f = f * f * (3 - 2 * f) * top
                else:
                    d = np.array(q - p); t = np.clip((X - np.array(p)) @ d / (d @ d), 0, 1); f = np.clip((t - .25) / .75, 0, 1) * .5
                take = own * f
                if take.max() < .02: continue
                Wn = W.copy()
                for c in cols: Wn[:, c] *= (1 - f)
                s.weights[n] = (names + [hb], np.hstack([Wn, take[:, None]]))

    def seam(s):
        """Where a hand meets the forearm the two meshes share their points: the same point, the same bones, or the wrist opens as it bends."""
        from scipy.spatial import cKDTree
        nb, Wb = s.weights['body']; kd = cKDTree(s.V('body'))
        for n, c in s.cls.items():
            if c != 'skin' or n == 'body' or n not in s.weights: continue
            nh, Wh = s.weights[n]; d, j = kd.query(s.V(n)); m = np.flatnonzero(d < .0015)
            if not len(m): continue
            more = [x for x in nh if x not in nb]; nb = list(nb) + more; Wb = np.hstack([Wb, np.zeros((len(Wb), len(more)))]); Wb[j[m]] = 0; Wb[np.ix_(j[m], [nb.index(x) for x in nh])] = Wh[m]
        s.weights['body'] = (nb, Wb)

    def feet(s):
        """A shoe is stiff, so the foot in it is: on a side with a shoe her bare toes do not bend (a slipper shows them)."""
        for sx in ('.L', '.R'):
            sg = 1 if sx == '.L' else -1; sd = side(sx); t = sd + 'Toes'
            if not any(c == 'shoe' and s.V(n)[:, 0].mean() * sg > 0 for n, c in s.cls.items()): continue
            for n, (names, W) in list(s.weights.items()):
                if t in names and (s.cls[n] == 'skin' or s.end_of(n) == 'body'):
                    names = list(names)
                    if sd + 'Foot' not in names: names.append(sd + 'Foot'); W = np.hstack([W, np.zeros((len(W), 1))])
                    W = W.copy(); W[:, names.index(sd + 'Foot')] += W[:, names.index(t)]; W[:, names.index(t)] = 0; s.weights[n] = (names, W)

    def bind(s):
        s.overrides(); s.seam()
        for n, (names, W) in s.weights.items():
            if len(names) != W.shape[1]: raise RuntimeError(f'{n}: {len(names)} bone names for {W.shape[1]} weight columns')
            o = s.ob[n]; W = np.where(np.nan_to_num(W) > 0, W, 0); no = W.max(1, initial=0) < .01
            if no.any() and not no.all(): W[no] = W[np.flatnonzero(~no)[sort.KD(s.V(n)[~no]).query(s.V(n)[no])[1]]]; print(f'NOTE {n}: {no.sum()} points had no bone, they go with their neighbours')      # left to the first bone of the list, one point of an arm's skin stayed at the hips and stood out through the suit
            U = np.maximum(W - np.sort(W, 1)[:, -5:-4], 0) if W.shape[1] > 4 and s.kind.get(n) != 'skirt' else W; W = np.where(U.sum(1, keepdims=True) > 1e-3, U, W)      # four bones a point: the fifth's share is taken from all, so that from one point to the next no bone drops out at a stroke (a thin hem tore at that)
            top = np.argsort(-W, axis=1)[:, :4]; Wk = np.take_along_axis(W, top, 1)
            Wk[Wk < .01] = 0; sm = Wk.sum(1)
            if (sm < 1e-6).any(): s.faults.append(f'{n}: {(sm < 1e-6).sum()} vertices without a bone'); Wk[sm < 1e-6, 0] = 1; sm = Wk.sum(1)
            Wk /= sm[:, None]; o.vertex_groups.clear(); G = {}
            for i in range(len(W)):
                for j in range(Wk.shape[1]):
                    if Wk[i, j] > 0:
                        b = names[top[i, j]]
                        if b not in G: G[b] = o.vertex_groups.new(name=b)
                        G[b].add([i], float(Wk[i, j]), 'REPLACE')
            md = o.modifiers.new('rig', 'ARMATURE'); md.object = s.arm; o.parent = s.arm

    def run(s):
        s.classify(); s.skeleton(); mantle.chains(s); s.hair_chains(); s.sleeve_chains(); slip.bones(s); rider.bones(s); s.allowance(); s.trim_lining(); s.skirt_chains(); s.lift_inner(); s.tail_chains(); fasten.cape(s); s.helpers(); soft.bones(s); yield_.bones(s); s.build_armature(); slip.tell(s); s.weights = {}; s.girth()
        s.skin_weights(); s.cloth_weights(); s.armholes(); mantle.sewn(s); s.tuck(); s.layers(); s.eased(); fasten.sewn(s); s.hair_weights(); s.tail_weights(); s.helper_weights(); fasten.elbow(s); fasten.cuffed(s); s.lining(); s.turned_in(); s.under(); s.ornaments(); soft.weigh(s); slip.weigh(s); s.sewn_on(); yield_.weigh(s); mantle.weigh(s); s.mount(); slip.trim(s); fasten.solid(s); fasten.ends(s); rider.weigh(s); s.feet(); s.bind(); s.slim(); yield_.hide(s); fasten.tucked(s); s.rehearse()
        hum = {b: b for b in s.bones if not any(b.startswith(c + '.') for c in s.chains) and not b.endswith(('Helper', 'Twist', 'Soft')) and not b.startswith(('sleeve_', 'mantle', 'cuff', 'rider'))}
        from mq import hands, prop; HI = s.info.get('held') or {}; hm = [o for n, o in s.ob.items() if n.startswith('hand') and s.V(n)[:, 0].mean() > 0]
        shapes = holds = {}
        if hm and 'leftThumbMetacarpal' in s.bones:
            H_ = {**prop.sizes(HI), **s.conf.get('holds', {})}; nm, W = s.weights[hm[0].name]; k = np.argsort(nm); got, keep = s.known('hand', open(hands.__file__).read(), s.V(hm[0].name), sorted(nm), np.asarray(W)[:, k], [list(p) for b in sorted(s.bones) if b.startswith('left') and ('Hand' in b or any(f in b for f in FING)) for p in s.bones[b][:2]], repr(sorted(H_.items(), key=str)))
            shapes, holds = got or hands.solve(s.arm.data.bones, hm[0], H_); keep((shapes, holds)) if got is None else None
        tucked = {sd: t for sd, X in s.grips.items() if shapes and (t := hands.tuck(s.arm.data.bones, hm[0], X)) is not None}
        held = prop.rig(s.arm, HI, hm[0], shapes, holds) if shapes else {}; s.cls.update({n: 'held' for h in held.values() for n in h['parts']})      # last: what she holds changes nothing about her
        info = dict(kinds=s.kind, why=s.sorted.why, notes=s.sorted.notes, tails={n: dict(parent=t['parent'], off=t['off']) for n, t in s.tails.items()}, shapes=shapes, holds=holds, tucked=tucked, held=held, bones=len(s.bones), humanoid=sorted(hum), helpers=[h[0] for h in s.helper_spec], chains=s.chains, classes=s.cls, faults=s.faults,
                    hands=getattr(s, 'hand_info', {}), skirt=getattr(s, 'skirt', {}), hair={g: dict(parts=h['parts'], limp=h['limp'], cord=h['cord']) for g, h in getattr(s, 'hair', {}).items()}, sheets=getattr(s, 'sheets', {}), mantle=s.mantle, cuffs=s.cuffs, riders=s.riders, soft=s.soft, **{'yield': {b: d['parent'] for b, d in s.give.items()}}, wide=fasten.wide(s), cloth={k: v for k, v in s.conf.get('cloth', {}).items() if k != 'bones'})
        json.dump(info, open(s.ws + '/out/rig.json', 'w'), indent=1)
        bpy.ops.wm.save_as_mainfile(filepath=s.ws + '/out/rig.blend')
        for o in bpy.data.objects:
            try: o.select_set(True)
            except RuntimeError: pass
        bpy.ops.export_scene.gltf(filepath=s.ws + '/out/rig.glb', export_format='GLB', export_yup=True, export_extras=True, export_morph=True,
                                  export_morph_normal=False, export_skins=True, export_animations=False)
        print(f'RIGGED {len(s.bones)} bones ({len(hum)} humanoid, chains {", ".join(s.chains)}), classes '
              + ', '.join(f'{c}:{sum(1 for v in s.cls.values() if v == c)}' for c in sorted(set(s.cls.values()))) + ''.join(f'\nNOTE {x}' for x in s.sorted.notes) + (f'\nFAULTS {s.faults}' if s.faults else ''))

if __name__ == '__main__':
    Rig(os.path.abspath(sys.argv[sys.argv.index('--') + 1])).run()
