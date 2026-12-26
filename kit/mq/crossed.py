"""What passed every check of anim_check.py because it asked about her trunk's hull and what a part covered as she was made:
  Trims   an arm, bare or in its sleeve, that goes through something she wears elsewhere (a bow on her back, a belt, a pouch): where edges of the one cross faces of the other, more than as made, and a camera sees it
  Hems    a leg that stands out through a skirt (hems.py looks from outside toward every place of the cloth), however far from the leg the cloth hung as she was made"""
import math
import numpy as np
from mathutils import Vector
from mq import hems
ARM = ('UpperArm', 'LowerArm', 'Elbow', 'Forearm', 'Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little'); WORDS = (('UpperArm', 'upper arm'), ('Elbow', 'elbow'), ('LowerArm', 'forearm'), ('Forearm', 'forearm'))
LEAST = 3; WIDE = .008; SINK = .004; OUT = .0015; PUFF = .3                                       # crossings, how far apart, that count; so far a leg may stand out unseen; how much of a puffed sleeve is as solid as the arm in it (all of it: an arm that hung beside a big bow was driven straight out in front of her)

class Bow:
    """A solid thing behind her (rig.json `wide`) for clip.py's arm solve: how deep an upper arm in its sleeve is in it or beyond it. The trunk's hull knows it only in steps of 15 degrees, and arms as thick as their skin: a puffed sleeve swinging back in a walk came through the loops."""
    def __init__(s, C, fat):
        from collections import Counter
        from mathutils.bvhtree import BVHTree
        s.C, s.fat = C, fat; V, F, on = [], [], Counter()
        for n in C.RIGI.get('wide') or ():
            o = C.bpy.data.objects.get(n)
            if o is None: continue
            gi = {g.index: g.name for g in o.vertex_groups}; F += [tuple(i + len(V) for i in p.vertices) for p in o.data.polygons]; V += [v.co[:] for v in o.data.vertices]
            for v in o.data.vertices: on.update({gi[g.group]: g.weight for g in v.groups if not gi[g.group].endswith('Soft')})
        s.t = BVHTree.FromPolygons(V, F) if F else None; s.b = on.most_common(1)[0][0] if on else None
    def pen(s, sd):
        if s.t is None: return -1.
        C = s.C; nm = C.SIDES[sd][0]; r = C.cap_of(nm + 'UpperArm') * (1 + PUFF * (s.fat - 1)); a, b = C.wpos(nm + 'UpperArm'), C.wpos(nm + 'UpperArm', 'tail'); M = C.B[s.b].matrix_local @ C.P[s.b].matrix.inverted() @ C.arm.matrix_world.inverted(); w = -1.
        for u in (.35, .55, .75, .95):
            p = M @ a.lerp(b, u); c, n, _, d = s.t.find_nearest(p, .12)
            if c is not None: w = max(w, r + d if (p - c).dot(n) < 0 and d < .02 or p.y > c.y and abs(p.x - c.x) < d * .5 else r - d)      # behind it is as wrong as in it; from further off the nearest is as often the rim of a loop, whose normal says nothing
        return w

class Trims:
    def __init__(s, K):
        s.K = K; info, cls = K.info, K.cls; s.arms = {}; s.base = set(); s.trims = []
        for o in K.meshes:
            k = info['kinds'].get(o.name, ''); w = cls.get(o.name); gi = {g.index: g.name for g in o.vertex_groups}
            dom = [gi[max(v.groups, key=lambda g: g.weight).group] if v.groups else '' for v in o.data.vertices]; on = [d.startswith(('left', 'right')) and any(a in d for a in ARM) for d in dom]
            if w == 'skin' or w == 'sleeve' and o.name not in K.SHEETS or w == 'cloth' and k == 'suit':
                for sd in ('left', 'right'):
                    F = [p.index for p in o.data.polygons if all(on[i] and dom[i].startswith(sd) for i in p.vertices)]
                    if F: s.arms[o.name, sd] = (o, set(F), dom)
            elif w in ('cloth', 'band') and (k == 'band' or k.startswith(('on:', 'over:', 'tail'))) and dom and not any(on) and not any(q in d for d in set(dom) for q in ('Leg', 'Foot', 'Toes', 'Shoulder', 'head')) and max(o.dimensions) > .02: s.trims.append(o)
    def now(s, rest=False):
        """{(side, trim): [(place, what of the arm)]}"""
        K = s.K; out = {}
        for (n, sd), (o, F, dom) in s.arms.items():
            V, _, Fo = K.posed(o); idx = np.unique([i for f in F for i in Fo[f]]); lo, hi = V[idx].min(0), V[idx].max(0); T = K.tree(o)
            for t in s.trims:
                W, _, Ft = K.posed(t)
                if (W.min(0) > hi).any() or (W.max(0) < lo).any(): continue
                Tt = K.tree(t); hits = []; lo_, lt = o.get('lined', 0), t.get('lined', 0)      # (a tree leaves a lining out)
                for i, j in T.overlap(Tt):
                    i += lo_; j += lt
                    if i not in F or (n, i, t.name, j) in s.base: continue
                    if rest: s.base.add((n, i, t.name, j)); continue
                    f = Fo[i]; g = Ft[j]                                    # an edge of either through a face of the other
                    for A, X, B in ((f, V, Tt), (g, W, T)):
                        for a, b in zip(A, A[1:] + A[:1]):
                            p = Vector(X[a]); d = Vector(X[b]) - p; l = d.length; h = B.ray_cast(p, d / l, l) if l > 1e-6 else (None,)
                            if h[0] is not None and h[2] == (j - lt if B is Tt else i - lo_):
                                e = max((h[0] - Vector(X[a])).dot(h[1]), (h[0] - Vector(X[b])).dot(h[1])); e >= SINK and hits.append((h[0], next((w for q, w in WORDS if q in dom[f[0]]), 'hand')))      # the end that is in: a hand laid on cloth sinks in by a little
                if len(hits) >= LEAST:
                    X = np.array([h[0] for h in hits]); seen = {tuple(p) for p in K.visible(X)}; hits = [h for h, x in zip(hits, X) if tuple(x) in seen]
                    if len(hits) >= LEAST and np.linalg.norm(np.ptp(np.array([h[0] for h in hits]), 0)) > WIDE: out.setdefault((sd, t.name), []).extend(hits)
        return out

class Hems:
    def __init__(s, K):
        s.K = K; s.legs = hems.under(K.info, K.meshes); y0 = K.C.B['hips'].head_local.y; L = [(np.array([v.co for v in o.data.vertices]), F) for o, F in s.legs]; s.on = [hems.Out(o, K.info, L, y0) for o in hems.skirts(K.info, K.meshes)] if L else []
    def now(s):
        """{skirt: (how far a leg stands out through it, where)}, only what a camera sees."""
        K = s.K; out = {}; L = [(K.posed(o)[0], F) for o, F in s.legs]; turn = np.array(K.C.delta('hips').to_matrix())
        for h in s.on:
            x, at = h.look(h.now(K.posed(h.o)[0]), L, turn); k = np.flatnonzero(x - hems.GAP > OUT)
            if len(k) < LEAST: continue
            seen = {tuple(p) for p in K.visible(at[k])}; k = [i for i in k if tuple(at[i]) in seen]
            if len(k) >= LEAST: out[h.o.name] = (float(x[k].max() - hems.GAP), at[k])
        return out
