"""Is the rig right? What a pair of eyes would see in the test poses, measured (poses.py runs it while it draws them; alone and without pictures: ./mq.sh poses --stats).
  behind   cloth, a cuff, a nail that lay on her at rest and is somewhere else now
  pulled   one part tugged by two bones that have nothing to do with each other: a tail stuck to a hand
  floats   something that touched the rest of her at rest and touches nothing now
  skin     her skin where clothes hid it, seen from round about (a skirt and a wide sleeve may show what is under them)
  stretch  cloth or skin pulled to several times its length
  chain    hair, a tail, a skirt hanging from a place where there is nothing; a lock modelled in the air in front of her
Each with the part, the pose, how much, and the cure in the words of RIG.md. Lengths in thousandths of her height, areas in mm2 as if she were 1 m tall. -> out/rig_report.md, out/rig_report.json"""
import json, math, os, sys
try:
    import bpy
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree
    from mq import lies
except ImportError: Vector = lambda v: v                                 # python3 mq/rig_check.py WORKSPACE only puts the shares together
LIMITS = dict(behind=.035, floats=.018, skin=900., stretch=3., root=.045)      # skin: a sliver in the crease of an armpit with both arms up is 800
NEAR = .05                                                                   # what lies further off her than this at rest is not on her
FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')

def fan(me): return np.array([[p.vertices[0], p.vertices[i], p.vertices[i + 1]] for p in me.polygons for i in range(1, len(p.vertices) - 1)], int).reshape(-1, 3)
def bary(V, T, f, co):
    a, b, c = V[T[f]]; v0, v1, v2 = b - a, c - a, np.array(co) - a; d = np.array([[v0 @ v0, v0 @ v1], [v0 @ v1, v1 @ v1]]); w = np.linalg.lstsq(d, np.array([v2 @ v0, v2 @ v1]), rcond=None)[0]; return np.clip((1 - w[0] - w[1], w[0], w[1]), -.5, 1.5)

class Check:
    def __init__(s, arm, info, obs, ws):
        s.arm, s.info, s.ws = arm, info, ws; s.cls = info['classes']; s.kinds = info.get('kinds') or s.cls; s.obs = {o.name: o for o in obs if not o.hide_render and o.get('face_mode') != 'swap' and s.cls.get(o.name, 'cloth') != 'held'}; s.T = {n: fan(o.data) for n, o in s.obs.items()}; s.sheets = info.get('sheets') or {}
        s.V0 = {n: np.array([v.co for v in o.data.vertices], float) for n, o in s.obs.items()}; s.W = {n: s.dominant(o) for n, o in s.obs.items()}; s.rows = []; s.skins = [n for n in s.obs if s.cls.get(n) == 'skin']; s.up = {b.name: b.parent.name if b.parent else None for b in arm.data.bones}
        s.worn = [n for n in s.obs if s.cls.get(n) in ('cloth', 'skirt', 'sleeve', 'band', 'shoe') and n not in s.sheets]; s.swings = {n: np.array([b.startswith(('skirt', 'tail_', 'hair')) and '.' in b for b in s.W[n]]) for n in s.obs}; s.sits(); s.touching(); s.hidden(); s.pulled(); s.roots()
        s.E = {n: np.unique(np.sort(np.vstack([t[:, (0, 1)], t[:, (1, 2)], t[:, (0, 2)]]), 1), axis=0) for n, t in s.T.items() if len(t)}

    def limb(s, b):
        """The bone of her body a bone belongs to: helpers, fingers and chains count for what carries them."""
        while b and (b.endswith(('Helper', 'Twist', 'Soft')) or any(f in b for f in FINGERS) or '.' in b or b.startswith('sleeve_')): b = s.up.get(b)
        return b or 'hips'
    def dominant(s, o):
        gi = {g.index: g.name for g in o.vertex_groups}; return [gi[max(v.groups, key=lambda g: g.weight).group] if v.groups else 'hips' for v in o.data.vertices]
    def tree(s, V, names): 
        vs, fs, who, k = [], [], [], 0
        for n in names: vs.append(V[n]); fs.append(s.T[n] + k); who += [n] * len(s.T[n]); k += len(V[n])
        return (BVHTree.FromPolygons([tuple(v) for v in np.vstack(vs)], [tuple(int(i) for i in f) for f in np.vstack(fs)]), np.vstack(vs), np.vstack(fs), who) if vs and k else None

    # ------------------------------------------------ what is so at rest
    def sits(s):
        """For each point of what she wears: the place on her skin it lies over (the skin looks the same way there), and how far off."""
        T, V, F, who = s.tree(s.V0, s.skins); s.at = {}
        for n in s.worn:
            if s.cls.get(s.end(n)) in ('skirt', 'hair', 'sleeve') and s.end(n) != n: continue      # a board on a skirt goes where the skirt goes
            me = s.obs[n].data; out = []; small = np.ptp(s.V0[n], 0).max() < .1; pts = s.V0[n]
            for i, v in enumerate(me.vertices):
                p = Vector(pts[i]); N = v.normal; h = T.find_nearest(p, NEAR)
                if h[0] is None: continue
                if not small and (h[1].dot(N) < .2): h = min((x for x in T.find_nearest_range(p, NEAR) if x[1].dot(N) > .5), key=lambda x: x[3], default=None)
                if h is None or not small and (p - h[0]).dot(h[1]) < -.004: continue      # its lining, or beside a hand that hangs near it
                out.append((i, F[h[2]], bary(V, F, h[2], h[0]), h[3], who[h[2]]))
            if len(out) >= max(3, .08 * len(pts)): s.at[n] = (np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out]), np.array([o[3] for o in out]))
        s.dom = [b for n in s.skins for b in s.W[n]]

    def meets(s, tree, P, n, r):
        """Does any of these points lie within r of anything that is not n itself?"""
        T, _, _, who = tree; return any(who[h[2]] != n and who[h[2]] not in s.sheets for p in P for h in T.find_nearest_range(Vector(p), r))

    def end(s, n):
        for _ in range(9):
            w, _, x = str(s.kinds.get(n, '')).partition(':')
            if w not in ('on', 'over') or x not in s.kinds: return n
            n = x
        return n

    def touching(s):
        s.touch = []; s.rest = s.tree(s.V0, [m for m in s.obs if len(s.T[m])])
        for n in s.obs:
            if s.cls.get(n) in ('skin', 'head', 'hair') and not str(s.kinds.get(n)).startswith(('tail', 'over')) or n in s.sheets or not len(s.T[n]): continue
            if s.meets(s.rest, s.V0[n], n, .008): s.touch.append(n)

    def hidden(s):
        """Skin under a garment, away from its edges: face middles whose way out meets cloth."""
        G = [n for n in s.obs if s.cls.get(n) in ('cloth', 'skirt', 'sleeve', 'band', 'shoe') and len(s.T[n])]; s.hid = {}; s.under = []
        if not G: return
        T, V, F, who = s.tree(s.V0, G); rim = []
        for n in G:
            t = s.T[n]; e = np.sort(np.vstack([t[:, (0, 1)], t[:, (1, 2)], t[:, (0, 2)]]), 1); u, c = np.unique(e, axis=0, return_counts=True); rim += [s.V0[n][i] for i in np.unique(u[c == 1])]
        kd = KDTree(max(1, len(rim))); [kd.insert(p, i) for i, p in enumerate(rim)]; kd.balance()
        for n in s.skins:
            V_, t = s.V0[n], s.T[n]; C = V_[t].mean(1); N = np.cross(V_[t[:, 1]] - V_[t[:, 0]], V_[t[:, 2]] - V_[t[:, 0]]); A = np.linalg.norm(N, axis=1); N /= A[:, None] + 1e-12; keep = []; by = []
            leg = [any(k in s.limb(s.W[n][f[0]]) for k in ('Leg', 'hips')) for f in t]
            for i in range(len(t)):
                p, m = Vector(C[i]), Vector(N[i]); far = 2e-4; h = (None,)
                while far < .06:                                           # out through a garment from inside: the flank of a robe that an armpit looks at does not dress the armpit
                    h = T.ray_cast(p + m * far, m, .06 - far)
                    if h[0] is None or h[1].dot(m) > .1: break
                    far += h[3] + 2e-4
                else: h = (None,)
                h = (*h[:3], far + h[3]) if h[0] is not None else h
                if h[0] is None or s.kinds.get(who[h[2]]) == 'on:neck' or h[3] > .025 and s.kinds.get(who[h[2]]) not in ('suit', 'skirt') or who[h[2]] in s.sheets: continue
                if s.cls[who[h[2]]] == 'skirt' and leg[i]:
                    if 'Lower' not in s.limb(s.W[n][t[i][0]]) and 'Foot' not in s.limb(s.W[n][t[i][0]]): s.under.append((n, i, who[h[2]], A[i] * .5e6))
                    continue      # a skirt may show it: only not through its cloth
                if rim and kd.find(C[i])[2] < .03: continue
                keep.append(i); by.append(who[h[2]])
            vis = s.seen(s.V0, n, keep, N); s.hid[n] = [(i, b, A[i] * .5e6) for i, b, v in zip(keep, by, vis) if not v]

    DIRS = [Vector((math.sin(math.radians(a)) * math.cos(math.radians(e)), -math.cos(math.radians(a)) * math.cos(math.radians(e)), math.sin(math.radians(e)))) for a, e in [(k * 45, 4) for k in range(8)] + [(k * 90 + 45, 35) for k in range(4)]]
    def seen(s, V, n, idx, N=None):
        """Which of these faces of her skin one sees from round about."""
        T = s.all if V is not s.V0 else s.rest[0]; G = None if V is s.V0 else s.tree(V, [m for m in s.obs if s.cls.get(m) in ('cloth', 'skirt', 'sleeve', 'band', 'shoe') and len(s.T[m])])[0]; t = s.T[n]; C = V[n][t].mean(1); N = np.cross(V[n][t[:, 1]] - V[n][t[:, 0]], V[n][t[:, 2]] - V[n][t[:, 0]]); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; out = []
        for i in idx: c, m = Vector(C[i]), Vector(N[i]); out.append((G is None or G.ray_cast(c + m * 6e-4, m, .06)[0] is None) and any(m.dot(d) > .15 and T.ray_cast(c + m * 6e-4, d, 3.)[0] is None for d in s.DIRS))      # half a thousandth deep is nothing one sees; and what still has its garment over it (a neck, looked at from above into the collar) is dressed
        return out

    def pulled(s):
        """One part, two bones with nothing between them: neighbours on it that go with far-apart parts of her."""
        def path(b): out = [b]; [out.append(b) for _ in range(9) if (b := s.up.get(b))]; return out
        def far(a, b): p, q = path(a), path(b); i = next(i for i, x in enumerate(p) if x in q); return i + q.index(p[i])
        for n in s.obs:
            if s.cls.get(n) in ('skin', 'head') or n in s.sheets or not len(s.T[n]): continue
            L = [s.limb(b) for b in s.W[n]]; t = s.T[n]; P = {}
            for a, b in {tuple(sorted((L[i], L[j]))) for f in t for i, j in ((f[0], f[1]), (f[1], f[2]), (f[0], f[2]))}:
                if a != b and far(a, b) > {'suit': 4, 'tight': 5, 'skirt': 5}.get(s.kinds.get(n), 3) and not ('Leg' in a and 'Leg' in b): P[(a, b)] = far(a, b)      # the two legs of trousers meet in the middle
            if P: (a, b), k = max(P.items(), key=lambda x: x[1]); m = sum(x == a or x == b for x in L); arm = a if 'Arm' in a or 'Hand' in a or 'Leg' in a else b; s.add('pulled', n, 'at rest', k, f'one side goes with {a}, the other with {b}', s.cure_pulled(n, arm, a if arm == b else b))

    def roots(s):
        for c, bs in (s.info.get('chains') or {}).items():
            if c.startswith('sleeve'): continue
            h = s.arm.data.bones[bs[0]].head_local; own = [n for n in s.obs if len(s.T[n]) and not c.startswith('skirt') and any(b in bs for b in s.W[n])] if not c.startswith('hair') else []; o = s.tree(s.V0, [n for n in s.obs if len(s.T[n]) and n not in own]); d = o[0].find_nearest(h)[3]
            if d > LIMITS['root']: s.add('chain', c, 'at rest', d * 1000, f'its root is {d * 1000:.0f} away from anything of her', "tail:BONE in RIG['classes'] says where it is rooted; if the part itself ends in the air, build its root into her in model.py")

        H = [s.obs[n] for n in s.obs if s.cls.get(n) == 'hair' and any(b.startswith('hair') for b in s.W[n])]; T = lies.Trunk(s.arm, s.info, s.obs.values(), min(s.V0[o.name][:, 2].min() for o in H) - .1) if H else None
        for n, (d, a, b) in (lies.Watch(T, H).aslant() if T and T.F else {}).items(): s.add('chain', n, 'at rest', d * 1000, f'hangs {d * 1000:.0f} in front of her from z {a:.2f} to {b:.2f}, aslant with nothing under it', 'in model.py lay its guide on her skin there, or let it fall plumb from the last place that carries it; look from the side')

    # ------------------------------------------------ in a pose
    def look(s, pose, strain):
        dg = bpy.context.evaluated_depsgraph_get(); V = {}
        for n, o in s.obs.items(): e = o.evaluated_get(dg); me = e.to_mesh(); V[n] = np.array([v.co for v in me.vertices], float); e.to_mesh_clear(); V[n] = V[n] if len(V[n]) == len(s.V0[n]) else s.V0[n]
        SK = np.vstack([V[n] for n in s.skins]); names = [m for m in s.obs if len(s.T[m])]; now = s.tree(V, names); s.all = now[0]
        for n, (i, f, w, d0) in s.at.items():
            q = (SK[f] * w[:, :, None]).sum(1); d = np.linalg.norm(V[n][i] - q, axis=1); g = d - d0; lim = LIMITS['behind'] + .6 * d0; m = g > lim
            arm = np.array([any(k in s.limb(s.dom[x]) for k in ('Arm', 'Hand')) for x in f[:, 0]])
            m &= arm if s.cls[n] == 'skirt' else arm | ~s.swings[n][i]      # round her legs a skirt, and what lies on it, goes its own way
            if m.sum() >= max(2, (.5 if np.ptp(s.V0[n], 0).max() < .1 else .1) * len(V[n])):
                on = [s.limb(s.dom[x]) for x in f[m][:, 0]]; b = max(set(on), key=on.count); sh = m.sum() / len(V[n]); s.add('behind', n, pose, float(np.percentile(g[m], 90)) * 1000, f"{sh * 100:.0f}% of it is up to {np.percentile(g[m], 90) * 1000:.0f} from the skin it lay on ({b})", s.cure_behind(n, b, sh))
        for n in s.touch:
            if s.meets(now, V[n], n, LIMITS['floats']): continue
            o = s.tree(V, [m for m in names if m != n and m not in s.sheets]); d = min(o[0].find_nearest(Vector(p))[3] for p in V[n])
            if d > LIMITS['floats']: s.add('floats', n, pose, d * 1000, f'hangs {d * 1000:.0f} away from everything', f"RIG classes {{'{n}': 'on:PART'}}, the part it sits on (or 'on:BONE')")
        for n, H in s.hid.items():
            if not H: continue
            bad = {}
            for (i, by, a), v in zip(H, s.seen(V, n, [h[0] for h in H])):
                if v: k = (by, s.limb(s.W[n][s.T[n][i][0]])); bad[k] = bad.get(k, 0) + a
            tot = {}
            for (by, b), a in bad.items(): tot.setdefault(by, []).append((a, b))
            for by, L in tot.items():
                a = sum(x for x, _ in L)
                if a > LIMITS['skin']: s.add('skin', by, pose, a, f'{a:.0f} mm2 of {n} show that {by} hides at rest, most at {max(L)[1]}', s.cure_skin(by, max(L)[1]))
        SK = s.tree(V, [n for n in s.obs if s.cls.get(n) == 'skirt']); thru = {}
        for n in s.skins:
            U = [u for u in s.under if u[0] == n]
            if not U or not SK: continue
            C, N = V[n][s.T[n]].mean(1), np.cross(V[n][s.T[n][:, 1]] - V[n][s.T[n][:, 0]], V[n][s.T[n][:, 2]] - V[n][s.T[n][:, 0]]); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
            U = [u for u in U if SK[0].ray_cast(Vector(C[u[1]] - N[u[1]] * 6e-4), Vector(-N[u[1]]), .045)[0] is not None]
            for u, v in zip(U, s.seen(V, n, [u[1] for u in U])):
                if v: k = (u[2], s.limb(s.W[n][s.T[n][u[1]][0]])); thru[k] = thru.get(k, 0) + u[3]
        for (by, b), a in thru.items():
            if a > LIMITS['skin']: s.add('skin', by, pose, a, f'{a:.0f} mm2 of {b} come through its cloth', f"more room between {by} and that leg in model.py: a wider hem, or the skin under it slimmer where nobody sees it. Is it a skirt at all? Trousers are 'suit'")
        for n, (hi, lo) in strain.items():
            if s.cls.get(n) == 'skirt' and n in s.obs: hi = s.outside(n, V[n])
            if n in s.obs and hi > LIMITS['stretch'] * (1.45 if n in s.sheets else 1.12 if s.kinds.get(n) == 'suit' else 1.25 if s.cls.get(n) in ('skirt', 'sleeve', 'hair') else 1.) and s.cls.get(n) != 'head':
                E = s.E[n]; l0 = np.linalg.norm(s.V0[n][E[:, 0]] - s.V0[n][E[:, 1]], axis=1); r = np.linalg.norm(V[n][E[:, 0]] - V[n][E[:, 1]], axis=1) / np.maximum(l0, 1e-6) * (l0 > .002); k = int(r.argmax()); p = s.V0[n][E[k]].mean(0)
                s.add('stretch', n, pose, hi, f"{hi:.1f} times its length, worst at ({', '.join(f'{x:.2f}' for x in p)})", f"RIG = dict(smooth={{'{n}': 8}}); if one end goes with the wrong bone, paint=[('{n}', ({', '.join(f'{x:.2f}' for x in p)}), .04, 'BONE', .8)], or split the part there in model.py")

    def outside(s, n, V):
        """A skirt's stretch where one sees it: its wall, not the lining and the pleats' insides that hang between her legs."""
        X, E = s.V0[n], s.E[n]; M = X[E].mean(1); c = X.mean(0); r = np.hypot(M[:, 0] - c[0], M[:, 1] - c[1]); a = ((np.arctan2(M[:, 0] - c[0], M[:, 1] - c[1]) / math.pi + 1) * 6).astype(int) % 12; z = ((M[:, 2] - X[:, 2].min()) / (np.ptp(X[:, 2]) + 1e-9) * 5.99).astype(int); far = np.zeros(len(E), bool)
        for k in set(zip(a, z)): m = (a == k[0]) & (z == k[1]); far[m] = r[m] > .88 * np.percentile(r[m], 90)
        l0 = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1); l = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1); m = far & (l0 > .004); return float(np.percentile(l[m] / l0[m], 99.5)) if m.sum() > 20 else 1.

    # ------------------------------------------------ what helps
    def cure_behind(s, n, b, share):
        if 'Hand' in b and (w := s.arm.data.bones[b].head_local) and all(s.V0[n].min(0)[i] - .01 < w[i] < s.V0[n].max(0)[i] + .01 for i in range(3)): b = b.replace('Hand', 'LowerArm')      # a cuff over the wrist
        k = str(s.kinds.get(n, '')); big = np.ptp(s.V0[n], 0).max() > .1
        if k.startswith('skirt'): return f"it is taken for a skirt: RIG classes {{'{n}': 'suit'}} (trousers, overalls) or 'cloth'"
        if share > .6 and not big: return f"RIG classes {{'{n}': 'on:{b}'}}"
        return f"RIG classes {{'{n}': 'suit'}} if it goes round that limb, or paint=[('{n}', (x, y, z), radius, '{b}', .8)] there"
    def cure_pulled(s, n, limb, trunk): return f"it does not belong to {limb}: RIG classes {{'{n}': 'tail'}} if it hangs or swings, 'on:{trunk}' if it is stiff"
    def cure_skin(s, by, b): return f"more room between {by} and her skin at {b} in model.py, or let them move alike: RIG classes {{'{by}': 'suit'}}, or smooth={{'{by}': 8}}"

    def add(s, gate, part, pose, much, text, cure): s.rows.append(dict(gate=gate, part=part, pose=pose, much=round(float(much), 1), text=text, cure=cure))

def report(ws, info, rows):
    gates = ('behind', 'pulled', 'floats', 'skin', 'stretch', 'chain', 'limb'); best = {}; kinds = info.get('kinds') or info['classes']
    for r in rows:
        k = (r['gate'], r['part']); b = best.get(k)
        if b is None or r['much'] > b['much']: best[k] = dict(r, poses=(b or {}).get('poses', 0) + 1)
        else: b['poses'] += 1
    R = sorted(best.values(), key=lambda r: (gates.index(r['gate']), -r['much']))
    for r in [r for r in R if r['part'].endswith('.R')]:              # both sides: one line
        l = next((q for q in R if q['gate'] == r['gate'] and q['part'] == r['part'][:-2] + '.L'), None)
        if l: R.remove(r); l['part'] += ' and .R'
    L = ['# The rig', '', *(f"- {'FAIL' if any(r['gate'] == g for r in R) else 'pass'} {g}" + (f": {sum(r['gate'] == g for r in R)} parts" if any(r['gate'] == g for r in R) else '') for g in gates)]
    L += [f"- FAIL bones: {f}" for f in info.get('faults') or []]
    if R: L += ['', '## What is wrong (the worst pose of each)', ''] + [f"- {r['gate']}: {r['part']}, {r['pose']}{'' if r['poses'] < 2 else ' and %d more' % (r['poses'] - 1)}: {r['text']}. Cure: {r['cure']}" for r in R]
    if info.get('notes'): L += ['', '## Worth a look', ''] + ['- ' + n for n in info['notes']]
    by = {}
    for n, k in kinds.items():
        if k not in ('head', 'held'): by.setdefault(k, []).append(n)
    L += ['', '## What each part was taken for', ''] + [f"- {k}: {', '.join(sorted(v))}" for k, v in sorted(by.items())]
    open(ws + '/out/rig_report.md', 'w').write('\n'.join(L) + '\n'); json.dump(dict(rows=rows, kinds=kinds), open(ws + '/out/rig_report.json', 'w'), indent=1)
    n = len(R) + len(info.get('faults') or []); print(f"RIG CHECK: {'every gate passes' if not n else f'{n} FAILURES'} (out/rig_report.md)"); [print(f"  FAIL {r['gate']}: {r['part']}, {r['pose']}: {r['text']}. Cure: {r['cure']}") for r in R]

def together(ws):
    """The shares of the poses, drawn side by side (poses.py --share), as one: out/rig/poses.json, out/rig_report.md."""
    from glob import glob
    P = [json.load(open(p)) for p in sorted(glob(ws + '/out/rig/share*.json'))]; rep = {}; joints = {}; [(rep.update(p['poses']), joints.update(p['joints'])) for p in P]; [os.remove(p) for p in glob(ws + '/out/rig/share*.json')]
    worst = {n: max(r.items(), key=lambda kv: kv[1][0]) for n, r in rep.items() if r}; json.dump(dict(poses=rep, worst=worst, joints=joints), open(ws + '/out/rig/poses.json', 'w'), indent=1)
    for n, (p, (hi, lo)) in worst.items(): print(f'POSE {n:10s} worst stretch {hi}x on {p}; ' + ', '.join(f'{k} {v[0]}/{v[1]}' for k, v in sorted(rep[n].items(), key=lambda kv: -kv[1][0])[:4]))
    if all('rows' in p for p in P): report(ws, json.load(open(ws + '/out/rig.json')), [r for p in P for r in p['rows']])

if __name__ == '__main__': together(os.path.abspath(sys.argv[-1]))
