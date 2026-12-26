"""Bulky clothes give way to a hanging arm. A boxy coat, a wide wrap, a padded suit stand off her at the flanks; kept out of them as they were modelled, her arms stood off like a doll's. In life the arm presses the side flat and the
cloth comes out a little before and behind it. So:
  rig.py    bones() sets a small net of bones over each flank (rows from armpit to fingertips, three round it), only where some garment stands off her skin; weigh() gives them the cloth there, each layer as much as it has room under it: pressed
            home, the outer lies on the inner and the inner on her, in the order they were. Skin gets none of it. out/yield.npz keeps the cloud they are fitted to.
  clip.py   hulls() tells the arm solve how far the cloth goes in: down to her and its own thickness, never into her; Give, once the whole clip is posed and before any sleeve falls: where arm, sleeve and hand press, how deep, as slow curves over
            the whole clip (no frame decides by itself); the neighbours in front and behind bulge; then each bone is fitted to the cloth it carries. Where nothing presses, that is the cloth as it was.
A breast gives way by itself (soft.py): the net leaves it alone. A garment that lies close (KEEP) has nothing to give, and gets no bones."""
import math, os
import numpy as np
from mq.soft import ss, reach, SUF
KEEP = .010; DEEPEST = .07; HOME = .90; ANG = (-58., 0., 58.); ROW = .072; BULGE = .28; SKINNED = .0025; FLESH = .5; LAYER = .006      # cloth this near her does not count as bulky, nor what is this far off; how much of its room cloth gives at most; where round a flank the bones sit (degrees, front below 0); a row's height; what comes out before and behind of what goes in beside; cloth between arm and cloth; under an upper arm flesh gives too, unseen in her clothes (in the arm's own radius); what stays between two layers pressed home
def off(P, a, q): t = np.clip((P - a) @ (q - a) / ((q - a) @ (q - a)), 0, 1); return np.linalg.norm(P - a - t[:, None] * (q - a), axis=1), t
def parents(info): return {k: d['parent'] for k, d in (info.get('soft') or {}).items()} | (info.get('yield') or {})

# ------------------------------------------------------------ rig time
def _where(rig, X):
    """Round her and up: (degrees from straight beside her, front below 0; which side; the way in, level)."""
    J = np.array([rig.bones[b][0] for b in ('hips', 'spine', 'chest', 'upperChest', 'neck')]); cy = np.interp(X[:, 2], J[:, 2], J[:, 1]); d = np.stack([X[:, 0], X[:, 1] - cy], 1); r = np.linalg.norm(d, axis=1)
    return np.degrees(np.arctan2(d[:, 1], np.abs(d[:, 0]))), np.where(X[:, 0] >= 0, 1, -1), np.stack([-d[:, 0], -d[:, 1], 0 * r], 1) / np.maximum(r, 1e-6)[:, None], r

def _garments(rig): sh = getattr(rig, 'sheets', {}); return [n for n, c in rig.cls.items() if c in ('cloth', 'skirt', 'band', 'sleeve') and n not in sh and n in rig.ob and max(rig.ob[n].dimensions) > .1 and ((lambda x: x.min() < -.015 and x.max() > .015)(rig.V(n)[:, 0]) or rig.word(n) in ('suit', 'tight'))]      # what goes round her; a bag at her side is carried, not worn

def arms(V, F, B, t0=.22):
    """Which faces of her skin are an arm's: round its axis, and looking away from it (her flank looks at it)."""
    P = [V[list(f)] for f in F]; M = np.array([p.mean(0) for p in P]); N = np.array([np.cross(p[1] - p[0], p[2] - p[0]) for p in P]); out = np.zeros(len(M), bool)
    for b, (a, q) in B.items():
        d, t = off(M, a, q); me = (d < .09) & (t > (t0 if 'Upper' in b else 0.)) & (M[:, 0] * a[0] > 0) & (np.einsum('ij,ij->i', M - a - t[:, None] * (q - a), N) > 0); mid = me & (t > .45) & (t < .95); out |= me & (d < 1.35 * (np.median(d[mid]) if mid.any() else .05))
    return out

def _room(rig, X):
    """How far each point stands off her trunk or legs; 0 where the nearest skin is an arm's."""
    from mathutils.bvhtree import BVHTree
    V = rig.V('body'); T = rig.tri('body'); arm = arms(V, T, {sd + b: tuple(np.array(p) for p in rig.bones[sd + b][:2]) for sd in ('left', 'right') for b in ('UpperArm', 'LowerArm')})
    B = BVHTree.FromPolygons(V.tolist(), T.tolist()); g = np.zeros(len(X))
    for i, x in enumerate(X):
        p, n, k, d = B.find_nearest(x.tolist())
        if p is not None and d < DEEPEST and not arm[k] and (x - np.array(p)) @ np.array(n) > 0: g[i] = d
    return g

def _cloud(rig):
    if not hasattr(rig, '_yield'):
        N = _garments(rig); X = np.concatenate([rig.V(n) for n in N]) if N else np.zeros((0, 3)); rig._yield = None
        if len(X) and 'body' in rig.ob and 'leftUpperArm' in rig.bones:
            S, E = (np.array(p) for p in rig.bones['leftUpperArm'][:2]); W = np.array(rig.bones['leftLowerArm'][1]); L = np.linalg.norm(E - S) + np.linalg.norm(W - E); H = np.array(rig.bones['leftHand'][1]); top, low = S[2] - .035, S[2] - L - 1.6 * np.linalg.norm(H - W)
            from scipy.spatial import cKDTree
            a, sd, m, r = _where(rig, X); g = _room(rig, X); rho = np.median(r[(np.abs(a) < 60) & (X[:, 2] < top) & (X[:, 2] > low)]) if len(X) else .1; U = np.stack([np.radians(a) * rho, X[:, 2], sd * 9.], 1); kd = cKDTree(U); G = np.array([g[k].max() for k in kd.query_ball_point(U, .022)])
            P = ss((top - X[:, 2]) / .045) * ss((X[:, 2] - low) / .03) * ss((np.where(a < 0, 90, 104) - np.abs(a)) / 36); s = P * np.clip(g / np.maximum(G, 1e-6), 0, 1) * ss((G - KEEP * .7) / KEEP); pn = np.concatenate([np.full(len(rig.V(n)), j) for j, n in enumerate(N)]); below = np.array([any(pn[j] != pn[i] and .003 < g[j] < g[i] - .003 for j in k) for i, k in enumerate(kd.query_ball_point(U, .014))]); soft_ = np.max([np.zeros(len(X))] + [reach(X, dict(root=rig.bones[b][0], tip=rig.bones[b][1], r=d['r'] * 1.25)) for b, d in getattr(rig, 'soft', {}).items() if d['kind'] == 'bust'], 0); s = s * (1 - ss(soft_ * 2.5)); s = s * np.where(below, np.clip(1 - LAYER / np.maximum(g, 1e-6), .3, 1), 1); q = s > .35
            if q.sum() > 12 and max(G[q].max(), 0) > KEEP * 1.5: rig._yield = dict(N=N, at=np.cumsum([0] + [len(rig.V(n)) for n in N]), X=X, a=a, sd=sd, m=m, r=r, g=g, G=G, s=s, soft=soft_, U=U, rho=rho, lo=X[q, 2].min(), hi=X[q, 2].max())
    return rig._yield

def bones(rig):
    """rig.py, beside soft.bones: the net over each flank."""
    rig.give = {}; Y = _cloud(rig)
    if Y is None or rig.conf.get('yield') == 0: return
    n = int(np.clip(round((Y['hi'] - Y['lo']) / ROW), 2, 5)); Z = Y['lo'] + (np.arange(n) + .5) * (Y['hi'] - Y['lo']) / n; T = [b for b in ('hips', 'spine', 'chest', 'upperChest') if b in rig.bones]; J = np.array([rig.bones[b][0] for b in T + ['neck']]); q = Y['s'] > .3
    for sd, sg in (('left', 1), ('right', -1)):
        for i, z in enumerate(Z):
            for k, a in enumerate(ANG):
                u = np.array([sg * math.cos(math.radians(a)), math.sin(math.radians(a)), 0]); near = q & (Y['sd'] == sg) & (np.abs(Y['a'] - a) < 32) & (np.abs(Y['X'][:, 2] - z) < ROW * .8)
                if near.sum() < 4: continue
                o = np.array([0, np.interp(z, J[:, 2], J[:, 1]), z]); h = o + u * np.percentile(Y['r'][near], 85); par = next((b for b in reversed(T) if rig.bones[b][0].z <= z), 'hips'); nm = f'{sd}Flank{i}{"abc"[k]}{SUF}'
                rig.add(nm, h, h - u * .02, par, (0, 0, 1)); rig.give[nm] = dict(parent=par, u=(math.radians(a) * Y['rho'], z, sg * 9.), row=i, col=k)

def nest(rig, clear=.0065):
    """A bulky layer right under another, a hair apart, comes out through it wherever the upper one is coarse or bends otherwise: it has room under it, so it is drawn that much closer to her."""
    from mathutils.bvhtree import BVHTree
    from scipy.spatial import cKDTree
    Y = _cloud(rig); N = [n for n in Y['N'] if n in rig.weights]; big = [n for n in N if len(rig.V(n)) > 60 and min(sorted(rig.ob[n].dimensions)[1:]) > .1]; T = {n: BVHTree.FromPolygons(rig.V(n).tolist(), rig.tri(n).tolist()) for n in big}; said = []
    S = [rig.V(n) for n, c in rig.cls.items() if c == 'sleeve' and n in rig.ob]; SX = np.concatenate(S) if S else np.zeros((0, 3))      # where a sleeve is sewn on nothing moves: the seam would gape
    for n in big:
        j = Y['N'].index(n); g = Y['g'][Y['at'][j]:Y['at'][j + 1]]; X = rig.V(n); Q = np.array([v.normal for v in rig.ob[n].data.vertices]); m = Y['m'][Y['at'][j]:Y['at'][j + 1]]; Q = np.where((Q * m).sum(1, keepdims=True) > 0, -Q, Q); d = np.zeros(len(X)); under = np.full(len(X), 1.); more = clear + .015 * ss(Y['soft'][Y['at'][j]:Y['at'][j + 1]] * 2)      # over a breast further: a coarse coat bridges it there; # a lining looks in: its cloth lies the other way
        for o in big:
            if o == n: continue
            for i in np.flatnonzero(g > .008):
                h = T[o].ray_cast((X[i] - Q[i] * .003).tolist(), Q[i].tolist(), more[i] + .003)
                if h[0] is not None: d[i] = max(d[i], min(more[i] + .003 - h[3], g[i] - .005))
            for i in np.flatnonzero(g > .004):                              # and never under what it lies on itself
                h = T[o].ray_cast((X[i] - Q[i] * .0005).tolist(), (-Q[i]).tolist(), .02); under[i] = min(under[i], h[3] - .003) if h[0] is not None else under[i]
        if d.max() < .001 or sum(d > 0) > .6 * len(d): continue
        k = cKDTree(X); D, I = k.query(X, min(9, len(X))); w = 1 / (D + .004)
        for _ in range(3): d = np.maximum(d, (d[I] * w).sum(1) / w.sum(1))
        d = np.minimum(d, np.maximum(np.minimum(g - .004, under), 0)); d = d * ss((cKDTree(SX).query(X)[0] - .005) / .02) if len(SX) else d; Z = X - Q * d[:, None]; [setattr(v, 'co', z.tolist()) for v, z in zip(rig.ob[n].data.vertices, Z)]; said.append(f'{n} {d.max() * 1000:.0f} mm')
    if said: print('RIGGED yield: drawn in under what covers it:', ', '.join(said))

def firm(rig):
    """A rolled sleeve and the arm in it: from the middle of the upper arm on both are the arm's alone. Beside a boxy coat they had taken some of its shoulder, stayed back as she reached out, and the elbow came through."""
    from scipy.spatial import cKDTree
    V = rig.V('body'); T = rig.tri('body')
    for n, sl in rig.sleeve.items():
        if not sl.get('rolled'): continue
        sd = 'left' if sl['side'] == '.L' else 'right'; a, e = (np.array(q) for q in rig.bones[sd + 'UpperArm'][:2]); w = np.array(rig.bones[sd + 'LowerArm'][1]); me = np.zeros(len(V), bool); me[np.unique(T[arms(V, T, {sd + 'UpperArm': (a, e), sd + 'LowerArm': (e, w)}, .3)])] = True
        o = rig.ob[n]; k = int(o.get('shell', 0)); X = rig.V(n); L = sorted((l for l in SL_loops([list(p.vertices) for p in o.data.polygons if not k or max(p.vertices) < k]) if len(l) > 5), key=lambda l: np.linalg.norm(X[l].mean(0) - a)); seam, lip = L[0], L[-1]
        for q in rig._yield['N'] if rig._yield else ():                    # nor does the coat's side under the armhole hang on her forearm: it was pulled out as a flap and the seam gaped
            if rig.cls[q] != 'cloth' or q not in rig.weights or (cKDTree(rig.V(q)).query(X[seam])[0] < .006).mean() < .5: continue
            nm, W = rig.weights[q]; W = np.array(W, float); low = np.array([b.startswith(sd) and any(x in b for x in ('LowerArm', 'Elbow', 'Forearm', 'Hand')) for b in nm]); rest = W[:, ~low].sum(1); ok = rest > .05; t = W.sum(1); W[np.ix_(ok, low)] = 0; W[ok] *= (t[ok] / rest[ok])[:, None]; rig.weights[q] = (nm, W)
        for part, X, on in ((n, rig.V(n), None), ('body', V, me)):
            nm, W = rig.weights[part]; W = np.asarray(W, float); W = W / np.maximum(W.sum(1, keepdims=True), 1e-9); t = (X - a) @ (e - a) / ((e - a) @ (e - a)); f = ss((t - .3) / .3) * on if on is not None else ss(((ds := cKDTree(X[seam]).query(X)[0]) / np.maximum(ds + cKDTree(X[lip]).query(X)[0], 1e-6) - .06) / .5); nm = list(nm)      # a deep armhole reaches far down the arm: the sleeve leaves the coat by its way from that seam
            for b in ('UpperArm', 'LowerArm'):
                if sd + b not in nm: nm.append(sd + b); W = np.hstack([W, np.zeros((len(W), 1))])
            arm = np.array([b.startswith(sd) and any(x in b for x in ('UpperArm', 'LowerArm', 'Elbow', 'Forearm', 'Hand')) for b in nm]); lost = W[:, ~arm].sum(1) * f; W[:, ~arm] *= (1 - f)[:, None]; own = W[:, arm].sum(1); k = own > .02
            W[np.ix_(k, arm)] *= (1 + lost[k] / own[k])[:, None]; W[~k, nm.index(sd + 'UpperArm')] += lost[~k] * (t[~k] < 1); W[~k, nm.index(sd + 'LowerArm')] += lost[~k] * (t[~k] >= 1); rig.weights[part] = (nm, W)

def resewn(rig, fade=.03):
    """A firm sleeve is sewn to its coat point for point: now that the net has its share of the coat, the sleeve's edge gets the very same, or the seam opens under a lifted arm."""
    from scipy.spatial import cKDTree
    for n, sl in rig.sleeve.items():
        if n in rig.sheets or n not in rig.weights: continue
        X = rig.V(n); C = [(cKDTree(rig.V(o)).query(X), o) for o in rig._yield['N'] if o in rig.weights and rig.cls[o] == 'cloth']
        if not C: continue
        (d, j), o = max(C, key=lambda c: (c[0][0] < .003).sum()); edge = d < .003; k = int(rig.ob[n].get('shell', 0)); L = [l for l in SL_loops([list(p.vertices) for p in rig.ob[n].data.polygons if not k or max(p.vertices) < k]) if len(l) > 5]
        if L: h = max(L, key=lambda l: edge[l].mean()); edge |= (cKDTree(X[h]).query(X)[0] < .004) & (d < .02) if edge[h].mean() > .3 else False      # the whole armhole, also where it was drawn a little off the coat
        if edge.sum() < 6: continue
        q, i = cKDTree(X[edge]).query(X); f = ss(1 - q / fade); a, W = rig.weights[n]; b, Wo = rig.weights[o]; names = list(a) + [x for x in b if x not in a]; M = np.zeros((len(X), len(names))); M[:, :len(a)] = np.asarray(W, float) / np.maximum(np.asarray(W, float).sum(1, keepdims=True), 1e-9); P = np.zeros_like(M); P[:, [names.index(x) for x in b]] = (np.asarray(Wo, float) / np.maximum(np.asarray(Wo, float).sum(1, keepdims=True), 1e-9))[j[edge][i]]
        rig.weights[n] = (names, M * (1 - f[:, None]) + P * f[:, None]); print(f'RIGGED yield: {n} sewn to {o} again at {edge.sum()} points')

def alike(rig, fade=.02):
    """The arm in a rolled sleeve bends as that sleeve does, point for point, as far as its edge: by weights of its own the point of the elbow came out behind, in every step that bent it."""
    from scipy.spatial import cKDTree
    V = rig.V('body'); T = rig.tri('body')
    for n, sl in rig.sleeve.items():
        if not sl.get('rolled') or n not in rig.weights: continue
        sd = 'left' if sl['side'] == '.L' else 'right'; a, e = (np.array(q) for q in rig.bones[sd + 'UpperArm'][:2]); w = np.array(rig.bones[sd + 'LowerArm'][1]); me = np.zeros(len(V), bool); me[np.unique(T[arms(V, T, {sd + 'UpperArm': (a, e), sd + 'LowerArm': (e, w)}, .3)])] = True
        X = rig.V(n); lip = X[rim(rig, n, a)].mean(0); ax = (w - a) / np.linalg.norm(w - a); t = (V - a) @ (e - a) / ((e - a) @ (e - a)); f = me * ss((t - .3) / .3) * ss(1 - ((V - lip) @ ax) / fade); i = np.flatnonzero(f > .01); d, j = cKDTree(X).query(V[i], 6); g = 1 / (d + .003) ** 2; g /= g.sum(1, keepdims=True)
        ns, Ws = rig.weights[n]; nb, Wb = rig.weights['body']; Ws = np.asarray(Ws, float); Ws = Ws / np.maximum(Ws.sum(1, keepdims=True), 1e-9); Wb = np.asarray(Wb, float); Wb = Wb / np.maximum(Wb.sum(1, keepdims=True), 1e-9); arm = [k for k, b in enumerate(ns) if b.startswith(sd) and any(x in b for x in ('Arm', 'Elbow'))]; names = list(nb) + [ns[k] for k in arm if ns[k] not in nb]
        P = np.einsum('ij,ijk->ik', g, Ws[j])[:, arm]; own = P.sum(1); f[i] *= ss((own - .3) / .4); P /= np.maximum(own, 1e-9)[:, None]; M = np.zeros((len(V), len(names))); M[:, :len(nb)] = Wb; Q = np.zeros((len(i), len(names))); Q[:, [names.index(ns[k]) for k in arm]] = P; M[i] = M[i] * (1 - f[i])[:, None] + Q * f[i][:, None]; rig.weights['body'] = (names, M)

def rim(rig, n, a):
    """The edge of a sleeve that is furthest from the shoulder a: its points."""
    o = rig.ob[n]; k = int(o.get('shell', 0)); X = rig.V(n); return max((l for l in SL_loops([list(p.vertices) for p in o.data.polygons if not k or max(p.vertices) < k]) if len(l) > 5), key=lambda l: np.linalg.norm(X[l].mean(0) - a))

def together(rig, Y, W0, WY, out, far=.045):
    """What lies under another garment goes with it, point by point: pressed, bent or swung differently, the lower one stood out through the upper (a wrap through a coat at the breast, shorts through a shirt)."""
    from mathutils.bvhtree import BVHTree
    from scipy.spatial import cKDTree
    out['moved'] = np.zeros(len(W0), bool); N = [n for n in Y['N'] if n in rig.weights]; big = [n for n in N if len(rig.V(n)) > 60 and max(rig.ob[n].dimensions) > .12 and rig.cls[n] in ('cloth', 'skirt', 'sleeve')]; at = {n: np.flatnonzero(out['part'] == Y['N'].index(n)) for n in big}; V = {n: rig.V(n) for n in big}; T = {n: BVHTree.FromPolygons(V[n].tolist(), rig.tri(n).tolist()) for n in big}; K = {n: cKDTree(V[n]) for n in big}; took = {}
    depth = {n: float(np.median(out['g'][at[n]])) for n in big}; unseen = inside(rig); VB = rig.V('body'); tb = rig.tri('body'); trunk = np.ones(len(VB), bool); trunk[np.unique(tb[arms(VB, tb, {sd + b: tuple(np.array(p) for p in rig.bones[sd + b][:2]) for sd in ('left', 'right') for b in ('UpperArm', 'LowerArm')}, .1)])] = False; unseen = unseen[trunk]; near_ = cKDTree(VB[trunk]).query      # over skin that is never seen it may go as deep as what covers it: nothing shows under it, and the order holds
    for n in sorted(big, key=lambda n: -depth[n]):                          # the outermost first
        X, m = V[n], out['m'][at[n]]; Q = np.array([v.normal for v in rig.ob[n].data.vertices]); Q = np.where((Q * m).sum(1, keepdims=True) > 0, -Q, Q); best = np.full(len(X), far); by = [None] * len(X); P = np.zeros_like(X)
        for o in big:
            if o == n or rig.cls[o] == 'skirt' and rig.cls[n] != 'skirt': continue      # a swinging skirt leaves what is under it alone
            for i in range(len(X)):
                h = T[o].ray_cast((X[i] - Q[i] * .002).tolist(), Q[i].tolist(), far)
                if h[0] is not None and h[3] < best[i]: best[i] = h[3]; by[i] = o; P[i] = h[0]
        c = ss((far - best) / (.4 * far))
        if c.max() < .05: continue
        k = cKDTree(X); D, I = k.query(X, min(7, len(X))); w = 1 / (D + .004); own = c.copy()
        for _ in range(2): c = np.minimum((c[I] * w).sum(1) / w.sum(1), own + .5)
        for o in big:
            i = np.array([j for j in range(len(X)) if by[j] == o and c[j] > .02], int)
            if not len(i): continue
            d, q = K[o].query(P[i], 4); g = 1 / (d + .002) ** 2; g = g / g.sum(1, keepdims=True); src, dst, f = at[o][q], at[n][i], c[i]
            for M in (W0, WY): M[dst] = M[dst] * (1 - f[:, None]) + np.einsum('ij,ijk->ik', g, M[src]) * f[:, None]
            t = WY[dst].sum(1); as_ = (g * out['s'][src]).sum(1); own_ = np.where(out['g'][dst] > 1e-6, out['room'][dst], as_); own_ = np.where(unseen[near_(X[i])[1]], np.maximum(own_, as_), own_); out['s'][dst] = np.maximum(out['s'][dst], own_ * f); WY[dst] *= (out['s'][dst] / np.maximum(t, 1e-9))[:, None]; WY[dst[t < 1e-6]] = 0; out['s'][dst] = WY[dst].sum(1)      # as deep as its own room, not the other's: pressed in with a coat, a wrap went into her belly right beside the coat's hem. (Its own room, also where it hung on her shoulder until now: a shirt's side stayed where it was under a vest pressed in by 30 mm. Beside an arm nothing says how much room it has: there it goes as deep as what covers it)
            out['moved'][dst] = True; took.setdefault(n, []).append(f'{o} {len(i)}')
    if took: print('RIGGED yield: goes with what covers it:', '; '.join(f'{n} with {", ".join(v)}' for n, v in took.items()))

def solid(o):
    """A bag, a box at her side, a cup as thick as a fist: no ribbon that gives way to an arm."""
    d = sorted(o.dimensions); return d[0] > .02 and d[1] > .065 and d[2] > .085 or d[0] > .04

def weigh(rig):
    """rig.py, once all cloth has its weights and before what sits on it takes them over: the net's share."""
    firm(rig)
    if not rig.give: return
    nest(rig)
    from scipy.spatial import cKDTree
    Y = _cloud(rig); B = list(rig.give); kd = cKDTree(np.array([rig.give[b]['u'] for b in B])); K = min(4, len(B)); D, I = kd.query(Y['U'], K); w = np.maximum(1 - D / np.maximum(D[:, -1:], 1e-9), 0) ** 1.5; w[Y['s'] <= 0] = 0; w /= np.maximum(w.sum(1, keepdims=True), 1e-9); out = {k: [] for k in ('X', 's', 'room', 'g', 'm', 'sd', 'part')}; names = sorted({c for n in Y['N'] if n in rig.weights for c in rig.weights[n][0]}); W0, WY = [], []
    for j, n in enumerate(Y['N']):
        if n not in rig.weights: continue                                # it sits on another part and takes that one's
        c = slice(Y['at'][j], Y['at'][j + 1]); nm, W = rig.weights[n]; W = np.asarray(W, float); W = W / np.maximum(W.sum(1, keepdims=True), 1e-9); trunk = np.array([not any(x in b for x in ('Arm', 'Hand', 'Shoulder', 'Elbow')) for b in nm]); s = Y['s'][c] * (W[:, trunk].sum(1) if trunk.any() else 0); s = np.where(s < .02, 0, s); F = np.zeros((len(W), len(B))); np.put_along_axis(F, I[c], w[c] * s[:, None], 1)
        E = np.zeros((len(W), len(names))); [E.__setitem__((slice(None), names.index(b)), E[:, names.index(b)] + W[:, i]) for i, b in enumerate(nm)]
        W0.append(E); WY.append(F); [out[k].append(v) for k, v in dict(X=Y['X'][c], s=s, room=np.where(Y['s'][c] < .02, 0, Y['s'][c]), g=Y['g'][c], m=Y['m'][c], sd=Y['sd'][c], part=np.full(len(W), j)).items()]
    if not W0: return
    W0, WY, out = np.vstack(W0), np.vstack(WY), {k: np.concatenate(v) for k, v in out.items()}; together(rig, Y, W0, WY, out)
    for j in np.unique(out['part']):
        c = out['part'] == j; W = np.hstack([W0[c] * (1 - out['s'][c][:, None]), WY[c]]); k = W.max(0) > 1e-4
        if WY[c].max() > 0 or out['moved'][c].any(): rig.weights[Y['N'][j]] = ([b for b, q in zip(names + B, k) if q], W[:, k])
    resewn(rig); alike(rig)
    np.savez(rig.ws + '/out/yield.npz', names=names, bones=B, parts=Y['N'], W0=W0, WY=WY, row=[rig.give[b]['row'] for b in B], col=[rig.give[b]['col'] for b in B], **{k: v for k, v in out.items() if k not in ('moved', 'room')}); q = out['s'] > .4
    print(f"RIGGED yield: {len(B)} bones over {', '.join(Y['N'][j] for j in np.unique(out['part'][q]))}: room up to {out['g'][q].max() * 1000:.0f} mm, half of it over {np.median(out['g'][q]) * 1000:.0f}")

def inside(rig):
    """Skin inside a bulky one-piece with sleeves of its own: nobody sees it, it may step back (rig.slim). -> which points"""
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    X = rig.V('body'); out = np.zeros(len(X), bool); E = abs(rig.bones['leftUpperArm'][1].x) if 'leftUpperArm' in rig.bones else 9.
    if not rig.give: return out
    N = np.array([v.normal for v in rig.ob['body'].data.vertices])
    for n in rig._yield['N']:
        V = rig.V(n)
        if rig.cls[n] != 'cloth' or V[:, 0].max() < E or V[:, 0].min() > -E: continue
        T = BVHTree.FromPolygons(V.tolist(), rig.tri(n).tolist()); out |= np.array([T.ray_cast(Vector(x) + Vector(m) * 1e-4, Vector(m), .09)[0] is not None for x, m in zip(X, N)])
    return out | closed(rig, X, N)

def closed(rig, X, N, low=.06, high=.03, step=.01):
    """Her trunk where cloth goes all the way round it: a hoodie, a dress with its sleeves sewn on. Not what shows at the neck, nor near the hem, nor her arms. An open coat hides nothing by itself. -> which points"""
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    V, F, k = [], [], 0
    for n, c in rig.cls.items():
        if n in rig.ob and (n in rig._yield['N'] and c in ('cloth', 'skirt') or c == 'sleeve'): v = rig.V(n); V += v.tolist(); F += (rig.tri(n) + k).tolist(); k += len(v)
    out = np.zeros(len(X), bool)
    if not F: return out
    T = BVHTree.FromPolygons(V, F); J = np.array([rig.bones[b][0] for b in ('hips', 'spine', 'chest', 'upperChest', 'neck')]); way = [Vector((math.cos(a), math.sin(a), 0)) for a in np.arange(32) * math.pi / 16]; ring = lambda z: all(T.ray_cast(Vector((0, float(np.interp(z, J[:, 2], J[:, 1])), z)), u, .3)[0] is not None for u in way); mid = float(rig.bones['spine'][0].z)
    if not ring(mid): return out
    lo = hi = mid
    while ring(lo - step): lo -= step
    while ring(hi + step): hi += step
    hip = float(rig.bones['leftUpperLeg'][0].z); t = rig.tri('body'); arm = np.zeros(len(X), bool); arm[np.unique(t[arms(X, t, {sd + b: tuple(np.array(p) for p in rig.bones[sd + b][:2]) for sd in ('left', 'right') for b in ('UpperArm', 'LowerArm')}, .1)])] = True
    q = np.flatnonzero((X[:, 2] > max(lo + low, hip - .02)) & (X[:, 2] < hi - high) & ~arm); out[q] = [T.ray_cast(Vector(X[i]) + Vector(N[i]) * 1e-4, Vector(N[i]), .09)[0] is not None for i in q]
    if out.any(): print(f'RIGGED yield: closed round her from {lo:.2f} to {hi:.2f}, {int(out.sum())} points of her skin step back inside')
    return out

def back(rig, most=.007):
    """How far her skin steps back under cloth that is pressed on it, away from where it shows: the cloth is fitted to a few bones and may be some millimetres off."""
    X = rig.V('body'); d = np.zeros(len(X))
    if not rig.give: return d
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    from scipy.spatial import cKDTree
    N = np.array([v.normal for v in rig.ob['body'].data.vertices]); T = [BVHTree.FromPolygons(rig.V(n).tolist(), rig.tri(n).tolist()) for n in rig._yield['N'] if n in rig.weights]; at = np.array([any(t.ray_cast(Vector(x) + Vector(m) * 1e-4, Vector(m), .09)[0] is not None for t in T) for x, m in zip(X, N)])
    if not at.any(): return d
    free = cKDTree(X[~at]).query(X)[0] if (~at).any() else np.full(len(X), 1.); q = rig._yield['s'] > .15; near = cKDTree(rig._yield['X'][q]).query(X)[0]; return most * at * ss((free - .008) / .025) * ss((.09 - near) / .03)

def hide(rig, skin=.028, cloth=.02):
    """Marks what lies deep under a bulky garment, that far from where it ends: skin inside a one-piece, a layer under another. Nobody sees it, and in a lifted armpit or on a breast it peeped out by a millimetre. (Not under a cape or a wide collar: that is laid over her arms by itself and lifts.) The rig keeps it (hulls, checks); shed() leaves it out of the model that is played."""
    if not rig.give: return
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    from scipy.spatial import cKDTree
    N = [n for n in rig._yield['N'] if n in rig.weights and len(rig.V(n)) > 60 and rig.cls[n] in ('cloth', 'skirt')]; T = {n: BVHTree.FromPolygons(rig.V(n).tolist(), rig.tri(n).tolist()) for n in N}; said = []
    def mark(n, under, margin):
        X = rig.V(n); o = rig.ob[n]
        if not under.any(): return
        deep = under & (cKDTree(X[~under]).query(X)[0] > margin if (~under).any() else True)
        if rig.cls[n] == 'skirt' and (~under).any(): k = cKDTree(X[~under]); deep &= [not any(X[~under][j, 2] < X[i, 2] - .004 for j in k.query_ball_point(X[i], .05)) for i in range(len(X))]      # a coat's hem lifts off the skirt below it further than a vest's off its own shirt
        f = [all(deep[i] for i in p.vertices) for p in o.data.polygons]
        if sum(f): at = o.data.attributes.new('mq_hidden', 'BOOLEAN', 'FACE'); at.data.foreach_set('value', f); said.append(f'{n} {sum(f)} of {len(f)}')
    V = rig.V('body'); F = rig.tri('body'); deep = np.zeros(len(V), bool)
    if rig.suited.any(): deep |= rig.suited & (cKDTree(V[~rig.suited]).query(V)[0] > skin)
    if deep.any():                                                         # nor what one sees at a slant past the edge of a bodice that stands off her (a bare shoulder cut out of it): there the hollow showed, and in it the lining of her back
        P, Q, k = [], [], 0
        for n in rig.ob:
            if n == 'body' or rig.cls.get(n) in ('suit', 'cloth', 'skirt', 'sleeve', 'tight', 'band'): v = rig.V(n); P += v.tolist(); Q += (rig.tri(n) + k).tolist(); k += len(v)
        B = BVHTree.FromPolygons(P, Q); M = np.array([v.normal for v in rig.ob['body'].data.vertices]); was = deep.sum()
        for i in np.flatnonzero(deep):
            m = M[i]; a = np.cross(m, (0, 0, 1.) if abs(m[2]) < .8 else (1., 0, 0)); a /= np.linalg.norm(a); b = np.cross(m, a); x = Vector(V[i] + m * .001)
            deep[i] = all(B.ray_cast(x, Vector(m * math.cos(e) + (a * math.cos(h) + b * math.sin(h)) * math.sin(e)), .4)[0] is not None for e in (.6, .95, 1.2) for h in np.arange(12) * math.pi / 6)
        if was > deep.sum(): said.append(f'(but {was - deep.sum()} points of skin stay: an opening shows them)')
    for n, sl in rig.sleeve.items():                                       # and the arm in a sleeve, two fingers in from its edge; four in a wide open one, which one looks into (less than half its length: a small figure's sleeve is short)
        if n in rig.cuffs: continue
        deep_ = .022 if sl.get('rolled') else .035 if n not in rig.sheets or rig.sheets[n]['grip'] else .09
        sd = 'left' if sl['side'] == '.L' else 'right'; a, e = (np.array(q) for q in rig.bones[sd + 'UpperArm'][:2]); w = np.array(rig.bones[sd + 'LowerArm'][1]); me = np.zeros(len(V), bool); me[np.unique(F[arms(V, F, {sd + 'UpperArm': (a, e), sd + 'LowerArm': (e, w)}, .3)])] = True
        o = rig.ob[n]; k = int(o.get('shell', 0)); X = rig.V(n); lip = max((l for l in SL_loops([list(p.vertices) for p in o.data.polygons if not k or max(p.vertices) < k]) if len(l) > 5), key=lambda l: np.linalg.norm(X[l].mean(0) - a)); ax = (w - a) / np.linalg.norm(w - a); B = BVHTree.FromPolygons(X.tolist(), rig.tri(n).tolist()); q = np.array([v.normal for v in rig.ob['body'].data.vertices])
        deep_ = min(deep_, .42 * float((X[lip].mean(0) - a) @ ax)); t = (V - a) @ ax; q_ = me & ((X[lip].mean(0) - V) @ ax > deep_) & (t > .3 * np.linalg.norm(e - a)); C = np.where((t < (e - a) @ ax)[:, None], a + (e - a) * (t / ((e - a) @ ax))[:, None], e + (w - e) * np.clip((t - (e - a) @ ax) / max((w - e) @ ax, 1e-6), 0, 1)[:, None]); u1 = np.cross(ax, (0, 1., 0)); u1 /= np.linalg.norm(u1); u2 = np.cross(ax, u1); way = [Vector(u1 * math.cos(h) + u2 * math.sin(h)) for h in np.arange(12) * math.pi / 6]
        deep |= q_ & np.array([bool(q_[i]) and (B.ray_cast(Vector(V[i]) + Vector(q[i]) * 1e-4, Vector(q[i]), .09)[0] is not None or sum(any(b.ray_cast(Vector(C[i]), h, .3)[0] is not None for b in (B, *T.values())) for h in way) > 8) for i in range(len(V))])      # through a deep armhole the underside of an arm looks into the coat, not out of it: cloth round it is what counts (an open coat leaves a gap in front, a bare shoulder half the way round)
    f = [all(deep[i] for i in p.vertices) for p in rig.ob['body'].data.polygons]
    if sum(f): at = rig.ob['body'].data.attributes.new('mq_hidden', 'BOOLEAN', 'FACE'); at.data.foreach_set('value', f); said.append(f'body {sum(f)} of {len(f)}')
    for n in N:
        X = rig.V(n); Q = np.array([v.normal for v in rig.ob[n].data.vertices]); m = _where(rig, X)[2]; Q = np.where((Q * m).sum(1, keepdims=True) > 0, -Q, Q); O = [o for o in N if o != n and rig.cls[o] != 'skirt' and o not in (getattr(rig, 'mantle', None) or {}).get('parts', ())]; over = np.array([any(T[o].ray_cast(Vector(x) + Vector(q) * 1e-4, Vector(q), .05)[0] is not None for o in O) for x, q in zip(X, Q)], bool)
        mark(n, over, cloth)
    if said: print('RIGGED yield: never seen, left out of the model:', ', '.join(said))

def shed(bpy):
    """clip.py merge, before the export: without what hide() marked."""
    import bmesh
    for o in bpy.data.objects:
        if o.type != 'MESH' or 'mq_hidden' not in o.data.attributes: continue
        b = bmesh.new(); b.from_mesh(o.data); k = b.faces.layers.bool['mq_hidden']; bmesh.ops.delete(b, geom=[f for f in b.faces if f[k]], context='FACES'); b.to_mesh(o.data); b.free(); o.data.attributes.remove(o.data.attributes['mq_hidden'])

def rolled(rig, n, a, e, w):
    """A sleeve rolled or pushed up: it ends before the wrist, and its edge is drawn in round the arm: what ends it is a thick firm ring. That goes with the elbow (fasten.elbow), whole and round; as loose cloth it fell apart into rags."""
    o = rig.ob[n]; k = int(o.get('shell', 0)); X = rig.V(n); a, w = np.array(a), np.array(w); t = (X - a) @ (w - a) / ((w - a) @ (w - a)); L = SL_loops([list(p.vertices) for p in o.data.polygons if not k or max(p.vertices) < k]); L = sorted((l for l in L if len(l) > 5), key=lambda l: t[l].mean())[1:]; end = float(np.percentile(t, 99))      # the first is the armhole
    if not L or not .5 < end < .88: return False
    e = np.array(e); d = np.minimum(off(X, a, e)[0], off(X, e, w)[0]); lip = float(d[L[-1]].mean()); full = max((float(np.percentile(d[(t > u) & (t <= u + .06)], 75)) for u in np.arange(end - .3, end - .02, .03) if ((t > u) & (t <= u + .06)).sum() > 8), default=0.); yes = lip < .86 * full
    if yes: print(f'RIGGED yield: {n} is rolled up, {full * 1000:.0f} mm round the arm and {lip * 1000:.0f} at its edge: a firm ring, no loose cloth')
    return yes
def SL_loops(F):
    from mq import sleeve
    return sleeve.loops_of(F)

# ------------------------------------------------------------ clip time
CLOUD = {}
def cloud(C):
    if 'Y' not in CLOUD:
        f = C.WS + '/out/yield.npz'; CLOUD['Y'] = None
        if (C.RIGI or {}).get('yield') and os.path.exists(f): D = np.load(f); CLOUD['Y'] = {k: D[k] for k in D.files}; Y = CLOUD['Y']; Y['give'] = np.maximum(np.minimum(Y['g'] * HOME, Y['g'] - .0025), 0) * np.clip(Y['s'] / .8, 0, 1)
    return CLOUD['Y']

def hulls(C, HULLS):
    """clip.py: S, what an arm may not pass: beside her, below the shoulder, that is her skin and a tenth of the cloth's room. (A one-piece's sleeve is rooted in its trunk and goes with the arm: it must not hold the arm off either.)"""
    Y = cloud(C); o = C.bpy.data.objects.get('body')
    if Y is None or o is None: return
    from mathutils.bvhtree import BVHTree
    from scipy.spatial import cKDTree
    V = np.array([v.co for v in o.data.vertices]); F = [tuple(p.vertices) for p in o.data.polygons]; no = arms(V, F, {b: (np.array(C.B[b].head_local), np.array(C.B[b].tail_local)) for sd in ('left', 'right') for b in (sd + 'UpperArm', sd + 'LowerArm')}, .02); near = cKDTree(Y['X']); T = BVHTree.FromPolygons(V.tolist(), [f for f, n in zip(F, no) if not n]); top = C.B['leftUpperArm'].head_local.z; el = top - C.B['leftUpperArm'].length; soft_ = FLESH * C.cap_of('leftUpperArm')
    for b, h in HULLS.items():
        if b in ('head', 'neck'): continue
        R = C.B[b].matrix_local; S = h['S'].copy()
        for i in range(h['nz']):
            for j in range(h['nt']):
                t = -math.pi + (j + .5) * 2 * math.pi / h['nt']; o_ = R @ C.Vector((0, h['z0'] + (i + .5) * (h['z1'] - h['z0']) / h['nz'], 0)); u = (R.to_3x3() @ C.Vector((math.cos(t), 0, math.sin(t)))).normalized(); q = T.ray_cast(o_ + u * .5, -u, .5)
                if q[0] is None or near.query(np.array(o_ + u * S[i, j]))[0] > .035: continue      # a bag, a sheath: that does not give
                k = max(.5 - q[3], .5 * C.B['leftUpperArm'].head_local.x); f = float(ss((100 - math.degrees(math.atan2(abs(u.y), abs(u.x)))) / 38) * ss((top - o_.z) / .02 + .5)); S[i, j] -= f * max(0., S[i, j] - k - max(.003, (1 - HOME) * (S[i, j] - k))) + f * soft_ * float(ss((o_.z - el + .10) / .10))
        h['S'] = S
    C.BODY['yield'] = float(np.percentile(Y['give'][Y['s'] > .3], 90))

def pressed(C, X):
    """Her as dressed (points at rest), the cloth pressed home: what a hand is laid on (moves.py)."""
    Y = cloud(C)
    if Y is None: return X
    from scipy.spatial import cKDTree
    q = Y['give'] > .001; d, i = cKDTree(Y['X'][q]).query(X); return X + (Y['m'][q] * Y['give'][q][:, None])[i] * np.clip(1 - d / .012, 0, 1)[:, None]

def carry(X, w, sm, Z, Rp):
    """The net's bones, frames x net x 3 x 4, that bring the cloth X (its shares of them w, how much of it is theirs sm) to Z (frames x points x 3). Rp: how the bones that carry them are turned."""
    F, K = len(Z), w.shape[1]; om = w * sm[:, None] ** 2; om = np.where(w > .05, om, 0); out = np.zeros((F, K, 3, 4)); tot = np.maximum(om.sum(0), 1e-9); xc = (om.T @ X) / tot[:, None]; yc = np.einsum('ik,fij->fkj', om, Z) / tot[:, None]
    H = np.einsum('ik,ia,fib->fkab', om, X, Z) - tot[:, None, None] * np.einsum('ka,fkb->fkab', xc, yc); H = H + 2e-3 * tot[:, None, None] * .03 * np.swapaxes(Rp, 2, 3)      # leaning on the bone that carries it: too few points do not say how they are turned
    U, _, Vt = np.linalg.svd(H); d = np.sign(np.linalg.det(np.swapaxes(Vt, 2, 3) @ np.swapaxes(U, 2, 3))); Vt[..., 2, :] *= d[..., None]; R = np.swapaxes(Vt, 2, 3) @ np.swapaxes(U, 2, 3); out[..., :3] = R; out[..., 3] = yc - np.einsum('fkab,kb->fka', R, xc)
    for _ in range(12):                                                  # then moved, not turned, until all of them together carry it
        e = Z - np.einsum('ik,fkab,ib->fia', w, out[..., :3], X) - np.einsum('ik,fka->fia', w, out[..., 3]); out[..., 3] += .8 * np.einsum('ik,fia->fka', om, e) / tot[:, None]
    return out, e

def still(arm, info, ws):
    """A still pose (poses, lab): the net where the cloth it carries goes by its own weights, as in a clip where nothing presses. Left to the trunk it held a skirt's side back while a leg lifted the rest."""
    import bpy
    from mathutils import Matrix
    f = ws + '/out/yield.npz'
    if not info.get('yield') or not os.path.exists(f): return
    bpy.context.view_layer.update(); Y = np.load(f); q = np.flatnonzero(Y['s'] > .06); X, S = Y['X'][q], Y['WY'][q]; sm = S.sum(1); B = arm.data.bones; P = arm.pose.bones; mv = lambda b: np.array(P[b].matrix @ B[b].matrix_local.inverted())
    Z = np.einsum('ij,jkl,il->ik', Y['W0'][q], np.array([mv(str(b))[:3] for b in Y['names']]), np.c_[X, np.ones(len(X))]); par = [info['yield'][str(b)] for b in Y['bones']]; Mp = [mv(p) for p in par]; out, _ = carry(X, S / np.maximum(sm[:, None], 1e-9), sm, Z[None], np.array([m[:3, :3] for m in Mp])[None])
    for b, p, m, o in zip((str(b) for b in Y['bones']), par, Mp, out[0]): P[b].matrix_basis = Matrix((np.linalg.inv(np.array(B[b].matrix_local)) @ np.linalg.inv(m) @ np.vstack([o, [0, 0, 0, 1.]]) @ np.array(B[b].matrix_local)).tolist())
    bpy.context.view_layer.update()

class Give:
    def __init__(s, C):
        s.C, s.Y = C, cloud(C); s.caps = []; cls = C.RIGI['classes']; sheets = C.RIGI.get('sheets') or {}; on = []; wide = {}
        for o in C.bpy.data.objects:                                       # what she wears on her arms: a sleeve, or that part of a one-piece
            if o.type != 'MESH' or cls.get(o.name) not in ('sleeve', 'cloth'): continue
            if o.name in sheets: wide[np.sign(np.mean([v.co.x for v in o.data.vertices]))] = True; continue
            gi = {g.index: any(x in g.name for x in ('Arm', 'Elbow')) for g in o.vertex_groups}; on += [v.co[:] for v in o.data.vertices if sum(g.weight for g in v.groups if gi[g.group]) > .7]
        on = np.array(on).reshape(-1, 3)
        for sd, (nm, g) in C.SIDES.items():
            for b, a0, a1 in (('UpperArm', .28, 1.), ('LowerArm', 0., 1.), ('Hand', 0., 1.75)):
                bn = C.B[nm + b]; p, q = np.array(bn.head_local), np.array(bn.tail_local); r = C.cap_of(nm + b); add = 0.
                if b != 'Hand':
                    d, t = off(on, p, q); m = (t > a0) & (t < a1) & (d < .09) & (on[:, 0] * g > 0); add = .007 if wide.get(g) else .45 * max(0., float(np.percentile(d[m], 60)) - r) if m.sum() > 8 else 0.
                n = max(3, int(np.linalg.norm(q - p) * (a1 - a0) / (.6 * r)) + 1); s.caps.append((nm + b, g, p + (q - p) * np.linspace(a0, a1, n)[:, None], r + add))
    def curve(s, c, a):
        """A slow curve that is nowhere less than a asks for."""
        return s.C.slow(c, a, HOLD=2, EASE=1.6)
    def solve(s, c, M, names):
        """M: frames x bones x 3 x 4, how each bone moved from rest (names); -> the net's own, frames x net x 3 x 4."""
        Y = s.Y; F, K = len(M), len(Y['bones']); at = {n: i for i, n in enumerate(names)}; q = np.flatnonzero(Y['s'] > .06); q = q[:: max(1, len(q) // 3000)]; X, W, m, S = Y['X'][q], Y['W0'][q], Y['m'][q], Y['WY'][q]; sm = S.sum(1); w = S / np.maximum(sm[:, None], 1e-9); cap = Y['give'][q]; ib = [at[str(b)] for b in Y['names']]; A = np.zeros((F, K)); room = np.array([cap[w[:, k] > .4].max(initial=0.) if (w[:, k] > .4).any() else cap[w[:, k].argmax()] for k in range(K)]); side = np.array([1 if str(b).startswith('left') else -1 for b in Y['bones']]); X0 = np.zeros((F, len(q), 3)); D = np.zeros_like(X0); need = np.zeros((F, len(q)))
        for f in range(F):
            T = np.einsum('ij,jkl->ikl', W, M[f][ib]); X0[f] = np.einsum('ikl,il->ik', T[..., :3], X) + T[..., 3]; d = np.einsum('ikl,il->ik', T[..., :3], m); D[f] = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            for b, g, P, r in s.caps:
                Mb = M[f][at[b]]; Q = P @ Mb[:, :3].T + Mb[:, 3]; v = Q[None] - X0[f][:, None]; l = np.einsum('ijk,ik->ij', v, D[f]); h2 = (r + SKINNED) ** 2 - ((v ** 2).sum(2) - l ** 2); h = np.sqrt(np.maximum(h2, 0)); t = np.where((h2 > 0) & (l - h < cap[:, None] + .004), l + h, 0).max(1); need[f] = np.maximum(need[f], np.where(Y['sd'][q] == g, t, 0))
        s.asked = need.max(1); need = np.minimum(need, cap); sq = np.maximum(sm, .3)
        for _ in range(24):                                              # each bone as deep as the cloth on it asks for
            v = np.maximum(need - (A @ w.T) * sq, 0) / sq; A = np.minimum(A + .6 * np.stack([(v * w[:, k]).max(1) for k in range(K)], 1), room)
        up = [[j for j in range(K) if side[j] == side[k] and Y['col'][j] == Y['col'][k] and abs(Y['row'][j] - Y['row'][k]) == 1] for k in range(K)]; A = np.minimum(np.stack([np.maximum(A[:, k], .5 * A[:, up[k]].max(1)) if up[k] else A[:, k] for k in range(K)], 1), room)      # a dent runs out, it does not stop at a row
        s.left = np.maximum(need - (A @ w.T) * sq, 0).max(1); A = np.minimum(s.curve(c, A), room); B = A.copy()
        for k in range(K):                                               # what goes in beside comes out before and behind, where nothing presses
            n = [j for j in range(K) if side[j] == side[k] and Y['row'][j] == Y['row'][k] and abs(Y['col'][j] - Y['col'][k]) == 1]
            if n: B[:, k] = A[:, k] - np.minimum(BULGE * np.maximum(A[:, n].max(1) - 1.6 * A[:, k], 0), .15 * room[k] + .003)
        s.A = B; Z = X0 + D * (B @ w.T)[..., None]; par = [at[s.C.RIGI['yield'][str(b)]] for b in Y['bones']]; out, e = carry(X, w, sm, Z, M[:, par][..., :3])
        s.miss = float(np.percentile(np.linalg.norm(e, axis=2) * sm, 98)); return out

def bake(C, c, REC, SIZE, Ms=None, names=None, pre=0):
    """clip.py: REC (every bone in every frame) gets the net; Ms, what the sleeves fall on, too."""
    if cloud(C) is None: return
    g = Give(C); bs = [b.name for b in C.B]; rest = {b: np.array(C.B[b].matrix_local) for b in bs}; ri = {b: np.linalg.inv(rest[b]) for b in bs}; M = np.zeros((len(REC), len(bs), 3, 4))
    for f, r in enumerate(REC):
        for b, (q, l) in r.items(): P = C.P[b]; P.rotation_quaternion = q; P.location = l; P.scale = SIZE[f].get(b, (1., 1., 1.))
        C.upd(); M[f] = np.array([(np.array(C.P[b].matrix) @ ri[b])[:3] for b in bs])
    N = g.solve(c, M, bs); at = {b: i for i, b in enumerate(bs)}; E = lambda a: np.vstack([a, [0, 0, 0, 1.]]); from_ = {}
    for k, b in enumerate(str(x) for x in g.Y['bones']):
        p = C.RIGI['yield'][b]; rel = [np.linalg.inv(E(M[f, at[p]])) @ E(N[f, k]) for f in range(len(REC))]; from_[b] = rel
        for f, r in enumerate(REC): l, q, _ = C.Matrix((ri[b] @ rel[f] @ rest[b]).tolist()).decompose(); r[b] = (q, l)
    if Ms is not None and len(Ms):
        for i in range(len(Ms)):
            f = (i - pre) % c.frames if c.loop else max(0, i - pre); f = min(f, len(REC) - 1); Ms[i] = np.array(Ms[i])
            for b, rel in from_.items(): j, p = names.index(b), names.index(C.RIGI['yield'][b]); Ms[i][j] = (E(Ms[i][p][:3]) @ rel[f])[:len(Ms[i][j])]
    print(f'NOTE {c.name}: her clothes give way up to {g.A.max() * 1000:.0f} mm (asked {g.asked.max() * 1000:.0f}), {g.left.max() * 1000:.0f} mm short, the bones {g.miss * 1000:.1f} mm off the cloth')
