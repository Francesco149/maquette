"""What is fastened to something, and stays in one piece: used by wear.py (a look put together) and rig.py (its weights).

A bow, a badge, a bag with its flap and the parcel in it are solid: another figure under them moves, turns or sizes them, it never bends them. Every point sent its own way by the flesh beneath and by the layers it has to clear, a bag's flap was a crumpled leaf. So:
  groups   which parts of an item are one solid thing: what its words (`on:...`) say is stiff and touches, unless it goes round her (a breastplate takes her shape, a cuff her wrist); and with it whatever lies on it (whole)
  hold     each such thing brought back to its own shape where the cloth round it went, out of that cloth as a whole; it never turns by more than the cloth does (points sent out of the cloth one by one turned a button by 29 degrees and a ladle by 27)
  tie      a bow that was cut from what it was tied round (a sleeve this one does not wear) hung in the air and each of its loops went with whatever was nearest: it gets a band of its own round the limb it was made for, and is seated on it
  cuffed   the end of a sleeve that runs into a firm cuff goes with the cuff
  sewn     a sleeve in one piece with nothing (`suit` on one arm) is the bodice's at the seam and its arm's further out, and nothing of the flank beside it
  cape     cloth that hangs over plates which ride on an arm keeps clear of them wherever that arm goes"""
import math
import numpy as np
from mq import sort
A = np.array
def ease(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)

# ------------------------------------------------------------ wear.py
def round_her(X, J):
    """Does it go round her neck, trunk or a limb?"""
    ax = [(J['neck'], (J['hip.L'] + J['hip.R']) / 2), (J['neck'] + [0, 0, .06], J['neck'] - [0, 0, .06])] + [(J[a + s], J[b + s]) for _, a, b in sort.LIMBS for s in ('.L', '.R')]
    for p, q in ax:
        t, r, a = sort.round_axis(X, p, q); m = (t > -.6) & (t < 1.6)
        if m.mean() > .6 and sort.sectors(a[m]) >= 9 and np.percentile(r[m], 4) > .4 * np.median(r[m]): return True      # (a plate that closes over the shoulder has points on the arm's line itself)
    return False

def groups(X, kinds, J, said=(), near=.006, most=.26):
    """X {part: points}, kinds {part: word}; said: groups the cutter named. -> [[parts], ...]"""
    out = [list(g) for g in said]; have = {n for g in out for n in g}; J = {k: A(v['at']) for k, v in J.items()}; left = [n for n in X if n not in have and kinds.get(n, '').startswith('on:') and np.ptp(X[n], 0).max() < most and not round_her(X[n], J)]; T = {n: sort.KD(X[n]) for n in left}
    while left:
        g = [left.pop(0)]
        for a in g: more = [b for b in left if kinds[b] == kinds[a] and T[a].query(X[b])[0].min() < near]; g += more; left = [b for b in left if b not in more]
        out.append(g)
    return whole(out, kinds)

def whole(G, kinds):
    """What lies on a solid thing by its own word is part of that thing: a card on its board, each fitted for itself, sank half into it. -> the groups, joined"""
    G = [list(g) for g in G]
    for g in list(G):
        to = {w.split(':', 1)[1] for n in g if (w := kinds.get(n, '')).startswith(('on:', 'over:'))}; h = next((h for h in G if h is not g and to & set(h)), None)
        if h is not None: h += [n for n in g if n not in h]; G = [q for q in G if q is not g]
    return G

def degrees(R): return math.degrees(math.acos(max(-1., min(1., (np.trace(R) - 1) / 2))))
def cloth_turn(a, g, X0, X, reach=.03, far=.06):
    """How the cloth round a solid thing (points a, parts g) turned; none where there is hardly any."""
    from mq import fit as K; by = [i for i in range(len(X)) if i not in g and np.ptp(X0[i], 0).max() > .08]
    if not by: return
    p, q = np.vstack([X0[i] for i in by]), np.vstack([X[i] for i in by]); d = sort.KD(a).query(p)[0]; r = max(reach, float(np.sort(d)[min(11, len(d) - 1)])); return K.turn(p[d <= r], q[d <= r])[0] if r < far and len(d) > 11 else None

def hold(G, X0, X, F, skin0, skin, straps=(), gap=.001, most=.012):
    """G: groups of numbers; X0, X: the points of every part before and after another figure came under them; F: faces; skin0, skin: her surface then and now (trees); straps: numbers of what such a thing may hang from: its end goes along. -> new points, how far the furthest had been bent"""
    from mq import fit as K; X = list(X); bent = 0.
    for g in G:
        a, b = np.vstack([X0[i] for i in g]), np.vstack([X[i] for i in g]); c = cloth_turn(a, g, X0, X); m = c is not None and degrees(K.turn(a, b)[0]) > degrees(c) + 5; R = K.rigid(a, b, .9, 1.25, by=a @ c.T if m else None, most=0); Y = R(a); Y0 = Y; near = {i: sort.KD(a).query(X0[i])[0] for i in straps if i not in g}; bent = max(bent, float(np.linalg.norm(Y - b, axis=1).max())); box = lambda P, q: ((P > q.min(0) - .03) & (P < q.max(0) + .03)).all(1).any(); by = [i for i in range(len(X)) if i not in g and not (i in near and near[i].min() < .008) and np.ptp(X0[i], 0).max() > .08 and box(X0[i], a)]
        for t0, t1 in [(skin0, skin)] + [(K.tree(X0[i], F[i]), K.tree(X[i], F[i])) for i in by]:
            d0 = np.nan_to_num(K.closest(t0, a, .03)[2], nan=.03)
            for _ in range(4):
                _, N, d = K.closest(t1, Y, .03); need = np.where(np.isnan(d) | (d0 < 2e-4), 0, np.minimum(d0 * .8, gap) - d); k = int(need.argmax())      # out of the cloth, no further: a plate lies between two others
                if need[k] < 1e-4 or np.linalg.norm(Y + N[k] * need[k] - Y0, axis=1).max() > most: break
                Y = Y + N[k] * need[k]
        go = (Y - Y0)[0]; k = 0
        for i in g: X[i] = Y[k:k + len(X[i])]; k += len(X[i])
        for i, d in near.items():
            if d.min() < .008: c = X0[i][d < .008]; f = ease(1 - sort.KD(c).query(X0[i])[0] / .07)[:, None]; X[i] = X[i] + (R(X0[i]) + go - X[i]) * f; X[i], _ = K.clear(X[i], [K.tree(X[j], F[j]) for j in g if np.ptp(X[j], 0).max() > .05], .0025, reach=.03, wide=.012, only=(d > .012).astype(float))      # and it does not run through the rest of it
    return X, bent

def lie(X0, X, F, on, most=.034):
    """A collar, a ribbon, a strap that lay on a garment lies on it as it did, by its own distance: a larger bust curved the blouse away under a collar that had gone out flat, and its points stood off as blades. on: [(piece, the garment)], numbers. Only a piece that has come off it by more than 4 mm is touched."""
    from mathutils import Vector
    from mq import fit as K; X = list(X); moved = []
    for i, h in on:
        Q = [[f[0], f[k], f[k + 1]] for f in F[h] for k in range(1, len(f) - 1)]; T = K.tree(X0[h], Q); Y = X[i].copy(); f = np.zeros(len(Y)); to = Y.copy()
        for k, p in enumerate(X0[i]):
            co, n, fi, d = T.find_nearest(Vector(p), most)
            if co is None: continue
            a, b, c = X0[h][Q[fi]]; w = bary(A(co), a, b, c); q = X[h][Q[fi]]; m = np.cross(q[1] - q[0], q[2] - q[0]); l = np.linalg.norm(m)
            if l > 1e-12: to[k] = w @ q + m / l * float((Vector(p) - co).dot(n)); f[k] = 1 - ease((d - .5 * most) / (.5 * most))
        e = (to - Y) * f[:, None]
        if np.percentile(np.linalg.norm(e, axis=1), 95) < .004: continue
        E = A(sorted({(min(a, b), max(a, b)) for q in F[i] for a, b in zip(q, q[1:] + q[:1])})); c = np.bincount(E.ravel(), minlength=len(Y))[:, None] + 1.
        for _ in range(2): S = e.copy(); np.add.at(S, E[:, 0], e[E[:, 1]]); np.add.at(S, E[:, 1], e[E[:, 0]]); e = S / c
        X[i] = Y + e; moved.append((i, float(np.linalg.norm(e, axis=1).max())))
    return X, moved
def bary(p, a, b, c):
    u, v, w = b - a, c - a, p - a; uu, uv, vv, wu, wv = u @ u, u @ v, v @ v, w @ u, w @ v; D = uu * vv - uv * uv + 1e-18; s = (vv * wu - uv * wv) / D; t = (uu * wv - uv * wu) / D; return A([1 - s - t, s, t])

def tie(X, main, P, Q, F_all, own, n=18, wide=.0042):
    """X {part: points} of a bow without what it was tied round; P, Q: the limb's bone; F_all (V, F) all she wears and is, own: which part each of its faces is of. The bow is turned so that its ends hang along the limb, and laid on it; the band goes round there.
    -> new points, (points, faces) of the band, the part it lies on"""
    from mathutils import Vector
    from mq import fit as K
    T = K.tree(*F_all); L = np.linalg.norm(Q - P); d = (Q - P) / L; k = main; c = X[k].mean(0); t = float(np.clip((c - P) @ d, .3 * L, .72 * L)); m = P + d * t; o = c - P - d * ((c - P) @ d); o /= np.linalg.norm(o); s = np.cross(d, o); on = {}
    def r_(m, u):                                                          # the surface round that limb: the last one met within reach of its middle
        x, l, hit = Vector(m), 0., None
        for _ in range(8):
            h = T.ray_cast(x, Vector(u), .075 - l)
            if h[0] is None: break
            if hit is not None and h[3] > .012: break                      # her flank, past the arm
            l += h[3]; hit = l; on[own[h[2]]] = on.get(own[h[2]], 0) + 1; x = h[0] + Vector(u) * 1e-4; l += 1e-4
        return hit
    U = [o * math.cos(a) + s * math.sin(a) for a in np.arange(n) * 2 * math.pi / n]; R = A([[np.nan if (h := r_(m + d * w, u)) is None else h for u in U] for w in (-wide, 0, wide)]); R = np.where(np.isnan(R), np.nanmedian(R), R); r = np.minimum(R.max(0), 1.35 * np.median(R)); r = np.maximum(r, (np.roll(r, 1) + np.roll(r, -1)) / 2)
    ring = lambda w, h: A([m + d * w + u * (q + h) for u, q in zip(U, r)]); V = np.vstack([ring(-wide, .0002), ring(-wide * .75, .0020), ring(wide * .75, .0020), ring(wide, .0002)]); F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(3) for j in range(n)]
    q = V[F[n]]; F = F if np.cross(q[1] - q[0], q[2] - q[0]) @ o > 0 else [f[::-1] for f in F]
    al = np.vstack(list(X.values())); f_ = np.linalg.eigh(np.cov((al - al.mean(0)).T))[1][:, 0]; f_ = f_ * (1 if f_ @ o > 0 else -1); R0 = turned(f_, o) if f_ @ o > .2 else np.eye(3)      # flat on the limb: it was flat on a wide sleeve, which looks another way
    down = R0 @ A([0, 0, -1.]); down -= o * (down @ o); down /= np.linalg.norm(down); a = math.atan2(np.cross(down, d) @ o, down @ d); C, S = math.cos(a), math.sin(a); W = A([[0, -o[2], o[1]], [o[2], 0, -o[0]], [-o[1], o[0], 0]]); R_ = (np.eye(3) + S * W + (1 - C) * W @ W) @ R0
    Y = {n_: (x - c) @ R_.T + m for n_, x in X.items()}; low = np.percentile((Y[k] - m) @ o, 5); Y = {n_: y + o * (r[0] + .0016 - low) for n_, y in Y.items()}
    for n_, y in Y.items():                                                 # its ends lie on the limb, they do not go into it
        _, N, e = K.closest(T, y, .03); y += o * np.clip(np.nan_to_num(.0015 - e, nan=0.), 0, .02).max()
    return Y, (V, F), max(on, key=on.get)

def lost(IT, names, bones):
    """Bows and the like whose words say they sit on a part she does not wear, on a limb: [(item, [parts], the bone of the limb they were made for)]"""
    from mq import cut as C; out = []
    for i in IT:
        for g in i['stiff']:
            w = [i.get('kinds', {}).get(n, '') for n in g]
            if not all(n in i['ob'] for n in g) or not all(k.startswith('on:') and k[3:] not in names and k[3:] not in bones for k in w): continue
            t = {}
            for n in g:
                for v in C.weights(i['ob'][n]):
                    for b, x in v: t[b] = t.get(b, 0) + x
            for sd in ('left', 'right'): t[sd + 'UpperArm'] = t.get(sd + 'UpperArm', 0) + t.pop(sd + 'Shoulder', 0)      # what was sewn into an armhole hung on the collarbone half the way down
            b = max(t, key=t.get)
            if b.endswith(('UpperArm', 'LowerArm', 'UpperLeg', 'LowerLeg')): out.append((i, g, b))
    return out

def wear(IT, CL, X0, skin0, bare, bones, joints, slots, parts):
    """All of the above on a look: IT her items, CL their cloth, X0 where its points were before her build. -> notes, new parts [(name, object, item)]"""
    import bpy
    from mq import cut as C
    from mq import fit as K
    note, new = [], []; at = {id(o): k for k, o in enumerate(CL)}; F = [[tuple(p.vertices) for p in o.data.polygons] for o in CL]; X1 = [K.xyz(o) for o in CL]; soft_ = [i for i in IT if i['slot'] in slots]; X = X1
    depth = lambda i, n, k=0: k if k > 8 or not (w := i.get('kinds', {}).get(n, '')).startswith('over:') else depth(i, w[5:], k + 1); on = [(depth(i, n), at[id(o)], at[id(i['ob'][w[5:]])]) for i in soft_ for n, o in i['ob'].items() if (w := i.get('kinds', {}).get(n, '')).startswith('over:') and w[5:] in i['ob'] and i['kinds'].get(w[5:]) in ('cloth', 'suit')]      # (an apron's frill hangs from a skirt's folds, it does not lie on them)
    X, m = lie(X0, X, F, [(a, b) for _, a, b in sorted(on)]); m and note.append(f"{len(m)} pieces laid on their garment again, up to {max(x for _, x in m) * 1000:.0f} mm")
    SK = {n: w for i in IT for n, w in i.get('kinds', {}).items()}           # (a sash's tails lie on the skirt and stay there: see ends)
    G = [[at[id(i['ob'][n])] for n in g if n in i['ob']] for i in soft_ for g in i['stiff']]; X, bent = hold([g for g in G if g], X0, X, F, skin0, bare(), [at[id(o)] for i in soft_ for n, o in i['ob'].items() if (w := i.get('kinds', {}).get(n, '')).startswith(('over:', 'span')) and SK.get(w[5:]) != 'skirt' and np.ptp(K.xyz(o), 0).max() > .15]); bent > .001 and note.append(f'{len(G)} solid things brought back to their shape, bent by up to {bent * 1000:.0f} mm')
    for o, a, b in zip(CL, X1, X): d = b - a; np.abs(d).max(initial=0) > 1e-6 and C.through(o, lambda Q, d=d: Q + d)
    for i, g, b in lost(soft_, parts, bones):
        obs = [i['ob'][n] for n in g]; V, Q, own, k = [], [], [], 0
        for n, o in [(n, o) for n, o in parts.items() if o not in obs and (n == 'body' or o in CL)]: q = [tuple(j + k for j in p.vertices) for p in o.data.polygons]; V.append(K.xyz(o)); Q += q; own += [n] * len(q); k += len(V[-1])
        P = {n: K.xyz(o) for n, o in zip(g, obs)}; c = np.vstack(list(P.values())).mean(0); main = next((n for n in g if 'knot' in n), min(g, key=lambda n: np.linalg.norm(P[n].mean(0) - c))); Y, (BV, BF), host = tie(P, main, *(A(q) for q in joints(b)), (np.vstack(V), Q), own)
        for n, o in zip(g, obs): d = Y[n] - P[n]; C.through(o, lambda Z, d=d: Z + d)
        mo = i['ob'][main]; nm = main.replace('knot', 'band') if 'knot' in main else main.split('.')[0] + '_band' + (main[-2:] if main[-2:] in ('.L', '.R') else ''); me = bpy.data.meshes.new(nm); me.from_pydata(BV.tolist(), [], BF); me.update(); me.shade_smooth(); me.materials.append(mo.data.materials[0]); o = bpy.data.objects.new(nm, me)
        for q in ('mat', 'kind', 'sym'): o[q] = mo.get(q) or ''
        big = max(mo.data.polygons, key=lambda p: p.area); uv = A([mo.data.uv_layers[0].data[l].uv[:] for l in big.loop_indices]); uv = uv.mean(0) + (uv - uv.mean(0)) * .3; L = me.uv_layers.new(name='UVMap').data      # its colour is the knot's
        for l in me.loops: L[l.index].uv = uv[l.vertex_index % len(uv)]
        C.weigh(o, [[(b, 1.)]] * len(BV)); i['ob'][nm] = o; i['parts'][nm] = dict(i['parts'][main]); i['kinds'].update({n: 'on:' + nm for n in g}); i['kinds'][nm] = 'over:' + host; new.append((nm, o, i)); note.append(f"{main.split('.')[0]} tied round the {b} with a band of its own, over {host}")
    return note, new

# ------------------------------------------------------------ rig.py
def way(X, F, pins):
    """How far each point is from the seam, over the cloth itself, and which pin is its nearest."""
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra
    E = np.vstack([F[:, (0, 1)], F[:, (1, 2)], F[:, (0, 2)]]); w = sort.KD(X).query_pairs(2e-4, output_type='ndarray'); E = np.vstack([E, w]) if len(w) else E; E = np.unique(np.sort(E, 1), axis=0); L = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) + 1e-7; G = sparse.coo_matrix((L, (E[:, 0], E[:, 1])), shape=(len(X),) * 2).tocsr()
    d, _, by = dijkstra(G, directed=False, indices=pins, min_only=True, return_predecessors=True); return d, by

def sew(X, F, W, pins, Wp, arm, r):
    """Weights W of a sleeve whose points `pins` are sewn to cloth with the weights Wp there: the cloth's at the seam, the arm's alone (columns `arm`) from r along the sleeve on."""
    d, by = way(X, F, pins); at = np.full(len(X), -1); at[pins] = np.arange(len(pins)); ok = np.isfinite(d); own = W * arm; own = np.where(own.sum(1, keepdims=True) > .02, own, W); own = own / (own.sum(1, keepdims=True) + 1e-12)
    K_ = np.exp(-(np.linalg.norm(X[:, None] - X[pins][None], axis=2) / (.25 * r)) ** 2 + (np.where(ok, d, 0) / (.25 * r))[:, None] ** 2) + 1e-9; K_[pins] = np.eye(len(pins)); K_ = K_ / K_.sum(1, keepdims=True); f = np.where(ok, ease(np.where(ok, d, 0) / r), 1.)[:, None]; return (K_ @ Wp) * (1 - f) + own * f

def swings():
    """Where an upper arm goes, standing, walking and gesturing: hanging close to straight out, a little behind her to well before her. -> directions for her left arm"""
    out = []
    for up in (8, 20, 35, 55, 75):
        for back in (12, 0, -15, -35): a, b = math.radians(up), math.radians(back); d = A([math.sin(a), math.sin(b) * math.cos(a), -math.cos(a) * math.cos(b)]); out.append(d / np.linalg.norm(d))
    return out
def turned(d0, d1):
    v = np.cross(d0, d1); c = float(d0 @ d1); K_ = A([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K_ + K_ @ K_ / (1 + c)

def behind(X, F, plates, S, E, over=None, on=None, gap=.006, wide=.05, most=.06):
    """A cape X (faces F) over plates [(points, faces, how much of the arm's way they go)] that ride on the arm S..E: how far back each of its points has to hang so that they never come through it. Its edge stays under the plate `over` (points, faces) it comes out from, and above what lies beneath that (`on`, points)."""
    d0 = (E - S) / np.linalg.norm(E - S); sg = np.sign(d0[0]); need = np.zeros(len(X)); st = .006; D = [sort.dense(v, t, .004) for v, t, _ in plates]; go = np.concatenate([np.full(len(q), float(w)) for q, (_, _, w) in zip(D, plates)]); D = np.vstack(D)
    G = X[:, (0, 2)]
    for d in swings():
        P = D + ((D - S) @ turned(d0, d * [sg, 1, 1]).T + S - D) * go[:, None]; P = P[P[:, 1] > S[1]]
        if not len(P): continue
        k = sort.KD(P[:, (0, 2)]); near = k.query_ball_point(G, 1.5 * st); y = A([P[q, 1].max() if len(q) else -9. for q in near]); need = np.maximum(need, np.where(y > -9, y + gap - X[:, 1], 0))
    need = np.clip(need, 0, most); L = sort.KD(G); d, i = L.query(G, k=min(48, len(G))); f = ease(1 - d / wide); m = (need[i] * f).max(1); m = (m[i] * f).sum(1) / f.sum(1); m = np.maximum(m, need)
    was = need > 1e-3; lowest = float(X[was, 2].min()) if was.any() else 9.; below = X[:, 2] < lowest; up = np.flatnonzero(~below)      # what hangs further down hangs from there: as far back
    if below.any() and len(up):
        for b in np.flatnonzero(below): m[b] = max(m[b], .85 * m[up[np.argsort(np.abs(X[up, 0] - X[b, 0]))[:6]]].max())
    if over is None: return m
    O = sort.dense(*over, .004); O = O[O[:, 1] > S[1]]; ko = sort.KD(O[:, (0, 2)]); W = A([(1 - u - v, u, v) for u in np.linspace(0, 1, 6) for v in np.linspace(0, 1 - u, 6)])      # and it comes out from under the edge of the plate it hangs from, not through it: nobody sees how far in under that it begins
    def under_(P): q = ko.query_ball_point(P[:, (0, 2)], .0075); return A([O[i, 1].min() if len(i) else 9. for i in q])      # (its inner wall)
    top = under_(X); hid = np.flatnonzero(top < 9)
    if not len(hid): return m
    k, j = sort.KD(X[hid]).query(X); hid = np.flatnonzero((top < 9) | (k < .035) & (X[:, 2] > X[hid[j], 2] - .006)); top = np.where(top < 9, top, 9.)      # and what is beside it at that height goes with it
    dh = np.linalg.norm((X[hid][:, None] - X[hid][None]) * [1, .3, 1.6], axis=2); near = ease(1 - dh / .04); even = lambda v, w=ease(1 - dh / .03): (w * v).sum(1) / w.sum(1); m[hid] = even(np.minimum(m[hid], top[hid] - .0035 - X[hid, 1]))      # as one edge: point by point it came out in teeth
    floor = np.full(len(hid), -.022)
    if on is not None: q = on[on[:, 1] > S[1]]; q = [q[i, 1].max() if len(i) else -9. for i in sort.KD(q[:, (0, 2)]).query_ball_point(X[hid][:, (0, 2)], .008)]; floor = np.maximum(floor, np.minimum(A(q) + .0015 - X[hid, 1], 0))
    for _ in range(12):
        Y = X[:, 1] + m; Q = np.einsum('ki,fij->fkj', W, np.c_[X[:, 0], Y, X[:, 2]][F]); lim = under_(Q.reshape(-1, 3)).reshape(Q.shape[:2]); bad = np.where(lim < 9, Q[..., 1] - lim + .0025, 0).max(1)
        if bad.max() < 5e-4: break
        less = np.zeros(len(X)); np.maximum.at(less, F.ravel(), np.repeat(bad, 3)); m[hid] = np.maximum(m[hid] - .6 * even((near * less[hid]).max(1)), floor)
    free = hid[top[hid] > 8.9]; m[free] = np.maximum(m[free], need[free]); return m      # (beside the plate only what it lies on counts)

# what follows takes the Rig (rig.py) and changes its weights, or the rig's own copy of a mesh
def stiffs(s): return [n for n in s.kind if s.word(n) == 'on' and s.kind[n][3:] in s.bones and s.cls[n] == 'cloth' and not round_her(s.V(n), {k: A(v) for k, v in s.J.items()})]

def ride(s):
    """How much of its arm's way each plate goes: all of it, or half where it lies between one on the shoulder and the next one down (lames slide over each other, the gap between them is shared out). -> {plate: share}"""
    out = {}; st = stiffs(s); touch = lambda a, b: s.sorted.tree(a).query(s.sorted.D[b])[0].min() < .014
    for sd in ('left', 'right'):
        up = [n for n in st if s.kind[n] == f'on:{sd}Shoulder']; arm = [n for n in st if s.kind[n] == f'on:{sd}UpperArm']; far = lambda n: float((A(s.V(n)).mean(0) - A(s.bones[sd + 'UpperArm'][0])) @ A(s.bones[sd + 'UpperArm'][1] - s.bones[sd + 'UpperArm'][0]))
        for n in arm: out[n] = .5 if any(touch(n, u) for u in up) and any(m != n and touch(n, m) and far(m) > far(n) for m in arm) else 1.
    return out

def cape(s):
    """Before the weights: a cape that comes out from under a shoulder plate gets two more rows of points at that plate's edge, and hangs clear of the plates that ride on the arm (behind)."""
    import bmesh
    go = ride(s); J = {k: A(v) for k, v in s.J.items()}; tris = lambda n: (s.V(n), s.tri(n))
    for sd in ('left', 'right'):
        S, E = (A(p) for p in s.bones[sd + 'UpperArm'][:2]); pl = [(*tris(n), w) for n, w in go.items() if s.kind[n].startswith('on:' + sd)]; up = [n for n in stiffs(s) if s.kind[n] == f'on:{sd}Shoulder']
        if not pl or not up: continue
        V, F, k = [], [], 0
        for n in up: a, b = tris(n); V.append(a); F.append(b + k); k += len(a)
        over = np.vstack(V), np.vstack(F); on = np.vstack([sort.dense(*tris(n), .004) for n, w in s.kind.items() if s.cls[n] == 'cloth' and w in ('cloth', 'suit', 'on:chest', 'on:upperChest') and round_her(s.V(n), J)] or [np.zeros((0, 3))]); O = sort.dense(*over, .004)
        for n in [n for n, w in s.kind.items() if w == 'cloth']:
            X = s.V(n)
            if np.ptp(X, 0).max() < .1 or X[:, 1].mean() < S[1] or round_her(X, J) or behind(X, s.tri(n), pl, S, E).max() < .003: continue
            hid = lambda Y: (sort.KD(O[O[:, 1] > S[1]][:, (0, 2)]).query(Y[:, (0, 2)])[0] < .0075) & (Y[:, 2] > over[0][:, 2].min())
            if not hid(X).any(): continue
            me = s.ob[n].data; bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); h = hid(X); ed = [e for e in bm.edges if h[e.verts[0].index] != h[e.verts[1].index] and abs(e.verts[0].co.z - e.verts[1].co.z) > .6 * e.calc_length()]
            if ed: bmesh.ops.subdivide_edges(bm, edges=ed, cuts=2, use_grid_fill=True)
            bm.to_mesh(me); bm.free(); me.update(); X = s.V(n); m = behind(X, s.tri(n), pl, S, E, over, on)
            for v, y in zip(me.vertices, m): v.co.y += float(y)
            me.update(); print(f'NOTE cape {n}: hangs up to {m.max() * 1000:.0f} mm further back, clear of ' + ', '.join(q for q in go if s.kind[q].startswith('on:' + sd)))

def solid(s):
    """After every piece has its weights: a plate between two rides half way."""
    for n, w in ride(s).items():
        if w < 1: b = s.kind[n][3:]; s.weights[n] = ([b.replace('UpperArm', 'Shoulder'), b], np.tile([1 - w, w], (len(s.V(n)), 1))); print(f'NOTE {n} goes half the way of the arm')

def sewn(s, own=.45, cap=.087):
    """A sleeve that is a `suit` on one arm, sewn into the armhole of a top point for point: that seam is one line, whatever the arm does."""
    La = float((s.bones['leftUpperArm'][1] - s.bones['leftUpperArm'][0]).length); r = .5 * La; tops = s.tops(); todo = []
    for n, k in s.kind.items():
        X = s.V(n)
        if k != 'suit' or not tops or X[:, 0].min() * X[:, 0].max() < 0 or X[:, 2].max() < s.J['elbow.L'].z: continue
        for t in tops:
            d, j = sort.KD(s.V(t)).query(X); pins = np.flatnonzero(d < .0012)
            if len(pins) >= 6: todo.append((n, t, pins, j[pins])); break
    for n, t, pins, _ in todo:                                               # the top's side of it rides the collarbone
        b = side(s, n) + 'Shoulder'; f = ease(1 - sort.KD(s.V(n)[pins]).query(s.V(t))[0] / (own * La)) * .87; names, W = s.weights[t]; names = list(names)
        if b not in names: names.append(b); W = np.hstack([W, np.zeros((len(W), 1))])
        W = W / (W.sum(1, keepdims=True) + 1e-12); trunk = A([0. if 'Arm' in x or 'Hand' in x else 1. for x in names]); g = np.maximum(f, 0)[:, None]; W = W * (1 - g); W[:, names.index(b)] += f; k = (W * (1 - trunk)).sum(1); W = W * trunk; W[:, names.index(b)] += k; s.weights[t] = (names, W)      # and no arm moves it
    for n, t, pins, j in todo:
        nt, Wt = s.weights[t]; names, W = s.weights[n]; names = list(names); new = [b for b in nt if b not in names]; W = np.hstack([W, np.zeros((len(W), len(new)))]); names += new; Wp = np.zeros((len(pins), len(names))); Wp[:, [names.index(b) for b in nt]] = Wt[j]; sd = side(s, n)
        arm = A([float(b.startswith(sd) and any(q in b for q in ('Arm', 'Hand') + ('Thumb', 'Index', 'Middle', 'Ring', 'Little'))) for b in names]); s.weights[n] = (names, sew(s.V(n), s.tri(n), W, pins, Wp, arm, r))
    if todo: print('NOTE sewn: ' + ', '.join(f'{n} to {t} at {len(p)} points' for n, t, p, _ in todo))
def side(s, n): return 'left' if s.V(n)[:, 0].mean() > 0 else 'right'

def elbow(s):
    """A tight sleeve that ends soon after the elbow (rolled up, three quarters long) has gone over to the forearm before its cuff: as long as one that reaches the wrist takes for it, its wide folds were still half the upper arm's and stood out behind the bent elbow as a spike."""
    for n, q in getattr(s, 'sleeve', {}).items():
        if n in s.sheets: continue
        sd = side(s, n); S, E, W_ = (A(p) for p in (s.bones[sd + 'UpperArm'][0], s.bones[sd + 'LowerArm'][0], s.bones[sd + 'LowerArm'][1])); La, Lb = np.linalg.norm(E - S), np.linalg.norm(W_ - E); a = (E - S) / La + (W_ - E) / Lb; a /= np.linalg.norm(a); u = (s.V(n) - E) @ a; end = float(np.percentile(u, 98))
        if not .1 * Lb < end < .6 * Lb: continue
        names, W = s.weights[n]; names = list(names); W = W / (W.sum(1, keepdims=True) + 1e-12); B = [sd + x for x in ('UpperArm', 'LowerArm', 'ElbowHelper', 'ForearmTwist')]; new = [b for b in B[:3] if b not in names]; W = np.hstack([W, np.zeros((len(W), len(new)))]); names += new; c = [names.index(b) for b in B if b in names]; tot = W[:, c].sum(1); W[:, c] = 0
        g = ease((u + .29 * La) / (.29 * La + .28 * end)); h = 2.4 * g * (1 - g)
        for b, x in zip(B, ((1 - g) * (1 - h), g * (1 - h), h)): W[:, names.index(b)] += tot * x
        s.weights[n] = (names, W); print(f'NOTE elbow of {n}: it ends {end * 1000:.0f} mm past it, the forearm has it from {end * 280:.0f} on')

def cuffed(s, before=.4):
    """A firm cuff round the forearm holds the end of the sleeve that runs into it: from the cuff's edge on they go as one, whatever the elbow does. A third of the sleeve's last ring still hung on the upper arm; bent, it slid out of the cuff and left a window of bare arm between them."""
    for n, k in s.kind.items():
        if k not in ('on:leftLowerArm', 'on:rightLowerArm') or s.cls[n] != 'cloth': continue
        e, w = (A(p) for p in s.bones[k[3:]][:2]); L = np.linalg.norm(w - e); at = lambda X: ((X - e) @ (w - e) / L ** 2, np.linalg.norm(X - e - ((X - e) @ (w - e) / L ** 2)[:, None] * (w - e), axis=1)); C = s.V(n); t, r = at(C); an = sort.round_axis(C, e, w)[2]; lo = float(np.percentile(t, 3)); rc = float(np.percentile(r, 90))
        if len(np.unique(np.floor(an / (math.pi / 4)))) < 8 or np.ptp(t) < .15: continue      # a patch or a tab on it
        for m, q in s.kind.items():
            if m == n or q not in ('suit', 'sleeve', 'cloth') or m in s.sheets or m in getattr(s, 'cuffs', {}): continue
            X = s.V(m); t, r = at(X); on = (r < 1.45 * rc) & (t < 1.5) & (X[:, 0] * e[0] > 0); inn = on & (t > lo)
            if inn.sum() < 6 or (r[inn] < rc * 1.05).mean() < .5: continue
            f = np.where(on, ease((t - lo) / before + 1), 0); names, W = s.weights[m]; names = list(names); W = W / (W.sum(1, keepdims=True) + 1e-12); b = k[3:]
            if b not in names: names.append(b); W = np.hstack([W, np.zeros((len(W), 1))])
            W = W * (1 - f)[:, None]; W[:, names.index(b)] += f; s.weights[m] = (names, W); print(f'NOTE {m} runs into {n}: its end goes with it, {int(inn.sum())} points')

def ends(s, near=.008, fade=.08):
    """Last, when every piece has its weights: a strap that lies on a vest and is sewn to a bag goes with the vest where it lies on it and with the bag at its ends. Not the tails of a sash that lie on a skirt: held by their knot above, their middle sank into the hip that was pushed out."""
    st = [n for n in s.kind if s.word(n) == 'on' and s.cls[n] == 'cloth']
    for n, k in s.kind.items():
        if not k.startswith('over:') or s.cls.get(k[5:]) == 'skirt' or np.ptp(s.V(n), 0).max() < .15 or round_her(s.V(n), {k: A(v) for k, v in s.J.items()}): continue
        X = s.V(n); at = [(m, d) for m in st if (d := s.sorted.tree(m).query(X)[0]).min() < near and k[5:] != m and s.end_of(m) != s.end_of(n) and np.ptp(s.V(m), 0).max() > .06]
        for m, d in at:
            f = ease(1.15 - sort.KD(X[d < near]).query(X)[0] / fade)[:, None]; nm, Wm = s.weights[m]; names, W = s.weights[n]; names = list(names); new = [b for b in nm if b not in names]; W = np.hstack([W / (W.sum(1, keepdims=True) + 1e-12), np.zeros((len(W), len(new)))]) * (1 - f); names += new; w = Wm.mean(0); w = w / w.sum()
            for b, x in zip(nm, w): W[:, names.index(b)] += x * f[:, 0]
            s.weights[n] = (names, W); print(f'NOTE {n} hangs on {m}')

def tucked(s, deep=.005, edge=.02):
    """The rig's own copy: the top of a skirt or trousers under a blouse that hangs over it steps in a little where nobody sees it. A blouse has folds and few points; bent at the hip, the waistband stood out through one of them as a dark slit."""
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    tops = [n for n, k in s.kind.items() if k == 'cloth' and s.on_trunk(s.V(n))]; low = {n for n, k in s.kind.items() if k in ('tight', 'suit') and not s.sheets.get(n) and s.V(n)[:, 0].min() * s.V(n)[:, 0].max() < 0 and s.V(n)[:, 2].min() < s.J['hip.L'].z}
    if not tops or not low: return
    T = [BVHTree.FromPolygons([tuple(v) for v in s.V(n)], [tuple(p.vertices) for p in s.ob[n].data.polygons]) for n in tops]
    for n in low:
        X = s.V(n); me = s.ob[n].data; z = X[:, 2]; c = np.zeros((len(X), 3)); c[:, 0] = X[:, 0] * .25; c[:, 1] = s.bones['hips'][0].y; c[:, 2] = z; o = X - c; o /= np.linalg.norm(o, axis=1)[:, None] + 1e-9
        hid = A([any(t.ray_cast(Vector(x), Vector(u), .04)[0] is not None for t in T) for x, u in zip(X, o)])
        if hid.sum() < 8: continue
        d = sort.KD(X[~hid]).query(X)[0] if (~hid).any() else np.full(len(X), 1.); f = ease(d / edge) * hid
        for v, y in zip(me.vertices, X - o * (deep * f)[:, None]): v.co = y
        me.update()

def wide(s):
    """The parts of a solid thing on her trunk that reaches to both sides of her (a big bow behind, not a breastplate): an arm goes round it. By itself each half of it was a ribbon at her side, and a forearm went through it."""
    out = []; left = [n for n in s.kind if s.word(n) == 'on' and s.cls[n] == 'cloth']
    while left:
        g = [left.pop(0)]
        for a in g: more = [b for b in left if s.kind[b] == s.kind[a] and s.sorted.tree(a).query(s.sorted.D[b])[0].min() < .006]; g += more; left = [b for b in left if b not in more]
        X = np.vstack([s.V(n) for n in g])
        if X[:, 0].min() < -.06 and X[:, 0].max() > .06 and s.J['hip.L'].z < X[:, 2].mean() < s.J['shoulder.L'].z and X[:, 1].mean() > s.bones['hips'][0].y: out += g
    return out
