"""What each part of an outfit is, from its shape and place, so that rig.py can carry it. Plain numpy, no Blender: `sort(parts, info, said)` can be tried on any mesh.
  parts {name: (points, triangles, material)}, info build.json, said RIG['classes'] ({part: word}, always believed).
The words (RIG.md tells the maker): skin head hair shoe band skirt sleeve cloth, and
  suit      trousers, shorts, leggings, overalls, a shirt with its arms in one piece: tubes round limbs, each point goes with the limb it is on
  tight     a skirt or a dress that clings: one wall round both legs, and it goes with the thighs under it
  tail      a tail, a long ear, the ends of a big bow or a scarf: a chain of its own from where it is rooted (tail:BONE says the bone)
  span      a hose, a strap: held at both ends, the middle gives
  on:BONE   stiff, on that bone (a cuff, a choker, a helmet) · on:PART stiff, with the spot of that part it sits on (a buckle, a pouch, a nail; `on` alone finds the part)
  over:PART lies on that part and bends with it, point by point (a trim, a patch, a ribbon)
A name helps only where the shape leaves two readings; where it says something else than the shape, sort() says so."""
import math
import numpy as np
try: from mq import deps                                               # SciPy, where Blender has none
except ImportError: pass
from scipy.spatial import cKDTree
def KD(X): return cKDTree(X, balanced_tree=False)                        # the balanced kind runs into the ground (segmentation fault) on some flat boxes with SciPy for Python 3.14
SMALL = .1
KINDS = ('skin', 'head', 'hair', 'shoe', 'band', 'skirt', 'sleeve', 'cloth', 'suit', 'tight', 'tail', 'span', 'on', 'over')
LIMBS = (('UpperArm', 'shoulder', 'elbow'), ('LowerArm', 'elbow', 'wrist'), ('UpperLeg', 'hip', 'knee'), ('LowerLeg', 'knee', 'ankle'))
HEADMATS = {'face', 'eye', 'mouth', 'eyecell', 'mouthcell'}

def dense(V, F, step=.012):
    """Points spread over the surface: a coarse mesh is as near as a fine one."""
    if not len(F): return V
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; n = np.ceil(np.max([np.linalg.norm(a - b, axis=1), np.linalg.norm(b - c, axis=1), np.linalg.norm(a - c, axis=1)], 0) / step).astype(int).clip(1, 40); out = [V]
    for k in np.unique(n[n > 1]):
        i, j = np.array([(i, j) for i in range(k + 1) for j in range(k + 1 - i)]).T / k; m = n == k; out.append((a[m][:, None] * (1 - i - j)[None, :, None] + b[m][:, None] * i[None, :, None] + c[m][:, None] * j[None, :, None]).reshape(-1, 3))
    out = np.vstack(out); return out[np.unique(np.round(out / 1e-5).astype(np.int64), axis=0, return_index=True)[1]]

def round_axis(X, p, q):
    """Seen along the line p..q: how far along each point lies (0..1), how far off, and at what angle."""
    d = q - p; L = np.linalg.norm(d); d = d / L; t = (X - p) @ d; u = np.cross(d, (0, 1, 0) if abs(d[1]) < .8 else (1, 0, 0)); u /= np.linalg.norm(u); w = np.cross(d, u); r = X - p - t[:, None] * d
    return t / L, np.linalg.norm(r, axis=1), np.arctan2(r @ w, r @ u)
def sectors(a, n=12): return len(set(((a + math.pi) / (2 * math.pi) * n).astype(int) % n))

class Sort:
    def __init__(s, parts, info, said=None):
        s.P = {n: (np.asarray(p[0], float), *p[1:]) for n, p in parts.items()}; s.said = dict(said or {}); s.J = {k: np.array(v['at']) for k, v in info['joints'].items()}; s.R = {k: v['r'] for k, v in info['joints'].items()}; s.kind = {}; s.why = {}; s.notes = []; s.strung = {}; s.group = {}
        s.D = {n: dense(p[0], p[1]) for n, p in s.P.items()}; s.lo = {n: p[0].min(0) for n, p in s.P.items()}; s.hi = {n: p[0].max(0) for n, p in s.P.items()}; s.size = {n: float((s.hi[n] - s.lo[n]).max()) for n in s.P}
        s.chin = (info.get('face') or {}).get('chin', s.J['neck'][2]); s.trees = {}; B = s.D['body']; J = s.J
        s.hx = (J['hip.L'][0] - J['hip.R'][0]) / 2; s.mx = (J['hip.L'][0] + J['hip.R'][0]) / 2; s.hz = (J['hip.L'][2] + J['hip.R'][2]) / 2; s.kz = (J['knee.L'][2] + J['knee.R'][2]) / 2; s.sz = min(J['shoulder.L'][2], J['shoulder.R'][2]); s.nz = J['neck'][2]
        mid = B[(np.abs(B[:, 0] - s.mx) < .01) & (B[:, 2] < s.sz)]; s.crotch = float(mid[:, 2].min()) if len(mid) else s.hz - s.R['hip.L']
    def tree(s, n):
        if n not in s.trees: s.trees[n] = KD(s.D[n])
        return s.trees[n]
    def put(s, n, k, why): s.kind[n] = k; s.why[n] = why
    def sd(s, n): return 'left' if s.P[n][0][:, 0].mean() > s.mx else 'right'

    # -------------------------------------------------- shapes
    def ring(s, n):
        """A stiff ring round one bone, no longer than it is wide: a cuff, a choker, a garter, a helmet's collar. -> the bone"""
        X = s.D[n]; V = s.P[n][0]; best = None; J = s.J
        def look(b, p, q, lo, hi, wide, r0, tall=1.8):
            nonlocal best
            t, r, a = round_axis(X, p, q); L = np.linalg.norm(q - p); m = float(np.median(t)); rm = float(np.median(r)); h = float(np.ptp(np.percentile(t, (3, 97)))) * L
            if lo <= m <= hi and r0 * .6 < rm < wide and h < tall * rm and np.percentile(r, 3) > .45 * rm and sectors(a) >= 11 and (best is None or rm < best[0]): best = (rm, b)
        for sx, sd in (('.L', 'left'), ('.R', 'right')):
            if np.sign(s.lo[n][0] - s.mx) != np.sign(s.hi[n][0] - s.mx): break
            if (sd == 'left') != (V[:, 0].mean() > s.mx): continue
            for b, a, c in LIMBS: look(sd + b, J[a + sx], J[c + sx], .06, 1.3 if b.startswith('Lower') else .88, s.R[a + sx] * 3.2, s.R[c + sx])
        c = J['neck']; look('neck', c - (0, 0, .05), c + (0, 0, .05), .25, 1.15, s.R['neck'] * 2.2, s.R['neck'], 1.); up = best is None and s.sz - .02 < X[:, 2].mean() < s.nz + .03
        if up: m = X.mean(0); look('upperChest', m - (0, 0, .05), m + (0, 0, .05), .3, .7, s.R['neck'] * 5, s.R['neck'], .75)
        return best and best[1]

    def legs(s, n):
        """'skirt': one wall round both legs · 'tight': the same, lying on the outside of both thighs · 'suit': a tube round each · None: it does not reach below the hips. Looked at level by level under the crotch, where trousers have nothing between the legs and a skirt goes across, in front or behind (a slit opens one of them)."""
        X = s.D[n]; lo, hi = s.lo[n], s.hi[n]; th = s.hz - s.kz
        if lo[0] > s.mx - s.hx * .8 or hi[0] < s.mx + s.hx * .8 or lo[2] > s.hz - .12 * th: return None
        low = X[X[:, 2] < min(s.hz - .12 * th, lo[2] + .5 * (s.hz - lo[2]))]; c = np.array((s.mx, s.J['hip.L'][1])); a = np.arctan2(low[:, 0] - c[0], -(low[:, 1] - c[1])); d = s.near(low, ('body',)); close = float(np.mean(d < .3 * s.R['knee.L'] + .002))
        across = []; Z = np.linspace(lo[2] + .1 * (s.hz - lo[2]), lo[2] + .6 * (s.hz - lo[2]), 5)
        for z in Z:                                                     # what stands between her legs at this level: near the middle, as far out as the cloth goes, in front and behind
            S = X[np.abs(X[:, 2] - z) < .009]
            if len(S) < 6: continue
            m = np.abs(S[:, 0] - s.mx) < .3 * s.hx; y0 = float(S[:, 1].min() + S[:, 1].max()) / 2; out = np.abs(S[:, 1] - y0) > .78 * np.ptp(S[:, 1]) / 2; across.append((bool((m & out & (S[:, 1] < y0)).any()), bool((m & out & (S[:, 1] > y0)).any()), z < s.crotch - .004))
        under = [x for x in across if x[2]]; wall = np.mean([x[0] or x[1] for x in under]) if under else None
        if wall is not None and wall < .5: return 'suit'
        out = np.abs(low[:, 0] - s.mx) > s.hx
        if (wall is not None or close <= .8) and out.sum() > 10 and np.mean(d[out] < .3 * s.R['knee.L'] + .002) > .7 and sectors(a) >= 10: return 'tight'      # (a loose one has under half of its sides that near; one too short to be looked at under the crotch bridges the middle, which shorts do not)
        if close > .8: return 'suit'                                  # as tight as her skin: it goes where the skin goes
        if sectors(a) >= 10 and np.ptp(low[:, 0]) > s.hx * 2.2: return 'skirt'
        return None

    def armed(s, n):
        """Cloth of the trunk with a tube round an upper arm in one piece with it."""
        X = s.D[n]; k = 0
        if not (s.lo[n][0] < s.mx - .02 and s.hi[n][0] > s.mx + .02 and s.hi[n][2] > s.sz - .08): return False
        for sx in ('.L', '.R'): t, r, a = round_axis(X, s.J['shoulder' + sx], s.J['elbow' + sx]); m = (t > .45) & (t < .75) & (r < 3 * s.R['elbow' + sx]); k += m.sum() > 10 and sectors(a[m]) >= 10
        return k > 0

    def near(s, X, names):
        d = np.full(len(X), 9.)
        for n in names: d = np.minimum(d, s.tree(n).query(X)[0])
        return d

    def reach(s, n, rest):
        """A part as a string: its far end's way over its own surface from the point nearest to anything else. -> (length, thickness, how far off everything at the root, halfway, at the far end, the root)"""
        from scipy import sparse
        from scipy.sparse.csgraph import dijkstra
        V, F, _ = s.P[n]
        if len(F) < 8: return None
        E = np.vstack([F[:, (0, 1)], F[:, (1, 2)], F[:, (0, 2)]]); L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) + 1e-9; N = len(V); w = KD(V).query_pairs(max(.004, float(np.median(L)) * .3), output_type='ndarray'); E = np.vstack([E, w]) if len(w) else E; L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) + 1e-9
        E, i = np.unique(np.sort(E, 1), axis=0, return_index=True); G = sparse.coo_matrix((L[i], (E[:, 0], E[:, 1])), shape=(N, N)).tocsr(); d = s.near(V, rest); g = lambda i_: np.where(np.isfinite(x := dijkstra(G, directed=False, indices=i_)), x, 0)
        a = int(g(int(d.argmin())).argmax()); b = int(g(a).argmax()); D = g(a); ln = float(D[b]); u = D / max(ln, 1e-9)                     # its two ends
        if ln < 1e-6: return None
        C = np.array([V[np.abs(u - k) < .12].mean(0) if (np.abs(u - k) < .12).any() else V.mean(0) for k in np.linspace(0, 1, 9)]); thick = float(np.median(np.linalg.norm(V[:, None] - C[None], axis=2).min(1))); e = [float(np.percentile(d[m], 20)) if (m := (u > k - .12) & (u < k + .12)).any() else 9. for k in (0, .5, 1)]
        if e[0] > e[2]: e = e[::-1]; a = b; u = 1 - u
        return dict(length=ln, thick=thick, off=e, root=a, u=u)

    # -------------------------------------------------- the sorting
    def run(s):
        """The classes, part by part, by the first rule that fits; then what sits on what."""
        P, J = s.P, s.J; mirrored = lambda n: n[:-2] + '.L' in P and n.endswith('.R') and np.allclose(s.lo[n] * (0, 1, 1), s.lo[n[:-2] + '.L'] * (0, 1, 1), atol=.03) and np.allclose(s.hi[n] * (0, 1, 1), s.hi[n[:-2] + '.L'] * (0, 1, 1), atol=.03)
        for n, k in s.said.items():
            if n in P: s.check_word(n, k)
        todo = [n for n in P if n not in s.kind]
        for n in todo:
            m = P[n][2]
            if n == 'body' or m == 'body' and n.startswith('hand'): s.put(n, 'skin', 'her skin')
            elif m in HEADMATS or n in ('ear.L', 'ear.R') and s.size[n] < SMALL and m == 'body': s.put(n, 'head', 'her face')
        nz = s.nz
        for n in [n for n in todo if n not in s.kind]:
            lo, hi, m = s.lo[n], s.hi[n], P[n][2]; r = s.ring(n) if n != 'hair_cap' and m != 'hair' else None
            if r and not (r == 'neck' and lo[2] > nz + .03) and not s.shoe(n): s.put(n, 'on:' + r, 'a ring round one bone')
            elif lo[2] > nz - .01 and not (m == 'hair' and lo[2] < nz - .02): s.put(n, 'head', 'above the neck')
            elif m == 'hair' and n.startswith('hair'): s.put(n, 'hair' if lo[2] < nz - .02 else 'head', 'hair that hangs below the neck' if lo[2] < nz - .02 else 'hair on the skull')
        loose = [n for n in todo if n not in s.kind]
        for n in list(loose):
            if s.shoe(n): s.put(n, 'shoe', 'no higher than the ankle')
            elif (k := s.legs(n)): s.put(n, k, 'one wall round both legs' if k == 'skirt' else 'one wall round both legs, and it clings' if k == 'tight' else 'a tube round each leg, or as tight as skin')
            elif s.armed(n) and 'sleeve' not in n: s.put(n, 'suit', 'round the trunk and an arm in one piece')
            elif s.is_sleeve(n): s.put(n, 'sleeve', 'cloth on one arm')
            elif s.is_band(n): s.put(n, 'band', 'a low ring round the waist')
        s.robes(); s.strings([n for n in todo if n not in s.kind or s.kind[n] == 'head' and n.startswith('ear') or s.kind[n] == 'hair' and not n.startswith('hair')]); s.pieces([n for n in todo if n not in s.kind])
        for n in [n for n in todo if s.kind[n].endswith(('UpperArm', 'UpperLeg')) and s.kind[n].startswith('on:')]:      # a tie round a sleeve holds the sleeve, not the arm
            h = min(((float(np.median(s.tree(m).query(s.D[n])[0])), m) for m in s.rivals(n) if s.kind[m] in ('sleeve', 'suit', 'cloth')), default=(9, ''))
            if h[0] < .008: s.put(n, 'over:' + h[1], 'a ring round ' + h[1])
        for n in [n for n in todo if s.kind[n] == 'head' and s.P[n][2] not in HEADMATS]:      # an ear's lining, its fur, its ring
            h = s.host(n)
            if h and s.kind[h].startswith('tail'): s.put(n, 'over:' + h, 'goes with that ear')
        for n in todo:                                                    # what the maker's name says, where the shape says something else
            k = s.kind[n].split(':')[0]
            for w, ok in (('skirt', ('skirt', 'over')), ('tail', ('tail', 'over', 'on', 'hair')), ('sleeve', ('sleeve', 'on', 'over', 'suit')), ('nail', ('on',)), ('shoe', ('shoe',)), ('belt', ('band', 'on', 'over'))):
                if n.split('.')[0].split('_')[0] == w and k not in ok and '_' not in n: s.notes.append(f"{n}: named like a {w}, but its shape says {s.kind[n]} ({s.why[n]}). If the name is right: RIG = dict(classes={{'{n}': '{w if w in KINDS else 'on'}'}})")
        for n in todo:                                                    # a pair is one thing
            l = n[:-2] + '.L'
            if mirrored(n) and l in s.kind and n not in s.said and s.kind[l].split(':')[0] != s.kind[n].split(':')[0]:
                k = s.kind[l].split(':'); b = ':'.join(k[1:]); b = 'right' + b[4:] if b.startswith('left') else b[:-2] + '.R' if b.endswith('.L') else b; s.put(n, k[0] + (':' + b if b else ''), 'as its other side')
        return s

    def check_word(s, n, k):
        w, _, x = str(k).partition(':'); s.put(n, k, 'said in RIG')
        if w not in KINDS: s.notes.append(f"RIG classes: {n}: '{k}'? the words are {' '.join(KINDS)} (on:BONE, on:PART, over:PART, tail:BONE)"); s.kind.pop(n)
        elif w in ('on', 'over') and not x: s.kind[n] = f"{w}:{s.host(n) or 'hips'}"

    def shoe(s, n):
        if s.size[n] < .06 and s.lo['body'][2] < .02 and s.P[n][2] == s.P['body'][2] and np.percentile(s.tree('body').query(s.D[n])[0], 5) < .003: return False      # a toe of a bare foot
        return s.hi[n][2] < s.J['ankle.L'][2] * 1.25 + .01 and np.sign(s.lo[n][0] - s.mx) == np.sign(s.hi[n][0] - s.mx) and s.lo[n][2] < s.J['ankle.L'][2]
    def is_sleeve(s, n):
        lo, hi = s.lo[n], s.hi[n]; e = s.J['elbow.L']
        if 'sleeve' in n and s.size[n] >= SMALL: return True
        return min(abs(lo[0]), abs(hi[0])) > .02 and np.sign(lo[0]) == np.sign(hi[0]) and lo[2] < e[2] < hi[2] and abs(np.clip(e[0], abs(lo[0]), abs(hi[0])) - e[0]) < .01 and s.lined(n)
    def lined(s, n):
        """It goes round the arm, at least where the upper arm is."""
        sx = '.L' if s.sd(n) == 'left' else '.R'; t, r, a = round_axis(s.D[n], s.J['shoulder' + sx], s.J['elbow' + sx]); m = (t > .3) & (t < 1.2); return m.sum() > 10 and sectors(a[m]) >= 9
    def is_band(s, n):
        """A closed, low ring round the trunk between hips and chest."""
        V = s.D[n]; lo, hi = s.lo[n], s.hi[n]; z = (lo[2] + hi[2]) / 2
        if not s.hz < z < s.hz + .62 * (s.sz - s.hz) or hi[2] - lo[2] > .12: return False
        return sectors(np.arctan2(V[:, 0] - s.mx, -(V[:, 1] - V[:, 1].mean())), 8) >= 7 and lo[0] < s.mx - s.hx and hi[0] > s.mx + s.hx

    def robes(s):
        sk = [n for n, k in s.kind.items() if k == 'skirt']
        for n in sk:                                                      # a robe that reaches the shoulders, worn under another skirt, is the layer beneath it
            if len(sk) > 1 and s.hi[n][2] > s.sz - .08 and any(m != n and s.hi[m][2] < s.sz - .08 for m in sk): s.put(n, 'cloth', 'a robe under a skirt')

    def strings(s, names):
        """Tails, and what is held at both ends."""
        solid = [n for n in s.P if s.kind.get(n, 'cloth').split(':')[0] in ('skin', 'suit', 'skirt', 'band', 'cloth', 'sleeve') and not n.startswith('hand')]; ear = lambda n: n.startswith('ear')
        for n in sorted(names, key=lambda n: -s.size[n]):
            if s.size[n] < .12 or min(s.near(s.D[n], ('body',)).max(), 1) < .035: continue
            up = s.kind.get(n) == 'head'; rest = [m for m in (s.P if up else solid) if m != n and s.size[m] > .6 * s.size[n] and not (up and ear(m)) and s.kind.get(m, '').split(':')[0] != 'tail' and (s.kind.get(m) or m not in names or s.size[m] > 1.3 * s.size[n])]; q = s.reach(n, rest) if rest else None
            if not q or q['length'] < (3.2 if not up else 1.4) * 2 * q['thick']: continue
            a, h, z = q['off']
            if up:
                if z > .05 and s.P[n][0][q['u'] > .9, 2].mean() < s.P[n][0][q['u'] < .1, 2].mean() - .08: s.put(n, 'tail:head', 'a long ear that hangs'); s.strung[n] = q
            elif a < .03 and z > .06 and z > h * .8: s.put(n, 'tail', 'long, rooted at one end and free at the other'); s.strung[n] = q
            else:
                q = s.reach(n, [m for m in s.P if m != n and s.size[m] > .2 * s.size[n] and not m.startswith('hand') and s.kind.get(m, '').split(':')[0] not in ('head', 'hair', 'tail')]); a, h, z = q['off']
                if max(a, z) < .015 and h > .015 and h > 1.5 * max(a, z): s.put(n, 'span', 'both ends held, the middle free')

    def rivals(s, n): return [m for m in s.P if m != n and s.size[m] > 1.15 * s.size[n] and s.kind.get(m) != 'span']
    def host(s, n, group=()):
        """The bigger part it sits on: the one it touches with most of itself."""
        X = np.vstack([s.D[m] for m in group or (n,)]); best = None
        lies = [m for m in s.rivals(n) if s.kind.get(m, '').startswith('on:') and m not in group and np.percentile(s.tree(m).query(s.D[max(group or (n,), key=lambda g: s.size[g])])[0], 25) < .006]
        if lies: return lies[0]                                             # a card on a board
        for m in [m for m, k in s.kind.items() if (k == 'band' or k.startswith('on:') and s.why[m].startswith('a ring')) and m not in (group or (n,))]:      # what touches a belt, a sash or a collar hangs from it
            if s.tree(m).query(X)[0].min() < .006 and X[:, 2].max() > s.lo[m][2] - .01 and s.lo[m][2] - X[:, 2].min() < .13: return m
        for m in s.rivals(max(group, key=lambda g: s.size[g]) if group else n):
            if m in group: continue
            if np.any(s.lo[m] - .04 > X.max(0)) or np.any(s.hi[m] + .04 < X.min(0)): continue
            d = s.tree(m).query(X)[0]; v = float(np.percentile(d, 2)) + .35 * float(np.percentile(d, 25)) + .004 * (m == 'body');      # hanging from a choker it only lies on her skin
            best = min(best or (9, ''), (v, m))
        return best and best[1]

    def pieces(s, names):
        """What sits on something else. Small things that touch each other are one piece; a thin thing lying on a garment bends with it; a board, a bag or a clasp keeps its shape."""
        flat = {}; big = [n for n in names if s.size[n] >= SMALL]
        for n in names:
            h = s.host(n); su = next((m for m in s.rivals(n) if s.kind.get(m) == 'suit' and s.size[n] >= .05 and np.percentile(s.tree(m).query(s.D[n])[0], 90) < .014), None)
            if su: flat[n] = su; continue                                # braces, a strap down a trouser leg: the cloth under it bends, and it with it, whatever it is buttoned to
            if not h or s.kind.get(h) == 'band' and s.size[n] >= .05: continue
            d = s.tree(h).query(s.D[n])[0]; k = s.kind.get(h, 'cloth').split(':')[0]
            if s.size[n] >= .05 and k in ('suit', 'skirt', 'tail', 'cloth', 'over', 'sleeve') and (np.percentile(d, 90) < .014 or k == 'tail' and np.median(d) < .03): flat[n] = h
        for n in big:
            V = s.P[n][0]; e = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(s.D[n].T)), 0))[::-1]; h = flat.get(n)
            if h: s.put(n, 'over:' + h, 'lies on it'); continue
            wraps = any(sectors(round_axis(s.D[n], p, q)[2]) >= 9 for p, q in [(s.J['neck'], np.array((s.mx, s.J['hip.L'][1], s.hz)))] + [(s.J[a + x], s.J[c + x]) for _, a, c in LIMBS for x in ('.L', '.R')])
            if s.size[n] < .2 and e[1] > .4 * e[0] and not wraps and (h := s.host(n)): s.put(n, 'on:' + h, 'a stiff piece as wide as it is long')
            else: s.put(n, 'cloth', 'worn close to her')
        area = {n: float(np.linalg.norm(np.cross(s.P[n][0][s.P[n][1][:, 1]] - s.P[n][0][s.P[n][1][:, 0]], s.P[n][0][s.P[n][1][:, 2]] - s.P[n][0][s.P[n][1][:, 0]]), axis=1).sum()) for n in s.P if len(s.P[n][1])}
        for n in sorted([n for n in big if s.kind[n] == 'cloth' and n in area], key=area.get):      # the fur along a jacket's edge is as long as the jacket, and still its trim
            h = min(((float(np.percentile(s.tree(m).query(s.D[n])[0], 85)), m) for m in big if m != n and s.kind[m] == 'cloth' and area.get(m, 0) > 1.15 * area[n]), default=(9, ''))
            if h[0] < .017: s.put(n, 'over:' + h[1], 'sewn along it')
        for n in [n for n in names if n not in s.kind and s.size[n] >= .04]:      # a short sock on a short leg
            if any(np.median(r[m := (t > -.1) & (t < 1.1)]) < 2.2 * s.R[a + x] and sectors(f[m]) >= 11 for _, a, c in LIMBS for x in ('.L', '.R') for t, r, f in [round_axis(s.D[n], s.J[a + x], s.J[c + x])] if ((t > -.1) & (t < 1.1)).mean() > .5): s.put(n, 'cloth', 'round a limb, close to it')
        tiny = [n for n in names if n not in s.kind]; lone = [n for n in tiny if n in flat and s.size[n] >= .05 and (s.kind.get(flat[n]) == 'suit' or s.size[n] > 3 * np.sort(s.hi[n] - s.lo[n])[0])]
        for n in lone: s.put(n, 'over:' + flat[n], 'lies on it')
        tiny = [n for n in tiny if n not in lone]; grp = {n: [n] for n in tiny}; pairs = []
        for i, a in enumerate(tiny):
            for b in tiny[i + 1:]:
                if np.all(s.lo[a] - .004 < s.hi[b]) and np.all(s.hi[a] + .004 > s.lo[b]) and (d := s.tree(a).query(s.D[b])[0].min()) < .004: pairs.append((d, a, b))
        for _, a, b in sorted(pairs):
            if grp[a] is grp[b]: continue
            g = grp[a] + grp[b]
            if max(np.max([s.hi[n] for n in g], 0) - np.min([s.lo[n] for n in g], 0)) < .12:
                for n in g: grp[n] = g
        s.group = grp
        for n in tiny:
            h = s.host(n, grp[n]); k = s.kind.get(h or '', '')
            if k == 'tail' or k.startswith('over:') and s.kind.get(k[5:]) == 'tail' or k.startswith('on:tail') : s.put(n, 'over:' + (h if k == 'tail' else k.split(':')[1]), 'a lock of it'); continue
            s.put(n, 'on:' + (h or 'hips'), 'a small piece' + (f' with {", ".join(m for m in grp[n] if m != n)}' if len(grp[n]) > 1 else ''))

def sort(parts, info, said=None): return Sort(parts, info, said).run()
