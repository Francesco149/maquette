"""Head, back and face of a film of her (mq/film.py), read by comparison with herself: mq/still.py rendered her first frame again with her head nodded, tipped and turned by a little, her back bent, her eyes shut, her mouth open.
What moves by how much in those pictures turns the film's pixels into degrees; the eyes, the mouth and how she shuts her lids are found where those pictures differ. No model, no training: it holds for whoever was rendered."""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import label, gaussian_filter1d, binary_dilation, map_coordinates

def outline(a, R):
    out = np.abs(a.astype(int) - np.median(a[:12].reshape(-1, 3), 0)).max(-1) > 45; y = int(np.argmax(out.sum(1) > 6)); hx = np.nonzero(out[y:y + int(R)])[1]; return (hx.mean() if len(hx) else np.nan), float(y)

def lut(has, hasnot, near=22):
    """Which colours belong to something: those of `has` that the picture without it does not show. A table over all colours, 8 steps a cell."""
    from scipy.spatial import cKDTree
    q = lambda a: np.unique(np.asarray(a).reshape(-1, 3) >> 3, axis=0, return_counts=True); p, c = q(has); n, d = q(hasnot); n = n[d >= max(3, 2e-4 * d.sum())]; far = cKDTree(n).query(p)[0] * 8 if len(n) else np.full(len(p), 99.); p = p[(far > 20) & (c >= max(2, .003 * c.sum()))]
    if not len(p): return None
    g = np.stack(np.meshgrid(*[np.arange(32)] * 3, indexing='ij'), -1).reshape(-1, 3); a = cKDTree(p).query(g)[0] * 8; b = cKDTree(n).query(g)[0] * 8 if len(n) else np.full(len(g), 999.); return ((a <= near) & (a < b)).reshape(32, 32, 32)

class Face:
    def __init__(s, J, D):
        s.J, s.R = J, J['headr']; s.P = {n: np.asarray(Image.open(f'{D}/probe_{n}.png').convert('RGB')) for n, _ in J.get('probes', []) if os.path.exists(f'{D}/probe_{n}.png')}; s.S = np.asarray(Image.open(f'{D}/start.png').convert('RGB')); s.ok = 'blink' in s.P and 'look_0' in s.P
        c_ = s.S[int(J['head'][1] + s.R * .62) - 3:int(J['head'][1] + s.R * .62) + 4, int(J['head'][0]) - 4:int(J['head'][0]) + 5].reshape(-1, 3); s.skin = np.median(c_, 0)      # her cheek
        if not s.ok: return
        d = np.abs(s.S.astype(int) - s.P['blink']).max(-1) > 40; hx, hy = outline(s.S, s.R); d[int(hy + 2.1 * s.R):] = False; L, n = label(binary_dilation(d, iterations=2)); z = np.bincount((L * d).ravel(), minlength=n + 1); z[0] = 0; e = sorted(np.argsort(-z)[:2], key=lambda k: np.nonzero(L == k)[1].mean()); m = np.isin(L, e) & d
        y0, y1, x0, x1 = int(hy), int(hy + 2.3 * s.R), int(hx - 1.15 * s.R), int(hx + 1.15 * s.R); s.iris = lut(s.S[m], s.P['blink'][y0:y1, max(0, x0):x1]); s.ok = s.iris is not None
        if not s.ok: return
        s.box = [(np.nonzero(L == k_)[1].min(), np.nonzero(L == k_)[1].max(), np.nonzero(L == k_)[0].min(), np.nonzero(L == k_)[0].max()) for k_ in e]; s.half = int(max(b[1] - b[0] for b in s.box) / 2 + 3)
        s.n0 = None; s.f0 = s.feat(s.S); s.n0 = s.f0[5]; hx0, hy0, e0 = s.eyes(s.S); e0 = sorted(e0[:2], key=lambda q: q[1])
        if len(e0) == 2: s.gap = e0[1][1] - e0[0][1]; s.pair0 = [(x - hx0, y - hy0, 0., 0.) for _, x, y in e0]
        s.mouth = None
        if 'aa' in s.P:
            b = np.abs(s.P['aa'].astype(int) - s.P['blink']).max(-1) > 45; b[:int(s.f0[1] + s.half * .9)] = False; b[int(hy + 2.3 * s.R):] = False; b[:, :int(s.f0[0] - s.R * .5)] = False; b[:, int(s.f0[0] + s.R * .5):] = False; y, x = np.nonzero(b)
            if len(x) > 8: s.mouth = (np.median(x) - s.f0[0], np.median(y) - s.f0[1])
        s.shutm = s.lips(s.S, s.f0); s.aa = max(8., s.lips(s.P['aa'], s.f0) - s.shutm) if s.mouth is not None else 8.; g = [s.feat(s.P[q]) if q in s.P else s.f0 for q in ('look_0', 'look_1', 'look_2', 'back_0', 'back_1', 'back_2')]; v = dict(J['probes']); s.Jac = np.array([(a[:5] - s.f0[:5]) / v.get(q, 1.) for a, q in zip(g, ('look_0', 'look_1', 'look_2', 'back_0', 'back_1', 'back_2'))]).T
        c3 = np.array(J['chest']) - np.array(J['center']); cx, cy = J['size'][0] / 2 + c3 @ np.array(J['right']) * J['px'], J['size'][1] / 2 - c3 @ np.array(J['up']) * J['px'] - .12 * s.R; w, h = int(.34 * s.R), int(.26 * s.R); s.at0 = (int(cx - w) // 2, int(cy - h) // 2); s.tile = s.S[::2, ::2].astype(float).mean(-1)[s.at0[1]:s.at0[1] + h, s.at0[0]:s.at0[0] + w]
        s.Jac = np.r_[s.Jac, np.array([s.chest(s.P[q])[0] / v.get(q, 1.) if q in s.P else (0., 0.) for q in ('look_0', 'look_1', 'look_2', 'back_0', 'back_1', 'back_2')]).T]
        k = J['px'] / 1000.; s.Jac = np.c_[s.Jac, [k, 0, 0, k, 0, k, 0], [0, -k, 0, 0, -k, 0, -k]]; s.o0 = s.open_(s.S, s.f0); s.o1 = max(s.o0 + 5., s.open_(s.P['surprised'], s.f0)) if 'surprised' in s.P else s.o0 * 1.5
    def chest(s, a):
        """Where the patch of clothes on her upper chest has gone (x, y in pixels, how sure): a bow hardly lowers it, bent knees lower it with her head."""
        T, (x0, y0) = s.tile, s.at0; b = a[::2, ::2].astype(float).mean(-1); h, w = T.shape; t = T - T.mean(); tn = np.sqrt((t ** 2).sum()) + 1e-6; best = (-1., 0, 0); L, U, Dn = int(.22 * s.R), int(.1 * s.R), int(.5 * s.R)
        for step, (cx, cy, rx, ru, rd) in ((3, (0, 0, L, U, Dn)), (1, (None, None, 2, 2, 2))):
            if cx is None: cx, cy = best[1], best[2]
            for dy in range(cy - ru, cy + rd + 1, step):
                for dx in range(cx - rx, cx + rx + 1, step):
                    y, x = y0 + dy, x0 + dx
                    if y < 0 or x < 0: continue
                    c = b[y:y + h, x:x + w]
                    if c.shape != T.shape: continue
                    c = c - c.mean(); q = float((c * t).sum() / (np.sqrt((c ** 2).sum()) * tn + 1e-6))
                    if q > best[0]: best = (q, dx, dy)
        return np.array([2. * best[1], 2. * best[2]]), best[0]
    def eyes(s, a, near=None):
        """Where the colour of her irises is, inside her head."""
        hx, hy = outline(a, s.R); y0, y1, x0, x1 = int(hy + s.R * .5), int(min(len(a), hy + s.R * 2.4)), int(max(0, hx - s.R * 1.1)), int(hx + s.R * 1.1); c = a[y0:y1, x0:x1] >> 3; m = s.iris[c[..., 0], c[..., 1], c[..., 2]]
        L, n = label(binary_dilation(m, iterations=2)); z = np.bincount((L * m).ravel(), minlength=n + 1); z[0] = 0; out = []
        for k in np.argsort(-z)[:4]:
            if z[k] > 25: yy, xx = np.nonzero((L == k) & m); out.append((z[k], xx.mean() + x0, np.percentile(yy, 88) + y0))      # its lower rim: an upper lid that opens is no nod
        return hx, hy, out
    def feat(s, a):
        """Middle of the eyes x y, how far one is higher (in pixels at a head's radius), outline x, crown y; pixels of iris."""
        hx, hy, e = s.eyes(a); best = None
        for i in range(len(e)):
            for j in range(len(e)):
                if i == j or not .35 * s.R < e[j][1] - e[i][1] < 1.35 * s.R or abs(e[j][2] - e[i][2]) > .8 * s.R: continue
                q = e[i][0] + e[j][0]
                if best is None or q > best[0]: best = (q, e[i], e[j])
        if s.n0 and (best is None or best[0] < .12 * s.n0) and hasattr(s, 'pair0'):      # one eye behind a hand: the other says where both are
            ex = [(abs(x - hx - u[0]) + abs(y - hy - u[1]), x - u[0] + u[2], y - u[1] + u[3], z) for z, x, y in e for u in s.pair0 if z > .12 * s.n0]
            if ex: q, x, y, z = min(ex); x0, y0 = s.f0[0] - s.f0[3], s.f0[1] - s.f0[4]; best = None if q > .5 * s.R else (2 * z, (z, x + x0 - s.gap / 2, y + y0), (z, x + x0 + s.gap / 2, y + y0))
        if best is None or (s.n0 and best[0] < .16 * s.n0): return np.array([np.nan, np.nan, np.nan, hx, hy, sum(x[0] for x in e)])
        _, l, r = best; return np.array([(l[1] + r[1]) / 2, (l[2] + r[2]) / 2, np.arctan2(r[2] - l[2], r[1] - l[1]) * s.R, hx, hy, best[0]], float)
    def isskin(s, c): e = c.astype(int) - s.skin; return (np.abs(e - e.mean(-1, keepdims=True)).max(-1) < 18) & (np.abs(e).max(-1) < 60)
    def open_(s, a, f):
        """How tall an eye stands open: from the lower rim of the iris up to the first skin above the lashes."""
        if np.isnan(f[0]): return 0.
        _, _, e = s.eyes(a); o = []
        for z, x, y in e:
            if abs(y - f[1]) > .45 * s.R: continue
            for dx in (-5, -2, 1, 4):
                c = s.isskin(a[max(0, int(y - s.R * .75)):int(y) - 3, int(x) + dx]); k = np.flatnonzero(c[::-1]); o.append(k[0] if len(k) else len(c))
        return float(np.median(o)) if o else 0.
    def lips(s, a, f):
        if s.mouth is None or np.isnan(f[0]): return 0.
        t = f[2] / s.R; mx, my = s.mouth; x, y = f[0] + mx * np.cos(t) - my * np.sin(t), f[1] + mx * np.sin(t) + my * np.cos(t); w, h = int(s.R * .19), int(s.R * .11); c = a[max(0, int(y) - h):int(y) + h + 1, max(0, int(x) - w):int(x) + w + 1]
        return float((~s.isskin(c)).sum()) if c.size else 0.
    def lids(s, a, f):
        """Shut: as in a blink (the lashes a bowl) or in a smile (an arch)? The picture of the two it resembles more."""
        sc = {}; t = float(f[2] - s.f0[2]) / s.R if len(f) > 2 and not np.isnan(f[2]) else 0.; g = a.astype(float).mean(-1)
        if abs(t) > .03:                                                 # her head is tilted: the picture is turned back round the middle of her eyes before it is compared
            h_ = int(1.1 * s.R); Y, X = np.mgrid[-h_:h_ + 1, -h_:h_ + 1]; c_, s_ = np.cos(t), np.sin(t); x0_, y0_ = int(f[0]) - h_, int(f[1]) - h_; W = map_coordinates(g, [f[1] + X * s_ + Y * c_, f[0] + X * c_ - Y * s_], order=1, mode='nearest'); g = g.copy()
            yy, xx = np.arange(y0_, y0_ + 2 * h_ + 1), np.arange(x0_, x0_ + 2 * h_ + 1); iy, ix = (yy >= 0) & (yy < g.shape[0]), (xx >= 0) & (xx < g.shape[1]); g[np.ix_(yy[iy], xx[ix])] = W[np.ix_(iy, ix)]
        for q in ('blink', 'happy'):
            if q not in s.P: continue
            r, at = 0., []
            for x0, x1, y0, y1 in s.box:
                T = s.P[q][y0 - 3:y1 + 4, x0 - 3:x1 + 4].astype(float).mean(-1); T = T - T.mean(); best = (-1, 0, 0)
                for dy in range(-16, 17, 2):
                    for dx in range(-14, 15, 2):
                        x, y = int(x0 - 3 + f[0] - s.f0[0] + dx), int(y0 - 3 + f[1] - s.f0[1] + dy)
                        if x < 0 or y < 0: continue
                        C = g[y:y + T.shape[0], x:x + T.shape[1]]
                        if C.shape == T.shape: C = C - C.mean(); best = max(best, (float((C * T).sum() / (np.sqrt((C ** 2).sum() * (T ** 2).sum()) + 1e-6)), dx, dy))
                r += best[0] / 2; at.append(best[1:])
            sc[q] = (r, np.array([f[0], f[1]]) + np.mean(at, 0))
        q = max(sc, key=lambda k: sc[k][0]); return q, *sc[q]
    def read(s, V, fps):
        """Over the film: look and back (bend side turn, degrees from her first frame), root x z (thousandths), shut '' or how, wide and mouth 0..1."""
        n = len(V); F = np.array([s.feat(a) for a in V]); shut = np.isnan(F[:, 0]); i = np.arange(n); how = [''] * n; W_ = np.ones((n, 7)); rel = (s.f0[:3] - [s.f0[3], s.f0[4], 0])
        for k in range(n):                                               # lids shut: their lashes still say where the eyes are; hidden by a fringe or a hand, they say nothing
            if not shut[k]: rel = F[k, :3] - [F[k, 3], F[k, 4], 0]; continue
            q, sc, at = s.lids(V[k], (rel[0] + F[k, 3], rel[1] + F[k, 4], rel[2]))
            if sc > .42: F[k, :3] = (*at, rel[2]); how[k] = q; W_[k, :3] = .6
            else: how[k] = 'hidden'; W_[k, :3] = 0.
        ch = [s.chest(a) for a in V]; G = np.c_[F[:, :5], [c[0] for c in ch]]; W_[:, 5:] = np.clip((np.array([c[1] for c in ch]) - .72) / .15, 0, 1)[:, None]
        if (~shut).sum() < 4: return None
        for k in range(7): g = ~np.isnan(G[:, k]); G[:, k] = np.interp(i, i[g], G[g, k])
        G0 = np.median(G[:2], 0); G = gaussian_filter1d(G, 1.4 * fps / 30, axis=0, mode='nearest') - G0; pr = np.array([9, 9, 12, 10, 6, 4, 12, 14.]); sg = np.array([2., 2., 2.5, 3., 2.5, 2.5, 2.5]); A = s.Jac / sg[:, None]; W_ = np.clip(gaussian_filter1d(W_, 1.5, axis=0, mode='nearest'), 0, 1); U = np.array([np.linalg.solve((A * w[:, None]).T @ A + np.diag(1 / pr ** 2), (A * w[:, None]).T @ (g / sg)) for g, w in zip(G, W_)])
        for a, b in runs(shut):
            v = [h for h in how[a:b] if h != 'hidden']
            if v: w = max(set(v), key=v.count); how[a:b] = [w if h != 'hidden' else h for h in how[a:b]]
        mouth = np.array([0. if how[k] == 'hidden' else s.lips(V[k], np.r_[G[k] + G0, 0]) - s.shutm for k in range(n)]) / s.aa; w = np.clip((np.array([s.open_(V[k], F[k]) for k in range(n)]) - s.o0) / (s.o1 - s.o0), -.5, 1.1); bad = shut | (w <= -.5); w = np.interp(i, i[~bad], w[~bad]) if (~bad).any() else w * 0; w = np.where(shut, 0, np.clip(w - .12, 0, 1)); mouth = np.clip(mouth - .2, 0, 1.2) * 1.2
        hid = np.array([h == 'hidden' for h in how]); eye = G[:, :2].copy()
        for k in (0, 1): eye[hid, k] = G[hid, 3 + k]                     # eyes hidden: as far as her crown went
        return dict(eye=eye, look=U[:, :3], back=U[:, 3:6], root=U[:, 6:8], shut=how, wide=gaussian_filter1d(w, 1.2), mouth=np.clip(gaussian_filter1d(mouth, .8), 0, 1.2))

def runs(m): e = np.flatnonzero(np.diff(np.r_[0, np.asarray(m).astype(int), 0])); return list(zip(e[::2], e[1::2]))
