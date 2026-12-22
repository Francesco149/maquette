# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "scipy"]
# ///
"""Her face through a film, as her own expression keys.   faceread.py WORKSPACE FILM      (./mq.sh film: out/film/FILM.mp4, FILM.fit.npz, FILM.face.trk.npz -> FILM.face.json, look_film_FILM_face.jpg)
The film's face is unrolled onto hers, frame by frame. Mouth: its traced outline as a mixture of her mouth shapes. Eyes: whichever picture of her own eyes (facedict.py) is most like the film's, each eye for itself. Brows: their tracked points."""
import sys, json, os, numpy as np, cv2
from scipy.optimize import nnls
from scipy.ndimage import gaussian_filter1d, median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mouthtrace import Unroll, trace, N
WS, film = sys.argv[1:3]; D = f'{WS}/out/film'; HERE = os.path.dirname(os.path.abspath(__file__)); pts, trk = f'{D}/pts.npz', f'{D}/{film}.face.trk.npz'; info = json.load(open(f'{WS}/out/build.json')).get('expr') or {}; ZF = np.load(f'{D}/face.npz'); view = 'face'
if not info.get('mouth') or 'lips' not in str(ZF['names']): sys.exit('FACE she was built without this kit\'s expressions (Expr with a mouth): her face is yours to key')
cz, mw = info['mouth']; unit = info.get('unit') or float(np.abs(ZF['iris.L|v'][:, 0]).mean()); mouths = f'{WS}/mouths.json' if os.path.exists(f'{WS}/mouths.json') else f'{HERE}/mouths.json'; U = Unroll(f'{D}/{film}.mp4', f'{D}/{film}.fit.npz', f'{D}/face.npz', f'{D}/cams.json', view); T = min(len(U.V), len(U.G)); K = {}; FZ = U.Z
# ---- mouth, looked at as large as a chibi's (a face a seventh of her height is a third as wide: every size below was found on a wide one)
k_ = min(1., unit / .06); cz_, unit_ = (cz, unit); cz, unit, mw = cz / k_, unit / k_, mw / k_; big = lambda a, b, c, d, s: U.grid(a * k_, b * k_, c * k_, d * k_, s / k_)
J = {k: v for k, v in json.load(open(mouths)).items() if k[0] != '_'}; S = 1800; x0, x1, z0, z1 = -.062, .062, cz - .058, cz + .042; X = big(x0, x1, z0, z1, S); sk = U.at(0, big(-.05, .05, cz + .03, cz + .042, 800)); skin = np.median(sk.reshape(-1, 3), 0); names = list(J); vec = lambda u, l: np.r_[np.asarray(u).ravel(), np.asarray(l).ravel()]
rest = trace(U.at(0, X), skin, S, x0, z1, cz, .0018); w0 = np.linspace(-1, 1, N)[:, None] * [mw / unit, 0]; r0 = vec(w0, w0); B = np.stack([vec(J[n]['upper'], J[n]['lower']) - r0 for n in names], 1); op = np.array([J[n]['open'] for n in names]); C = np.full((T, len(names)), np.nan); tall = np.full(T, np.nan); err = np.full(T, np.nan)
SH = np.zeros((len(r0), 4)); SH[0::2, 0], SH[0::2, 1], SH[1::2, 2], SH[1::2, 3] = 1, -1, 1, -1
teeth = np.array([max(J[n]['teeth']) + max(J[n]['low']) for n in names])
for t in range(T):
    m = trace(U.at(t, X), skin, S, x0, z1, cz, .0018)
    if m is None: continue
    off = 0. if rest is None else (rest['upper'].mean(0)[0]); v = vec((m['upper'] - [off, cz]) / unit, (m['lower'] - [off, cz]) / unit) - r0; tall[t] = (m['upper'][:, 1].max() - m['lower'][:, 1].min()) / unit; best = None
    use = op if m['open'] else ~op; tt = (m['teeth'].max() + m['low'].max()) / unit
    def fit(ix):                                                           # few shapes mixed: a mixture of everything is nobody's mouth
        n_ = len(ix); A = np.vstack([np.c_[B[:, ix], SH], np.r_[.12 * np.ones(n_), np.zeros(4)][None], np.r_[.35 * teeth[ix], np.zeros(4)][None], np.c_[np.zeros((4, n_)), .9 * np.eye(4)]]); y = np.r_[v, 0, .35 * tt, np.zeros(4)]; c, _ = nnls(A, y); e = np.linalg.norm(A[:len(v)] @ c - v) / np.sqrt(len(v)) + .05 * abs(teeth[ix] @ c[:n_] - tt) + .04 * c[n_:].sum(); return c[:n_], e      # where the mouth sits may slide a little (the head's pose is never exact): its shape counts
    I = np.flatnonzero(use); one = sorted(I, key=lambda i: fit([i])[1])[:6]
    for i in one:
        c, e = fit([i]); e += .012 if c.sum() > 1.15 else 0
        if best is None or e < best[0]: best = (e, [i], c)
        for j in I:
            if j != i:
                c, e = fit([i, j]); e += .006 + (.012 if c.sum() > 1.15 else 0)
                if e < best[0]: best = (e, [i, j], c)
    err[t] = best[0]
    if best[0] > .085: tall[t] = np.nan; continue                         # nobody's mouth: a hand is before it
    C[t] = 0.; C[t, best[1]] = np.minimum(best[2], 1.1)
ok = ~np.isnan(tall); i = np.arange(T)
if ok.sum() > 3: C = np.stack([np.interp(i, i[ok], C[ok, k]) for k in range(len(names))], 1); C = median_filter(C, (3, 1), mode='nearest'); C = gaussian_filter1d(C, .55, axis=0, mode='nearest')
else: C[:] = 0.
for k, n in enumerate(names):
    if C[:, k].max() > .12: K[n] = C[:, k]
# ---- eyes
cz, unit = cz_, unit_
E = json.load(open(f'{D}/eyes.json')); bx, S2, (W, H) = E['box'], E['S'], E['size']; st = E['states']; G = U.grid(bx[0], bx[1] - .5 / S2, bx[2] + .5 / S2, bx[3], S2)[:H, :W]; ref = [cv2.imread(f'{D}/eyes/{k:03d}.png')[:G.shape[0], :G.shape[1]] for k in range(len(st))]
ir = FZ['iris.L|v'] if 'iris.L|v' in FZ else None; ex, ez = (abs(ir[:, 0]).mean(), ir[:, 2].mean()) if ir is not None else (unit * .8, cz + .85 * unit); hw, hh = .62 * unit, .52 * unit; pick = {}; soft = lambda a: cv2.GaussianBlur(a, (5, 5), 0).astype(np.float32); ref = [soft(r) for r in ref]
film_ = [soft(U.at(t, G)) for t in range(T)]; tone = np.median((film_[0] - ref[0]).reshape(-1, 3), 0); cost = {}
for sd, s in (('L', 1), ('R', -1)):
    a, b, c_, d_ = int((s * ex - hw - bx[0]) * S2), int((s * ex + hw - bx[0]) * S2), int((bx[3] - ez - hh) * S2), int((bx[3] - ez + hh) * S2); a, c_ = max(a, 5), max(c_, 15); b, d_ = min(b, W - 6), min(d_, H - 16); M = np.ones((d_ - c_, b - a), np.float32); yy, xx = np.mgrid[:M.shape[0], :M.shape[1]]; M = np.exp(-.5 * (((xx - M.shape[1] / 2) / (.42 * M.shape[1])) ** 2 + ((yy - M.shape[0] / 2) / (.42 * M.shape[0])) ** 2))
    Q = np.zeros((T, len(st)))
    for t in range(T):
        f = film_[t] - tone
        for k, r in enumerate(ref): Q[t, k] = min(float((np.abs(f[c_ + dy:d_ + dy, a + dx:b + dx] - r[c_:d_, a:b]).mean(-1) * M).sum()) + .05 * abs(dy) * M.sum() for dy in range(-14, 15, 2) for dx in (-3, 0, 3)) / M.sum()
    cost[sd] = Q
key = sorted({k for s in st for k in s}); V_ = np.array([[s.get(k, 0.) for k in key] for s in st])
def path(Q):
    """One state a frame: like the film, and no farther from the last one than it must."""
    P = np.abs(V_[:, None] - V_[None]).sum(-1) * 1.1; c = Q[0].copy(); B_ = []
    for t in range(1, len(Q)): d = c[:, None] + P; b = d.argmin(0); B_.append(b); c = d.min(0) + Q[t]
    k = int(c.argmin()); out = [k]
    for b in B_[::-1]: k = int(b[k]); out.append(k)
    return np.array(out[::-1])
pL, pR, pB = path(cost['L']), path(cost['R']), path(cost['L'] + cost['R']); shut = lambda p: np.array([st[k].get('blink', 0) + st[k].get('eyeJoy', 0) for k in p]); wink = np.abs(shut(pL) - shut(pR)) > .55; wink = median_filter(wink.astype(int), 5) > 0
def smooth(Y): return gaussian_filter1d(Y, .6, axis=0, mode='nearest')
VB = V_[pB].copy(); VW = {}
for t in np.flatnonzero(wink): sL, sR = shut(pL)[t], shut(pR)[t]; VB[t] = V_[(pR if sL > sR else pL)[t]]; VW.setdefault('blinkLeft' if sL > sR else 'blinkRight', np.zeros(T))[t] = min(1., max(sL, sR))
VB = smooth(VB)
for k, n in enumerate(key):
    if VB[:, k].max() > .12: K[n] = VB[:, k]
for n, y in VW.items(): K[n] = smooth(y)
# ---- brows: where their tracked points went, seen from her own head
P, Z = np.load(pts), np.load(trk); obn = np.array([str(o) for o in P['objects']])[P[view + '_ob']]; px, p3 = P[view + '_px'], P[view + '_p']; Kf = Z['full'][1] / Z['size'][1]; gi, gj = np.clip((px[:, 1] / Kf / 2).round().astype(int), 0, Z['flow'].shape[2] - 1), np.clip((px[:, 0] / Kf / 2).round().astype(int), 0, Z['flow'].shape[3] - 1); BR = {}; G0 = np.linalg.inv(U.G[0])
for sd in 'LR':
    g = np.flatnonzero(np.char.startswith(obn.astype(str), 'brow.' + sd))
    if len(g) < 4: continue
    h = p3[g] @ G0[:3, :3].T + G0[:3, 3]; d = np.full((T, len(g), 2), np.nan); s_ = np.linspace(0, 1, T)
    for t in range(T):
        M = U.G[t]; A2 = np.stack([M[:3, 0] @ np.stack([U.r, U.u], 1), M[:3, 2] @ np.stack([U.r, U.u], 1)], 1) * U.px * [[1], [-1]]; b0 = (h @ M[:3, :3].T + M[:3, 3] - U.C); p0 = np.stack([U.W / 2 + b0 @ U.r * U.px, U.H / 2 - b0 @ U.u * U.px], 1); num = np.zeros((len(g), 2)); den = np.zeros((len(g), 1))
        for f_, c_, w_ in (('flow', 'conf', 1 - s_[t]), ('flow2', 'conf2', s_[t])):
            if f_ in Z: q = Z[f_][t][:, gi[g], gj[g]].T.astype(float) * Kf + px[g]; w = (np.clip(Z[c_][t][gi[g], gj[g]].astype(float) - .3, 0, 1) * (w_ + .03))[:, None]; num += q * w; den += w
        good = den[:, 0] > .02
        if good.any(): d[t, good] = np.linalg.solve(A2, (num[good] / den[good] - p0[good]).T).T
    BR[sd] = (np.abs(h[:, 0]), d)
nb = {}
if BR:
    bz = FZ['brow.L|v']; bxv = np.abs(bz[:, 0]); kn = [k for k in ('browUpLeft', 'browDownLeft', 'browAngry', 'browSad') if f'brow.L|{k}' in FZ]; o = np.argsort(bxv); dz = {k: (lambda q: np.interp(BR['L'][0], bxv[o], q[o]))(gaussian_filter1d(FZ[f'brow.L|{k}'][:, 2][o], 1)[np.argsort(np.argsort(bxv))]) for k in kn}; W_ = {sd: np.zeros((T, len(kn))) for sd in BR}
    for sd, (hx, d) in BR.items():
        A_ = np.stack([np.interp(hx, np.sort(bxv), FZ[f'brow.L|{k}'][:, 2][o]) for k in kn], 1)
        for t in range(T):
            y = d[t, :, 1]; g = ~np.isnan(y)
            if g.sum() > 3: W_[sd][t] = nnls(np.vstack([A_[g] * 1000, np.eye(len(kn)) * 1.2]), np.r_[y[g] * 1000, np.zeros(len(kn))])[0]
            elif t: W_[sd][t] = W_[sd][t - 1]
    a, b = W_.get('L', W_.get('R')), W_.get('R', W_.get('L')); f = lambda y: np.clip(gaussian_filter1d(median_filter(y, 5), 1.), 0, 1.2)
    for k, n in enumerate(kn):
        if n in ('browAngry', 'browSad'): nb[n] = f((a[:, k] + b[:, k]) / 2)
        else: nb[n] = f(a[:, k]); nb[n.replace('Left', 'Right')] = f(b[:, k])
    for n, y in nb.items():
        if y.max() > .12: K[n] = y
# and by their looks, as the eyes: a thin line in her hair is easily lost by a tracker. What differs from the hair round it counts (her fringe may hang a little elsewhere)
if E.get('brows'):
    BS = E['brows']; hp = lambda a: a - cv2.GaussianBlur(a, (0, 0), 9); rb = [hp(cv2.imread(f'{D}/eyes/{len(st) + k:03d}.png')[:G.shape[0], :G.shape[1]].astype(np.float32)) for k in range(len(BS))]; fb = [hp(U.at(t, G).astype(np.float32)) for t in range(T)]; QB = np.zeros((T, len(BS)))
    for s in (1, -1):
        a, b, c_, d_ = int((s * ex - .62 * unit - bx[0]) * S2), int((s * ex + .62 * unit - bx[0]) * S2), int((bx[3] - ez - 1.02 * unit) * S2), int((bx[3] - ez - .34 * unit) * S2); a, c_ = max(a, 5), max(c_, 9); b, d_ = min(b, W - 6), min(d_, H - 10)
        for t in range(T):
            for k, r in enumerate(rb): QB[t, k] += min(float(np.abs(fb[t][c_ + dy:d_ + dy, a + dx:b + dx] - r[c_:d_, a:b]).mean()) for dy in (-6, -3, 0, 3, 6) for dx in (-3, 0, 3))
    kb = sorted({k for s in BS for k in s if k != 'happy'}); VK = np.array([[s.get(k, 0.) for k in kb] for s in BS]); V_, keep_ = VK, V_; pk_ = path(QB * 1.6); V_ = keep_; gain = (QB[:, 0] - QB[np.arange(T), pk_]) / np.maximum(QB[:, 0], 1e-6); w_ = gaussian_filter1d(np.clip((gain - .02) / .05, 0, 1), 1.5); Y = gaussian_filter1d(VK[pk_], 1., axis=0, mode='nearest')
    if gain.max() > .05:
        for k, n_ in enumerate(kb):
            y = Y[:, k] * w_ + nb.get(n_, np.zeros(T)) * (1 - w_); K.pop(n_, None)
            if y.max() > .12: K[n_] = y
# ---- 30 a second
n = round((T - 1) / U.fps * 30) + 1; x = np.arange(n) / 30 * U.fps; F = {k: np.interp(x, np.arange(T), v).round(3).tolist() for k, v in K.items()}; json.dump(dict(face=F, fps=30, mouth_error=[None if np.isnan(e) else round(float(e), 4) for e in err]), open(f'{D}/{film}.face.json', 'w')); say = lambda t: ', '.join(f'{k} {v[t]:.1f}' for k, v in sorted(F.items(), key=lambda q: -q[1][t]) if v[t] > .1) or 'at rest'
print(f'{film}: ' + ', '.join(f'{k} up to {max(v):.1f}' for k, v in F.items())); last = None
for t in range(0, n, 5):
    s = say(t)
    if s != last: print(f'  {t}: {s}'); last = s
pk = sorted({round(i * (T - 1) / 15) for i in range(16)}); row = [np.vstack([U.at(t, G).astype(np.uint8), cv2.imread(f'{D}/eyes/{pB[t]:03d}.png')[:G.shape[0], :G.shape[1]]]) for t in pk]
for t, im in zip(pk, row): cv2.putText(im, f'{t / U.fps * 30:.0f}', (4, 16), 0, .5, (0, 0, 190), 1, cv2.LINE_AA)
cv2.imwrite(f'{D}/{film}_face.jpg', np.vstack([np.hstack(row[k:k + 8]) for k in range(0, len(row), 8)]))      # the film's face on hers, and under it the eyes it was taken for
