# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "scipy"]
# ///
"""Mouth shapes traced from a film of her face, in her own measures.
  mouthtrace.py FILM FIT.npz FACE.npz CAMS.json VIEW CZ UNIT OUT.json name=frame[:sym|:line] ...      (and OUT.jpg: what was traced, drawn over it)
The film's face is unrolled onto her own (facemap.py, filmfit.py), so a contour traced there is the contour on her. A shape: the lip loop's upper and lower edge from her right corner to her left one, 17 points each; how deep the upper teeth reach
down from the lip, the lower ones up, at the same 17 places; the tongue's upper edge, 17 points from side to side. All in UNIT (half the distance between her eyes) round the closed mouth's middle (0, CZ), so that they fit any face."""
import sys, json, os, numpy as np, cv2
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
N = 17
class Unroll:
    """A film's face on her own face, from dead ahead."""
    def __init__(s, film, fit, face, cams, view):
        F, Z = np.load(fit), np.load(face); V = next(v for v in json.load(open(cams))['views'] if v['name'] == view); s.G = F['G'][:, [str(b) for b in F['bones']].index('head')] @ np.linalg.inv(Z['head']); s.Z = Z; s.R = float(Z['R']); s.c = Z['c']; a, e = np.radians(V['az']), np.radians(V['el'])
        d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]); s.r = np.array([np.cos(a), np.sin(a), 0]); s.u = np.cross(d, s.r); s.px = V['px']; s.W, s.H = V['size']; s.C = np.array(V['center']); bx = V.get('box', [0, 0]); cap = cv2.VideoCapture(film); s.V = []; s.fps = cap.get(cv2.CAP_PROP_FPS); s.y = RegularGridInterpolator((Z['zs'], Z['xs']), Z['y'], bounds_error=False, fill_value=None)
        while True:
            ok, f = cap.read()
            if not ok: break
            s.V.append(f[bx[1]:bx[1] + s.H, bx[0]:bx[0] + s.W])
    def grid(s, x0, x1, z0, z1, S):
        x, z = np.arange(x0, x1, 1 / S), np.arange(z1, z0, -1 / S); Y = s.y(np.stack(np.meshgrid(z, x, indexing='ij'), -1)); return np.stack([np.broadcast_to(x, Y.shape), Y, np.broadcast_to(z[:, None], Y.shape)], -1)
    def at(s, t, X): M = s.G[t]; P = X @ M[:3, :3].T + M[:3, 3] - s.C; return cv2.remap(s.V[t], np.float32(s.W / 2 + P @ s.r * s.px), np.float32(s.H / 2 - P @ s.u * s.px), cv2.INTER_CUBIC)

def arc(P, n=N): d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, d[-1], n); return np.stack([np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])], 1)
def trace(im, skin, S, x0, z1, cz, lw, line=False, thick=False):
    """The mouth in an unrolled picture: a shape in world units, or None. It begins near cz, the closed mouth's height, however far down it opens: a chin's line and a collar do not."""
    e = np.abs(im.astype(int) - skin).max(-1); m = (cv2.GaussianBlur(e.astype(np.float32), (3, 3), 0) > 46).astype(np.uint8) | (cv2.GaussianBlur(im, (3, 3), 0).min(-1) > 236).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(6 * lw * S) | 1,) * 2)) if thick else m; n, L, st, ce = cv2.connectedComponentsWithStats(m); h, w = m.shape; keep = np.zeros_like(m); ok = []
    for i in range(1, n):
        x, y, a, b, A = st[i]
        if A < .00001 * S * S * .5 or x <= 1 or y <= 1 or x + a >= w - 1 or y + b >= h - 1: continue
        if abs(x0 + ce[i][0] / S) < .05 and z1 - y / S > cz - .03: ok.append(i)
    if not thick and (not ok or max(st[i, 2] for i in ok) > .075 * S): return trace(im, skin, S, x0, z1, cz, lw, line, True)      # wide open it touches the line of her chin and is one with it: without what is thin
    if not ok: return None
    big = max(ok, key=lambda i: st[i, 4]); cy = ce[big][1]
    for i in ok:
        if i == big or abs(ce[i][1] - cy) < .012 * S: keep[L == i] = 1
    wd = lambda p: np.stack([x0 + p[..., 0] / S, z1 - p[..., 1] / S], -1); ys, xs = np.nonzero(keep); tall = np.ptp(ys) / S
    cs, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); full = np.zeros_like(m); cv2.drawContours(full, cs, -1, 1, -1); fat = np.median(full.sum(0)[full.sum(0) > 0]) / S
    if line or fat < .0045:                                                # a closed mouth: one line
        X = np.arange(xs.min(), xs.max() + 1); yy = np.array([np.nonzero(keep[:, x])[0].mean() if keep[:, x].any() else np.nan for x in X]); g = ~np.isnan(yy); yy = np.interp(X, X[g], yy[g]); yy = gaussian_filter1d(yy, 2, mode='nearest'); P = arc(wd(np.stack([X, yy], 1))); return dict(upper=P, lower=P.copy(), teeth=np.zeros(N), low=np.zeros(N), tongue=None, open=False, lw=float(np.clip(fat, .0006, .003)))
    k = max(1, int(round(lw * S))); inner = cv2.erode(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))); cs, _ = cv2.findContours(inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=cv2.contourArea)[:, 0].astype(float) if cs else np.zeros((0, 2))
    if len(c) < 24: return None                                          # ink all through: too small to have an inside
    c = np.stack([gaussian_filter1d(c[:, i], 1.6, mode='wrap') for i in (0, 1)], 1); w_ = np.ptp(c[:, 0]); q = max(3, int(.07 * len(c))); v1, v2 = np.roll(c, q, 0) - c, np.roll(c, -q, 0) - c; sharp = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)      # -1 straight on, 0 a right angle. The corners of a mouth pulled wide open are high up, not where it bends round below
    il = max(np.flatnonzero(c[:, 0] < c[:, 0].min() + .16 * w_), key=lambda i: sharp[i] - .6 * (c[i, 1] - c[:, 1].min()) / w_ - .5 * (c[i, 0] - c[:, 0].min()) / (.16 * w_)); ir = max(np.flatnonzero(c[:, 0] > c[:, 0].max() - .16 * w_), key=lambda i: sharp[i] - .6 * (c[i, 1] - c[:, 1].min()) / w_ - .5 * (c[:, 0].max() - c[i, 0]) / (.16 * w_))
    a = c[np.arange(il, il + (ir - il) % len(c) + 1) % len(c)]; b = c[np.arange(ir, ir + (il - ir) % len(c) + 1) % len(c)][::-1]; up, lo = (a, b) if a[:, 1].mean() < b[:, 1].mean() else (b, a)
    U, Lo = arc(up), arc(lo); bgr = im.astype(int); hi, lo_ = bgr.max(-1), bgr.min(-1); white = (lo_ > 175) & (hi - lo_ < 60) & (inner > 0); red = (bgr[..., 2] > 170) & (bgr[..., 1] < 175) & (bgr[..., 2] - bgr[..., 1] > 45) & (inner > 0)
    def run(p, dy, what, skip):
        """How far `what` goes on from this edge of the mouth."""
        x, y = int(np.clip(round(p[0]), 0, w - 1)), p[1]; last, miss = 0, 0; seen = False
        for k_ in range(1, int(.07 * S)):
            yy = int(round(y + dy * k_))
            if not 0 <= yy < h or not inner[yy, x] and k_ > skip: break
            if what[yy, x]: last = k_; miss = 0; seen = True
            else:
                miss += 1
                if miss > (skip if seen else 2.5 * skip): break
        return last / S
    sk = max(2, int(.0016 * S)); te = np.array([run(p, 1, white, sk) for p in U]); ld = np.array([run(p, -1, white, sk) for p in Lo]); to = None; r_ = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); n_, L_, s_, _ = cv2.connectedComponentsWithStats(r_)
    if n_ > 1 and s_[1:, 4].max() > .06 * inner.sum():
        r_ = L_ == 1 + s_[1:, 4].argmax(); X = np.flatnonzero(r_.any(0)); top = r_[:, X].argmax(0).astype(float); bot = h - 1 - r_[::-1][:, X].argmax(0); top = gaussian_filter1d(top, 2.5, mode='nearest'); to = wd(arc(np.r_[[[X[0], bot[0]]], np.stack([X, top], 1), [[X[-1], bot[-1]]]]))
    for q_ in (te, ld): q_[:] = gaussian_filter1d(np.median(np.stack([np.roll(q_, i) for i in (-1, 0, 1)]), 0), .8, mode='nearest')
    return dict(upper=wd(U), lower=wd(Lo), teeth=te, low=ld, tongue=to, open=True, lw=lw)
def sym(T):
    f = lambda P: (P + P[::-1] * [-1, 1]) / 2; return {**T, 'upper': f(T['upper']), 'lower': f(T['lower']), **{k: (T[k] + T[k][::-1]) / 2 for k in ('teeth', 'low')}, 'tongue': None if T['tongue'] is None else f(T['tongue'])}
def draw(im, T, S, x0, z1):
    im = im.copy(); p = lambda q: np.int32(np.round(np.stack([(q[:, 0] - x0) * S, (z1 - q[:, 1]) * S], 1) * 8)); line = lambda q, c: cv2.polylines(im, [p(q)], False, c, 1, cv2.LINE_AA, 3)
    line(T['upper'], (255, 80, 0)); line(T['lower'], (0, 160, 0)); line(T['upper'] - np.c_[T['teeth'] * 0, T['teeth']], (255, 0, 255)) if T['teeth'].max() > 0 else 0; line(T['tongue'], (0, 220, 255)) if T['tongue'] is not None else 0; line(T['lower'] + np.c_[T['low'] * 0, T['low']], (200, 0, 120)) if T['low'].max() > 0 else 0; return im
if __name__ == '__main__':
    film, fit, face, cams, view, cz, unit, out = sys.argv[1:9]; cz, unit = float(cz), float(unit); k_ = min(1., unit / .06); cz, unit = cz / k_, unit / k_; U = Unroll(film, fit, face, cams, view); big = lambda a, b, c, d, s: U.grid(a * k_, b * k_, c * k_, d * k_, s / k_); S = 2400; x0, x1, z0, z1 = -.06, .06, cz - .056, cz + .042; X = big(x0, x1, z0, z1, S); sk = big(-.05, .05, cz + .03, cz + .042, 800); skin = np.median(U.at(0, sk).reshape(-1, 3), 0); J = json.load(open(out)) if os.path.exists(out) else {}; ims = []
    for q in sys.argv[9:]:
        n, f = q.split('='); f, *o = f.split(':'); im = U.at(int(f), X); T = trace(im, skin, S, x0, z1, cz, .0018, 'line' in o); lab = im.copy()
        if T is None: print(n, 'no mouth found')
        else:
            T = sym(T) if 'sym' in o else T; lab = draw(im, T, S, x0, z1); g = lambda a: [[round(float(v), 4) for v in p] for p in np.atleast_2d(a)]
            J[n] = dict(upper=g((T['upper'] - [0, cz]) / unit), lower=g((T['lower'] - [0, cz]) / unit), **{k: [round(float(v) / unit, 4) for v in T[k]] for k in ('teeth', 'low')}, tongue=None if T['tongue'] is None else g((T['tongue'] - [0, cz]) / unit), open=T['open']); w = T['upper'][-1] - T['upper'][0]; print(f"{n}: {'open' if T['open'] else 'line'}, {w[0] * 1000:.0f} wide, {(T['upper'][:, 1].max() - T['lower'][:, 1].min()) * 1000:.0f} high, teeth {T['teeth'].max() * 1000:.0f}, {'a tongue' if T['tongue'] is not None else 'no tongue'}")
        cv2.putText(lab, f'{n} {f}', (4, 18), 0, .55, (0, 0, 160), 1, cv2.LINE_AA); ims += [np.vstack([im, lab])]
    json.dump(J, open(out, 'w')); ims += [np.zeros_like(ims[0])] * (-len(ims) % 6); cv2.imwrite(out[:-5] + '.jpg', np.vstack([np.hstack(ims[i:i + 6]) for i in range(0, len(ims), 6)]))
