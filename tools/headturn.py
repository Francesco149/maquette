"""How far a head is turned in a three-quarter drawing, and where it lies (sheet_to_task.py --face-q). The front close-up is bent over a face of the kit's average depth and turned by every angle; the angle at which eyes, nose and mouth fall on
the drawn ones is the drawing's. An image model asked for 40 degrees draws anything from 20 to 50, and a gate that compares at the wrong angle teaches the wrong face. Heads that fall back as theirs do in the side picture come out within 4 degrees, others up to 20 off:
there the distance of the pupils decides, and this only finds the place."""
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.signal import fftconvolve
import headshot
ACROSS = ((0, .1, .25, .4, .55, .7, .82, .92, 1), (0, .01, .042, .085, .135, .20, .275, .37, .52))      # how a face falls back beside its middle, in half face widths (kit/mq/geom.py CROSS)

def turned(F, S, foc, W, c, deg, n):
    """The face of the front close-up F seen from deg to her left: RGBA rows n to a frame (foc: the close-ups' task.json face_focus), where it says something. S, the side close-up, gives the depth of the middle line; c: how much faster than usual her face falls back."""
    w = foc[3]; h, a = F.shape[0], np.radians(deg); g = (np.arange(n) + .5) / n - .5; z = foc[2] - g * w; s = S[..., 3] > 127; prof = np.array([np.argmax(r) if r.any() else S.shape[1] for r in s]) / S.shape[1] - .5; k = np.clip(((g + .5) * S.shape[0]).astype(int), 0, S.shape[0] - 1); y = nd.median_filter(prof, 9)[k] * w
    low = (z < foc[2] - .15 * W) & (z > foc[2] - .7 * W); y0 = np.interp(z, z[low][::-1], nd.gaussian_filter1d(y[low], 2)[::-1]) if low.any() else np.full(n, -.35 * w)      # over the eyes hangs hair: the depth of the bridge goes on up
    x = np.linspace(-.95, .95, 400) * W; back = np.interp(abs(x) / W, *ACROSS) * W * c; O = np.zeros((n, n, 4)); T = np.zeros((n, n)); P = np.dstack([F[..., :3], F[..., 3:]]).astype(float)
    for i in np.flatnonzero((z < foc[2] + .32 * W) & (z > foc[2] - .85 * W)):
        u = (x - foc[0]) * np.cos(a) + (y0[i] + back) * np.sin(a); keep = np.arange(400) >= u[:230].argmin(); keep &= u >= np.maximum.accumulate(np.where(keep, u, -9)) - 1e-12;      # from the far outline on
        q = np.interp(g * w, u[keep], x[keep], left=np.nan, right=np.nan); ok = ~np.isnan(q) & (abs(q) < .8 * W); r = (z[i] - foc[2]) / w
        O[i, ok] = np.stack([nd.map_coordinates(P[..., c], [np.full(ok.sum(), (.5 - r) * h - .5), (q[ok] - foc[0]) / w * h + h / 2 - .5], order=1, mode='nearest') for c in range(4)], 1); T[i, ok] = 1
    return O, T

def middle(I, top, bottom):
    """Of the outline between two rows: the column, None where the picture cuts her off."""
    m = [(r[0] + r[-1]) / 2 for r in (np.flatnonzero(q > 127) for q in I[max(0, int(top)):int(bottom), :, 3]) if len(r) and r[0] > 1 and r[-1] < I.shape[1] - 2]; return float(np.median(m)) if len(m) > 9 else None

def size(H, Q, down, n=240):
    """How many of Q's pixels are one of H's: two drawings of one head from different sides (RGBA). Turned, everything keeps its height: hat, fringe, eyes, mouth, collar follow each other at the same distances from the top. (factor, misfit); down: how far below H's top the two are compared, in H's pixels."""
    def rows(I): m = I[..., 3] > 127; y = np.flatnonzero(m.any(1))[0]; I, m = I[y:].astype(float), m[y:]; c = m.sum(1) + 1e-6; mean = (I[..., :3] * m[..., None]).sum(1) / c[:, None]; dark = ((I[..., :3].max(-1) < 90) & m).sum(1) / c; return np.c_[mean, 400 * dark]
    A, B = rows(H), rows(Q); z = np.linspace(.02, 1, n) * min(down, len(A) - 1); at = lambda R, y: np.stack([np.interp(y, np.arange(len(R)), nd.gaussian_filter1d(R[:, k], down / 160)) for k in range(4)], 1); a = at(A, z); best = []
    for k in np.geomspace(.35, 2.9, 420):
        y = z * k; ok = y < len(B) - 1
        if ok.mean() > .8: d = a[ok] - at(B, y[ok]); best.append((float((abs(d) / (a.std(0) + 8)).mean()), k))      # what is cut off at the neck does not count
    e, k = min(best); return float(k), e

def fit(F, S, Q, foc, px, kind, mid, n=120, deg=None, loose=False):
    """Q: the drawn head, RGBA, px of its pixels to her height (about); mid: where the middle of her outline lies above the eyes, x in front, y from the side: it turns with her; deg: the angle, if somebody knows it; loose: px is itself a finding. (degrees, px, x, y, misfit): the middle of the close-up's frame lies at pixel (x, y) of Q."""
    W = .118 if kind == 'chibi' else .045; ppx = n / foc[3]; small = lambda I, k: headshot.scaled(I.astype(float), k); P = [small(I, n * 1.5 / I.shape[0]) for I in (F, S)]; best = []; seen = set()
    def view(c, d):
        O, t = turned(*P, foc, W, c, d, n); ys, xs = np.flatnonzero(t.any(1)), np.flatnonzero(t.any(0)); s = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1)); return headshot.features(O, 1.)[1:][(slice(None), *s)], nd.gaussian_filter(t, 1.)[s] * (O[s][..., 3] > 127), s
    G = headshot.features(small(S, n / S.shape[0]), 1.)[1:]; side = []
    for c in np.arange(.7, 2.5, .1): T, t, s = view(c, 90); side.append((float(headshot.misfit(T, t, G[(slice(None), *s)], 0)[0, 0]), c))      # her own side picture says how fast
    top = np.flatnonzero((Q[..., 3] > 127).any(1))[0]; c0 = min(min(side)[1], 1.5); cut = top < 2 and (Q[top, :, 3] > 127).sum() > .03 * px      # the picture's upper edge goes through her head: its crown lies somewhere above
    def go(degs, sizes, falls):
        for k in sizes:
            G = headshot.features(small(Q, ppx / (px * k)), 1.)[1:]
            for c in falls:
                for d in degs:
                    if (d, k, c) in seen: continue
                    seen.add((d, k, c)); T, t, s = view(c, d)
                    if t.shape[0] > G.shape[1] or t.shape[1] > G.shape[2]: continue
                    M = headshot.misfit(T, t, G, 0); y = (np.arange(M.shape[0]) - s[0].start + n / 2) * px * k / ppx; x = (np.arange(M.shape[1]) - s[1].start + n / 2) * px * k / ppx
                    o = y - top - (1 - foc[2]) * px * k; M = M + 9 * ((o > .02 * px) | (o < (-.8 * (1 - foc[2]) if cut else -.02) * px))[:, None]      # her head is at the top of the picture, whatever else is in it
                    if None not in mid:              # a head's outline turns round its middle: where that lies is known from front and side
                        q = middle(Q, y[M.min(1).argmin()] - (1.02 - foc[2]) * px * k, y[M.min(1).argmin()]); M = M + (0 if q is None else ((q - x) / (px * k) - (mid[0] - foc[0]) * np.cos(np.radians(d)) - (mid[1] - foc[1]) * np.sin(np.radians(d))) ** 2 / (.35 * W) ** 2)
                    j, i = np.unravel_index(M.argmin(), M.shape); best.append((float(M[j, i]) + (5 if loose else 20) * (k - 1) ** 2 + .1 * (c / c0 - 1) ** 2, d, k, c, float(x[i]), float(y[j])))
        best.sort()
    go([deg] if deg else range(15, 70, 5), (.95, .975, 1., 1.025, 1.05) if loose else (.98, 1., 1.02), (.85 * c0, c0, 1.15 * c0))
    if not best: return None
    for step, ks in ((2.5, .01), (1., .005)): _, d, k, c, *_ = best[0]; go([deg] if deg else (d - step, d, d + step), (k - ks, k, k + ks), (c, c * .95, c * 1.05))
    m, d, k, c, x, y = best[0]; return d, px * k, x, y, m
