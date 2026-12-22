"""A head drawn large, laid exactly over the same head in the turnaround (sheet_to_task.py --face-front, --face-side). In a full-size turnaround the face is a hundred pixels wide:
enough to say where it is, not to trace an eyelid from. The close-up has the pixels, the turnaround the place. Scale and shift are found from outline, colours and dark lines; then the eyes, the mouth and chin and the
crown are each laid over the sheet once more by themselves: how far one of them would rather move is how badly the close-up fits."""
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.signal import fftconvolve

def features(I, sg):
    """Outline, colour and drawn lines of an RGBA picture as planes from 0 to about 1, softened by sg pixels."""
    a = I[..., 3] / 255; L = I[..., :3] @ [.299, .587, .114]; pre = lambda x: nd.gaussian_filter(x * a, sg); A = pre(np.ones_like(a)); l = pre(L) / 255; r, b = pre(I[..., 0] - L) / 160, pre(I[..., 2] - L) / 160
    wide = nd.gaussian_filter(L * a, 4 * sg) / np.maximum(nd.gaussian_filter(a, 4 * sg), 1e-3); return np.stack([A, l, r, b, 1.6 * np.clip(wide / 255 * A - l, 0, 1)])

def scaled(C, k):
    """The close-up at k times its size, its colours not darkened by what is see-through."""
    a = C[..., 3:] / 255; P = np.dstack([C[..., :3] * a, C[..., 3]]); s = (max(1, round(C.shape[1] * k)), max(1, round(C.shape[0] * k))); P = np.dstack([np.asarray(Image.fromarray(P[..., i].astype('f4')).resize(s, Image.LANCZOS)) for i in range(4)])
    P[..., 3] = P[..., 3].clip(0, 255); P[..., :3] = (P[..., :3] / np.maximum(P[..., 3:] / 255, 1e-3)).clip(0, 255); return P

def trust(C):
    """How far down the close-up counts: a neck cut off cleanly is not her outline."""
    y = np.where((C[..., 3] > 127).any(1))[0]; t, b = y[0], y[-1]; v = np.clip((t + (b - t) * .97 - np.arange(C.shape[0])) / max((b - t) * .09, 1), 0, 1); return np.repeat(v[:, None], C.shape[1], 1)

def misfit(T, W, F, pad=1):
    """For every place T may lie in F: the weighted squared difference, as a share of what is in T at all."""
    s = W.sum() + 1e-9; m = (T * W).sum((1, 2), keepdims=True) / s; var = (W * (T - m) ** 2).sum() + 1e-9; F = np.pad(F, ((0, 0), (T.shape[1] // 2,) * 2, (T.shape[2] // 2,) * 2)) if pad else F; f = lambda A, B: fftconvolve(A, B[::-1, ::-1], 'valid')
    return (sum(f(p * p, W) - 2 * f(p, W * t) for p, t in zip(F, T)) + (W * T * T).sum()) / var

def register(C, S, px, bottom):
    """C laid on S (both RGBA; S has px pixels per body height and her head above row `bottom`): (scale, x, y, misfit), close-up pixel (u, v) lies at (x + scale u, y + scale v)."""
    y = np.where((C[..., 3] > 127).any(1))[0]; hc = y[-1] - y[0] + 1; top = np.where((S[..., 3] > 127).any(1))[0][0]; W = trust(C); best = []
    for q, sg, scales, keep in ((.125, .8, np.geomspace(.11, .62, 60) * px / hc, 6), (.25, 1., np.linspace(-.022, .022, 7), 2), (.5, 1., np.linspace(-.012, .012, 9), 1), (1., 1.6, np.linspace(-.004, .004, 9), 1)):
        P = scaled(S, q); rows = slice(max(0, int((top - .05 * px) * q)), int(bottom * q)); F = features(P[rows], sg); found = []; tries = [(k, None) for k in scales] if not best else [(b[1] * (1 + d), b) for b in best for d in scales]; h0 = min(1., 2 * q * max(k for k, _ in tries)); C0 = scaled(C, h0) if h0 < 1 else C
        for k, b in tries:
            T = features(scaled(C0, k * q / h0), sg); w = np.asarray(Image.fromarray(W.astype('f4')).resize(T.shape[:0:-1], Image.BILINEAR)); h, wd = T.shape[1:]
            if b is None: M = misfit(T, w, F); x0, y0 = -(wd // 2), -(h // 2)
            else:                                                          # near an earlier answer only
                r = 6; x0, y0 = int(round((b[2] + (b[1] - k) * C.shape[1] / 2) * q)) - r, int(round((b[3] + (b[1] - k) * (y[0] + hc / 2)) * q - rows.start)) - r; p = 2 * r + max(h, wd); G = np.pad(F, ((0, 0), (p, p), (p, p)))[:, y0 + p:y0 + p + h + 2 * r, x0 + p:x0 + p + wd + 2 * r]
                if G.shape[1:] != (h + 2 * r, wd + 2 * r): continue
                M = misfit(T, w, G, 0)
            if M.size: j, i = np.unravel_index(M.argmin(), M.shape); found.append((float(M[j, i]), k, (x0 + i) / q, (y0 + j + rows.start) / q))
        if not found: return None
        best = []
        for c in sorted(found):                                            # the best few, each at a size of its own: in a small picture a wrong size may look right
            if len(best) < keep and all(abs(c[1] / o[1] - 1) > .02 for o in best): best.append(c)
    return best[0][1], best[0][2], best[0][3], best[0][0]

def place(C, k, x, y, box, n):
    """The close-up resampled into the square box (x0, y0, size) of the sheet, n pixels wide: (RGBA, where it says something)."""
    x0, y0, w = box; u = ((np.arange(n) + .5) * w / n + x0 - x) / k - .5; v = ((np.arange(n) + .5) * w / n + y0 - y) / k - .5; a = C[..., 3:] / 255; P = np.dstack([C[..., :3] * a, C[..., 3:]]); sg = max(0., w / n / k / 2 - .4); V, U = np.meshgrid(v, u, indexing='ij')
    R = np.dstack([nd.map_coordinates(nd.gaussian_filter(P[..., i], sg) if sg > 0 else P[..., i], [V, U], order=1, cval=0.) for i in range(4)]); R[..., :3] = (R[..., :3] / np.maximum(R[..., 3:] / 255, 1e-3)).clip(0, 255)
    return R, nd.map_coordinates(trust(C), [V, U], order=1, cval=0.)

def pieces(C, S, k, x, y, px, eye, cx, side):
    """How far (in body heights) eyes, mouth and chin, crown and the hair at the sides would each rather lie from where the whole puts them: [(name, right, up)]."""
    T0, tr = place(C, k, x, y, (0, 0, S.shape[0]), S.shape[0]); T, F = features(T0, 1.6), features(S, 1.6); d = 1 - eye; X = lambda a: cx + a * px; Y = lambda z: S.shape[0] / 2 - (z - .5) * px; out = []; r = int(.016 * px)
    B = [('the eyes', -.6, .6, eye - .16 * d, eye + .17 * d), ('mouth and chin', -.35, .35, eye - .56 * d, eye - .18 * d), ('the crown', -.8, .8, eye + .5 * d, 1.01)] + ([] if side else [('the hair on her right', -1.1, -.45, eye - .3 * d, eye + .5 * d), ('the hair on her left', .45, 1.1, eye - .3 * d, eye + .5 * d)])
    if side: B[0] = ('the eye', -.12, .75, eye - .16 * d, eye + .17 * d); B[1] = ('mouth and chin', -.12, .6, eye - .56 * d, eye - .18 * d); B[2] = ('the crown', 0, 1.7, eye + .5 * d, 1.01)
    for n, a, b, z0, z1 in B:
        s = (slice(int(Y(z1)), int(Y(z0))), slice(int(X(a * d)), int(X(b * d)))); t, w = T[(slice(None), *s)], tr[s]; G = F[:, s[0].start - r:s[0].stop + r, s[1].start - r:s[1].stop + r]
        if w.mean() < .5 or G.shape[1] != t.shape[1] + 2 * r: continue
        f = lambda A, B: fftconvolve(A, B[::-1, ::-1], 'valid'); M = sum(f(g * g, w) - 2 * f(g, w * p) for g, p in zip(G, t)); j, i = np.unravel_index(M.argmin(), M.shape); out.append((n, (i - r) / px, (r - j) / px))
    return out
