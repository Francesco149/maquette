"""Paint that no measured view shows. Front, side and back are compared with the drawings; what they do not show, or only edge-on, could be painted anyhow: a line that is the outline in front is a black zigzag from below,
a shadow painted at full strength where the front cannot look is a stain at three-quarter. The surface becomes a cloud of points with the colours of the texture; every point knows from which views it is seen. What only the
turning views show is held against the drawings: bare skin has the tones skin is drawn with, one step down for a cast shadow, and no ink.  gates.py calls faults(); the mesh comes from inspect_mesh.py (out/check/mesh.npz)."""
import fnmatch, os
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
SKIN = ('face', 'mouth_lips', 'body', 'hand.*'); MEASURED = {'front': (0, 0), 'side': (90, 0), 'back': (180, 0)}
EDGE = .6                                                             # facing a camera less than this, a stroke is drawn out over the surface
ROUND = [(i * 30, 0) for i in range(12)] + [(35, 35), (-35, -20), (30, -28), (-30, -28)]

bare = lambda name: any(fnmatch.fnmatch(name, n) for n in SKIN)      # on cloth a fold line that shows on both sides is a remark (build says NOTE), on skin it is a stain
def axes(az, el): a, e = np.radians([az, el]); r = np.array([np.cos(a), np.sin(a), 0]); d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]); return r, np.cross(d, r), d
class Cloud:
    def __init__(s, ws, step):
        D = np.load(ws + '/out/check/mesh.npz'); v, t, uv = D['v'].astype(float), D['t'], D['uv']; s.names, s.mats, s.step, s.known = list(D['names']), D['mats'], step, {}; e = [v[t[:, i]] - v[t[:, i - 1]] for i in range(3)]; n = np.cross(e[1], e[2]); a = np.linalg.norm(n, axis=1) / 2
        k = np.ceil(1.6 * a / step ** 2 + np.max([np.linalg.norm(x, axis=1) for x in e], 0) / step).astype(int); i = np.repeat(np.arange(len(t)), k); j = np.arange(len(i)) - np.repeat(np.cumsum(k) - k, k); q = np.stack([(.5 + j * .7548776662) % 1, (.5 + j * .5698402910) % 1], 1); o = q.sum(1) > 1; q[o] = 1 - q[o]
        w = np.c_[1 - q.sum(1), q]; s.P = np.einsum('nk,nkj->nj', w, v[t[i]]); s.N = (n / np.maximum(2 * a, 1e-15)[:, None])[i]; s.part = D['part'][i]; s.area = (a / k)[i]; x = np.einsum('nk,nkj->nj', w, uv[i]); s.C = np.full((len(i), 3), 128, 'u1')
        for m in np.unique(s.mats):
            f = f'{ws}/out/tex_{m}.png'
            if not os.path.exists(f): continue
            I = np.asarray(Image.open(f).convert('RGB')); h, b = I.shape[:2]; q = np.isin(s.part, np.flatnonzero(s.mats == m)); s.C[q] = I[np.clip(((1 - x[q, 1]) * h).astype(int), 0, h - 1), np.clip((x[q, 0] * b).astype(int), 0, b - 1)]
    def seen(s, az, el):
        """From this side: how squarely each point faces the camera, 0 where something else is in front."""
        if (az, el) in s.known: return s.known[az, el]                 # the same seventeen views are asked for again and again
        r, u, d = axes(az, el); px = 1.6 * s.step; x, y, z = s.P @ r, s.P @ u, s.P @ d; i = ((x - x.min()) / px).astype(int); k = ((y - y.min()) / px).astype(int) * (i.max() + 1) + i; top = np.full(k.max() + 1, -9.); np.maximum.at(top, k, z); c = abs(s.N @ d)
        s.known[az, el] = np.where(z > top[k] - px * (1.2 + 2 * np.sqrt(1 - np.minimum(c, 1) ** 2) / np.maximum(c, .25)), c, 0); return s.known[az, el]

def flat(I, X):                                                        # the drawing's areas of one colour, without its lines
    g = lambda c: nd.gaussian_gradient_magnitude(X[..., c], 1.); return nd.binary_erosion((np.hypot(g(0), g(2)) < 2.5) & (I[..., 3] > 250))

def faults(ws, T, lab, rgba, face='face', meant=(), step=None):
    """(the cloud, the stains and lines on bare skin that only the turning views show, worst first, which points they are). area: ten-thousandths of her height squared."""
    S = Cloud(ws, step or (.0012 if T.get('kind') == 'full' else .0016)); U, I = np.unique(S.C, axis=0, return_inverse=True); L = lab(U.astype(float))[I.ravel()]; W = T['face_focus'][3]; fp = S.names.index(face) if face in S.names else -1
    see = {v: S.seen(*a) for v, a in MEASURED.items() if os.path.exists(f'{ws}/ref/{v}.png')}; best = np.max(list(see.values()), 0); q = (S.part == fp) & (best > .5)
    if not q.any(): return S, [], q
    h = np.unique(np.round(L[q] / 4), axis=0, return_inverse=True)[1].ravel(); base = np.median(L[q][h == np.bincount(h).argmax()], 0); near = np.linalg.norm(L - base, axis=1) < 14; tones = []; skin = np.zeros(len(L), bool)
    for p, name in enumerate(S.names):
        q = S.part == p; k = q & (best > .5)
        if not bare(name) and p != fp or not k.any() or near[k].mean() < .3: continue
        skin |= q
        for v, c in see.items():
            R = rgba(f'{ws}/ref/{v}.png', 1024); X = lab(R); r = axes(*MEASURED[v])[0]; k = q & (c > .5); i = np.round(511.5 + S.P[k] @ r * 819.2).astype(int).clip(0, 1023); j = np.round(511.5 - (S.P[k][:, 2] - .5) * 819.2).astype(int).clip(0, 1023); ij = np.unique(j * 1024 + i); tones.append(X.reshape(-1, 3)[ij][flat(R, X).ravel()[ij]])
    if not tones: return S, [], skin
    X = np.vstack(tones); X = X[(X[:, 0] > .42 * base[0]) & (X[:, 0] < base[0] - 6)]; n = np.convolve(np.bincount(X[:, 0].astype(int), minlength=101), np.ones(5), 'same'); deep = min(np.flatnonzero(n > 25).min() if (n > 25).any() else 99, base[0] - 14) - 6      # the darkest tone skin is drawn with, and a little
    dark = skin & (L[:, 0] < deep); hid = dark & (best < EDGE); i = np.flatnonzero(hid); hid[i] = np.max([S.seen(*a)[i] for a in ROUND], 0) > .15; i = np.flatnonzero(hid)
    if not len(i): return S, [], hid
    P = S.P[i]; away = lambda q, r: cKDTree(S.P[q]).query(P, distance_upper_bound=r)[0] > r if q.any() else np.ones(len(P), bool); mat = S.mats[S.part]; ok = away(np.isin(mat, ('eye', 'mouth')) & ~skin & (see.get('front', best) > .3), .08 * W)      # lash, socket and mouth have their own checks
    q = (best > EDGE) & dark; d, k = cKDTree(S.P[q] * (-1, 1, 1)).query(P, distance_upper_bound=.004) if q.any() else (np.full(len(P), 9.), 0); ok &= d > .004                                                      # drawn on the other side of her
    r = .035 * W; D = S.P[dark]; full = np.array(cKDTree(D).query_ball_point(P, r, return_length=True)) * np.median(S.area[dark]) / (np.pi * r * r)
    hair = mat == 'hair'; H, n = np.unique(np.round(L[hair] / 6), axis=0, return_counts=True); H = H[n > .02 * n.sum()] * 6
    if len(H): ok &= ~((cKDTree(H).query(L[i])[0] < 9) & ~away(hair, .12 * W) & (full > .6))                                                                # the scalp and the shade between the locks, painted as hair; a line is no scalp
    for x, y, z, r_ in meant: ok &= np.linalg.norm(P - (x, y, z), axis=1) > r_
    hid[i[~ok]] = 0; i = i[ok]
    if not len(i): return S, [], hid
    g = np.floor((S.P[i] - S.P[i].min(0)) / (2.5 * S.step)).astype(int); vol = np.zeros(g.max(0) + 1, bool); vol[tuple(g.T)] = 1; lb = nd.label(vol, np.ones((3, 3, 3)))[0][tuple(g.T)]; out = []
    for l in np.unique(lb):
        m = i[lb == l]; a = S.area[m].sum() * 1e4; c = np.median(S.C[m], 0).astype(int); out.append(dict(part=S.names[np.bincount(S.part[m]).argmax()], area=round(float(a), 2), at=S.P[m].mean(0).round(3).tolist(), rgb='#%02x%02x%02x' % tuple(c), L=round(float(np.median(L[m, 0]))), drawn=round(float(deep)), pts=m))
    return S, sorted(out, key=lambda f: -f['area']), hid

def robbed(ws, S, twice):
    """Of the texels two places wanted in different colours (paint.py): what of the places that lost can be seen from anywhere, [(ten-thousandths of her height squared, by how strong it is, what paint.py said)]."""
    f = ws + '/out/twice.npz'
    if not twice or not os.path.exists(f): return []
    Z = np.load(f); out = []; top = None
    for t in twice:
        q = np.flatnonzero(S.part == S.names.index(t['part'])) if t['part'] in S.names else []
        if not len(q): continue
        top = np.max([S.seen(*a) for a in ROUND], 0) if top is None else top; L = Z[t['part']]; out.append((round(float(L[top[q[cKDTree(S.P[q]).query(L[:, :3])[1]]] > .15, 3].sum() * 1e4), 2), t))
    return sorted(out, key=lambda t: -t[0])

def mark(I, S, pts, view, focus):
    """The points in red on a square picture of shots.py: view (azimuth, elevation), focus (x, y, z, width)."""
    r, u, _ = axes(*view); n = len(I); P = S.P[pts[S.seen(*view)[pts] > 0]] - focus[:3]; i, j = (n / 2 + P @ r / focus[3] * n).astype(int), (n / 2 - P @ u / focus[3] * n).astype(int); I = I.copy(); w = max(1, round(S.step * n / focus[3])); M = np.zeros((n + 2 * w, n + 2 * w), bool); ok = (i >= 0) & (j >= 0) & (i < n) & (j < n)
    for a in range(w + 1):
        for b in range(w + 1): M[j[ok] + a, i[ok] + b] = 1
    I[M[:n, :n]] = (255, 30, 30); return I
