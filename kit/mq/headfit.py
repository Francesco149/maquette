# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "scipy", "opencv-python-headless"]
# ///
"""Her head against every picture of it: the three-quarter and side drawings and the frames of a film in which she turns (./mq.sh head).   headfit.py WORKSPACE [FILM.mp4[:CAMS.json] ...]
From the front one reads where eyes, mouth and jaw lie, never how deep. Turned by an angle, a place of the face moves aside by its depth times the sine of it: so every turned picture says how deep eyes, mouth and cheek lie, and one line of numbers
makes them so, held inside what a face can be (faceform.py). The model (out/check/mesh.npz, after ./mq.sh check) is drawn as seen from anywhere, laid over the picture by its own lines (lids, irises, mouth, the outline of cheek and jaw), and what is left over sideways is depth. Front and height stay the front drawing's.
A film drifts and flatters: a frame that does not fit is dropped, the middle of many frames counts, and a drawing outweighs them.
Lengths in half face widths W, heights 0 chin, 1 eye line, as in faceform.py. Out: out/look_head.jpg (worst first), out/head.json, and the line for model.py."""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import cv2, numpy as np
cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import faceform, unseen
AN = np.array([0, .2, .45, .7, 1.]); HN = np.array([.05, .3, .55, .8, 1.05, 1.4]); NC = len(AN) * len(HN)      # where the correction has numbers

def hat(v, N):
    """How much each node of N counts at v (linear between them)."""
    v = np.clip(v, N[0], N[-1]); i = np.clip(np.searchsorted(N, v, 'right') - 1, 0, len(N) - 2); t = (v - N[i]) / (N[i + 1] - N[i]); B = np.zeros((len(v), len(N))); k = np.arange(len(v)); B[k, i] = 1 - t; B[k, i + 1] += t; return B
def basis(a, h): A, H = hat(np.abs(a), AN), hat(h, HN); return (H[:, :, None] * A[:, None]).reshape(len(A), -1)
def labf(I): return cv2.cvtColor(I.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)

class Head:
    """The surface from the chin up as a cloud of coloured points, and what of it is face."""
    def __init__(s, ws, B, res=84):
        W, c, H = B['W'], B['chin'], B['H']; s.res = res; S = unseen.Cloud(ws, W / res); mat = S.mats[S.part]; names = np.array(S.names); k = np.flatnonzero((S.P[:, 2] > c - .5 * W) & (S.P[:, 2] < c + (3 if res > 60 else 2) * H) & (S.P[:, 1] < B['ny'] + 1.7 * W) & (abs(S.P[:, 0]) < 1.7 * W)); k = k[np.unique(np.c_[np.round(S.P[k] / W * np.where(np.isin(S.mats, ('face', 'eye', 'mouth'))[S.part[k]], res, .65 * res)[:, None]), S.part[k]].astype(int) @ (1 << np.array([0, 13, 26, 39])), return_index=True)[1]]; s.P, s.C = S.P[k], S.C[k]; part = S.part[k]
        own = np.isin(S.mats, ('face', 'eye', 'mouth')) & np.array([not n.startswith(('hair', 'ear')) for n in names]); s.own = own[part]; f = s.P[part == list(names).index(B['part'])]; s.W, s.H, s.chin = W, H, c; s.cx = (f[:, 0].min() + f[:, 0].max()) / 2; s.ny = B['ny']
        s.at = np.array([s.cx, s.ny + .8 * W, c + H]); s.L = labf(s.C[None, :, ::-1])[0]; s.a = (s.P[:, 0] - s.cx) / W; s.h = (s.P[:, 2] - c) / H; s.eye = np.isin(mat[k], ('eye',)); s.fly = fly = np.array([n.startswith(('brow', 'crease')) for n in names])[part]; s.acts = s.own & (fly | np.array([n.startswith(('mouth', 'fang')) for n in names])[part] | (abs(s.a) < .6) & (s.h < .66) & (s.h > .22))      # what a face in a film does not keep still
        s.part = B['part']; s.B = s.fade(s.P).astype(np.float32)
        s.iris = {}; skin = np.median(s.L[s.own & ~s.eye & (s.h < .9)], 0); nm = np.array([n.startswith('iris') for n in names])[part]
        for g in (1, -1):                                                  # her irises, as the front shows them: middle, colours
            i = np.flatnonzero(nm & (s.a * g > 0))
            if len(i) < 9: continue
            D, _ = draw(s, s.P, np.array([0, 0, 0, res / W, 1.2 * res, 1.2 * res]), (int(2.4 * res),) * 2); u = np.unique(D[D >= 0]); u = u[nm[u] & (s.a[u] * g > 0)]
            if len(u) < 9: u = i
            q, n = np.unique(np.round(s.L[u] / 9), axis=0, return_counts=True); q = q[n > .06 * n.sum()] * 9; q = q[(np.linalg.norm(q - skin, axis=1) > 24) & (q[:, 0] > 22) & (np.hypot(q[:, 1], q[:, 2]) > 14)]
            if len(q): s.iris[g] = (int(u[np.linalg.norm(s.P[u] - s.P[u].mean(0), axis=1).argmin()]), q, len(u) / res ** 2)      # neither the pupil nor the white
    def fade(s, P):
        """How much each number of the correction moves each point: hair before the face goes along with it, the back of the head and the neck do not."""
        h = (P[:, 2] - s.chin) / s.H; t = np.clip((P[:, 1] - s.ny) / s.W, 0, 2); return basis((P[:, 0] - s.cx) / s.W, h) * (np.clip((1.25 - t) / .5, 0, 1) * np.clip((2.1 - h) / .6, 0, 1) * np.clip((h + .5) / .4, 0, 1))[:, None]
    def bare(s):
        """The same without hair and hat."""
        if not hasattr(s, 'bald'): s.bald = b = object.__new__(Head); b.__dict__.update(s.__dict__); b.naked = 1; m = np.cumsum(s.own) - 1; [setattr(b, k, getattr(s, k)[s.own]) for k in ('P', 'C', 'L', 'a', 'h', 'eye', 'acts', 'fly', 'B', 'own')]; b.iris = {g: (int(m[i]), C, a) for g, (i, C, a) in s.iris.items()}
        return s.bald
    def bent(s, c): P = s.P.copy(); P[:, 1] += s.W * (s.B @ c); return P

def project(P, at, q):
    """q: yaw, pitch, roll in degrees, pixels per unit, x, y. Pixel places (y down) and how near."""
    r, u, d = unseen.axes(q[0], q[1]); X = P - at; a = np.radians(q[2]); x, y = X @ r, X @ u; return np.stack([q[3] * (np.cos(a) * x - np.sin(a) * y) + q[4], -q[3] * (np.sin(a) * x + np.cos(a) * y) + q[5]], 1), X @ d
def draw(H, P, q, hw):
    """The index of the point every pixel shows, -1 for none, and its nearness."""
    p, z = project(P, H.at, q); i = np.floor(p).astype(int); h, w = hw; I = np.full(h * w, -1); o = np.argsort(z)
    for dx, dy in ((1, 1), (1, 0), (0, 1), (0, 0)):
        x, y = i[o, 0] + dx, i[o, 1] + dy; k = (x >= 0) & (y >= 0) & (x < w) & (y < h); n = np.full(h * w, -1); n[y[k] * w + x[k]] = o[k]; I = np.where((n >= 0) & ((I < 0) | (z[n] > z[I] + .01 * H.W)), n, I)
    I = I.reshape(h, w); Z = np.where(I >= 0, z[I], -9.)
    for a, b in ((1, 0), (0, 1)):                                          # a gap between the points, through which one sees what lies behind
        p1, p2 = np.roll(I, (a, b), (0, 1)), np.roll(I, (-a, -b), (0, 1)); z1, z2 = np.where(p1 >= 0, z[p1], -9.), np.where(p2 >= 0, z[p2], -9.); k = np.minimum(z1, z2) > Z + .04 * H.W; I = np.where(k, p1, I); Z = np.where(k, z1, Z)
    return I, Z

def lines(H, P, q, hw):
    """The places on the drawn model a picture can be held against: pixel, normal, colour on both sides, the point it belongs to; rim: the face's outline, behind which something else begins."""
    I, Z = draw(H, P, q, hw); on = I >= 0; own = on & H.own[I]; L = np.where(on[..., None], H.L[I], np.array([60., 0, 0], 'f4')).astype('f4'); G = cv2.GaussianBlur(L, (0, 0), .8); gx, gy = cv2.Sobel(G, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(G, cv2.CV_32F, 0, 1) / 8; m = np.sqrt((gx ** 2 + gy ** 2).sum(-1))
    k = np.abs(gx).sum(-1) + np.abs(gy).sum(-1); s = np.argmax(np.abs(gx) + np.abs(gy), -1)[..., None]; nx, ny = np.take_along_axis(gx, s, -1)[..., 0], np.take_along_axis(gy, s, -1)[..., 0]; l = np.hypot(nx, ny) + 1e-6; nx, ny = nx / l, ny / l
    solid = cv2.erode(own.astype('u1'), np.ones((3, 3), 'u1')) > 0; Y, X = np.mgrid[:hw[0], :hw[1]]; at = lambda M, d: M[np.clip(np.rint(Y + ny * d), 0, hw[0] - 1).astype(int), np.clip(np.rint(X + nx * d), 0, hw[1] - 1).astype(int)]
    inner = solid & (m > 5) & (m >= at(m, 1)) & (m >= at(m, -1)); y, x = np.nonzero(inner); A = [np.stack([x, y], 1) + .5, np.stack([nx[y, x], ny[y, x]], 1), at(L, 2)[y, x], at(L, -2)[y, x], I[y, x], np.zeros(len(x), bool)]
    M = cv2.GaussianBlur(own.astype('f4'), (0, 0), 1.2); rx, ry = -cv2.Sobel(M, cv2.CV_32F, 1, 0), -cv2.Sobel(M, cv2.CV_32F, 0, 1); l = np.hypot(rx, ry) + 1e-6; rx, ry = rx / l, ry / l; edge = own & (cv2.erode(own.astype('u1'), np.ones((3, 3), 'u1')) == 0)      # outwards
    f = lambda M, d: M[np.clip(np.rint(Y + ry * d), 0, hw[0] - 1).astype(int), np.clip(np.rint(X + rx * d), 0, hw[1] - 1).astype(int)]; out = f(Z, 2.5); hh = np.where(on, H.h[I], 9); rim = edge & (out < Z - .05 * H.W) & ~f(own, 2.5) & (hh > .02) & (hh < 1.12) & (np.abs(L - f(L, -2)).sum(-1) < 25); y, x = np.nonzero(rim)
    B = [np.stack([x, y], 1) + .5 + .5 * np.stack([rx[y, x], ry[y, x]], 1), np.stack([rx[y, x], ry[y, x]], 1), L[y, x], f(L, -2)[y, x], I[y, x], np.ones(len(x), bool)]; return [np.concatenate(v) for v in zip(A, B)], (I, Z)

def meet(E, F, reach):
    """For each of the lines: how far along its normal the picture F (Lab) has the same change of colour, and how sure (0: not there)."""
    p, n, cp, cm, _, rim = E; t = np.arange(-reach, reach + .01, .5); s = lambda d: np.stack([cv2.remap(F[..., i], (p[:, :1] - .5 + n[:, :1] * (t + d)).astype('f4'), (p[:, 1:] - .5 + n[:, 1:] * (t + d)).astype('f4'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in range(3)], -1)
    out, ins = s(1.8), s(-1.8); w = np.array([.6, 1, 1]); d = lambda a, b: np.sqrt((((a - b) * w) ** 2).sum(-1)); step = d(out, ins); need = np.minimum(d(cp, cm), 40)[:, None]
    cost = d(ins, cm[:, None]) + np.where(rim[:, None], np.maximum(0, 14 - step) * 2, d(out, cp[:, None]) + np.maximum(0, .5 * need - step)) + 1.2 * np.abs(t) / max(reach, 1) * 6; k = cost.argmin(1); i = np.arange(len(k)); lim = np.where(rim, 16, .55 * need[:, 0] + 14); ok = (cost[i, k] < lim) & (k > 0) & (k < len(t) - 1)
    a, b, c = cost[i, np.maximum(k - 1, 0)], cost[i, k], cost[i, np.minimum(k + 1, len(t) - 1)]; sub = np.clip((a - c) / (2 * (a - 2 * b + c) + 1e-6), -.5, .5) * .5; return t[k] + sub, np.where(ok, 1 - cost[i, k] / lim, 0)

def irises(H, P, q, F):
    """Where the picture has her irises, near where the model's would be, seen or hidden: {her side: (pixel, the point)}. They say how far a head is turned when hair or a wrong cheek hides the far eye of the model."""
    out = {}
    if abs(q[0]) > 68: return out                                          # from the side a slip of an iris is anything
    px = H.W * q[3]; at = {g: project(P[None, i], H.at, q)[0][0] for g, (i, _, _) in H.iris.items()}; Y, X = np.mgrid[:F.shape[0], :F.shape[1]] + .5
    for g, (i, C, area) in H.iris.items():
        d = np.hypot(X - at[g][0], Y - at[g][1]); near = d < .42 * px
        if -g in at: near &= d < np.hypot(X - at[-g][0], Y - at[-g][1])
        if not near.any(): continue
        m = np.zeros(F.shape[:2], 'u1'); f = F[near]; c = np.hypot(f[:, 1], f[:, 2]); m[near] = (f[:, 1:] @ C[:, 1:].T > .965 * c[:, None] * np.hypot(C[:, 1], C[:, 2])).any(1) & (c > .5 * np.hypot(C[:, 1], C[:, 2]).max()) & (f[:, 0] > 22);      # by hue: a film's light is another
        n, _, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), 'u1')))
        if n < 2: continue
        k = 1 + int(st[1:, 4].argmax()); a = st[k, 4] / px ** 2 / area
        if a > .08 and max(st[k, 2:4]) < .7 * px: out[g] = (ce[k] + .5, i)
    return out

def skin_ends(E, F, reach, k):
    """Where nothing covers the face its outline needs no guess: from the model's outline (the lines k) outwards as long as the picture is skin, or inwards until it is."""
    p, n, _, cm, _, _ = [e[k] for e in E]; t = np.arange(-reach, reach + .01, .5); at = lambda d: np.stack([cv2.remap(F[..., i], (p[:, :1] - .5 + n[:, :1] * d).astype('f4'), (p[:, 1:] - .5 + n[:, 1:] * d).astype('f4'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in range(3)], -1)
    on = np.linalg.norm(at(t[None]) - np.median(cm, 0), axis=-1) < 13; m = len(t) // 2; go = np.argmin(np.c_[on[:, m:], np.zeros(len(p), bool)], 1); back = np.argmax(np.c_[on[:, m::-1], np.ones(len(p), bool)], 1); out = on[:, m]; return np.where(out, go, -back) * .5, np.where(out, go < len(t) - m, back < m + 1).astype(float)

def rows(H, P, q, hw, F, reach, cap=900, film=False):
    """The linear equations of one picture: d(pose) and d(field) against what is left over, in pixels."""
    eye = irises(H, P, q, F); E, _ = lines(H, P, q, hw); E = [e[(~H.acts[E[4]] | E[5]) if film else ~H.fly[E[4]]] for e in E]; n = len(E[0])
    if n > cap: r = E[5]; k = np.zeros(n, bool); k[np.flatnonzero(r)] = 1; j = np.flatnonzero(~r); k[j[np.linspace(0, len(j) - 1, min(cap, len(j))).astype(int)]] = 1; E = [e[k] for e in E]
    if not len(E[0]): return None
    r, w = meet(E, F, reach)
    if hasattr(H, 'naked') and E[5].any():
        k = E[5] & ((H.a[E[4]] * q[0] < 0) | (abs(q[0]) < 12) | (abs(H.a[E[4]]) < .12)) & (H.B[E[4]].sum(1) > .5); w[E[5]] = 0      # not the near jaw, which rises to an ear the drawing hides
        if k.any(): r[k], w[k] = skin_ends(E, F, .35 * H.W * q[3], k)
    elif hasattr(H, 'hid'): w[E[5]] = 0                                    # a lock before the far cheek looks like its outline; the bald film knows better
    for c, i in eye.values():                                              # as much as sixty places on lines; in a film she may look aside
        for n in ((1., 0.), (0., 1.)): p = project(P[None, i], H.at, q)[0][0]; E = [np.concatenate([e, np.array([x], e.dtype).reshape((1,) + e.shape[1:])]) for e, x in zip(E, (p, n, H.L[i], H.L[i], i, False))]; r = np.r_[r, (c - p) @ n]; w = np.r_[w, (20. if film and len(eye) < 2 else 60.) * max(w.sum(), 1) / max(len(w), 1) / .6]
    X = P[E[4]]; p0, _ = project(X, H.at, q); J = np.zeros((len(r), 6))
    for i, d in enumerate((.5, .5, .5, q[3] * .004, 1, 1)): e = q.copy(); e[i] += d; J[:, i] = ((project(X, H.at, e)[0] - p0) * E[1]).sum(1) / d
    X1 = X.copy(); X1[:, 1] += .05 * H.W; dy = ((project(X1, H.at, q)[0] - p0) * E[1]).sum(1) / .05; return J, dy[:, None] * H.B[E[4]], r, w, E

DRAWN, FILMED = np.array([4, 2, 2, .02, .06, .06]), np.array([25, 25, 25, .04, 1, 1])      # how far a pose may be from where it is thought to be: degrees, share of the size, W
def pull(q, far, W): return 1.3e-5 / (far * np.array([1, 1, 1, q[3], W * q[3], W * q[3]])) ** 2      # as strong as thirty places seen to a fiftieth of W

def pose(H, P, q, F, far=FILMED, steps=(.2, .16, .12, .1, .08, .06, .06), film=False):
    """The model laid over the picture, its form left alone: (pose, the share of its lines the picture has, what is left over in W)."""
    q = np.array(q, float); q0 = q.copy(); hw = F.shape[:2]; S = pull(q, far, H.W); good, off = 0, 9.
    for st in (*steps, .06):
        px = H.W * q[3]; R = rows(H, P, q, hw, F, max(2.5, st * px), 500, film)
        if R is None: return q, 0, 9.
        J, _, r, w, E = R; k = w <= 1; seen = len(irises(H, P, q, F)); good = float((w[k] > 0).mean()) * (1. if not H.iris or seen >= (len(H.iris) if film else 1) or not film and abs(q[0]) > 65 else .5); off = float(np.median(np.abs(r[k & (w > 0)])) / px) if (w[k] > 0).any() else 9.
        if not good: return q, 0, 9.
        w = np.where(k, w / (1 + (r / px / .06) ** 2), w); w = w / w.sum(); J = J / px; r = r / px; Jw = J * w[:, None]; d = np.linalg.solve(Jw.T @ J + np.diag(S + 1e-7), Jw.T @ r - S * (q - q0)); q = q + d * min(1, 12 / max(abs(d[:3]).max(), 1e-6))
    return q, good, off

def find(H, I, v, at, yaws, el=None):
    """Where she stands in a film's first frame: near the pixel `at`, turned by about the camera's angle. Her face is drawn small and sought by its colours."""
    k = 18 / (H.W * v['px']); F = labf(cv2.resize(I, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)); best = (9e9, None); F = cv2.copyMakeBorder(F, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
    for y in yaws:
        for e in ((v['el'] if el is None else el) + d for d in (-9, 9)):
            for a in (-10, 0, 10):
                D, _ = draw(H, H.P, np.array([y, e, a, 18 / H.W, 50., 50.]), (100, 100)); on = D >= 0; b, a_ = np.nonzero(on & H.own[D])
                if len(b) < 60: continue
                c = np.s_[b.min():b.max() + 1, a_.min():a_.max() + 1]; T = H.L[D][c].astype('f4'); M = np.repeat((on[c] * (.3 + .7 * H.own[D][c] + H.eye[D][c]))[..., None], 3, 2).astype('f4')
                if T.shape[0] >= F.shape[0] or T.shape[1] >= F.shape[1]: continue
                R = cv2.matchTemplate(F, T, cv2.TM_SQDIFF, mask=M) / (M ** 2).sum(); x = (np.arange(R.shape[1]) - 40 + 50 - c[1].start) / k; z = (np.arange(R.shape[0]) - 40 + 50 - c[0].start) / k; R = R * (1 + ((x - at[0]) ** 2 + (z[:, None] - at[1]) ** 2) / (1.2 * H.W * v['px']) ** 2)
                j, i = np.unravel_index(np.nan_to_num(R, nan=1e9).argmin(), R.shape)
                if R[j, i] < best[0]: best = (R[j, i], np.array([y, e, a, v['px'], x[i], z[j]]))
    return best[1]

def rims(H, P, E):
    """The far outline of cheek and jaw where a drawing shows it (lean.py): how far each height of it is still off, in W, and what moves it."""
    k = np.flatnonzero(H.own & ~H.eye & ~H.fly & (H.h < 1)); X = P[k]; r = unseen.axes(E['yaw'], 0)[0]; u = -((X[:, 0] - H.cx) * r[0] + (X[:, 1] - H.ny - .25 * H.W) * r[1]) / H.W; J, o = [], []
    for h, w in zip(E['h'], E['want']):
        i = np.flatnonzero(abs(H.h[k] - h) < .035)
        if len(i): i = i[u[i].argmax()]; J.append(-r[1] * H.B[k[i]]); o.append(w - u[i])
    return np.array(J).reshape(-1, NC), np.array(o)

def solve(H, V, c, rounds=10, sm=.15, small=.3, cap=.25):
    """One head for all pictures V (dicts: F picture in Lab, q pose, q0 where it is thought to be, far how far from there, weight): the field c, the poses beside it."""
    A2 = []                                                            # the field is smooth: neighbours change alike
    I = np.arange(NC).reshape(len(HN), len(AN))
    for M in (I, I.T):
        for j, r in enumerate(M):
            for a, b, d in zip(r, r[1:], r[2:]): e = np.zeros(NC); e[[a, b, d]] = np.array([1, -2, 1]) * (2.5 if M is I and HN[j] in (.8, 1.05) else 1); A2.append(e)      # an eye is flat
            for a, b in zip(r, r[1:]): e = np.zeros(NC); e[[a, b]] = -.3, .3; A2.append(e)
    for r in I: e = np.zeros(NC); e[r[:2]] = 3, -3; A2.append(e)            # and no ridge runs down the middle
    A2 = np.array(A2); tot = sum(v['weight'] for v in V); R0 = A2.T @ A2 * 1.3e-5 / sm ** 2 + np.eye(NC) * 1.3e-5 / small ** 2; R0[I[-1], I[-1]] += 1.3e-5 / .05 ** 2; nose = basis(np.zeros(1), np.array([.6]))[0]; R0 += np.outer(nose, nose) * 10
    base = c * 0.
    for it in range(rounds):
        if it and it % 5 == 0: base = c                                    # smooth is asked of each step, not of the whole way: else a third of it is never gone
        P = H.bent(c); N = R0 * tot * 1.; g = -R0 @ (c - base) * tot; back = []
        for v in V:
            G = H.bare() if v.get('bare') else H; q = v['q']; R = rows(G, G.bent(c) if v.get('bare') else P, q, v['F'].shape[:2], v['F'], max(2.5, (.22, .2, .16, .14, .12, .1, .08)[min(it, 6)] * H.W * q[3]), film=v['src'] == 'film')
            if R is None: back.append(None); continue
            J, D, r, w, E = R; px = H.W * q[3]; r = r / px; J = J / px; D = D / px; w = np.where(w <= 1, w / (1 + (r / max(.06, .2 - .025 * it)) ** 2), w); u, m = w[E[5]].sum(), w[~E[5]].sum(); w = np.where(E[5], np.clip(.6 * m / max(u, 1e-6), 1, 8), 1) * w; w *= v['weight'] / max(w.sum(), 1e-6) 
            S = pull(q, v['far'], H.W) * v['weight']; Jw = J * w[:, None]; Q = np.linalg.inv(Jw.T @ J + np.diag(S + 1e-7)); b = Jw.T @ r - S * (q - v['q0']); X = Jw.T @ D; N = N + (D * w[:, None]).T @ D - X.T @ Q @ X; g = g + (D * w[:, None]).T @ r - X.T @ Q @ b; back.append((Q, b, X))
        d = np.linalg.solve(N, g); d = np.clip(c + d, -cap, cap) - c; c = c + d
        for v, b in zip(V, back):
            if b: v['q'] = v['q'] + b[0] @ (b[1] - b[2] @ d)
    return c

def polish(H, c, rim, ok):
    """Cheek and jaw brought to the far outline the drawings show (rims): the softest pull that does it, from c or from nothing, as far as ok(field) lets it. The middle line is the side drawing's and stays."""
    off = lambda c: float(np.sqrt(np.mean(np.concatenate([rims(H, H.bent(c), E)[1] for E in rim]).clip(-.3, .3) ** 2))); I = np.arange(NC).reshape(len(HN), len(AN)); best = min(((off(x), i, x) for i, x in enumerate((c * 0, c)) if not i or ok(x)), key=lambda t: t[:2])[::2]; D = []
    for M in (I, I.T):
        for r in M:
            for i, j, k in zip(r, r[1:], r[2:]): e = np.zeros(NC); e[[i, j, k]] = 1, -2, 1; D.append(e)
    for r in I: e = np.zeros(NC); e[r[:2]] = 8, -8; D.append(e)          # and no ridge runs down the middle
    D = np.array(D); D = D.T @ D; still = np.zeros(NC); still[I[:, 0]] = 9; still[I[4:]] += .3      # the middle line and the eyes are not asked
    for sm, c in ((a, b) for b in (c, c * 0) for a in (.004, .02, .08, .3)):
        d = c.copy()
        for _ in range(10):
            Q = [rims(H, H.bent(d), E) for E in rim]; J, o = np.vstack([a for a, _ in Q]), np.concatenate([b for _, b in Q]).clip(-.2, .2); new = np.clip(d + .6 * np.linalg.solve(J.T @ J / len(o) + sm * D + np.diag(still + 1e-3), J.T @ o / len(o) - sm * D @ (d - c)), -.35, .35)
            t = next((t for t in (1, .6, .3) if ok(d + t * (new - d))), 0)
            if not t: break
            d = d + t * (new - d)
            if off(d) < best[0] - .003: best = (off(d), d)
    return best[1]

def left(H, c, v):
    """What is still off in one picture, in W, by place: {place: (how far to the side the picture has it, how many points)}."""
    H = H.bare() if v.get('bare') else H; P = H.bent(c); q = v['q']; R = rows(H, P, q, v['F'].shape[:2], v['F'], max(3, .3 * H.W * q[3]), film=v['src'] == 'film')
    if R is None: return {}
    _, _, r, w, E = R; w = np.where(w > 1, 0, w); a, h = H.a[E[4]], H.h[E[4]]; far = -np.sign(q[0]) if q[0] else 1; out = {}
    for n, k in (('far eye', ~E[5] & H.eye[E[4]] & (a * far > .1)), ('near eye', ~E[5] & H.eye[E[4]] & (a * far < -.1)), ('mouth', ~E[5] & (h > .3) & (h < .62) & (abs(a) < .5)), ('far cheek', E[5] & (h > .35) & (h < .9) & (a * far > 0)), ('far jaw', E[5] & (h <= .35) & (a * far > 0)), ('profile', E[5] & (abs(a) < .12))):
        k = k & (w > 0) & (np.abs(E[1][:, 0]) > .5)
        if k.sum() > 5: out[n] = (round(float(np.median(r[k] * np.sign(E[1][k, 0]))) / (H.W * q[3]) * far * -1, 3), int(k.sum()))      # + towards the far side of the picture
    return out

def close(I, q, W, r=1.75):
    """Only the head of a picture, and the pose in it: everything after costs by the pixel."""
    n = int(r * W * q[3]); x, y = int(q[4]) - n, int(q[5]) - n; I = cv2.copyMakeBorder(I, 2 * n, 2 * n, 2 * n, 2 * n, cv2.BORDER_REPLICATE); x, y = min(max(x, -2 * n), I.shape[1] - 4 * n), min(max(y, -2 * n), I.shape[0] - 4 * n)
    return I[y + 2 * n:y + 4 * n, x + 2 * n:x + 4 * n], q - [0, 0, 0, 0, x, y]
def frames(f, box):
    """A film, one camera's part of it."""
    cap = cv2.VideoCapture(f); x, y, w, h = box; out = []
    while True:
        ok, I = cap.read()
        if not ok: return list(enumerate(out))
        out.append(I[y:y + h, x:x + w].copy())

def drawings(ws, H, T, only=('front', 'q', 'side')):
    """The close-ups the task has laid out: their poses are known but for a few degrees."""
    foc = np.array(T['face_focus'], float); out = []
    for n, yaw, wt in (('front', 0, .5), ('q', T.get('face_q', {}).get('yaw'), 1.5), ('side', 90, .15)):
        f = f'{ws}/ref/face_{n}.png'
        if yaw is None or n not in only or not os.path.exists(f): continue
        I = cv2.imread(f, cv2.IMREAD_UNCHANGED).astype('f4'); a = I[..., 3:] / 255; I = I[..., :3] * a + 150 * (1 - a); k = 84 * foc[3] / H.W / I.shape[1]; I = cv2.resize(I, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); s = I.shape[1] / foc[3]
        q = np.array([yaw, 0, 0, s, 0, 0.]); q[4:] = I.shape[1] / 2 - project(foc[None, :3], H.at, q)[0][0]; I, q = close(I.astype('u1'), q, H.W); out.append(dict(name=n, src='drawing ' + n, F=labf(I), I=I, q=q, q0=q.copy(), far=DRAWN * (1 if n == 'q' else .3), weight=wt))
    return out

def follow(H, f, v, at):
    """Her head through one camera of a film, from both its ends (she stands still in both): the frames where the model's lines are found again, each with its pose."""
    V = frames(f, v['box']); k = min(1., H.res / (H.W * v['px'])); R = {}; small = lambda I: cv2.resize(I, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else I
    for G in (V, V[::-1]):
        q = find(H, G[0][1], v, at, [v['az'] + d for d in (-24, -12, 0, 12, 24)]); lost = 0; go = 0
        if q is None: continue
        q = q * [1, 1, 1, k, k, k]
        for i, I0 in G:
            m = abs(go[:3]).max() if np.ndim(go) else 9                    # how fast she turns
            if i % (4 if lost else 6 if m < .5 else 3 if m < 1.5 else 1): continue
            I, q1 = close(small(I0), q + go, H.W); o = (q + go - q1) * [0, 0, 0, 0, 1, 1]; F = labf(I); q1, g, l = pose(H, H.P, q1, F, np.array([12, 12, 12, .03, .5, .5]) * (1 + lost), (.2, .14, .1, .07), True); g = g if abs(q1[:3] - q[:3]).max() < 25 * (1 + lost) and abs(q1[3] / (k * v['px']) - 1) < .12 else 0
            g = g if max(abs(q1[1:3])) < 50 else 0
            if g > .4: n = q1 + o; go = np.clip(n - q, -9, 9) * [.5, .5, .5, 0, 1, 1] * (lost == 0); q = n; lost = 0
            else:
                lost += 1; go = 0
                if lost % 3 == 0:                                          # looked for anew, near where she was last seen
                    n = find(H, I0, v, q[4:] / k, [q[0] + d for d in (-45, -30, -15, 0, 15, 30, 45)], q[1])
                    if n is not None: q = n * [1, 1, 1, k, k, k]; lost += 1
            if g > .4 and (i not in R or g > R[i]['good']): R[i] = dict(raw=(I0, q / [1, 1, 1, k, k, k], v['px']), name=f"{os.path.basename(f)[:-4]} {v['name']} {i}", src='film', F=F, I=I, q=q1, q0=np.r_[q1[:3], v['px'] * k, q1[4:]], far=FILMED, weight=1., good=g, off=l)
            if lost > 16: break
    return list(R.values())

def filmed(H, f, cams):
    """A film made by ./mq.sh film-look or film-make: her head in each of its cameras."""
    J = json.load(open(cams))['views']; J, c = [v for v in J if H.W * v['px'] > 45], np.array(next(v for v in J if v['name'] == 'face')['center'])      # the middle of her head, whatever her pose
    def one(v): p = project(np.array([c]), np.array(v['center']), [v['az'], v['el'], 0, v['px'], v['size'][0] / 2, v['size'][1] / 2])[0][0]; return follow(H, f, v, p)
    with ThreadPoolExecutor(int(os.environ.get('MQ_THREADS', 2)) + 1) as ex: return [v for r in ex.map(one, J) for v in r]

def pictures(ws, H):
    """The three-quarter drawings nobody has laid out (ref/look_q.png, the first figure of look_a65.png): whole figures, so their size is known, their turn only about."""
    out = []
    for n, yaw in (('q', 40), ('a65', 65)):
        f = f'{ws}/ref/look_{n}.png'
        if not os.path.exists(f): continue
        I, S = shapes(f)
        if not S: continue
        x, y, w, h = S[0]; r = int(1.8 * H.W * h)
        I = I[:, max(0, x - r):x + w + r]; k = min(1., 84 / (H.W * h)); v = dict(px=float(h), az=yaw, el=0); at = (min(x, r) + w / 2, y + (1 - H.at[2]) * h); best = None
        q = find(H, I, v, at, [yaw + d for d in (-16, -8, 0, 8, 16)], 0)
        if q is None: continue
        J = cv2.resize(I, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); J, q = close(J, q * [1, 1, 1, k, k, k], H.W); F = labf(J); far = np.array([15, 4, 4, .06, .5, .5]); q0 = np.r_[yaw, 0, 0, h * k, q[4:]]
        q1, g, l = max((pose(H, H.P, np.r_[y, 0, 0, q[3:]], F, far) for y in (q[0] - 12, q[0], q[0] + 12)), key=lambda t: t[1] - 6 * t[2])
        if g > .35 and abs(q1[0] - yaw) < 22 and max(abs(q1[1:3])) < 10: out.append(dict(name='look_' + n, src='drawing look_' + n, F=F, I=J, q=q1, q0=np.r_[q1[0], 0, 0, h * k, q1[4:]], far=far, weight=.6, good=g, off=l))
    return out

def shapes(f):
    """The figures of a drawing sheet from left to right, each cut out: [(picture, x, y, w, h)]."""
    I = cv2.imread(f, cv2.IMREAD_UNCHANGED).astype('f4')
    if I.shape[2] < 4: return None, []
    n, _, st, _ = cv2.connectedComponentsWithStats((I[..., 3] > 127).astype('u1')); a = I[..., 3:] / 255; return (I[..., :3] * a + 150 * (1 - a)).astype('u1'), sorted([st[i, :4].tolist() for i in range(1, n) if st[i, 4] > .2 * st[1:, 4].max()])

def bald(ws, H, turns=None, drawn=False):
    """ref/look_bald.png, front, (three quarters,) side: the one drawing in which no hair covers cheek and jaw, held against the model without its hair. Its size is found in its front view.
    turns: how far each figure is turned, when they are the frames of one film (task.json "bald", from refs turn): one head by nature, so they count as much as a three-quarter drawing."""
    f = ws + '/ref/look_bald.png'; g = ws + '/out/drawn/turn.json'
    if not drawn and os.path.exists(g): f = ws + '/out/drawn/bald_turn.png'; turns = json.load(open(g))['turns']      # ./mq.sh film-head
    if not os.path.exists(f): return []
    I, S = shapes(f); out = []; B = H.bare()
    Y = turns if turns and len(turns) == len(S) else {2: (0, 90), 3: (0, 40, 90)}.get(len(S))
    if not Y: return []
    film = Y is turns; mids = sum(8 < y < 80 for y in Y)
    x, y, w, h = S[0]; best = None
    for k in (.8, .9, 1., 1.1, 1.25):
        px = k * h / (1.05 * (1 - H.chin)); v = dict(px=px, az=0, el=0); q = find(B, I, v, (x + w / 2, y + h * .62), [0], 0)
        if q is None: continue
        z = H.res / (H.W * px); J, q = close(cv2.resize(I, None, fx=z, fy=z, interpolation=cv2.INTER_AREA), q * [1, 1, 1, z, z, z], H.W); q, g, l = pose(B, B.P, np.r_[0, 0, 0, q[3:]], labf(J), np.array([2, 1, 2, .2, .5, .5]))
        if best is None or g - 6 * l > best[0]: best = (g - 6 * l, q[3] / z, g, l)
    if best is None or best[2] < .4: return []
    px = best[1]; z = H.res / (H.W * px); I = cv2.resize(I, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
    for yaw, (x, y, w, h) in zip(Y, S):
        n = 'front' if yaw < 8 else 'side' if yaw > 80 else f'q{yaw:.0f}' if film else 'q'; q_ = n[0] == 'q'; wt = {'f': .4, 's': .5 if film else .15}.get(n[0], (2.5 if film else 1.) / max(mids, 1))
        v = dict(px=px * z, az=yaw, el=0); q = find(B, I, v, ((x + w / 2) * z, (y + h * .62) * z), [yaw + d for d in ((-10, 0, 10) if q_ and not film else (0,))], 0)
        if q is None: continue
        at = q; J, q = close(I, q, H.W); at = at[4:] - q[4:]; F = labf(J); far = np.array([6 if film else 15, 4, 4, .04, .5, .5] if q_ else [3, 1, 2, .04, .5, .5]); q1, g, l = pose(B, B.P, np.r_[q[0], 0, 0, q[3:]], F, far)
        if g > .4 and max(abs(q1[1:3])) < 10: out.append(dict(name='bald_' + n, src='film' if film and q_ else 'drawing bald', F=F, I=J, q=q1, q0=np.r_[q1[0], 0, 0, px * z, q1[4:]], far=far, weight=wt, good=g, off=l, bare=True, whole=np.r_[q1[:3], q1[3] / z, (q1[4:] + at) / z]))
    return out

def wider(H, v):
    """How much wider (+) the bald front drawing has her face than the model has it, by height."""
    B = H.bare(); q = v['q']; E, _ = lines(B, B.P, q, v['F'].shape[:2]); out = {}; px = H.W * q[3]
    for h in (.15, .3, .45, .6):
        d = []
        for g in (1, -1):
            k = E[5] & (abs(B.h[E[4]] - h) < .06) & (B.a[E[4]] * g > .1)
            if k.sum() > 2: e = [x[k] for x in E]; e[1] = np.repeat([[float(g), 0.]], k.sum(), 0); r, w = skin_ends([np.concatenate([x, x[:0]]) for x in e], v['F'], .35 * px, np.ones(k.sum(), bool)); d.append(float(np.median(r)) / px)
        if len(d) == 2: out[h] = round(min(d, key=abs), 2)
    return out

def choose(H, V, most=24):
    """Of a film's frames those that say something: turned, sharp, spread over the angles; together they count little more than one drawing."""
    B = {}
    for v in V:
        if 14 < abs(v['q'][0]) < 65 and max(abs(v['q'][1:3])) < 40 and v['good'] > .5 and v['off'] < .02: B.setdefault((round(v['q'][0] / 8), round(v['q'][1] / 15)), []).append(v)
    out = [v for i in range(3) for b in B.values() for v in sorted(b, key=lambda v: -v['good'])[i:i + 1]][:most]
    for v in out:                                                         # found small and quickly; now as sharp as the film is
        I, q, px = v['raw']; k = min(1., H.res / (H.W * px)); I = cv2.resize(I, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else I; I, q = close(I, q * [1, 1, 1, k, k, k], H.W); F = labf(I); q, g, l = pose(H, H.P, q, F, FILMED, (.1, .08, .06), True); v.update(I=I, F=F, q=q, q0=np.r_[q[:3], px * k, q[4:]], good=g, off=l)
    return out

PLACES = {'eye': (.5, 1.), 'cheek': (.7, .62), 'mouth': (.2, .48), 'jaw': (.5, .2), 'brow': (.6, 1.35)}
at_places = lambda c: {n: float((basis(np.array([a]), np.array([h])) @ c)[0]) for n, (a, h) in PLACES.items()}

def sheet(H, V, c, path):
    """Each picture, the model as it is and as it would be through the same camera, and the model's lines over the picture before (red) and after (green): the worst first."""
    C = []; A_ = H; on = lambda P, q, n: (lambda D: np.where((D >= 0)[..., None], H.C[D][..., ::-1], 150).astype('u1'))(draw(H, P, q, (n, n))[0])
    for v in V[:14]:
        H = A_.bare() if v.get('bare') else A_; P0, P1 = H.P, H.bent(c); n = len(v['I']); O = cv2.resize(v['I'], (460, 460), interpolation=cv2.INTER_CUBIC); Q = O.copy(); q0 = pose(H, P0, v['q'], v['F'], v['far'] * .3, film=v['src'] == 'film')[0]
        for P, q, col in ((P0, q0, (40, 40, 255)), (P1, v['q'], (0, 170, 0))):
            z = 460 / n; q = q * [1, 1, 1, z, z, z]; E, _ = lines(H, P, q, (460, 460)); k = E[5] | H.eye[E[4]] | H.acts[E[4]]
            for p in E[0][k].astype(int): cv2.circle(Q, (int(p[0]), int(p[1])), 1, col, -1)
        a, b = (cv2.resize(on(P, q, n), (460, 460), interpolation=cv2.INTER_CUBIC) for P, q in ((P0, q0), (P1, v['q']))); cv2.putText(O, f"{v['name']}  {v['q'][0]:.0f}/{v['q'][1]:.0f}", (8, 24), 0, .7, (0, 0, 220), 2, cv2.LINE_AA); cv2.putText(a, 'as it is', (8, 24), 0, .7, (40, 40, 255), 2, cv2.LINE_AA); cv2.putText(b, 'reformed', (8, 24), 0, .7, (0, 150, 0), 2, cv2.LINE_AA); C.append(np.hstack([O, a, b, Q]))
    if len(C) % 2: C.append(C[0] * 0)
    cv2.imwrite(path, np.vstack([np.hstack(C[i:i + 2]) for i in range(0, len(C), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 88])

def form(H, ws, c):
    """What faceform.py measures of the bare face changed by c, and which of its limits (gates.json) that breaks."""
    D = np.load(ws + '/out/check/mesh.npz'); n = D['names'].tolist(); T = D['v'][D['t'][np.isin(D['part'], [n.index(k) for k in (H.part, 'mouth_lips', 'mouth_in') if k in n])]].astype(float); P = T.reshape(-1, 3); P[:, 1] += H.W * H.fade(P) @ c; Q = P.reshape(-1, 3, 3); X = faceform.shape(Q, H.W, H.chin, H.H, H.cx); G = json.load(open(HERE + '/gates.json')); L = dict(G['form'], curve=G['face'][json.load(open(ws + '/ref/task.json')).get('kind', 'chibi')]['cheek']['0.4'][0]); S = faceform.cut(Q, H.chin + .3 * H.H); g = lambda x: faceform.deep(S, H.cx + x * H.W); X['curve'] = ((g(.4) + g(-.4)) / 2 - g(.004)) / H.W; X['need'] = L['curve']
    return X, {k for k in ('room', 'mouth', 'bump', 'corner', 'curve') if X[k] == X[k] and (X[k] < L[k] + .01 if k in ('room', 'curve') else X[k] > L[k] * .93)}      # a little inside: the finished model comes out a hundredth off

def main():
    a = sys.argv[1:]; ws = os.path.abspath(a[0]); B = json.load(open(ws + '/out/build.json'))['face']; T = json.load(open(ws + '/ref/task.json')); H = Head(ws, B); Z = bald(ws, H, T.get('bald')); films = []
    film = any(v['src'] == 'film' for v in Z); import lean; _, S, O = lean.measure(ws, H, T); D = drawings(ws, H, T, ('q', 'side')) + [v for v in pictures(ws, H) if not any(o['name'] == v['name'] and abs(o['q'][0] - v['q'][0]) > 8 for o in O)] + Z; rim = lean.rim(H, O)
    if film or any(not v['bald'] for v in O): H.hid = 1                            # the far cheek of a head with hair is read there, not guessed from its lines
    for v in D: v['weight'] *= .3 if film and not v.get('bare') else 1
    for v in D:
        if 'good' not in v: v['q'], v['good'], v['off'] = pose(H, H.P, v['q'], v['F'], v['far'])
    small = Head(ws, B, 46) if a[1:] else None
    for f in a[1:]:
        f, _, c = f.partition(':'); G = filmed(small, f, c or os.path.join(os.path.dirname(f), 'cams.json')); K = choose(H, G, max(8, 24 // len(a[1:]))); print(f'{os.path.basename(f)}: her head found in {len(G)} pictures, {len(K)} of them turned enough to say something'); films += K
    for v in films: v['weight'] = 1.2 / max(len(films), 6)
    front = [v for v in D if v['name'] == 'bald_front']; D = [v for v in D if v['name'] != 'bald_front']; V = D + films
    if not V: sys.exit('no turned picture of her head: a three-quarter drawing (task --face-q) or a film in which she turns')
    say = {}; zero = np.zeros(NC); copy = lambda G: [dict(v) for v in G]
    for v in D: say[v['name']] = at_places(solve(H, copy([v]), zero))
    if len(films) > 2: say[f'film ({len(films)} frames)'] = at_places(solve(H, copy(films), zero, rounds=8))
    c = solve(H, V, zero); much = any(np.median(abs(o)) > .08 for E in rim for o in [rims(H, H.P, E)[1]] if len(o)) or max(abs(at_places(c)[n]) for n in ('eye', 'cheek')) > .07 if any(v['src'] == 'film' for v in V) else np.abs(c).max() > .04      # the film of a head that is right asked for .05
    X0, bad0 = form(H, ws, zero); C = c.reshape(len(HN), len(AN)); C[:3, 1:3] = np.maximum(C[:3, 1:3], C[:3, :1] - max(0, X0['curve'] - X0['need'] - .015))      # beside the mouth the cheek must go on falling back; further out it may be as full as it is drawn
    share, new = next((t, b) for t in np.arange(20, -1, -1) / 20 for b in [form(H, ws, t * c)[1] - bad0] if not b or not t); why = form(H, ws, c)[1] - bad0; c = share * c; held = lambda d: (lambda X, b: not b - bad0 and all(X[k] > X0[k] - .01 if k in ('room', 'curve') else X[k] < X0[k] + (1 if k == 'corner' else .01) for k in bad0))(*form(H, ws, d)); c1 = polish(H, c, rim, held) if rim else c if held(c) else c * 0; wider_ = not np.allclose(c1, c); c = c1; [v.update(q=pose(G, G.bent(c), v['q'], v['F'], v['far'] * .3, film=v['src'] == 'film')[0]) for v in V for G in [H.bare() if v.get('bare') else H]]; X1, bad1 = form(H, ws, c); say['together'] = at_places(c); before = [left(H, zero, dict(v, q=pose(*(lambda G: (G, G.P))(H.bare() if v.get('bare') else H), v['q'], v['F'], v['far'] * .3, film=v['src'] == 'film')[0])) for v in V]; after = [left(H, c, v) for v in V]
    for v in front: W_ = wider(H, v); print('without hair, from the front, her face is drawn wider (+) than yours by, each side: ' + ', '.join(f'{x:+.2f} at height {h}' for h, x in W_.items()) + ('   <- outline= of Face: what the hair hides was guessed too narrow or too wide' if max(map(abs, W_.values()), default=0) > .06 else ''))
    print('how much deeper (+) or nearer (-) each picture wants the places of her face, in half face widths:'); print(' ' * 22 + ''.join(f'{n:>8}' for n in PLACES))
    for n, d in say.items(): print(f'  {n:20}' + ''.join(f'{x:+8.2f}' for x in d.values()))
    Q = [say[v['name']] for v in D if 25 < abs(v['q'][0]) < 58]; Z = [say[v['name']] for v in D if v['name'] in ('side', 'bald_side')]; far = [(n, np.median([d[n] for d in Q]), np.median([d[n] for d in Z])) for n in ('eye', 'cheek') if Q and Z]
    for n, x, z in far:
        if abs(x - z) > .15: print(f'NOT ONE HEAD: at the {n} the side drawings want {z:+.2f}, the three-quarter ones {x:+.2f}. No face does both; three quarters counts. Draw the side again over it if there is time')
    if not any(25 < abs(v['q'][0]) < 58 for v in V): print('NO PICTURE at three quarters: from the side alone nobody sees the cheeks. A three-quarter head (refs draw heads), or ./mq.sh film-head')
    print('the bare face as a form (limits: gates.json), before -> after: ' + ', '.join(f'{k} {X0[k]:.2f} -> {X1[k]:.2f}' + (' FAILS' if k in bad1 else '') for k in ('room', 'mouth', 'bump', 'corner', 'curve')))
    if share < 1: print(f'HELD at {share:.0%}: all of it would break {", ".join(sorted(why))}. The drawings ask for more than one head can give: draw the odd one again, or leave the rest' + ('; the far outline of the cheeks was followed apart from that, as far as a face allows' if wider_ else ''))
    size = lambda b: max((abs(x) for x, _ in b.values()), default=0); o = sorted(range(len(V)), key=lambda i: -size(before[i])); print('off by, in half face widths, before -> after:')
    for i in o[:10]: print(f"  {V[i]['name']:22} {V[i]['q'][0]:4.0f} deg  " + ', '.join(f'{n} {x:+.2f} -> {after[i].get(n, (0, 0))[0]:+.2f}' for n, (x, _) in before[i].items()))
    C = c.reshape(len(HN), len(AN)); rows_ = [(round(float(h), 2), *[round(float(x), 3) for x in r]) for h, r in zip(HN, C)]; json.dump(dict(say=say, reform=rows_, pictures=[dict(name=v['name'], pose=np.round(v['q'], 2).tolist(), good=v['good'], before=before[i], after=after[i]) for i, v in enumerate(V)]), open(ws + '/out/head.json', 'w'), indent=1, default=float); sheet(H, [V[i] for i in o], c, ws + '/out/look_head.jpg')
    words, hair = lean.finish(ws, H, S, O, c); print('\n'.join(words)); print('out/look_head.jpg, out/look_lean.jpg'); print(f'FACE.reform({rows_})\n  right behind FACE = Face(...). If hair stands already: the last line of the last part file, so that all goes along; lines painted at places in the room stay behind, look for them' if much or bad0 and np.abs(c).max() > .04 else 'nothing to reform')
    if hair: print(f'FACE.hair({hair})\n  the last line of the part file that makes the hair, once: a later one replaces it, never adds to it (also=(...): a soft hat or hood that goes along)')
if __name__ == '__main__': main()
