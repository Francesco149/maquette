# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "scipy", "opencv-python-headless"]
# ///
"""Does her head lean? The far outline of the whole head at three quarters, hair and hat included, drawn and built: ./mq.sh head runs it (headfit.py) and prints what it says.   lean.py WORKSPACE
Front and side can both be right and the head still be a mask: from the side nobody sees whether the crown stands over the brow where the face turns away, from the front neither. Seen from 40 degrees it is one line, crown, fringe, brow, cheek, jaw; if its upper half
lies further back than drawn and its lower half further out, everything slants to the back of her head, whatever the eyes, the nose and the profile do.
Both pictures are laid on each other by her two irises alone (their distance says how far she is turned), so no wrong cheek or fringe pulls the measure towards itself. Lengths in half face widths W, heights 0 chin, 1 eye line; + : yours stands further out than drawn.
Out: out/look_lean.jpg, out/lean.json"""
import json, os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import cv2, numpy as np
from scipy import ndimage as nd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import headfit as hf
PX, N = 250, 1000                                                      # pixels to W, and the picture's size
HS = np.round(np.arange(.1, 3.5, .05), 2); SKIN, HAIR, EAR, REST = 0, 1, 2, 3

class Shell:
    """Her head as triangles with their colours: a sharp picture from anywhere, and what each pixel of it is."""
    def __init__(s, ws, H):
        D = np.load(ws + '/out/check/mesh.npz'); v, t, uv, part = D['v'].astype(float), D['t'], D['uv'], D['part']; names, mats = D['names'].tolist(), D['mats'].tolist(); c = v[t].mean(1); s.H = H
        kind = np.array([SKIN if m in ('face', 'eye', 'mouth') and not n.startswith(('hair', 'ear')) else EAR if 'ear' in n.split('.')[0].split('_') else HAIR if m == 'hair' or 'hair' in n else REST for n, m in zip(names, mats)])
        k = (c[:, 2] > H.chin - (kind[part] == HAIR) * .6 * H.W) & (abs(c[:, 0] - H.cx) < 4 * H.W) & ~np.array([n.startswith(('body', 'hand', 'arm')) for n in names])[part]; s.T, s.uv, s.part, s.kind, s.names = v[t[k]], uv[k], part[k], kind[part[k]], names; s.mat = np.array(mats)[s.part]
        s.tex = {m: cv2.imread(f'{ws}/out/tex_{m}.png') for m in set(s.mat.tolist()) if os.path.exists(f'{ws}/out/tex_{m}.png')}
    def view(s, q, n=N, T=None):
        """(picture BGR on grey, kind of every pixel, -1 nothing, its place on her)"""
        T = s.T if T is None else T; p, z = hf.project(T.reshape(-1, 3), s.H.at, q); X, Y, Z = p[:, 0].reshape(-1, 3), p[:, 1].reshape(-1, 3), z.reshape(-1, 3); ids = np.full((n, n), -1); top = np.full((n, n), -9e9); BC = np.zeros((n, n, 2)); A = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0]); x0, y0, x1, y1 = (np.clip(a, 0, n - 1).astype(int) for a in (X.min(1), Y.min(1), X.max(1) + 1, Y.max(1) + 1))
        for i in np.flatnonzero((X.max(1) > 0) & (X.min(1) < n) & (Y.max(1) > 0) & (Y.min(1) < n) & (abs(A) > 1e-6)):
            x, y = np.arange(x0[i], x1[i] + 1) + .5, np.arange(y0[i], y1[i] + 1)[:, None] + .5; b = ((x - X[i, 0]) * (Y[i, 2] - Y[i, 0]) - (y - Y[i, 0]) * (X[i, 2] - X[i, 0])) / A[i]; c = ((X[i, 1] - X[i, 0]) * (y - Y[i, 0]) - (Y[i, 1] - Y[i, 0]) * (x - X[i, 0])) / A[i]
            d = Z[i, 0] + b * (Z[i, 1] - Z[i, 0]) + c * (Z[i, 2] - Z[i, 0]); g = np.s_[y0[i]:y1[i] + 1, x0[i]:x1[i] + 1]; k = (b >= 0) & (c >= 0) & (b + c <= 1) & (d > top[g])
            if k.any(): top[g][k] = d[k]; ids[g][k] = i; BC[g][k] = np.stack([b[k], c[k]], 1)
        on = ids >= 0; i = ids[on]; w = np.c_[1 - BC[on].sum(1), BC[on]]; u = np.einsum('nk,nkj->nj', w, s.uv[i]); C = np.full((len(i), 3), 128, 'u1'); m = s.mat[i]
        for a, I in s.tex.items(): k = m == a; h, b = I.shape[:2]; C[k] = I[np.clip(((1 - u[k, 1]) * h).astype(int), 0, h - 1), np.clip((u[k, 0] * b).astype(int), 0, b - 1)]
        P = np.full((n, n, 3), 150, 'u1'); P[on] = C; K = np.full((n, n), -1); K[on] = s.kind[i]; W = np.full((n, n, 3), np.nan); W[on] = np.einsum('nk,nkj->nj', w, s.T[i]); return P, K, W

def spots(H, g, F, W, lo=.12, hi=1.8):
    """Where a picture has the colours of her iris g, by their hue: [(middle, size beside the built one)]. W: its pixels to W."""
    _, C, area = H.iris[g]; o = H.iris[-g]; u, v = C[:, 1:].mean(0), o[1][:, 1:].mean(0)
    if u @ v > .97 * np.hypot(*u) * np.hypot(*v): C, area = np.vstack([C, o[1]]), max(area, o[2])      # both of one colour: what one shows of it holds for the other
    c, cc = np.hypot(F[..., 1], F[..., 2]), np.hypot(C[:, 1], C[:, 2]); m = ((F[..., 1:] @ C[:, 1:].T > .965 * c[..., None] * cc).any(-1) & (c > .5 * cc.max()) & (F[..., 0] > 22)).astype('u1'); r = max(3, int(.05 * W)) | 1; n, _, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((r, r), 'u1')))
    return [(ce[k] + .5, st[k, 4] / W ** 2 / area) for k in range(1, n) if lo < st[k, 4] / W ** 2 / area < hi and max(st[k, 2:4]) < .8 * W]
def seat(H, I, px, yaw, ey):
    """Her pose in a drawing of known size (px pixels to a unit) by her two irises. yaw, ey: about how far she is turned and at which row her eyes are. None: not found."""
    if len(H.iris) < 2: return None
    W = H.W * px; F = hf.labf(I); a, b = (H.P[H.iris[g][0]] for g in (1, -1)); D = (a[0] - b[0]) * px; best = None
    for p, u in spots(H, 1, F, W):
        for r, v in spots(H, -1, F, W):
            d = p - r; t = np.hypot(*d) / D; roll = np.degrees(np.arctan2(-d[1], d[0]))
            if d[0] <= 0 or not .3 < t < 1.03 or abs(roll) > 18: continue
            t = np.degrees(np.arccos(min(t, 1))); e = abs(t - yaw) / 15 + abs((p + r)[1] / 2 - ey) / (.3 * W) + abs(roll) / 12 + abs(np.log(u / .9)) + .6 * abs(np.log(v / .7))
            if best is None or e < best[0]: best = e, t, roll, (p + r) / 2
    if best is None or best[0] > 4: return None
    Q = []
    for roll in {0., best[2]}:                                           # the irises at two heights: her head is tilted, or only the drawing of one eye is; her other lines say which
        t = np.degrees(np.arccos(min(np.cos(np.radians(best[1])) * np.cos(np.radians(best[2] - roll)), 1))); q = np.array([t, 0, roll, px, 0, 0.]); q[4:] = best[3] - hf.project(((a + b) / 2)[None], H.at, q)[0][0]; z = hf.np.array([1, 1, 1, H.res / W, H.res / W, H.res / W]); J, q1 = hf.close(cv2.resize(I, None, fx=z[3], fy=z[3], interpolation=cv2.INTER_AREA if z[3] < 1 else cv2.INTER_CUBIC), q * z, H.W); E, _ = hf.lines(H, H.P, q1, J.shape[:2]); E = [e[~E[5]] for e in E]; Q.append(((1. if abs(roll) > 3 else 1.2) * float(hf.meet(E, hf.labf(J), .1 * H.res)[1].mean()) if len(E[0]) else 0, tuple(q)))
    return np.array(max(Q)[1])
def frame(I, a, q, W):
    """The picture (BGR and its alpha) round her head at PX pixels to W, and the pose there."""
    z = PX / (W * q[3]); T = np.array([[z, 0, N * .5 - z * q[4]], [0, z, N * .56 - z * q[5]]]); f = cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC
    if z < 1: I, a = (cv2.GaussianBlur(x, (0, 0), max(.01, .4 / z)) for x in (I, a))
    return cv2.warpAffine(I, T, (N, N), flags=f, borderValue=(150,) * 3), cv2.warpAffine(a, T, (N, N), flags=f) > .5, np.array([*q[:3], q[3] * z, N * .5, N * .56])
def pictures(ws, H, T):
    """Every picture of her turned by 15 to 65 degrees whose size is known: [(name, BGR, alpha, pose, bald)]."""
    out = []; B = H.bare(); load = lambda f: cv2.imread(f, cv2.IMREAD_UNCHANGED).astype('f4'); flat = lambda I: ((I[..., :3] * (I[..., 3:] / 255) + 150 * (1 - I[..., 3:] / 255)).round().astype('u1'), I[..., 3] / 255); eye = H.chin + H.H
    def add(n, I, px, yaw, ey, G):
        J, a = flat(I); q = seat(G, J, px, yaw, ey)
        if q is not None and 12 < q[0] < 68: out.append((n, *frame(J, a, q, H.W), G is B))
    f = ws + '/ref/face_q.png'
    if os.path.exists(f): I = load(f); px = I.shape[1] / T['face_focus'][3]; add('q', I, px, 40, I.shape[0] / 2 - (eye - T['face_focus'][2]) * px, H)
    f = ws + '/ref/look_q.png'
    if os.path.exists(f) and (S := hf.shapes(f)[1]): I = load(f); x, y, w, h = S[0]; r = int(1.8 * H.W * h); add('look_q', I[:, max(0, x - r):x + w + r], h, 40, y + (1 - eye) * h, H)
    f, Y, g = ws + '/ref/look_bald.png', T.get('bald'), ws + '/out/drawn/turn.json'
    if os.path.exists(g): f = ws + '/out/drawn/bald_turn.png'; Y = json.load(open(g))['turns']
    if os.path.exists(f) and len(H.iris) > 1:
        S = hf.shapes(f)[1]; I = load(f); Y = Y if Y and len(Y) == len(S) else {3: (0, 40, 90)}.get(len(S), ())
        if Y:
            x, y, w, h = S[0]; J = flat(I)[0][:, x:x + w]; F = hf.labf(J); d = H.P[H.iris[1][0]][0] - H.P[H.iris[-1][0]][0]; C = []      # its size: from iris to iris in its front view
            for k in np.arange(.75, 1.35, .05): px = k * h / (1.05 * (1 - H.chin)); C += [(abs((p - r)[0] / d / px - 1) + .3 * abs(np.log(u)) + .3 * abs(np.log(v)), (p - r)[0] / d, (p + r)[1] / 2) for p, u in spots(H, 1, F, H.W * px, .3, 2) for r, v in spots(H, -1, F, H.W * px, .3, 2) if (p - r)[0] > 0 and abs((p - r)[1]) < .1 * H.W * px]
            if C:
                for yaw, (x, y, w, h) in zip(Y, S):
                    if 12 < yaw < 68: add(f'bald_q{yaw:.0f}', I[:, max(0, x - 9):x + w + 9], min(C)[1], yaw, min(C)[2], B)
    return out

def palette(X, least=.04):
    u, n = np.unique(np.round(X / 5), axis=0, return_counts=True); return u[n > least * n.sum()] * 5.
def edge(g):
    """How far a row of pixels, from the middle outwards, belongs to her: a gap between two locks is no end."""
    z = np.flatnonzero(g); k = np.flatnonzero(np.diff(z) > .22 * PX); z = z[:k[0] + 1] if len(k) else z; return z[-1] + 1. if len(z) > 9 and z[0] < .3 * PX else np.nan
def near(F, P, r): return (np.linalg.norm(F[..., None, :] - P, axis=-1) < r).any(-1) if len(P) else np.zeros(F.shape[:-1], bool)
def skin(I, a, q, H):
    """Which pixels are the skin of her face: what has the colour beside her mouth and hangs together with it, blush too. (mask, its tone in Lab)"""
    F = hf.labf(cv2.medianBlur(I, 5)); r = int(.1 * PX); x, y = hf.project(np.array([[H.cx + .3 * H.W, H.ny + .2 * H.W, H.chin + .5 * H.H]]), H.at, q)[0][0].astype(int); X = F[y - r:y + r, x - r:x + r].reshape(-1, 3); u, n = np.unique(np.round(X / 4), axis=0, return_counts=True); sk = np.median(X[np.linalg.norm(X - u[n.argmax()] * 4, axis=1) < 6], 0)
    m = nd.binary_opening((np.linalg.norm(F - sk, axis=-1) < 8.5) & a, iterations=2); blush = (abs(F[..., 0] - sk[0]) < 24) & (F[..., 1] > sk[1] + 3) & (F[..., 1] < sk[1] + 36) & (abs(F[..., 2] - sk[2]) < 14) & a; l, _ = nd.label(m | nd.binary_dilation(m, iterations=6) & blush); c = np.bincount(l[y - r:y + r, x - r:x + r].ravel()); c[0] = 0; return nd.binary_fill_holes(l == c.argmax()), sk
def drawn(I, a, q, H, shell, bald):
    """Far edges of a drawing by height: of the skin one sees, of everything, and whether something covers the skin's edge."""
    m, sk = skin(I, a, q, H); mid = middle(H, q); F = hf.labf(cv2.medianBlur(I, 5))
    E, O, C = [], [], []; ear = palette(hf.labf(shell.tone(EAR)[None])[0]) if (shell.kind == EAR).any() else np.zeros((0, 3)); hair = palette(hf.labf(shell.tone(HAIR)[None])[0]) if (shell.kind == HAIR).any() else ear; ear = ear[~near(ear, np.vstack([hair, sk]), 9)] if len(ear) and not bald else ear[:0]; stop = near(F, ear, 9) & a; zs = shell.T[shell.kind == EAR][..., 2]; zs = ((zs.min() - H.chin) / H.H - .3, (zs.max() - H.chin) / H.H + .2) if zs.size else (9, 9)
    for (mx, my), h in zip(mid, HS):
        j = int(my)
        if not 2 <= j < N - 2: E.append(np.nan); O.append(np.nan); C.append(False); continue
        z = np.flatnonzero(m[j]); e = z.min() if len(z) and h < .86 else np.nan; E.append((mx - e) / PX); o = edge(a[j, :int(mx) + 1][::-1])      # outwards until the paper, or an ear's colour
        if o > 10 and zs[0] < h < zs[1]:
            t = np.flatnonzero(np.convolve(stop[j, :int(mx) + 1][::-1][:int(o)], np.ones(10), 'valid') > 8)
            if len(t): o = t[0]
        O.append(o / PX); C.append(bool(e == e and a[j, max(0, int(e) - 14):max(1, int(e) - 8)].any()))
    return np.array(E), np.array(O), np.array(C)
def settle(S, H, I, q, bald):
    """The pose set right by the same eye for both: her irises read off the model's own picture as off the drawing (a lid hides a part of them, and the middle of what is left is not the middle of the disc)."""
    for _ in range(2):
        T = S.T; S.T = np.where((S.kind == SKIN)[:, None, None], T, 1e3) if bald else T; P = S.view(q)[0]; S.T = T; at = {g: hf.project(H.P[H.iris[g][0]][None], H.at, q)[0][0] for g in (1, -1)}
        A, B = ({g: min(((np.hypot(*(m - at[g])), a, tuple(m)) for m, a in spots(H, g, hf.labf(X), PX, .05) if np.hypot(*(m - at[g])) < .3 * PX), default=None) for g in (1, -1)} for X in (I, P))
        k = [g for g in (1, -1) if A[g] and B[g] and .55 < A[g][1] / B[g][1] < 1.8]
        if not k: break
        d = {g: np.array(A[g][2]) - B[g][2] for g in k}; q = q.copy(); q[4:] += np.mean(list(d.values()), 0)
        if len(k) == 2: w = np.hypot(*(np.array(A[1][2]) - A[-1][2])) / np.hypot(*(np.array(B[1][2]) - B[-1][2])); q[0] = np.degrees(np.arccos(np.clip(np.cos(np.radians(q[0])) * w, .3, .99)))
    return q
def shown(S, q, bald, H):
    """(picture, its outlines, the far outline with hair) of the model as this drawing shows it: without hair beside a bald one."""
    P, K, _ = S.view(q); o = built(K, q, H, P)
    if not bald: return P, o, o[1]
    T = S.T; S.T = np.where((S.kind == SKIN)[:, None, None], T, 1e3); P, K, _ = S.view(q); S.T = T; return P, built(K, q, H, P), o[1]
Shell.shown = shown
def middle(H, q): return np.array([hf.project(np.array([[H.cx, H.ny + .25 * H.W, H.chin + h * H.H]]), H.at, q)[0][0] for h in HS])
def built(K, q, H, P=None):
    """The same of the model's own picture, and where the outline is neither hair nor skin: a hat. Her skin is read off the picture P like the drawing's: a line of ink or a shade at the jaw is outside of it in both."""
    M = K == SKIN if P is None else skin(P, K >= 0, q, H)[0] & (K == SKIN)
    E, O, C, U = [], [], [], []
    for (mx, my), h in zip(middle(H, q), HS):
        j = int(my)
        if not 2 <= j < N - 2: E.append(np.nan); O.append(np.nan); C.append(False); U.append(False); continue
        k = K[j]; z = np.flatnonzero(M[j]); e = z.min() if len(z) and h < .86 else np.nan; E.append((mx - e) / PX); g = (k >= 0) & (k != EAR); o = edge(g[:int(mx) + 1][::-1]); O.append(o / PX); U.append(k[int(mx - o + 2)] == REST if o == o else False); C.append(bool(e == e and (k[max(0, int(e) - 14):max(1, int(e) - 8)] >= 0).any()))
    return np.array(E), np.array(O), np.array(C), np.array(U)
Shell.tone = lambda s, k: (lambda i: np.array([s.tex[m][int((1 - u[1]) * s.tex[m].shape[0]) % s.tex[m].shape[0], int(u[0] * s.tex[m].shape[1]) % s.tex[m].shape[1]] for m, u in zip(s.mat[i], s.uv[i].mean(1)) if m in s.tex]))(np.flatnonzero(s.kind == k))

def measure(ws, H=None, T=None):
    T = T or json.load(open(ws + '/ref/task.json')); H = H or hf.Head(ws, json.load(open(ws + '/out/build.json'))['face']); S = Shell(ws, H); out = []
    for n, I, a, q, bald in pictures(ws, H, T):
        q = settle(S, H, I, q, bald); G, b, h = S.shown(q, bald, H); out.append(dict(name=n, bald=bald, q=q, I=I, G=G, drawn=drawn(I, a, q, H, S, bald), built=b, hair=h))
    return H, S, out
AH, HH = np.array([0, .5, 1., 1.5, 2.]), np.array([.2, .7, 1.1, 1.5, 2., 2.6, 3.2])
def share(P, H):
    """How much each number of FACE.hair's rows moves each point: as geom.Face.hair does it."""
    a, h, t = abs(P[:, 0] - H.cx) / H.W, (P[:, 2] - H.chin) / H.H, (P[:, 1] - H.ny) / H.W; return (hf.hat(h, HH)[:, :, None] * hf.hat(a, AH)[:, None]).reshape(len(P), -1) * np.clip((2.8 - t) / 1.4, 0, 1)[:, None]
def combed(H, S, T, g):
    """T, her triangles, with the hair moved by g, as FACE.hair does it."""
    T = T.copy(); lash = np.array([n.startswith('lash') for n in S.names])[S.part]
    for k, wing in ((S.kind == HAIR, 0), (lash, 1)):
        P = T[k].reshape(-1, 3)
        if len(P): P[:, 1] += H.W * share(P, H) @ g.ravel() * (np.clip((abs(P[:, 0] - H.cx) / H.W - .5) / .25, 0, 1) if wing else 1); T[k] = P.reshape(-1, 3, 3)
    return T
def hair(H, S, V, rounds=3, cap=.35):
    """The hair brought forward or back until its far outline is the drawn one, at the drawings' own angles; in front and from the side it keeps the outline it has. None: no drawing with hair says anything."""
    V = [v for v in V if not v['bald'] and abs(v['q'][2]) < 6]; n = len(AH) * len(HH); g = np.zeros(n); mov = np.isin(S.kind, (HAIR,)); I = np.arange(n).reshape(len(HH), len(AH)); reg = []
    if not mov.any() or not any(abs(x) > .2 for v in V if not v['bald'] for w, hat, _ in [lean(v)] for n, x in w.items() if n in ('brow', 'fringe', 'crown') and not hat[n]): return None
    for M in (I, I.T):
        for l in M:
            for a, b, c in zip(l, l[1:], l[2:]): e = np.zeros(n); e[[a, b, c]] = 1, -2, 1; reg.append(e)
            for a, b in zip(l, l[1:]): e = np.zeros(n); e[[a, b]] = -.5, .5; reg.append(e)
    # the middle is the side drawing's, and what lies beside eye and lash stays: brought forward it would cover them
    still = np.zeros(n); still[I[:, 0]] = 3; still[I[HH < 1.3][:, :3]] = 3; still[I[3, 2]] = .1; A = np.array(reg); R0 = (A.T @ A * .02 + np.diag(.004 + still)); T0 = S.T; sd = np.array([90., 0, 0, PX / H.W, N * .45, N * .56]); side = None
    for it in range(rounds + 1):
        S.T = combed(H, S, T0, g); L, r = [], []
        for v in V + [None]:
            q = sd if v is None else v['q']; _, K, X = S.view(q); m = middle(H, q); o = built(K, q, H)[1]
            if v is None: side = o if side is None else side; want, w = side, .5
            else: want, w = v['drawn'][1], 1.
            for (mx, my), h, d, b in zip(m, HS, want, o):
                if h < .4 or not abs(d - b) < .6: continue
                j, i = int(my), int(round(mx - b * PX)); i = min(max(i, 0), N - 1); k = K[j, i:i + 6]; c = np.flatnonzero(k == HAIR)
                if not len(c) or v is None and d >= b: continue             # from the side it may lie anywhere behind its outline
                L.append(-np.sin(np.radians(q[0])) * share(X[j, i + c[0]][None], H)[0] * w); r.append((d - b) * w + L[-1] @ g)
        if it == rounds or len(L) < 6: break
        L, r = np.array(L), np.array(r); e = np.minimum(1, .15 / np.maximum(abs(r - L @ g), 1e-6)); g = np.clip(np.linalg.solve(L.T @ (L * e[:, None]) + R0, L.T @ (r * e)), -cap, cap)
    S.T = T0; return g.reshape(len(HH), len(AH))

BANDS = {'jaw': (.1, .3), 'mouth': (.35, .55), 'cheek': (.6, .85), 'brow': (1.1, 1.4), 'fringe': (1.45, 1.9), 'crown': (1.95, 2.4), 'top': (2.45, 3.)}
def bands(v):
    """How much further out than drawn each stretch of the far outline is built: skin below the eye, everything above it."""
    d, b = v['drawn'], v['built']; out = {}
    for n, (lo, hi) in BANDS.items(): i = 0 if hi < 1 else 1; x = (b[i] - d[i])[(HS >= lo) & (HS <= hi)]; x = x[abs(x) < .5]; out[n] = float(np.median(x)) if len(x) > 2 else np.nan
    return out
def sheet(H, V, path):
    """Drawing, model at the drawing's angle (as it is, then corrected), and both outlines over each other: red drawn, green built, before the correction thin."""
    R = []
    for v in V:
        old = v.get('first'); A, B, C = v['I'].copy(), v.get('G0', v['G']).copy(), v['G'].copy(); L = (v['I'] * .6 + 60).astype('u1'); m = middle(H, v['q'])
        for (e, o, *_), col, to in ((v['drawn'], (40, 40, 255), ((A, 5), (L, 5))), (old or v['built'], (0, 150, 0), ((B, 5), (L, 2 if old else 5))), (v['built'] if old else (), (0, 150, 0), ((C, 5), (L, 5))))[:3 if old else 2]:
            for x in (e, o):
                p = [(int(a[0] - PX * d), int(a[1])) if d == d else None for a, d in zip(m, x)]
                for c, d in zip(p, p[1:]):
                    if c and d and abs(c[0] - d[0]) < .3 * PX: [cv2.line(I, c, d, col, w, cv2.LINE_AA) for I, w in to]
        for I, t in ((A, f"{v['name']}  {v['q'][0]:.0f} degrees"), (B, 'yours'), (C, 'corrected'), (L, 'red drawn, green yours')): cv2.putText(I, t, (12, 40), 0, 1.1, (0, 0, 220), 3, cv2.LINE_AA)
        R.append(np.hstack([A, B, C, L] if old else [A, B, L]))
    if R: cv2.imwrite(path, np.vstack(R), [cv2.IMWRITE_JPEG_QUALITY, 88])
MM = lambda H, x: 1000 * H.W * x
WORD = dict(jaw='jaw', mouth='cheek at mouth height', cheek='cheek under the eye', brow='hair at the brow', fringe='fringe', crown='crown', top='top of the head'); LOW, UP = ('mouth', 'cheek'), ('brow', 'fringe', 'crown', 'top')
def lean(v):
    """How much further back than her cheek her brow, fringe and crown lie, beside the drawing. A hat that stands out further than drawn says nothing about her head."""
    w = bands(v); hat = {n: v['built'][3][(HS >= BANDS[n][0]) & (HS <= BANDS[n][1])].mean() > .5 for n in UP}; a, b = [w[n] for n in LOW if w[n] == w[n]], [w[n] for n in UP if w[n] == w[n] and not (hat[n] and w[n] > 0)]; return w, hat, float(np.mean(a) - np.mean(b)) if a and b and not v['bald'] else np.nan
def say(H, V):
    """In words, thousandths of her height."""
    out = []
    for v in V:
        w, hat, L = lean(v); v['lean'] = L; cov = {n: np.median(v['drawn'][2][(HS >= BANDS[n][0]) & (HS <= BANDS[n][1])]) > .5 for n in LOW}; T = []
        for n, x in w.items():
            if not abs(x) > (.08 if BANDS[n][1] < 1 else .15) or v['bald'] and n in UP: continue
            T.append(f"her far {'hat, ' * bool(hat.get(n))}{WORD[n]} stands {abs(MM(H, x)):.0f} further {'out' if x > 0 else 'in' if BANDS[n][1] < 1 else 'back'} than drawn" + (', where a lock covers it: that lock is missing or too far out' if x > 0 and cov.get(n) and not v['bald'] else ''))
        out.append(f"  {v['name']} at {v['q'][0]:.0f} degrees: " + ('; '.join(T) or 'as drawn') + (f"\n    <- HER HEAD LEANS BACK: beside the drawing brow, fringe and crown lie {MM(H, L):.0f} further back than the cheek" if L > .2 else ''))
    return out
def rim(H, V):
    """What the pictures say of the far outline of cheek and jaw, for headfit.solve. Where a lock covers it the cheek may end anywhere behind it: then it counts only if hers does not even reach the lock."""
    out = []
    for v in V:
        if abs(v['q'][2]) > 6: continue
        d, b = v['drawn'], v['built']; k = (HS < .86) & (HS > .12) & (abs(d[0] - b[0]) < .5) & (True if v['bald'] else ~d[2] | (d[0] > b[0]))
        E = [(h, w - o[0]) for h, w in zip(HS[k], (d[0] - b[0])[k]) for _, o in [hf.rims(H, H.P, dict(yaw=v['q'][0], h=[h], want=[0.]))] if len(o)]      # from where the model's own edge is, by as much as the two pictures differ
        if len(E) > 2: out.append(dict(yaw=v['q'][0], h=[h for h, _ in E], want=[w for _, w in E]))
    return out
def agree(H, T, ws, V):
    """What front and side drawing say the far outline of a head must be at the angle of each three-quarter drawing: [(name, rows [(height, drawn, a round head's, a box's)])]."""
    foc = T['face_focus']; O = {}; eye = (H.P[H.iris[1][0]][1] - H.ny - .25 * H.W) / H.W if 1 in H.iris else 0
    for n, yaw in (('front', 0), ('side', 90)):
        I = cv2.imread(f'{ws}/ref/face_{n}.png', cv2.IMREAD_UNCHANGED).astype('f4'); s = I.shape[1] / foc[3]; q = np.array([yaw, 0, 0, s, 0, 0.]); q[4:] = I.shape[1] / 2 - hf.project(np.array([foc[:3]]), H.at, q)[0][0]; _, a, q = frame(I[..., :3], I[..., 3] / 255, q, H.W); O[n] = np.array([edge(a[int(y), :int(x) + 1][::-1]) / PX if 2 <= int(y) < N - 2 else np.nan for x, y in middle(H, q)])
    return [(v['name'], [(h, d, *expect(w, f, v['q'][0])) for h, d, w, f in zip(HS, v['drawn'][1], O['front'], O['side'])]) for v in V if not v['bald']]
def expect(w, f, yaw, c=1.):
    """The far outline at yaw of a head w wide to that side and f deep in front of the measure's middle line, c from there to its widest place: (round, as far out as any shape goes)."""
    a = np.radians(yaw); return np.hypot(w * np.cos(a), (f + c) * np.sin(a)) - c * np.sin(a), w * np.cos(a) + f * np.sin(a)
def beside(ws, H, S, n=400):
    """The share of her head whose colours are where the side drawing has them."""
    T = json.load(open(ws + '/ref/task.json')); foc = T['face_focus']; I = cv2.imread(ws + '/ref/face_side.png', cv2.IMREAD_UNCHANGED)
    if I is None: return 1.
    z = n / foc[3]; q = np.array([90, 0, 0, z, 0, 0.]); q[4:] = n / 2 - hf.project(np.array([foc[:3]]), H.at, q)[0][0]; I = cv2.resize(I.astype('f4'), (n, n), interpolation=cv2.INTER_AREA); P, K, _ = S.view(q, n); k = (K >= 0) & (I[..., 3] > 200) & (np.arange(n)[:, None] < q[5] + H.H * z); return float((np.linalg.norm(hf.labf(P) - hf.labf(I[..., :3].clip(0, 255).astype('u1')), axis=-1)[k] < 22).mean()) if k.any() else 1.
def finish(ws, H, S, V, c):
    """(what the far outline says in words, FACE.hair's rows or None); look_lean.jpg with the head as both corrections make it."""
    if not V: return ['no picture turned by 15 to 65 degrees in which both her irises are found: nothing said of the far outline'], None
    words = ['the far outline at three quarters, thousandths of her height (red drawn, green yours: out/look_lean.jpg):'] + say(H, V); old = {v['name']: bands(v) for v in V}; P = S.T.reshape(-1, 3).copy(); P[:, 1] += H.W * H.fade(P) @ c; S.T = P.reshape(-1, 3, 3); g = hair(H, S, V); most = 0 if g is None else np.abs(g).max()
    if g is not None and most > .06:                                    # what the side drawing has painted where it lies stays there: as much of it as that allows
        T0 = S.T; base = beside(ws, H, S)
        for t in (1, .8, .6, .5, .4, .3, .2, .1, 0):
            S.T = combed(H, S, T0, t * g)
            if not t or beside(ws, H, S) > base - .035: break
        g = g * t; most *= t
        if t < 1: words.append(f'  the hair is brought forward by {t:.0%} of what three quarters asks: more would move its locks away from where the side drawing has them. The two do not show one head of hair: give it body between front and side instead (locks that stand out there), or draw the side again')
    for v in V: v['first'], v['G0'] = v['built'], v['G']; v['G'], v['built'], v['hair'] = S.shown(v['q'], v['bald'], H)
    for v in V: a, b = old[v['name']], bands(v); words.append(f"  {v['name']} corrected: " + ', '.join(f'{n} {MM(H, a[n]):+.0f} -> {MM(H, b[n]):+.0f}' for n in a if a[n] == a[n] and b[n] == b[n] and (BANDS[n][1] < 1 or not v['bald'])))
    sheet(H, V, ws + '/out/look_lean.jpg'); json.dump({v['name']: dict(yaw=float(v['q'][0]), lean=float(v['lean']), before=old[v['name']], after=bands(v)) for v in V}, open(ws + '/out/lean.json', 'w'), indent=1, default=float)
    return words, [(float(h), *[round(float(x), 3) for x in r]) for h, r in zip(HH, g)] if most > .06 else None
def main():
    ws = os.path.abspath(sys.argv[1]); H, S, V = measure(ws); sheet(H, V, ws + '/out/look_lean.jpg'); print('\n'.join(say(H, V)))
    for v in V: print('  %-9s' % v['name'] + f"{v['q'][0]:.0f} deg  lean {v['lean']:+.2f}  " + '  '.join(f'{k} {x:+.2f}' for k, x in bands(v).items()))
    for n, R in agree(H, json.load(open(ws + '/ref/task.json')), ws, V):
        for b, (lo, hi) in BANDS.items():
            if lo > 1: x = np.array([[d - e, u - d] for h, d, e, u in R if lo <= h <= hi and d == d and u == u]); print(f'  {n} {b}: drawn beyond a round head by {np.median(x[:, 0]):+.2f}, room to the outermost any head has {np.median(x[:, 1]):+.2f}' if len(x) else f'  {n} {b}: -')
if __name__ == '__main__': main()
