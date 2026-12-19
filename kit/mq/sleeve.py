"""Wide sleeves as cloth. A sleeve glued to its arm goes wherever the arm goes: it dives into the skirt when the arm hangs lower than it was
modelled, and turns with every roll of the forearm (half the bag gone inside the skirt while every check was green). So:

  the sheet   the middle surface of the sleeve: columns from the arm's axis down to the hem (rows 0..1), from the armhole (s 0) to the cuff
              (s 1). As modelled it already hangs the way gravity wants it: that shape, turned to the arm's heading, is where it wants to be.
  the bones   three columns, each a tube bone `sleeve_left1t` (sits on the arm, never turns with it) and two hanging ones `.0 .1`
  the solve   a pendulum round the hanging shape, cloth that hardly stretches, the arm inside the tube, and the real sleeve surface kept
              outside the posed robe, sash and skirt (measured every frame from the meshes as a radius by height and direction)
rig.py builds sheet, bones and weights; clip.py runs the solve over a whole clip and bakes it on the bones (a game plays it like any other
bone, or runs the hanging ones as spring chains); lab and poses let it settle in a still pose."""
import math
import numpy as np
from mq import deps                                                    # SciPy, where Blender has none

SC = (0., .18, .36, .52, .68, .84, 1.); NT = 5; COLS = (2, 4, 6)               # the solve's columns, its rows, the columns that have bones
T_ = np.linspace(0, 1, NT)
def sm(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def nrm(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

# ------------------------------------------------------------ rig time: the sheet, its bones' places, the weights
def sheet(V, a0, el, wr, rad):
    """V: the sleeve's vertices at rest; a0, el, wr: shoulder, elbow, wrist; rad(u): the arm's own radius at length u. None: it does not hang."""
    a0, el, wr = (np.array(p, float) for p in (a0, el, wr)); La, Lb = np.linalg.norm(el - a0), np.linalg.norm(wr - el)
    e1 = wr - a0; e1[2] = 0; e1 = nrm(e1); e2 = np.array([-e1[1], e1[0], 0.]); up = np.array([0, 0, 1.])
    def axis(u): u = np.asarray(u, float)[..., None]; return np.where(u <= La, a0 + (el - a0) * u / La, el + (wr - el) * (u - La) / Lb)
    uu = np.linspace(0, (La + Lb) * 1.08, 220); AX = axis(uu); dd = np.linalg.norm(V[:, None] - AX[None], axis=2); u = uu[dd.argmin(1)]; dist = dd.min(1)
    q = np.stack([(V - a0) @ e1, V[:, 2]], 1); axq = np.stack([(AX - a0) @ e1, AX[:, 2]], 1); below = V[:, 2] < AX[dd.argmin(1), 2]
    depth = np.percentile(dist[below], 95) if below.sum() > 8 else 0.
    if depth < 2.6 * rad(La) or depth < .05: return None
    low = q[q[:, 1] < q[:, 1].min() + .008].mean(0); top = q[(q @ nrm((axq[-1] - axq[0])[None])[0]).argmax()]                                # the bag's corner, the cuff's upper edge
    f = np.linspace(0, 1, 200)[:, None]; ln = top + (low - top) * f; k = np.linalg.norm(ln[:, None] - axq[None], axis=2); u1 = float(uu[np.unravel_index(k.argmin(), k.shape)[1]])
    seam = q[q[:, 0] < q[:, 0].min() + .012]; pit = seam[seam[:, 1].argmin()]; u0 = float(uu[np.abs(axq[:, 0] - max(0., q[:, 0].min())).argmin()])
    ch = low - pit; cn = nrm(np.array([[ch[1], -ch[0]]]))[0]; mid = axq[len(axq) // 2]; cn = cn if (pit - mid) @ cn > 0 else -cn; L = np.linalg.norm(ch)
    tt = (q - pit) @ ch / L ** 2; ot = (q - pit) @ cn; X0 = np.zeros((len(SC), NT, 3))
    bul = [0.] + [max(0., float(np.max(ot[np.abs(tt - s) < .12], initial=0.))) for s in SC[1:-1]] + [0.]
    for i, s in enumerate(SC):
        R = axis(u0 + (u1 - u0) * s); h = pit + ch * s + cn * bul[i]; near = np.linalg.norm(q - h, axis=1) < .03; o2 = (V[near] - a0) @ e2; oh = (o2.min() + o2.max()) / 2 if near.any() else 0.
        H = a0 + e1 * h[0] + e2 * oh; H[2] = h[1]; X0[i] = R + (H - R) * T_[:, None]
    # every vertex: its place on the sheet (s, t), above the arm t < 0
    gs = np.linspace(0, 1, 81); gt = np.linspace(-.7, 1.12, 120); G = np.stack([np.interp(gs, SC, X0[:, 0, k]) for k in range(3)], 1); E = np.stack([np.interp(gs, SC, X0[:, -1, k]) for k in range(3)], 1)
    P = G[:, None] + (E - G)[:, None] * gt[None, :, None]; Pq = np.stack([(P - a0) @ e1, P[..., 2]], -1).reshape(-1, 2)
    from scipy.spatial import cKDTree
    j = cKDTree(Pq).query(q)[1]; sv, tv = gs[j // len(gt)], gt[j % len(gt)]
    cl = np.linalg.norm(X0[:, -1] - X0[:, 0], axis=1); tube = np.array([np.percentile(dist[(np.abs(sv - s) < .14) & (tv < .02)], 60) if ((np.abs(sv - s) < .14) & (tv < .02)).sum() > 3 else .03 for s in SC])
    us = u0 + (u1 - u0) * np.array(SC); slack = np.array([max(.002, .6 * (r - rad(x))) for r, x in zip(tube, us)]) * sm(np.array(SC) / .3); slack = np.minimum(slack, .016)
    return dict(X0=X0.tolist(), us=us.tolist(), La=float(La), tube=tube.tolist(), slack=slack.tolist(), s=sv.tolist(), t=tv.tolist(), length=cl.tolist(), e1=e1.tolist())

def weights(sh, nm, shoulder):
    """Bone names and weights of the sleeve's vertices: hats along the arm, tube to hem down the column."""
    s, t = np.array(sh['s']), np.array(sh['t']); knots = [0.] + [SC[c] for c in COLS]; H = np.zeros((len(s), len(knots)))
    for k in range(len(knots)):
        a = sm((s - knots[k - 1]) / (knots[k] - knots[k - 1])) if k else np.ones(len(s)); b = 1 - sm((s - knots[k]) / (knots[k + 1] - knots[k])) if k + 1 < len(knots) else np.ones(len(s)); H[:, k] = np.where(s <= knots[k], a, b)
    sewn = 1 - sm((t - .22) / .4); H[:, 1] += H[:, 0] * (1 - sewn); H[:, 0] *= sewn      # sewn to the robe only at the top: below, the first column carries the open edge
    H /= H.sum(1, keepdims=True); L = np.interp(s, SC, sh['length']); r = np.interp(s, SC, sh['tube']); d = t * L
    tb = 1 - sm((d - .2 * r) / (2.2 * r)); lo = sm((t - .34) / .6) * (1 - tb); md = np.clip(1 - tb - lo, 0, 1)
    names = [shoulder]; W = [H[:, 0]]
    for k in range(len(COLS)): names += [f'{nm}{k + 1}t', f'{nm}{k + 1}.0', f'{nm}{k + 1}.1']; W += [H[:, k + 1] * tb, H[:, k + 1] * md, H[:, k + 1] * lo]
    return names, np.stack(W, 1)

def places(sh, el, wr, a0):
    """[(name suffix, head, tail, parent suffix or 'arm' / 'fore', roll normal)] of the sheet's bones."""
    X = np.array(sh['X0']); out = []; F = frames_rest(sh, np.array(a0), np.array(el), np.array(wr))
    for k, c in enumerate(COLS):
        tg = F['tan'][c]; n = F['Tn'][k]; out.append((f'{k + 1}t', X[c, 0], X[c, 0] + tg * .03, 'arm' if sh['us'][c] < sh['La'] else 'fore', n))
        out.append((f'{k + 1}.0', X[c, 0], X[c, 2], f'{k + 1}t', F['Sn'][k][0])); out.append((f'{k + 1}.1', X[c, 2], X[c, 4], f'{k + 1}.0', F['Sn'][k][1]))
    return out

def tangents(sh, d0, d1):
    """The arm's direction at each column: the upper arm's, the forearm's, blended round the elbow."""
    us = np.array(sh['us']); w = sm((us - sh['La']) / .05 * .5 + .5)[:, None]; return nrm(d0 * (1 - w) + d1 * w)

def normals(P, tan):
    """Tube normals of the bone columns, sheet normals of their two hanging bones."""
    Tn, Sn = [], []
    for c in COLS:
        Tn.append(nrm(np.cross(tan[c], P[c, 2] - P[c, 0]))); r = []
        for a, b in ((0, 2), (2, 4)):
            m = (a + b) // 2; row = (P[c + 1, m] - P[c - 1, m]) if c + 1 < len(P) else (P[c, m] - P[c - 1, m]) ; r.append(nrm(np.cross(nrm(row) + .6 * tan[c], P[c, b] - P[c, a])))
        Sn.append(r)
    return np.array(Tn), np.array(Sn)

def frames_rest(sh, a0, el, wr):
    X = np.array(sh['X0']); tan = tangents(sh, nrm(el - a0), nrm(wr - el)); Tn, Sn = normals(X, tan); return dict(tan=tan, Tn=Tn, Sn=Sn)

def basis(y, n):
    """Rotation whose columns are y, z = n made square to it, and their cross."""
    z = nrm(n - y * np.sum(n * y, -1, keepdims=True)); return np.stack([np.cross(y, z), y, z], -1)

# ------------------------------------------------------------ clip time
def skin_table(o, bones):
    """(bone index, weight) of every vertex, four at most."""
    gi = {g.index: bones.get(g.name, -1) for g in o.vertex_groups}; n = len(o.data.vertices); I = np.zeros((n, 4), int); W = np.zeros((n, 4))
    for v in o.data.vertices:
        g = sorted(((x.weight, gi[x.group]) for x in v.groups if gi.get(x.group, -1) >= 0), reverse=True)[:4]
        for k, (w, b) in enumerate(g): I[v.index, k] = b; W[v.index, k] = w
    return I, W / np.maximum(W.sum(1, keepdims=True), 1e-9)

def lbs(X, I, W, M):
    """Skinned points. M: bones x 3 x 4 (posed times rest inverse)."""
    A = M[I]; return np.einsum('nk,nkij,nj->ni', W, A[..., :3], X) + np.einsum('nk,nki->ni', W, A[..., 3])

W0 = 8.6; Z_AIR = .12; Z_REL = .5; INERT = .35; VMAX = 2.4; SUB = 12; DZ = .01; NTH = 56; GAP = .004; CONE = math.cos(math.radians(36))      # pendulum (rad/s) and its damping against the air and the arm, how much of the body's own travel the cloth feels (all of it cracks like a whip in a jump), its fastest, steps a frame, the trunk's grid, cloth to cloth, how far a bag may fly from hanging

class Sleeves:
    def __init__(s, arm, info, objs):
        s.on = bool(info.get('sheets'))
        if not s.on: return
        B = arm.data.bones; s.names = [b.name for b in B]; s.bi = {n: i for i, n in enumerate(s.names)}; s.rest = np.array([np.array(b.matrix_local) for b in B]); s.ri = np.linalg.inv(s.rest); s.par = [s.bi[b.parent.name] if b.parent else -1 for b in B]
        cls = info['classes']; s.sl = []
        for part, sh in info['sheets'].items():
            o = objs[part]; sd = sh['side']; nm = sh['name']; J = lambda b, e='head_local': np.array(getattr(B[sd + b], e)); a0, el, wr = J('UpperArm'), J('LowerArm'), J('LowerArm', 'tail_local')
            X0 = np.array(sh['X0']); F = frames_rest(sh, a0, el, wr); us = np.array(sh['us']); ib = [s.bi[f'{nm}{k + 1}{x}'] for k in range(len(COLS)) for x in ('t', '.0', '.1')]
            V = np.array([v.co for v in o.data.vertices]); I, W = skin_table(o, s.bi); sv, tv = np.array(sh['s']), np.clip(np.array(sh['t']), 0, 1)
            si = np.clip(np.searchsorted(SC, sv) - 1, 0, len(SC) - 2); fs = (sv - np.array(SC)[si]) / (np.array(SC)[si + 1] - np.array(SC)[si]); tj = np.minimum((tv * (NT - 1)).astype(int), NT - 2); ft = tv * (NT - 1) - tj
            N = np.zeros((len(V), len(SC) * NT)); r = np.arange(len(V))
            for a, wa in ((0, 1 - fs), (1, fs)):
                for b, wb in ((0, 1 - ft), (1, ft)): N[r, (si + a) * NT + tj + b] += wa * wb
            s.sl.append(dict(part=part, sd=sd, sh=sh, X0=X0, a0=a0, el=el, wr=wr, F=F, us=us, La=sh['La'], slack=np.array(sh['slack']), ib=ib, V=V, I=I, W=W, N=N, N2=np.maximum((N ** 2).sum(1), 1e-6), s=sv, free=sm((sv - .1) / .25), k=np.arange(0, len(V), max(1, len(V) // 300)), up=s.bi[sd + 'UpperArm'], fo=s.bi[sd + 'LowerArm'], so=s.bi[sd + 'Shoulder'],
                             Rt=basis(F['tan'][list(COLS)], F['Tn']), Rs=[basis(nrm(np.stack([X0[c, 2] - X0[c, 0], X0[c, 4] - X0[c, 2]])), F['Sn'][k]) for k, c in enumerate(COLS)], upw=(us <= sh['La'])))
        # the trunk: points spread over the robe, the sash and the skirt, skinned once a frame
        s.tr = []
        for n, c in cls.items():
            o = objs.get(n)
            if o is None or c not in ('cloth', 'band', 'skirt') or o.get('face_mode') == 'swap': continue
            V = np.array([v.co for v in o.data.vertices]); I, W = skin_table(o, s.bi); Q = []
            for p in o.data.polygons:
                v = list(p.vertices)
                for a, b, d in [(v[0], v[i], v[i + 1]) for i in range(1, len(v) - 1)]:
                    k = max(1, int(np.ceil(max(np.linalg.norm(V[a] - V[b]), np.linalg.norm(V[b] - V[d]), np.linalg.norm(V[a] - V[d])) / .008)))
                    Q += [(a, b, d, 1 - (i + j) / k, i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]
            Q = np.array(Q); s.tr.append((V, I, W, Q[:, :3].astype(int), Q[:, 3:]))
        s.spine = [s.bi[b] for b in ('hips', 'spine', 'chest', 'upperChest', 'neck') if b in s.bi]; s.zr = None
        R = np.repeat(np.eye(4)[None, :3], len(s.names), 0); H = s.trunk(R)
        for L in s.sl: L['allow'] = np.maximum(s.pen(L['V'], H)[0], 0) * 1. ; L['allow'] = np.where(L['free'] < .05, 9., L['allow'])
        ids = lambda f: np.array([(a[0] * NT + a[1], b[0] * NT + b[1]) for a, b in f]); ns = len(SC); s.con = []
        def add(pairs, lo, hi):
            col = {}
            for a, b in pairs:                                              # colours: no two constraints of a batch share a point
                k = 0
                while any(p in col.setdefault(k, set()) for p in (a, b)): k += 1
                col[k] |= {a, b}; s.con_.setdefault(k, []).append((a, b))
            for v in s.con_.values(): s.con.append((ids(v), lo, hi))
            s.con_ = {}
        s.con_ = {}
        add([((i, j), (i, j + 1)) for i in range(1, ns) for j in range(NT - 1)], .94, 1.015); add([((i, j), (i + 1, j)) for i in range(ns - 1) for j in range(1, NT)], .72, 1.03)
        add([((i, j), (i + 1, j + 1)) for i in range(ns - 1) for j in range(NT - 1)] + [((i, j + 1), (i + 1, j)) for i in range(ns - 1) for j in range(NT - 1)], .74, 1.07); add([((i, j), (i, j + 2)) for i in range(1, ns) for j in range(NT - 2)], .95, 1.02)
        add([((i, j), (i, j + 3)) for i in range(1, ns) for j in range(NT - 3)], .94, 1.02); add([((i, 0), (i, NT - 1)) for i in range(1, ns)], .93, 1.02)      # a hanging edge stays nearly straight: the skirt turns it outward, never into an S
        for L in s.sl: X = L['X0'].reshape(-1, 3); L['l0'] = [np.linalg.norm(X[c[:, 0]] - X[c[:, 1]], axis=1) for c, _, _ in s.con]

    # ---- the trunk as a radius by height and direction
    def trunk(s, M):
        P = []
        for V, I, W, f, w in s.tr: X = lbs(V, I, W, M); P.append((X[f] * w[..., None]).sum(1))
        P = np.concatenate(P); jo = np.array([M[b, :, :3] @ s.rest[b][:3, 3] + M[b, :, 3] for b in s.spine]); z = np.arange(P[:, 2].min() - DZ, P[:, 2].max() + 2 * DZ, DZ); o = np.argsort(jo[:, 2]); cx, cy = np.interp(z, jo[o, 2], jo[o, 0]), np.interp(z, jo[o, 2], jo[o, 1])
        zi = np.clip(((P[:, 2] - z[0]) / DZ).round().astype(int), 0, len(z) - 1); dx, dy = P[:, 0] - cx[zi], P[:, 1] - cy[zi]; th = ((np.arctan2(dy, dx) / (2 * math.pi) * NTH).round().astype(int)) % NTH; R = np.zeros((len(z), NTH)); np.maximum.at(R, (zi, th), np.hypot(dx, dy))
        for _ in range(3):
            E = R == 0
            if not E.any(): break
            R = np.where(E, np.maximum.reduce([np.roll(R, 1, 1), np.roll(R, -1, 1)]), R)
        S = (np.roll(R, 1, 1) + np.roll(R, -1, 1) + 2 * R) / 4; S = np.vstack([S[:1], (S[:-2] + S[2:] + 2 * S[1:-1]) / 4, S[-1:]]); return dict(z0=z[0], c=np.stack([cx, cy], 1), R=np.maximum(S, R * .985))

    def pen(s, X, H, H1=None, f=0.):
        """How deep points are inside the trunk, and the way out (level)."""
        def one(H):
            k = np.clip((X[:, 2] - H['z0']) / DZ, 0, len(H['R']) - 1.001); i = k.astype(int); a = k - i; c = H['c'][i] * (1 - a[:, None]) + H['c'][i + 1] * a[:, None]; d = X[:, :2] - c; r = np.hypot(d[:, 0], d[:, 1]); t = np.arctan2(d[:, 1], d[:, 0]) / (2 * math.pi) * NTH
            j = np.floor(t).astype(int); b = t - j; j0, j1 = j % NTH, (j + 1) % NTH; Rr = (H['R'][i, j0] * (1 - b) + H['R'][i, j1] * b) * (1 - a) + (H['R'][i + 1, j0] * (1 - b) + H['R'][i + 1, j1] * b) * a
            out = X[:, 2] < H['z0'] - DZ; return np.where(out, -1., Rr - r), d / np.maximum(r, 1e-6)[:, None]
        p, d = one(H)
        if H1 is not None and f > 0: p1, d1 = one(H1); p = p * (1 - f) + p1 * f; d = d * (1 - f) + d1 * f
        return p, np.concatenate([d, np.zeros((len(d), 1))], 1)

    # ---- one frame's targets
    def aim(s, L, M, last):
        up, fo = M[L['up']], M[L['fo']]; at = np.where(L['upw'][:, None], (L['X0'][:, 0] @ up[:, :3].T) + up[:, 3], (L['X0'][:, 0] @ fo[:, :3].T) + fo[:, 3]); d0, d1 = up[:, :3] @ nrm(L['el'] - L['a0']), fo[:, :3] @ nrm(L['wr'] - L['el']); tan = tangents(L['sh'], d0, d1)
        hd = tan.copy(); hd[:, 2] = 0; k = np.linalg.norm(hd, axis=1, keepdims=True); hd = nrm(hd + last * .22 * np.clip(1 - k / .5, 0, 1)) ; e1 = np.array(L['sh']['e1']); e2 = np.array([-e1[1], e1[0], 0.]); h2 = np.stack([-hd[:, 1], hd[:, 0], 0 * hd[:, 0]], 1)
        D = L['X0'] - L['X0'][:, :1]; turn = lambda Q, h, r: (Q @ e1)[..., None] * h + (Q @ e2)[..., None] * r
        O = np.zeros_like(D); O[0] = turn(D[0], hd[0], h2[0])               # the hem walks the same way as the arm, at its own (shorter) length: round a folded elbow it takes the inside
        for i in range(1, len(SC)): h = nrm(hd[i] + hd[i - 1]); O[i] = O[i - 1] + turn(D[i] - D[i - 1], h, np.array([-h[1], h[0], 0.]))
        G = at[:, None] + O + D[..., 2:3] * np.array([0, 0, 1.])
        for i in range(1, len(SC)):                                          # never folded back along the arm: a raised forearm carries its bag sideways, a hanging one keeps it open
            c = G[i, -1] - G[i, 0]; n = nrm(c); t = tan[i]; a = math.degrees(math.acos(np.clip(n @ t, -1, 1))); lim = min(max(a, 34.), 118.)
            if abs(lim - a) > .1:
                p = n - t * (n @ t); ln = np.linalg.norm(p); p = p / ln if ln > .05 else nrm(hd[i] - t * (hd[i] @ t)); m = t * math.cos(math.radians(lim)) + p * math.sin(math.radians(lim)); R = rot_between(n, m); G[i] = G[i, 0] + (G[i] - G[i, 0]) @ R.T
        so = M[L['so']]; w = sm((T_ - .2) / .4)[:, None]; G[0] = (L['X0'][0] @ so[:, :3].T + so[:, 3]) * (1 - w) + G[0] * w
        K = G.copy()                                                          # what this cloth can do: the wanted shape pulled within its own lengths, the arm and the armhole holding still
        for _ in range(14): s.yarn(G, L); G += .06 * (K - G); G[:, 0] = at; G[0] = K[0] * (1 - w) + G[0] * w
        return G, at, tan, hd

    def bones(s, L, P, tan):
        """The sheet's bones as 3 x 4 matrices (posed times rest inverse)."""
        Tn, Sn = normals(P, tan); out = np.zeros((len(COLS) * 3, 3, 4)); RT = basis(tan[list(COLS)], Tn)
        for k, c in enumerate(COLS):
            R = RT[k] @ L['Rt'][k].T; out[3 * k, :, :3] = R; out[3 * k, :, 3] = P[c, 0] - R @ L['X0'][c, 0]; y = nrm(np.stack([P[c, 2] - P[c, 0], P[c, 4] - P[c, 2]])); F = basis(y, Sn[k])
            for j in (0, 1): R = F[j] @ L['Rs'][k][j].T; out[3 * k + 1 + j, :, :3] = R; out[3 * k + 1 + j, :, 3] = P[c, 2 * j] - R @ L['X0'][c, 2 * j]
        return out

    def yarn(s, P, L):
        """Cloth hardly stretches, and gathers only so much: every thread back within its limits, one colour after another."""
        Q = P.reshape(-1, 3)
        for (c, lo, hi), l0 in zip(s.con, L['l0']):
            d = Q[c[:, 1]] - Q[c[:, 0]]; ln = np.linalg.norm(d, axis=1); e = np.where(ln > l0 * hi, ln - l0 * hi, np.where(ln < l0 * lo, ln - l0 * lo, 0.))
            if e.any(): g = d * (e / np.maximum(ln, 1e-9) * .5)[:, None]; Q[c[:, 0]] += g; Q[c[:, 1]] -= g

    def hold(s, P, G, at, tan, L):
        """The tube stays round the arm: free to shift by its slack, hardly along it; the armhole is sewn on."""
        o = P[:, 0] - at; al = np.sum(o * tan, 1, keepdims=True); pe = o - al * tan; r = np.linalg.norm(pe, axis=1, keepdims=True); pe = pe * np.minimum(1, L['slack'][:, None] / np.maximum(r, 1e-9)); P[:, 0] = at + pe + tan * np.clip(al, -.004, .004); w = sm((T_ - .2) / .4)[:, None]; P[0] = G[0] * (1 - w) + P[0] * w
        a, g = P[:, -1] - P[:, 0], G[:, -1] - G[:, 0]; c = np.sum(nrm(a) * nrm(g), 1)      # a bag flies up only so far
        for i in np.where(c < CONE)[0]: n, m = nrm(a[i]), nrm(g[i]); p = nrm(n - m * (n @ m)); R = rot_between(n, m * CONE + p * math.sqrt(1 - CONE ** 2)); P[i] = P[i, 0] + (P[i] - P[i, 0]) @ R.T

    def clear(s, L, P, M, tan, H, H1, f, k=1.):
        """Push the sheet until the sleeve's surface is out of the trunk."""
        M2 = M.copy(); M2[L['ib']] = s.bones(L, P, tan); q = L['k']; X = lbs(L['V'][q], L['I'][q], L['W'][q], M2); p, d = s.pen(X, H, H1, f); p = np.minimum(p + GAP - L['allow'][q], .05) * L['free'][q]; m = p > 0
        if not m.any(): return 0.
        N = L['N'][q][m]; c = (p[m, None] * d[m]); w = N.sum(0); hit = w > 1e-6; mx = np.zeros((len(w), 3)); mx[hit] = (N.T @ c)[hit] / w[hit][:, None]; big = (N * p[m, None]).max(0); ln = np.linalg.norm(mx, axis=1); mx[hit] *= np.minimum(3., big[hit] / np.maximum(ln[hit], 1e-6))[:, None]
        Q = P.reshape(-1, 3); Q += mx * k; far = m & (L['s'][q] > .45); return float(p[far].max()) if far.any() else 0.      # reported: the part that should hang free, not the armhole

    def run(s, Ms, fps=30, pre=0, loop=0, sub=SUB):
        """Ms: bone matrices (posed times rest inverse, world) frame by frame, the first `pre` only to settle. Returns for each later frame
        {bone index: 3 x 4}; a loop of `loop` frames comes back to where it began."""
        Ms = np.asarray(Ms)[:, :, :3]; n = len(Ms); TR = [s.trunk(M) for M in Ms]; dt = 1 / fps / sub; out = [{} for _ in range(n - pre)]; s.deep = 0.
        for L in s.sl:
            last = np.repeat(np.array(L['sh']['e1'])[None], len(SC), 0); T = []
            for M in Ms: t = s.aim(L, M, last); last = t[3]; T.append(t)
            P = T[0][0].copy(); V = np.zeros_like(P); rec = []; a1 = math.exp(-2 * Z_AIR * W0 * dt); a2 = math.exp(-2 * Z_REL * W0 * dt)
            for f in range(n):
                T0, T1 = T[max(0, f - 1)], T[f]; H0, H1 = TR[max(0, f - 1)], TR[f]; va = (T1[1] - T0[1])[:, None] * fps
                cb = s.bi['upperChest']; ch = lambda M: M[cb, :, :3] @ s.rest[cb][:3, 3] + M[cb, :, 3]; go = (ch(Ms[f]) - ch(Ms[max(0, f - 1)])) * (1 - INERT); va = va - go * fps      # carried along for the most part
                for k in range(sub):
                    x = (k + 1) / sub; G = T0[0] + (T1[0] - T0[0]) * x; at = T0[1] + (T1[1] - T0[1]) * x; tan = nrm(T0[2] + (T1[2] - T0[2]) * x); V = (va + (V - va) * a2) * a1; P = P + go / sub; V = V + W0 * W0 * (G - P) * dt; old = P.copy(); P = P + V * dt
                    s.hold(P, G, at, tan, L)
                    s.yarn(P, L)
                    s.hold(P, G, at, tan, L)
                    if k % 3 == 2: M = Ms[max(0, f - 1)] + (Ms[f] - Ms[max(0, f - 1)]) * x; s.clear(L, P, M, tan, H0, H1, x); s.hold(P, G, at, tan, L)
                    V = (P - old) / dt; sp = np.linalg.norm(V, axis=-1, keepdims=True); V *= np.minimum(1, VMAX / np.maximum(sp, 1e-9))
                if f >= pre: rec.append(P - T1[0])
            if loop:
                K = min(8, loop // 3)
                for j in range(K): w = sm((j + 1) / (K + 1)); i = len(rec) - K + j; rec[i] = rec[i] * (1 - w) + rec[0] * w
            R_ = np.array(rec); n_ = len(R_); g_ = np.array([.07, .24, .38, .24, .07]); ix = lambda k: np.arange(n_) + k; R_ = sum(w * R_[ix(k) % n_ if loop else np.clip(ix(k), 0, n_ - 1)] for k, w in zip(range(-2, 3), g_)); rec = list(R_)      # cloth pulled taut snaps in one frame: eased over its neighbours, both ways, so nothing lags
            for i, o in enumerate(rec):
                G, at, tan, _ = T[pre + i]; P = G + o; s.hold(P, G, at, tan, L)
                for _ in range(3): d = s.clear(L, P, Ms[pre + i], tan, TR[pre + i], None, 0., .8); s.hold(P, G, at, tan, L)
                s.deep = max(s.deep, d); MB = s.bones(L, P, tan)
                for b, m in zip(L['ib'], MB): out[i][b] = m
        return out

    def local(s, out, M):
        """The solved bones as their own pose channels: {name: 4 x 4 basis} against their posed parents."""
        W = {}; E = lambda a: np.vstack([a, [0, 0, 0, 1.]])
        for b, m in out.items():
            p = s.par[b]; pm = E(out[p]) if p in out else E(M[p][:3]); W[s.names[b]] = s.ri[b] @ np.linalg.inv(pm) @ E(m) @ s.rest[b]
        return W

def rot_between(a, b):
    v = np.cross(a, b); c = float(a @ b); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / max(1e-6, 1 + c)

def settle(arm, info, objs, frames=26):
    """A still pose: let the sleeves come to rest in it (lab, poses)."""
    from mathutils import Matrix
    S = Sleeves(arm, info, objs)
    if not S.on: return
    M = matrices(arm, S); o = S.run([M] * (frames + 1), pre=frames, sub=8)[0]
    for n, m in S.local(o, M).items(): arm.pose.bones[n].matrix_basis = Matrix(m.tolist())

def matrices(arm, S): return np.array([np.array(arm.pose.bones[n].matrix) @ S.ri[i] for i, n in enumerate(S.names)])
