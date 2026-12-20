# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "scipy", "opencv-python-headless"]
# ///
"""How her hair, skirt and sleeves move in a film of her.   filmcloth.py WORKSPACE NAME
A film's cloth is drawn by somebody who knows how cloth falls; it is followed, not simulated. Hair and skirt: thousands of tracked points a frame, each known to hang on certain bones (filmpts.py); the bones are turned until the points land where the film shows
them, in all views at once. Wide sleeves: white on white, they turn inside out as an arm goes up and no tracker follows that; so besides the points it is sure of, the outline in each view, which the cloth solver (sleeve.py) is led by.
-> out/film/NAME.cloth.json (hair and skirt: a direction a bone a frame, as head or hips see it; mq/keep.py puts it into the clip), out/film/NAME.guide.npz (the sleeves; her own, read when the clip is baked)."""
import sys, os, json, time
import numpy as np, torch, cv2
from scipy import ndimage
torch.set_num_threads(4); WS, name = os.path.abspath(sys.argv[1]), sys.argv[2]; O = f'{WS}/out/film/'; P = np.load(O + 'pts.npz'); F = np.load(f'{O}{name}.fit.npz'); T0 = time.time()
if 'cloth' not in P.files: sys.exit('out/film/pts.npz is of an older kit: ./mq.sh film-start')
G = torch.tensor(F['G'], dtype=torch.float32); T = len(G); bones = [str(b) for b in P['bones']]; ix = {b: i for i, b in enumerate(bones)}; G0 = torch.tensor(P['G0'], dtype=torch.float32); D0 = G @ torch.linalg.inv(torch.tensor(P['rest'], dtype=torch.float32)); DM = G @ torch.linalg.inv(G0); objs = np.array([str(o) for o in P['objects']])
CB = [str(b) for b in P['cloth']]; nb = len(CB); par = [int(x) for x in P['cloth_par']]; rest = torch.tensor(P['cloth_rest'], dtype=torch.float32); iG0c = torch.linalg.inv(torch.tensor(P['cloth_G0'], dtype=torch.float32).reshape(-1, 4, 4)); Rrest = None
SM = lambda x: x * x * (3 - 2 * x); cap = cv2.VideoCapture(f'{O}{name}.mp4'); V = []
while True:
    ok, f = cap.read()
    if not ok: break
    V.append(f)
def tracks(n, keep):
    """Where these points of the start picture are in each frame, and how sure: the film followed from both its ends."""
    Z = np.load(f'{O}{name}.{n}.trk.npz'); px = P[n + '_px'][keep]; K = Z['full'][1] / Z['size'][1]; t = len(Z['flow']); gi = np.clip((px[:, 1] / K / 2).round().astype(int), 0, Z['flow'].shape[2] - 1); gj = np.clip((px[:, 0] / K / 2).round().astype(int), 0, Z['flow'].shape[3] - 1); px_ = P[n + '_cam'][9]
    g = lambda k: np.nan_to_num(Z[k][:, :, gi, gj].astype(np.float32)).transpose(0, 2, 1) * K + px[None]; h = lambda k: np.nan_to_num(Z[k][:, gi, gj].astype(np.float32)); q, c = g('flow'), h('conf')
    if 'flow2' in Z.files:
        q2, c2 = g('flow2'), h('conf2'); s = SM(np.linspace(0, 1, t))[:, None]; w1, w2 = c * (1 - s) + 1e-4, c2 * s + 1e-4; d = np.linalg.norm(q - q2, axis=-1) / px_ * 1000; agree = np.exp(-.5 * (np.maximum(d - 5, 0) / 10) ** 2); q = (q * w1[..., None] + q2 * w2[..., None]) / (w1 + w2)[..., None]; c = (w1 * c + w2 * c2) / (w1 + w2) * agree
    return q, np.clip((c - .4) / .5, 0, 1)
J = {v['name']: v for v in json.load(open(O + 'cams.json'))['views']}
pal = {}                                                               # what colour each thing has in the first frame: cloth, and everything that is not
f0 = cv2.cvtColor(V[0], cv2.COLOR_BGR2LAB).astype(np.float32)
for n in ('front', 'side'):
    b = J[n]['box']; ob = objs[P[n + '_ob']]; px = P[n + '_px'].astype(int)
    for (x, y), o in zip(px, ob): k = 'sleeve' if o.startswith(('sleeve', 'kosode')) else 'hair' if o.startswith('hair') else 'skirt' if o.startswith(('hakama', 'skirt', 'obi', 'bow')) else 'skin' if o.startswith(('face', 'hand', 'body', 'ear')) else None; k and pal.setdefault(k, []).append(f0[min(y + b[1], f0.shape[0] - 1), min(x + b[0], f0.shape[1] - 1)])
edge = f0[:40, J['front']['box'][0] + 8:J['front']['box'][0] + 120].reshape(-1, 3); pal['air'] = list(edge)
from scipy.cluster.vq import kmeans2
names = []; cen = []
for k, v in pal.items():
    v = np.array(v) + np.random.default_rng(0).normal(0, .3, (len(v), 3)); m = kmeans2(v, min(3, max(1, len(v) // 40)), seed=1, minit='++')
    for c, cnt_ in zip(m[0], np.bincount(m[1], minlength=len(m[0]))):
        if cnt_ > .08 * len(v): names.append(k); cen.append(c)
cen = np.array(cen); which = np.array([['sleeve', 'hair', 'skirt', 'skin', 'air'].index(k) for k in names])
KIND = ['sleeve', 'hair', 'skirt', 'skin', 'air']; Q = 4; LAB = {}
for n in ('front', 'side'):
    b = J[n]['box']; H, W = b[3] // Q, b[2] // Q; LAB[n] = np.zeros((T, H, W), np.uint8)
    for t in range(T): f = V[min(t, len(V) - 1)][b[1]:b[1] + b[3], b[0]:b[0] + b[2]]; x = cv2.cvtColor(cv2.medianBlur(f, 5), cv2.COLOR_BGR2LAB).astype(np.float32)[Q // 2::Q, Q // 2::Q][:H, :W]; LAB[n][t] = which[((x[:, :, None] - cen) ** 2).sum(-1).argmin(-1)]

# ------------------------------------------------------------ hair and skirt
VW = []
for n in ('front', 'side', 'face'):
    c = P[n + '_c']; ob = objs[P[n + '_ob']]; k = (c.sum(1) > .3) & (P[n + '_n'] > .1)
    if n == 'face': k &= np.char.startswith(ob.astype(str), 'hair')
    own = c.argmax(1); rng = np.random.default_rng(1)
    for b in range(nb): i = np.flatnonzero(k & (own == b)); k[rng.permutation(i)[90:]] = False
    if k.sum() < 8: continue
    q, cf = tracks(n, k); cam = P[n + '_cam']; sk = np.char.startswith(ob[k].astype(str), 'hair')
    VW.append(dict(name=n, p=torch.tensor(P[n + '_p'][k], dtype=torch.float32), c=torch.tensor(c[k], dtype=torch.float32), w=torch.tensor(P[n + '_w'][k, :-1] * 1., dtype=torch.float32), q=torch.tensor(q, dtype=torch.float32), cf=torch.tensor(cf, dtype=torch.float32), r=torch.tensor(cam[:3], dtype=torch.float32), u=torch.tensor(cam[3:6], dtype=torch.float32), o=torch.tensor(cam[6:9], dtype=torch.float32), px=float(cam[9]), wh=cam[10:12], own=torch.tensor(own[k])))
out = dict(cloth={}, sure={})
def main_of(b):
    while par[b] >= 0: b = par[b]
    return -1 - par[b]
if nb and VW:
    mn = torch.tensor([main_of(b) if par[b] != -999 else ix['hips'] for b in range(nb)]); order = sorted(range(nb), key=lambda b: CB[b].rsplit('.', 1)[1]); dirs = rest[:, 1] - rest[:, 0]; ln = dirs.norm(dim=-1, keepdim=True); d0 = dirs / ln; hip = rest[[b for b in range(nb) if par[b] < 0]][:, 0].mean(0) if nb else None
    skirt = [i for i, b in enumerate(CB) if b.startswith('skirt')]; cen = rest[skirt][:, 0].mean(0) if skirt else torch.zeros(3); rad = rest[:, 0] - (cen if skirt else torch.zeros(3)); hc = torch.tensor(P['rest'][ix['head']][:3, 3], dtype=torch.float32); isk = torch.tensor([b.startswith('skirt') for b in CB]); rad = torch.where(isk[:, None], rad, rest[:, 0] - hc - torch.tensor([0., -.06, 0.])); rad[:, 2] = 0
    e1 = rad - (rad * d0).sum(-1, keepdim=True) * d0; e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp_min(1e-6); e2 = torch.linalg.cross(d0, e1)      # away from her, and round her
    RM = D0[:, mn, :3, :3]; A = torch.zeros(T, nb, 2, requires_grad=True); I3 = torch.eye(3)
    top, low_ = rest[:, 0], rest[:, 1]; last = {}
    for b in range(nb): last[CB[b].rsplit('.', 1)[0]] = max(last.get(CB[b].rsplit('.', 1)[0], b), b, key=lambda x: CB[x])
    sq = torch.ones(T, nb)                                                  # a skirt too long for a crouch is squashed, as in clip.py
    for b in skirt:
        e = last[CB[b].rsplit('.', 1)[0]]; b0 = next(x for x in skirt if CB[x].rsplit('.', 1)[0] == CB[b].rsplit('.', 1)[0] and par[x] < 0); at = lambda x: torch.einsum('tij,j->ti', D0[:, ix['hips'], :3, :3], x) + D0[:, ix['hips'], :3, 3]; z0, z1 = at(rest[b0, 0])[:, 2], at(rest[e, 1])[:, 2]; sq[:, b] = ((z0 - .016) / (z0 - z1).clamp_min(1e-6)).clamp(.6, 1.)
    def swing(a, b):
        """The least turn from direction a to direction b."""
        v = torch.linalg.cross(a, b); c = (a * b).sum(-1); K = torch.zeros(*v.shape[:-1], 3, 3); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -v[..., 2], v[..., 1], v[..., 2], -v[..., 0], -v[..., 1], v[..., 0]; return I3 + K + K @ K / (1 + c).clamp_min(.05)[..., None, None]
    def pose(A):
        v = d0 + A[..., :1] * e1 + A[..., 1:] * e2; v = v / v.norm(dim=-1, keepdim=True); want = torch.einsum('tbij,tbj->tbi', RM, v); M = [None] * nb; tail = [None] * nb
        for b in order:
            hd = torch.einsum('tij,j->ti', D0[:, mn[b], :3, :3], rest[b, 0]) + D0[:, mn[b], :3, 3] if par[b] < 0 else tail[par[b]]; R = swing(d0[b].expand(T, 3), want[:, b])
            if CB[b] in SQ: S = I3 + (sq[:, b, None, None] - 1) * torch.outer(d0[b], d0[b]); R = R @ S
            tail[b] = hd + torch.einsum('tij,j->ti', R, rest[b, 1] - rest[b, 0]); M[b] = torch.cat([R, (hd - torch.einsum('tij,j->ti', R, rest[b, 0]))[..., None]], -1)
        return torch.stack(M, 1), v
    SQ = {CB[b] for b in skirt}; R0c = torch.tensor(P['cloth_G0'], dtype=torch.float32); chains = {}
    [chains.setdefault(b.rsplit('.', 1)[0], []).append(i) for i, b in enumerate(CB)]; ring = sorted({int(c[5:]) for c in chains if c.startswith('skirt') and c[5:].isdigit()}); pairs = []
    for lv in sorted({b.rsplit('.', 1)[1] for b in CB}):
        for a, b in zip(ring, ring[1:] + ring[:1]):
            x, y = f'skirt{a}.{lv}', f'skirt{b}.{lv}'
            if len(ring) > 2 and x in CB and y in CB: pairs.append((CB.index(x), CB.index(y)))
    hairs = [b for b in range(nb) if not isk[b]]; links = [(par[b], b) for b in hairs if par[b] >= 0]
    with torch.no_grad():                                                  # the points as the start picture has them, back on the resting cloth: what the start pose did to each is undone bone by bone
        M0 = []; hd = [None] * nb
        C0 = R0c.reshape(-1, 4, 4); rp = torch.tensor(P['cloth_rest'], dtype=torch.float32)
    def local(o):                                                          # each point in each bone's own frame at the start
        h = torch.cat([o['p'], torch.ones(len(o['p']), 1)], -1); return torch.einsum('bij,nj->nbi', iG0c, h)[..., :3], torch.einsum('bij,nj->nbi', torch.linalg.inv(G0), h)[..., :3]
    frame = {}
    for b in range(nb): frame[b] = None
    Rr = torch.tensor(P['cloth_restm'], dtype=torch.float32) if 'cloth_restm' in P.files else None
    for o in VW: o['lc'], o['lm'] = local(o); o['wm'] = torch.einsum('nb,nbi->ni', o['w'], o['lm'])
    BM = Rr                                                                # rest matrices of the hair and skirt bones (world)
    def see(A):
        M, v = pose(A); B_ = torch.einsum('tbij,bjk->tbik', M[..., :3], BM[:, :3, :3]); Bt = torch.einsum('tbij,bj->tbi', M[..., :3], BM[:, :3, 3]) + M[..., 3]; r = []
        for o in VW + OUT:
            pc = torch.einsum('tbij,nbj->tnbi', B_, o['lc']) + Bt[:, None]; pm = torch.einsum('tbij,nbj->tnbi', G[:, :, :3, :3], o['lm']) + G[:, None, :, :3, 3]; p = (pc * o['c'][None, :, :, None]).sum(2) + (pm * o['w'][None, :, :, None]).sum(2); p = p / (o['c'].sum(1) + o['w'].sum(1))[None, :, None].clamp_min(1e-6) - o['o']
            r.append(torch.stack([o['wh'][0] / 2 + p @ o['r'] * o['px'], o['wh'][1] / 2 - p @ o['u'] * o['px']], -1))
        return r, v
    OUT = []                                                               # and the outline: at each height how far hair and skirt reach to either side, where the film has nothing but air beyond
    for n in ('front', 'side'):
        o = next((o for o in VW if o['name'] == n), None)
        for kind, pre, hs in ((1, 'hair', 6), (2, ('hakama', 'skirt'), 5)):
            src = [m for m in ('front', 'side') if f'{m}_p' in P.files]; sel = [np.flatnonzero(np.array([x.startswith(pre) for x in objs[P[m + '_ob']]])) for m in src]; sel = [np.random.default_rng(2).permutation(x)[:420] for x in sel]
            if o is None or sum(map(len, sel)) < 60: continue
            q = dict(p=torch.tensor(np.concatenate([P[m + '_p'][x] for m, x in zip(src, sel)]), dtype=torch.float32), c=torch.tensor(np.concatenate([P[m + '_c'][x] for m, x in zip(src, sel)]), dtype=torch.float32), w=torch.tensor(np.concatenate([P[m + '_w'][x, :-1] for m, x in zip(src, sel)]), dtype=torch.float32), r=o['r'], u=o['u'], o=o['o'], px=o['px'], wh=o['wh']); q['lc'], q['lm'] = local(q); L = LAB[n]; rows = np.arange(6, L.shape[1] - 2, hs); X = np.zeros((T, len(rows), 2)); ok = np.zeros((T, len(rows), 2), bool)
            for t in range(T):
                m = ndimage.binary_opening(L[t] == kind, np.ones((3, 3)))
                for k_, y in enumerate(rows):
                    x = np.flatnonzero(m[y])
                    if len(x) > 2: X[t, k_] = x[0] * Q, x[-1] * Q + Q; ok[t, k_] = x[0] > 3 and (L[t, y, x[0] - 3:x[0] - 1] == 4).all(), x[-1] < L.shape[2] - 4 and (L[t, y, x[-1] + 2:x[-1] + 4] == 4).all()
            q['ring'] = torch.tensor(rows * Q + Q / 2., dtype=torch.float32); q['X'], q['ok'] = torch.tensor(X, dtype=torch.float32), torch.tensor(ok); OUT.append(q)
    cnt = [torch.bincount(o['own'], minlength=nb).float() for o in VW]; seen = sum(torch.stack([torch.zeros(nb).index_add(0, o['own'], o['cf'][t]) for t in range(T)]) for o in VW)      # how much of each bone's cloth the film shows, frame by frame
    def loss(A, hard):
        r, v = see(A); e = 0.
        for o, p, c in zip(VW, r, cnt): d = (p - o['q']).norm(dim=-1) / o['px'] * 1000 / 5.; h = torch.where(d < 1, .5 * d * d, d - .5); h = h / (1 + hard * h / 5); e = e + (h * o['cf'] / c[o['own']].sqrt()).sum() / T
        for o, p in zip(OUT, r[len(VW):]):
            g = -.5 * ((p[..., 1][:, :, None] - o['ring']) / 7.) ** 2; have = torch.logsumexp(g, 1) > .5
            for j, sg in ((0, -1.), (1, 1.)): x = sg * torch.logsumexp(g + sg * p[..., 0][:, :, None] * .35, 1) / .35; d = (x - o['X'][..., j]) / o['px'] * 1000 / 5.; h = torch.where(d.abs() < 1, .5 * d * d, d.abs() - .5); h = h / (1 + hard * h / 12); e = e + (h * (o['ok'][..., j] & have)).sum() / T * .7
        e = e + 60. * ((A[2:] - 2 * A[1:-1] + A[:-2]) ** 2).sum() / T * 8 + (.7 * (A[:, skirt] ** 2).sum() + 5. * ((torch.einsum('tbij,tbj->tbi', RM, v)[:, hairs] - d0[hairs]) ** 2).sum()) / T      # unseen, a skirt goes with the hips, and hair hangs
        if links: a, b = map(list, zip(*links)); e = e + 6. * ((A[:, a] - A[:, b]) ** 2).sum() / T      # a lock bends, it has no kinks
        if pairs: a, b = map(list, zip(*pairs)); e = e + 14. * ((A[:, a] - A[:, b]) ** 2).sum() / T      # the folds of one skirt go together; the ones behind her follow those seen
        if len(hairs) > 3: H = A[:, hairs]; e = e + 1.5 * ((H - H.mean(1, keepdim=True)) ** 2).sum() / T
        return e, r, v
    with torch.no_grad(): r, _ = see(A); before = [float(((p - o['q']).norm(dim=-1) / o['px'] * 1000 * o['cf']).sum() / o['cf'].sum()) for o, p in zip(VW, r)]
    opt = torch.optim.Adam([A], lr=.03)
    for i in range(260):
        opt.zero_grad(); e, _, _ = loss(A, 0. if i < 90 else 1.); e.backward(); opt.step()
        if i in (150, 210): opt.param_groups[0]['lr'] *= .4
    with torch.no_grad(): _, r, v = loss(A, 1.)
    print(f'CLOTH {name}: hair and skirt ' + ', '.join(f"{o['name']} {len(o['p'])} points a frame, {b:.1f} -> {float(((p - o['q']).norm(dim=-1) / o['px'] * 1000 * o['cf']).sum() / o['cf'].sum()):.1f}" for o, p, b in zip(VW, r, before)) + f' thousandths off the film ({time.time() - T0:.0f} s)')
    fps = float(F['fps']); n = round((T - 1) / fps * 30) + 1; x = np.minimum(np.arange(n) / 30 * fps, T - 1.); i0 = x.astype(int); w = (x - i0)[:, None, None]; v = v.numpy(); v = v[i0] * (1 - w) + v[np.minimum(i0 + 1, T - 1)] * w; v /= np.linalg.norm(v, axis=-1, keepdims=True)
    S_ = torch.stack([seen[:, b] if not isk[b] else seen[:, [x for x in skirt if CB[x].rsplit('.', 1)[1] == CB[b].rsplit('.', 1)[1]]].sum(1) for b in range(nb)], 1).numpy(); S_ = ndimage.gaussian_filter1d(np.clip((S_ - 1.5) / 4, 0, 1), 2., axis=0, mode='nearest'); S_ = S_[i0] * (1 - w[..., 0]) + S_[np.minimum(i0 + 1, T - 1)] * w[..., 0]
    for b in range(nb): out['cloth'][CB[b]] = v[:, b].round(4).tolist(); out['sure'][CB[b]] = S_[:, b].round(2).tolist()
json.dump(out, open(f'{O}{name}.cloth.json', 'w'), separators=(',', ':'))

# ------------------------------------------------------------ the sleeves
if any(len(P[n + '_s']) and P[n + '_s'][:, 4:].sum() > 8 for n in ('front', 'side')):
    D = dict(fps=F['fps'], G=F['G'], rest=P['rest'], bones=P['bones'], step=Q); rep = []
    for n in ('front', 'side'):
        b = J[n]['box']; s = P[n + '_s']; k = s[:, 4:].sum(1) > .5; q, c = tracks(n, k); D[n + '_q'] = q.astype(np.float32); D[n + '_c'] = c.astype(np.float32); D[n + '_v'] = s[k, :4].astype(int); D[n + '_b'] = s[k, 4:].astype(np.float32); D[n + '_part'] = objs[P[n + '_ob']][k]; D[n + '_cam'] = P[n + '_cam']; H, W = b[3] // Q, b[2] // Q; near = np.zeros((2, T, H, W, 2), np.uint8 if max(H, W) < 256 else np.int16); white = np.zeros((T, H, W), bool)
        for t in range(T):
            L = LAB[n][t]; w_ = L == 0; bad = np.isin(L, (1, 2, 4)); bad = ndimage.binary_opening(bad, np.ones((3, 3))) | (L == 4); white[t] = ndimage.binary_opening(w_, np.ones((2, 2)))      # her drawn lines are thinner than this
            for j, m in enumerate((bad, L == 4)): i = ndimage.distance_transform_edt(m, return_distances=False, return_indices=True); near[j, t] = np.moveaxis(i, 0, -1)
        D[n + '_near'] = near; D[n + '_white'] = white; rep.append(f'{n} {int(k.sum())} points, sure of {c.mean():.0%}, outline {white.mean():.0%} of the picture')
    np.savez_compressed(f'{O}{name}.guide.npz', **D); print(f'CLOTH {name}: sleeves ' + '; '.join(rep) + f' ({time.time() - T0:.0f} s)')
