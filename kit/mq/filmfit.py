# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "scipy", "opencv-python-headless"]
# ///
"""Her skeleton, solved through a film of her.   filmfit.py FILM POINTS.npz OUT.npz VIEW=TRACKS.npz [VIEW=TRACKS.npz ...]
Every tracked pixel is a known point of her body (filmpts.py), seen by a known camera. One pose for every frame is sought, for all frames at once, whose points land where the film shows them, in every view; turns change slowly; bones keep their length
(a film's arms grow, hers do not). What she holds is a known stiff thing on the bone of her hand: its two coloured plates say where that hand is and how it is turned (filmprop.py). Two views give depth; one leaves it to what a body does by itself. Out: for each frame every bone's matrix, how far off the points are, and which parts the film showed badly."""
import sys, os, json, time
import numpy as np, torch
torch.set_num_threads(4); a = sys.argv[1:]; P = np.load(a[1]); out = a[2]; VW = [x.split('=', 1) for x in a[3:]]; T0 = time.time()
import cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from mq import filmprop
cap = cv2.VideoCapture(a[0]); fps = cap.get(cv2.CAP_PROP_FPS); FILM = []
while True:
    ok, f_ = cap.read()
    if not ok: break
    FILM.append(f_)
bones = [str(b) for b in P['bones']]; ix = {b: i for i, b in enumerate(bones)}; par = P['parent']; G0 = torch.tensor(P['G0'], dtype=torch.float32); objs = [str(o) for o in P['objects']]; nb = len(bones); tail = P['tail']
HELD = set(str(x) for x in P['prop_parts']) if 'prop_parts' in P else set(); PROP = str(P['prop_hand']) if 'prop_hand' in P else ''
SM = lambda x: x * x * (3 - 2 * x); back = False
obs = []
for name, f in VW:
    Z = {k: v for k, v in np.load(f).items()}; [Z.__setitem__(c_, np.where(np.isnan(Z[c_]) | np.isnan(Z[f_]).any(1), 0, Z[c_])) or Z.__setitem__(f_, np.nan_to_num(Z[f_])) for f_, c_ in (('flow', 'conf'), ('flow2', 'conf2')) if f_ in Z]      # a tracker that failed for a frame has seen nothing there
    px = P[name + '_px']; W = P[name + '_w']; cam = P[name + '_cam']; hs, ws = Z['size']; K = Z['full'][1] / ws if 'full' in Z else 1.; T = len(Z['flow'])
    gi, gj = np.clip((px[:, 1] / K / 2).round().astype(int), 0, Z['flow'].shape[2] - 1), np.clip((px[:, 0] / K / 2).round().astype(int), 0, Z['flow'].shape[3] - 1); q = Z['flow'][:, :, gi, gj].astype(np.float32).transpose(0, 2, 1) * K + px[None]; c = Z['conf'][:, gi, gj].astype(np.float32)
    back |= 'flow2' in Z
    if 'flow2' in Z:
        q2 = Z['flow2'][:, :, gi, gj].astype(np.float32).transpose(0, 2, 1) * K + px[None]; c2 = Z['conf2'][:, gi, gj].astype(np.float32); s = SM(np.linspace(0, 1, T))[:, None]; w1, w2 = c * (1 - s) + 1e-4, c2 * s + 1e-4; d = np.linalg.norm(q - q2, axis=-1) / (cam[9] / 1000); agree = np.exp(-.5 * (np.maximum(d - 4, 0) / 12) ** 2); far = np.abs(w1 - w2) / (w1 + w2); q = (q * w1[..., None] + q2 * w2[..., None]) / (w1 + w2)[..., None]; c = (w1 * c + w2 * c2) / (w1 + w2) * (agree + (1 - agree) * far * .5)
    keep = W[:, -1] < .12; keep &= ~np.array([objs[o].startswith(('sleeve', 'skirt', 'hakama')) or objs[o] in HELD for o in P[name + '_ob']]); n_ = P[name + '_n']; keep &= n_ > .12; rng = np.random.default_rng(1); ow = W[:, :-1].argmax(1); keep &= ~(name.startswith('face') & np.array([any(q in b for q in ('Leg', 'Foot', 'Toes')) for b in bones])[ow]); on_ = np.array([objs[o] for o in P[name + '_ob']]); hair = np.char.startswith(on_.astype(str), 'hair'); keep &= ~hair | (on_ == 'hair_cap')      # hair swings and slides over a drawn face: the face says where the head is, the skull cap helps; and feet belong to the cameras that show the ground: the close one drifts there
    for b_ in range(nb):                                                  # two hundred points say where a head is as well as a thousand
        i_ = np.flatnonzero(keep & (ow == b_) & ~hair); keep[rng.permutation(i_)[200:]] = False; i_ = np.flatnonzero(keep & (ow == b_) & hair); keep[rng.permutation(i_)[50:]] = False
    v0 = FILM[0][int(Z['box'][1]):, int(Z['box'][0]):]; c0 = np.stack([v0[min(int(y), len(v0) - 1), min(int(x), v0.shape[1] - 1)] for x, y in px]).astype(int); isf = np.char.startswith(on_.astype(str), 'face') | np.char.startswith(on_.astype(str), 'ear') | (on_ == 'body'); tone = np.median(c0[np.char.startswith(on_.astype(str), 'face')], 0) if np.char.startswith(on_.astype(str), 'face').any() else None
    own_skin = isf & (np.abs(c0 - tone).max(1) < 70) if tone is not None else isf * False; gap = float(np.median(np.diff(np.unique(px[:, 0])))) if len(px) else 8.      # her own skin, every point of it: a hand is skin where none of this is
    obs.append(dict(skp=torch.tensor(P[name + '_p'][own_skin], dtype=torch.float32), skw=torch.tensor(W[own_skin, :-1] / np.maximum(W[own_skin, :-1].sum(1, keepdims=True), 1e-9), dtype=torch.float32), gap=gap, name=name, p=torch.tensor(P[name + '_p'][keep], dtype=torch.float32), w=torch.tensor(W[keep, :-1] / np.maximum(W[keep, :-1].sum(1, keepdims=True), 1e-9), dtype=torch.float32), q=torch.tensor(q[:, keep]), c=torch.tensor(np.clip((c[:, keep] - .35) / .5, 0, 1)), r=torch.tensor(cam[:3], dtype=torch.float32), u=torch.tensor(cam[3:6], dtype=torch.float32), o=torch.tensor(cam[6:9], dtype=torch.float32), px=float(cam[9]), wh=cam[10:12], nv=torch.tensor(P[name + '_nv'][keep], dtype=torch.float32), ob=P[name + '_ob'][keep], px0=px[keep], box=Z['box'], raw=[(Z[f_][:, :, gi, gj].astype(np.float32).transpose(0, 2, 1)[:, keep] * K + px[None, keep], Z[c_][:, gi, gj].astype(np.float32)[:, keep]) for f_, c_ in (('flow', 'conf'), ('flow2', 'conf2')) if f_ in Z])); print(f'{name}: {keep.sum()} points, sure of {float(obs[-1]["c"].mean()):.0%}')
if PROP:
    pr = dict(mid=P['prop_mid'], cov=P['prop_cov'], n=P['prop_n'], area=float(P['prop_area']), rgb=P['prop_rgb']); t32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32); pm, pn, pc, ph = t32(P['prop_mid']), t32(P['prop_n']), t32(P['prop_cov']), float(P['prop_half']); p0 = float(np.linalg.eigvalsh(P['prop_cov'])[-1]); held = str(P['prop_name']); TRUST = torch.ones(T); CUT = [[f[int(o['box'][1]):int(o['box'][1] + o['box'][3]), int(o['box'][0]):int(o['box'][0] + o['box'][2])] for f in FILM] for o in obs]
    pr['shade'], pr['on'] = filmprop.third(CUT, pr, [P[o['name'] + '_cam'] for o in obs])
    rgb_ = lambda c: (cv2.cvtColor(np.float32([[[c[0] / .33, c[1], c[2]]]]), cv2.COLOR_LAB2RGB)[0, 0].clip(0, 1) * 255).astype(int).tolist(); which = ('first', 'second')
    for k, c_ in pr['shade'].items(): print(f"NOTE the film paints the {held}'s {which[k]} side in rgb {rgb_(c_)}: read as that side too")
    for k, c_ in pr['on']: print(f"NOTE on the {held}'s {which[k]} side lies another colour, rgb {rgb_(c_)}: read as part of that side")
    for o, cut_ in zip(obs, CUT):
        q = filmprop.observe(cut_, pr, P[o['name'] + '_cam']); o['prop'] = {k: t32(v) for k, v in q.items() if k != 'px'}; print(f"{o['name']}: {str(P['prop_name'])} seen in {(q['side'] != 0).mean():.0%} of the frames, whole in {(q['sure'] > .5).mean():.0%}; its first side {(q['side'] > 0).mean():.0%} pts", flush=True)
    PW, PS = (t32(v) for v in filmprop.way([{k: v.numpy() for k, v in o['prop'].items()} for o in obs], pr, [P[o['name'] + '_cam'] for o in obs])); PW = torch.tensor(cv2.GaussianBlur(PW.numpy(), (1, 7), 1.1, borderType=cv2.BORDER_REPLICATE)); PW = PW / PW.norm(dim=1, keepdim=True).clamp_min(1e-6)
def prop_loss(G):
    """The held thing's plate, laid into every view: its middle, its spread, the side one sees. Where it is not to be trusted (untrue): only about where it is."""
    e = 0.; D = G[:, ix[PROP + 'Hand']] @ iG0[ix[PROP + 'Hand']]; R_ = D[:, :3, :3]; m = torch.einsum('tij,j->ti', R_, pm) + D[:, :3, 3]; n = torch.einsum('tij,j->ti', R_, pn); C = R_ @ pc @ R_.transpose(1, 2)
    for o in obs:
        q = o['prop']; A_ = torch.stack([o['r'], -o['u']]) * o['px']; d = torch.linalg.cross(o['r'], o['u']); c = (m + n * (q['side'] * ph)[:, None] - o['o']) @ A_.T + torch.tensor([o['wh'][0] / 2, o['wh'][1] / 2], dtype=torch.float32); hub = lambda x: torch.where(x < 1, .5 * x * x, x - .5); seen = (q['side'] != 0).float(); sure = q['sure'] * TRUST
        e = e + (hub((c - q['c']).norm(dim=1) / o['px'] * 1000 / 7.) * (sure + (.12 + .5 * (1 - TRUST) * (q['area'] > .1)) * seen) * 26).sum() / T + (hub(((A_ @ C @ A_.T - q['K']) / (p0 * o['px'] ** 2)).flatten(1).norm(dim=1) / .10) * sure * 16).sum() / T + (torch.relu(.06 - q['side'] * (n @ d)) * (.3 * seen * TRUST + sure) * 240).sum() / T
    return e / len(obs) + (hub(torch.atan2(torch.linalg.cross(n, PW).norm(dim=1), (n * PW).sum(1)) / .2) * (PS + .15) * TRUST).sum() * 9 / T
def exp(w):
    """Turn vectors to matrices."""
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-8); k = w / th; th = th[..., None]; K = torch.zeros(*w.shape[:-1], 3, 3); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]; return torch.eye(3) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K
H = lambda b: torch.tensor(P['G0'][ix[b]][:3, 3], dtype=torch.float32); unit = lambda v: v / v.norm().clamp_min(1e-9)
hinge, flex0, fore = {}, {}, {}
for s in ('left', 'right'):
    u, l = unit(H(s + 'LowerArm') - H(s + 'UpperArm')), unit(H(s + 'Hand') - H(s + 'LowerArm')); hinge[s] = unit(torch.linalg.cross(u, l)); flex0[s] = float(torch.rad2deg(torch.acos((u @ l).clamp(-1, 1)))); fore[s] = l
# what is sought, frame by frame: name, how many numbers, how far it usually goes (deg; thousandths for root), how fast it may change its mind
leg = max(1., float((H('leftUpperLeg') - H('leftLowerLeg')).norm() + (H('leftLowerLeg') - H('leftFoot')).norm()) / .305)      # long legs go further
LEG = {s: float((H(s + 'LowerLeg') - H(s + 'UpperLeg')).norm() + (H(s + 'Foot') - H(s + 'LowerLeg')).norm()) * .998 for s in ('left', 'right')}
VAR = [('root', 3, 60. * leg, 2.2 * leg), ('hips', 3, 24. if PROP else 9., 1.4 if PROP else .7), ('back', 3, 18., 1.3 if PROP else .9), ('look', 3, 22., 1.6 if PROP else 1.2)] + [(s + k, n, sg, ac) for s in ('left', 'right') for k, n, sg, ac in (('Shoulder', 3, 9., 1.2), ('UpperArm', 3, 70., 2.6), ('Elbow', 1, 60., 2.6), ('Twist', 1, 40., 2.6), ('Hand', 3, 30., 3.), ('Step', 3, 40. * leg, 3. * leg), ('Foot', 3, 25., 2.))]      # a foot is a body of its own: where it is and how it is turned, in the room (the leg between is solved from both ends, in Blender); a stroke turns the hips by 45 degrees in a third of a second, a gesture never
X = {n: torch.zeros(T, k, requires_grad=True) for n, k, _, _ in VAR}; R = np.pi / 180
L0 = [torch.linalg.inv(G0[par[i]]) @ G0[i] if par[i] >= 0 else G0[i] for i in range(nb)]; A0 = G0[:, :3, :3]
def fk(X):
    rv = {'hips': X['hips'], 'spine': X['back'] * .22, 'chest': X['back'] * .48, 'upperChest': X['back'] * .30, 'neck': X['look'] * .27, 'head': X['look'] * .73}
    for s in ('left', 'right'): rv[s + 'Shoulder'] = X[s + 'Shoulder']; rv[s + 'UpperArm'] = X[s + 'UpperArm']; rv[s + 'LowerArm'] = X[s + 'Elbow'] * hinge[s]; rv[s + 'Hand'] = X[s + 'Hand']
    G = [None] * nb
    for i, b in enumerate(bones):
        M = L0[i].expand(T, 4, 4) if par[i] < 0 else G[par[i]] @ L0[i]
        if b in rv:
            Q = exp(rv[b] * R)
            if b.endswith('LowerArm'): Q = Q @ exp(X[b[:-8] + 'Twist'] * fore[b[:-8]] * R)
            Q = A0[i].T @ Q @ A0[i]; E = torch.eye(4).repeat(T, 1, 1); E[:, :3, :3] = Q; M = M @ E
        if b == 'hips': M = M.clone(); M[:, :3, 3] = M[:, :3, 3] + X['root'] / 1000
        if b.endswith('Foot'): s = b[:-4]; D = torch.eye(4).repeat(T, 1, 1); D[:, :3, :3] = exp(X[b] * R); h0 = G0[i][:3, 3]; D[:, :3, 3] = h0 + X[s + 'Step'] / 1000 - torch.einsum('tij,j->ti', D[:, :3, :3], h0); M = D @ G0[i]
        G[i] = M
    return torch.stack(G, 1)
iG0 = torch.linalg.inv(G0)
def see(G, o, p_='p', w_='w'): D = G @ iG0; Dp = torch.einsum('tbij,nj->tnbi', D[:, :, :3, :3], o[p_]) + D[:, None, :, :3, 3]; p = (Dp * o[w_][None, :, :, None]).sum(2) - o['o']; return torch.stack([o['wh'][0] / 2 + p @ o['r'] * o['px'], o['wh'][1] / 2 - p @ o['u'] * o['px']], -1)
for o in obs:                                                              # the hand and the arm are few points, the head a thousand: every bone weighs by the root of its points
    own = o['w'].argmax(1); cnt = torch.bincount(own, minlength=nb).float().clamp_min(1); o['b'] = (1 / cnt.sqrt())[own] * torch.tensor([2.2 if 'Hand' in bones[i] else 1.6 if 'Arm' in bones[i] else 1. for i in own]); o['own'] = own; o['mine'] = {s: torch.nonzero(own == ix[s + 'Hand'])[:, 0] for s in ('left', 'right')}
HINT = os.path.splitext(a[0])[0] + '.turns.json'; HINT = json.load(open(HINT)) if os.path.exists(HINT) else {}; TURN = {}
for b_, K_ in HINT.items():                                               # which way hips, chest or head look, said by whoever looked at the film: {"hips": [[36, -40], [60, -50]]}, frame at 30 a second, degrees, 0 to the front, plus to her left. A film's side camera paints a turned trunk opener than its front camera does, and no pose is both
    f_, d_ = np.array(K_, float).T; t_ = np.arange(T) / fps * 30; TURN[dict(chest='upperChest').get(b_, b_)] = (torch.tensor(np.interp(t_, f_, d_), dtype=torch.float32), torch.tensor(((t_ >= f_[0] - .7) & (t_ <= f_[-1] + .7)).astype(np.float32)))
def off_axis(G, q): a_, b_ = G[:, ix['hips'], :3, 3], G[:, ix['neck'], :3, 3]; u = b_ - a_; t = ((q - a_) * u).sum(1, keepdim=True) / (u * u).sum(1, keepdim=True); return (q - a_ - u * t.clamp(0, 1)).norm(dim=1)
def reach_in(G): return {s: [off_axis(G, middle(G, s)), off_axis(G, G[:, ix[s + 'Hand'], :3, 3]), off_axis(G, (G[:, ix[s + 'Hand'], :3, 3] + G[:, ix[s + 'LowerArm'], :3, 3]) / 2)] for s in ('left', 'right')}
def trunk(G):
    """No hand and no forearm is inside her trunk: one camera alone does not know how far before her chest a hand is. (Nearer than at the start is allowed as far as they were then.)"""
    e = 0.
    for s, L_ in reach_in(G).items():
        for d in L_: e = e + ((torch.relu(torch.minimum(d[0].detach(), WAIST) - d) * 1000 / 5) ** 2).sum() / T * .6
    return e
def snap(G):
    """No arm and no hand turns by more than about 40 degrees from one frame of a film to the next, even in a stroke: what does has found another answer to the same picture (a round blade says nothing about its own spin)."""
    e = 0.
    for s in ('left', 'right'):
        for b, lim in (('UpperArm', .85), ('LowerArm', .95), ('Hand', .95)): R_ = G[:, ix[s + b], :3, :3]; d = ((R_[1:] - R_[:-1]) ** 2).sum((1, 2)).clamp_min(1e-9).sqrt(); x = torch.relu(d - lim) / .12; e = e + torch.where(x < 4, x * x, 8 * x - 16).sum() / T * 3.
    return e
def told(G):
    e = 0.
    for b_, (d, w) in TURN.items(): D = G[:, ix[b_], :3, :3] @ torch.tensor(np.linalg.inv(P['rest'][ix[b_]][:3, :3]), dtype=torch.float32); e = e + (((torch.rad2deg(torch.atan2(D[:, 1, 0], D[:, 0, 0])) - d) / 6) ** 2 * w).sum() * 6 / T
    return e
RM = torch.tensor(P['rest'], dtype=torch.float32); RI = torch.linalg.inv(RM[:, :3, :3])
def joints(G, s):
    """The upper arm's turn in its shoulder, the hand's roll against the elbow, the wrist's bend and tilt (deg), as armfacts.py reads them off a finished clip."""
    g = 1. if s == 'left' else -1.; D = lambda b: G[:, ix[b], :3, :3] @ RI[ix[b]]; C = D('upperChest').transpose(1, 2); U, h_ = C @ D(s + 'UpperArm'), C @ G[:, ix[s + 'Hand'], :3, :3]; e = RM[ix[s + 'LowerArm'], :3, 3]; a = unit(e - RM[ix[s + 'UpperArm'], :3, 3]); d = U @ a; h = U @ unit(torch.linalg.cross(a, torch.tensor([0., -1., 0.]))); l = C @ D(s + 'LowerArm') @ unit(RM[ix[s + 'Hand'], :3, 3] - e); m, p = h_[:, :, 1], -h_[:, :, 2]; dot = lambda a, b: (a * b).sum(1); X = torch.linalg.cross
    def short(v, a, b): x = X(a, b); c = dot(a, b); return v + X(x, v) + X(x, X(x, v)) / (1 + c).clamp_min(.05)[:, None]      # v turned as a goes to b the short way
    q = .5 ** .5; o = torch.ones(len(d), 1); n = short(o * torch.tensor([-q, 0., -g * q]), o * torch.tensor([g * q, 0., -q]), d); t = short(X(p, m) * g, m, l); A = lambda y, x: torch.rad2deg(torch.atan2(y, x + 1e-9))
    return A(-g * dot(X(n, h), d), dot(n, h)), A(-g * dot(t, h), dot(t, X(h, l))), A(-dot(l, p), dot(l, m).clamp_min(.05)), A(-dot(l, X(p, m) * g), dot(l, m).clamp_min(.05))
def human(G):
    """No joint goes past its end, no hand rolls over within a second: where the film's plate or a lost point asks for it, the nearest arm somebody could have."""
    e = 0.; k = round(.8 * fps); w = lambda x: (x + 180) % 360 - 180; W_ = min(T - 1, k)
    for s in ('left', 'right'):
        a, r, b, c = joints(G, s); over = lambda x, y: torch.relu(x - y) / 8; e = e + (over(a, 95) ** 2 + over(-a, 78) ** 2 + over(r.abs(), 90) ** 2 + over(((b / 78) ** 2 + (c / 42) ** 2 + 1e-6).sqrt() * 42, 42) ** 2).clamp_max(60).sum() / T * .2
        z = torch.cumsum(w((a + r)[1:] - (a + r)[:-1]), 0); z = torch.cat([z[:1] * 0, z]); e = e + (over((z[W_:] - z[:-W_]).abs(), 160) ** 2).clamp_max(60).sum() / T * .1
    return e
FROM = lambda o, q: (q - o['prop']['c']).norm(dim=1) / o['px']
ENDS = False                                                               # not before the arm is about where the film has it: from far off the ends of the joints lead it round the wrong way
def loss(hard=0.):
    G = fk(X); e = 0.
    for o in obs: d = (see(G, o) - o['q']).norm(dim=-1) / o['px'] * 1000 / 7.; h = torch.where(d < 1, .5 * d * d, d - .5); h = h / (1 + hard * h / 4); e = e + (h * o['c'] * o['b']).sum() / T / len(obs)      # later on, a point far off is a point the tracker lost, and says little
    for o in obs:                                                          # what is seen looks at the camera: which way a palm faces
        d = torch.linalg.cross(o['r'], o['u'])
        for s in ('left', 'right'):
            g = o['mine'][s]
            if g.numel() > 3: D = (G[:, ix[s + 'Hand']] @ iG0[ix[s + 'Hand']])[:, :3, :3]; n_ = torch.einsum('tij,nj->tni', D, o['nv'][g]) @ d; e = e + (torch.relu(.12 - n_) * torch.relu(o['c'][:, g] - .3)).mean(1).sum() * 90 / T
    for o in obs:
        for s, (q, c) in o.get('hands', {}).items(): p = middle(G, s) - o['o']; d = torch.relu((torch.stack([o['wh'][0] / 2 + p @ o['r'] * o['px'], o['wh'][1] / 2 - p @ o['u'] * o['px']], -1) - q).norm(dim=-1) / o['px'] * 1000 - 10) / 8.; w_ = c * (1.15 - o['c'][:, o['mine'][s]].mean(1)) if len(o['mine'][s]) > 3 else c; w_ = w_ * (1 - o['prop']['sure'] * TRUST * (FROM(o, q) > .19).float() - (1 - TRUST) * (o['prop']['side'] != 0).float() * (FROM(o, q) > 1.1 * (pm - HC[s]).norm()).float()) if PROP == s else w_; e = e + (torch.where(d < 1, .5 * d * d, d - .5) * w_).sum() * 14 / T / len(obs)      # the middle of a patch of skin is not quite the middle of the hand; sure points know better; and a patch further from the held thing's plate than its handle is long is not the hand that holds it (a bare arm's patch is hand and forearm in one: where only the plate's place counts, the hand is at its handle's length)
    if PROP: e = e + prop_loss(G)
    if TURN: e = e + told(G)
    p = 0.
    for n, k, sg, ac in VAR:
        x = X[n]; j = (((x[2:] - 2 * x[1:-1] + x[:-2]) / ac) ** 2).sum(1); p = p + .02 * ((x / sg) ** 2).sum() / T + .12 * (torch.where(j < 9, j, 6 * (j + 1e-9).sqrt() - 9) if PROP else j).sum() / T + 2. * ((x[0] / 2) ** 2).sum() / 10
        if back: p = p + 2. * ((x[-1] / 2) ** 2).sum() / 10
    for s in ('left', 'right'): p = p + .02 * (G[:, ix[s + 'LowerArm'], 2, 3] * 1000).sum() / T      # an elbow hidden in a sleeve hangs: of all the ways a hand can be where it is seen, the lowest elbow
    for s in ('left', 'right'):                                              # no leg is longer than it is, no foot goes through the floor: in a jump a skirt hides both feet, and what the hips do says where they are
        f_, h_ = G[:, ix[s + 'Foot'], :3, 3], G[:, ix[s + 'UpperLeg'], :3, 3]; p = p + ((torch.relu((f_ - h_).norm(dim=1) - LEG[s]) * 1000 / 4) ** 2).sum() / T * .5 + ((torch.relu(float(G0[ix[s + 'Foot']][2, 3]) - .004 - f_[:, 2]) * 1000 / 5) ** 2).sum() / T * .5
    if PROP: p = p + trunk(G) + snap(G)
    for s in ('left', 'right') if PROP else (): p = p + ((torch.relu(X[s + 'Hand'].norm(dim=1) - 62) / 8) ** 2).sum() / T * .5 + ((torch.relu(X[s + 'Twist'][:, 0].abs() - 85) / 8) ** 2).sum() / T * .5      # a wrist has an end
    if PROP and ENDS: p = p + human(G)
    for s in ('left', 'right'): f = flex0[s] + X[s + 'Elbow'][:, 0]; p = p + (torch.relu(6 - f) ** 2 + torch.relu(f - 148) ** 2).sum() / T * .02
    return e + p, e, G
def run(N, h0, h1, k=1.):
    opt = torch.optim.Adam([dict(params=[X[n]], lr=min(3., sg * .06)) for n, _, sg, _ in VAR])
    for i in range(N):
        for g, (n, _, sg, _) in zip(opt.param_groups, VAR): g['lr'] = k * min(3., sg * .06) * (1 - i / N) ** 1.2 + .004
        opt.zero_grad(); l, e, G = loss(h0 + (h1 - h0) * max(0., min(1., (i / N - .35) / .3))); l.backward(); opt.step()
    print(f'{N} rounds: {l.item():.2f}, points {e.item():.2f}  {time.time() - T0:.0f} s', flush=True)

HC = {s: H(s + 'Hand') + torch.tensor(tail[ix[s + 'Hand']] - P['G0'][ix[s + 'Hand']][:3, 3], dtype=torch.float32) * 1.05 for s in ('left', 'right')}      # the middle of each hand
def middle(G, s): D = G[:, ix[s + 'Hand']] @ iG0[ix[s + 'Hand']]; return torch.einsum('tij,j->ti', D[:, :3, :3], HC[s]) + D[:, :3, 3]
def hands_in(o, G):
    """Where each hand is in this view: patches of skin that are neither face nor neck nor feet, and where its tracked points went; one path over the whole film for both hands together, for points slide off a fast hand onto a cheek, patches do not say whose they are."""
    x0, y0 = int(o['box'][0]), int(o['box'][1]); W_, H_ = int(o['wh'][0]), int(o['wh'][1]); px = o['px']; V = [f[y0:y0 + H_, x0:x0 + W_] for f in FILM]; own = o['own'].numpy(); isb = lambda *b: np.isin(own, [ix[q] for q in b if q in ix])
    with torch.no_grad(): S = see(G, o).numpy(); SK = see(G, o, 'skp', 'skw').numpy()
    obn = np.array([objs[k] for k in o['ob']]); col = np.stack([V[0][int(y), int(x)] for x, y in o['px0']]).astype(int); hm = isb('leftHand', 'rightHand') & np.char.startswith(obn.astype(str), 'hand'); sk = np.median(col[hm], 0) if hm.sum() > 4 else None
    if sk is None: return {}
    like = np.abs(col - sk).max(1) < 60; face = isb('head', 'neck') & like; feet = isb('leftFoot', 'rightFoot', 'leftToes', 'rightToes'); area = (.052 * px) ** 2; BL = []; C = []; tr = {s: [] for s in ('left', 'right')}
    for t in range(T):
        e = V[t].astype(int) - sk; m = ((np.abs(e - e.mean(-1, keepdims=True)).max(-1) < 18) & (np.abs(e).max(-1) < 52)).astype(np.uint8); block = np.zeros_like(m)
        for x, y in SK[t]: cv2.circle(block, (int(round(x)), int(round(y))), int(o['gap'] * .9) + 2, 1, -1)
        if feet.sum(): block[int(S[t, feet, 1].min() - .03 * px):] = 1
        BL.append(block); m = cv2.morphologyEx(m & (1 - block), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, L, st, ce = cv2.connectedComponentsWithStats(m); C.append([(ce[i] / px, st[i, 4] / area) for i in range(1, n) if st[i, 4] > .16 * area])
        for s in tr:
            g = own == ix[s + 'Hand']; tr[s].append([((np.median(q[t, g][c[t, g] > .45], 0)) / px, float(c[t, g].mean())) for q, c in o['raw'] if g.sum() > 3 and (c[t, g] > .45).sum() > 3])
    hd = isb('head'); hm_ = np.array([np.median(S[t, hd], 0) for t in range(T)]) / px if hd.any() else np.zeros((T, 2))
    for s in tr:                                                          # points that have gone along with her face for a third of a second, lying on its skin, have let go of the hand
        g = own == ix[s + 'Hand']
        if g.sum() < 4: continue
        for i_, (q, c) in enumerate(o['raw']):
            m_ = np.median(q[:, g], 1) / px - hm_; k_ = max(3, int(fps * .33)); still = np.array([max(np.linalg.norm(m_[max(0, t - k_):t + k_ + 1] - m_[t], axis=1).min(initial=9, where=np.arange(len(m_[max(0, t - k_):t + k_ + 1])) == j) for j in (0, len(m_[max(0, t - k_):t + k_ + 1]) - 1)) < .006 for t in range(T)])
            lost = np.array([still[t] and BL[t][min(H_ - 1, max(0, int((m_[t] + hm_[t])[1] * px))), min(W_ - 1, max(0, int((m_[t] + hm_[t])[0] * px)))] > 0 for t in range(T)]); c[np.ix_(lost, np.flatnonzero(g))] *= .25
            for t in np.flatnonzero(lost): tr[s][t] = [(p, cf) for p, cf in tr[s][t] if np.linalg.norm(p - m_[t] - hm_[t]) > .02]
            if lost.any(): print(f"{o['name']}: the {s} hand's points stuck to her face in {int(lost.sum())} frames")
    with torch.no_grad(): st0 = {s: (lambda q: np.array([o['wh'][0] / 2 + float((q - o['o']) @ o['r']) * px, o['wh'][1] / 2 - float((q - o['o']) @ o['u']) * px]) / px)(HC[s]) for s in tr}
    # states: (left, right), each a patch, a track's place, or unseen
    onskin = lambda t, p: 1.3 * float(BL[t][min(H_ - 1, max(0, int(p[1] * px))), min(W_ - 1, max(0, int(p[0] * px)))])      # a point that says the hand is on her cheek may have lost the hand and found the cheek
    OPT, best, prev = [], None, []
    for t in range(T):
        c = [(p, a_, 0) for p, a_ in C[t]]; R_ = {}
        for s in tr: R_[s] = [(k, 1.8 - 1.8 * min(1., 1.2 * sum(cf for q, cf in tr[s][t] if np.linalg.norm(q - p) < .04)) + (.5 if a_ < .35 else 0), p) for k, (p, a_, _) in enumerate(c)] + [(-2 - j, 1.7 - 1.3 * cf + (.8 if len(tr[s][t]) > 1 and np.linalg.norm(tr[s][t][0][0] - tr[s][t][1][0]) > .05 else 0) + onskin(t, q), q) for j, (q, cf) in enumerate(tr[s][t]) if not any(np.linalg.norm(q - p) < .035 for p, _, _ in c)] + [(-1, 2.2, None)]
        if t in (0, T - 1) and (t == 0 or back): R_ = {s: [(0, 0., st0[s])] for s in tr}
        ST = [(l, r, l[1] + r[1] + (0 if l[0] != r[0] or l[0] < 0 else .0 if c[l[0]][1] > 1.35 else 2.5)) for l in R_['left'] for r in R_['right']]; cost = np.array([q[2] for q in ST]); back_ = np.zeros(len(ST), int)
        if best is not None:
            for i, (l, r, _) in enumerate(ST):
                d = np.array([sum(.8 if a_[2] is None or b_[2] is None else min(3., (np.linalg.norm(a_[2] - b_[2]) / .045) ** 1.5) for a_, b_ in ((l, l0), (r, r0))) for l0, r0, _ in OPT[-1]]) + best; back_[i] = int(d.argmin()); cost[i] += d.min()
        OPT.append(ST); best = cost; prev.append(back_)
    k = int(best.argmin()); path = []
    for t in range(T - 1, -1, -1): path.append(OPT[t][k][:2]); k = prev[t][k]
    path = path[::-1]; out = {}
    for j, s in enumerate(('left', 'right')):
        q = np.array([p[j][2] * px if p[j][2] is not None else (np.nan, np.nan) for p in path]); c = np.array([0. if p[j][2] is None else 1. if p[j][0] >= 0 else .45 for p in path]); out[s] = (torch.tensor(np.nan_to_num(q), dtype=torch.float32), torch.tensor(c, dtype=torch.float32)); o.setdefault('sup', {})[s] = np.array([max([cf for p, cf in tr[s][t] if np.linalg.norm(p - np.nan_to_num(q[t], nan=1e6) / px) < .045], default=0.) for t in range(T)])
        with torch.no_grad():                                              # tracked points of this hand that are not where the hand is have been lost
            g = own == ix[s + 'Hand']; Q = o['q'][:, g].numpy(); far = np.linalg.norm(Q - np.nan_to_num(q, nan=1e6)[:, None], axis=-1) / px
            for raw, cf in o['raw']: dr = np.linalg.norm(raw[:, g] - np.nan_to_num(q, nan=1e6)[:, None], axis=-1) / px; use = (dr < .055) & (cf[:, g] > .4) & (dr < far - .004); Q[use] = raw[:, g][use]; far = np.minimum(far, dr)
            o['q'][:, g] = torch.tensor(Q); cc = o['c'][:, g].numpy(); cc[(far > .06) | np.isnan(q[:, 0])[:, None]] = 0; o['c'][:, g] = torch.tensor(cc)
    print(f"{o['name']}: hands seen as patches " + ', '.join(f"{s} {float((out[s][1] > .9).float().mean()):.0%}" for s in out)); return out
def lost_prop(G):
    """Frames whose held thing is not where two views, or one that sees it whole, have it."""
    D = G[:, ix[PROP + 'Hand']] @ iG0[ix[PROP + 'Hand']]; m = torch.einsum('tij,j->ti', D[:, :3, :3], pm) + D[:, :3, 3]; n = torch.einsum('tij,j->ti', D[:, :3, :3], pn); bad = torch.zeros(T, dtype=torch.bool)
    for o in obs: q = o['prop']; c = torch.stack([o['wh'][0] / 2 + (m - o['o']) @ o['r'] * o['px'], o['wh'][1] / 2 - (m - o['o']) @ o['u'] * o['px']], 1); bad |= (((c - q['c']).norm(dim=1) / o['px'] > .05) | (q['side'] * (n @ torch.linalg.cross(o['r'], o['u'])) < -.1)) & (q['sure'] > .5)
    return (bad | (((n * PW).sum(1) < .75) & (PS > .2))) & (TRUST > 0)
with torch.no_grad():                                                      # how thick she is, clothes and all: her trunk's points about the line from hips to neck
    q_ = torch.cat([o['p'][torch.tensor([bones[int(i)] in ('hips', 'spine', 'chest', 'upperChest') for i in o['own']])] for o in obs]); a_, b_ = H('hips'), H('neck'); t_ = ((q_ - a_) @ (b_ - a_) / ((b_ - a_) @ (b_ - a_))).clamp(0, 1); WAIST = torch.quantile((q_ - a_ - t_[:, None] * (b_ - a_)).norm(dim=1), .6) + .022 if len(q_) > 20 else torch.tensor(.0)
    if PROP: print(f'her trunk is {float(WAIST) * 1000:.0f} thick, a hand laid on it included pts')
run(380, 0., 1.)
with torch.no_grad(): _, _, G = loss(1.)
for o in obs: o['hands'] = hands_in(o, G)
for s in ('left', 'right'):                                                # two views that put a hand at different heights: the one whose own points are there too is right
    for i, o in enumerate(obs):
        for o2 in obs[i + 1:]:
            if s not in o['hands'] or s not in o2['hands']: continue
            y = [(q['wh'][1] / 2 - q['hands'][s][0][:, 1].numpy()) / q['px'] + float(q['o'] @ q['u']) for q in (o, o2)]; off = (np.abs(y[0] - y[1]) > .05) & (o['hands'][s][1].numpy() > 0) & (o2['hands'][s][1].numpy() > 0); w = cv2.GaussianBlur(np.float32(np.stack([o['sup'][s], o2['sup'][s]], 1)).copy(), (1, 9), 3)
            for k, q in enumerate((o, o2)): lose = off & (w[:, k] <= w[:, 1 - k] + 1e-6 * k); q['hands'][s][1][torch.tensor(lose)] = 0.
            if off.any(): print(f'{s} hand: the views disagree in {int(off.sum())} frames')
with torch.no_grad():                                                      # an arm that followed a lost point starts again from between its good frames
    for s in ('left', 'right'):
        bad = torch.zeros(T, dtype=torch.bool); m = middle(G, s) - 0
        for o in obs:
            if s in o['hands']: q, c = o['hands'][s]; p = m - o['o']; e = torch.stack([o['wh'][0] / 2 + p @ o['r'] * o['px'], o['wh'][1] / 2 - p @ o['u'] * o['px']], -1) - q; bad |= (e.norm(dim=-1) / o['px'] > .05) & (c > .4); bad |= (c < .1) if not o['name'].startswith('face') else torch.zeros(T, dtype=torch.bool)      # and where a view no longer sees the hand, what it had said before counts for nothing
        if PROP == s: bad = lost_prop(G)
        if bad.any() and not bad.all():
            good = np.flatnonzero(~bad.numpy())
            for n in ('UpperArm', 'Elbow', 'Twist', 'Hand', 'Shoulder'): x = X[s + n].detach().numpy(); X[s + n].copy_(torch.tensor(np.stack([np.interp(np.arange(T), good, x[good, i]) for i in range(x.shape[1])], 1), dtype=torch.float32))
            print(f'{s} arm: {int(bad.sum())} frames begun anew')
SPECK = .12                                                                 # less of it is a speck of that colour: the plate is hidden or smeared, and nobody relied on it
def untrue(G):
    """Frames in which the held thing's plate cannot be what the film shows: turned as it would have to be, most of it is not there; or it lies elsewhere than it is seen; or it asks for a joint past its end. And why."""
    D = G[:, ix[PROP + 'Hand']] @ iG0[ix[PROP + 'Hand']]; n = torch.einsum('tij,j->ti', D[:, :3, :3], pn); m = torch.einsum('tij,j->ti', D[:, :3, :3], pm) + D[:, :3, 3]; far = torch.zeros(T); lack = torch.zeros(T); good = torch.zeros(T); part = torch.ones(T); see_ = [(o['prop'], (n @ torch.linalg.cross(o['r'], o['u'])).abs()) for o in obs]; own = [float(q['area'][0] / w[0]) for q, w in see_ if q['side'][0] != 0 and w[0] > .35]; own = min(1., max(.3, float(np.median(own)))) if own else 1.      # what a film shows of a whole plate: in the first frame she stands as she was drawn
    for q, want in see_: r = q['area'] / want.clamp_min(.05) / own; s = (q['side'] != 0) & (want > .35) & (r > SPECK); lack += s & (r < .45); good += s & (r >= .45); part = torch.where(s, torch.minimum(part, r), part)
    for o in obs: q = o['prop']; c = torch.stack([o['wh'][0] / 2 + (m - o['o']) @ o['r'] * o['px'], o['wh'][1] / 2 - (m - o['o']) @ o['u'] * o['px']], 1); far += ((q['side'] != 0) & (q['area'] > SPECK * own)) * (((c - q['c']).norm(dim=1) / o['px'] > .08) * 2. - 1)
    a, r, b, c = joints(G, PROP); past = torch.stack([a - 110, -88 - a, r.abs() - 110, ((b / 90) ** 2 + (c / 62) ** 2).sqrt() * 62 - 62]).max(0).values; small = lack > good; past = past.where(past > 5, past * 0); away = far > 0; w = lambda x, k: cv2.morphologyEx(cv2.morphologyEx(x.numpy().astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((1, k), np.uint8))[0] > 0; m = w(small | (past > 0), 4) | w(away, 2)      # a smear at the hit lasts two or three frames: what stands round it knows better
    return torch.tensor(m), small, away, past, part
ENDS = True; run(520, .6, 1., .8)
if PROP:
    with torch.no_grad(): m, small, away, past, part = untrue(fk(X))
    if m.any():
        k = np.flatnonzero(m.numpy()); at = ', '.join(f'{g[0] / fps * 30:.0f}-{g[-1] / fps * 30:.0f}' for g in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1)); why = ([f'as little as {float(part[m & small].min()):.0%} of its side is seen'] if (m & small).any() else []) + (['it is seen elsewhere than she could hold it'] if (m & away).any() else []) + ([f'to hold it so a joint would go {float(past[m].max()):.0f} deg past its end'] if (m & (past > 0)).any() else [])
        print(f"NOTE the {held} is not read right in frames {at} (30 a second): {'; '.join(why)}. There the arm goes by its own points and by where the {held} is, not by how it is turned: hold the clip against the film (./mq.sh hand CLIP FILM {PROP[0].upper()} arm)", flush=True)
        TRUST = 1 - m.float()
        good = np.flatnonzero(~m.numpy())
        if len(good):
            with torch.no_grad():                                          # the arm stands as it was found; the hand starts from between its good frames
                for n in ('Twist', 'Hand'): x = X[PROP + n].detach().numpy(); X[PROP + n].copy_(torch.tensor(np.stack([np.interp(np.arange(T), good, x[good, i]) for i in range(x.shape[1])], 1), dtype=torch.float32))
        run(360, 1., 1., .5)
with torch.no_grad():
    _, _, G = loss(1.); rep = {}
    for o in obs:
        d = (see(G, o) - o['q']).norm(dim=-1) / o['px'] * 1000
        for i in sorted(set(o['own'].tolist())): m = o['own'] == i; w = o['c'][:, m]; rep.setdefault(bones[i], {})[o['name']] = (int(m.sum()), round(float((d[:, m] * w).sum() / w.sum().clamp_min(1e-6)), 1), round(float(w.mean()), 2))
    if PROP: b_ = lost_prop(G); print(f'{PROP} hand: what it holds is off in {int(b_.sum())} of {T} frames pts', [int(i) for i in torch.nonzero(b_)[:12, 0]])
    for b, r in rep.items(): print(f'{b:16s}', '  '.join(f'{v}: {n} pts, {x} off, sure {c:.0%}' for v, (n, x, c) in r.items()))
np.savez_compressed(out, **{f"hand_{o['name']}_{s_}": np.c_[q.numpy(), c.numpy()] for o in obs for s_, (q, c) in o.get('hands', {}).items()}, G=G.numpy(), bones=np.array(bones), parent=par, G0=P['G0'], rest=P['rest'], fps=fps, **{'x_' + n: v.detach().numpy() for n, v in X.items()})
