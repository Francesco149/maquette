# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pillow"]
# ///
"""hand_sheet.py plan|sheet WORKSPACE CLIP FILM L|R [arm] [N | f,f,f | START-END | video]   (./mq.sh hand): one hand, close to, all through the clip.
out/look_hand_CLIP_L.jpg: the film above, the clip below, through each camera of the film that sees the hand; out/look_round_CLIP_L.jpg: the same moments on the clip's hand alone, from its palm, its back, the thumb's edge, the fingertips.
arm: the forearm instead, and its joints in degrees, the film's beside yours (what moves.joints keys).
Printed: where the wrist is bent or twisted further than a wrist goes, where hand or finger turn suddenly, how far the hand is from the film's, how wide arm and hand are drawn in both. video: every frame, as out/hand_CLIP_L.mp4."""
import sys, os, json, math, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
mode, WS, clip, film, side, *A = sys.argv[1:]; D = f'{WS}/out/film'; O = f'{WS}/out/hand/{clip}_{side}'; J = json.load(open(f'{D}/cams.json')); Z = np.load(f'{D}/{film}.fit.npz'); P = np.load(f'{D}/pts.npz'); fps = float(Z['fps']); T = len(Z['G']); n = round((T - 1) / fps * 30); arm = 'arm' in A; vid = 'video' in A; spec = next((a for a in A if a[0].isdigit()), '8'); nm = 'left' if side == 'L' else 'right'
AN = f'{WS}/out/anim/{clip}.json'; WHEN = json.load(open(AN))[clip].get('when') if os.path.exists(AN) else None; when = lambda f: WHEN[min(f, len(WHEN) - 1)] if WHEN else f; n = len(WHEN) - 1 if WHEN else n      # a clip with a time of its own: which frame of the film each of its frames is
bones = [str(b) for b in Z['bones']]; G = Z['G'][:, :, :3, 3]; wide = .30 if arm else .17; size = 320; OWN = ['palm', 'back', 'thumb edge', 'fingertips']
if vid: F = list(range(n))
elif ',' in spec: F = [int(x) for x in spec.split(',')]
elif '-' in spec: a, b = map(int, spec.split('-')); k = min(8, b - a + 1); F = sorted({round(a + i * (b - a) / max(1, k - 1)) for i in range(k)})
else: k = int(spec); F = [round(i * n / max(1, k - 1)) for i in range(k)]
def cam(v): c = P[v['name'] + '_cam']; return lambda p: np.array([c[10] / 2 + (np.asarray(p) - c[6:9]) @ c[:3] * c[9], c[11] / 2 - (np.asarray(p) - c[6:9]) @ c[3:6] * c[9]])
def spot(v, t):
    """Where the film has the hand (or the forearm), in this view: its patch of skin if it was found, else by the solved skeleton."""
    w, e, m = (G[t, bones.index(nm + b)] for b in ('Hand', 'LowerArm', 'Hand')); a = (w - e) / max(np.linalg.norm(w - e), 1e-9); p = cam(v)(e + (w - e) * .62 if arm else w + a * .03); k = f"hand_{v['name']}_{nm}"
    if not arm and k in Z.files and Z[k][t][2] > .4: p = Z[k][t][:2]
    return p
if mode == 'plan':
    os.makedirs(O, exist_ok=True); V = []
    for v in J['views']:
        see = [f for f in F if (lambda p: -20 < p[0] < v['size'][0] + 20 and -20 < p[1] < v['size'][1] + 20)(spot(v, min(T - 1, round(when(f) / 30 * fps))))]
        if not v.get('face') or len(see) > len(F) / 3: V.append(v)
    N = min(4, max(1, len(F) // 4)); V = [v for v in V if not (vid and v['name'] == 'side')]
    for i in range(N): json.dump(dict(clip=clip, side=side, arm=arm, frames=F, size=size, wide=wide, views=V, own=OWN[:2] if vid else OWN, out=O, part=[i, N]), open(f'{O}/spec{i}.json', 'w'))
    print(N); sys.exit()
S = json.load(open(f'{O}/spec0.json')); cap = cv2.VideoCapture(f'{D}/{film}.mp4'); V = []
while True:
    ok, f = cap.read()
    if not ok: break
    V.append(f[..., ::-1])
def crop(v, t, c):
    x0, y0 = v['box'][:2]; im = V[min(t, len(V) - 1)][y0:y0 + v['size'][1], x0:x0 + v['size'][0]]; k = size / (wide * v['px']); return Image.fromarray(cv2.warpAffine(im, np.float32([[k, 0, size / 2 - c[0] * k], [0, k, size / 2 - c[1] * k]]), (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(207, 214, 220)))
facts = json.load(open(f'{O}/facts.json')); at = lambda f: facts[min(f, len(facts) - 1)]; tm = lambda f: min(T - 1, round(when(f) / 30 * fps)); png = lambda a, f: Image.open(f'{O}/{a}_{f:04d}.png').convert('RGB')
if vid:
    W = size * (2 * len(S['views']) + 2); q = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{size}', '-r', '30', '-i', '-', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', f'{WS}/out/hand_{clip}_{side}.mp4'], stdin=subprocess.PIPE)
    for f in F: q.stdin.write(np.hstack([np.array(x) for v in S['views'] for x in (crop(v, tm(f), spot(v, tm(f))), png(v['name'], f))] + [np.array(png(a, f)) for a in OWN[:2]]).tobytes())
    q.stdin.close(); q.wait(); print(f'{WS}/out/hand_{clip}_{side}.mp4: ' + ', '.join(f"{v['name']} film, clip" for v in S['views']) + ', palm, back'); sys.exit()
ft = ImageFont.load_default(17)
def sheet(rows, path):
    g = 24; I = Image.new('RGB', (size * len(F) + 92, size * len(rows) + g), '#2a2f36'); d = ImageDraw.Draw(I)
    for i, (name, ims) in enumerate(rows):
        d.multiline_text((6, i * size + size // 2 - 20), name, fill='#ffd0d8' if 'film' in name else 'white', font=ft)
        for j, im in enumerate(ims): I.paste(im, (92 + j * size, i * size))
    for j, f in enumerate(F): d.text((92 + j * size + size / 2, size * len(rows) + 2), str(f), fill='white', font=ft, anchor='ma')
    I.save(path, quality=91); print(path)
rows = []
for v in S['views']: rows += [(v['name'] + '\nfilm', [crop(v, tm(f), spot(v, tm(f))) for f in F]), (v['name'] + '\nclip', [png(v['name'], f) for f in F])]
sheet(rows, f'{WS}/out/look_hand_{clip}_{side}.jpg'); sheet([('clip\n' + a.replace(' ', '\n'), [png(a, f) for f in F]) for a in OWN], f'{WS}/out/look_round_{clip}_{side}.jpg')

# ---- the facts, over every frame
def spans(x, lim):
    on = np.abs(x) > lim; e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); return ', '.join(f'{a}-{b - 1} (up to {np.abs(x[a:b]).max():.0f})' for a, b in zip(e[::2], e[1::2]))
X = {k: np.array([q[k] for q in facts], float) for k in ('up', 'side', 'twist', 'elbow')}; cu = np.array([q['curl'] for q in facts], float); say = []
for k, lim, t in (('up', 62, 'the wrist is bent toward palm or back by more than 62 deg'), ('side', 32, 'the wrist is bent sideways by more than 32 deg'), ('twist', 95, 'the palm is twisted round its forearm by more than 95 deg: the skin there wrings')):
    r = spans(X[k], lim)
    if r: say.append(f'{t}: frames {r}')
ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1))); m, p = (np.array([q[k] for q in facts]) for k in ('m', 'p')); turn = np.maximum(ang(m[1:], m[:-1]), ang(p[1:], p[:-1])); i = turn.argsort()[::-1][:1]
say += [f'the hand turns fastest at {a}: {turn[a]:.0f} deg in a frame' + (' (a fast gesture stays under 20)' if turn[a] > 20 else '') for a in i]; dc = np.abs(np.diff(cu, axis=0)); a, b = np.unravel_index(dc.argmax(), dc.shape); say.append(f"fingers change fastest at {a}: {('thumb', 'index', 'middle', 'ring', 'little')[b]}, {dc[a, b]:.0f} deg in a frame" + (' (a snap: spread it over more frames)' if dc[a, b] > 30 else ''))
off = {}
for v in S['views']:
    k = f"hand_{v['name']}_{nm}"
    if k in Z.files:
        c = cam(v); e = np.array([np.linalg.norm(c(facts[f]['hand']) - Z[k][tm(f)][:2]) / v['px'] * 1000 if Z[k][tm(f)][2] > .4 else np.nan for f in range(min(n, len(facts)))])
        if np.isfinite(e).any(): w = int(np.nanargmax(e)); off[v['name']] = f"{v['name']} {np.nanmedian(e):.0f} in the middle, most {np.nanmax(e):.0f} at {w}"
if off: say.append('from the film (thousandths of her height; 10 is hardly seen): ' + '; '.join(off.values()))
fv = [v for v in J['views'] if v.get('face')]; AIR = V[0][6, 40].astype(int); SKIN = np.array([250, 225, 208])
if fv: o = np.array([str(P['objects'][i]) == 'face' for i in P[fv[0]['name'] + '_ob']]); q = P[fv[0]['name'] + '_px'][o].astype(int); SKIN = np.median(V[0][q[:, 1] + fv[0]['box'][1], q[:, 0] + fv[0]['box'][0]], 0).astype(int)
def across(im, e, w, px):
    """How wide her skin is, square to the forearm: 14 thousandths above the wrist, at the wrist, across the hand. Cut off by a sleeve's edge, or run together with other skin behind it, it says nothing."""
    l = np.linalg.norm(w - e)
    if l < .06 * px: return None
    x = (w - e) / l; y = np.array([-x[1], x[0]]); k = np.arange(-45, 45.1, .5); r = []
    for s in (-14, 0, 26):
        q = np.round((w + x * s / 1000 * px)[None] + y[None] * (k / 1000 * px)[:, None]).astype(int); ok = (q >= 0).all(1) & (q[:, 0] < im.shape[1]) & (q[:, 1] < im.shape[0]); C = np.full((len(k), 3), -999); C[ok] = im[q[ok, 1], q[ok, 0]]; m = np.abs(C - SKIN).max(1) < 46; b = np.flatnonzero(np.diff(np.r_[0, m, 0])); g = max([(i, j - 1) for i, j in zip(b[::2], b[1::2]) if k[i] < 12 and k[j - 1] > -12], key=lambda z: z[1] - z[0], default=None); wd = k[g[1]] - k[g[0]] if g else np.nan
        cut = g and any(0 <= i < len(k) and ok[i] and np.ptp(C[i]) < 26 and C[i].min() > 165 and np.abs(C[i] - AIR).max() > 16 for i in (g[0] - 5, g[1] + 5)); r.append(np.nan if cut or not wd < (40 if s < 10 else 62) else wd)
    return r
W = {'film': [], 'clip': []}
for v in S['views']:
    c = cam(v); x0, y0 = v['box'][:2]; k = size / (wide * v['px'])
    for f in F:
        im = V[min(tm(f), len(V) - 1)][y0:y0 + v['size'][1], x0:x0 + v['size'][0]].astype(int); g_ = G[tm(f)]; e_, w_ = g_[bones.index(nm + 'LowerArm')], g_[bones.index(nm + 'Hand')]; k_ = f"hand_{v['name']}_{nm}"; sh = Z[k_][tm(f)][:2] - c(w_ + (w_ - e_) / max(np.linalg.norm(w_ - e_), 1e-9) * .03) if k_ in Z.files and Z[k_][tm(f)][2] > .4 else 0.; a = across(im, c(e_) + sh, c(w_) + sh, v['px']) if np.abs(sh).max() < 40 else None; q = at(f); mid = c(np.array(q['el']) + (np.array(q['wrist']) - q['el']) * .62) if arm else None
        if mid is None: hd = np.array(q['wrist']); mp = (np.array(q['hand']) - hd) / .8; mid = c(hd + mp * .72)
        b = across(np.array(png(v['name'], f)).astype(int), (c(q['el']) - mid) * k + size / 2, (c(q['wrist']) - mid) * k + size / 2, v['px'] * k); a and W['film'].append(a); b and W['clip'].append(b)
if W['film'] and W['clip']:
    import warnings; warnings.simplefilter('ignore'); a, b = (np.nanmedian(np.array(W[k], float), 0) for k in ('film', 'clip')); t_ = lambda x: f'{x:.0f}' if np.isfinite(x) else '?'; say.append('drawn how wide, film / yours: ' + ', '.join(f'{w} {t_(x)} / {t_(y)}' for w, x, y in zip(('forearm above the wrist', 'wrist', 'hand'), a, b)) + '. One clip can mislead; thinner in all of them is the model, not the clip')
if arm:                                                                    # the joints as a doctor reads them (armfacts.py)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from mq import armfacts
    R_ = json.load(open(AN))[clip]['data']; A_ = armfacts.of_film(Z, nm); B_ = armfacts.of_film(Z, nm, {nm + b: [q['rot'][nm + b] for q in R_] for b in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand')})
    say.append('joints, film / yours: ' + '; '.join(f'{f}: ' + ' '.join(f'{w} {A_[k][tm(f)]:.0f}/{B_[k][min(f, len(R_) - 1)]:.0f}' for w, k in (('elbow', 'elbow'), ('roll', 'rolled'), ('bend', 'bent'), ('side', 'side'))) for f in F))
print(f'HAND {clip} {side}:\n  - ' + '\n  - '.join(say))
