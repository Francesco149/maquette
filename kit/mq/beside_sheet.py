# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pillow"]
# ///
"""beside_sheet.py plan|sheet WORKSPACE CLIP FILM [what] [N | f,f,f | START-END]   (./mq.sh beside): the film above, the clip below, in every view, large. what: body (default), face, handL, handR"""
import sys, os, json, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
mode, WS, clip, film, *A = sys.argv[1:]; D = f'{WS}/out/film'; J = json.load(open(f'{D}/{film}.cams.json' if os.path.exists(f'{D}/{film}.cams.json') else f'{D}/cams.json')); Z = np.load(f'{D}/{film}.fit.npz'); fps = float(Z['fps']); T = len(Z['G']); n = round((T - 1) / fps * 30); what = next((a for a in A if not a[0].isdigit()), 'body'); spec = next((a for a in A if a[0].isdigit()), None)
hand = what in ('handL', 'handR'); face = [v['name'] for v in J['views'] if v.get('face')]; body = [v['name'] for v in J['views'] if not v.get('face')]; views = face or body[:1] if what == 'face' else body
k = {'body': 10, 'face': 10}.get(what, 12); size = {'body': 560, 'face': 420}.get(what, 300); wide = .30 if what == 'face' else .13
if spec is None: F = [round(i * n / (k - 1)) for i in range(k)]
elif ',' in spec: F = [int(x) for x in spec.split(',')]
elif '-' in spec: a, b = map(int, spec.split('-')); m = min(k, b - a + 1); F = sorted({round(a + i * (b - a) / max(1, m - 1)) for i in range(m)})
else: k = int(spec); F = [round(i * n / max(1, k - 1)) for i in range(k)]
if mode == 'plan': json.dump(dict(what=what, frames=F, views=views, size=size, wide=wide), open(f'{D}/beside.json', 'w')); sys.exit()
R = json.load(open(f'{D}/beside/where.json')); cap = cv2.VideoCapture(f'{D}/{film}.mp4'); V = []
while True:
    ok, f = cap.read()
    if not ok: break
    V.append(f[..., ::-1])
rows, off = [], []; thick = {}; P = np.load(f'{D}/pts.npz') if hand else None
def across(im, e, w_, px):
    """How wide her skin is, square to the forearm, 14 thousandths above the wrist, at the wrist and across the hand."""
    w_, e = np.array(w_, float), np.array(e, float); l = np.linalg.norm(w_ - e)
    if l < .06 * px: return None                                            # it points at the camera
    x = (w_ - e) / l; y = np.array([-x[1], x[0]]); k = np.arange(-45, 45.1, .5); r = []
    for s in (-14, 0, 26):
        q = np.round((w_ + x * s / 1000 * px)[None] + y[None] * (k / 1000 * px)[:, None]).astype(int); ok = (q >= 0).all(1) & (q[:, 0] < im.shape[1]) & (q[:, 1] < im.shape[0]); m = np.zeros(len(k), bool); m[ok] = np.abs(im[q[ok, 1], q[ok, 0]].astype(int) - SKIN).max(1) < 46; b = np.flatnonzero(np.diff(np.r_[0, m, 0])); g = max([(i, j - 1) for i, j in zip(b[::2], b[1::2]) if k[i] < 12 and k[j - 1] > -12], key=lambda z: z[1] - z[0], default=None); w = k[g[1]] - k[g[0]] if g else np.nan
        cut = g and any(0 <= i < len(k) and ok[i] and np.ptp(im[q[i, 1], q[i, 0]].astype(int)) < 26 and im[q[i, 1], q[i, 0]].min() > 165 and np.abs(im[q[i, 1], q[i, 0]].astype(int) - AIR).max() > 16 for i in (g[0] - 5, g[1] + 5)); r.append(np.nan if cut or not w < (40 if s < 10 else 62) else w)      # cut off by a sleeve's edge, or run together with other skin behind it: says nothing
    return r
if hand: AIR = V[0][6, 40].astype(int); q_ = [(v['box'], P[v['name'] + '_px'][np.array([str(P['objects'][i]) == 'face' for i in P[v['name'] + '_ob']])].astype(int)) for v in J['views'] if v.get('face')]; SKIN = np.median(np.array([V[0][y + b[1], x + b[0]] for b, q in q_ for x, y in q]), 0).astype(int) if q_ else np.array([250, 225, 208])
for v in [q for q in J['views'] if q['name'] in views]:
    nm = v['name']; x0, y0 = v['box'][:2]; W, H = v['size']; top, low = [], []
    for f in F:
        t = min(len(V) - 1, round(f / 30 * fps)); im = V[t][y0:y0 + H, x0:x0 + W]; me = Image.open(f'{D}/beside/{nm}_{f:04d}.png').convert('RGB')
        if what == 'body': a = Image.fromarray(im).resize(me.size, Image.LANCZOS)
        else:
            c = np.array(R[nm][str(f)][:2]); h = Z[f'hand_{nm}_{"left" if what == "handL" else "right"}'][t] if hand and f'hand_{nm}_left' in Z else None
            if h is not None and h[2] > .4: off.append((f, nm, np.linalg.norm(h[:2] - c) / v['px'] * 1000)); c = h[:2]
            w = wide * v['px'] / 2; M = np.float32([[size / 2 / w, 0, size / 2 - c[0] * size / 2 / w], [0, size / 2 / w, size / 2 - c[1] * size / 2 / w]]); a = Image.fromarray(cv2.warpAffine(im, M, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
        if hand:
            cam = P[nm + '_cam']; sd = 'left' if what == 'handL' else 'right'; b_ = [str(x) for x in Z['bones']]; on = lambda p: (W / 2 + (p - cam[6:9]) @ cam[:3] * v['px'], H / 2 - (p - cam[6:9]) @ cam[3:6] * v['px']); G = Z['G'][t]; mine = np.array(R[nm][str(f)]); z = size / (wide * v['px'])
            for who, x in (('film', across(im, on(G[b_.index(sd + 'LowerArm'), :3, 3]), on(G[b_.index(sd + 'Hand'), :3, 3]), v['px'])), ('clip', across(np.array(me), (mine[2:4] - mine[:2]) * z + size / 2, (mine[4:6] - mine[:2]) * z + size / 2, v['px'] * z))): x and thick.setdefault(who, []).append(x)
        top.append(a); low.append(me)
    rows += [(nm, 'film', top), (nm, 'clip', low)]
w, h = rows[0][2][0].size; g = 22; S = Image.new('RGB', (w * len(F), (h * 2 + g) * (len(rows) // 2)), '#2a2f36'); d = ImageDraw.Draw(S); ft = ImageFont.load_default(16)
for i, (nm, kind, ims) in enumerate(rows):
    y = (i // 2) * (2 * h + g) + (h if i % 2 else 0)
    for j, im in enumerate(ims):
        S.paste(im, (j * w, y)); d.text((j * w + 5, y + 4), kind if j == 0 else '', fill='#b01030', font=ft)
        if i % 2: d.text((j * w + w / 2, y + h + 3), f'{F[j]}', fill='white', font=ft, anchor='ma')
out = f'{WS}/out/look_beside_{clip}_{what}.jpg'
if S.width > 4200: S = S.resize((4200, round(S.height * 4200 / S.width)), Image.LANCZOS)
S.save(out, quality=90); print(out)
if off: print(f'{what}: from the film by (thousandths of her height; 10 is hardly seen) ' + ', '.join(f'{nm} {f}: {x:.0f}' for f, nm, x in off if x > 12) or f'{what}: where the film has it, everywhere')
if len(thick) == 2:
    import warnings; warnings.simplefilter('ignore'); a, b = (np.nanmedian(np.array(thick[k], float), 0) if len(thick[k]) else np.full(3, np.nan) for k in ('film', 'clip')); t_ = lambda x: f'{x:.0f}' if np.isfinite(x) else '?'
    if np.isfinite(a).any() and np.isfinite(b).any(): print(f'{what}: how wide it is drawn, film / yours (thousandths of her height): forearm just above the wrist {t_(a[0])} / {t_(b[0])}, wrist {t_(a[1])} / {t_(b[1])}, hand {t_(a[2])} / {t_(b[2])}. One clip can mislead (a sleeve's edge, a hand before her face); thinner in all of them is the model, not the clip')
