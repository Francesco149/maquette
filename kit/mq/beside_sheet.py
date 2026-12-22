# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pillow"]
# ///
"""beside_sheet.py plan|sheet WORKSPACE CLIP FILM [what] [N | f,f,f | START-END]   (./mq.sh beside): the film above, the clip below, in every view, large. what: body (default), face, handL, handR"""
import sys, os, json, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
mode, WS, clip, film, *A = sys.argv[1:]; D = f'{WS}/out/film'; J = json.load(open(f'{D}/{film}.cams.json' if os.path.exists(f'{D}/{film}.cams.json') else f'{D}/cams.json')); Z = np.load(f'{D}/{film}.fit.npz'); fps = float(Z['fps']); T = len(Z['G']); n = round((T - 1) / fps * 30); what = next((a for a in A if not a[0].isdigit()), 'body'); spec = next((a for a in A if a[0].isdigit()), None)
AN = f'{WS}/out/anim/{clip}.json'; WHEN = json.load(open(AN))[clip].get('when') if os.path.exists(AN) else None; when = lambda f: WHEN[min(f, len(WHEN) - 1)] if WHEN else f; n = len(WHEN) - 1 if WHEN else n      # a clip with a time of its own: which frame of the film each of its frames is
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
rows, off = [], []
for v in [q for q in J['views'] if q['name'] in views]:
    nm = v['name']; x0, y0 = v['box'][:2]; W, H = v['size']; top, low = [], []
    for f in F:
        t = min(len(V) - 1, round(when(f) / 30 * fps)); im = V[t][y0:y0 + H, x0:x0 + W]; me = Image.open(f'{D}/beside/{nm}_{f:04d}.png').convert('RGB')
        if what == 'body': a = Image.fromarray(im).resize(me.size, Image.LANCZOS)
        else:
            c = np.array(R[nm][str(f)][:2]); h = Z[f'hand_{nm}_{"left" if what == "handL" else "right"}'][t] if hand and f'hand_{nm}_left' in Z else None
            if h is not None and h[2] > .4: off.append((f, nm, np.linalg.norm(h[:2] - c) / v['px'] * 1000)); c = h[:2]
            w = wide * v['px'] / 2; M = np.float32([[size / 2 / w, 0, size / 2 - c[0] * size / 2 / w], [0, size / 2 / w, size / 2 - c[1] * size / 2 / w]]); a = Image.fromarray(cv2.warpAffine(im, M, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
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
