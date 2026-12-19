# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "scipy"]
# ///
"""Reading the reference in world coordinates.
  ref.py zoom VIEW A0 Z0 A1 Z1 [--model]   a crop with a labelled grid -> out/zoom.png (--model: the model beside it)
  ref.py probe VIEW Z [Z ...]              the colour runs along a level line: where each edge is, to 0.001
  ref.py column VIEW A                     the same down a vertical line
  ref.py outline VIEW Z0 Z1 N              the silhouette's left and right edge at N heights
VIEW = front | side | back | q | face_front | face_q | face_side. A = x (front, back: her left is +) or y (side: front is -)."""
import sys, os, json
import numpy as np
from PIL import Image, ImageDraw
WS = os.getcwd(); T = json.load(open(WS + '/ref/task.json')); a = sys.argv[1:]; v = a[1]
def load(v, model=False):
    f = v.startswith('face_'); p = f'{WS}/ref/{v}.png' if not model else f'{WS}/out/check/' + (v if f else 'tex_' + v) + '.png'; I = np.asarray(Image.open(p).convert('RGBA'), float); n = I.shape[0]
    F = T['face_focus'] if f else [0, 0, .5, 1.25]; c = {'side': F[1]}.get(v.replace('face_', ''), F[0]); s = -1 if v.endswith('back') else 1
    return I, (lambda A: ((A - c) * s / F[3] + .5) * n), (lambda z: (.5 - (z - F[2]) / F[3]) * n), (lambda x: ((x + .5) / n - .5) * F[3] * s + c), (lambda y: (.5 - (y + .5) / n) * F[3] + F[2])
I, X, Y, AX, AZ = load(v); n = I.shape[0]
def runs(px, co):
    out = []; s = 0; key = lambda p: None if p[3] < 128 else p[:3]
    for i in range(1, len(px) + 1):
        p, q = key(px[i - 1]), key(px[i]) if i < len(px) else 'end'
        if isinstance(q, str) or (p is None) != (q is None) or (p is not None and np.abs(p - q).max() > 14):
            if i - s >= 2: m = px[s:i].mean(0); out.append((co(s), co(i - 1), '----' if m[3] < 128 else '#%02x%02x%02x' % tuple(int(c) for c in m[:3])))
            s = i
    return out
def show(r): print('  '.join(f'{min(p, q):+.3f}..{max(p, q):+.3f} {c}' for p, q, c in r if c != '----'))
if a[0] == 'probe':
    for z in a[2:]: print(f'z={z}:', end=' '); show(runs(I[int(np.clip(Y(float(z)), 0, n - 1))], AX))
elif a[0] == 'column': show(runs(I[:, int(np.clip(X(float(a[2])), 0, n - 1))], AZ))
elif a[0] == 'outline':
    for z in np.linspace(float(a[2]), float(a[3]), int(a[4])):
        k = np.where(I[int(np.clip(Y(z), 0, n - 1)), :, 3] > 127)[0]; print(f'z={z:.3f}', 'empty' if not len(k) else '%+.4f .. %+.4f' % tuple(sorted((AX(k[0]), AX(k[-1])))))
elif a[0] == 'zoom':
    b = [float(x) for x in a[2:6]]; out = []
    for m in ([False, True] if '--model' in a else [False]):
        J, X, Y, AX, AZ = load(v, m); xs = sorted((X(b[0]), X(b[2]))); ys = sorted((Y(b[1]), Y(b[3]))); im = Image.fromarray(J.astype('uint8'), 'RGBA'); g = Image.new('RGBA', im.size, (136, 153, 170, 255)); g.alpha_composite(im); k = 1000 / max(xs[1] - xs[0], ys[1] - ys[0])
        c = g.crop((int(xs[0]), int(ys[0]), int(xs[1]) + 1, int(ys[1]) + 1)); c = c.resize((int(c.width * k), int(c.height * k)), Image.LANCZOS).convert('RGB'); d = ImageDraw.Draw(c, 'RGBA'); st = next(s for s in (.001, .002, .005, .01, .02, .05, .1, .2) if abs(b[3] - b[1]) / s <= 14 and abs(b[2] - b[0]) / s <= 14)
        for i in range(int(np.ceil(min(b[0], b[2]) / st)), int(max(b[0], b[2]) / st) + 1): x = (X(i * st) - int(xs[0])) * k; d.line((x, 0, x, c.height), fill=(0, 0, 0, 90)); d.text((x + 2, 2), f'{i * st:.3f}', fill=(255, 255, 0, 255), font_size=15, stroke_width=1, stroke_fill=(0, 0, 0))
        for i in range(int(np.ceil(min(b[1], b[3]) / st)), int(max(b[1], b[3]) / st) + 1): y = (Y(i * st) - int(ys[0])) * k; d.line((0, y, c.width, y), fill=(0, 0, 0, 90)); d.text((2, y + 1), f'{i * st:.3f}', fill=(0, 255, 255, 255), font_size=15, stroke_width=1, stroke_fill=(0, 0, 0))
        out.append(c)
    w = Image.new('RGB', (sum(c.width for c in out) + 8 * (len(out) - 1), out[0].height)); x = 0
    for c in out: w.paste(c, (x, 0)); x += c.width + 8
    os.makedirs(WS + '/out', exist_ok=True); w.save(WS + '/out/zoom.png'); print('out/zoom.png')
