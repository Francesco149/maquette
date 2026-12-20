# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow", "numpy"]
# ///
"""What an action looks like.   ./mq.sh study                     what the library has, by kind
                             ./mq.sh study idle_talking [...]   each clip as one picture and its numbers (out/study/CLIP.jpg, CLIP.md)
A figure of sticks (nobody's body: the same directions on an even skeleton), twelve moments from the front, three quarters and the side, the paths of head and hands, and how fast each part moves over time. Look at
two or three clips of an action before you key or choose one: what moves first, what follows, how long it rests, how large it is."""
import glob, gzip, json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
H = os.path.dirname(os.path.abspath(__file__)); F = lambda s: ImageFont.load_default(s); DIRS = ['motion', os.path.join(H, '..', 'library')]
files = {os.path.basename(f)[:-8]: f for d in DIRS[::-1] for f in glob.glob(f'{d}/**/*.clip.gz', recursive=True)}
def mat(q): w, x, y, z = np.array(q) / np.linalg.norm(q); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def body(J):
    """Joints, frame by frame, in leg lengths, on an even skeleton."""
    T = J['tracks']; out = []; a = .42 * J['arm'] / .7 if J.get('arm') else .42
    for i in range(J['frames']):
        g = lambda k: T[k][i]; P = {}; h = np.array(g('p')) + (0, 0, 1.03); R, K, D = mat(g('hips')), mat(g('chest')), mat(g('head')); P['hips'] = h; P['chest'] = h + (R @ (0, 0, .2) + K @ (0, 0, .2)) / 1.; P['neck'] = P['chest'] + K @ (0, 0, .24); P['head'] = P['neck'] + D @ (0, 0, .1); P['top'] = P['head'] + D @ (0, 0, .26); P['nose'] = P['head'] + D @ (0, -.14, .1)
        for s, m in (('L', 1), ('R', -1)):
            A = g('arm' + s); d, hg = np.array(A[:3]), np.array(A[3:6]); t = math.radians(A[6]); hg = hg - d * (hg @ d); hg /= max(np.linalg.norm(hg), 1e-6); l = d * math.cos(t) + np.cross(hg, d) * math.sin(t); P['sh' + s] = P['neck'] + K @ (m * .19, 0, -.05); P['el' + s] = P['sh' + s] + d * a * .5 * 2 * .5; P['wr' + s] = P['el' + s] + l * a * .5; hd = T.get('hand' + s); P['ti' + s] = P['wr' + s] + (np.array(hd[i][:3]) if hd and hd[i] else l) * .11
            P['hp' + s] = h + R @ (m * .1, 0, -.03); f = g('foot' + s); P['an' + s] = np.array(f[:3]); ln = P['an' + s] - P['hp' + s]; L = np.linalg.norm(ln); u = ln / max(L, 1e-6); hx = np.array(f[7:10]); p = np.cross(u, hx - u * (hx @ u)); p = p / max(np.linalg.norm(p), 1e-6); b = math.sqrt(max(0., .2601 - min(L / 2, .51) ** 2)); P['kn' + s] = P['hp' + s] + u * L / 2 + p * b; P['to' + s] = P['an' + s] + mat(f[3:7]) @ (0, -.2, -.06)
        out.append(P)
    return out
BONES = [('hips', 'chest'), ('chest', 'neck'), ('neck', 'head'), ('head', 'nose')] + [(a + s, b + s) for s in 'LR' for a, b in (('sh', 'el'), ('el', 'wr'), ('wr', 'ti'), ('hp', 'kn'), ('kn', 'an'), ('an', 'to'))] + [('neck', 'sh' + s) for s in 'LR'] + [('hips', 'hp' + s) for s in 'LR']
def see(p, az): a = math.radians(az); return p[0] * math.cos(a) + p[1] * math.sin(a), p[2]
def draw(name):
    J = json.load(gzip.open(files[name], 'rt')); P = body(J); n = J['frames']; m = min(12, n); pick = sorted({round(i * (n - 1) / max(1, m - 1)) for i in range(m)}); W, HH, G = 150, 190, 92; im = Image.new('RGB', (W * len(pick) + 150, HH * 3 + G * 4 + 60), '#2a2f36'); d = ImageDraw.Draw(im); d.text((8, 6), f'{name}: {n} frames, {(n - 1) / 30:.1f} s, {"a loop" if J["loop"] else "once"}.  red: her left, blue: her right', fill='white', font=F(16))
    go = np.linspace(0, 1, n)[:, None] * 0; sc = 88
    for r, az in enumerate((0, 35, 90)):
        for c, i in enumerate(pick):
            ox, oy = 150 + c * W + W / 2, 30 + (r + 1) * HH - 14; q = {k: see(v - np.array([P[i]['hips'][0], P[i]['hips'][1], 0]), az) for k, v in P[i].items()}; xy = lambda k: (ox + q[k][0] * sc, oy - q[k][1] * sc); d.line((ox - 60, oy, ox + 60, oy), fill='#4a535e')
            for a, b in BONES: d.line((*xy(a), *xy(b)), fill='#f08a78' if b[-1] == 'L' else '#79b0ee' if b[-1] == 'R' else '#e8e4d8', width=4 if a in ('hips', 'chest') else 3)
            x, y = ((xy('head')[k] + xy('top')[k]) / 2 for k in (0, 1)); d.ellipse((x - 11, y - 13, x + 11, y + 13), outline='#e8e4d8', width=3)
            for k, cl in (('tiL', '#f08a78'), ('tiR', '#79b0ee')): d.line([(ox + see(P[j][k] - np.array([P[i]['hips'][0], P[i]['hips'][1], 0]), az)[0] * sc, oy - see(P[j][k], az)[1] * sc) for j in range(max(0, i - 5), i + 1)], fill=cl, width=1) if i else None
            if r == 2: d.text((ox, oy + 2), f'{i}', fill='#9aa5b1', font=F(12), anchor='ma')
        d.text((8, 30 + r * HH + 80), ('front', 'three quarters', 'side')[r], fill='#c8d2dc', font=F(14))
    y0 = 30 + 3 * HH + 22; w = W * len(pick); rows = (('head', ('top',)), ('hands', ('tiL', 'tiR')), ('hips', ('hips',)), ('feet', ('anL', 'anR'))); txt = []
    for r, (nm, ks) in enumerate(rows):
        S = [np.linalg.norm(np.diff(np.array([p[k] for p in P]), axis=0), axis=1) * 305 for k in ks]; top = max(max(s.max() for s in S), 2.); yb = y0 + (r + 1) * G - 12; d.text((8, yb - 56), f'{nm}\nup to {top:.0f}', fill='#c8d2dc', font=F(13)); d.line((150, yb, 150 + w, yb), fill='#4a535e')
        for s, cl in zip(S, ('#f08a78', '#79b0ee') if len(S) > 1 else ('#e8e4d8',)): d.line([(150 + (j + .5) / (n - 1) * w, yb - v / top * (G - 26)) for j, v in enumerate(s)], fill=cl, width=2)
        for k, s in zip(ks, S): X = np.array([p[k] for p in P]) - np.array([p['hips'] for p in P]) * (nm != 'hips'); rng = np.ptp(X, axis=0) * 305; still = float((s < .15 * s.max()).mean()) if s.max() > 0 else 1.; txt.append(f'| {nm}{"" if len(ks) == 1 else " left" if k.endswith("L") else " right"} | {rng[0]:.0f} | {rng[1]:.0f} | {rng[2]:.0f} | {s.max():.0f} at {int(s.argmax())} | {100 * still:.0f}% |')
    d.text((150, y0 + 4 * G - 8), 'speed over time, thousandths of her height a frame (legs of 305)', fill='#9aa5b1', font=F(12)); os.makedirs('out/study', exist_ok=True); im.save(f'out/study/{name}.jpg', quality=88)
    turn = lambda k: max(math.degrees(math.acos(max(-1., min(1., (np.trace(mat(a) @ mat(J['tracks'][k][0]).T) - 1) / 2)))) for a in J['tracks'][k]); down = {s: ', '.join(f'{a}-{b}' for a, b in J['down'][s]) or 'never' for s in 'LR'}
    md = [f'# {name}', '', f'{n} frames ({(n - 1) / 30:.1f} s), {"a loop" if J["loop"] else "once"}; feet down: left {down["L"]}; right {down["R"]}. Turns from its first frame: hips {turn("hips"):.0f}, chest {turn("chest"):.0f}, head {turn("head"):.0f} deg.', '', 'Sizes in thousandths of her height; hands, head and feet as seen from the hips.', '', '| part | sideways | fore-aft | up-down | fastest | nearly still |', '|---|---|---|---|---|---|', *txt]; open(f'out/study/{name}.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md)); print(f'picture: out/study/{name}.jpg\n')
A = sys.argv[1:]
if not A:
    print('The library (kit/library) and your own clips (motion/). moves.play(\'talk\', \'NAME\') plays one on her.\n'); g = {}
    for k in sorted(files): J = json.load(gzip.open(files[k], 'rt')); g.setdefault(k.split('_')[0], []).append(f'{k} ({(J["frames"] - 1) / 30:.1f} s{", loop" if J["loop"] else ""})')
    for k, v in g.items(): print('- ' + ', '.join(v))
for a in A:
    if a in files: draw(a)
    else: print(f'no clip {a}; near: ' + ', '.join(k for k in sorted(files) if any(w in k for w in a.split('_'))))
