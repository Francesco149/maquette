# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow", "numpy<2.3", "scipy"]
# ///
"""A film of her, read back.   ./mq.sh film VIDEO [NAME]   (made from out/film/start.png: ./mq.sh film-start, or all in one: ./mq.sh film-make NAME "what she does")
out/film/NAME.jpg   the film as pictures: twenty moments spread over it, then every frame of its quickest second, each with its frame number at 30 a second, as you will key it
out/film/NAME.md    where her hands and her head are over time, in her own measures (thousandths of her height; hands as hand_ik wants them: from the chest), and when they rest
Colour is enough to find them: she is painted flat, and her first frame says what her skin looks like and where her hands were. Key from it: the beats, the poses, what rests; not its every wobble."""
import json, math, subprocess, sys, os, shlex
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import label, median_filter, binary_dilation, gaussian_filter1d
if sys.argv[1] == 'make':                                               # film.py make NAME "what she does": the film itself, by the command in MQ_VIDEO
    name, act = sys.argv[2], sys.argv[3].strip().rstrip('.'); out = os.path.abspath(f'out/film/{name}.mp4'); cmd = os.environ.get('MQ_VIDEO', '')
    text = f'Anime character, flat cel shading, full body, static camera, plain background. {act}. Then she returns to how she stood. Smooth high quality game animation, natural timing, one clear action, clear poses.'
    if not cmd: sys.exit(f'No MQ_VIDEO is set (agent.env; docs/models.md). Make the film yourself with any image-to-video model: first frame out/film/start.png, 5 seconds, this text:\n  {text}\nthen ./mq.sh film FILE {name}')
    if os.path.exists(out): os.replace(out, out[:-4] + '_before.mp4')
    subprocess.run([a.format(image=os.path.abspath('out/film/start.png'), prompt=text, out=out) for a in shlex.split(cmd)], check=True); sys.argv[1:] = [out, name]
if sys.argv[1] == 'beside':                                             # film.py beside CLIP NAME: the clip under the film it was keyed from
    clip, name = sys.argv[2:4]; J = json.load(open(f'out/film/{name}.json')); F = J['show']; cw, ch = 190, 329; im = Image.new('RGB', (cw * 10, (ch * 2 + 22) * ((len(F) + 9) // 10)), '#2a2f36'); d = ImageDraw.Draw(im); A = Image.open(f'out/film/{name}_show.png').convert('RGB')
    for k, f in enumerate(F):
        x, y = (k % 10) * cw, (k // 10) * (ch * 2 + 22); im.paste(A.crop((k * 240, 0, k * 240 + 240, 416)).resize((cw, ch), Image.LANCZOS), (x, y)); im.paste(Image.open(f'out/film/{clip}_{f:04d}.png').convert('RGB').resize((cw, ch), Image.LANCZOS), (x, y + ch)); d.text((x + cw / 2, y + 2 * ch + 4), str(f), fill='white', font=ImageFont.load_default(13), anchor='ma')
    im.save(f'out/film/beside_{clip}.jpg', quality=88); sys.exit(print(f'out/film/beside_{clip}.jpg: the film above, {clip} below, at the same moments'))
v = sys.argv[1]; name = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(os.path.basename(v))[0]; D = 'out/film'; J = json.load(open(D + '/camera.json')); W, H = J['size']; F = lambda s: ImageFont.load_default(s)
q = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate', '-of', 'csv=p=0', v], capture_output=True, text=True).stdout.strip().split('/'); fps = float(q[0]) / float(q[1] if len(q) > 1 else 1)
V = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', f'scale={W}:{H}:flags=area', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout, np.uint8).reshape(-1, H, W, 3); n = len(V); t30 = np.arange(n) / fps * 30
S = np.asarray(Image.open(D + '/start.png').convert('RGB')).astype(int); skin = np.median(np.concatenate([S[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4].reshape(-1, 3) for x, y in J['hands'].values()]), 0)
from filmface import Face, runs
np.seterr(all='ignore'); fr = Face(J, D); E = fr.read(V, fps) if fr.ok else None; up = E['eye'] if E else np.zeros((n, 2))      # how far her face has moved: chin and ears go with it
last = {s: np.array(p, float) for s, p in J['hands'].items()}; head0 = np.array(J['head']); R = J['headr']; rows = []; ears = None; area = None; face0 = None; c0 = None; miss = dict(L=0, R=0)
def mask(a): e = a.astype(int) - skin; return (np.abs(e - e.mean(-1, keepdims=True)).max(-1) < 16) & (np.abs(e).max(-1) < 46)
for i in range(n):
    m = mask(V[i]); face = np.zeros_like(m); yy, xx = np.mgrid[:H, :W]; L, k = label(m); z = np.bincount(L.ravel()); blobs = []
    for j in np.argsort(-z[1:])[:9] + 1:
        if z[j] < 40: continue
        ys, xs = np.nonzero(L == j); blobs.append((z[j], np.array([xs.mean(), ys.mean()]), ys, xs))
    f = min((b for b in blobs if b[0] > 900), key=lambda b: np.linalg.norm(b[1] - (head0 + (0, R * .55))), default=None); top = None if f is None else np.array([f[3][f[2] < f[2].min() + R * .5].mean(), f[2].min()])
    if ears is None: ears = [(b[1].copy(), b[0]) for b in blobs if b is not f and min(np.linalg.norm(b[1] - p) for p in last.values()) > 40]     # skin that is neither face nor hand in her first frame: ears, feet
    hands = [b for b in blobs if b is not f and b[0] >= 90 and all(np.linalg.norm(b[1] - (up[i] if e[1] < head0[1] + 2.5 * R else 0) - e) > (40 if b[0] < 1.7 * z_ else 18) for e, z_ in ears)]; at_face = f is not None and f[2].max() > (rows[0]['chin'] + up[i][1] if rows else f[2].max()) + 12; got = {}
    if area is None: area = sum(b[0] for b in hands) / 2 or 700.          # one hand, in pixels
    chin = rows[0]['chin'] + up[i][1] if rows else 0; opt = [(b[1], b[0], b) for b in hands]
    if at_face:                                                           # what hangs from her chin: one hand against it, or two clasped below it
        dn = (f[2] > chin + 3) & (f[2] < chin + R * .55); two = dn.sum() > 1.5 * area; lo = dn if two else (f[2] > chin - 2) & (f[2] < chin + R * .27); opt.append((np.array([f[3][lo].mean(), f[2][lo].mean()]) if lo.any() else f[1], max(area * 1.2, float(dn.sum())), f))
    if f is not None and face0 is None: face0 = np.zeros((H, W), bool); face0[f[2], f[3]] = True
    if f is not None and c0 is None:
        for q in ('blink', 'happy'):                                     # with her lids down there is skin where her eyes were
            if fr.P.get(q) is not None: m_ = mask(fr.P[q]); m_[int(f[2].max()) + 1:] = False; m_[:, :int(f[3].min())] = False; m_[:, int(f[3].max()) + 1:] = False; face0 |= m_
        face0 = binary_dilation(face0, iterations=6); c0 = np.array([f[3].mean(), f[2].mean()])
    if f is not None and rows and not at_face:                           # a hand on her cheek or at her eye: skin where her hair was, next to the face
        y_, x_ = f[2] - int(round(up[i][1])), f[3] - int(round(up[i][0])); ok = (y_ >= 0) & (y_ < H) & (x_ >= 0) & (x_ < W); ok[ok] = ~face0[y_[ok], x_[ok]]; ok &= f[2] > c0[1] + up[i][1] - .25 * R      # not the brow between her bangs
        if ok.sum() > .3 * area: P_ = np.stack([f[3][ok], f[2][ok]], 1).astype(float); q = np.linalg.norm(P_ - c0 - up[i], axis=1); x = P_[q <= np.percentile(q, 35)].mean(0); opt.append((x + (c0 + up[i] - x) * .35, max(area * 1.2, float(ok.sum())), f)); lo = ok; at_face = True
    best = None                                                          # both hands at once: each in a patch of skin, at her face, both in one patch if it is large enough for two, or not seen
    for a in (*range(len(opt)), None):
        for b in (*range(len(opt)), None):
            c = sum(70. + 14 * min(miss[s], 4) if k is None else min(170., np.linalg.norm(opt[k][0] - last[s])) / (1 + .6 * min(miss[s], 4)) for s, k in (('L', a), ('R', b)))
            if a == b and a is not None: c += 400 * any(np.linalg.norm(opt[a][0] - last[s]) > 75 for s in 'LR')
            if a == b and a is not None: c += 20 if opt[a][2] is f else 0 if opt[a][1] > 1.45 * area else 60 if opt[a][1] > 1.15 * area else 400
            if a is not None and b is not None and a != b and opt[a][0][0] < opt[b][0][0] - 4: c += 12
            for k, o, s in ((a, b, 'R'), (b, a, 'L')): c += 130 * (k is not None and k != o and miss[s] < 2 and np.linalg.norm(opt[k][0] - last[s]) < 45)      # nobody takes the other hand's place
            c += sum(45 * min(1.5, o[1] / area) for k, o in enumerate(opt) if k not in (a, b))      # skin nobody claims
            if best is None or c < best[0]: best = (c, a, b)
    for s, k in (('L', best[1]), ('R', best[2])):
        miss[s] = miss[s] + 1 if k is None else 0
        if k is None: continue
        x = opt[k][0]
        if best[1] == best[2] and opt[k][2] is f: x = x + (12 if s == 'L' else -12, 0)
        elif best[1] == best[2]: e = opt[k][2]; o = np.argsort(e[3]); h = o[len(o) // 2:] if s == 'L' else o[:len(o) // 2]; x = np.array([e[3][h].mean(), e[2][h].mean()])
        got[s] = last[s] = x
    out = np.abs(V[i].astype(int) - np.median(V[i][:12].reshape(-1, 3), 0)).max(-1) > 45; y0 = int(np.argmax(out.sum(1) > 6)); hx = np.nonzero(out[y0:y0 + int(R)])[1]
    rows.append(dict(head=np.array([hx.mean() if len(hx) else np.nan, y0], float), chin=f[2].max() if f is not None and not rows else (rows[0]['chin'] if rows else 0), face=top, hands=got, at_face=bool(at_face)))
def world(p, depth):
    """A place in the picture as hand_ik wants it, from her chest, at this depth (y)."""
    r, u, c, d = (np.array(J[k]) for k in ('right', 'up', 'center', 'toward')); q = c + r * (p[0] - W / 2) / J['px'] + u * (H / 2 - p[1]) / J['px']; k = (depth - q[1]) / d[1]; return (q + d * k - np.array(J['chest'])) * 1000
X = {s: np.array([r['hands'].get(s, [np.nan, np.nan]) for r in rows], float) for s in 'LR'}
for s in 'LR':
    for a in (0, 1): g = np.isfinite(X[s][:, a]); X[s][:, a] = np.interp(np.arange(n), np.flatnonzero(g), X[s][g, a]) if g.any() else 0; X[s][:, a] = median_filter(X[s][:, a], 3, mode='nearest')
P3 = {s: np.array([world(p, J['hand3'][s][1]) for p in X[s]]) for s in 'LR'}; base = {s: P3[s][0] - (np.array(J['hand3'][s]) - np.array(J['chest'])) * 1000 for s in 'LR'}; P3 = {s: P3[s] - base[s] for s in 'LR'}; fc = np.array([r['head'] for r in rows]); fc = (fc - fc[0]) / J['px'] * 1000; sp = {s: np.linalg.norm(np.diff(P3[s][:, [0, 2]], axis=0), axis=1) * fps / 30 for s in 'LR'}
def spans(s):
    v = median_filter(np.maximum(sp['L'], sp['R']) if s == 'both' else sp[s], 3); mv = v > max(2.5, .14 * v.max()); e = np.flatnonzero(np.diff(np.r_[0, mv.astype(int), 0])); return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a > 1 or v[a:b].max() > .4 * v.max()]
Q = np.stack([P3[s][:, a] for s in 'LR' for a in (0, 2)], 1); ker = np.exp(-.5 * (np.arange(-3, 4) / 1.) ** 2); ker /= ker.sum(); Q = np.stack([np.convolve(np.pad(q, 3, 'edge'), ker, 'valid') for q in Q.T], 1)
def ease_fast(q):                                                      # a film throws a hand across her in four frames; cloth and a professional take eight
    v = np.linalg.norm(np.gradient(q, axis=0), axis=1) * fps / 30; w = np.clip((v - 15) / 12, 0, 1); k_ = max(1, int(round(5 * fps / 30))); w = np.max([np.roll(w, d) for d in range(-k_, k_ + 1)], 0); w = gaussian_filter1d(w, 1.5); return q * (1 - w[:, None]) + gaussian_filter1d(q, 3.4 * fps / 30, axis=0, mode='nearest') * w[:, None]
Q[:, :2], Q[:, 2:] = ease_fast(Q[:, :2]), ease_fast(Q[:, 2:])
def keys(a, b, tol=14.):                                               # the few frames a straight line between keys cannot do without
    if b - a < 2: return []
    w = (np.arange(a, b + 1) - a)[:, None] / (b - a); e = np.abs(Q[a:b + 1] - (Q[a] + (Q[b] - Q[a]) * w)).max(1); k = a + int(e.argmax()); return keys(a, k) + [k] + keys(k, b) if e.max() > tol else []
KEY = [0] + keys(0, n - 1) + [n - 1]; rest = {s: (np.array(J['hand3'][s]) - np.array(J['chest'])) for s in 'LR'}
pick = sorted({round(i * (n - 1) / 19) for i in range(20)}); md = [f'# {name}', '', f'{n} frames at {fps:g} a second: {(n - 1) / fps:.1f} s, {t30[-1]:.0f} frames at 30. Frames below are at 30 a second.', '', 'Hands move: ' + '; '.join(f'{s}: ' + (', '.join(f'{t30[a]:.0f}-{t30[min(b, n - 1)]:.0f}' for a, b in spans(s)) or 'not at all') for s in 'LR') + '. Between these they rest: let them.', '', '| frame | left hand x, z | right hand x, z | at the face | head moved right, down |', '|---|---|---|---|---|']
say = lambda i, s: f"{P3[s][i][0]:.0f}, {P3[s][i][2]:.0f}" if s in rows[i]['hands'] else 'not seen'
for i in pick: md.append(f"| {t30[i]:.0f} | {say(i, 'L')} | {say(i, 'R')} | {'yes' if rows[i]['at_face'] else ''} | {fc[i][0]:.0f}, {fc[i][1]:.0f} |")
md += ['', 'x: to her left; z: up, both from the chest bone, as `c.key(f, {\'handL.x\': ..., \'handL.z\': ...})` with `hand_ik(\'L\', \'chest\')` (divide by 1000). They are the middle of the hand: the wrist is about 25 behind it, away from the fingers. `not seen`: behind the other hand, a sleeve or her head; look at the picture. The head is read from its outline against the ground: a nod or a turn shows in the picture only. Depth cannot be seen: hold the hand just in front of what it passes.']
md += ['', '## Keys', '', f"The frames her hands cannot do without: a first draft of the arms. Then, from the picture: depth, which way the palms face, the fingers, trunk, head, face. `y` is yours (folded at rest they are at {rest['L'][1]:.3f}; in front of the chest about -.15).", '', '```python']
for i in KEY: md.append(f"c.key({t30[i]:.0f}, {{" + ', '.join(f"'hand{s}.{a}': {Q[i][j + 2 * (s == 'R')] / 1000:.3f}" for s in 'LR' for j, a in enumerate('xz')) + '})' + ('' if all(s in rows[i]['hands'] for s in 'LR') else '    # ' + ' and '.join({'L': 'left', 'R': 'right'}[s] for s in 'LR' if s not in rows[i]['hands']) + ' not seen'))
md += ['```']
# her head, back and face, by comparison with her own pictures (mq/filmface.py), and a clip to start from
def thin(T, tol):                                                      # the frames a curve cannot do without
    T = np.asarray(T, float).reshape(n, -1) / tol
    def go_(a, b):
        if b - a < 2: return []
        w = (np.arange(a, b + 1) - a)[:, None] / (b - a); e = np.abs(T[a:b + 1] - (T[a] + (T[b] - T[a]) * w)).max(1); k = a + int(e.argmax()); return go_(a, k) + [k] + go_(k, b) if e.max() > 1 else []
    return [0] + go_(0, n - 1) + [n - 1]
if E:
    md += ['', '## Head, back, face', '', 'Degrees from her first frame (bend forward, to her left side, turned to her left), the weight to her left and up in thousandths; lids shut as in a blink or in a smile, how wide the eyes, how open the mouth (0 to 1). `hidden`: her fringe or a hand is before her eyes.', '', '| frame | head | back | weight | eyes | mouth |', '|---|---|---|---|---|---|'] + [f"| {t30[i]:.0f} | {' '.join(f'{x:.0f}' for x in E['look'][i])} | {' '.join(f'{x:.0f}' for x in E['back'][i])} | {' '.join(f'{x:.0f}' for x in E['root'][i])} | {E['shut'][i] or ('wide %.1f' % E['wide'][i] if E['wide'][i] > .2 else '')} | {E['mouth'][i]:.1f} |" for i in pick]
near = lambda i, k: all(np.abs(Q[i][2 * j:2 * j + 2] - Q[k][2 * j:2 * j + 2]).max() < 22 for j in (0, 1)); calm = near(n - 1, 0) or np.abs(Q[n - 1] - Q[0]).max() < 45; go = next((i for i in range(n) if not near(i, 0)), n - 1); home = (next((i for i in range(n - 1, -1, -1) if not near(i, n - 1)), 0) + 1) if calm else n; nf = int(round(t30[-1])); on = [i for i in KEY if go <= i < home]; on = on or [go]
dr = ['"""' + f'{name}, read off out/film/{name}.jpg and .md. A draft: say here what happens and when, then correct palms, depth, whatever beside_{name}.jpg shows."""', f"c = Clip('{name}', {nf}); moves.follow(c, 2.2, 1.8); c.stand()", f"for f in (0, {max(1, int(t30[go]) - 4)}" + (f", {min(nf - 1, int(t30[min(home, n - 1)]) + 1)}" if calm and home < n - 1 else '') + (f", {nf}" if calm else '') + "): moves.settle(c, f)", '', '# hands: side, outward, up (the middle of the hand, from the chest), and the arm that goes with it']
sh = E['root'][:, 0] + E['back'][:, 1] * 1.2 if E else fc[:, 0] * .5
def lean(i, x, z):                                                     # the film measures in the room, a hand is keyed from her chest: what she leans is taken off it
    if not E: return x, z
    b = min(55., max(-30., E['back'][i][0])); hip = max(0., b - 8) * .45; b = math.radians(hip + .7 * (b - hip)); q = math.radians(.7 * E['back'][i][1]); z = z * math.cos(b) + 130 * math.sin(b); return x * math.cos(q) - z * math.sin(q), x * math.sin(q) + z * math.cos(q)
for i in on: dr.append(f"f = {max(2, t30[i] - 2):.0f}; " + '; '.join("moves.hand(c, f, '%s', %.3f, %.3f)" % (s, g * p[0] / 1000, p[1] / 1000) for s, g, j in (('L', 1, 0), ('R', -1, 2)) for p in [lean(i, Q[i][j] - sh[i], Q[i][j + 1])]))
if E:
    dr += ['', '# weight, hips, back, head'];  cl = lambda v, m: float(np.clip(v, -m, m))
    for i in sorted(set(thin(np.c_[E['look'], E['back'][:, :2], E['root'][:, 0] / 2], 3.5)) - {0, n - 1} | ({n - 1} if not calm else set())):
        b = cl(E['back'][i][0], 55); hip = max(0., b - 8) * .45; L_, K_, R_ = E['look'][i], E['back'][i], E['root'][i]; dr.append(f"moves.body(c, {max(2, t30[i] - 1):.0f}, {12 + cl(R_[0], 30):.0f}, {hip * 1.3:.0f}, {-9 + cl(R_[1], 15 if b > 25 else 48):.0f}, ({hip:.0f}, 2.6, -2), ({1.5 + b - hip:.0f}, {-5 + cl(K_[1], 14):.0f}, {4 + cl(K_[2], 14):.0f}), ({1 + cl(L_[0], 30):.0f}, {5.4 + cl(L_[1], 24):.0f}, {2 + cl(L_[2], 35):.0f}))")
    dr += ['', '# face']; kf = {}
    for k, q, m in (('aa', E['mouth'], 1.), ('surprised', E['wide'], .8)):
        for i in thin(q, .16): kf.setdefault(round(t30[i]), {})['face.' + k] = round(float(min(1, q[i] * m)), 2) if q[i] > .12 else 0.; kf[round(t30[i])].update({'face.happy': round(.17 * (1 - min(1., float(q[i]))), 2)} if k == 'surprised' else {})
    shut = [(a, b, 'happy' if 'happy' in E['shut'][a:b] else 'blink') for a, b in runs(np.array([h in ('blink', 'happy') for h in E['shut']]))]
    long_ = []                                                          # shut, a frame or three misread (or her eyes out of sight), shut: still shut
    for x in shut: long_ = long_[:-1] + [(long_[-1][0], x[1], 'happy' if 'happy' in (x[2], long_[-1][2]) and x[2] == long_[-1][2] else long_[-1][2] if long_[-1][1] - long_[-1][0] > x[1] - x[0] else x[2])] if long_ and (t30[x[0]] - t30[long_[-1][1] - 1] < 9 or all(E['shut'][k] for k in range(long_[-1][1], x[0]))) else long_ + [x]
    shut = long_
    if calm: kf = {f: d for f, d in kf.items() if f < nf - 4}; kf[nf] = {'face.aa': 0., 'face.surprised': 0., 'face.happy': .17}
    for f in kf:
        if any(t30[x] - 6 < f < t30[min(y, n - 1)] + 5 for x, y, q in shut): kf[f] = {k: v for k, v in kf[f].items() if k == 'face.aa'}      # shut lids have the last word
    for f, d in sorted(kf.items()): dr.append(f"c.key({f}, {d})") if d else None
    for a, b, q in shut:
        a, b = t30[a], t30[min(b, n - 1)]; z = .17 if q == 'happy' else 0
        if q == 'blink': dr.append(f"c.key({max(1, a - 3):.0f}, {{'face.happy': .12}}).key({a:.0f}, {{'face.happy': 0}}).key({max(a + 1, b - 1):.0f}, {{'face.happy': 0}}).key({b + 3:.0f}, {{'face.happy': .12}})")      # a smile, even a small one, holds the lids up
        dr.append(f"c.key({max(1, a - 3):.0f}, {{'face.{q}': {z}}}).key({a:.0f}, {{'face.{q}': 1}}).key({max(a + 1, b - 1):.0f}, {{'face.{q}': 1}}).key({b + 3:.0f}, {{'face.{q}': {z}}})")
if os.path.isdir('clips') and not os.path.exists(f'clips/{name}.py'): open(f'clips/{name}.py', 'w').write('\n'.join(dr) + '\n'); md += ['', f'A draft with these hands and arms to match: clips/{name}.py (./mq.sh anim {name} --fast, then ./mq.sh film-beside {name} {name}).']
open(f'{D}/{name}.md', 'w').write('\n'.join(md) + '\n'); v_ = np.maximum(sp['L'], sp['R']); c0 = int(np.convolve(v_, np.ones(max(3, int(fps / 2))), 'same').argmax()); near = [i for i in range(max(0, c0 - 10), min(n, c0 + 10))]; cw, ch = 190, int(190 * H / W); show = Image.new('RGB', (240 * len(pick), 416)); [show.paste(Image.fromarray(V[i]).resize((240, 416), Image.LANCZOS), (240 * k, 0)) for k, i in enumerate(pick)]; show.save(f'{D}/{name}_show.png'); json.dump(dict(show=[round(t30[i]) for i in pick]), open(f'{D}/{name}.json', 'w')); im = Image.new('RGB', (cw * 10, (ch + 18) * 4), '#2a2f36'); d = ImageDraw.Draw(im)
for k, i in enumerate(pick + near): x, y = (k % 10) * cw, (k // 10) * (ch + 18); im.paste(Image.fromarray(V[i]).resize((cw, ch), Image.LANCZOS), (x, y)); d.text((x + cw / 2, y + ch + 2), f'{t30[i]:.0f}' , fill='white' if k < 20 else '#8fd0ff', font=F(13), anchor='ma')
im.save(f'{D}/{name}.jpg', quality=88); print('\n'.join(md)); print(f'\npicture: {D}/{name}.jpg (first two rows: the whole film; last two: its quickest stretch, every frame)')
