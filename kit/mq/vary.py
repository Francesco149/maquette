# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pillow"]
# ///
"""Many candidates of one clip side by side under its film (./mq.sh vary CLIP [FILE] ...): baked, checked, measured, ranked, drawn as one sheet.
  vary CLIP                          FILE is vary/CLIP.py; if there is none it is written: the clip is baked, held against the film, and what is usually wrong becomes the first candidates
  vary CLIP FILE [NAME ...]          only these candidates; NAME+NAME*1.5 is one too: two together, the second half as strong again
     --rounds N   (2) after the first round the best of each side are put together, made stronger and weaker, and tried again; 0: only the clip as it is against the film
     Every candidate is a draft first (its motion checked), and only the best three of each side get their cloth, the clip as it is beside them.    --draft  no cloth at all, for hands and fingers    --cloth  cloth for every one
     --at L:20,28,50 R:18,50         the moments (by itself: where the hand rests, where it is fastest, where it lands)    --view side  another camera of the film    --film NAME    --side L
  vary CLIP --take best              the winner into clips/CLIP.py; or --take L=soft+crook*1.5 R=path
FILE holds plain functions, each a candidate: def soft(c, s, k=1.): moves.offset(c, s, [(24, dict(elbow=9 * k))])       s: 'L' or 'R', it is called for both; k: how much (leave it out: no stronger and weaker ones); only='L': for that side alone.
Left and right are judged and chosen apart, from the same bakes: eight functions are eight bakes and sixty-four pairs. The pair that won is baked once more together. A name with _ in front is a helper.
A candidate borrows hair and skirt from the clip as it is and gets one take of cloth; the last word is ./mq.sh anim CLIP."""
import sys, os, ast, json, re, math, hashlib, subprocess, textwrap, time, shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
WS = os.path.abspath(sys.argv[1]); A = sys.argv[2:]; opt = {}; pos = []
i = 0
while i < len(A):
    if A[i] in ('--help', '-h', 'help'): print(__doc__); sys.exit()
    if A[i] in ('--draft', '--cloth'): opt[A[i][2:]] = True
    elif A[i] in ('--at', '--take'):
        k = A[i][2:]; opt[k] = []
        while i + 1 < len(A) and not A[i + 1].startswith('--'): opt[k] += A[i + 1].split(); i += 1
    elif A[i].startswith('--'): opt[A[i][2:]] = A[i + 1] if i + 1 < len(A) else sys.exit(f'{A[i]} needs a value; ./mq.sh vary --help'); i += 1
    else: pos += A[i].split()                                             # 'a b a+b' in one pair of quotes is three names too
    i += 1
if not pos: sys.exit(__doc__)
clip = pos[0]; SRC = f'{WS}/clips/{clip}.py'; FILE = os.path.join(WS, pos[1]) if len(pos) > 1 and pos[1].endswith('.py') else f'{WS}/vary/{clip}.py'; only = [p for p in pos[1:] if not p.endswith('.py')]; OUT = f'{WS}/out/vary/{clip}'; os.makedirs(OUT, exist_ok=True)
if not os.path.exists(SRC): sys.exit(f'no clips/{clip}.py: vary works on a clip in a file of its own')
SIDE = {'L': 'left', 'R': 'right'}; WIDE_ = bool(json.load(open(f'{WS}/out/rig.json')).get('sheets'))      # the outline of a sleeve that is still stiff says nothing: without it drafts rank more like cloth does
BASE = open(SRC).read(); m = re.search(rf"^(\w+)\s*=\s*moves\.play\(\s*'{clip}'(?:\s*,\s*'(\w+)')?", BASE, re.M); VAR = m[1] if m else 'c'; KEEP = 3; film = opt.get('film') or (m[2] or clip if m else clip); D = f'{WS}/out/film'; FILM = all(os.path.exists(f'{D}/{x}') for x in (f'{film}.mp4', f'{film}.fit.npz', 'pts.npz', 'cams.json')); draft = bool(opt.get('draft')); DRY = not draft and not WIDE_;      # no wide sleeve, no cloth to lay: the first look is the last

# ------------------------------------------------------------ candidates as source
def read(path):
    T = ast.parse(open(path).read()); src = open(path).read(); seg = lambda n: ast.get_source_segment(src, n); fn = {}; other = []
    for n in T.body:
        if isinstance(n, ast.FunctionDef) and not n.name.startswith('_'):
            a = [x.arg for x in n.args.args]; d = dict(zip(a[len(a) - len(n.args.defaults):], n.args.defaults)); fn[n.name] = dict(src=seg(n), side=len(a) > 1 and a[1] == 's', k='k' in a, only=ast.literal_eval(d['only']) if 'only' in d else 'LR', why=(ast.get_docstring(n) or '').split('\n')[0])
        elif not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)): other.append(seg(n))
    return fn, other
def block(plan, n):
    """plan: {'L': [(name, k), ...], 'R': ..., 'all': [name]} as source to put behind the clip's own."""
    use = [x for s in 'LR' for x, _ in plan.get(s, [])] + list(plan.get('all', []))
    if not use: return ''
    body = other_ + [FN[x]['src'] for x in dict.fromkeys(use)] + [f"{x}({VAR}, '{s}'" + (f', {k:g})' if FN[x]['k'] and k != 1 else ')') for s in 'LR' for x, k in plan.get(s, [])] + [f'{x}({VAR})' for x in plan.get('all', [])]
    return f'\n\n# ---- from {os.path.relpath(FILE, WS)}: ' + '; '.join(f'{s} {word(plan[s])}' for s in 'LR' if plan.get(s)) + f'\ndef taken_{n}({VAR}):\n' + textwrap.indent('\n'.join(body), '    ') + f'\n\ntaken_{n}({VAR})\n'
def word(p): return '+'.join(n + (f'*{k:g}' if k != 1 else '') for n, k in p) or 'as it is'
def plan_of(w):
    out = []
    for x in filter(None, w.split('+')):
        n, _, k = x.partition('*')
        if n not in FN: sys.exit(f'no candidate {n} in {os.path.relpath(FILE, WS)}; there are: ' + ', '.join(FN))
        out.append((n, float(k or 1)))
    return [] if w in ('as it is', 'base') else out

# ------------------------------------------------------------ the film
views = []; T = 0; V = []
if FILM:
    J = json.load(open(f'{D}/{film}.cams.json' if os.path.exists(f'{D}/{film}.cams.json') else f'{D}/cams.json')); Z = np.load(f'{D}/{film}.fit.npz'); P = np.load(f'{D}/pts.npz'); fps = float(Z['fps']); G = Z['G']; T = len(G); bones = [str(b) for b in Z['bones']]; N = round((T - 1) / fps * 30); views = [v for v in J['views'] if not v.get('face')]; cap = cv2.VideoCapture(f'{D}/{film}.mp4')
    while True:
        ok, f = cap.read()
        if not ok: break
        V.append(f)
    CAM = {v['name']: P[v['name'] + '_cam'] for v in J['views']}; WHEN = []; when = lambda f: WHEN[min(max(f, 0), len(WHEN) - 1)] if WHEN else f; tm = lambda f: min(T - 1, len(V) - 1, round(when(f) / 30 * fps)); B = lambda s, b, t: G[t, bones.index(SIDE[s] + b)][:3, 3]      # when: a clip with a time of its own (moves.play time=), which frame of the film each of its frames is; B = lambda s, b, t: G[t, bones.index(SIDE[s] + b)][:3, 3]
    def see(v, p): c = CAM[v['name']]; q = np.asarray(p, float) - c[6:9]; return np.array([c[10] / 2 + q @ c[:3] * c[9], c[11] / 2 - q @ c[3:6] * c[9]])
    def film_arm(v, s, f):
        """Wrist and elbow of the film in this view: the solved skeleton, put right by the patch of skin where the hand was found."""
        t = tm(f); w, e = B(s, 'Hand', t), B(s, 'LowerArm', t); a, b = see(v, w), see(v, e); k = f"hand_{v['name']}_{SIDE[s]}"
        if k in Z.files and Z[k][t][2] > .4:
            sh = Z[k][t][:2] - see(v, w + (w - e) / max(np.linalg.norm(w - e), 1e-9) * .03)
            if np.abs(sh).max() < 40: a, b = a + sh, b + sh
        return a, b
    def panel(v, f): x, y = v['box'][:2]; return V[tm(f)][y:y + v['size'][1], x:x + v['size'][0]]
    objs = [str(o) for o in P['objects']]; KIND = ('sleeve', 'skin', 'hair', 'skirt', 'air'); cen = []; which = []      # what colour each thing has in the film's first frame, a render of her
    lab = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); pal = {}
    for v in views:
        im = lab(panel(v, 0)); pal.setdefault('air', []).extend(im[:40, 8:80].reshape(-1, 3)[::9])
        for (x, y), o in zip(P[v['name'] + '_px'].astype(int), P[v['name'] + '_ob']):
            o = objs[o]; k = 'sleeve' if o.startswith(('sleeve', 'kosode')) else 'hair' if o.startswith('hair') else 'skirt' if o.startswith(('hakama', 'skirt', 'obi', 'bow')) else 'skin' if o.startswith(('face', 'hand', 'body', 'ear')) else ''
            if k and 0 <= y < im.shape[0] and 0 <= x < im.shape[1]: pal.setdefault(k, []).append(im[y, x])
    cv2.setRNGSeed(1)
    for k, q in pal.items():
        q = np.array(q, np.float32); n = min(3, max(1, len(q) // 40)); _, l, c = cv2.kmeans(q, n, None, (3, 30, .5), 3, cv2.KMEANS_PP_CENTERS)
        for j in range(n):
            if (l == j).mean() > .08: cen.append(c[j]); which.append(KIND.index(k))
    cen, which = np.array(cen), np.array(which)
    def kinds(im): x = lab(cv2.medianBlur(im, 3)); return which[((x[:, :, None] - cen) ** 2).sum(-1).argmin(-1)].astype(np.uint8)

# ------------------------------------------------------------ the moments worth looking at
def smooth(x, sg=1.2): w = int(4 * sg) + 1; g = np.exp(-.5 * (np.arange(-w, w + 1) / sg) ** 2); g /= g.sum(); return np.stack([np.convolve(np.pad(c, w, mode='edge'), g, 'valid') for c in x.T], 1) if x.ndim == 2 else smooth(x[:, None], sg)[:, 0]
def beats(X):
    """X: where the hand is, frame by frame. -> rests [(a, b)], fastest moments, landings, and the picked frames."""
    n = len(X); v = np.r_[0, np.linalg.norm(np.diff(smooth(X), axis=0), axis=1)]; top = max(v.max(), 1e-6); on = v < max(.14 * top, .0012); e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); R = [(a, b - 1) for a, b in zip(e[::2], e[1::2]) if b - a >= 6]
    if top < .004: return R, [], [], [n // 4, n // 2, 3 * n // 4]
    Fa = [f for f in range(2, n - 2) if v[f] > .4 * top and v[f] == v[max(0, f - 5):f + 6].max()]; La = [a for a, _ in R if a > 3]; pick = []
    mid = [r for r in R if r[0] > 3 and r[1] < n - 4]
    for a, b in mid: pick += [(a + b) // 2] if b - a < 40 else [a + (b - a) // 4, b - (b - a) // 4]
    for f in sorted(Fa, key=lambda f: -v[f]) + [f + 4 for f in Fa] + La:
        if len(pick) < 7 and all(abs(f - p) >= (5 if n > 60 else 3) for p in pick) and 0 <= f < n: pick.append(f)
    far = np.linalg.norm(X - X[0], axis=1); far = np.flatnonzero(far > .5 * far.max()); a, b = far[0], far[-1]
    while len(pick) < 8:                                                 # and the widest gaps while the hand is away: a wave that never rests has its turns there
        q = sorted({a, b, *(p for p in pick if a < p < b)}); g = max(zip(q, q[1:]), key=lambda z: z[1] - z[0], default=(0, 0))
        if g[1] - g[0] < 10: break
        pick.append((g[0] + g[1]) // 2)
    return R, Fa, La, [int(f) for f in sorted(pick)[:8]]

# ------------------------------------------------------------ baking
stat = lambda p: f'{os.path.getmtime(p):.0f}' if os.path.exists(p) else ''
KEY = '3' + stat(f'{WS}/out/rig.blend') + open(f'{WS}/clips.py').read() + stat(f'{WS}/motion/{film}.clip.gz')
def bake(plan, cloth):
    """One candidate as a draft, or (on top of that draft, if it is there) with one take of cloth."""
    st = 'cloth' if cloth else 'draft'
    src = BASE + block(plan, BASE.count('\ndef taken_') + 1); h = hashlib.sha1((KEY + src).encode()).hexdigest()[:10]; d = f'{OUT}/{h}'; r = dict(plan=plan, dir=d, src=src, cloth=cloth, shot=d + ('/shot' if cloth else '/shotd'), key=h); done = f'{d}/done.{st}'
    if not os.path.exists(done):
        if not os.path.exists(d + '/done.draft'): shutil.rmtree(d, True); os.makedirs(d + '/clips'); os.makedirs(d + '/out/anim')
        for x in ('mq', 'library', 'motion', 'clips.py', 'agent.env', 'out/rig.blend', 'out/rig.json', 'out/build.json', 'out/film'):
            if os.path.exists(f'{WS}/{x}') and not os.path.lexists(f'{d}/{x}'): os.symlink(f'{WS}/{x}', f'{d}/{x}')
        open(f'{d}/clips/{clip}.py', 'w').write(src); t = time.time(); p = subprocess.run(['bash', WS + '/mq.sh', 'vary1', d, clip, st], env=dict(os.environ, MQ_LEND=f'{OUT}/{hashlib.sha1((KEY + BASE).encode()).hexdigest()[:10]}.lend.npz'), capture_output=True, text=True)
        if not os.path.exists(f'{d}/out/anim/{clip}.md'): r['broken'] = '\n'.join(l for l in (p.stdout + p.stderr).splitlines() if re.search(r'Error|line \d|Traceback', l))[-400:] or 'no bake'; return r
        os.replace(f'{d}/out/anim/{clip}.md', f'{d}/{st}.md'); open(done, 'w').write(f'{time.time() - t:.0f}')
    r['secs'] = int(open(done).read() or 0); return r
VER = '6'                                                                  # of measure(): what an older one found is measured again
def shoot(r, spec):
    s = f"{r['shot']}.json"; h = json.dumps(spec, sort_keys=True, default=int); old = r['shot'] + '/.spec'
    p = r['shot'] + '.m.json'; there = not FILM or not spec.get('body') or os.path.exists(p) and json.load(open(p))['k'] == h + VER or os.path.exists(old) and any(f.startswith('body_') for f in os.listdir(r['shot']))
    if os.path.exists(old) and open(old).read() == h and there: return
    json.dump(spec | dict(clip=clip, out=r['shot']), open(s, 'w'), default=int); p = subprocess.run(['bash', WS + '/mq.sh', 'varyshot', next(p for e in (['.blend'] if r['cloth'] else ['.draft.blend', '.blend']) for p in [f"{r['dir']}/out/anim/{clip}{e}"] if os.path.exists(p)), s], capture_output=True, text=True)
    if 'SHOT' not in p.stdout: r['broken'] = (p.stdout + p.stderr)[-400:]
    else: open(old, 'w').write(h)

# ------------------------------------------------------------ measuring
LIM = dict(twist=95, up=62, side=32); Q = 1.; SEE = 96; WIDE = .28; BACK = .035
def faults(r):
    out = []
    for l in open(f"{r['dir']}/{'cloth' if r['cloth'] else 'draft'}.md"):
        m = re.match(r'- FAIL (\w+): \w+: (.*)', l)
        if m: n = re.search(r'\((\d+) frames\)', m[2]) or re.search(r'frames (\d+)-(\d+)', m[2]); n = 1 if not n else int(n[1]) if len(n.groups()) == 1 else int(n[2]) - int(n[1]) + 1; sd = 'L' if re.search(r'\.L\b|left', m[2]) else 'R' if re.search(r'\.R\b|right', m[2]) else ''; out.append((m[1], sd, n, m[2]))
    return out
def measure(r, s):
    Fc = json.load(open(f"{r['shot']}/facts_{s}.json"))['frames']; draft = not r['cloth']; n = len(Fc); X = {k: np.array([q[k] for q in Fc], float) for k in ('up', 'side', 'twist', 'elbow', 'm', 'p', 'hand', 'wrist', 'el', 'sh', 'curl')}; M = {}; why = []; bad = 0.
    ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1))); turn = np.maximum(ang(X['m'][1:], X['m'][:-1]), ang(X['p'][1:], X['p'][:-1])); M['turn'] = float(turn.max()); snap = float(np.abs(np.diff(X['curl'], axis=0)).max())
    for k, lim, w in (('twist', LIM['twist'], 'wrist twisted'), ('up', LIM['up'], 'wrist bent'), ('side', LIM['side'], 'wrist bent sideways')):
        o = np.abs(X[k]) - lim; M[k] = float(np.abs(X[k]).max())
        if o.max() > 0: f = np.flatnonzero(o > 0); why.append(f'{w} {M[k]:.0f} deg at {f[0]}-{f[-1]}'); bad += 3 + .4 * o.max() + .05 * len(f)
    if turn.max() > 20: why.append(f'hand turns {turn.max():.0f} deg in a frame at {int(turn.argmax())}'); bad += .5 * (turn.max() - 20)
    if snap > 30: why.append(f'a finger snaps {snap:.0f} deg'); bad += .2 * (snap - 30)
    if FILM:
        off, mis, bare, own, way = [], [], [], [], []; SL = DWELL[s]
        for v in views:
            c = lambda p: see(v, p)
            for f in MF:
                if f >= n: continue
                wf, ef = film_arm(v, s, f); wc, ec = c(X['wrist'][f]), c(X['el'][f]); px = v['px']
                if not (0 < wf[0] < v['size'][0] and 0 < wf[1] < v['size'][1]): continue
                k = f"hand_{v['name']}_{SIDE[s]}"
                if k in Z.files and Z[k][tm(f)][2] > .4: off.append((np.linalg.norm(c(X['hand'][f]) - Z[k][tm(f)][:2]) / px * 1000, SL[f]))
                a = KF[v['name'], f]; b = KC(r, v['name'], f); u = lambda w, e: w + (e - w) / max(np.linalg.norm(e - w), 1e-6) * BACK * px
                def win(K, at, q, wide=WIDE): z = SEE / (wide * px * q); return cv2.warpAffine(K, np.float32([[z, 0, SEE / 2 - at[0] * q * z], [0, z, SEE / 2 - at[1] * q * z]]), (SEE, SEE), flags=cv2.INTER_NEAREST, borderValue=4)
                wa = win(a, u(wf, ef), 1.); mis.append((min(differ(wa, win(b, u(wc, ec) + np.array([dx, dy]) * WIDE * px / SEE, Q)) for dx in range(-6, 7, 3) for dy in range(-6, 7, 3)), f, v['name'], SL[f]))      # laid over each other as well as a small shift can: where the hand is counts by itself
                on = lambda w, e: w + (w - e) / max(np.linalg.norm(w - e), 1e-6) * .03 * px; ha = Z[k][tm(f)][:2] if k in Z.files and Z[k][tm(f)][2] > .4 else on(wf, ef); wa = win(a, ha, 1., .13)
                if (wa[24:72, 24:72] == 1).mean() > .2: own.append((min(differ(wa, win(b, c(X['hand'][f]) + np.array([dx, dy]) * .13 * px / SEE, Q, .13), (1,)) for dx in range(-9, 10, 3) for dy in range(-9, 10, 3)), SL[f]))      # the hand alone, close to
                def lead(K, w, e, q):
                    """From the wrist to the middle of the hand's skin beyond it, thousandths of her height: where the hand points, and how foreshortened it is."""
                    w, e = w * q, e * q; r = int(.07 * px * q); x0, y0 = (max(0, int(v_ - r)) for v_ in w); y, x = np.nonzero(K[y0:y0 + 2 * r, x0:x0 + 2 * r] == 1); d = np.stack([x + x0, y + y0], 1) - w; m = (np.hypot(*d.T) < .06 * px * q) & (d @ ((w - e) / max(np.linalg.norm(w - e), 1e-6)) > .004 * px * q); return d[m].mean(0) / px / q * 1000 if m.sum() > 60 else None
                la, lb = lead(a, wf, ef, 1.), lead(b, wc, ec, Q)
                if la is not None and lb is not None: way.append((float(np.linalg.norm(la - lb)), SL[f]))
                def strip(K, w, e, q):
                    """How much of the forearm is bare, from the wrist up: thousandths of her height until cloth begins."""
                    l = np.linalg.norm(e - w)
                    if l < .05 * px: return np.nan
                    x = (w + np.outer(np.arange(0, .12, .002) * px, (e - w) / l)) * q; x = x[np.arange(0, .12, .002) * px < l]; x = np.round(x).astype(int); ok = (x >= 0).all(1) & (x[:, 0] < K.shape[1]) & (x[:, 1] < K.shape[0]); z = K[x[ok, 1], x[ok, 0]]
                    if len(z) < 5 or not (z[:6] == 1).any() and not (z[:3] == 0).any(): return np.nan
                    h = [i for i in range(len(z) - 1) if z[i] == 0 and z[i + 1] == 0]; return h[0] * 2. if h else np.nan
                ba, bb_ = strip(a, wf, ef, 1.), strip(b, wc, ec, Q)
                if np.isfinite(ba) and np.isfinite(bb_): bare.append((bb_ - ba, SL[f]))
        av = lambda q: float(np.average([x[0] for x in q], weights=[x[-1] for x in q])) if len(q) > 2 else np.nan; M['off'] = av(off); M['far'] = float(np.percentile([x for x, _ in off], 90)) if off else np.nan; M['shape'] = 100 * av(mis); w = max(mis, default=None); M['worst'] = [w[1], w[2], round(100 * w[0])] if w else None
        M['hand'] = 100 * av(own); M['way'] = av(way); M['bare'] = av(bare); M['cuff'] = av([(abs(x), k_) for x, k_ in bare])
        M['look'] = (0 if draft and WIDE_ else 1.5) * float(np.nan_to_num(M['shape'])) + .7 * float(np.nan_to_num(M['hand'])) + .7 * float(np.nan_to_num(M['way'])); bad += M['look'] + .25 * np.nan_to_num(M['off']) + .1 * np.nan_to_num(M['far']) + (0 if draft else .3 * np.nan_to_num(M['cuff']))
        if M['way'] > 12: why.append(f"hand points {M['way']:.0f} beside the film's way")
        if M['off'] > 25: why.append(f"hand {M['off']:.0f} off the film's place")
        if not draft and M['bare'] > 8: why.append(f"{M['bare']:.0f} more bare forearm than the film")
        if not draft and M['bare'] < -8: why.append(f"sleeve {-M['bare']:.0f} further over the wrist than the film")
    for k, sd, m_, t in r['faults']:
        if sd in ('', s): bad += (4 + .3 * min(m_, 25)) * (1. if sd else .5); why.append(f'{k} {m_} frames' + ('' if sd else ' (either side)'))
    M['score'] = float(bad); M['why'] = why; return M
if FILM: yy, xx = np.mgrid[:SEE, :SEE]; SOFT = np.clip(1.25 - np.hypot(xx - SEE / 2 + .5, yy - SEE / 2 + .5) / (SEE / 2), 0, 1); GROW = np.ones((7, 7), np.uint8); KF = {}
CC = {}
def differ(a, b, what=(0, 1)):
    """How much of arm, sleeve and hand shows something else in the two windows, further than three points (8 thousandths) from where it would be right: a drawn line and a hem a hair further out are no difference."""
    m = np.zeros(a.shape, bool)
    for p, q in ((a, b), (b, a)):
        for c in np.unique(p): m |= (p == c) & ~cv2.dilate((q == c).astype(np.uint8), GROW).astype(bool)
    w = (np.isin(a, what) | np.isin(b, what)) * SOFT; return float((w * m).sum() / max(w.sum(), 1e-6))
def KC(r, v, f):
    k = (r['shot'], v, f)
    if k not in CC: CC[k] = kinds(cv2.imread(f"{r['shot']}/body_{v}_{f:04d}.png"))
    return CC[k]

def judged(r):
    """measure, once: the pictures it needs are large and go when it is done."""
    p = r['shot'] + '.m.json'; k = open(r['shot'] + '/.spec').read() + VER
    if os.path.exists(p) and (o := json.load(open(p)))['k'] == k: return o['m']
    m = {s: measure(r, s) for s in 'LR'}; json.dump(dict(k=k, m=m), open(p, 'w'), default=float)
    for f in os.listdir(r['shot']):
        if f.startswith('body_'): os.remove(f"{r['shot']}/{f}")
    return m
def work(plans, cloth):
    """Bake, shoot and measure these; side by side as far as MQ_JOBS and the machine's slots allow."""
    def one(p):
        r = bake(p, cloth)
        if 'broken' not in r: shoot(r, SPEC)
        return r
    with ThreadPoolExecutor(int(os.environ.get('MQ_JOBS') or 3)) as ex:
      R = []
      for q in as_completed([ex.submit(one, p) for p in plans]):          # each is said as soon as it is there
        r = q.result(); R.append(r); nm = ' | '.join(f'{s} {word(r["plan"].get(s, []))}' for s in 'LR') + ''.join(f' +{x}' for x in r['plan'].get('all', []))
        if 'broken' in r: print(f'  {nm}: does not bake: {r["broken"]}'); continue
        r['faults'] = faults(r); r['m'] = judged(r); ROWS.append(r); CC.clear(); print(f"  {(time.time() - T0) / 60:4.0f} min  {nm}: " + ', '.join(f"{s} {r['m'][s]['score']:.1f}" for s in 'LR') + f" ({r['secs']} s)", flush=True)
    return R

# ------------------------------------------------------------ the usual faults, as candidates
def touch(r0, s):
    """Where the hand rests, the film's read-back says it touches her, and it does not quite: how far to move it (eye.py), as keys."""
    p = f'{WS}/motion/{film}.clip.gz'
    if not os.path.exists(p): return None
    import gzip; W = np.array(json.load(gzip.open(p, 'rt'))['tracks'].get('touch' + s) or [], float); K = []
    for a, b in beats(HP[s])[0]:
        f = (a + b) // 2; g = round(when(f)) if FILM else f
        if g >= len(W) or np.nanmax(W[g][[4, 9]]) < .5: continue
        o = subprocess.run(['bash', WS + '/mq.sh', 'eyeat', r0['dir'], clip, str(f), 'hand' + s], capture_output=True, text=True).stdout; m = re.search(r'x=(-?[\d.]+), y=(-?[\d.]+), z=(-?[\d.]+)', o)
        if m and .004 < math.hypot(*map(float, m.groups())) < .025: d = dict(zip('xyz', map(float, m.groups()))); K += [(int(a), d), (int(b), d)]
    return K or None
def propose(r0):
    """Reads the clip as it is against its film; what is usually wrong becomes a function with the numbers in it."""
    L = ['"""Candidates for ' + clip + ', written by ./mq.sh vary from what the clip as it is shows against the film. Change them, throw them out, add your own: any function here is tried."""']; O = {}; say = []
    Fc = {s: json.load(open(f"{r0['shot']}/facts_{s}.json")) for s in 'LR'}; rj = json.load(open(f'{WS}/out/rig.json')); cf = rj.get('cloth') or {}; wide = bool(rj.get('sheets'))
    def add(name, why, s, body): O.setdefault(name, dict(why=why, body=body, at={}))['at'][s] = None
    val = {}
    for s in 'LR':
        q = Fc[s]['frames']; X = np.array([z['wrist'] for z in q]); n = len(X); d = np.linalg.norm(X - X[0], axis=1); g = 1 if s == 'L' else -1
        if d.max() < .04: say.append(f'{SIDE[s]} hand: hardly moves; only its rest is judged'); lift = None
        else: hi = np.flatnonzero(d > .85 * d.max()); up = np.flatnonzero(d > .5 * d.max()); lift = (int(up[0]), int(hi[0]), int(hi[-1]), int(up[-1]))
        def arm(S, E, W): u, l = np.asarray(E) - S, np.asarray(W) - E; u = u / np.linalg.norm(u); l = l / np.linalg.norm(l); return np.array([math.degrees(math.atan2(g * u[0], -u[2])), math.degrees(math.asin(np.clip(-u[1], -1, 1))), math.degrees(math.acos(np.clip(u @ l, -1, 1)))])
        if lift:
            a, b, c, e = lift; c2 = int(max(b + 6, c - 10)); at = sorted({b, (b + c) // 2, c}); val['T' + s] = lift
            if FILM:
                K = []
                for f in at:
                    t = tm(f); x = arm(B(s, 'UpperArm', t), B(s, 'LowerArm', t), B(s, 'Hand', t)) - arm(q[f]['sh'], q[f]['el'], q[f]['wrist']); x[0] = (x[0] + 180) % 360 - 180; K.append((f, dict(zip(('out', 'fwd', 'elbow'), (int(round(z)) for z in np.clip(x, -30, 30))))))
                if max(abs(z) for _, k in K for z in k.values()) >= 5: O.setdefault('path', dict(why='the arm where the film has it: upper arm and elbow, moment by moment', at={}))['at'][s] = K
            O.setdefault('soft', dict(why='the elbow still soft while the hand comes up, straight only at the top', at={}))['at'][s] = [(a, dict(elbow=9)), (b, dict(elbow=9)), (min(b + 10, c), dict(elbow=0))]
            O.setdefault('straight', dict(why='the elbow opens at the top, the arm a little further out', at={}))['at'][s] = [(b + 4, dict(elbow=-12, out=3)), (c2, dict(elbow=-12, out=3))]
            for nm, k in (('crook_a', 22), ('crook_b', -22)): O.setdefault(nm, dict(why='the elbow swung round, the hand where it is: the hanging corner of the sleeve and the twist of the wrist go with it', at={}))['at'][s] = [(b, k // 2), (min(b + 12, c2), k), (c2, k)]      # gone again before the arm drops: a turn that ends in a fast move is a jerk
            if FILM:                                                     # how a hand is turned the solved skeleton does not know (which way the palm looks is for the eye); but knuckles that point into the camera while the film draws the hand lengthwise are easily seen
                K2 = []; off_ = 0
                for f in range(b, e + 1, 4):
                    m1 = np.array(q[f]['m'])
                    v = views[0]; w_, e_ = film_arm(v, s, f); k = kinds(panel(v, f)); y, x = np.nonzero(k == 1); near = np.hypot(x - w_[0], y - w_[1]) < .06 * v['px']; fo = (w_ - e_) / max(np.linalg.norm(w_ - e_), 1e-6); near &= ((np.stack([x, y], 1) - w_) @ fo) > .004 * v['px']
                    off_ += abs(m1[1]) > .55 and q[f]['wrist'][2] > q[f]['sh'][2] - .05
                    if near.sum() > 60 and DWELL[s][f] > .3 * DWELL[s].max(): z = np.array([x[near].mean(), y[near].mean()]) - w_; cam = CAM[v['name']]; di = cam[:3] * z[0] - cam[3:6] * z[1]; di = di / np.linalg.norm(di); K2.append((f, tuple(round(float(h), 2) for h in (di[0], -.12, di[2]))))
                if len(K2) > 3 and off_ > .3 * len(K2): O.setdefault('knuckles', dict(why='the knuckles out of the camera, along the hand as the film draws it', at={}))['at'][s] = K2
        t_ = touch(r0, s)                                                # a hand that rests lies ON something
        if t_: O.setdefault('touch', dict(why='the hand down onto what it rests on: the film has it touching there', at={}))['at'][s] = t_
        tw = np.array([z['twist'] for z in q]); j = np.flatnonzero(np.abs(tw) > 60)
        if len(j) > 3: k = int(round(-.5 * float(np.median(tw[j])) * g)); O.setdefault('share', dict(why='the elbow takes half of what the wrist twists', at={}))['at'][s] = [(int(j[0]), k), (int(j[-1]), k)]
        M = r0['m'][s]; say.append(f"{SIDE[s]} hand: " + ('; '.join(M['why']) or 'no fault found') + (f" (place {M['off']:.0f} off, outline {M['shape']:.0f}% and hand {M['hand']:.0f}% other than the film's" + (f", {M['bare']:+.0f} forearm bare" if r0['cloth'] else '') + ')' if FILM else ''))
        up_ = np.array([np.subtract(z['el'], z['sh']) / np.linalg.norm(np.subtract(z['el'], z['sh'])) for z in q])[:, 2].max()
        if wide and up_ > .05: O.setdefault('cuff', dict(why='the sleeve held closer to the wrist of a raised arm; hardly longer, or it stretches (it does nothing while the upper arm hangs)', at={}))['at'][s] = dict(reach=round(cf.get('reach', .18) + .01, 2), bare=round(min(.08, cf.get('bare', .35) * .3), 2))
    call = dict(path='offset', soft='offset', straight='offset', crook_a='crook', crook_b='crook', share='crook', touch='offset', knuckles='aim')
    for n in ('path', 'soft', 'straight', 'crook_a', 'crook_b', 'knuckles', 'touch', 'share', 'cuff'):
        if n not in O: continue
        o = O[n]; on = f", only='{next(iter(o['at']))}'" if len(o['at']) == 1 else ''; tab = 'dict(' + ',\n             '.join(f'{s}={v!r}' for s, v in o['at'].items()) + ')'; f = call.get(n)
        if n == 'cuff': L.append(f'def {n}(c, s{on}):\n    """{o["why"]}"""\n    moves.sleeve(c, s, **{tab}[s])')
        elif f == 'offset': L.append(f'def {n}(c, s, k=1.{on}):\n    """{o["why"]}"""\n    K = {tab}[s]\n    moves.offset(c, s, [(f, {{x: v * k for x, v in d.items()}}) for f, d in K])')
        elif f == 'aim': L.append(f'def {n}(c, s{on}):\n    """{o["why"]}"""\n    moves.aim(c, s, {tab}[s], ease=9)')
        else: L.append(f'def {n}(c, s, k=1.{on}):\n    """{o["why"]}"""\n    K = {tab}[s]\n    moves.{f}(c, s, [(f, v * k) for f, v in K])')
    os.makedirs(os.path.dirname(FILE), exist_ok=True); open(FILE, 'w').write('\n\n\n'.join(L) + '\n'); print('What the clip as it is shows:\n  - ' + '\n  - '.join(say) + f'\nwritten: {os.path.relpath(FILE, WS)}: ' + ', '.join(n for n in O))

# ------------------------------------------------------------ the sheet
def sheet(rank):
    ft = ImageFont.load_default(17); fs = ImageFont.load_default(13); lab_ = 170; sz = CELL; W_ = lab_ + sz * max(len(BEAT[s]) for s in SHOW); rows = []
    v = next(v for v in J['views'] if v['name'] == view) if FILM else VIEW0
    for s in SHOW:
        if FILM:
            ims = []
            for f in BEAT[s]:
                w, e = film_arm(v, s, f); c = w + (e - w) / max(np.linalg.norm(e - w), 1e-6) * BACK * v['px']; k = sz / (WIDE * v['px']); ims.append(Image.fromarray(cv2.warpAffine(panel(v, f), np.float32([[k, 0, sz / 2 - c[0] * k], [0, k, sz / 2 - c[1] * k]]), (sz, sz), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(48, 42, 36))[..., ::-1]))
            rows.append((s, f'{SIDE[s]}: FILM', '', ims, '#ffd0d8'))
        for i, r in enumerate(rank[s]): rows.append((s, ('' if i else '') + word(r['plan'].get(s, [])), f"{r['m'][s]['score']:.1f}", [Image.open(f"{r['shot']}/cell_{s}_{v['name']}_{f:04d}.png").convert('RGB') for f in BEAT[s]], 'white'))
    H_ = sum(sz + (22 if i + 1 == len(rows) or rows[i + 1][0] != r[0] else 0) for i, r in enumerate(rows)); I = Image.new('RGB', (W_, H_), '#2a2f36'); d = ImageDraw.Draw(I); y = 0
    for i, (s, a, b, ims, col) in enumerate(rows):
        d.multiline_text((6, y + sz // 2 - 30), '\n'.join(textwrap.wrap(a.replace('+', ' + '), 18)), fill=col, font=ft); d.text((6, y + 6), b, fill='#9fd0a0', font=ft)
        for j, im in enumerate(ims): I.paste(im, (lab_ + j * sz, y))
        d.line([(0, y), (W_, y)], fill='#2a2f36', width=2); y += sz
        if i + 1 == len(rows) or rows[i + 1][0] != s:
            for j, f in enumerate(BEAT[s]): d.text((lab_ + j * sz + sz / 2, y + 2), f'{f}', fill='white', font=fs, anchor='ma')
            y += 22
    p = f'{WS}/out/look_vary_{clip}.jpg'; I.save(p, quality=90); return p

# ------------------------------------------------------------ the run
FN, other_ = read(FILE) if os.path.exists(FILE) else ({}, []); T0 = time.time(); ROWS = []; SHOW = opt.get('side', 'LR'); TAB = f'{OUT}/table.json'
if 'take' in opt:
    plan = {}
    if opt['take'] in (['best'], []):
        if not os.path.exists(TAB): sys.exit(f'nothing measured yet: ./mq.sh vary {clip}')
        t = json.load(open(TAB)); plan = {s: [tuple(x) for x in t['best'][s]] for s in 'LR'}
    else:
        for w in opt['take']: s, _, x = w.partition('='); plan.update({s: plan_of(x)} if s in ('L', 'R') else {'all': plan.get('all', []) + [s]})
    b = block(plan, BASE.count('\ndef taken_') + 1)
    if not b: print('the clip as it is was best: nothing to take'); sys.exit()
    open(SRC, 'a').write(b); lend = f'{OUT}/{hashlib.sha1((KEY + BASE).encode()).hexdigest()[:10]}.lend.npz'
    if os.path.exists(lend): said = hashlib.sha1(b''.join(open(f'{WS}/{x}', 'rb').read() for x in ('clips.py', f'clips/{clip}.py', 'out/rig.json'))).hexdigest(); json.dump(dict(said=said, lend=lend, dir=f'{OUT}/{hashlib.sha1((KEY + BASE + b).encode()).hexdigest()[:10]}'), open(f'{OUT}/taken.json', 'w'))      # so that ./mq.sh anim lays the cloth as the sheet showed it (takes.py --lent)
    print(f'clips/{clip}.py now ends with ' + '; '.join(f'{s} {word(plan[s])}' for s in 'LR' if plan.get(s)) + f'. Next: ./mq.sh anim {clip}'); sys.exit()
view = opt.get('view', 'front'); CELL = 230; VIEW0 = dict(name='front', az=20, el=5, size=[480, 896], center=[0, 0, .5], px=734.)
if FILM and view not in [v['name'] for v in J['views']]: view = views[0]['name']
for w in only if FN else []: plan_of(w)                                  # a wrong name is said before anything is baked
print(f"{clip}: {'film ' + film if FILM else 'no film read (./mq.sh film): only faults are measured'}; {'drafts' if draft else 'no wide sleeves' if DRY else 'drafts first, the best with cloth'}", flush=True)
r0 = bake({}, DRY)
if 'broken' in r0: sys.exit(f"the clip as it is does not bake: {r0['broken']}")
if FILM:
    WHEN[:] = json.load(open(f"{r0['dir']}/out/anim/{clip}.json"))[clip].get('when') or []; N = len(WHEN) - 1 if WHEN else N
    HP = {s: np.array([B(s, 'Hand', tm(f)) for f in range(N + 1)]) for s in 'LR'}
else: shoot(r0, dict(facts=True)); HP = {s: np.array([q['wrist'] for q in json.load(open(f"{r0['shot']}/facts_{s}.json"))['frames']]) for s in 'LR'}
BEAT = {s: beats(HP[s])[3] for s in 'LR'}
for w in opt.get('at', []):
    s, _, x = w.partition(':'); f = [int(q) for q in (x or s).split(',')]; BEAT.update({s: f} if x else {k: f for k in 'LR'})
DWELL = {}                                                          # what is looked at longest counts most: a hand on its way is a blur in the film too, a hand folded away at the start and the end is not what the clip is about
for s in 'LR': v_ = np.r_[0, np.linalg.norm(np.diff(smooth(HP[s]), axis=0), axis=1)]; d_ = np.linalg.norm(HP[s] - HP[s][0], axis=1); DWELL[s] = 1 / (1 + 4 * v_ / max(v_.max(), 1e-6)) * (.25 + .75 * np.minimum(1, d_ / max(.4 * d_.max(), 1e-6)) if d_.max() > .04 else 1.)
DWELL = {s: w ** 1.5 for s, w in DWELL.items()}
MF = sorted(set(range(2, len(HP['L']), 5)) | set(BEAT['L']) | set(BEAT['R'])) if FILM else []; vs = [v for v in J['views'] if v['name'] == view][0] if FILM else VIEW0
SPEC = dict(facts=True, body=dict(frames=MF, k=Q, views=views) if FILM else None, cells=[dict(side=s, view=vs, frames=BEAT[s], size=CELL, wide=WIDE, back=BACK) for s in 'LR'])
if FILM: KF.update({(v['name'], f): kinds(panel(v, f)) for v in views for f in MF})
work([{}], DRY); r0 = ROWS[0] if ROWS else sys.exit('the clip as it is could not be drawn')
if not FN: propose(r0); FN, other_ = read(FILE)
asked = [plan_of(w) for w in only] or [[(n, 1.)] for n in FN]; sided = [p for p in asked if all(FN[n]['side'] for n, _ in p)]; blind = lambda p: not draft and not DRY and all(set(re.findall(r'moves\.(\w+)', FN[n]['src'])) == {'sleeve'} for n, _ in p)      # it changes nothing but the cloth: a draft of it says nothing
whole = [n for p in asked for n, _ in p if not FN[n]['side']]
lists = {s: [p for p in sided if all(s in FN[n]['only'] for n, _ in p) and s in SHOW] for s in 'LR'}; late = {s: [p for p in lists[s] if blind(p)] for s in 'LR'}; lists = {s: [p for p in lists[s] if not blind(p)] for s in 'LR'}
def pair(L, R): return [{k: v for k, v in (('L', a), ('R', b)) if v} for a, b in [(L[i] if i < len(L) else None, R[i] if i < len(R) else None) for i in range(max(len(L), len(R)))]]
if int(opt.get('rounds', 2)) < 1: lists = dict(L=[], R=[]); late = dict(L=[], R=[]); whole = []
if lists['L'] or lists['R']: print(f"round 1: {len(sided)} candidates a side, beats L {BEAT['L']} R {BEAT['R']}", flush=True)
if lists['L'] or lists['R'] or whole: work(pair(lists['L'], lists['R']) + [{'all': [n]} for n in whole], DRY)
def ranked(s, cloth=None):
    cloth = DRY if cloth is None else cloth
    seen = {}
    for r in ROWS:
        if r['plan'].get('all') or r.get('final') or r['cloth'] != cloth: continue
        k = word(r['plan'].get(s, []))
        if k not in seen or r['m'][s]['score'] < seen[k]['m'][s]['score']: seen[k] = r
    return sorted(seen.values(), key=lambda r: r['m'][s]['score'])
for rd in range(2, int(opt.get('rounds', 2)) + 1):
    nxt = {}                                                             # cloth is chance: what is level with the clip as it is may still help another
    for s in 'LR':
        R = ranked(s); base = r0['m'][s]['score']; good = [r['plan'][s] for r in R if r['plan'].get(s) and r['m'][s]['score'] < base + 4][:3]; have = {word(r['plan'].get(s, [])) for r in ROWS}; g = []
        def put(p):
            p = [(n, round(k, 2)) for n, k in p]
            if word(p) not in have and len({n for n, _ in p}) == len(p): have.add(word(p)); g.append(p)
        scale = lambda p, k: [(n, q * k if FN[n]['k'] else q) for n, q in p]
        if s in SHOW:
            for a, b in ((0, 1), (0, 2), (1, 2)):
                if len(good) > b and not {n.split('_')[0] for n, _ in good[a]} & {n.split('_')[0] for n, _ in good[b]}: put(good[a] + good[b])
            for p in good[:1]: put(scale(p, 1.6)); put(scale(p, .5))
            if len(good) > 1: put(scale(good[1], 1.6))
        nxt[s] = g[:4]
    if not any(nxt.values()): break
    print(f'round {rd}: ' + '; '.join(f"{s} {', '.join(map(word, nxt[s])) or 'nothing better to build on'}" for s in 'LR'), flush=True); work(pair(nxt['L'], nxt['R']), DRY)
if not draft and not DRY:                                                # with cloth: only the best of the drafts, and what no draft can show
    top = {s: [r['plan'][s] for r in ranked(s) if r['plan'].get(s)][:KEEP] for s in 'LR'}; lay = {s: top[s] + [(top[s] or [[]])[0] + p for p in late[s] if all(n not in [x for x, _ in (top[s] or [[]])[0]] for n, _ in p)][:2] for s in 'LR'}; at0 = sum(r0['m'][s]['score'] for s in 'LR')
    todo = [r['plan'] for r in ROWS] if opt.get('cloth') else [{}] + pair(lay['L'], lay['R']) + [r['plan'] for r in ROWS if r['plan'].get('all') and sum(r['m'][s]['score'] for s in 'LR') < at0]
    print(f"with cloth: {len(todo)} of {len(ROWS)}: " + '; '.join(f"{s} {', '.join(map(word, lay[s])) or 'as it is'}" for s in 'LR'), flush=True); work(todo, True); r0 = next((r for r in ROWS if r['cloth'] and not r['plan']), r0)
rank = {s: ranked(s, not draft) for s in 'LR'}; best = {s: rank[s][0]['plan'].get(s, []) for s in 'LR'}; both = next((r for r in ROWS if r['cloth'] != draft and all(r['plan'].get(s, []) == best[s] for s in 'LR') and not r['plan'].get('all')), None)
if not both:
    print(f"the two best together: L {word(best['L'])}, R {word(best['R'])}", flush=True); n = len(ROWS); work([{s: best[s] for s in 'LR' if best[s]}], not draft); both = ROWS[-1] if len(ROWS) > n else None
    if both: both['final'] = True
total = lambda s: (both or rank[s][0])['m'][s]['score']
json.dump(dict(best=best, score=dict(draft=draft, now={s: r0['m'][s]['score'] for s in 'LR'}, best={s: total(s) for s in 'LR'}), rows=[dict(plan=r['plan'], cloth=r['cloth'], secs=r['secs'], dir=r['dir'], m=r['m'], faults=[f[:3] for f in r['faults']]) for r in ROWS]), open(TAB, 'w'), indent=1, default=float)
for s in SHOW:
    print(f"\n{SIDE[s]} (lower is better; place and bare in thousandths of her height, outline of arm and sleeve, and of the hand alone, in % other than the film's; points: its middle, seen from the wrist)\n  score  place outline  hand points  bare twist  candidate")
    for r in rank[s][:12]: m = r['m'][s]; z = lambda k, f: format(m[k], f) if FILM and np.isfinite(m.get(k, np.nan)) else '-'; print(f"  {m['score']:5.1f}  {z('off', '4.0f'):>5} {z('shape', '5.0f'):>7} {z('hand', '4.0f'):>5} {z('way', '4.0f'):>6} {z('bare', '+4.0f'):>5} {m['twist']:5.0f}  {word(r['plan'].get(s, []))}" + (': ' + '; '.join(m['why']) if m['why'] else ''))
    if not draft and not DRY: L = [r for r in ranked(s) if word(r['plan'].get(s, [])) not in {word(q['plan'].get(s, [])) for q in rank[s]}]; L and print('  only drafts: ' + ', '.join(f"{word(r['plan'].get(s, []))} {r['m'][s]['score']:.0f}" for r in L) + f" (the first of the above was {next((r['m'][s]['score'] for r in ranked(s) if r['plan'].get(s, []) == best[s]), 0):.0f} as a draft)")
for r in ROWS:
    if r['plan'].get('all') and r['cloth'] != draft: print(f"both sides, {r['plan']['all'][0]}: L {r['m']['L']['score']:.1f} R {r['m']['R']['score']:.1f} (as it is {r0['m']['L']['score']:.1f}, {r0['m']['R']['score']:.1f})")
if both: print('\ntogether: ' + ', '.join(f"{s} {both['m'][s]['score']:.1f}" for s in 'LR') + ('; fails: ' + '; '.join(f'{k} {t}' for k, _, _, t in both['faults']) if both['faults'] else '' if draft else '; no fault of the checks') + f". As it was: L {r0['m']['L']['score']:.1f}, R {r0['m']['R']['score']:.1f}")
pick = {}
for s in SHOW:
    q = ([both] if both else []) + [r for r in rank[s] if r is not both and word(r['plan'].get(s, [])) != word(best[s])][:4]; q = q if r0 in q else q + [r0]; pick[s] = q
    if FILM and rank[s]: l = min(rank[s], key=lambda r: r['m'][s]['look']); pick[s] = q if l in q or word(l['plan'].get(s, [])) in [word(r['plan'].get(s, [])) for r in q] else q[:-1] + [l, r0]      # and the one that looks most like the film, whatever else is wrong with it: that can often be mended
p = sheet(pick)
print(f"\n{p}   film on top, then the pair that won, the next best, the clip as it is: LOOK at it before you take anything, the numbers do not see everything\n{len(ROWS)} bakes, {(time.time() - T0) / 60:.0f} min. Take it: ./mq.sh vary {clip} --take best   (or --take L=NAME R=NAME+NAME*1.5)")
