# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "scipy", "opencv-python-headless"]
# ///
"""One head from every angle, before any modelling: ./maquette refs turn, refs onehead --turn; for a task without it ./mq.sh film-head.   headfilm.py WORKSPACE [FILM]
 Heads drawn one by one never agree on how deep a cheek lies; a film that begins with the front drawing and in which the head only turns is one head by nature.
The front drawing is laid on a face of the kit's average depth, and the kit's own reader of turned heads (kit/mq/headfit.py) says how much deeper or nearer a film, or a turned drawing, has eye, cheek, mouth and jaw: the same numbers ./mq.sh head gives for a finished model.
Best without hair, which hides cheek and jaw."""
import json, os, shlex, subprocess, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
K = os.path.dirname(os.path.abspath(__file__)); sys.path[1:1] = [os.path.dirname(K), K]
import cv2, numpy as np
from scipy import ndimage as nd
import headfit as hf
from mq import geom
RES = 84

def marks(words):
    """right=X,Y left=X,Y nose=X,Y mouth=X,Y chin=X,Y: her pupils, nose tip, the middle of the mouth's line, chin, in the pixels of the bald front head."""
    M = {}
    for w in words:
        k, v = w.split('='); M[k] = np.array(list(map(float, v.split('/')[0].split(','))))
    if any(k not in M for k in ('right', 'left', 'nose', 'chin')): sys.exit('right= left= nose= chin= (mouth=) are needed, X,Y in the pixels of the front head')
    return M

class Flat(hf.Head):
    """The front drawing as a relief: everything headfit asks of a model, without one. I: BGRA."""
    def __init__(s, I, M, kind='chibi', res=RES):
        s.res = res; s.part = 'face'; e = (M['right'] + M['left']) / 2; s.cx, s.ny, s.chin, s.W = 0., 0., 0., 1.; tall = M['chin'][1] - e[1]; a = I[..., 3] > 127; lab = hf.labf(I[..., :3])
        y0 = int(e[1] + .45 * (M['nose'][1] - e[1])); d = abs(M['left'][0] - M['right'][0]); q = lab[int(M['nose'][1] - .12 * tall):int(M['nose'][1] + .12 * tall), int(e[0] - .3 * d):int(e[0] + .3 * d)].reshape(-1, 3); skin = np.median(q, 0); near = (np.linalg.norm(lab - skin, axis=-1) < 11) & a; l, _ = nd.label(nd.binary_opening(nd.binary_fill_holes(near), iterations=2)); near = l == l[int(M['nose'][1] + .1 * tall), int(e[0])]      # eyes, blush and mouth filled, the ears cut off at their line
        def half(y):                                                   # skin from the middle outwards until a line, an ear or the background
            r = near[y]; c = int(e[0]); return [next((i for i in range(4, len(v)) if not v[i:i + 4].any()), len(v)) for v in (r[c:], r[c::-1])]
        rows = {h: min(half(int(e[1] + (1 - h) * tall))) for h in (.05, .12, .2, .3, .4, .5, .6, .7, 1.75, 1.9, 2.05)}; low = {h: v for h, v in rows.items() if h < .75}; wide = np.maximum.accumulate(list(low.values())); W = s.px = float(max(wide[-1] / geom.table(geom.OUTLINE[kind])(.7), .5 * d / .55)) if kind else 1.
        s.H = tall / W; F = object.__new__(geom.Face); F.W, F.chin, F.H, F.ny, F.depth, F.nose, F.nz, F.muzzle = 1., 0., s.H, 0., 1., .05, (M['chin'][1] - M['nose'][1]) / tall, .13; F.off = np.zeros(2); F.full = lambda h: 0 * h; F.rails = [geom.table([(r[0], r[1 + j]) for r in geom.CHEEK[kind]]) for j in range(6)]
        P_ = geom.PROFILE[kind]; F.prof = geom.table([(z, y) for z, y in zip(np.interp([z for z, _ in P_], [0, .5, .95, 9], [0, F.nz, .95, 9]), [y for _, y in P_])]); O = geom.table(geom.OUTLINE[kind]); F.out = geom.table([(0., .12), *[(h, w / W) for h, w in zip(low, wide)], *[(h, max(O(h), wide[-1] / W)) for h in (.85, 1., 1.2, 1.5, 1.8, 2.1)]]); s.F = F
        k = 1.6 * res / W; n = (int(2.6 * k * W), int(2.8 * k * tall)); X, Z = np.meshgrid((np.arange(n[0]) - n[0] / 2 + .5) / k / W, 2.35 * s.H - (np.arange(n[1]) + .5) / k / W); u, v = (X * W + e[0]).astype('f4'), (e[1] + (s.H - Z) * W).astype('f4'); J = cv2.GaussianBlur(I[..., :3], (0, 0), max(.01, .4 / k)) if k < 1 else I[..., :3]
        C = cv2.remap(J, u - .5, v - .5, cv2.INTER_LINEAR); al = cv2.remap(a.astype('f4'), u - .5, v - .5, cv2.INTER_LINEAR); h = Z / s.H; ok = (al > .9) & (abs(X) < F.out(h) + .004) & (h > 0)
        Y = F.y(np.clip(X, -.985 * F.out(h), .985 * F.out(h)), Z); s.P = np.stack([X, Y, Z], -1)[ok].astype(float); s.C = C[ok][:, ::-1].astype('u1'); s.L = hf.labf(s.C[None, :, ::-1])[0]; s.a, s.h = s.P[:, 0], s.P[:, 2] / s.H; s.at = np.array([0, .8, s.H]); s.own = np.ones(len(s.P), bool); s.skin = skin
        odd = np.linalg.norm(s.L - skin, axis=1) > 14; g = np.array([M['right'], M['left']]); s.pupils = {t: np.array([(p[0] - e[0]) / W, s.H + (e[1] - p[1]) / W]) for t, p in ((-1, g[0]), (1, g[1]))}
        s.eye = odd & np.any([(abs(s.a - p[0]) < .42) & (abs(s.P[:, 2] - p[1]) < .30) for p in s.pupils.values()], 0); s.fly = ~s.eye & odd & (s.h > 1.1); s.acts = s.fly | (abs(s.a) < .6) & (s.h < .66) & (s.h > .22); s.B = s.fade(s.P).astype('f4'); s.iris = {}; s.naked = 1
        for t, p in s.pupils.items():
            i = np.flatnonzero(s.eye & (np.hypot(s.a - p[0], s.P[:, 2] - p[1]) < .16)); q, c = np.unique(np.round(s.L[i] / 9), axis=0, return_counts=True); q = q[c > .06 * c.sum()] * 9; q = q[(np.linalg.norm(q - skin, axis=1) > 24) & (q[:, 0] > 22) & (np.hypot(q[:, 1], q[:, 2]) > 14)]
            if not len(q): continue
            i = np.flatnonzero(s.eye & (np.hypot(s.a - p[0], s.P[:, 2] - p[1]) < .3)); c = np.hypot(s.L[i, 1], s.L[i, 2]); u = np.hypot(q[:, 1], q[:, 2]); i = i[(s.L[i, 1:] @ q[:, 1:].T > .965 * c[:, None] * u).any(1) & (c > .5 * u.max()) & (s.L[i, 0] > 22)]      # as headfit.irises finds it in a picture: its middle is seldom the pupil
            if len(i): m = s.P[i].mean(0); s.iris[t] = (int(np.linalg.norm(s.P - [m[0], s.F.y(m[0], m[2]), m[2]], axis=1).argmin()), q, len(i) / (1.6 * res) ** 2)
    def bare(s): return s

def frames(film):
    cap = cv2.VideoCapture(film); out = []
    while (r := cap.read())[0]: out.append(r[1])
    return out
def read(H, G, q0, last=72):
    """Her head from the front on through G, [(number, frame)]: (what it says of her depths, the frames that found it out). q0: her pose in the first, in its pixels: she only turns, so she stays level, as large and as high as she began.
    Found at small angles first, the form taken from those, and with that form on to the next: an average face loses hers at 45 degrees, her own does not."""
    k = min(1., H.res / q0[3]); q = np.array(q0, float) * [1, 1, 1, k, k, k]; first = q.copy(); go = np.zeros(6); V = []; lost = 0; c = np.zeros(hf.NC); P = H.P; done = 0.; far = np.array([14, 2.5, 2.5, .012, .5, .04])
    for i, I0 in G:
        I = cv2.resize(I0, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); g0 = q + go; p0 = np.r_[g0[0], 0, 0, first[3], g0[4], first[5]]; J, p1 = hf.close(I, p0, 1.); o = p0 - p1; F = hf.labf(J); n, g, l = hf.pose(H, P, p1, F, far, (.16, .1, .07, .06), True); m = n + [0, 0, 0, 0, o[4], o[5]]; ang = n[0]
        if g > .35 and l < .03 and abs(m[:3] - q[:3]).max() < 14:
            go = np.clip(m - q, -6, 6) * .6; q = m; lost = 0; V.append(dict(name=str(i), at=i, src='film', F=F, I=J, q=n, q0=np.r_[n[0], 0, 0, p1[3:]], far=far, weight=1., good=g, off=l))
            if abs(ang) > done + 8 and (K := pick(V)): done = abs(ang); c = hf.solve(H, K, c, 6, cap=.45); P = H.bent(c)
            if abs(ang) > last: break
        else:
            lost += 1; go = go * .8
            if lost > 5: break
    return c, V

def pick(V, step=5, lo=12, hi=50):
    """The surest frame of every few degrees."""
    B = {}
    for v in V:
        a = v['q'][0]; t = round(a / step)
        if lo < abs(a) < hi and (t not in B or B[t]['off'] / B[t]['good'] > v['off'] / v['good']): B[t] = v
    return [dict(v) for v in B.values()]
def deep(H, V, c=None, rounds=10): return hf.solve(H, [dict(v) for v in V], np.zeros(hf.NC) if c is None else c, rounds, cap=.45)
def turned(H, film, q0):
    """A film that turns to the side and back, read from both its ends: two readings of one head. (depths of both together, [each alone], the frames there, back, all frames)"""
    G = list(enumerate(frames(film))); R = [read(H, g, q0) for g in (G[:len(G) // 2 + 6:2], G[:len(G) // 2 - 6:-2])]; K = [pick(V) for _, V in R]
    if not all(K): sys.exit(f'{film}: her face is not found again as she turns: look at the film')
    each = [deep(H, k, c) for k, (c, _) in zip(K, R)]; return deep(H, K[0] + K[1], sum(each) / 2), each, R[0][1], R[1][1], [g for _, g in G]

KEYS = {'green': (0, 200, 60), 'magenta': (230, 0, 200), 'blue': (30, 60, 230)}
def start(I, M, out, size=(832, 640)):
    """The front head (RGBA, its background gone) on a flat colour she has not got, small enough to turn in the frame: (the colour's name, her marks there)."""
    a = I[..., 3] > 127; l, n = nd.label(a); k = l[int(M['nose'][1] + 4), int(M['nose'][0])]; m = l == k; y, x = np.where(m); s = min(.78 * size[1] / np.ptp(y), .7 * size[0] / np.ptp(x)); C = np.unique((I[m][::7, :3] // 24).astype(int), axis=0) * 24. + 12
    name = max(KEYS, key=lambda n: np.linalg.norm(C - KEYS[n], axis=1).min()); e = (M['right'][0] + M['left'][0]) / 2; T = np.array([[s, 0, size[0] / 2 - s * e], [0, s, size[1] / 2 - s * (y[0] + y[-1]) / 2]])
    A = np.dstack([I[..., :3] * (m[..., None] * (I[..., 3:] / 255.)), m * I[..., 3] / 255.]).astype('f4'); A = cv2.warpAffine(cv2.GaussianBlur(A, (0, 0), max(.01, .42 / s)) if s < 1 else A, T, size, flags=cv2.INTER_CUBIC).clip(0, 255); al = A[..., 3:].clip(0, 1); O = A[..., :3] + np.array(KEYS[name]) * (1 - al); cv2.imwrite(out, O[..., ::-1].clip(0, 255).astype('u1')); return name, {k: T[:, :2] @ p + T[:, 2] for k, p in M.items()}
SAY = ('A turntable video of the head of one finished anime game character model: flat cel-shaded colours without shading or shadows, clean thin lines, plain flat {bg} background, the camera is locked and never moves or zooms. The head is a rigid sculpture on a stand that rotates very slowly and evenly about its upright axis. '
       'Nothing on it moves by itself: eyes wide open and always looking straight ahead where the nose points, brows, mouth and expression frozen, hair and ears stiff as if carved. It is the same solid head from every angle, with one nose. '
       'In one slow even motion it turns to the left edge of the picture until it is seen in exact side profile, and then just as slowly turns back until it faces the camera exactly as it began.')
def drawn(H, I, px, yaw, name, c=None):
    """One drawn head (BGRA) as a picture to hold her against. px: its pixels to a half face width; yaw: about how far it is turned. None: not found."""
    n = int(px); I = cv2.copyMakeBorder(I, n, n, n, n, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0)); a = I[..., 3:] / 255.; J = (I[..., :3] * a + 150 * (1 - a)).astype('u1'); k = H.res / px; J = cv2.resize(J, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); y, x = np.where(cv2.resize(I[..., 3], (J.shape[1], J.shape[0])) > 127); v = dict(px=float(H.res), az=yaw, el=0)
    q = hf.find(H, J, v, ((x.min() + x.max()) / 2, y.min() + .6 * np.ptp(y)), [yaw + d for d in ((-12, -6, 0, 6, 12) if 10 < yaw < 80 else (0,))], 0)
    if q is None: return None
    J, q = hf.close(J, q, 1.); F = hf.labf(J); far = np.array([15, 4, 4, .05, .5, .5] if 10 < yaw < 80 else [1, 2, 2, .05, .5, .5]); P = H.P if c is None else H.bent(c); q, g, l = hf.pose(H, P, np.r_[q[0], 0, 0, q[3:]], F, far); return dict(name=name, at=name, src='drawing', F=F, I=J, q=q, q0=np.r_[q[0], 0, 0, H.res, q[4:]], far=far, weight=1., good=g, off=l)

WANT = (0, 20, 40, 60)                                                  # no profile: there a video model draws an animal's muzzle without lips and chin
def stills(A, B, G):
    """Of a film read from both ends the frames at WANT degrees, cut out: [(turn, RGBA)]."""
    V = A + B; t = np.array([abs(v['q'][0]) for v in V]); out = []
    for w in WANT:
        i = int(abs(t - w).argmin()); n, y = V[i]['at'], t[i]
        if w and (abs(y - w) > 9 or any(abs(y - z) < 9 for z, _ in out)): continue
        out.append((0 if w == 0 else round(float(y)), key(G[n])))
    return out
def key(I):
    """A film's frame (BGR) without its flat background, whose colour a film shifts a little, and without its tint at her edge: RGBA."""
    c = np.median(np.r_[I[:12].reshape(-1, 3), I[-12:].reshape(-1, 3)], 0); a = np.clip((np.linalg.norm(I - c, axis=-1) - 30) / 110, 0, 1); a = np.where(nd.binary_dilation(a < .1, iterations=3), a, 1.); l, n = nd.label(a > .5); a = a * nd.binary_dilation(l == 1 + np.argmax(nd.sum(a > .5, l, range(1, n + 1))), iterations=2); k = np.clip(a, .15, 1)[..., None]; O = np.clip((I - c * (1 - k)) / k, 0, 255); u = c - c.mean(); u = u / np.linalg.norm(u); t = np.maximum((O - O.mean(-1, keepdims=True)) @ u, 0) * nd.binary_dilation(a < .98, iterations=2); O = np.clip(O - t[..., None] * u, 0, 255)[..., ::-1]; return np.dstack([O, a * 255]).round().astype('u1')

def pose0(H, M): e = (M['right'] + M['left']) / 2; q = np.array([0, 0, 0, H.px, 0, 0.]); q[4:] = e - hf.project(np.array([[0, H.F.y(0, H.H), H.H]]), H.at, q)[0][0]; return q
def say(c): return ' '.join(f'{n} {x:+.2f}' for n, x in hf.at_places(c).items())
def look(H, V, c, path, n=300):
    """Pictures on top, below them the front drawing bent to what they say, turned as far."""
    C = []
    for v in V: a = cv2.resize(v['I'], (n, n), interpolation=cv2.INTER_AREA); k = len(v['I']); I, _ = hf.draw(H, H.bent(v.get('c', c)), v['q'], (k, k)); b = cv2.resize(np.where((I >= 0)[..., None], H.C[I][..., ::-1], 150).astype('u1'), (n, n)); cv2.putText(a, f"{v['name']}  {abs(v['q'][0]):.0f}", (8, 22), 0, .6, (0, 0, 220), 2, cv2.LINE_AA); C.append(np.vstack([a, b]))
    cv2.imwrite(path, np.hstack(C), [cv2.IMWRITE_JPEG_QUALITY, 90])

def shoot(first, last, text, f, film=None):
    """The film f: a copy of one made elsewhere, or $MQ_VIDEO's."""
    T = os.environ.get('MQ_VIDEO')
    if film: open(f + '.part', 'wb').write(open(film, 'rb').read()); os.replace(f + '.part', f)
    elif not T: sys.exit(f'MQ_VIDEO is not set (docs/models.md). Make the film yourself: first frame {first}, last frame {last}, 5 seconds, then the same command with that film. The text:\n  {text}')
    elif subprocess.run([w.replace('{image}', first).replace('{last}', last).replace('{prompt}', text).replace('{out}', f) for w in shlex.split(T)]).returncode: sys.exit('no film')
def turn(I, M, out, kind='chibi', film=None, note=''):
    """From the bald front head (RGBA) and its marks to a film, and to one head in four views."""
    os.makedirs(out, exist_ok=True); p = out + '/turn_start.png'; name, M = start(I, M, p); shoot(p, p, SAY.format(bg=name) + (' ' + note if note else ''), out + '/turn.mp4', film); return measure(out, M, kind, name)

def measure(out, M, kind, name):
    from PIL import Image
    I = cv2.imread(out + '/turn_start.png'); a = (np.linalg.norm(I - np.array(KEYS[name][::-1], float), axis=-1) > 80).astype('u1') * 255; H = Flat(np.dstack([I, a]), M, kind); c, each, A, B, G = turned(H, out + '/turn.mp4', pose0(H, M)); far = [max(abs(v['q'][0]) for v in V) for V in (A, B)]; gap = max(abs(x - y) for x, y in zip(*[hf.at_places(e).values() for e in each]))
    print(f'followed to {min(far):.0f} degrees; deeper (+) or nearer (-) than an average face, in half face widths: {say(c)}; there and back differ by {gap:.2f}' + ('   <- the head did not stay one: another take (MQ_SEED=12)' if gap > .08 or min(far) < 35 else ''))
    S = stills(A, B, G); h = max(np.ptp(np.flatnonzero((p[..., 3] > 127).any(1))) for _, p in S) + 24; cells = []
    for _, p in S: y, x = np.where(p[..., 3] > 127); cells.append(cv2.copyMakeBorder(p[max(0, y.min() - 2):y.max() + 3, x.min() - 2 if x.min() > 1 else 0:x.max() + 3], 0, h - (y.max() + 3 - max(0, y.min() - 2)), 30, 30, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0)))
    Image.fromarray(np.hstack(cells)).save(out + '/bald_turn.png'); T = [t for t, _ in S]; json.dump(dict(turns=T, field=c.tolist(), marks={k: v.tolist() for k, v in M.items()}, bg=name, kind=kind), open(out + '/turn.json', 'w')); K = pick(A)[::2] + pick(B)[::2]; look(H, K, c, out + '/look_turn.jpg'); print(f'{out}/look_turn.jpg: the film above, her front drawing bent to it below. {out}/bald_turn.png: one head at {", ".join(map(str, T))} degrees, for task --bald-turn {out}'); return H, c

def relief(out): T = json.load(open(out + '/turn.json')); I = cv2.imread(out + '/turn_start.png'); a = (np.linalg.norm(I - np.array(KEYS[T['bg']][::-1], float), axis=-1) > 80).astype('u1') * 255; M = {k: np.array(v) for k, v in T['marks'].items()}; return Flat(np.dstack([I, a]), M, T['kind']), np.array(T['field']), M
HALF = SAY[:SAY.index('In one slow')] + 'In one single slow even motion it turns half way round, from facing the camera, through the three-quarter view, past an exact side profile with the nose pointing at the left edge of the picture exactly in the middle of the film, on to the view from exactly behind.'
def around(front, back, right, left, out, film=None, note='', size=(1152, 896)):
    """refs around: the head with hair and hat turned from the sheet's front view to its back view (RGBA, whole figures): the side and three-quarter heads that go with both, and with the bald head of refs turn (out/turn.json), which says how far each frame is turned."""
    H, c, M = relief(out); P = H.bent(c); B = [np.where(x[..., 3] > 127) for x in (front, back)]; tall = (M['chin'][1] - M['left'][1]) / abs(M['left'][0] - M['right'][0]) * abs(left[0] - right[0]); e = (np.array(left) + right) / 2; top = B[0][0].min(); low = e[1] + 1.9 * tall; k = size[1] / (1.09 * (low - top)); a = np.ptp(B[0][0]) / np.ptp(B[1][0]); name = max(KEYS, key=lambda n: np.linalg.norm(front[B[0]][::97, :3] - KEYS[n], axis=1).min()); f = [out + '/around_front.png', out + '/around_back.png']
    for x, b, z, p in zip((front, back), B, (1., a), f):                   # both at one scale, their tops on one line, her middle in the middle
        s = k * z; mx = e[0] if x is front else (b[1].min() + b[1].max()) / 2 - (e[0] - (B[0][1].min() + B[0][1].max()) / 2) / a; A = np.dstack([x[..., :3] * (x[..., 3:] / 255.), x[..., 3] / 255.]).astype('f4'); A = cv2.GaussianBlur(A, (0, 0), max(.01, .42 / s)) if s < 1 else A; A = cv2.warpAffine(A, np.array([[s, 0, size[0] / 2 - s * mx], [0, s, .075 * size[1] - s * b[0].min()]]), size, flags=cv2.INTER_LINEAR); cv2.imwrite(p, (A[..., :3] + np.array(KEYS[name]) * (1 - A[..., 3:]))[..., ::-1].clip(0, 255).astype('u1'))
    shoot(*f, HALF.format(bg=name) + (' ' + note if note else ''), out + '/around.mp4', film); G = frames(out + '/around.mp4'); z = H.res / (H.px * k * abs(left[0] - right[0]) / abs(M['left'][0] - M['right'][0])); q = np.array([0, 0, 0, H.res, 0, 0.]); q[4:] = z * np.array([size[0] / 2, .075 * size[1] + k * (e[1] - top)]) - hf.project(np.array([[0, H.F.y(0, H.H), H.H]]), H.at, q)[0][0]; q0 = q.copy(); go = np.zeros(6); Y = {}; del H.naked
    for i in range(0, len(G) * 3 // 5, 2):                                 # hair hides the cheeks: found by eyes and mouth, with the form the bald film gave
        g = q + go; J, p1 = hf.close(cv2.resize(G[i], None, fx=z, fy=z, interpolation=cv2.INTER_AREA), np.r_[g[0], 0, 0, q0[3], g[4], q0[5]], 1.); n, ok, _ = hf.pose(H, P, p1, hf.labf(J), np.array([14, 1.5, 1.5, .012, .5, .03]), (.16, .1, .07, .06), True); n = n + np.r_[0, 0, 0, 0, g[4] - p1[4], q0[5] - p1[5]]
        if ok > .12 and abs(n[0] - q[0]) < 14: go = np.clip(n - q, -8, 8) * .7; q = n; Y[i] = abs(n[0])
    from PIL import Image
    for n, w in (('q', 42), ('65', 65), ('side', 87)):
        i = min(Y, key=lambda i: abs(Y[i] - w))
        if abs(Y[i] - w) > 6: print(f'{n}: no frame at {w} degrees (nearest {Y[i]:.0f}): look at {out}/around.mp4, another take: MQ_SEED=12'); continue
        Image.fromarray(key(G[i])).save(f'{out}/head_{n}.png'); print(f'{out}/head_{n}.png: frame {i}, turned {Y[i]:.0f} degrees' + (': for the depth of eye and cheek ONLY, never as the drawing (muzzle, no lips, no chin)' if n == 'side' else ''))
FAR = {'eye': .12, 'cheek': .2}                                          # the film's own frames, read one by one, stay within .05 and .16
def against(out, pics, alpha):
    """refs onehead --turn OUT NAME:TURN:PUPILS=FILE ...: which drawn heads are the film's head? Each says how far it wants her places from where the film has them (what it does not show stays); much more than the film's own frames differ is another head (from the side only the eye counts: nobody sees a cheek there, least of all behind hair; and only if it is read alike from the film's form and from an average face, else nothing is said). TURN: about how far; PUPILS: from pupil to pupil in the front head of its own set, in its pixels (that says its size)."""
    H, c, M = relief(out); F = hf.at_places(c); bad = []; V = []
    print(' ' * 14 + ''.join(f'{n:>8}' for n in F) + '\n  ' + f'{"the film":12}' + ''.join(f'{x:+8.2f}' for x in F.values()))
    for w in pics:
        n, f = w.split('=', 1); n, y, d = n.split(':'); P = alpha(f).round().clip(0, 255).astype('u1')[..., [2, 1, 0, 3]]; v = drawn(H, P, float(d) * H.px / abs(M['left'][0] - M['right'][0]), float(y), n, c)
        if v is None or v['good'] < .4: print(f'  {n:12} her face is not found in it: is TURN right, and PUPILS?'); continue
        v['c'] = deep(H, [v], c); D = hf.at_places(v['c']); u = abs(v['q'][0]) >= 70 and (drawn(H, P, float(d) * H.px / abs(M['left'][0] - M['right'][0]), float(y), n)); u = bool(u) and abs(hf.at_places(deep(H, [u]))['eye'] - D['eye']) > .08; o = [] if u else [k for k, m in FAR.items() if abs(D[k] - F[k]) > m and (k == 'eye' or abs(v['q'][0]) < 70)]; bad += [n] * bool(o); V.append(v); print(f'  {n:12}' + ''.join(f'{x:+8.2f}' for x in D.values()) + f"   found {v['good']:.0%}" + ('   not sure, nothing said: read twice, two answers' if u else '') + ('   another head: ' + ', '.join(o) if o else ''))
    if not V: sys.exit('nothing was compared')
    look(H, V, c, out + '/look_against.jpg'); print(out + '/look_against.jpg')
    print('NOT ONE HEAD: throw away ' + ', '.join(bad) + '; up to 60 degrees take the film\'s frame instead; a side view keeps its drawing, only eye, lash, brow and blush move to the depth the film says' if bad else 'ONE HEAD'); return 2 if bad else 0

def main():
    """In a workspace whose task has no such film: the bald front of ref/look_bald.png, its marks taken from the model that is laid over it."""
    ws = os.path.abspath(sys.argv[1]); B = json.load(open(ws + '/out/build.json'))['face']; T = json.load(open(ws + '/ref/task.json')); H = hf.Head(ws, B); D = [v for v in hf.bald(ws, H, drawn=True) if v['name'] == 'bald_front']
    if not D: sys.exit('ref/look_bald.png is missing, or its front view does not look like her: nothing to film')
    q = D[0]['whole']; h = H.bare(); at = lambda P: hf.project(np.array([P]), H.at, q)[0][0]; M = {n: at(h.P[h.iris[g][0]]) for n, g in (('right', -1), ('left', 1))}; n = h.P[abs(h.P[:, 0] - H.cx) < .05 * H.W]; M['nose'] = at(n[n[:, 1].argmin()]); M['chin'] = at([H.cx, H.ny + .3 * H.W, H.chin])
    I = cv2.imread(ws + '/ref/look_bald.png', cv2.IMREAD_UNCHANGED)[..., [2, 1, 0, 3]]; turn(I, M, ws + '/out/drawn', T.get('kind', 'chibi'), *sys.argv[2:3])
if __name__ == '__main__': main()
