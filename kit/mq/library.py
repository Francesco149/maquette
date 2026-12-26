"""Motion made by people, played on any body.   c = moves.play('walk_formal')   (clips.py; the library: kit/library/*.clip.gz, and your own in motion/)

A library clip knows no body (mq/motion_ref.py writes it): where each limb points and which way it bends, how hips, chest and head are turned, where the feet stand in leg lengths, how the hands are held. Take puts it
on her: the same directions, her own lengths; the feet on the ground where her legs and her skirt let them stand; what her big head, short arms and wide clothes do not allow is bent away by the slow curves of clip.py.
On top of it everything an agent keys still works: the same channels, as offsets (`c.key(20, {'head.side': 4})`), layers, hand_ik, the face, cloth, checks."""
import glob, gzip, json, math, os
import numpy as np
from mathutils import Quaternion, Vector, Matrix
from mq.steady import sm
from mq import hands

HERE = os.path.dirname(os.path.abspath(__file__))
def find(name, ws='.'):
    for d in (f'{ws}/motion', os.path.join(HERE, '..', 'library')):
        for f in sorted(glob.glob(f'{d}/**/*.clip.gz', recursive=True)):
            if os.path.basename(f)[:-8].lower() == name.lower(): return f
    have = sorted({os.path.basename(f)[:-8] for d in (f'{ws}/motion', os.path.join(HERE, '..', 'library')) for f in glob.glob(f'{d}/**/*.clip.gz', recursive=True)}); raise SystemExit(f'no library clip {name}; there are: ' + ', '.join(have))

MIRROR = {'L': 'R', 'R': 'L'}

# ---- where a hand touches her, said so that it holds for anybody: a height along the bone, an angle round it, how far off the surface
PART = dict(trunk=('chest', ('hips', 'spine', 'chest', 'upperChest')), head=('head', ('head',)))
def hand_of(C): p = lambda b: C.B['left' + b].head_local; return 2 * (p('MiddleProximal') - p('Hand')).length      # a hand, the measure of every clearance
def palm(C, sd): nm = C.SIDES[sd][0]; return (C.wpos(nm + 'Hand') + C.wpos(nm + 'MiddleProximal')) / 2
def span(C, part):
    if part == 'head': h = C.HULLS['head']; return h['z0'], h['z1'] - h['z0']
    return 0., (C.B['neck'].head_local - C.B['hips'].head_local).length
def place(C, p, part):
    b, which = PART[part]; l = C.P[b].matrix.inverted() @ (C.arm.matrix_world.inverted() @ p); pen, _ = C.hull_pen(p, which); r = math.hypot(l.x, l.z); z0, L = span(C, part)
    return None if pen <= -.9 or r < 1e-5 else ((l.y - z0) / L, l.x / r, l.z / r, -pen)
def spot(C, u, c, s_, clear, part):
    b, which = PART[part]; M = C.arm.matrix_world @ C.P[b].matrix; z0, L = span(C, part); k = max(math.hypot(c, s_), 1e-6); d = M.to_3x3() @ Vector((c / k, 0, s_ / k))
    def far(u):                                                          # how far out from the bone the surface is there, clearance and all; from outside in
        a = M @ Vector((0, z0 + u * L, 0)); f = lambda r: C.hull_pen(a + d * r, which)[0] + clear; lo = next((r for r in np.linspace(.34, .02, 18) if f(r) >= 0), None)
        if lo is None: return None
        hi = lo + .02
        for _ in range(8): m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) >= 0 else (lo, m)
        return lo
    r = far(u)
    if r is None:                                                        # above or below what was measured of her: as far out as at its edge
        lo, hi = u, .5 if part == 'head' else .45
        if far(hi) is None: return None
        for _ in range(9): m = (lo + hi) / 2; lo, hi = (lo, m) if far(m) is not None else (m, hi)
        r = far(hi)
    return M @ Vector((0, z0 + u * L, 0)) + d * r
def aims(C, S, K=None):
    """Where the clip's touches want her wrists: side -> (how much, the wrist's place). Two hands that lie together keep lying together, each giving half."""
    A = {}; hand = hand_of(C); m = {sd: palm(C, sd) for sd in 'LR'}
    for sd in 'LR':
        t = S.get('touch' + sd); q, ws = Vector(), 0.
        if t is None: return {}
        for part, k in (('trunk', 0), ('head', 5)):
            x = spot(C, t[k], t[k + 1], t[k + 2], t[k + 3] * hand, part) if t[k + 4] > .01 else None
            if x is not None: q += x * float(t[k + 4]); ws += float(t[k + 4])
        A[sd] = [max(0., min(1., ws)), q / ws if ws > 0 else m[sd].copy()]
    w = float(S['pair'][3])
    if w > .01:
        a, b = (m[sd].lerp(A[sd][1], A[sd][0]) for sd in 'LR'); e = a + C.delta('chest') @ Vector(S['pair'][:3]) * hand - b
        for sd, x, g in (('L', a, -.5), ('R', b, .5)): A[sd] = [max(A[sd][0], w), x + e * g * w]
    R = {sd: (w_, x + C.wpos(C.SIDES[sd][0] + 'Hand') - m[sd]) for sd, (w_, x) in A.items() if w_ > .01}
    if K is not None and K.own and C.BODY.get('fold') and not getattr(K, 'holds', False):      # (with a racket in her hand she does not stand with folded hands)
                            # at rest her hands lie where hers lie (moves.fold), not where the other one's did: the difference at the clip's start, as far as the hand is still near that place
        e = C.delta('chest'); o = C.wpos('chest'); here = {sd: e.inverted() @ (R[sd][1] - o) for sd in R}
        if not hasattr(K, 'restfix'):
            K.restfix = {}; _, y, z = C.BODY.get('sash', (.035, -.08, -.02)); h = C.BODY.get('hand', .08); fy, fz, _ = C.BODY['fold']; y = min(y, C.BODY.get('lap', y)) + fy; z += fz; K.home = {}
            for sd, x, fw, up in (('L', .45, -.30, -.80), ('R', -.62, -.02, -.90)):
                if sd in here: K.home[sd] = here[sd].copy(); K.restfix[sd] = Vector((x * h, y + h * fw, z + h * up)) - here[sd]
        K.near = dict(L=0., R=0.)
        for sd in R:
            if sd in K.home: near = max(0., min(1., 1.12 - (here[sd] - K.home[sd]).length / (2.3 * hand))); near = near * near * (3 - 2 * near); K.near[sd] = near; R[sd] = (max(R[sd][0], near), R[sd][1] + e @ K.restfix[sd] * near)
    return R
def warp(K):
    """A time curve through (frame here, frame there): never backwards, no corner where the pace changes (Fritsch and Carlson)."""
    x, y = (np.array(q, float) for q in zip(*sorted(K))); h = np.diff(x); d = np.diff(y) / h
    if (d < 0).any() or len(x) < 2: raise TypeError('time=: at least two pairs (frame here, frame there), both rising')
    m = np.r_[d[0], [0. if a * b <= 0 else (2 * h1 + h0 + h1 + 2 * h0) / ((2 * h1 + h0) / a + (h1 + 2 * h0) / b) for a, b, h0, h1 in zip(d, d[1:], h, h[1:])], d[-1]]; t = np.arange(int(round(x[0])), int(round(x[-1])) + 1); i = np.clip(np.searchsorted(x, t, 'right') - 1, 0, len(h) - 1); u = (t - x[i]) / h[i]
    return (1 + 2 * u) * (1 - u) ** 2 * y[i] + u * (1 - u) ** 2 * h[i] * m[i] + u * u * (3 - 2 * u) * y[i + 1] + u * u * (u - 1) * h[i] * m[i + 1]
def pace(T):
    """How much trunk, head and arms turn from frame to frame (degrees, summed), over five frames: 0.3 is a still, a professional's idle some 5, acting 20 and more."""
    s = 0.
    for k in ('hips', 'chest', 'head', 'armL', 'armR'):
        v = np.array(T[k], float)[:, :6]; v = v * np.sign((v * v[:1]).sum(1, keepdims=True) + 1e-9) if k[0] != 'a' else v; s = s + np.degrees(np.linalg.norm(np.diff(v, axis=0), axis=1)) * (2 if k[0] != 'a' else 1)
    return np.convolve(np.pad(s, 2, mode='edge'), np.ones(5) / 5, 'valid')
def lively(c):
    """How much she acts at each frame of a played clip, 0 to 1, slowly rising and falling."""
    K = c.take; s = pace(K.T) * K.rate; w = K.blur(np.r_[s, s[-1:]][:, None], 7.)[:, 0]; return np.interp(np.arange(c.frames + 1) * K.rate, np.arange(len(w) + 1), np.r_[w, w[0] if K.loop else w[-1]]).clip(3, 18) / 15 - .2
STANCE = ('ready', 'idle', 'stance', 'wait', 'walk', 'run'); STILL, REST = 2.2, 12
def cut(T, name):
    """The part of a film that is worth playing: (first frame, end, frames over which the end runs into the beginning). A film ends in its first picture, comes back to it early and stands there like a photograph for a second and a half: of that REST frames stay.
    A stance that repeats itself (bounces, sways) is cut from one beat to a later one, so that it never stops at all."""
    s = pace(T); n = len(s) + 1; last = lambda lim: np.flatnonzero(s[:n - 10] > lim)[[0, -1]] + (0, 1)      # (the last frames jump to that first picture: no acting)
    if s[:n - 10].max() < 11: return (0, int(last(STILL)[1]) + REST, 9) if s.max() > STILL and last(STILL)[1] + REST < n - 12 else None
    a, e = last(11.); E = int(last(STILL)[1])
    if name.startswith(STANCE) and e - a > 40:
        X = np.hstack([np.array(T[k], float)[:, :6] * (1. if k[0] == 'a' else 2.) for k in ('hips', 'chest', 'head', 'armL', 'armR')] + [np.array(T[k], float)[:, :3] * 4 for k in ('p', 'footL', 'footR')]); Y = np.hstack([X, np.gradient(X, axis=0) * 4]); far = np.median(np.linalg.norm(Y[a:e] - Y[a:e].mean(0), axis=1)); best = None
        for i in range(max(a, 6), e - 30):
            for j in range(max(i + 30, i + (e - a) // 2), min(e, n - 9)):
                c = np.linalg.norm(Y[i] - Y[j]) / far + .5 * (1 - (j - i) / (e - a))
                if best is None or c < best[0]: best = (c, i, j)
        if best and best[0] < .75: return best[1], best[2], 7
    return (0, E + REST, 9) if E + REST < n - 12 else None

class Take:
    """A library clip on a time of its own: at(t) is its pose at frame t of the clip it plays in."""
    def __init__(s, path, frames=None, speed=1., amount=1., mirror=False, start=0., end=None, time=None, whole=False):
        J = json.load(gzip.open(path, 'rt')); s.name, s.loop, s.src = J['name'], J['loop'] and not time, path; s.own = bool(J.get('own')); s.face = {k: np.array(v, float) for k, v in J.get('face', {}).items()}; T = {k: np.array([r if r is not None else 0. for r in v], float) if v[0] is not None and not isinstance(v[0], list) else np.array([r for r in v], float) if v[0] is not None else None for k, v in J['tracks'].items()}; n0 = J['frames']; s.ankle = J['ankle']; s.arm = J['arm']; s.a = int(start); s.mirror = bool(mirror); s.cloth = {k: np.array(v, float) for k, v in J.get('cloth', {}).items()}; s.sure = {k: np.array(v, float) for k, v in J.get('sure', {}).items()}
        for x, y in [J['at']] if 'at' in J else []:                          # a film of her begins where she stood, not at the middle of the floor
            for k in ('p', 'footL', 'footR'): T[k] = T[k].copy(); T[k][:, :2] += (x, y)
        if s.loop: T = {k: None if v is None else v[:-1] for k, v in T.items()}      # the last frame is the first again
        a, b = int(start), int(end if end is not None else n0); T = {k: None if v is None else v[a:b] for k, v in T.items()} if not s.loop else T; s.n = len(T['p']); s.down = {sd: np.zeros(n0, bool) for sd in 'LR'}
        for sd in 'LR':
            for x, y in J['down'][sd]: s.down[sd][x:y + 1] = True
        s.down = {sd: (v[:-1] if s.loop else v[a:b]) for sd, v in s.down.items()}
        for k, v in T.items():                                           # turns on one hemisphere
            if v is not None and v.ndim == 2 and v.shape[1] == 4:
                for i in range(1, len(v)):
                    if v[i] @ v[i - 1] < 0: v[i] *= -1
        if s.face: s.face = {k: v[:-1] if s.loop else v[a:b] for k, v in s.face.items()}
        s.cloth, s.sure = ({k: v[:-1] if s.loop else v[a:b] for k, v in q.items()} for q in (s.cloth, s.sure))
        s.tm = None; s.film = bool(J.get('film'))
        if s.film and s.loop and not whole and not start and end is None and (c := cut(T, s.name)):
            i, j, w = c; m = j - i; k = np.arange(-w, w + 1 if i else 0); u = sm((k + w + .5) / (2 * w + 1 if i else w))      # from one beat to the next either side of the seam; or the still end into the first frame, before it
            def part(v):
                v = np.array(v); o = v[i:j].astype(float).copy()
                for p, x in zip(k, u):
                    y, z = v[min(j + p, len(v) - 1)].astype(float), v[i + p if i else 0].astype(float); z = -z if np.ndim(y) and len(y) == 4 and y @ z < 0 else z; o[p % m] = y * (1 - x) + z * x
                return o > .5 if v.dtype == bool else o
            T = {k_: None if v is None else part(v) for k_, v in T.items()}; s.down, s.face, s.cloth, s.sure = ({k_: part(v) for k_, v in q.items()} for q in (s.down, s.face or {}, s.cloth, s.sure)); s.n = m; s.tm = np.arange(m) * 1. + i
            print(f'NOTE {s.name}: of the film\'s {n0} frames (30 a second) {i} to {j} are played, ' + ('from beat to beat' if i else 'after that she stands still') + '. moves.play(..., whole=True): all of it')
        if time:                                                         # its own time laid out anew: [(frame here, frame there), ...]
            s.tm = warp(time); f = np.clip(s.tm - a, 0, s.n - 1.); at = lambda v: np.stack([np.interp(f, np.arange(len(v)), x) for x in v.reshape(len(v), -1).T], 1).reshape(len(f), *v.shape[1:])
            T = {k: None if v is None else at(v) for k, v in T.items()}; s.down = {k: at(v.astype(float)) > .5 for k, v in s.down.items()}; s.face = {k: at(v) for k, v in s.face.items()}; s.cloth = {k: at(v) for k, v in s.cloth.items()}; s.sure = {k: at(v) for k, v in s.sure.items()}; s.n = len(f)
        s.T = T                                                          # corners rounded, as our own keys are: a hand made clip shuts a fist in one frame
        for k, v in T.items():
            if v is None or v.ndim < 2: continue
            v = s.blur(v, 2.2 if k.startswith('fing') else 1.6 if k.startswith('foot') else 1.1)
            for a_, b_ in {4: ((0, 4),), 6: ((0, 3), (3, 6)), 7: ((0, 3), (3, 6)), 10: ((3, 7), (7, 10))}.get(v.shape[1], ()) if not k.startswith('touch') else ((1, 3), (6, 8)): v[:, a_:b_] /= np.maximum(np.linalg.norm(v[:, a_:b_], axis=1, keepdims=True), 1e-9)
            for a_ in (4, 9) if k.startswith('touch') else (3,) if k == 'pair' else (): v[:, a_] = s.blur(T[k][:, a_:a_ + 1], 3.2)[:, 0]      # how much it touches comes and goes slowly; where, as keyed
            T[k] = v
        if mirror: T = s.mirrored(T); s.down = {sd: s.down[MIRROR[sd]] for sd in 'LR'}; s.ankle = {sd: None if s.ankle[MIRROR[sd]] is None else -s.ankle[MIRROR[sd]] for sd in 'LR'}
        s.T = T; s.ground = None; s.frames = int(round(frames or (s.n if s.loop else s.n - 1) / speed)); s.rate = (s.n if s.loop else s.n - 1) / s.frames; s.walk()
        if amount != 1.: s.more(amount)
    def when(s, t): return float(np.interp(t * s.rate, np.arange(s.n), s.tm)) if s.tm is not None else t * s.rate + s.a      # frame t of the clip: which frame of the file it is
    @staticmethod
    def mirrored(T):
        def flip(k, v):
            if v is None: return None
            v = v.copy()
            if k in ('hips', 'chest', 'head') or k.startswith('clav'): v[:, 2] *= -1; v[:, 3] *= -1      # a turn seen in a mirror
            elif k == 'p': v[:, 0] *= -1
            elif k.startswith('arm'): v[:, 0] *= -1; v[:, 4] *= -1; v[:, 5] *= -1
            elif k.startswith('hand'): v[:, 0] *= -1; v[:, 3] *= -1
            elif k.startswith('touch'): v[:, 1] *= -1; v[:, 6] *= -1
            elif k == 'pair': v[:, 1] *= -1; v[:, 2] *= -1
            elif k.startswith('foot'): v[:, 0] *= -1; v[:, 5] *= -1; v[:, 6] *= -1; v[:, 7] *= -1
            return v
        return {k: flip(k[:-1] + MIRROR[k[-1]] if k[-1] in 'LR' and k not in ('hips',) else k, T[k[:-1] + MIRROR[k[-1]] if k[-1] in 'LR' else k]) for k in T}
    def walk(s):
        """Walks and runs are often made on the spot, the standing foot sliding back under her: how far she goes a frame is how fast it slides."""
        T, n = s.T, s.n; nx = (np.arange(n) + 1) % n if s.loop else np.minimum(np.arange(n) + 1, n - 1); v = [T['foot' + sd][nx, :2] - T['foot' + sd][:, :2] for sd in 'LR']; on = [s.down[sd] & s.down[sd][nx] for sd in 'LR']; s.go = np.zeros(2)
        if s.loop and sum(o.sum() for o in on) > 4:
            m = np.median(np.concatenate([a[o] for a, o in zip(v, on)]), axis=0)
            if np.hypot(*m) > .012: s.go = -m
    def carry(s, k):
        """How somebody holds himself is not how he moves: the mean lean of hips, chest and head is taken back to upright by k (1: hers alone), what moves round it stays."""
        for nm in ('hips', 'chest', 'head'):
            Q = s.T[nm]; m = Quaternion(nrm_(Q.mean(0))); e = m.to_euler('XYZ'); fix = Quaternion().slerp(Quaternion((1, 0, 0), -e.x) @ Quaternion((0, 1, 0), -e.y * (1. if s.loop else 0.)), k)
            for i in range(len(Q)): Q[i] = fix @ Quaternion(Q[i])
            for i in range(1, len(Q)):
                if Q[i] @ Q[i - 1] < 0: Q[i] *= -1
    def unhurried(s, most=16.):
        """An elbow that opens or folds by more than `most` degrees in one of our frames, though nothing is struck, is a film's arm lost for a moment (seen from the front, a nearly straight one is as long at 5 degrees as at 40): there, and only there, arm and hand are spread over the frames beside."""
        for sd in 'LR':
            v, h = s.T['arm' + sd], s.T.get('hand' + sd); d = lambda v: np.abs(np.diff(np.r_[v[:, 6], v[:1, 6] if s.loop else v[-1:, 6]])) * s.rate
            if v.shape[1] < 7 or d(v).max() <= most * 1.15: continue
            for _ in range(30):
                x = d(v); x = np.maximum(x, np.r_[x[-1:] if s.loop else x[:1], x[:-1]])
                if x.max() <= most: break
                w = np.clip(s.blur(sm((x / most - .8) / .4)[:, None], 1.5) * 1.6, 0, 1)
                for k in ('arm', 'hand') if h is not None else ('arm',):
                    y = s.T[k + sd]; y = y * (1 - w) + s.blur(y, 1.3) * w
                    for a, b in ((0, 3), (3, 6)): y[:, a:b] /= np.maximum(np.linalg.norm(y[:, a:b], axis=1, keepdims=True), 1e-9)
                    s.T[k + sd] = y
                v = s.T['arm' + sd]
    def blur(s, X, sg):
        w = int(math.ceil(sg * 3)); g = np.exp(-.5 * (np.arange(-w, w + 1) / sg) ** 2); g /= g.sum(); return np.stack([np.convolve(np.pad(X[:, i], w, mode='wrap' if s.loop else 'edge'), g, 'valid') for i in range(X.shape[1])], 1)
    def more(s, k):
        """The same motion, larger (or smaller): every turn and direction further from its mean by k."""
        for nm, v in s.T.items():
            if v is None or nm.startswith(('foot', 'low', 'p', 'fing', 'touch')): continue
            c = v.shape[1]
            for a, b in ((0, 4),) if c == 4 else ((0, 3), (3, 6)): m = v[:, a:b].mean(0); x = m + (v[:, a:b] - m) * k; v[:, a:b] = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    def hangs(s, b, t):
        """Where the film has this bone of hair or skirt point, as the head or the hips see it, and how sure that is; None: not in the film."""
        if s.mirror:
            c, _, e = b.partition('.')
            if c.startswith('skirt') and c[5:].isdigit(): N = len({k.split('.')[0] for k in s.cloth if k.startswith('skirt')}); b = f'skirt{(N - int(c[5:])) % max(N, 1)}.{e}'
            else: b = b.replace('.L.', '.#.').replace('.R.', '.L.').replace('.#.', '.R.')
        v = s.cloth.get(b)
        if v is None: return None
        x = t * s.rate; x = x % s.n if s.loop else max(0., min(s.n - 1., x)); i = int(x); f = x - i; j = (i + 1) % s.n if s.loop else min(i + 1, s.n - 1); d = v[i] * (1 - f) + v[j] * f; d = Vector((-d[0] if s.mirror else d[0], d[1], d[2])); return d.normalized(), float(s.sure[b][i] * (1 - f) + s.sure[b][j] * f)
    def at(s, t):
        x = t * s.rate; x = x % s.n if s.loop else max(0., min(s.n - 1., x)); i = int(x); f = x - i; j = (i + 1) % s.n if s.loop else min(i + 1, s.n - 1); R = {}
        for k, v in s.T.items():
            if v is None: continue
            a, b = v[i], v[j]
            if np.ndim(a) and len(a) == 4 and a @ b < 0: b = -b
            R[k] = a * (1 - f) + b * f
        for sd in 'LR':
            R['down' + sd] = float(s.down[sd][i]) * (1 - f) + float(s.down[sd][j]) * f
            if s.ground: A = s.ground[sd]; R['ank' + sd] = A[i] * (1 - f) + A[j] * f
        return R

def nrm_(a): return a / max(float(np.linalg.norm(a)), 1e-9)
def v3(a): return Vector(a).normalized()
def q4(a): return Quaternion(a).normalized()
def axes(d, h): d = d.normalized(); h = (h - d * h.dot(d)).normalized(); return Matrix((d, h, d.cross(h))).transposed()

class Body:
    """What Take needs to know of her, measured once: how her own hand is held at rest, the width of her stance, how long a stride her skirt allows."""
    def __init__(s, C):
        s.C = C; B = C.B; s.hand = {}
        for sd, (nm, g) in C.SIDES.items():
            p = lambda b: B[nm + b].head_local; w = p('Hand'); m = p('MiddleProximal') - w; a = p('IndexProximal') - p('LittleProximal'); s.hand[sd] = axes(m, m.cross(a) * -g)
        s.leg = C.BODY['leg']; s.hip = C.BODY['hip']; s.stance = {sd: C.FOOT[sd]['an'].x for sd in 'LR'}; s.cloth = .235 / s.leg if C.BODY.get('hem', .3) < .1 else 9.

    def feet(s, K):
        """Where her ankles go, frame by frame of the clip: a foot that stands is put down once, flat, at one place, and rolls over her own heel and her own toes; on its way it follows the clip's foot, from where it left to where it lands."""
        C, L, st, n = s.C, s.leg, K.stride, K.n; K.ground = {}
        for sd in 'LR':
            F = K.T['foot' + sd]; w0 = K.ankle[sd]; side = (s.stance[sd] - (w0 if w0 is not None else s.stance[sd] / L) * L * st) * K.stance; go = np.arange(n)[:, None] * K.go * L * st; W = F[:, :2] * L * st + go + (side, C.FOOT[sd]['an'].y); E = np.full((n, 2), np.nan); H_, T_ = C.FOOT[sd]['heel'], C.FOOT[sd]['toe']; tilt = np.array([math.degrees(q4(q).to_matrix().col[2].angle(Vector((0, 0, 1)))) for q in F[:, 3:7]])
            soft = K.blur(K.down[sd].astype(float)[:, None], 1.)[:, 0]      # a foot that stands is flat: the clip's few degrees of wobble are its maker's floor, not hers
            for i in range(n):
                q = q4(F[i, 3:7]); w = float((1 - sm(np.float64((tilt[i] - 5) / 8))) * sm(np.float64(soft[i] * 1.6 - .3))); q = q.slerp(Quaternion((0, 0, 1), q.to_euler('XYZ').z), w); F[i, 3:7] = q if F[i, 3:7] @ np.array(q) >= 0 else -q
            d = K.down[sd]; ix = np.flatnonzero(d); runs = [x for x in np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1) if len(x) > 2] if len(ix) else []; cyc = n * K.go * L * st
            if K.loop and len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == n - 1: runs = runs[1:-1] + [np.r_[runs[-1], runs[0] + n]]      # a stance across the seam is one stance
            for x in runs:
                i = x % n; P_ = W[i] + (x // n)[:, None] * cyc; fl = tilt[i] < 9; S_ = np.median(P_[fl] if fl.any() else P_, 0)
                for a, p in zip(i, P_):
                    q = q4(F[a, 3:7]); e = q.to_euler('XYZ'); qy = Quaternion((0, 0, 1), e.z); u = float(sm(np.float64(((q @ H_).z - (q @ T_).z) / .012 + .5))); oh, ot = qy @ H_ - q @ H_, qy @ T_ - q @ T_; o = oh.lerp(ot, u); E[a] = S_ + (o.x, o.y) - p
            ok = np.flatnonzero(~np.isnan(E[:, 0]))
            if not len(ok): E[:] = 0.
            else:
                for i in np.flatnonzero(np.isnan(E[:, 0])):                # on its way: from the last stance's place over to the next one's
                    if K.loop: a = max((o for o in np.r_[ok - n, ok] if o < i)); b = min((o for o in np.r_[ok, ok + n] if o > i))
                    else: a = max((o for o in ok if o < i), default=None); b = min((o for o in ok if o > i), default=None)
                    if a is None or b is None: E[i] = E[a if b is None else b]; continue
                    x = float(sm(np.float64((i - a) / (b - a)))); E[i] = E[a % n] * (1 - x) + E[b % n] * x
            K.ground[sd] = W + E - go

def touches(C, c, K, t, v, pad):
    """Where the hands want to be, worked out over the whole clip before anything is posed for good, as curves: no frame decides for itself here either."""
    n = K.frames + (0 if K.loop else 1)
    if not hasattr(K, 'table'):
        K.looking = True; tb = {sd: np.zeros((n, 5)) for sd in 'LR'}; kv = lambda f: (lambda nm, d=0.: C.chan(c, nm, f - c.drag.get(nm.split('.')[0], 0), d) + sum(C.chan(l, nm, f, 0.) for l in c.layers))
        for f in range(n):
            C.reset(C.arm); pose(C, c, f, kv(f), pad, False, {'fix': {}}); e = C.delta('chest').inverted(); o = C.wpos('chest')
            for sd in 'LR': w, T = K.seen.get(sd, (0., C.wpos(C.SIDES[sd][0] + 'Hand'))); tb[sd][f] = (w, *(e @ (T - o)), getattr(K, 'near', {}).get(sd, 0.))
        K.table = {sd: K.blur(x, 1.2) for sd, x in tb.items()}; K.looking = False; C.reset(C.arm); pose(C, c, t, v, pad, False, {'fix': {}})      # and back to this frame
    x = t % n if K.loop else max(0., min(n - 1., t)); i = int(x); f = x - i; j = (i + 1) % n if K.loop else min(i + 1, n - 1); R = {}; e = C.delta('chest'); o = C.wpos('chest')
    for sd, T in K.table.items(): q = T[i] * (1 - f) + T[j] * f; R[sd] = (float(q[0]), o + e @ Vector(q[1:4])); K.now = getattr(K, 'now', {}); K.now[sd] = float(q[4])
    return {sd: r for sd, r in R.items() if r[0] > .01}

def straighter(own, more):
    """The elbow's bend with what is keyed on top: an elbow opened further than straight stays nearly straight, it does not bend the other way (the arm would turn over)."""
    b = own + more; m = min(10., own); return b if more >= 0 or b >= m or m <= 0 else m * math.exp((b - m) / max(m, 1.))

def pose(C, c, t, v, pad, ask, info):
    """clip.pose_frame for a clip that plays a library clip: her pose at frame t. v(channel): what is keyed on top."""
    K = c.take; me = K.me = getattr(K, 'me', None) or Body(C)
    if K.ground is None: me.feet(K)
    S = K.at(t); arm, P, B = C.arm, C.P, C.B; upd = C.upd; L = me.leg; st = K.stride
    cyc = (t // c.frames if c.loop else 0); tr = c.travel * ((t % c.frames) / c.frames) if c.loop else Vector(); gx, gy = K.go * t * K.rate * L * st if not c.loop else (0., 0.)
    H = q4(S['hips']); ch = q4(S['chest']); hd = q4(S['head']); root = Vector((S['p'][0] * L * st + v('root.x') + gx, S['p'][1] * L * st + v('root.y') + gy, S['p'][2] * L + v('root.z') - C.hip_drop(c, t))) + tr + c.travel * C.CYCLE[0]
    P['hips'].location = B['hips'].matrix_local.to_3x3().inverted() @ root; C.set_world(arm, 'hips', H); upd(); C.set_chain('hips', v('hips.turn'), v('hips.side'), v('hips.bend')); upd()
    H = C.delta('hips'); rel = H.inverted() @ ch
    for b, w in (('spine', .22), ('chest', .70), ('upperChest', 1.)): C.set_world(arm, b, H @ Quaternion().slerp(rel if rel.w >= 0 else -rel, w)); C.set_chain(b, v(b + '.turn'), v(b + '.side'), v(b + '.bend')); upd()
    U = C.delta('upperChest'); rel = ch.inverted() @ hd; rel = rel if rel.w >= 0 else -rel
    for b, w in (('neck', .27), ('head', 1.)): C.set_world(arm, b, U @ Quaternion().slerp(rel, w)); C.set_chain(b, v(b + '.turn'), v(b + '.side'), v(b + '.bend')); upd()
    for sd, (nm, g) in C.SIDES.items():
        if 'clav' + sd in S: C.set_world(arm, nm + 'Shoulder', U @ Quaternion().slerp(q4(S['clav' + sd]), .7))
        for ch_, ax in (('up', (0, -g, 0)), ('fwd', (0, 0, -g))):
            if v(f'shoulder{sd}.{ch_}'): C.rot(arm, nm + 'Shoulder', ax, v(f'shoulder{sd}.{ch_}'))
    upd(); Uc = U @ ch.inverted()                                          # what is keyed on her chest carries the arms along
    held = {}
    for sd, (nm, g) in C.SIDES.items():
        A = S['arm' + sd]; d, h, bend = Uc @ v3(A[:3]), Uc @ v3(A[3:6]), straighter(float(A[6]), v(f'elbow{sd}')); o, f = C.rest_angles(U.inverted() @ d, g)
        cu = S.get('fing' + sd)
        hands.put(C, sd, v, [(float(cu[i]) if cu is not None else 22. if i else 9.) + v(f'fingers{sd}.curl') * (1. if i else .34) + v(f'{fn.lower()}{sd}.curl') for i, fn in enumerate(C.FING)], v(f'fingers{sd}.spread'))
        Wh = Uc @ (axes(Vector(S['hand' + sd][:3]), Vector(S['hand' + sd][3:6])) @ me.hand[sd].transposed()).to_quaternion() if 'hand' + sd in S else None
        def put(rv):
            """The arm with a turn rv (a vector, degrees, as her chest sees it) on top of the clip's."""
            x = Vector(rv); r = Quaternion(U @ x.normalized(), math.radians(x.length)) if x.length > 1e-6 else Quaternion(); q = r @ d; C.set_limb('arm', sd, q, bend, hinge=(r @ h - q * (r @ h).dot(q)).normalized())
            if Wh: C.set_world(arm, nm + 'Hand', r @ Wh); upd()
        bo, bf = v(f'arm{sd}.out') + K.out, v(f'arm{sd}.fwd'); base = Vector()
        if bo or bf:                                                       # o and f are not quite this arm's own (rest_angles): what they are off by comes in with the first 8 deg of an offset: at once, the arm steps where one begins and ends
            e = U @ C.dir_of(o, f, g); w = float(sm(np.float64(math.hypot(bo, bf) / 8.))); q = Quaternion().slerp(e.rotation_difference(d), 1 - w) @ d.rotation_difference(U @ C.dir_of(o + bo, f + bf, g)); x, a_ = (U.inverted() @ q @ U).to_axis_angle(); base = Vector(x) * math.degrees(a_)
        k = ('turn', sd); e = C.curve(c, k, t); e = Vector(e) if e is not None else Vector()
        if ask: C.NEED.setdefault(k, {})[int(round(t))] = tuple(lacks(C, sd, base + e, U.inverted() @ d, g, pad, put))
        put(base + e); info['fix'][sd] = e.length
    if getattr(K, 'looking', False): K.seen = aims(C, S, K); return info      # only asked where the hands want to be
    aim = touches(C, c, K, t, v, pad) if K.own else {}                     # both arms as the clip turns them; now what they touch
    for sd, (nm, g) in C.SIDES.items():
        if sd in aim:
            q = C.delta(nm + 'Hand').copy(); w, T = aim[sd]; push = Vector(); own = max(0., min(1., 2.2 * K.now.get(sd, 0.) - 1.2)); own = own * own * (3 - 2 * own)
            if own > .01:                                                  # and her arm as it hangs when she folds her hands, not as it hung on the other one
                a0 = [C.delta(nm + b).copy() for b in ('UpperArm', 'LowerArm')]; C.set_limb('arm', sd, C.delta('upperChest') @ C.dir_of(43. + C.BODY['fold'][2], 24., g), 60., 40. * g); a1 = [C.delta(nm + b).copy() for b in ('UpperArm', 'LowerArm')]
                for b, u0, u1 in zip(('UpperArm', 'LowerArm'), a0, a1): C.set_world(arm, nm + b, u0.slerp(u1 if u0.dot(u1) >= 0 else -u1, own)); upd()
            f0 = C.delta(nm + 'LowerArm').copy(); T = C.wpos(nm + 'LowerArm', 'tail').lerp(T, w)      # on the way to a touch: the hand somewhere between, and an arm for that; two arms blended turn by turn may flip. The faintest touch is still the clip's own arm: solved for the same place it is rolled a little otherwise
            on = max(0., min(1., (w - .01) / .3)); on = on * on * (3 - 2 * on)
            def to(ask=False):                                             # the hand stays turned as it was in the room, but goes a third of the way with a forearm that now comes from elsewhere
                C.hand_to(c, sd, t, v, pad, ask, (on, T + push)); r = C.delta(nm + 'LowerArm') @ f0.inverted() @ q; C.set_world(arm, nm + 'Hand', q.slerp(r if q.dot(r) >= 0 else -r, .35)); upd()
            to()
            if ask and w > .3:                                             # fingers held as the clip holds them may meet a rounder chin: the skin of the hand says how far off it stays
                for _ in range(3):
                    deep = max(((C.hull_pen(arm.matrix_world @ P[b].matrix @ x, pressed=True), b) for b, x in C.hand_skin(sd)), key=lambda r: r[0][0], default=((-1, None), ''))[0]
                    if deep[1] is None or deep[0] <= .003: break
                    push += deep[1] * (deep[0] - .002); to()
                to('elbow'); left = C.STUCK.get(sd, 0.)
                if left > C.press(sd, 0, pad): push += C.delta('chest') @ Vector((0, -.93, .36)) * (left - .006)      # no swing of the elbow clears her: her arms are short for a belly like this, and the hand comes forward
                C.NEED.setdefault(('hand', sd), {})[int(round(t))] = tuple(C.delta('chest').inverted() @ push)
        C.hand_to(c, sd, t, v, pad, ask)
        hb, hs = v(f'hand{sd}.bend'), v(f'hand{sd}.side')
        if hb: C.rot(arm, nm + 'Hand', 'lx', -hb)
        if hs: C.rot(arm, nm + 'Hand', 'lz', hs)
        C.swing_elbow(c, sd, t)
        # the leg: the foot where it stands, in her leg lengths; her own stance for the dancer's; never in the ground
        T, qf, pole = foot(C, K, me, S, sd, gx, gy); T = T + tr + c.travel * C.CYCLE[0]; C.solve_limb_ik('leg', sd, T, None, axis=Quaternion((0, 0, 1), math.radians(v(f'knee{sd}.turn'))) @ pole); C.set_world(arm, nm + 'Foot', qf); upd(); fb = v(f'foot{sd}')
        if fb: C.rot(arm, nm + 'Foot', tuple(C.REST['fhinge' + sd]), fb)
        info.setdefault('plant', {})[sd] = S['down' + sd] > .99 and qf.to_matrix().col[2].z > .99985; info.setdefault('down', {})[sd] = S['down' + sd] > .5
    upd(); C.motion.helpers(arm); return info

def lacks(C, sd, now, d, g, pad, put):
    """The smallest turn that takes arm and hand out of her, as a vector: tried eight ways round the arm, outward ones rather."""
    put(now)
    if C.arm_pen(sd, pad, True) <= 0: return Vector()
    d = d.normalized(); a = d.cross(Vector((0, 0, 1))); a = (a if a.length > .1 else d.cross(Vector((0, 1, 0)))).normalized(); b = d.cross(a); best = None
    for i in range(8):
        x = a * math.cos(i * math.pi / 4) + b * math.sin(i * math.pi / 4); way = x.cross(d); cost = 1.6 - .6 * way.x * g - .25 * -way.y; lo, hi = 0., None
        for r in (4., 9., 16., 26., 40.):
            if best and r * cost > best[0] * 1.6: break
            put(now + x * r)
            if C.arm_pen(sd, pad, True) <= 0: hi = r; break
            lo = r
        if hi is None: continue
        for _ in range(4):
            m = (lo + hi) / 2; put(now + x * m); lo, hi = (lo, m) if C.arm_pen(sd, pad, True) <= 0 else (m, hi)
        if best is None or hi * cost < best[0]: best = (hi * cost, x * hi)
    return best[1] if best else Vector()

def foot(C, K, me, S, sd, gx=0., gy=0.):
    """Where her ankle goes: the clip's, in her leg lengths, on her own stance; the sole turned as the clip's, its lowest point on the ground when it stands and as far above it as the clip's when it does not."""
    F = S['foot' + sd]; L = me.leg; qf = q4(F[3:7]); A = S['ank' + sd]; low = float(S['low' + sd]) * L; low = .003 * math.log1p(math.exp(min(60., low / .003))) if low > -.02 else 0.; low *= 1 - sm(np.float64(S['down' + sd])); z = -min((qf @ q).z for q in C.FOOT[sd]['sole']) + low
    return Vector((A[0] + gx, A[1] + gy, z)), qf, v3(F[7:10])

def reach(C, c):
    """The drop of the hips a frame needs for her legs to reach (clip.solve_hips)."""
    K = c.take; n = c.frames + (0 if c.loop else 1); D = np.zeros(n); Lm = {sd: sum(C.REST['llen' + sd]) * .975 for sd in C.SIDES}
    for f in range(n):
        C.pose_frame(c, f); S = K.at(f); g = K.go * f * K.rate * K.me.leg * K.stride if not c.loop else (0., 0.); tr = c.travel * (f / c.frames) if c.loop else Vector()
        for sd, (nm, _) in C.SIDES.items():
            T = foot(C, K, K.me, S, sd, *g)[0] + tr; H = C.wpos(nm + 'UpperLeg'); h2 = Lm[sd] ** 2 - (H.x - T.x) ** 2 - (H.y - T.y) ** 2; top = T.z + math.sqrt(max(h2, 1e-6)); D[f] = max(D[f], (H.z - top) * float(S['down' + sd]))
    return D
