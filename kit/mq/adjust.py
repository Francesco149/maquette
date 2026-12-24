"""Small changes to one arm of a clip that is played (moves.play), over a stretch of it: `from mq.adjust import *` in moves.py, so they are moves.offset(...), moves.crook(...). What ./mq.sh vary tries out is written with these.
s: 'L' or 'R'; every sign is mirrored, so the same numbers mean the same thing on both sides. keys: [(frame, value), ...], held before and after by nothing: the change comes and goes within `ease` frames outside the first and the last key."""
import math
import numpy as np
BODY = {}                                                                    # moves.py's, set by clip.py

def _take(c, s, what='arm'):
    if c.take is None: raise TypeError('this is for a clip that is played (moves.play); a keyed one has its channels')
    return c.take.T[what + s], 1 if s == 'L' else -1
def _keys(c, keys, ease, n):
    """The keys' values at every sample of the take (n x values), eased between them, and how much they count there."""
    r = c.take.rate; ks = sorted((float(f), np.atleast_1d(np.array(v, float))) for f, v in keys); t = np.arange(n) / r; F = np.array([f for f, _ in ks]); V = np.array([v for _, v in ks]); e = lambda x: x * x * (3 - 2 * x); i = np.clip(np.searchsorted(F, t, 'right') - 1, 0, len(F) - 1); j = np.minimum(i + 1, len(F) - 1)
    x = e(np.clip((t - F[i]) / np.maximum(F[j] - F[i], 1e-9), 0, 1))[:, None]; w = e(np.clip(np.minimum((t - F[0] + ease) / ease, (F[-1] + ease - t) / ease), 0, 1)); return V[i] * (1 - x) + V[j] * x, w
def _turn(v, axis, a): return v * np.cos(a)[:, None] + np.cross(axis, v) * np.sin(a)[:, None] + axis * ((axis * v).sum(1) * (1 - np.cos(a)))[:, None]
def _unit(v): return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

def offset(c, s, keys, ease=6):
    """moves.turn with a path: offset(c, 'L', [(18, dict(elbow=0)), (26, dict(elbow=9, fwd=-2)), (40, dict(elbow=0))]). What may be added: as in moves.turn; on a played clip twist and roll do nothing (crook and wrist do that)."""
    from mq import moves
    names = sorted({k for _, d in keys for k in d}); g = 1 if s == 'L' else -1; ch = dict(out=(f'arm{s}.out', 1), fwd=(f'arm{s}.fwd', 1), elbow=(f'elbow{s}', 1), bend=(f'hand{s}.bend', 1), side=(f'hand{s}.side', g), up=(f'shoulder{s}.up', 1), reach=(f'shoulder{s}.fwd', 1), curl=(f'fingers{s}.curl', 1), x=(f'hand{s}.x', g), y=(f'hand{s}.y', 1), z=(f'hand{s}.z', 1)); l = c.layer(); ks = sorted(keys, key=lambda k: k[0])
    for n in names:
        if n not in ch: raise TypeError(f'offset() knows {sorted(ch)}, not {n}')
        k, m = ch[n]; l.key(ks[0][0] - ease, {k: 0}).key(ks[-1][0] + ease, {k: 0})
        for f, d in ks: l.key(f, {k: d.get(n, 0) * m})
    return c

def crook(c, s, keys, ease=8):
    """The elbow swung round the line from shoulder to wrist by so many degrees: the hand stays where it is (nearly: it may turn a little), the forearm rolls and what hangs from it hangs elsewhere. crook(c, 'L', [(24, -15), (43, -25), (76, -25)]).
    It shares a twist the wrist would have to do alone, and turns a sleeve's hanging corner in or out. Which sign helps depends on the pose: try both."""
    A, g = _take(c, s); v, w = _keys(c, keys, ease, len(A)); a = np.radians(v[:, 0] * w) * g; d, h, b = _unit(A[:, :3]), _unit(A[:, 3:6]), np.radians(A[:, 6]); k = BODY.get('upper', .5); lo = _turn(d, h, b); W = _unit(d * k + lo * (1 - k)); d2, h2 = _turn(d, W, a), _turn(h, W, a); A[:, :3] = d2; A[:, 3:6] = h2; return c

def wrist(c, s, keys, ease=6):
    """The hand turned about its own length by so many degrees from where the film has it: the palm looks elsewhere, the knuckles point as before."""
    H, g = _take(c, s, 'hand'); v, w = _keys(c, keys, ease, len(H)); H[:, 3:6] = _turn(H[:, 3:6], _unit(H[:, :3]), np.radians(v[:, 0] * w) * g); return c

def aim(c, s, keys, ease=6):
    """Where the knuckles point (from wrist to middle knuckle), as her chest sees it: x to her left, y back, z up. aim(c, 'R', [(21, (-.4, -.1, .9)), (27, (.4, -.1, .9))]). A film read back often points them into the camera. The palm comes along."""
    H, _ = _take(c, s, 'hand'); v, w = _keys(c, keys, ease, len(H)); d0 = _unit(H[:, :3]); d1 = _unit(d0 * (1 - w)[:, None] + _unit(v) * w[:, None]); x = np.cross(d0, d1); l = np.linalg.norm(x, axis=1); m = l > 1e-6; a = np.arctan2(l, (d0 * d1).sum(1)); H[m, 3:6] = _turn(H[m, 3:6], x[m] / l[m, None], a[m]); H[:, :3] = d1; return c

def joints(c, s, keys, ease=6):
    """The joints themselves, in the degrees the check `arm` and ./mq.sh hand CLIP FILM R arm speak of (armfacts.py), whatever the film has: roll (0 the thumb up, + the palm turned up), bend (toward the palm +), side (toward the thumb +), elbow (0 straight). joints(c, 'R', [(15, dict(roll=-75, side=-25)), (32, dict(roll=-50, side=-30, elbow=20))]). What a key does not name stays as it is; the upper arm stays."""
    from mq import armfacts as F
    A, g = _take(c, s); H, _ = _take(c, s, 'hand'); d, h, k, back = _unit(A[:, :3]), _unit(A[:, 3:6]), _unit(H[:, :3]), _unit(H[:, 3:6]); own = F.facts((d, h, _turn(d, h, np.radians(A[:, 6])), k, -back, g)); own['roll'], own['bend'] = own.pop('rolled'), own.pop('bent'); on = np.zeros(len(A), bool); names = {n for _, q in keys for n in q}
    if names - {'roll', 'bend', 'side', 'elbow'}: raise TypeError(f'joints() knows roll, bend, side, elbow, not {sorted(names - {"roll", "bend", "side", "elbow"})}')
    for n in names: v, w = _keys(c, [(f, q[n]) for f, q in keys if n in q], ease, len(A)); x = own[n] + w * (v[:, 0] - own[n]); own[n] = x; on |= w > 0
    if 'elbow' in names: A[:, 6] = own['elbow']
    l = _turn(d, h, np.radians(A[:, 6])); r, b, e = (np.radians(own[n]) for n in ('roll', 'bend', 'side')); t = np.cross(h, l) * np.cos(r)[:, None] - g * h * np.sin(r)[:, None]; p = np.cross(l, t) * g; m = np.sin(b)[:, None] * p + np.sin(e)[:, None] * t; m = m + l * np.sqrt(np.maximum(.01, 1 - (m * m).sum(1)))[:, None]; m = _unit(m)
    x = np.cross(l, m); H[on, :3] = m[on]; H[on, 3:6] = -_turn(p, _unit(x), np.arctan2(np.linalg.norm(x, axis=1), (l * m).sum(1)))[on]; return c

def other(c, s, clip, a, b, ease=6):
    """This arm, hand and shoulder from another reading (a second film of the same move, a library clip) between frames a and b, laid on this clip's own time: other(c, 'R', 'forehand2', 3, 68)."""
    n = c.take.like(clip).T; _, w = _keys(c, [(a, 1), (b, 1)], ease, len(_take(c, s)[0])); w = w[:, None]
    for k in ('arm', 'hand', 'clav'):
        x, y = c.take.T.get(k + s), n.get(k + s)
        if x is None or y is None: continue
        y = y.copy()[:len(x)]; y = np.concatenate([y, np.repeat(y[-1:], len(x) - len(y), 0)]); q = x.shape[1] == 4
        if q: y[(x * y).sum(1) < 0] *= -1
        x[:] = x * (1 - w) + y * w
        for i, j in ((0, 4),) if q else ((0, 3), (3, 6)): x[:, i:j] = _unit(x[:, i:j])
    return c

def lag(c, s, a, b, frames, ease=6):
    """This arm, hand and fingers so many frames later (negative: sooner) between frames a and b: the two sides no longer move as one."""
    from mq import moves
    n = len(_take(c, s)[0]); _, w = _keys(c, [(a, 1), (b, 1)], ease, n); at = np.clip(np.arange(n) - frames * c.take.rate * w, 0, n - 1); i = at.astype(int); j = np.minimum(i + 1, n - 1); x = at - i
    for k in ('arm', 'hand', 'fing', 'clav'):
        T = c.take.T.get(k + s)
        if T is None: continue
        q = T[j].copy()
        if k == 'clav': q[(q * T[i]).sum(1) < 0] *= -1
        T[:] = T[i] * (1 - x)[:, None] + q * x[:, None]
    for l in [c] + c.layers:
        for k, K in l.keys.items():
            if k.startswith(('shape' + s, 'fingers' + s, 'thumb' + s, 'index' + s, 'middle' + s, 'ring' + s, 'little' + s)):
                for f in [f for f in K if a <= f <= b]: K[f + frames] = K.pop(f)
    return c

def sleeve(c, s, **kw):
    """The wide sleeve of this side, for this clip: take (0-5: cloth is chance, another take falls otherwise), reach (how much longer a raised arm's sleeve grows, .18), bare (how much of a raised forearm it may bare, .35), grav, air, drag (sleeve.py CF)."""
    c.sleeves.setdefault(s, {}).update(kw); return c
