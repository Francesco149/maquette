"""Ready moves in the character's own measures: the finished clips of earlier characters, opened up as parameters. Start from one,
then make it hers: change the parameters, add a `c.layer()`, or key over it. Sizes scale with her leg (U: 1 for the first character).
  c = moves.walk('walk')      (also march, idle, jump, greet) the feet, hips, spine, head and arms of a good walk, with no tuning of contacts
Every function returns the Clip. Angles as in ANIM.md; `arm` mirrors twist, roll and side for the right arm."""
import math, os
import numpy as np
Clip = None; WS = None; BODY = {}; chan = None; ankle_up = None                                                        # set by clip.py
HANG = 34.                                                                   # the first character's: the angles below were keyed for it
def U(): return BODY['leg'] / .305
def soft_knees(): return min(1., max(.3, 1. - (BODY['leg'] - .33) / .13))      # how far she sinks at rest: a chibi's short legs stand soft, a grown woman's nearly straight

from mq.adjust import offset, crook, wrist, aim, joints, other, lag, sleeve                  # small changes to one arm of a played clip

def follow(c, head=2.6, wrists=2.2):
    """Overlap: the spine, head, arms and fingers trail the hips by fractions of a frame up to a few frames."""
    c.drag.update({'spine': .35, 'chest': .85, 'upperChest': 1.1, 'neck': head - .6, 'head': head})
    for sd, t in (('L', 0.), ('R', .6)):
        for g, d in (('arm', .9), ('elbow', 1.45), ('forearm', 1.6), ('hand', wrists), ('fingers', wrists + .4), ('thumb', wrists + .2), ('index', wrists + .1),
                     ('middle', wrists + .3), ('ring', wrists + .6), ('little', wrists + .85), ('shape', wrists + .3)): c.drag[g + sd] = d + t
    return c

def body(c, f, x=0, y=0, z=0, hip=(0, 0, 0), back=(0, 0, 0), look=(0, 0, 0)):
    """Hips moved by x y z (thousandths of her height at U 1); hip, back, look = (bend, side, turn) of the hips, the spine in all, the head in all."""
    u = U() * .001; c.key(f, root=(x * u, y * u, z * u))
    for g, w, (b, s, t) in (('hips', 1, hip), ('spine', .22, back), ('chest', .48, back), ('upperChest', .30, back), ('neck', .27, look), ('head', .73, look)):
        c.key(f, {g + '.bend': b * w, g + '.side': s * w, g + '.turn': t * w})

def arm(c, f, s, out, fwd, twist=0, elbow=20, roll=0, bend=0, side=0, curl=24, spread=4, up=0, reach=0):
    m = 1 if s == 'L' else -1; w = max(0., BODY.get('hang', HANG) - HANG); out += w * max(0., min(1., (80 - out) / 35.))      # a wider skirt: the hanging arm further out, the raised arm as keyed
    c.key(f, {f'arm{s}.out': out, f'arm{s}.fwd': fwd, f'arm{s}.twist': m * twist, f'elbow{s}': elbow, f'forearm{s}.twist': m * roll, f'hand{s}.bend': bend, f'hand{s}.side': m * side,
              f'fingers{s}.curl': curl, f'fingers{s}.spread': spread, f'thumb{s}.curl': .34 * curl + 1, f'index{s}.curl': curl * .68, f'ring{s}.curl': curl * 1.08,
              f'little{s}.curl': curl * 1.18, f'shoulder{s}.up': up, f'shoulder{s}.fwd': reach})

# Where a hand is, and the arm that goes with it, as found on finished clips: the middle of the hand (outward, up, from the chest bone), the wrist from there (outward, up), its depth, then `arm`'s angles
ARMS = np.array([(.031, -.077, .005, -.010, -.157, 43, 24, 40, 60, -20, 18, 16, 17, 5, -1, 12),        # folded before her
                 (.072, -.026, .026, .004, -.092, 58, -2, 36, 84, -20, 14, 0, 26, 4, 3, 0),             # on the belt before her, the elbow out
                 (.120, -.026, .000, -.004, -.055, 72, -8, 40, 88, -20, 12, 0, 34, 4, 3, 0),            # on her hip, the elbow well out
                 (.115, -.010, .010, -.010, -.130, 48, 26, 4, 74, -14, 4, 2, 18, 8, 3, 5),              # leaving, low and out
                 (.026, .112, -.002, -.037, -.150, 23, 32, 20, 121, -30, 4, -55, 14, 2, 5, 6),          # palms together on the chest, fingers up
                 (-.036, -.006, .030, 0., -.185, 34, 44, 30, 100, -10, 6, 0, 26, 4, 1, 8),              # across her, the hand by the other elbow
                 (-.020, .100, .022, -.020, -.185, 34, 56, 24, 112, -10, 4, 0, 26, 4, 3, 10),           # across her, higher
                 (.034, .157, -.004, -.008, -.157, 28, 50, 20, 120, 0, 10, 0, 30, 4, 3, 8),             # at the mouth
                 (.062, .150, -.004, -.050, -.155, 26, 38, 20, 122, -30, -6, -50, 6, 4, 5, 3),          # open before her chin, palms facing each other
                 (.155, .120, -.005, -.045, -.120, 40, 26, -10, 118, -60, -8, -42, 8, 9, 5, 3),         # up before her shoulder, fingers up, palm to the viewer
                 (.208, .128, -.022, -.038, -.095, 56, 22, -30, 92, -8, -16, 2, 4, 16, 11, 0),          # flung out, palm to the viewer
                 (.140, .285, -.005, -.053, -.100, 92, 14, -40, 86, -8, -10, 14, 8, 10, 12, 2),         # up beside the head, palm to the viewer
                 (.198, .255, .007, -.069, -.085, 88, 4, -48, 58, -14, -2, -20, 4, 15, 9, 0),           # up and out
                 (.185, .370, .000, -.070, -.050, 128, 0, -46, 36, -10, -4, 0, 20, 8, 16, 0),           # high above her
                 (.200, -.060, -.005, .020, -.060, 40, 6, 10, 26, -20, 4, 0, 22, 5, 0, 0)])             # hanging away from her
def hand(c, f, s, x, z, y=None, w=1., **more):
    """A hand to a place, with the arm that goes with it: x outward on its own side (below 0: across her), z up, both from the chest bone and of the middle of the hand, as ./mq.sh film says them; y its depth (forward is below 0; by itself that of the
    nearest known place). more: what is added to arm's angles: out fwd twist elbow roll bend side curl spread up reach. hand(c, 20, 'R', .14, .285, side=10). Then look (./mq.sh lab, beside) and correct which way the palm faces."""
    d = np.hypot(ARMS[:, 0] - x, ARMS[:, 1] - z); k = 1 / (d + .012) ** 3; a = (ARMS[:, 2:] * (k / k.sum())[:, None]).sum(0); g = 1 if s == 'L' else -1; n = 'out fwd twist elbow roll bend side curl spread up reach'.split(); bad = set(more) - set(n)
    if bad: raise TypeError(f'hand() knows {n}, not {sorted(bad)}')
    arm(c, f, s, *(float(v) + more.get(q, 0) for v, q in zip(a[3:], n))); c.hand_ik(s, 'chest'); S = np.array(BODY.get('joint', (.07, 0, .06))); T = np.array([x + a[0], a[2] if y is None else y, z + a[1]]); r = np.linalg.norm(T - S); L = BODY.get('arm', .2); far = .84 * L
    if r > far: T = S + (T - S) * (far + .11 * L * (1 - math.exp(-(r - far) / (.11 * L)))) / r      # a film's arms grow; hers do not, and one pulled straight whips
    c.key(f, {f'hand{s}.w': w, f'hand{s}.x': g * float(T[0]), f'hand{s}.y': float(T[1]), f'hand{s}.z': float(T[2])}); return c

SHAPE = ('fist', 'point', 'v', 'pinch', 'thumbup', 'flat', 'open', 'unfurl', 'cup', 'soft', 'grip', 'penhold', 'pinch_ball', 'palm_ball')
def shape(c, a, b, s, name, ease=6):
    """The shape of a hand from frame a to b, as solved for her own hand (mq/hands.py; all of them: ./mq.sh hands): fist, point, v, pinch (the tips of thumb and forefinger meet), thumbup, flat, open (fingers apart), unfurl (a smaller fan), cup, soft; round a thing she holds: grip (a racket, shakehand), penhold, pinch_ball, palm_ball. It closes and opens within
    `ease` frames, over whatever is keyed there; one that begins where another ends goes straight over into it."""
    if name not in SHAPE: raise TypeError(f'shape() knows {SHAPE}, not {name}')
    k = f'shape{s}.{name}'; c.key(a - ease, {k: 0} if not any(a - ease - .5 < f < a for f in c.keys.get(k, {})) else {}).key(a, {k: 1}).key(b, {k: 1}).key(b + ease, {k: 0}); return c

def turn(c, a, b, s, ease=6, **more):
    """A hand turned (or its arm moved) a little from frame a to b, on top of what is keyed: turn(c, 12, 70, 'R', roll=-40, side=10). What may be added: as in hand()."""
    g = 1 if s == 'L' else -1; n = dict(out=(f'arm{s}.out', 1), fwd=(f'arm{s}.fwd', 1), twist=(f'arm{s}.twist', g), elbow=(f'elbow{s}', 1), roll=(f'forearm{s}.twist', g), bend=(f'hand{s}.bend', 1), side=(f'hand{s}.side', g), up=(f'shoulder{s}.up', 1), reach=(f'shoulder{s}.fwd', 1), x=(f'hand{s}.x', g), y=(f'hand{s}.y', 1), z=(f'hand{s}.z', 1)); l = c.layer()
    for k, v in more.items(): ch, m = n[k]; l.key(a - ease, {ch: 0}).key(a, {ch: v * m}).key(b, {ch: v * m}).key(b + ease, {ch: 0})
    return c

def facing(c, s, keys, ease=6):
    """Which way the back of a hand looks, over a stretch of a played clip: facing(c, 'L', [(14, (0, 1, 0)), (40, (0, 1, 0)), (48, (1, 0, 0))]); x to her left, y back (so (0, 1, 0): the palm to the viewer), z up, as her chest sees it. The hand turns
    about its own length; where it is and where its fingers point stays. Before the first key and after the last the clip's own turn comes back within `ease` frames. A film shows where a hand is better than how it is rolled."""
    if c.take is None: raise TypeError('facing() is for a clip that is played (moves.play); in a keyed one use hand(..., roll=)')
    h = c.take.T['hand' + s]; r = c.take.rate; n = len(h); ks = sorted((f * r, np.array(v, float) / max(np.linalg.norm(v), 1e-9)) for f, v in keys); a, b = ks[0][0], ks[-1][0]; e = ease * r; own = h[:, 3:6].copy()
    for i in range(n):
        if i < a - e or i > b + e: continue
        v = np.array([np.interp(i, [k for k, _ in ks], [q[j] for _, q in ks]) for j in range(3)]); w = min(1., max(0., min((i - a + e) / e, (b + e - i) / e))); w = w * w * (3 - 2 * w); d = h[i, :3] / np.linalg.norm(h[i, :3]); v = v - d * (v @ d); o = own[i] - d * (own[i] @ d)      # kept in a clip: where the back of the hand looks
        if np.linalg.norm(v) < .05: continue
        v /= np.linalg.norm(v); o /= max(np.linalg.norm(o), 1e-9); t = math.atan2(np.cross(o, v) @ d, o @ v) * w; h[i, 3:6] = o * math.cos(t) + np.cross(d, o) * math.sin(t)
    h[:, 3:6] = c.take.blur(h[:, 3:6], 1.2); h[:, 3:6] /= np.maximum(np.linalg.norm(h[:, 3:6], axis=1, keepdims=True), 1e-9); return c

def through(c, s, frames):
    """One arm of a played clip goes only through its poses at these frames, on a smooth line from each to the next: through(c, 'L', [0, 30, 40, 60]). For the arm that does not act: a film knows little of how far before her chest a free hand is, and
    what it does between two good poses is often a guess. Pick the poses that read (./mq.sh beside), leave out the ones inside her."""
    if c.take is None: raise TypeError('through() is for a clip that is played (moves.play)')
    K = sorted(set(float(f) for f in frames)); r = c.take.rate; n = c.take.n; at = np.clip(np.array(K) * r, 0, n - 1); u = np.interp(np.arange(n), at, np.arange(len(K))); i = np.minimum(u.astype(int), len(K) - 2); w = u - i; w = w * w * (3 - 2 * w)
    for k in ('arm', 'hand', 'clav', 'fing', 'touch'):
        v = c.take.T.get(k + s)
        if v is None: continue
        P = np.stack([v[int(round(f))] for f in at]); x = P[i] + (P[i + 1] - P[i]) * w[:, None]
        for a_, b_ in {4: ((0, 4),), 6: ((0, 3), (3, 6)), 7: ((0, 3), (3, 6))}.get(v.shape[1], ()): x[:, a_:b_] /= np.maximum(np.linalg.norm(x[:, a_:b_], axis=1, keepdims=True), 1e-9)
        v[:] = c.take.blur(x, 1.5)
    if 'pair' in c.take.T and c.take.T['pair'] is not None: c.take.T['pair'][:, 3] = 0
    return c

def cut(c, a, b, *what):
    """Takes the keys between frames a and b off the channels that begin with `what` ('handR', 'armR', 'face.'; none: all of them): for a stretch to key anew."""
    for k, K in c.keys.items():
        if not what or k.startswith(tuple(what)):
            for f in [f for f in K if a < f < b]: del K[f]
    return c

def breathe(c, k=1.):
    """Where a played clip stands she breathes, and her weight goes slowly from one foot to the other: chest, then shoulders, then head and elbows, as large as a professional's idle, and nothing where she acts. Whole breaths to a loop."""
    from mq.library import pace, sm
    K = c.take; n = c.frames; s = pace(K.T) * K.rate; w = 1 - sm((K.blur(np.r_[s, s[-1:]][:, None], 4.)[:, 0] - 6.) / 14.); w = np.interp(np.arange(n + 1) * K.rate, np.arange(len(w) + 1), np.r_[w, w[0] if c.loop else w[-1]])
    if w.max() < .1: return c
    A = 2 * math.pi * max(1, round(n / 84)) / n; B = 2 * math.pi * max(1, round(n / 170)) / n; l = c.layer('breath'); full = 1 - .35 * min(1., max(0., (BODY['leg'] - .33) / .13))      # a grown figure: smaller
    for f in list(range(0, n, 3)) + ([] if c.loop else [n]):
        a, b, g = A * f, B * f, k * full * float(w[f]); l.key(f, {'chest.bend': -2.2 * g * math.sin(a), 'upperChest.bend': -1.1 * g * math.sin(a - .3), 'root.z': -.0035 * g * (1 - math.sin(a - .2)) * .7, 'root.x': .006 * g * math.sin(b), 'hips.side': 1.3 * g * math.sin(b), 'chest.side': -1.1 * g * math.sin(b - .3),
            'head.bend': 1.8 * g * math.sin(a - .8), 'head.side': 1.7 * g * math.sin(b - .8), **{ch + sd: q * g * math.sin(a - d - (.35 if sd == 'R' else 0)) for sd in 'LR' for ch, q, d in (('elbow', 2.2, .9),)}, **{f'shoulder{sd}.up': 2.4 * g * math.sin(a - .4 - (.2 if sd == 'R' else 0)) for sd in 'LR'}})
    return c

def play(name, clip=None, frames=None, speed=1., amount=1., stride=1., out=None, stance=1., carriage=None, mirror=False, start=0, end=None, blink=True, happy=.15, ws=None, time=None, whole=False, breath=1.):
    """Motion made by people, on her (mq/library.py; what there is: ./mq.sh library). play('talk', 'idle_talking'). speed or frames: its time; amount: larger or smaller about its mean pose; stride: of the steps; out: the arms further
    from the body (deg; by itself 7 in wide sleeves); stance: how wide she stands; carriage: how far she holds herself as herself (1) or as the one who made it (0; by itself .85, and 0 for a clip kept from one of ours, whose stance is hers already); start, end: a part of a one-shot; time=[(0, 0), (12, 40), (17, 52), (50, 154)]: frame here, frame there, a curve through them: a stroke filmed slowly, played at its real pace. A film's dead end is cut off (whole=True: it is not), and where she stands she breathes (breath: how much). Then make it hers: every channel keyed on it is an offset, hand_ik and the face as always."""
    from mq import library
    like = lambda n: library.Take(library.find(n, ws or WS or '.'), frames, speed, amount, mirror, start, end, time, whole); K = like(clip or name); K.like = like; L = BODY['leg']; step = math.hypot(*K.go) * K.n / 2.
    K.carry((0. if K.own else .85) if carriage is None else carriage); K.stride = stride * (min(1., .205 / L / max(step, 1e-6)) if BODY.get('hem', .3) < .1 and step > 0 else 1.); K.out, K.stance = (7. if BODY.get('wide') and not K.own else 0.) if out is None else out, stance      # a floor-length skirt has only so much cloth
    c = Clip(name, K.frames, loop=K.loop, travel=(K.go[0] * K.n * L * K.stride, K.go[1] * K.n * L * K.stride, 0) if K.loop else (0, 0, 0)); c.take = K; n = K.frames
    if K.face:                                                           # a clip of ours brings its face
        for f in range(n + (0 if K.loop else 1)): x = f * K.rate; c.key(f, {'face.' + k: float(np.interp(x, np.arange(len(a)), a)) for k, a in K.face.items()})
        if K.film and breath: breathe(c, breath)
        return c
    c.key(0, {'face.happy': happy})
    if blink:
        for t in ([n * .62] if n < 100 else [n * .31, n * .78]):
            for d, b in ((-2, 0), (0, 1), (1, 1), (4, 0)): c.key(t + d, {'face.blink': b})
    return c

def walk(name='walk', frames=34, step=.75, bounce=.9, sway=.7, twist=2., lean=1.5, narrow=.12, out=27., swing=.65, elbow=1., head=.25, strike=20., off=36., lift=.15, toe_out=4., face=.2):
    """Two steps. step: step length in leg lengths; out: how far the upper arms hang from the body; swing: how far they swing;
    In a professional's measure: long calm steps, the pelvis turning 15 to 18 degrees, the head almost still, small arms (short quick steps under a wobbling head and big arms read as a wind-up toy).
    narrow: how far the feet come toward the middle line (0..1); lift: of the swinging foot, in leg lengths."""
    L = BODY['leg']; st = step * L; st = min(st, .235) if BODY.get('hem', .3) < .1 else st      # a floor-length skirt has only so much cloth, however long the legs
    H = frames / 2; c = Clip(name, frames, loop=True, travel=(0, -2 * st, 0)); follow(c, 3.2, 2.4); e = lambda x: x * H / 14.
    for s, i, j in (('L', 0, 1), ('R', H, -1)):
        c.plant(s, i, i + e(17.2), at=(-j * narrow * BODY['ankle'], -st * i / H - st * .50), yaw=j * toe_out, strike=strike, off=off, roll=(e(3.2), e(5.5)), lift=lift * L, out=.08 * L)
        u = bounce
        dp = 1 + .12 * j                                                  # the second step lands a little lighter
        body(c, i, 1 * j * sway, 0, -20 * u - 2, (1, .3 * j * sway, -4 * j * twist), (lean + 1, 1 * j * sway, 8 * j * twist), (-2 * head, 1.6 * j * sway, -3 * j * twist))
        body(c, i + e(3), 13 * j * sway, 0, -32 * u * dp, (2, 2.2 * j * sway, -3 * j * twist), (lean + 4.5, 1.6 * j * sway, 7 * j * twist), (1.5 * head, 1.6 * j * sway, -3.4 * j * twist))
        body(c, i + e(7.4), 20 * j * sway, 0, -6 * u, (0, 2.6 * j * sway, 0), (lean - 1.5, -2.6 * j * sway, 0), (-2.4 * head, -2.4 * j * sway, 0))
        body(c, i + e(10.4), 12 * j * sway, 0, 4 * u, (0, 1.2 * j * sway, 2.6 * j * twist), (lean - .5, -1.2 * j * sway, -5 * j * twist), (-4.2 * head, -1 * j * sway, 2 * j * twist))
        o = out; w = swing * (1 if j > 0 else .9); el = elbow; h = 1 if j > 0 else .82     # this side's arm is back when this side's foot lands, forward half a cycle later; never twins
        for d, a in ((0, (o + 2, -17 * w, -12, 9 * el, 6, -3, 6, 15, 6, -1.5, -4)), (e(2.6), (o + 3, -20 * w, -14, 7 * el, 7, -9, 8, 13, 7, -2, -5)),
                     (e(5.5), (o + 1, -12 * w, -8, 14 * el, 4, 12 * h, 6, 26, 5, -1, -2)), (e(9), (o - 1, 6 * w, 4, 27 * el, -2, 16 * h, 3, 33, 4, .5, 1)),
                     (e(13.6), (o - 2, 24 * w, 16, 42 * el, -9, 2, -3, 24, 5, 2, 4)), (e(16.4), (o - 1, 28 * w, 18, 44 * el, -11, -12 * h, -6, 14, 8, 2, 5)),
                     (e(20), (o, 17 * w, 11, 34 * el, -7, -15 * h, -4, 17, 7, 1, 2)), (e(24), (o + 1, -2 * w, -2, 19 * el, 0, -8, 2, 22, 5, -.5, -1))):
            arm(c, (i + d) % frames, s, *a)
    for f, h in ((0, face), (.3, face * 1.4), (.65, face * 1.1)): c.key(f * frames, {'face.happy': h})
    return c

def march(name='march', frames=26, step=.57, bounce=1., sway=1., twist=1., out=47., swing=1., head=1., lift=.17, apart=.092, face=.25):
    """The big walk: a proud, bouncy step with the arms held wide and swinging, knees high, the chest turning against the hips (the first character's
    first walk). For a cheerful or cocky character, a parade, a small child's walk; `walk` is the everyday one.
    apart: how far each foot stands outside its rest place, in leg lengths."""
    L = BODY['leg']; st = step * L; H = frames / 2; c = Clip(name, frames, loop=True, travel=(0, -2 * st, 0)); follow(c, 3.85, 2.45); e = lambda x: x * H / 13.; u = bounce
    for s, i, j in (('L', 0, 1), ('R', H, -1)):
        c.plant(s, i + e(.4), i + e(14.6), at=(j * apart * L, -st * i / H - st * .58), yaw=j * 3, strike=9, off=28, roll=(e(2.4), e(5)), lift=lift * L, out=.02 * L, drop=24)
        body(c, i, 0, 0, -21 * u, (0, 0, -4 * j * twist), (5, 1 * j, 13 * j * twist), (-5.2 * head, 2 * j * sway, 4 * j * twist))
        body(c, i + e(2.6), 13 * j * sway, 1, (-31 + 1.5 * j) * u, (0, 1.3 * j * sway, -3 * j * twist), (7, 1.7 * j, 10 * j * twist), (-2.7 * head, 2 * j * sway, 4.4 * j * twist))
        body(c, i + e(7), 20.8 * j * sway, -1, (-5.2 - .5 * j) * u, (0, 1.65 * j * sway, 0), (1.2, 2.35 * j, -1 * j * twist), (-2.8 * head, -3.6 * j * sway, -.4 * j * twist))
        body(c, i + e(10.8), 11 * j * sway, -.5, (-10.65 - 1.15 * j) * u, (0, .6 * j * sway, 3 * j * twist), (3, 1.4 * j, -11 * j * twist), (-5.5 * head, -2.3 * j * sway, -4.2 * j * twist))
        o, w = out - 47., swing
        for d, a in ((-.85, (46 + o, -12.8 * w, -42, 2, 30, -1, 7, 17, 6, -4, -4)), (2.1, (47 + o, -5 * w, -31, 4, 24, 4, 10, 19, 6, -2, -3)), (6.6, (49.5 + o, 10 * w, 14, 20, -13, 1, 5, 23, 4, -.9, 0)),
                     (12.8, (47 + o, (39 + 2 * j) * w, 14, 42 + j, -13, 9, -7, 29 + j, 3, 4, 5)), (18.2, (49 + o, 16 * w, 22, 32, -18, 9, -3, 23, 4, 3, 2)), (22, (47 + o, -4 * w, -14, 12, 13, 1, 1, 20, 5, -3, -3))):
            arm(c, (i + e(d)) % frames, s, *a)
    for f, h, aa in ((0, 1., .13), (4, 1.28, .09), (9, .72, .18), (17, 1.4, .12), (22, .88, .21)): c.key(f * frames / 26., {'face.happy': h * face, 'face.aa': aa})
    return c

def fold(c, f, w=1., dy=0., dz=0., sides='LR'):
    """Hands folded low on the sash, the left over the right one's wrist, fingers down and in, the arms a soft V (high and level they make a box, and read as held): the wrists solved to it. w: how much (0: the keyed arms), dy forward (-), dz up. Where her
    clothes leave no room for it (BODY['fold'] is None) the keyed arms stay."""
    if BODY.get('fold', 0) is None: w = 0.
    _, y, z = BODY.get('sash', (.035, -.08, -.02)); h = BODY.get('hand', .08); fy, fz, _ = BODY.get('fold') or (0, 0, 0); y = min(y, BODY.get('lap', y)) + fy; z += fz
    for s, x, fw, up in (('L', .45, -.30, -.80), ('R', -.62, -.02, -.90)):
        if s in sides: c.hand_ik(s, 'chest'); c.key(f, {f'hand{s}.w': w, f'hand{s}.x': x * h, f'hand{s}.y': y + h * fw + dy, f'hand{s}.z': z + h * up + dz})

FOLD = (43, 24, 40, 60, -20, 18, 16, 17, 5, -1, 12)                                # the arms of a hand folded on the sash (`arm`'s order): the elbows low and soft
HANG_ = dict(L=(39, 7, 38, 32, -32, 9, -1, 24, 4, 0, 0), R=(40, 3, 40, 28, -34, 8, -2, 26, 4, 0, 0))
def rest(s, a):
    """An arm at the fold or close to it, as keyed; beside a skirt too wide to fold hands before, it hangs."""
    if BODY.get('fold', 0) is not None: return a
    h = HANG_[s]; return (min(h[0], BODY.get('hangs', {}).get(s, BODY['hang']) + 2.), h[1] - 5, h[2], 20) + h[4:] if BODY.get('yield') else h      # clothes that give way (yield_.py) let it hang as near as her body does

STAND = dict(x=12, hip=(0, 2.6, -2), back=(1.5, -5, 4), look=(1, 5.4, 2))      # nobody stands like a figurine: the weight on one leg, the shoulders the other way, the head a little to the side
def settle(c, f, look=STAND['look'], happy=.17):
    """The resting stance the idle and both one-shots start and end in: hands folded on the sash (or hanging, beside a very wide skirt), the weight on her left leg, head a little tilted."""
    body(c, f, STAND['x'], 0, -9 * soft_knees(), STAND['hip'], STAND['back'], look); fold(c, f)
    for s in 'LR': arm(c, f, s, *rest(s, (FOLD[0] + (BODY.get('fold') or (0, 0, 0))[2],) + FOLD[1:]))
    c.key(f, {'face.happy': happy})

def idle(name='idle', frames=None, breath=1., shift=1., gesture='look', tilt=1., happy=.17, dart=1.):
    """Standing with folded hands: two even breaths, a shade of weight from one foot to the other and back, and one gesture of head and eyes; hands at rest stay at rest. Small: the idles of a professional
    chibi move the hips by 3 to 5 thousandths of her height, the head by 1 to 4, the hands by 4 to 9, in one slow even wave; hair and cloth move most. A loop. gesture: 'look' (the eyes find something on her left, the head follows), 'doze' (the lids sink, the head nods, she catches herself and looks round whether anybody saw), 'none'."""
    n = frames or dict(look=120, doze=156).get(gesture, 96); T = lambda x: x * n; c = Clip(name, n, loop=True); follow(c, 2.4, 2.4); c.stand(); w = shift; g = gesture; settle(c, 0, happy=happy); d = dart; L = {}
    if g == 'doze': L = {.10: (0, 3, 1), .20: (4, 4.5, 0), .255: (3, 4, 0), .37: (13, 8 * tilt, -1), .47: (17, 9.5 * tilt, -2), .495: (17.5, 9.5 * tilt, -2), .535: (-5.5, 2, 1), .575: (-2, 1, 0), .64: (-2.6, 1, -1), .71: (-1, -4 * tilt, -13), .79: (-.4, -4.5 * tilt, -13.5), .88: (-1.6, .5, -2)}
    if g == 'look': L = {.10: (-1.6, 3, 1), .17: (-1.2, 2, 1.4), .27: (1, 8 * tilt, 12), .41: (2.4, 8.6 * tilt, 11), .53: (1.6, 3, 2), .68: (-2, -3.4, -4), .84: (-.6, -1, -1)}
    if g == 'none': L = {.2: (-1.6, 3.4, 2), .45: (.6, 1, -1), .7: (-1.6, -2.4, -2)}
    at = lambda q, t: next(((1 - u) * a + u * b for (t0, a), (t1, b) in zip(q, q[1:]) if t0 <= t <= t1 for u in [(t - t0) / (t1 - t0)]), 0.)
    for t in sorted({*L, .22, .40, .56, .72, .88}):                        # the weight, under whatever the head does
        x = at(((0, 0), (.22, 4.5), (.40, 4), (.56, -1), (.72, -4.5), (.88, -3), (1, 0)), t) * w; z = at(((0, -9), (.22, -9.6), (.40, -9.8), (.50, -10.4), (.56, -10.3), (.72, -9.6), (1, -9)), t); look = L.get(t)
        if look is None: ks = sorted({0: STAND['look'], 1: STAND['look'], **L}.items()); look = tuple(at([(k, v[i]) for k, v in ks], t) for i in range(3))
        nod = 3.2 * at(((0, 0), (.2, 0), (.37, .7), (.49, 1), (.535, -.7), (.6, 0), (1, 0)), t) if g == 'doze' else 0.; hp, bk = STAND['hip'], STAND['back']; body(c, T(t), STAND['x'] + x, 0, (z - .6 * max(0., nod)) * soft_knees(), (0, hp[1] + x * .16, hp[2] + x * .1), (bk[0] + nod, bk[1] - x * .28, bk[2] - x * .1 + (look[2] - STAND['look'][2]) * .22), look)
    l = c.layer('breath'); P = n / 2.; b = breath                           # one even wave a breath, in a little quicker than out; the hands ride on it
    for i in range(2):
        for t, v in ((0, 0), (.11, .16), (.22, .54), (.33, .88), (.44, 1), (.58, .84), (.72, .48), (.86, .14)): l.key((i + t) * P, {'chest.bend': -2.6 * b * v, 'upperChest.bend': -2. * b * v, 'neck.bend': 2.4 * b * v, 'shoulderL.up': 3.4 * b * v, 'shoulderR.up': 3.1 * b * v, 'root.z': .0025 * b * v * U(), 'handL.z': .003 * b * v * U(), 'handR.z': .003 * b * v * U(), 'handL.y': -.002 * b * v * U(), 'fingersL.curl': -4 * b * v, 'fingersR.curl': -3 * b * v})
    if g == 'doze':                                                        # the fold loosens as she sinks, and grips when she wakes
        l = c.layer('grip')
        for t, v, z in ((0, 0, 0), (.22, 0, 0), (.40, -6, -.004), (.505, -8, -.006), (.545, 9, .002), (.60, 5, .001), (.68, 0, 0), (1, 0, 0)): l.key(T(t), {'fingersL.curl': v, 'fingersR.curl': .8 * v, 'thumbL.curl': .7 * v, 'handL.z': z * U(), 'handR.z': .8 * z * U(), 'shoulderL.up': .4 * v, 'shoulderR.up': .4 * v})
    F = [(0, {'blink': 0, 'happy': happy, 'lookLeft': 0, 'lookRight': 0, 'lookUp': 0, 'lookDown': 0, 'surprised': 0, 'oh': 0})]; wink = lambda t, s=1.: [(t - 1.6 / n, {'blink': 0}), (t, {'blink': 1}), (t + 1.2 * s / n, {'blink': 1}), (t + 3.6 * s / n, {'blink': 0})]
    if g == 'doze':
        F += [(.06, {'blink': .06, 'happy': happy}), (.19, {'blink': .5, 'lookDown': .3, 'happy': .05}), (.255, {'blink': .28, 'lookDown': .2}), (.34, {'blink': 1, 'lookDown': .3, 'happy': 0}), (.50, {'blink': 1, 'lookDown': .2, 'surprised': 0, 'oh': 0}), (.525, {'blink': 0, 'lookDown': 0, 'surprised': .5, 'oh': .22}), (.575, {'surprised': .3, 'oh': .08}), (.63, {'surprised': 0, 'oh': 0, 'happy': .04})]
        F += wink(.60) + wink(.645) + [(.665, {'lookRight': 0}), (.685, {'lookRight': .9 * d}), (.75, {'lookRight': .8 * d, 'happy': .06}), (.80, {'lookRight': .55 * d}), (.845, {'lookRight': 0, 'happy': happy * 1.5})] + wink(.83, 2.)
    else:
        if g == 'look': F += [(.14, {'lookLeft': 0, 'lookUp': 0}), (.157, {'lookLeft': .95 * d, 'lookUp': .25 * d}), (.22, {'lookLeft': .9 * d, 'lookUp': .25 * d}), (.30, {'lookLeft': .4 * d, 'lookUp': 0, 'happy': happy * 1.9}), (.43, {'lookLeft': .35 * d, 'happy': happy * 1.8}), (.49, {'lookLeft': 0})] + wink(.47, 1.6)
        F += wink(.82)
    for t, ch in F: c.key(T(t), {'face.' + q: v for q, v in ch.items()})
    return c

def jump(name='jump', frames=45, height=1., squash=1., tuck=1., arms=1., land=None, reach=18.):
    """land: the frame the feet meet the floor (None: when her hips have come down to where her legs reach it). In place, standing to standing: coil with the arms swept back, push through the toes, float with one knee up, land on the balls of the feet, sink, recoil."""
    k = frames / 45.; c = Clip(name, frames); follow(c, 2.7, 1.8); c.spring('skirt', stiff=.5, damp=.36, grav=.64, limit=25); c.spring('sleeve', stiff=.075, damp=.14, grav=.85, limit=55); h = height; q = squash * min(1., max(.45, BODY.get('hem', .3) / .078 / U())); K = lambda f: f * k      # a floor-length skirt lets her crouch as deep as its hem is high
    for f in (0, 1, 42, 45): settle(c, K(f))
    for q_ in 'wxyz': [c.keys[f'hand{s_}.{q_}'].pop(float(K(1)), None) for s_ in 'LR']          # the hands are already leaving the sash at frame 1
    ZK = ((12.8, 13), (15, 92 * h), (19.8, 146 * h), (22.6, 130 * h), (25.4, 74 * h), (27.6, 12), (29.4, -34 * q), (31.8, -66 * q))
    if land is None:                                                       # the moment the falling hips are a nearly straight leg above the pointed foot
        t = Clip('_land', 60); [t.key(f, {'z': z * .001 * U()}) for f, z in ZK]; land = 24.
        while land < 29. and BODY['hip'] + chan(t, 'z', land) - ankle_up(-26) > .94 * BODY['leg']: land += .1
        from sys import modules
        for m in ('__main__', 'mq.clip'): getattr(modules.get(m), 'CLIPS', {}).pop('_land', None)
    for s, j in (('L', 1), ('R', -1)):
        c.plant(s, 0, K(12.4), off=36, roll=(0, K(6.4))); c.plant(s, K(land), frames + 1, strike=-26, roll=(K(5), 0))
        for f, a in ((11, (4, 8, -20)), (12.4, (9, 25, -36)), (13.4, (7, 20, -38)), (15.4, (7, 19, -33)), (18.2, (25 + 10 * j * tuck, 55 + 12 * j * tuck, -18 + 8 * j)), (21, (36 + 14 * j * tuck, 76 + 14 * j * tuck, -12 + 12 * j)), (23.4, (29 + 9 * j * tuck, 60 + 9 * j * tuck, -12 + 6 * j)),
                     (25.4, (11 + 3 * j, 24 + 3 * j, -25)), (land, (8, reach, -26)), (31, (10, 20, 0))):
            c.key(K(f), {f'leg{s}.fwd': a[0], f'knee{s}': a[1], f'foot{s}': a[2], f'leg{s}.out': BODY['legL'][0] + (2.4 + 1.4 * (j > 0)) * min(1., max(0., (f - 13) / 5.)) * min(1., max(0., (26.5 - f) / 4.))})
    c.air(K(12.4), K(land), K(5.5))
    for f, x, y, z, hip, back, look in (
        (2.8, -1, 1, -2, (0, 0, 0), (-2.4, 0, 0), (-3, 4, 3)), (6, 1, 10, -26 * q, (3, -2, -1), (9, .5, 4), (5, 3, 2)), (8.8, 2, 18, -56 * q, (7, -2, 0), (17, -1, 6), (-3, 4, 0)), (10.3, 1, 13, -33 * q, (4, -1.5, -1), (11, -1, 5), (-1, 4, 0)),
        (11.6, 0, 6, -9, (0, -1, -1), (3, 0, 5), (2, 3, 1)), (12.8, 0, 2, 13, (-2, 0, -1), (-3, 0, 6), (1, 2, 3)), (15, 2, -3, 92 * h, (-2, .6, 3), (-5, 1, 14), (-6, 1, 8)), (19.8, 4, -7, 146 * h, (0, 1, 4), (0, .5, 24), (-5, -2, 15)), (22.6, 3, -6, 130 * h, (1, .8, 2), (3, 1, 22), (-3, 2, 14)),
        (25.4, 1, -4, 74 * h, (0, 0, -1), (4, 2, 14), (1, 2, 9)), (27.6, 0, -1, 12, (0, 0, 0), (4, 1, 5), (2, 1, 2)), (29.4, -1, 12, -34 * q, (4, 2, 0), (16, -1, -3), (3, -2, 2)), (31.8, 0, 20, -66 * q, (9, 2, 0), (20, 0, -7), (6, -5, 5)), (33.2, -1, 19, -60 * q, (8, 2.2, 0), (19, -1, -7), (8, -4, 5)),
        (35.2, -2, 12, -34 * q, (4, 2.4, 1), (11, -2, -5), (5, -2, 4)), (37.6, -2, -3, 4, (-1, 0, -1), (-4.5, -2, 2), (-7, 5, 1)), (40.6, -1, 0, -10, (.6, 0, 0), (3.4, -1.4, 2), (1.2, 4, 2))): body(c, K(f), x, y, z, hip, back, look)
    A = lambda f, s, *a: arm(c, K(f), s, *a); m = arms; fold(c, K(5.2), 0., dy=-.05, sides='L'); fold(c, K(5), 0., dy=-.05, sides='R'); fold(c, K(33.4), 0., dy=-.05, sides='L'); fold(c, K(34.6), 0., dy=-.05, sides='R'); fold(c, K(45))
    # the arms trail the body: swept back in the coil, low on the way up, they float to the top as she falls, and sink after she has landed
    for f, a in ((2.4, rest('L', (43, 23, 38, 57, -24, 14, 10, 18, 5, 1.6, 4))), (4.6, (42, 14, 22, 48, -24, 0, 4, 20, 5, 1.4, 1)), (6.6, (49, -14, 6, 34, -18, -12, 6, 24, 4, 0, -5)), (8.8, (52, -38 * m, -12, 24, -12, -20, 10, 30, 3, -1, -9)), (10.8, (51, -24 * m, -14, 26, -8, 4, 8, 28, 4, 0, -5)), (13, (48, 2, -8, 38, -8, 22, 4, 22, 6, 1, 1)),
                 (15.6, (55, 13, -12, 46, -10, 24, 2, 18, 7, 3, 3)), (18.4, (67, 14, -20, 48, -12, 16, 2, 13, 9, 5, 3)), (21.2, (81, 9, -30, 45, -12, 2, 2, 8, 11, 7, 2)), (24, (93, 5, -38, 40, -10, -12, 0, 6, 12, 8, 1)), (26.4, (95, 6, -34, 36, -10, -19, -2, 8, 11, 7, 1)), (29.2, (82, 11, -18, 37, -14, -8, -2, 18, 7, 4, 3)),
                 (32.8, (62, 19, 10, 43, -18, 12, 4, 28, 4, 1, 3)), (36.4, (46, 25, 29, 55, -24, 18, 8, 24, 4, 1, 4)), (40, rest('L', (43, 24, 38, 59, -22, 20, 14, 18, 5, .4, 4)))): A(f, 'L', *a)
    for f, a in ((2.8, rest('R', (43, 22, 37, 56, -24, 14, 10, 18, 5, 1.4, 4))), (5, (43, 8, 18, 42, -20, -2, 5, 22, 4, 1, 0)), (7, (49, -22, 2, 26, -12, -14, 8, 27, 3, -1, -6)), (9, (51, -42 * m, -10, 18, -6, -20, 11, 32, 2, -1, -9)), (11, (51, -22 * m, -10, 26, -6, 2, 8, 28, 3, 0, -4)), (13.4, (49, 8, -6, 42, -10, 20, 4, 22, 6, 2, 2)),
                 (16, (59, 20, -12, 50, -14, 22, 2, 16, 7, 4, 4)), (18.9, (74, 21, -20, 49, -14, 12, 3, 11, 9, 6, 4)), (21.8, (88, 16, -28, 43, -12, -4, 5, 6, 11, 8, 3)), (24.6, (100, 13, -31, 38, -12, -16, 5, 5, 12, 9, 2)), (27, (99, 15, -26, 36, -14, -18, 2, 10, 10, 6, 3)), (29.8, (84, 19, -8, 38, -16, -6, 2, 20, 6, 3, 4)),
                 (33.6, (62, 22, 16, 45, -20, 14, 4, 28, 3, 1, 3)), (37, (46, 27, 31, 57, -24, 18, 9, 24, 4, 1, 4)), (40, rest('R', (43, 24, 38, 59, -22, 20, 14, 18, 5, .2, 4)))): A(f, 'R', *a)
    for f, hp, b, sp, aa, o in ((3, .13, 0, .2, 0, .16), (6, 0, .12, 0, 0, .06), (8, 0, 1, 0, 0, 0), (10.2, 0, 1, 0, 0, 0), (12.8, 0, 0, .45, .12, .4), (16, .2, 0, .1, .5, .12), (19, .5, 0, 0, .6, 0), (23, .55, 0, 0, .46, 0), (26, .3, 0, 0, .27, 0), (28.4, .1, .1, 0, .1, 0), (30, 0, 1, 0, .04, 0), (32.6, 0, 1, 0, 0, 0), (35.4, .3, 0, 0, 0, 0), (38.5, .42, 0, 0, .12, 0), (43, .17, 0, 0, 0, 0)):
        c.key(K(f), {'face.happy': hp, 'face.blink': b, 'face.surprised': sp, 'face.aa': aa, 'face.oh': o})
    return c

def greet(name='greet', frames=72, size=1., waves=3, bow=1., tilt=1.):
    """She sees you on her left, lifts the right hand beside her face, waves in a loose oval (the wrist leads, the fingertips trail), closes her eyes in a smile with a little bow."""
    k = frames / 72.; c = Clip(name, frames); follow(c, 3, 2.3); c.stand(); K = lambda f: f * k; c.spring('sleeve', stiff=.08, damp=.14, grav=.85, limit=55)
    for f in (0, 1, 69, 72): settle(c, K(f))
    for f, x, y, z, hip, back, look in (
        (5.5, 5, 7, -21, (2, 1.3, 1), (7, -2, -3), (1, 5, 7)), (10, 10, 0, -4, (0, -.5, 1), (-2, 4.5, 7), (-4, 4, 8)), (14, 16, -2, -1, (0, 0, 2), (-3, 6.4, 12), (-7, 4 * tilt, 6)), (19, 17, -3, -5, (0, 0, 2), (.6, 6, 12), (-3, 9 * tilt, 5)),
        (26, 12, -5, -10, (0, -.5, 0), (3.4, 4, 11), (-1, 3, 7)), (33, 16, -3, -3.6, (0, -.2, 2), (-1.4, 5.8, 13), (-6, 8 * tilt, 5)), (39, 13, -4, -8, (0, -.3, 1), (2, 4.8, 11), (-3, 4, 7)), (45.5, 17, -3, -4.2, (0, -.3, 2), (0, 5.8, 12), (-6, 7 * tilt, 6)),
        (50, 14, -1, -8, (1, 0, 1), (4, 4.6, 10), (-1, 4, 6)), (54.5, 7, 5, -19 * bow, (3 * bow, .8, 0), (11 * bow, 3, 8), (6 * bow, -2, 5)), (57.4, 5, 5, -18 * bow, (2.6 * bow, .8, 0), (10 * bow, 2.4, 7), (6.6 * bow, -3.4, 5)), (60.5, 0, 2, -9, (1, .6, 0), (4, .6, 4), (2, -2, 3)), (63, -5, -2, -2, (0, .6, 0), (-1.5, -1.6, 2), (-4, 2, 2)), (66.5, -2, 0, -6, (0, .2, 0), (2, -.4, 1), (-1.6, 3, 1))): body(c, K(f), x, y, z, hip, back, look)
    fold(c, K(6), sides='L'); fold(c, K(14), 0., dy=-.03, sides='L'); fold(c, K(45), 0., dy=-.03, sides='L'); fold(c, K(54), sides='L'); fold(c, K(5.4), 0., dy=-.05, sides='R'); fold(c, K(58), 0., dy=-.05, sides='R'); fold(c, K(69), sides='R'); L = lambda f, *a: arm(c, K(f), 'L', *a); R = lambda f, *a: arm(c, K(f), 'R', *a); g = size
    for f, a in ((5, rest('L', (43, 24, 40, 60, -21, 19, 15, 20, 4, .4, 4))), (12, (45, 24, 35, 52, -28, 0, 4, 18, 5, 3, 2)), (20, (46, 16, 32, 34, -12, 4, 2, 16, 6, 1.5, 0)), (32, (43, 12, 38, 29, -20, 12, -3, 26, 4, .4, 1)), (43, (40, 19, 41, 40, -10, 7, -1, 24, 4, 1, 2)), (52, rest('L', (43, 24, 39, 59, -21, 14, 13, 17, 5, .6, 4))),
                 (57, rest('L', (43, 24, 40, 60, -20, 20, 16, 20, 4, .4, 4))), (63, rest('L', (43, 24, 40, 60, -20, 17, 16, 15, 5, -.4, 4)))): L(f, *a)                     # the other arm: one long settling arc, back to the sash before the wave ends
    R(3.6, *rest('R', (43, 20, 34, 52, -22, 20, 13, 24, 4, .2, 4))); R(6.6, 52, 14, 8, 32, -18, 22, 6, 36, 2, 1, 4); R(9.4, 70, 28, -13, 52, -12, 16, 12, 28, 5, 4, 5); R(12.8, 95, 12, -38, 50, -10, -2, 5, 12, 9, 8, 2)
    hi, lo = (104, 3, -50, 44, -9, -17, -8, 3, 13, 10, 1), (91, 20, -40, 30, -12, -5, 26, 9, 9, 8, 3); T = [16.5, 24, 29.6, 34.4, 39.2, 43.6, 48.6][:2 * waves + 1]
    for i, t in enumerate(T):                                              # out and in; between them the arm passes in front (out) and behind (in): an oval, not a line
        a = list(hi if i % 2 == 0 else lo); sh = (1.12, .92, .72, .6)[min(3, i // 2)] * g; mid = [(x + y) / 2 for x, y in zip(hi, lo)]; a = [m_ + (v - m_) * sh for v, m_ in zip(a, mid)]; R(t, *a)
        if i + 1 < len(T): b = [(x + y) / 2 for x, y in zip(hi, lo)]; b[1] += 6 * (1 if i % 2 == 0 else -1); b[5] += 9 * (1 if i % 2 == 0 else -1); b[7] += 5 * (1 if i % 2 == 0 else -1); R((t + T[i + 1]) / 2, *b)
    R(53, 98, 32, -38, 48, -13, -12, 2, 10, 9, 7, 7); R(57, 84, 36, -24, 50, -13, 6, 8, 18, 6, 5, 6); R(60.5, 64, 26, 0, 45, -16, 16, 5, 27, 4, 2, 3); R(64, *rest('R', (47, 22, 28, 50, -22, 20, 10, 26, 3, .2, 4))); R(67.5, *rest('R', (43, 24, 38, 59, -21, 20, 15, 19, 4, -.6, 4)))
    for f, hp, b, sp, aa, o in ((2, .1, 0, .2, 0, .14), (5, 0, 0, .45, 0, .34), (7, 0, .36, 0, 0, .2), (8, 0, 1, 0, .1, .1), (9.6, 0, 1, 0, .25, 0), (12.4, .15, 0, .12, .52, 0), (16, .28, 0, 0, .65, 0), (22, .42, 0, 0, .44, 0), (27, .4, 0, 0, .25, 0), (32, .52, 0, 0, .58, 0), (38, .42, 0, 0, .34, 0), (44, .48, 0, 0, .5, 0),
                                (49.5, .6, 0, 0, .3, 0), (53, 1, 0, 0, .16, 0), (57.5, 1, 0, 0, .1, 0), (61, .3, 0, 0, .04, 0), (65, .3, 0, 0, 0, 0)):
        c.key(K(f), {'face.happy': hp, 'face.blink': b, 'face.surprised': sp, 'face.aa': aa, 'face.oh': o})
    for f, v in ((0, 0), (2.5, .5), (8, .3), (15, .1), (46, .1), (54, 0)): c.key(K(f), {'face.lookLeft': v})
    return c

# ------------------------------------------------------------ stands and low-armed gestures, fitted to her
def _k():
    """The module the rig lives in (clip.py: a program of its own when it bakes, a module in the lab)."""
    from sys import modules
    return next(m for m in (modules.get('__main__'), modules.get('mq.clip')) if hasattr(m, 'hull_pen'))

def _trunk_mesh():
    """Her trunk and thighs as dressed, at rest: points, the bones that carry them, faces. Read off the skin's weights: the hulls of clip.py leave out a one-piece dress, whose sleeves make all of it a sleeve."""
    if 'trunk' not in BODY:
        C = _k(); inf = C.yield_.parents(C.RIGI); bones = ['hips', 'spine', 'chest', 'upperChest', 'leftUpperLeg', 'rightUpperLeg']; X, Wt, F, G = [], [], [], []; wide = C.RIGI.get('wide') or ()
        def bone(b): b = C.soft.carrier(b, inf); return bones.index('hips' if b.startswith('skirt') else b) if b.startswith('skirt') or b in bones else -1
        for o in C.bpy.data.objects:
            if o.type != 'MESH' or o.get('face_mode') == 'swap' or C.RIGI['classes'].get(o.name) in ('hair', 'head', 'shoe', 'held') or not (min(b[0] for b in o.bound_box) < -.02 and max(b[0] for b in o.bound_box) > .02) and o.name not in wide: continue
            of = {g.index: bone(g.name) for g in o.vertex_groups}; own = {}; was = C.slip.owners(o)      # (cloth of a slipped edge as it hung before: slip.py)
            for v in o.data.vertices:
                w = [0.] * 6; q = 0.
                for g in v.groups:
                    j = of.get(g.group, -1); j = bone(was[v.index]) if j < 0 and was and was[v.index] and 'Slip' in o.vertex_groups[g.group].name else j
                    if j >= 0: w[j] += g.weight
                    else: q += g.weight
                if sum(w) > max(q, 1e-6): own[v.index] = len(X); X.append(tuple(v.co)); Wt.append([x / sum(w) for x in w])
            (G if o.name in wide else F).extend(tuple(own[i] for i in q.vertices) for q in o.data.polygons if all(i in own for i in q.vertices))
        BODY['trunk'] = dict(X=C.yield_.pressed(C, np.array(X)), W=np.array(Wt), F=F, G=G, bones=bones)      # G: a big bow on her back: no place for a hand, and an elbow stays before it (behind)
    return BODY['trunk']

def _kept(fn):
    """Laying hands takes seconds, and every clip of a workspace is made again wherever one of them is baked: what came out is kept beside the bakes, for as long as the rig, this file and what was asked are the same."""
    import functools, hashlib, inspect, os, pickle
    @functools.wraps(fn)
    def g(*a, **k):
        q = inspect.signature(fn).bind(*a, **k); q.apply_defaults(); rig = (WS or '.') + '/out/rig.json'
        if not os.path.exists(rig): return fn(*a, **k)
        d = (WS or '.') + '/out/laid'; f = d + '/' + hashlib.sha1(b''.join(open(p, 'rb').read() for p in (rig, __file__, _k().yield_.__file__)) + repr((fn.__name__, sorted(q.arguments.items()))).encode()).hexdigest()[:20]
        try: x = pickle.load(open(f, 'rb'))
        except (OSError, EOFError, pickle.PickleError): x = None
        if x: c = Clip(q.arguments['name'], x['frames'], loop=x['loop']); c.layers = [_layer(c, *l) for l in x.pop('layers')]; c.__dict__.update(x); return c
        c = fn(*a, **k); os.makedirs(d, exist_ok=True); t = f'{f}.{os.getpid()}'
        with open(t, 'wb') as h: pickle.dump(dict({n: getattr(c, n) for n in ('frames', 'loop', 'keys', 'drag', 'ik', 'plants', 'springs')}, layers=[(l.name, l.keys, l.drag) for l in c.layers]), h)
        os.replace(t, f); return c
    return g
def _layer(c, name, keys, drag): l = c.layer(name); c.layers.pop(); l.keys, l.drag = keys, drag; return l

class _Her:
    """Her as posed at a moment: directions and places as seen from a bone (default her hips), x outward on side s, y back, z up."""
    def __init__(h, c, f, s='L', ref='hips', pose=True):
        h.C = C = _k(); h.s, h.g, h.nm = s, 1 if s == 'L' else -1, 'left' if s == 'L' else 'right'
        if pose: C.pose_frame(c, f, ik=False)
        from mathutils.bvhtree import BVHTree
        T = _trunk_mesh(); X = np.zeros_like(T['X'])
        for i, b in enumerate(T['bones']): M = np.array(C.P[b].matrix @ C.B[b].matrix_local.inverted()); X += T['W'][:, i:i + 1] * (T['X'] @ M[:3, :3].T + M[:3, 3])
        h.T = BVHTree.FromPolygons(X.tolist(), T['F']); h.K = BVHTree.FromPolygons(X.tolist(), T['G']) if T['G'] else None; h.J = [C.wpos(b) for b in ('hips', 'spine', 'chest', 'upperChest', 'neck')]; h.see(ref)
    def see(h, ref):
        h.ref = ref; C = h.C; h.Q = C.delta(ref); h.O = C.wpos(ref); return h
    def v(h, d): return h.Q @ h.C.Vector((h.g * d[0], d[1], d[2]))              # a direction of hers in the world
    def said(h, w): x = h.Q.inverted() @ (w - h.O); return h.g * x.x, x.y, x.z   # a place in the world as she says it
    def mid(h, z):
        for a, b in zip(h.J, h.J[1:]):
            if z <= b.z or b is h.J[-1]: return a.lerp(b, (z - a.z) / max(b.z - a.z, 1e-6))
    def spine(h, z): return h.mid(h.J[0].z + z)                                 # the middle of her trunk, z above her hips
    def deep(h, p):
        """How far a place is inside her clothes, toward the middle of her trunk (below 0: outside)."""
        o = h.mid(p.z); u = p - o; u.z = 0; r = u.length; u = u / max(r, 1e-6); q = h.T.ray_cast(o + u * .5, -u, .5); return -1. if q[0] is None else .5 - q[3] - r
    def behind(h, p, r):
        """How far a piece of arm (its middle, how thick) is in the bow on her back or behind it, where that is beside it; 0: clear."""
        if not h.K: return 0.
        c = h.K.find_nearest(p, r + .05)[0]
        if c is None: return 0.
        f = h.v((0, -1, 0)); d = p - c; on = d.dot(f); return min(max(0., r - on), .05) if (d - f * on).length < r else 0.
    def reach(h, z, d):
        """How far her clothes reach from the middle of her trunk, z above her hips, in direction d."""
        o, u = h.spine(z), h.v(d); u.z = 0; u.normalize(); q = h.T.ray_cast(o + u * .5, -u, .5); return .03 if q[0] is None else .5 - q[3]
    def front(h, x, z):
        """Her clothes' foremost place, x outward and z above her hips."""
        o = h.spine(z) + h.v((x, 0, 0)); u = h.v((0, -1, 0)); u.z = 0; u.normalize(); q = h.T.ray_cast(o + u * .5, -u, .5); return o if q[0] is None else q[0]
    def along(h, z, xs, lift, off, down=0.):
        """Places for a hand laid across her front at that height, (wrist, fingers, palm), from the middle outward: the fingers follow her round."""
        L = []
        for x in xs:
            a, b = h.front(x, z), h.front(x - .8 * BODY['hand'], z + lift); d = h.Q.inverted() @ (b - a); d = h.C.Vector((h.g * d.x, d.y, d.z)); d.normalize(); n = h.C.Vector((d.y, -d.x, 0)); n = n if n.y > 0 else -n; n.normalize(); L.append((a - h.v(n) * off + h.v((0, 0, down)), tuple(d), tuple(n)))
        return L
    def on(h, z, d, off=0.): u = h.v(d); u.z = 0; return h.spine(z) + u.normalized() * (h.reach(z, d) + off)

def _marks():
    """Heights above her hip bone, once a character, at rest: `waist`, where she is narrowest from the front; `shelf`, where a hand on her hip finds hold below it; `bust`, the underside of her chest."""
    if 'marks' not in BODY:
        C = _k(); C.reset(C.arm); C.upd(); h = _Her(None, 0, pose=False); top = C.wpos('chest').z - h.O.z; Z = np.linspace(.02, top + .02, 14); W = np.array([h.reach(z, (1, 0, 0)) for z in Z]); i = int(W.argmin())
        up = C.wpos('upperChest').z + .04 - h.O.z; Y = np.linspace(Z[i], up, 16); F = np.array([h.reach(y, (.25, -1, 0)) for y in Y]); j = int(F.argmax()); k = next((n for n in range(j + 1) if F[n] > F[0] + .35 * (F[j] - F[0])), 0)
        lo = W[:i + 1].max(); shelf = max(float(Z[i]) - .035, next((float(Z[n]) for n in range(i, -1, -1) if W[n] > W[i] + .25 * (lo - W[i])), float(Z[i]))); BODY['marks'] = dict(waist=float(Z[i]), shelf=shelf, bust=float(Y[k]), half=float(W[i]), front=float(F[0]), full=float(F[j]))
    return BODY['marks']

def _solve(h, T, m, p, u, S, start, soft=1., near=None, easy=True):
    """The arm's seven angles that bring the wrist to T, the hand pointing along m, its palm looking along p, the upper arm as near to u as that allows, forearm and elbow out of her: least squares on her own bones."""
    C = h.C; V, Qn = C.Vector, C.Quaternion; s, nm, B = h.g, h.nm, C.B; up, lo, ha = nm + 'UpperArm', nm + 'LowerArm', nm + 'Hand'; Qp = C.delta('upperChest'); d0, l0 = C.rest_dir(C.arm, up), C.rest_dir(C.arm, lo); h0 = C.REST['ehinge' + h.s]
    a, b = C.REST['alen' + h.s]; M = B[ha].matrix_local.to_3x3(); xh, zh = M.col[0].normalized(), M.col[2].normalized(); H = C.hands.hand_of(B); m0, p0 = V((s * H.m[0], H.m[1], H.m[2])), V((s * H.pal[0], H.pal[1], H.pal[2])); R = math.radians; ru, rl = C.cap_of(up), C.cap_of(lo); fat = _fat(C)
    def go(x):
        dr = C.dir_of(x[0], x[1], s); Q = Qp @ Qn(dr, R(x[2])) @ d0.rotation_difference(dr); E = S + Q @ d0 * a; Q = Q @ Qn(h0, R(x[3])) @ Qn(l0, R(x[4])); W = E + Q @ l0 * b; Q = Q @ Qn(xh, R(-x[5])) @ Qn(zh, R(x[6])); return E, W, Q @ m0, Q @ p0, Qp @ dr
    lim = ((2, 5, 135), (4, -80, 80), (5, -52, 58), (6, -24, 24))
    def res(x):
        E, W, mm, pp, ud = go(x); r = [*((W - T) / .001), *((mm - m) / .10), *((pp - p) / .16), *((ud - u) / .30 * soft)]
        for i, l0_, h0_ in lim: q = x[3] if i == 2 else x[i]; r.append((max(0., q - h0_) - max(0., l0_ - q)) / 3.)
        r.append(x[2] / 200.); r.append(max(0., s * x[2] - 45.) / 4. + max(0., -s * x[2] - 75.) / 4.)                    # and no upper arm turned past what a shoulder does (armfacts): the elbow stood out behind an open palm
        for q, rr in ((S.lerp(E, .8), ru), (E, ru), (E.lerp(W, .4), rl), (E.lerp(W, .75), rl)): r.append(max(0., h.deep(q) + rr * .8) / .004)
        for q, rr in ((S.lerp(E, .45), ru), (S.lerp(E, .7), ru), (E, ru), (E.lerp(W, .3), rl), (E.lerp(W, .6), rl), (E.lerp(W, .9), rl)) if h.K else (): r.append(h.behind(q, rr * fat + .003) / .004)
        for q, rr in ((S.lerp(E, .7), ru), (E, ru), (E.lerp(W, .33), rl), (E.lerp(W, .66), rl)): r.append(max(0., C.hull_pen(q, pressed=True)[0] + rr - (.009 if easy else .003)) / .003)      # what clip.py would push away
        return np.array(r)
    best = None
    for x0 in start if near is None else (near, *start):
        x = np.array(x0, float); r = res(x); k = 1e-2
        for _ in range(26):
            J = np.stack([(res(x + .5 * e) - r) / .5 for e in np.eye(7)], 1); A = J.T @ J; ok = False
            for _ in range(5):
                dx = np.clip(-np.linalg.solve(A + k * np.diag(np.diag(A) + 1e-6), J.T @ r), -25, 25); r1 = res(x + dx)
                if r1 @ r1 < r @ r: ok = True; break
                k *= 5
            if not ok: break
            done = np.abs(dx).max() < .15 or r @ r - r1 @ r1 < 2e-3 * (r @ r); x, r, k = x + dx, r1, k / 4
            if done: break
        q = r @ r + (0. if near is None else .0004 * float(((x - near) ** 2).sum()))      # an arm on its way stays on the same side of its joints
        if best is None or q < best[0]: best = (q, x)
        if os.environ.get('MQ_SAYQ'): print('PROBE q', [round(v) for v in x0], round(float(q), 2), [round(float(v)) for v in x])
        if q < 5. and max(abs(x[2]), abs(x[4])) < 60: break                 # a joint near its end: perhaps there is an easier way round
    return best[1]

START = ((35, -5, 0, 70, 0, 0, 0), (40, 25, 30, 90, -20, 0, 0), (45, -20, -20, 80, 10, 10, 0), (42, 45, -45, 40, -60, 0, 0))      # the last: a palm turned up the way it turns, by the whole arm outward
WIDE = ((75, -25, 60, 120, -60, -50, -20),)                                   # a short arm folded sharply, its elbow out to the side
def lay(c, f, s, T, m, p, u, ref='hips', w=1., push=None, gap=-.001, rounds=5, curl=24, spread=4, up=0., reach=0., fingers=None, soft=1., her=None, tries=None, out=False, easy=None, elbow=None):
    """A hand laid where it belongs, at frame f, on the body as it is keyed there: T the wrist (world), m where the fingers point, p where the palm looks, u where the upper arm points (all as her `ref` bone sees them, x outward on side s). push: the direction in which it is then moved until the
    skin of the hand is `gap` off her clothes. out: only ever moved away from her. tries: other (T, m, p) in turn, until the arm reaches one without going through her (a full chest and short arms). Keyed as the arm's own angles, and by hand_ik with weight w, so that it stays there while she sways. fingers: curls by name on top of curl. elbow: a place counts as reached only with the upper arm within so many degrees of u, and all of the arm before a bow on her back. -> the wrist"""
    C = _k(); V = C.Vector; g = 1 if s == 'L' else -1; arm(c, f, s, 40, 0, curl=curl, spread=spread, up=up, reach=reach); c.key(f, {f'arm{s}.out': 40, f'hand{s}.w': 0} | {f'{n}{s}.curl': v for n, v in (fingers or {}).items()}); ref = c.ik.get(s, ref); c.hand_ik(s, ref) if w else 0; keep = c.drag; c.drag = {}      # what is solved here is the pose of this frame, before anything trails
    C.pose_frame(c, f, ik=False); h = her.see('hips' if out else ref); uw = h.v(u).normalized(); dirn = h.v(push).normalized() if push else None; nm = h.nm
    easy = not tries if easy is None else easy; S = C.wpos(nm + 'UpperArm'); pts = lambda: max(max(h.deep(q), C.hull_pen(q, pressed=True)[0]) + r for q, r in C.arm_points(s)[1:5]); best = None; far = .965 * BODY['arm']; done = c.__dict__.setdefault('laid', {}); near = max((q for q in done if q[0] == s and q[1] < f), key=lambda q: q[1], default=None); near = None if near is None else np.array(done[near][0]); memo = c.__dict__.setdefault('found', {}); kk = (s, tries and tries[0]); sl = 0; L = [(T, m, p)] if not tries else tries[1][max(0, memo.get(kk, 0) - 1):]
    for T, m, p in L:
        T = T0 = V(T); mw = h.v(m).normalized(); pw = h.v(p); pw = (pw - mw * pw.dot(mw)).normalized(); x = None
        for i in range(rounds if push else 1):
            T = S + (T - S) * min(1., far / (T - S).length); x = _solve(h, T, mw, pw, uw, S, (START + WIDE if elbow and sl else START) if x is None else (x,), soft, near if x is None else None, easy); _put(C, s, x)
            if not push: break
            e = max(h.deep(C.arm.matrix_world @ C.P[b].matrix @ q) for b, q in C.hand_skin(s)) + gap
            if w: e = max(e, C.hull_pen(T, pressed=True)[0] + C.cap_of(nm + 'Hand') + .0045)      # as near as clip.py lets a wrist come
            if abs(e) < .0012 or out and e < 0: break
            T = T + dirn * max(-.03, min(.03, e))
        _put(C, s, x); off = (C.wpos(nm + 'Hand') - T).length; bad = off + 2 * max(0., pts() - (.011 if easy else .006)) + (_astray(C, h, uw, elbow) + max(0., (T - T0).dot(dirn) - .025) if elbow else 0.)
        if best is None or bad < best[0] - .002: best = (bad, x, C.wpos(nm + 'Hand').copy(), sl)
        if bad < .005: break
        sl += 1
    _, x, T, sl = best; memo[kk] = max(0, memo.get(kk, 0) - 1) + sl; t = h.see(ref).said(T)
    c.key(f, {f'arm{s}.out': x[0], f'arm{s}.fwd': x[1], f'arm{s}.twist': x[2], f'elbow{s}': x[3], f'forearm{s}.twist': x[4], f'hand{s}.bend': x[5], f'hand{s}.side': x[6], f'hand{s}.w': w, f'hand{s}.x': g * t[0], f'hand{s}.y': t[1], f'hand{s}.z': t[2]})
    if w and not out and (best[0] > .014 or pts() > .013) and s not in memo: memo[s] = 1; print(f'NOTE {c.name}: no room for the {nm} arm as it should lie ({max(best[0], pts()) * 1000:.0f} thousandths, frame {f:.0f}): look whether it is pushed off; another kind may suit her better')
    _put(C, s, x); done[s, float(f)] = ([float(q) for q in x], *_hand_at(C, s), curl); c.__dict__.setdefault('rests', {})[s, float(f)] = (ref, t, *_hand_at(C, s, ref)[1:], dict(curl=curl, spread=spread, up=up, reach=reach, fingers=fingers, soft=soft, w=w, easy=easy))
    if w: _clear(C, c, f, s, x)
    c.drag = keep; return T

def _fat(C):
    """How much thicker her upper arm is in its sleeve than bare (a puffed one: twice)."""
    if 'fat' not in BODY:
        r = [1.]
        for nm, g in C.SIDES.values():
            p, q = (np.array(x) for x in (C.B[nm + 'UpperArm'].head_local, C.B[nm + 'UpperArm'].tail_local)); D = []
            for o in C.bpy.data.objects:
                if o.type != 'MESH' or C.RIGI['classes'].get(o.name) not in ('sleeve', 'cloth') or o.name in (C.RIGI.get('sheets') or {}): continue
                gi = {x.index for x in o.vertex_groups if x.name.startswith(nm + 'UpperArm')}; D += [C.yield_.off(np.array([v.co]), p, q)[0][0] for v in o.data.vertices if v.co.x * g > 0 and sum(x.weight for x in v.groups if x.group in gi) > .7]
            if len(D) > 8: r.append(float(np.percentile(D, 88)) / C.cap_of(nm + 'UpperArm'))
        BODY['fat'] = min(2.4, max(r))
    return BODY['fat']

def _astray(C, h, u, most):
    """How wrong an arm lies that has reached its place: its elbow elsewhere than along u (a short arm folds behind her back as well as beside her), any of it in the bow on her back or behind it."""
    E, S, W = (C.wpos(h.nm + b) for b in ('LowerArm', 'UpperArm', 'Hand')); a = math.degrees((E - S).angle(u)); return .001 * max(0., a - most) + 2 * max(h.behind(q, r * _fat(C)) for q, r in C.arm_points(h.s)[:6])

def stay(c, f, s, since):
    """The hand at frame f where it was laid at frame `since`, seen from the bone it goes with; the arm solved anew. What rests on her does not wander."""
    ref, t, m, p, u, k = c.rests[s, float(since)]; c.key(f, {f'shoulder{s}.up': k['up'], f'shoulder{s}.fwd': k['reach']}); h = _Her(c, f, s, ref); return lay(c, f, s, h.O + h.v(t), m, p, u, ref=ref, her=h, **k)

def _hand_at(C, s, ref='hips'):
    """Where a hand is and how it lies, as posed: wrist, fingers, palm, upper arm, seen from her hips (x outward on its side)."""
    nm, g = C.SIDES[s]; H = C.hands.hand_of(C.B); D = C.delta(nm + 'Hand'); V = C.Vector; q = C.delta(ref).inverted(); W = C.wpos(nm + 'Hand'); f = lambda v: (lambda y: (g * y.x, y.y, y.z))(q @ v)
    return f(W - C.wpos(ref)), f(D @ V((g * H.m[0], H.m[1], H.m[2]))), f(D @ V((g * H.pal[0], H.pal[1], H.pal[2]))), f((C.wpos(nm + 'LowerArm') - C.wpos(nm + 'UpperArm')).normalized())

def travel(c, a, b, s, swing=.22):
    """A hand on its way between the frames a and b, where it was laid: carried round her in a low arc, never through her, the arm solved at every step. swing: how far the way bows out, of its length."""
    C = _k(); D = c.laid; V = C.Vector; A, B = (D[s, float(q)] for q in (a, b)); d = (V(B[1]) - V(A[1])).length; n = 2 if b - a < 9 else 3
    if d < .02 and V(A[2]).angle(V(B[2])) < .35: return
    ch = [f'arm{s}.out', f'arm{s}.fwd', f'arm{s}.twist', f'elbow{s}', f'forearm{s}.twist', f'hand{s}.bend', f'hand{s}.side']; ends = [{q: C.chan(c, q, f) for q in ch} for f in (a, b)]; seen = [ends[0][ch[2]]]; at = []
    for i in range(1, n + 1):
        t = i / (n + 1); e = t * t * (3 - 2 * t); mix = lambda j: tuple(p + (q - p) * e for p, q in zip(A[j], B[j])); f = a + (b - a) * t; h = _Her(c, f, s, 'hips'); T = V(mix(1)); o = V((.9 if swing > .1 else .2, -.9 if swing < .1 else -.35 if min(A[1][1], B[1][1]) < .03 else .1, 0)); T += o * (swing * d * math.sin(math.pi * t))
        lay(c, f, s, h.O + h.v(T), mix(2), mix(3), mix(4), ref=c.ik.get(s, 'chest'), push=(.9, -.4 if T.y < .0 else .3, 0), gap=.006, out=True, curl=A[5] + (B[5] - A[5]) * e + 6, her=h)
        at.append((f, e)); seen.append(C.chan(c, ch[2], f))
    if max(abs(q - p) for p, q in zip(seen, seen[1:] + [ends[1][ch[2]]])) > 80:      # each step of the way is solved for itself: two that hold the hand alike with the elbow turned over make the whole arm spin between two frames. Then it goes straight from the one end to the other, the hand on its arc all the same
        for f, e in at: c.key(f, {q: ends[0][q] + (ends[1][q] - ends[0][q]) * e for q in ch})

def _clear(C, c, f, s, x):
    """The keyed arm under a laid hand, held clear of her: clip.py would push it out by itself, and turn the hand with it. Only the side its elbow lies on counts (hand_to), so it may point elsewhere, and straighter, as near as there is room."""
    nm, g = C.SIDES[s]; _put(C, s, x); S, E, W = C.wpos(nm + 'UpperArm'), C.wpos(nm + 'LowerArm'), C.wpos(nm + 'LowerArm', 'tail'); a, b = C.REST['alen' + s]; Q = C.delta('upperChest'); d0, h0, l0 = C.rest_dir(C.arm, nm + 'UpperArm'), C.REST['ehinge' + s], C.rest_dir(C.arm, nm + 'LowerArm'); V = C.Vector
    c.__dict__.setdefault('clear', {})
    if C.arm_pen(s, .009) <= 0 and s not in c.clear: return
    ax = (W - S).normalized(); po = (E - S) - ax * (E - S).dot(ax); po.normalize(); L = []
    for D in ((.85, -.10, -.5), (.62, -.62, -.48), (.70, .52, -.48), (.95, -.25, -.15), (.45, -.88, -.15), (1., -.05, -.05), (.85, -.50, -.05)):
        D = (Q @ V((g * D[0], D[1], D[2]))).normalized()
        for t in (.2, .4, .6, .8, 1.):
            for k in (1., .65, .35, .15): L.append((math.degrees(ax.angle(D)) * t + 40 * (1 - k), t, k, D, len(L)))
    was = c.clear.get(s); best = None                                       # the same way out as a moment ago, if it still serves: between two ways she would be in the middle
    for _, t, k, D, i_ in sorted(L, key=lambda q: (q[4] != was, q[0])):
        u = ax.lerp(D, t).normalized(); q = ax.rotation_difference(u) @ po; e = max(12., x[3] * k); r = math.radians(e); dist = math.sqrt(a * a + b * b + 2 * a * b * math.cos(r)); y = a * b * math.sin(r) / dist; d = (u * math.sqrt(max(0., a * a - y * y)) + q * y) / a; l = (u * dist - d * a) / b; d, l = Q.inverted() @ d, Q.inverted() @ l; n = 1.
        if d.z > -.012: continue
        for _ in range(12): n = math.sqrt(1 + min(1., abs(n * d.x)) ** 2 * min(1., abs(n * d.y)) ** 2)
        o, w = math.degrees(math.asin(max(-1., min(1., g * n * d.x)))), math.degrees(math.asin(max(-1., min(1., -n * d.y)))); dr = C.dir_of(o, w, g); now = (d0.rotation_difference(dr) @ C.Quaternion(h0, r)) @ l0; i, j = now - dr * now.dot(dr), l - dr * l.dot(dr); tw = math.degrees(math.atan2(i.cross(j).dot(dr), i.dot(j)))
        y_ = (o, w, tw, e, *x[4:]); _put(C, s, y_)
        pen = C.arm_pen(s, .009)
        if best is None or pen < best[0]: best = (pen, o, w, tw, e, i_)
        if pen <= 0: break
    if best: _, o, w, tw, e, c.clear[s] = best; c.key(f, {f'arm{s}.out': o, f'arm{s}.fwd': w, f'arm{s}.twist': tw, f'elbow{s}': e})

def _put(C, s, x):
    """One arm exactly at the angles x, the rest of her as she is posed, nothing pushed."""
    nm, g = C.SIDES[s]; C.set_limb('arm', s, C.delta('upperChest') @ C.dir_of(x[0], x[1], g), x[3], x[2]); C.P[nm + 'LowerArm'].rotation_quaternion = C.P[nm + 'LowerArm'].rotation_quaternion @ C.Quaternion((0, 1, 0), math.radians(x[4])); C.P[nm + 'Hand'].rotation_quaternion = (1, 0, 0, 0); C.rot(C.arm, nm + 'Hand', 'lx', -x[5]); C.rot(C.arm, nm + 'Hand', 'lz', x[6]); C.upd()

def place(c, f, s, where, w=1., **k):
    """An arm to a place on her, at frame f, after the body is keyed there; it is measured on her as she is dressed, whatever her build. where: 'loose' (hangs, close), 'hip' (on her hip), 'behind' and 'behind2' (small of her back; the second lies on the first), 'under' and 'over' (arms folded under her bust: the inner, the
    outer one), 'lap' and 'lap2' (hands before her), 'elbow' (holds the other elbow), 'heart' (a hand on her breastbone), 'offer' (a palm held out), 'temple' and 'flick' (two fingers up beside her face, and thrown out from there), 'skirt' (holds her skirt out). k: as in lay()."""
    C = _k(); M = _marks(); V = C.Vector; L = BODY['arm']; H = BODY['hand']; c.key(f, {f'shoulder{s}.up': k.get('up', 0.), f'shoulder{s}.fwd': k.get('reach', 0.)}); h = _Her(c, f, s, 'hips'); S = C.wpos(h.nm + 'UpperArm'); at = h.said
    def go(T, m, p, u, **q): return lay(c, f, s, T, m, p, u, **{**q, 'her': h, **k, 'w': w * q.get('w', 1.)})
    if where == 'loose':
        T = S + V((h.g * .02, -.014, -.965 * L)); r = max(h.reach(max(.0, T.z - h.O.z + d), (1, 0, 0)) for d in (-.04, 0, .03)); T.x = h.spine(max(0., T.z - h.O.z)).x + h.g * (r + .012); T.z = S.z - math.sqrt(max((.93 * L) ** 2 - (T.x - S.x) ** 2, (.6 * L) ** 2)); q = h.Q.inverted(); loc = lambda a: (lambda y: (h.g * y.x, y.y, y.z))(q @ V((h.g * a[0], a[1], a[2])))
        return go(T, loc((-.06, -.20, -1)), loc((-1, .35, 0)), loc((.22, .10, -1)), push=loc((1, 0, 0)), gap=.002, curl=26, spread=3, ref='chest')
    if where == 'hip':
        k = dict(dict(up=-5.), **k); c.key(f, {f'shoulder{s}.up': k['up']}); C.pose_frame(c, f, ik=False); h.see('hips'); Q = []
        for low, y, dip in ((.016, .24, .045), (.016, 0., .035), (.012, -.3, .02), (.006, -.6, .012), (.02, -.6, .012), (0., -.9, .006), (.016, -.9, .006), (.03, -.9, .006)):      # beside her; where her arm is too short to come round there with the elbow out, further to the front, the hand more level
            z = M['shelf'] - low; A, e = h.on(z, (1, y, 0)), h.on(z - dip, (1, y - .86, 0)); loc = lambda a: (lambda q: V((h.g * q.x, q.y, q.z)).normalized())(h.Q.inverted() @ a); d = loc(e - A); N = V((-d.y, d.x, 0)).normalized()      # the fingers follow her round to the front
            if y < .2: m = loc(h.on(z - .03, (1, y - .43, 0)) - h.on(z + .005, (1, y - .43, 0))); N = d.cross(m).normalized(); N = N if N.x > 0 else -N      # and the palm lies on the slope of a wide skirt
            Q.append((A + h.v(N) * .02, tuple(d), tuple(-N)))
        return go(*Q[0], (.78, .06, -.62), tries=(where, Q), easy=True, elbow=40., push=(1, .08, .1), gap=.002, curl=20, spread=5)
    if where in ('behind', 'behind2'):
        two = where[-1] == '2'; z = M['waist'] - .015 - .02 * two; T = h.on(z, (.02, 1, 0), .02 + .024 * two) + h.v((.035, 0, 0)); return go(T, (-.80, .02, -.55), (0, 1, 0), (.32, .55, -.76), push=(0, 1, 0), gap=-.001 if not two else .022, curl=26 if not two else 34)
    if where in ('under', 'over', 'lap', 'lap2', 'heart'):                      # across her front, as far as her arm reaches round her
        o = where in ('over', 'lap2'); low = where[:3] == 'lap'; k = dict(dict(reach=14 if not low else 9), **k); c.key(f, {f'shoulder{s}.fwd': k['reach']}); C.pose_frame(c, f, ik=False); h.see('hips')
        z = (max(-.02, M['waist'] - .07) if low else at(C.wpos('neck'))[2] - .075 if where == 'heart' else M['bust'] - .022) + .012 * o; X = [-.03 + .014 * i for i in range(12)] if where != 'heart' else [.03 + .014 * i for i in range(6)]
        Q = h.along(z, X, -.045 if low else .03 if where == 'heart' else .012 * (1 if o else -1), .02 + .02 * o); return go(*Q[0], (.50, -.08, -.86), tries=(where, Q), ref='hips' if low else 'chest', push=(0, -1, 0), gap=-.001 if not o else .02, curl=16, spread=3)
    if where == 'elbow':                                                         # from behind her back
        o = 'right' if s == 'L' else 'left'; z = min(M['waist'], at(C.wpos(o + 'LowerArm'))[2]) + .004; T = h.on(z, (-.35, 1, 0), .02); return go(T, (-.96, -.12, -.10), (-.1, -1, 0), (.30, .55, -.78), push=(0, 1, 0), curl=30)
    if where == 'offer':
        T = S + h.v((.54 * L, -.62 * L, -.46 * L)); return go(T, (.30, -.93, .12), (-.10, .12, 1), (.62, -.40, -.68), ref='chest', curl=12, spread=7)
    if where in ('temple', 'flick'):
        o = where == 'flick'; T = S + h.v((.115, -.40 * L, .04 * L) if o else (.062, -.40 * L, -.06 * L)); return go(T, (.34, -.12, .93) if o else (-.16, .08, .98), (-.35, -.93, .1) if o else (-.80, -.5, .1), (.50, -.34, -.80), ref='chest', fingers=dict(index=2, middle=4, ring=78, little=82, thumb=36), spread=0)
    if where == 'skirt':
        T = S + h.v((.115, -.05, -.90 * L)); return go(T, (.25, -.15, -.95), (-.6, .8, 0), (.52, -.02, -.85), ref='chest', push=(1, 0, 0), gap=.004, fingers=dict(index=48, middle=54, ring=40, little=30, thumb=26))
    raise TypeError(f"place() does not know '{where}'")

# who stands how: s is the side the weight is on. hip lifts on that side; x, z: hips (thousandths); hip, back, look: bend, side (toward s), turn (toward s); feet: how far each ankle stands from the middle (of its place at rest), forward, turned out, the free knee turned in; own, other: what the arm on that side does; face
WAYS = dict(
    loose=dict(x=16, z=-3, hip=(0, -4.5, 3), back=(-1, 7, -5), look=(1, -5, -3), feet=(.42, .74, 28, 6, 16, 6), own='loose', other='loose', face=dict(happy=.18)),
    hip=dict(x=30, z=-4, hip=(1, -9, 5), back=(-3, 13, -8), look=(1, -7, -6), feet=(.30, .86, 40, 4, 24, 4), own='hip', other='loose', face=dict(happy=.15, smirk=.35)),
    hips=dict(x=14, z=-1, hip=(-1, -4, 2), back=(-6, 6, -3), look=(-3, -4, -2), feet=(.55, .84, 18, 8, 18, 0), own='hip', other='hip', face=dict(happy=.12, grin=.30)),
    behind=dict(x=16, z=-2, hip=(3, -4.5, 3), back=(-8, 6, -5), look=(4, -7, -4), feet=(.36, .52, 26, 2, 8, 10), own='behind', other='behind2', face=dict(happy=.28)),
    arms=dict(x=22, z=-3, hip=(0, -6.5, 4), back=(-3, 9, -6), look=(-1, -6, -4), feet=(.34, .80, 34, 6, 22, 4), own='over', other='under', face=dict(happy=.05, smirk=.30)),
    coy=dict(x=18, z=-6, hip=(2, -5.5, 4), back=(1, 6, -7), look=(5, 7, -6), feet=(.34, .46, 30, 0, 2, 14), own='behind', other='heart', face=dict(happy=.22, eyeHalf=.15)),
    languid=dict(x=26, z=-7, hip=(2, -7.5, 5), back=(3, 9, -4), look=(4, 9, -3), feet=(.32, .70, 34, 6, 20, 8), own='loose', other='elbow', face=dict(happy=.10, eyeHalf=.45)),
    lap=dict(x=12, z=-2, hip=(1, -3.5, 2), back=(1, 5, -3), look=(3, -5, -3), feet=(.36, .42, 14, 2, 6, 8), own='lap', other='lap2', face=dict(happy=.25)))
WAIT = dict(hip=108, hips=96, behind=120, arms=108, coy=114, languid=126, lap=108)

def _trunk(c, f, W, s, pop=1., tilt=1., dx=0., dz=0., dhip=(0, 0, 0), dback=(0, 0, 0), dlook=(0, 0, 0)):
    """The body of one of WAYS at frame f, on side s, and what is added to it there (sides and turns toward s)."""
    g = 1 if s == 'L' else -1; t = lambda a, d, k=1.: (a[0] + d[0], g * (a[1] * k + d[1]), g * (a[2] * k + d[2])); body(c, f, g * (W['x'] * pop + dx), 0, W['z'] + dz, t(W['hip'], dhip, pop), t(W['back'], dback, pop), t(W['look'], dlook, tilt))

def _feet(W, s, narrow=1.):
    """Where her feet stand: (offsets, turns, the free knee's turn)."""
    a, b, fw, ya, yb, kn = W['feet']; o = 'R' if s == 'L' else 'L'; A = BODY['ankle']; g = 1 if s == 'L' else -1; k = min(1., max(.35, (BODY['hem'] - .02) / .2)); a, b = (1 - (1 - q) * narrow for q in (a, b)); u = U() * .001
    return {s: (g * (a - 1) * A, 0), o: (-g * (b - 1) * A, -fw * u * k)}, {s: g * ya, o: -g * yb}, {f'knee{o}.turn': g * kn}

def _arms(c, f, W, s, w=1.):
    o = 'R' if s == 'L' else 'L'; Q = [(s, W['own']), (o, W['other'])]
    for sd, q in sorted(Q, key=lambda x: x[1] in ('elbow', 'behind2', 'over', 'lap2')): stay(c, f, sd, 0) if f and q != 'loose' else place(c, f, sd, q, w)      # what lies on the other hand comes after it

def _wave(c, f, t, kind, W, side, pop=1., tilt=1., sway=1., glance=1., **d):
    """Her body at frame f as stand() has it at t (0 to 1) of its loop; d: what a gesture adds."""
    a = 2 * math.pi * t; k = dict(behind=1.9, languid=1.3, hips=.8, arms=.8).get(kind, 1.) * sway; w, v, q = ((math.sin(a - z) + math.sin(z)) * k for z in (0., .35, .8)); e = glance * max(0., math.sin(a - 1.9)) ** 2; j = lambda n, *x: tuple(p + r for p, r in zip(x, d.get(n, (0, 0, 0))))
    _trunk(c, f, W, side, pop, tilt, dx=4.5 * w + d.get('dx', 0), dz=-1.2 * abs(w) + d.get('dz', 0), dhip=j('dhip', 0, -1.3 * w, .8 * w), dback=j('dback', 0, 1.8 * v, -1.2 * v), dlook=j('dlook', -1.5 * e, -1.2 * q + 2.5 * e, q + 8 * e))

@_kept
def stand(name='stand', kind='hip', side='R', frames=None, pop=1., sway=1., breath=1., tilt=1., narrow=1., face=None, glance=1.):
    """How a grown woman stands and waits, a loop (feet close, the weight on `side`, that hip out, shoulders the other way): 'hip' (a hand on it, the other arm loose), 'hips' (both hands), 'behind' (hands joined behind her back, chest open, a slow sway), 'arms' (folded under her bust), 'coy' (a hand at her collarbone, the elbow in
    the other hand), 'languid' (holds her own elbow, heavy lids), 'lap' (hands together before her), 'loose' (both arms hang, close). Hands are laid on her as she is built and dressed (place()). pop: how far the hip goes out; sway, breath: how much of either; tilt: of the head; narrow: how close the feet (0: as at rest); face: other
    expressions than the kind's, {'smirk': .5}; glance: how far eyes and head wander once a loop. side='L' mirrors her."""
    if kind not in WAYS: raise TypeError(f'stand() knows {tuple(WAYS)}, not {kind}')
    W = WAYS[kind]; n = frames or WAIT.get(kind, 108); c = Clip(name, n, loop=True); g = 1 if side == 'L' else -1; follow(c, 2.4, 0.); at, yaw, kn = _feet(W, side, narrow); c.stand(at, yaw); c.key(0, kn)
    for i, t in enumerate((0., .125, .25, .375, .5, .625, .75, .875)):     # one slow wave of the weight a loop, the trunk after the hips, the head after both
        _wave(c, t * n, t, kind, W, side, pop, tilt, sway, glance); _arms(c, t * n, W, side) if i % 2 == 0 else None
    return _alive(c, n, W, side, breath, face, glance)

def _alive(c, n, W, side, breath, face, glance):
    P = n / 2.; l = c.layer('breath')
    for i in range(2):
        for t, v in ((0, 0), (.11, .16), (.22, .54), (.33, .88), (.44, 1), (.58, .84), (.72, .48), (.86, .14)): l.key((i + t) * P, {'chest.bend': -1.8 * breath * v, 'upperChest.bend': -1.4 * breath * v, 'neck.bend': 2. * breath * v, 'shoulderL.up': 2.6 * breath * v, 'shoulderR.up': 2.3 * breath * v, 'root.z': .0016 * breath * v * U()})
    F = dict(W['face'], **(face or {})); lk = 'Left' if side == 'L' else 'Right'; c.key(0, {'face.' + k: v for k, v in F.items()}).key(0, {'face.blink': 0, f'face.look{lk}': 0}); T = lambda t: t * n
    for t, v in ((.40, 0), (.44, .55), (.62, .5), (.67, 0)): c.key(T(t), {f'face.look{lk}': v * glance})
    for t in (.42, .69, .93):
        for d, v in ((-2, 0), (0, 1), (1, 1), (4, 0)): c.key(T(t) + d, {'face.blink': v})
    return c

SETTLED = dict(x=STAND['x'], z=-9, hip=STAND['hip'], back=STAND['back'], look=STAND['look'], feet=(1, 1, 0, 0, 0, 0), own=None, other=None, face=dict(happy=.17))
LONG = dict(pose=60, salute=56, invite=72, bow=78, curtsy=74, stretch=80)
@_kept
def gesture(name='act', kind='pose', base='loose', side='R', hand=None, frames=None, size=1., wink=None, face=None):
    """One gesture with the upper arms low, from how she stands and back to it: base is the kind of stand() she waits in, with the same side: then the two follow on each other without a seam; or 'settle', as idle() begins (for who can fold her hands there: BODY['fold']; otherwise idle() holds her arms wide). 'pose' (the hip pops, a hand goes to it, the head tilts, a wink), 'salute' (two fingers flicked from beside her
    face, a wink), 'invite' (leans in, holds out a palm, the fingers call), 'bow' (hands together before her), 'curtsy' (a foot behind, sinks, holds her skirt out), 'stretch' (hands behind her back, chest out, eyes shut, a happy sigh). hand: the one that acts (by itself the free one); size: of the body's part in it; wink: which eye ('L', 'R', '')."""
    if kind not in LONG: raise TypeError(f'gesture() knows {tuple(LONG)}, not {kind}')
    st = base == 'settle'
    if st: side = 'L'
    if not st and base not in WAYS: raise TypeError(f"base is 'settle' or one of {tuple(WAYS)}, not {base}")
    W = dict(SETTLED, z=-9 * soft_knees()) if st else WAYS[base]; n = frames or LONG[kind]; k = n / LONG[kind]; c = Clip(name, n); K = lambda f: f * k; o = 'R' if side == 'L' else 'L'; own, other = side, o; hand = hand or ('R' if st else other); rest_ = 'L' if hand == 'R' else 'R'; z = size
    wink = {None: hand if kind == 'salute' else side}.get(wink, wink) if kind in ('pose', 'salute') else ''; follow(c, 2.2, .6); c.drag = {g: v for g, v in c.drag.items() if g[:-1] not in ('arm', 'elbow', 'forearm', 'hand')}; at, yaw, kn = ({}, {}, {}) if st else _feet(W, side); c.key(0, kn) if kn else None
    B = lambda f, **d: _wave(c, K(f), 0., base, W, side, **d); g = 1 if side == 'L' else -1
    def home(f, sides='LR'):
        for sd, q in sorted(((own, W['own']), (other, W['other'])), key=lambda x: x[1] in ('elbow', 'behind2', 'over', 'lap2')):
            if sd not in sides: continue
            if st: _settled(c, K(f), sd)
            elif f and f < LONG[kind] and (sd, 0.) in c.rests and max(b for a, b in c.laid if a == sd) in same[sd]: stay(c, K(f), sd, 0.); same[sd].add(K(f))
            elif f == LONG[kind]: stay(c, K(f), sd, 0.)
            else: place(c, K(f), sd, q); same[sd] = {K(f)}
    def go(f, sd, where, w=1., **m):
        """The arm at a place at frame f, and on its way there from where it was last laid."""
        L = [q for s_, q in c.laid if s_ == sd and q < K(f)]; L0 = held.get(sd); held[sd] = (where, L0[1] if L0 and L0[0] == where else K(f)) if where else None
        if not where: home(f, sd)
        elif L0 and L0[0] == where: stay(c, K(f), sd, L0[1])
        else: place(c, K(f), sd, where, w, **m)
        if L and K(f) - max(L) > 5 * k: way.append((max(L), K(f), sd))
    way = []; held = {}; same = dict(L=set(), R=set())
    B(0); home(0); F = {'blink': 0, **W['face']}; T = []
    if kind == 'pose':
        p = [(5, .0, dict(dz=-9 * z, dx=-7 * z, dhip=(2, 3 * z, 0), dlook=(4, 3, 0))), (15, 1, dict(dx=17 * z, dz=1, dhip=(-1, -8 * z, 4), dback=(-3, 8 * z, -4), dlook=(-1, -12 * z, 5))), (20, 1, dict(dx=14 * z, dz=0, dhip=(0, -6.5 * z, 4), dback=(-2, 6.5 * z, -4), dlook=(0, -10 * z, 5))), (41, 1, dict(dx=15 * z, dz=0, dhip=(0, -7 * z, 4), dback=(-3, 7 * z, -4), dlook=(0, -11 * z, 6))), (51, 0, dict(dx=-2, dz=-4, dhip=(0, 1, 0), dlook=(2, 1, 0)))]
        for f, _, d in p: B(f, **d)
        a = own if st or W['own'] == 'loose' or W['own'] is None else None; hs = own if st else a or other; keep = [q for q in 'LR' if q != hs]
        for f in (15, 20, 41): go(f, hs, 'hip'); [home(f, q) for q in keep if not st]
        T = [(6, dict(W['face'])), (14, dict(happy=.2, grin=.55)), (42, dict(happy=.2, grin=.5)), (52, dict(W['face']))]; w0, w1 = 19, 33
    if kind == 'salute':
        for f, d in ((4, dict(dz=-6 * z, dlook=(4, 0, 0))), (13, dict(dback=(-2, 0, 0), dlook=(-2, -4 * z, 0))), (19, dict(dz=-2, dback=(2, 2, 0), dlook=(-3, -8 * z, 3))), (34, dict(dback=(1, 2, 0), dlook=(-2, -8 * z, 4))), (47, dict(dz=-3, dlook=(2, 0, 0)))): B(f, **d)
        go(14, hand, 'temple'); [home(f, rest_) for f in (13, 36) if not st]
        go(21, hand, 'flick'); go(34, hand, 'flick')
        T = [(5, dict(W['face'])), (14, dict(happy=.2, grin=.5)), (38, dict(happy=.2, grin=.5)), (48, dict(W['face']))]; w0, w1 = 18, 31
    if kind == 'invite':
        for f, d in ((5, dict(dz=-4, dlook=(3, 0, 0), dback=(-2, 0, 0))), (17, dict(dz=-6 * z, dhip=(6 * z, 0, 0), dback=(7 * z, 0, 5), dlook=(-9 * z, -7 * z, -2))), (30, dict(dz=-5 * z, dhip=(5 * z, 0, 0), dback=(6 * z, 0, 5), dlook=(-7 * z, -10 * z, -2))), (48, dict(dz=-6 * z, dhip=(6 * z, 0, 0), dback=(7 * z, 0, 5), dlook=(-8 * z, -9 * z, -2))), (61, dict(dz=-3, dlook=(2, 0, 0)))): B(f, **d)
        for f in (17, 48): go(f, hand, 'offer'); home(f, rest_) if not st else None
        for f, q in ((24, 10), (29, 52), (34, 14), (40, 48), (46, 12)): c.key(K(f), {f'fingers{hand}.curl': q, f'index{hand}.curl': q * .8, f'ring{hand}.curl': q * 1.1, f'little{hand}.curl': q * 1.15})
        T = [(6, dict(W['face'])), (17, dict(happy=.3, smileopen=.35, eyeHalf=.25)), (48, dict(happy=.3, smileopen=.3, eyeHalf=.25)), (60, dict(W['face']))]
    if kind == 'bow':
        for f, d in ((6, dict(dback=(-3, 0, 0), dlook=(-3, 0, 0))), (15, dict(dback=(1, 0, 0), dlook=(1, 0, 0))), (29, dict(dz=-5, dhip=(11 * z, 0, 0), dback=(15 * z, -W['back'][1] * .6, -W['back'][2] * .6), dlook=(9 * z, -W['look'][1] * .7, -W['look'][2] * .7))), (46, dict(dz=-5, dhip=(12 * z, 0, 0), dback=(16 * z, -W['back'][1] * .6, -W['back'][2] * .6), dlook=(10 * z, -W['look'][1] * .7, -W['look'][2] * .7))), (63, dict(dback=(-2, 0, 0), dlook=(-3, 0, 0))), (70, dict())): B(f, **d)
        for f in (16, 29, 46, 62): go(f, own, 'lap'); go(f, other, 'lap2')
        T = [(12, dict(happy=.35)), (28, dict(happy=1.)), (48, dict(happy=1.)), (62, dict(happy=.4)), (72, dict(W['face']))]
    if kind == 'curtsy':
        q = min(1., max(.35, (BODY['hem'] - .02) / .2)); leg = BODY['leg']; a0 = at.get(o, (0, 0))
        for f, d in ((6, dict(dz=2, dback=(-2, 0, 0))), (17, dict(dz=-10 * q, dback=(-3, 0, 0), dlook=(1, 0, 0))), (30, dict(dz=-52 * z * q, dhip=(5 * z, 2, 0), dback=(6 * z, -2, 0), dlook=(10 * z, -5, 0))), (43, dict(dz=-54 * z * q, dhip=(5 * z, 2, 0), dback=(6 * z, -2, 0), dlook=(10 * z, -7, 0))), (56, dict(dz=-6, dback=(-2, 0, 0), dlook=(-4, 0, 0)))): B(f, **d)
        c.plant(side, 0, n + 1, at=at.get(side, (0, 0)), yaw=yaw.get(side, 0.)); c.plant(o, 0, K(8), at=a0, yaw=yaw.get(o, 0.), off=18, roll=(0, K(5)), lift=.02); c.plant(o, K(19), K(48), at=(a0[0] + g * .55 * BODY['ankle'], .20 * leg * q), yaw=yaw.get(o, 0.) * .6, strike=-24, off=24, roll=(1e4, 0), lift=.02); c.plant(o, K(60), n + 1, at=a0, yaw=yaw.get(o, 0.), strike=-14, roll=(K(5), 0), lift=.02)
        for f in (17, 30, 43): go(f, own, 'skirt'); go(f, other, 'skirt')
        T = [(14, dict(happy=.35)), (29, dict(happy=.95)), (44, dict(happy=.95)), (58, dict(happy=.3)), (68, dict(W['face']))]
    if kind == 'stretch':
        for f, d in ((6, dict(dz=-5, dback=(4, 0, 0), dlook=(5, 0, 0))), (18, dict(dback=(1, 0, 0), dlook=(4, 0, 0))), (32, dict(dz=5, dhip=(5 * z, 0, 0), dback=(-13 * z, 0, 0), dlook=(-10 * z, -5, 0))), (48, dict(dz=5, dhip=(5 * z, 0, 0), dback=(-14 * z, 3, 0), dlook=(-11 * z, -9, 0))), (59, dict(dz=-9, dback=(5, 0, 0), dlook=(6, 0, 0))), (71, dict(dlook=(-1, 0, 0)))): B(f, **d)
        for f in (18, 32, 48, 58): go(f, own, 'behind', up=5 if f in (32, 48) else 0); go(f, other, 'behind2', up=5 if f in (32, 48) else 0)
        T = [(16, dict(W['face'])), (28, dict(happy=.2, eyeJoy=.0, blink=1, smile=.4)), (50, dict(happy=.2, blink=1, smile=.4)), (58, dict(happy=.3, blink=0, oh=.35)), (68, dict(W['face']))]
    if kind != 'curtsy': c.stand(at, yaw)
    B(LONG[kind])
    for sd in 'LR': go(LONG[kind], sd, None)
    for a, b, sd in way: travel(c, a, b, sd, swing=.02 if kind == 'salute' else .22)
    names = {q for _, d in T for q in d} | set(F); face = face or {}
    for f, d in [(0, F), *T, (LONG[kind], F)]: c.key(K(f), {'face.' + q: d.get(q, 0.) for q in names})
    if face: c.key(K(T[1][0]), {'face.' + q: v for q, v in face.items()}).key(K(T[-2][0]), {'face.' + q: v for q, v in face.items()}); [c.key(K(f), {'face.' + q: F.get(q, 0.) for q in face}) for f in (0, LONG[kind])]
    if wink:
        q = 'face.blink' + ('Left' if wink == 'L' else 'Right')
        for f, v in ((0, 0), (w0 - 3, 0), (w0, 1), (w1, 1), (w1 + 4, 0)): c.key(K(f), {q: v})
    elif kind == 'invite':
        for f, v in ((9, 0), (11, 1), (12, 1), (16, 0)): c.key(K(f), {'face.blink': v})
    return c

def _settled(c, f, s):
    """The arm of settle() as plain angles, for a clip that takes the hand elsewhere: folded hands are held by hand_ik, and stay so."""
    fold(c, f, sides=s); arm(c, f, s, *rest(s, (FOLD[0] + (BODY.get('fold') or (0, 0, 0))[2],) + FOLD[1:])); c.hand_ik(s, 'chest'); w = c.keys.get(f'hand{s}.w', {}).get(float(f), (0.,))[0]; c.key(f, {f'hand{s}.w': w}); C = _k(); C.pose_frame(c, f); x = [c.keys[q][float(f)][0] for q in (f'arm{s}.out', f'arm{s}.fwd', f'arm{s}.twist', f'elbow{s}', f'forearm{s}.twist', f'hand{s}.bend', f'hand{s}.side')]; at = _hand_at(C, s); c.__dict__.setdefault('laid', {})[s, float(f)] = (x, *at, 25)
    if not w: h = _Her(c, f, s, 'chest', pose=False); t = h.said(C.wpos(h.nm + 'Hand')); c.key(f, {f'hand{s}.x': h.g * t[0], f'hand{s}.y': t[1], f'hand{s}.z': t[2]})
