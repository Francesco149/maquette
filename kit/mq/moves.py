"""Ready moves in the character's own measures: the finished clips of earlier characters, opened up as parameters. Start from one,
then make it hers: change the parameters, add a `c.layer()`, or key over it. Sizes scale with her leg (U: 1 for the first character).
  c = moves.walk('walk')      (also march, idle, jump, greet) the feet, hips, spine, head and arms of a good walk, with no tuning of contacts
Every function returns the Clip. Angles as in ANIM.md; `arm` mirrors twist, roll and side for the right arm."""
import math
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
    return HANG_[s] if BODY.get('fold', 0) is None else a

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
