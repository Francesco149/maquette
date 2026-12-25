"""A cage round a piece: a few named handles that bend it to the character it is worn by, kept in look.json and laid on again every time she is put together. No modelling, no tearing: one smooth map of space for all parts of the piece, their shape keys and what sits on them.

look.json:  "cage": {"hair/calico_bob": {"crown": {"wide": 1.08}, "top": {"up": -10}, "jaw.back": {"out": -6}}, "top/hoodie": {"cuffs": {"out": 5}}}
  A piece: an item, a slot, or "head" (all that is on the head). "hair" takes the crown piece (hair_top) along; ears, ornaments and a hat's trimmings on the bent place ride along unbent.
  Handles on the head: HEIGHT or HEIGHT.SIDE. Heights: top, crown (its shoulder), eyes, jaw, tips (the lowest end). Sides: front, back, left, right (hers), sides (both). Without a side: all round.
  Handles on clothes: shoulders chest waist hips hem (the trunk and a skirt, by height) · sleeves elbows cuffs (along the arm) · thighs knees shins (along the leg). ".left" or ".right" for one of a pair; ".front" ".back" on the trunk.
  Moves: wide, deep (times, about her middle) · out (thousandths of her height, away from the middle or from the bone; less than 0: closer) · up, front, side (thousandths; side: to her left).
  A single place: "points": [{"at": [x, y, z], "reach": 40, "move": [side, front, up], "mirror": true}] in thousandths of her height as the frame stands (z from the floor, y: less than 0 is in front).
Between two heights and two sides the handles run into each other, and all of them moved alike move everything alike. See what it did: outline.py (the uncaged head is the grey one)."""
import numpy as np
A = np.array; HEAD = ('tips', 'jaw', 'eyes', 'crown', 'top'); TRUNK = ('hem', 'hips', 'waist', 'chest', 'shoulders'); ARM = ('sleeves', 'elbows', 'cuffs'); LEG = ('thighs', 'knees', 'shins'); SIDE = ('front', 'back', 'left', 'right', 'sides'); MOVE = ('wide', 'deep', 'out', 'up', 'front', 'side')
def ease(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)

def check(spec, head):
    """What is wrong with a cage as written, in words; [] when it can be laid on."""
    bad = []
    for k, m in spec.items():
        if k == 'points': bad += [f'points: {q}' for q in m if len(q.get('at', ())) != 3 or len(q.get('move', ())) != 3]; continue
        a, _, b = k.partition('.'); bad += [f'no handle {k} ({", ".join(HEAD if head else TRUNK + ARM + LEG)})'] if a not in (HEAD if head else TRUNK + ARM + LEG) or b and b not in SIDE else []; bad += [f'{k}: no move {q} ({", ".join(MOVE)})' for q in m if q not in MOVE]
    return bad
def levels(z, at):
    """How much of each height (rising numbers) a point has: all of the nearest two, 1 together."""
    at = A(at, float); w = np.zeros((len(z), len(at))); i = np.clip(np.searchsorted(at, z) - 1, 0, len(at) - 2); t = ease((z - at[i]) / np.maximum(at[i + 1] - at[i], 1e-9)); r = np.arange(len(z)); w[r, i] = 1 - t; w[r, i + 1] += t; return w
def sides(d, soft):
    """How much of front, back, left and right a direction from the middle has; near the middle a quarter of each."""
    h = np.hypot(d[:, 0], d[:, 1]); u = d / np.maximum(h, 1e-9)[:, None]; s = ease(h / soft); q = lambda v: .25 * (1 - s) + s * np.clip(v, 0, 1) ** 2
    w = dict(front=q(-u[:, 1]), back=q(u[:, 1]), left=q(u[:, 0]), right=q(-u[:, 0])); w['sides'] = w['left'] + w['right']; return w, u * s[:, None]
def moves(X, spec, part, mid):
    """The sum of all handles' moves. part(handle, side) -> weight, unit direction outwards; mid: the middle, for wide and deep."""
    D = np.zeros_like(X)
    for k, m in spec.items():
        if k == 'points': continue
        a, _, b = k.partition('.'); w, o = part(a, b); M = np.zeros_like(X); M[:, 0] += (m.get('wide', 1) - 1) * (X[:, 0] - mid[0]) + m.get('side', 0) / 1000; M[:, 1] += (m.get('deep', 1) - 1) * (X[:, 1] - mid[1]) - m.get('front', 0) / 1000; M[:, 2] += m.get('up', 0) / 1000; D += (M + o * m.get('out', 0) / 1000) * w[:, None]
    for q in spec.get('points', []):
        for s in (1, -1) if q.get('mirror', True) and abs(q['at'][0]) > 1 else (1,): c = A(q['at'], float) / 1000 * [s, 1, 1]; v = A(q['move'], float) / 1000; D += ease(1 - np.linalg.norm(X - c, axis=1) / (q.get('reach', 40) / 1000))[:, None] * [v[0] * s, -v[1], v[2]]
    return D

class Head:
    """The cage round a head: by the skull and the face, so that a handle is the same place for every hairstyle."""
    def __init__(s, skull, face, tips): c, r = skull.c, skull.r; s.c = c; s.r = r; s.z = [min(tips, face['chin'] - .5 * face['H']), face['chin'], face['chin'] + face['H'], c[2] + .62 * r[3], c[2] + r[3] * 1.03]
    def __call__(s, X, spec, W=None):
        L = levels(X[:, 2], s.z); S, o = sides((X - s.c) * [1, 1, 0], .45 * s.r[0]); return X + moves(X, spec, lambda a, b: (L[:, HEAD.index(a)] * (S[b] if b else 1.), np.c_[o[:, :2], np.zeros(len(X))]), s.c)

class Cloth:
    """The cage of a garment: heights on the trunk, places along arms and legs, by the bones that hold each point."""
    def __init__(s, bones, hem): h = lambda b, i=0: bones[b][i][2]; s.b = bones; s.z = [min(hem, h('hips') - .02), h('leftUpperLeg'), (h('hips') + h('spine', 1)) / 2 if h('spine', 1) > h('hips') else h('spine'), h('leftUpperArm') - .45 * (h('leftUpperArm') - h('spine')), h('leftUpperArm')]; s.z = [z + i * 1e-4 for i, z in enumerate(np.maximum.accumulate(s.z))]; s.mid = bones['chest'][0]
    def __call__(s, X, spec, W):
        n = len(X); has = lambda *k: A([sum(x for b, x in w if any(q in b for q in k)) for w in W]); J = {}
        arm, leg = has('UpperArm', 'LowerArm', 'Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little'), has('UpperLeg', 'LowerLeg', 'Foot', 'Toes'); L = levels(X[:, 2], s.z); S, o = sides((X - s.mid) * [1, 1, 0], .02); left = (X[:, 0] > 0).astype(float)
        def limb(a, names, up, low, end):
            """Places along one limb: its start, its joint, its end; outwards is away from the bone."""
            w, out = np.zeros(n), np.zeros_like(X)
            for sd, m in (('left', left), ('right', 1 - left)):
                p, q, e = s.b[sd + up][0], s.b[sd + low][0], s.b[sd + low][1]; l1, l2 = np.linalg.norm(q - p), np.linalg.norm(e - q); d1, d2 = (q - p) / l1, (e - q) / l2; t1, t2 = (X - p) @ d1, (X - q) @ d2; lower = t1 > l1; t = np.where(lower, l1 + np.maximum(t2, 0), t1); ax = np.where(lower[:, None], q + t2[:, None] * d2, p + t1[:, None] * d1); v = X - ax; v /= np.linalg.norm(v, axis=1)[:, None] + 1e-9; w += m * levels(t, [l1 * .35, l1, l1 + l2 * .95])[:, names.index(a)]; out += v * m[:, None]
            return w, out
        def part(a, b):
            one = left if b == 'left' else 1 - left if b == 'right' else 1.
            if a in ARM: w, v = limb(a, ARM, 'UpperArm', 'LowerArm', None); return w * arm * one, v
            if a in LEG: w, v = limb(a, LEG, 'UpperLeg', 'LowerLeg', None); return w * leg * one, v
            return L[:, TRUNK.index(a)] * (1 - arm) * (1 - (leg if a != 'hem' and a != 'hips' else 0)) * (S[b] if b else 1.), np.c_[o[:, :2], np.zeros(n)]
        return X + moves(X, spec, part, s.mid)

def ride(X, f):
    """A stiff thing on a bent place: it goes where its foot goes, in its own shape."""
    c = A([X[:, 0].mean(), X[:, 1].mean(), X[:, 2].min()])[None]; return X + (f(c) - c)
