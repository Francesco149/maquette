"""Faces: one modelled face made into many. Named settings (PARAMS), mixtures of them (PRESETS), the colour of the eyes and painted marks, all in look.json; no face is modelled anew, and every expression goes along.

look.json:  "face": "gentle"      or      "face": {"preset": "sharp", "size": 0.4, "iris": "#5a86d8", "marks": [{"mole": "eye.L"}, "freckles"]}      (what is written is added to the preset's value)
  sliders      -1 to 1 (height from -0.6), 0 as modelled (table: python3 mq/visage.py)
  iris         "#rrggbb", or two: [her left, her right]; pupil, highlight and shading stay as painted. iris2: another colour for the lower half, one or two
  brow         "#rrggbb": the brows in another colour (a shade darker than the hair looks right)
  pupil        "round": a slit becomes a round one
  wash         true: what the face's own character has painted on (blush, mole, fur at the temples) comes off. It makes the largest difference where two looks share a face
  marks        a list, each a word or {word: value, "color": ..., "size": ...}; LEFT and RIGHT are hers (MARKS below)
A fang is a part of its own: "without": ["fang"].

How: eye, lids, lashes and skin are bent together by one smooth map of the front picture (Bend), each step fading to nothing, and every shape key goes through the same map, so shut lids still meet. Depth follows the round of the face. The iris is only moved and sized, or it would not stay round. Paint is laid on by the place a texel has on her face."""
import math
PARAMS = dict(                      # least, most, what it does
    tilt=(-1., 1., 'outer corners of the eyes down (gentle) or up (sharp)'), size=(-1., 1., 'the eyes smaller or larger, iris and lashes along'), open=(-1., 1., 'the lids lower (sleepy) or higher (awake)'),
    gap=(-1., 1., 'the eyes closer together or further apart'), height=(-.6, 1., 'the eyes and brows lower or higher in the face (low reads younger, so it ends early)'), iris_size=(-1., 1., 'the iris alone smaller or larger'),
    brow_tilt=(-1., 1., 'inner ends up (worried, mild) or down (stern)'), brow_up=(-1., 1., 'the brows lower or higher'), brow_thick=(-1., 1., 'the brows thinner or thicker'),
    mouth_width=(-1., 1., 'the mouth narrower or wider'), mouth_up=(-1., 1., 'the mouth lower or higher'), mouth_curl=(-1., 1., 'its corners down or up'), jaw=(-1., 1., 'the lower face pointed or soft'))
PRESETS = dict(
    gentle=dict(tilt=-1., open=-.1, brow_tilt=-.7, brow_up=.3, mouth_curl=.35, jaw=.3), sharp=dict(tilt=1., open=-.2, brow_tilt=.6, brow_up=-.3, jaw=-.7, iris_size=-.3),
    sleepy=dict(tilt=-.45, open=-.85, brow_up=.5, brow_tilt=-.3, mouth_width=-.3), bright=dict(size=.7, open=.7, brow_up=.6, iris_size=.35, mouth_curl=.6, mouth_width=.3),
    cool=dict(tilt=.35, open=-.45, size=-.25, brow_tilt=.25, brow_up=-.5, mouth_width=-.35, mouth_curl=-.4, jaw=-.5, height=.3), smug=dict(tilt=.45, open=-.6, brow_up=.6, brow_tilt=.35, mouth_curl=.9, mouth_width=.5),
    tomboy=dict(tilt=.25, open=.35, size=-.2, brow_thick=1., brow_up=-.35, brow_tilt=.3, mouth_width=.8, mouth_curl=.4, jaw=.35, iris_size=-.15))
MARKS = dict(                       # default value, what it is
    mole=('eye.L', 'a beauty spot: eye.L eye.R (under the outer corner), mouth.L mouth.R, cheek.L cheek.R, chin'), freckles=(.7, 'how many and how dark, 0 to 1, over nose and cheeks'), blush=(.6, 'strength 0 to 1'),
    shadow=('#a0527a', 'eye shadow in this colour over the upper lid'), lips=('#c4505e', 'lips in this colour'))
WORDS = ('preset', 'iris', 'iris2', 'brow', 'pupil', 'wash', 'marks'); PLACES = ('eye', 'mouth', 'cheek')

def hexa(c): return isinstance(c, str) and len(c) == 7 and c[0] == '#' and all(x in '0123456789abcdefABCDEF' for x in c[1:])
def resolve(spec):
    """What look.json says -> all values, and what is wrong with it in words."""
    spec = dict(preset=spec) if isinstance(spec, str) else dict(spec or {}); p = spec.pop('preset', None); bad = [f"no face preset {p} ({', '.join(PRESETS)})"] if p and p not in PRESETS else []; b = PRESETS.get(p, {}); num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    v = {k: b.get(k, 0.) for k in PARAMS}
    for k, x in spec.items():
        if k in PARAMS:
            if not num(x) or not PARAMS[k][0] <= x <= PARAMS[k][1]: bad.append(f'{k} {x}: a number from {PARAMS[k][0]:g} to {PARAMS[k][1]:g}')
            else: v[k] = min(PARAMS[k][1], max(PARAMS[k][0], v[k] + x))
        elif k not in WORDS: bad.append(f"no control {k} ({', '.join(PARAMS)}, {', '.join(WORDS[1:])})")
    for k in ('iris', 'iris2'):
        c = spec.get(k); v[k] = None if c is None else [c, c] if isinstance(c, str) else list(c)
        if c is not None and not (len(v[k]) == 2 and all(map(hexa, v[k]))): bad.append(f'{k} {c}: "#rrggbb" or two of them, her left and her right')
    v['brow'] = spec.get('brow')
    if v['brow'] is not None and not hexa(v['brow']): bad.append(f"brow {v['brow']}: a colour \"#rrggbb\"")
    v['pupil'] = spec.get('pupil'); v['wash'] = bool(spec.get('wash')); v['marks'] = []
    if v['pupil'] not in (None, 'round'): bad.append(f"pupil {v['pupil']}: only round")
    for m in spec.get('marks', []):
        m = {m: None} if isinstance(m, str) else dict(m); w = [k for k in m if k in MARKS]; odd = [k for k in m if k not in MARKS and k not in ('color', 'size')]
        if len(w) != 1 or odd: bad.append(f"mark {m}: one of {', '.join(MARKS)}, with color and size if need be"); continue
        x = MARKS[w[0]][0] if m[w[0]] in (None, True) else m[w[0]]
        if w[0] in ('shadow', 'lips') and not hexa(x): bad.append(f'{w[0]} {x}: a colour "#rrggbb"')
        elif w[0] in ('freckles', 'blush') and not (num(x) and 0 <= x <= 1): bad.append(f'{w[0]} {x}: from 0 to 1')
        elif w[0] == 'mole' and x != 'chin' and x not in [f'{a}.{b}' for a in PLACES for b in 'LR']: bad.append(f"mole {x}: {', '.join(f'{a}.L/.R' for a in PLACES)} or chin")
        if m.get('color') is not None and not hexa(m['color']): bad.append(f"{w[0]} color {m['color']}: \"#rrggbb\"")
        if m.get('size') is not None and not (num(m['size']) and .3 <= m['size'] <= 3): bad.append(f"{w[0]} size {m['size']}: from 0.3 to 3")
        v['marks'].append((w[0], x, m.get('color'), m.get('size') or 1.))
    return v, bad

try:
    import bpy
    import numpy as np
    from mq import fit as K, cut as C, expr as X
    A = np.array; ss = K.smooth
    fade = lambda d, hold, w: 1 - ss((d - hold) / w)                      # 1 as far as `hold`, nothing `w` further on
except ImportError: pass                                                  # outside Blender: the tables and resolve only

def hole(o, at):
    """The ring of the eye opening in the skin round this place (x, z): the loop of open edges whose middle is nearest."""
    V = K.xyz(o); n = {}; up = {}
    for p in o.data.polygons:
        q = list(p.vertices)
        for a, b in zip(q, q[1:] + q[:1]): k = (min(a, b), max(a, b)); n[k] = n.get(k, 0) + 1
    def root(i):
        while up.setdefault(i, i) != i: up[i] = up[up[i]]; i = up[i]
        return i
    for (a, b), c in n.items():
        if c == 1: up[root(a)] = root(b)
    L = {}; [L.setdefault(root(i), []).append(i) for i in list(up)]; L = [V[q] for q in L.values() if len(q) > 5]; return min(L, key=lambda q: np.linalg.norm((q[:, [0, 2]].min(0) + q[:, [0, 2]].max(0)) / 2 - at))

class Eye:
    def __init__(s, ob, face, sd, mid):
        i = K.xyz(ob['iris.' + sd]); s.sd = 1 if sd == 'L' else -1; s.iris = (i.min(0) + i.max(0))[[0, 2]] / 2; s.r = np.ptp(i, 0)[[0, 2]] / 2; R = hole(ob[face], s.iris); lo, hi = R.min(0)[[0, 2]], R.max(0)[[0, 2]]; s.ring = R; s.c = (lo + hi) / 2; s.a, s.b = (hi - lo) / 2; s.room = max((s.c[0] - mid) * s.sd - s.a, .1 * s.a)
    def out(s, P): return (P[:, 0] - s.c[0]) * s.sd, P[:, 1] - s.c[1]        # outward from its middle, and up
    def w(s, P, up=(.35, .75), dn=(.15, .65)):
        x, z = s.out(P); return np.where(x < 0, fade(-x, s.a, s.room), fade(x, 1.5 * s.a, .9 * s.a)) * np.where(z > 0, fade(z, s.b + up[0] * s.a, up[1] * s.a), fade(-z, s.b + dn[0] * s.a, dn[1] * s.a))

class Bend:
    """The map of the front picture for one face and its values: (n, 3) places in, places out. what: which parts (skin with all that lies on it, the brows, an iris)."""
    def __init__(s, ob, f, v):
        s.v = v; s.f = f; s.F = ob[f['part']]; V = s.V = K.xyz(s.F); s.T = X.tris([tuple(p.vertices) for p in s.F.data.polygons]); c = [(q.min(0) + q.max(0))[0] / 2 for q in (K.xyz(ob['iris.L']), K.xyz(ob['iris.R']))]; s.mid = sum(c) / 2; s.U = abs(c[0] - c[1]) / 2; s.eyes = [Eye(ob, f['part'], sd, s.mid) for sd in 'LR']; m = K.xyz(ob['mouth_ink']); lo, hi = m.min(0), m.max(0); s.m = A([lo[0] + hi[0], lo[2] + hi[2]]) / 2; s.mw = s.now = (hi[0] - lo[0]) / 2; s.H = f['H']; s.chin = f['chin']
        e = s.eyes[0]; s.box = (abs(e.c[0] - s.mid) + 1.3 * e.a, f['chin'] + .15 * s.H, e.c[1] + 1.6 * e.a); k = (abs(V[:, 0] - s.mid) < s.box[0]) & (V[:, 2] > s.box[1]) & (V[:, 2] < s.box[2]) & (V[:, 1] < f['ny'] + 1.1 * f['W']); Q = V[k]; w = np.ones(len(Q))      # the round of the face without its nose: what moves over it goes in and out with it
        for _ in range(6): M = s.terms(Q[:, [0, 2]]); s.p = np.linalg.lstsq(M * w[:, None], Q[:, 1] * w, rcond=None)[0]; r = M @ s.p - Q[:, 1]; w = 1 / (1 + (r / (.02 * f['W'])) ** 2)
        E = np.unique(np.sort(np.vstack([s.T[:, [0, 1]], s.T[:, [1, 2]], s.T[:, [2, 0]]]), 1), axis=0); a, b = V[E[:, 0]], V[E[:, 1]]; q = a[:, 2] > b[:, 2]; a, b = np.where(q[:, None], b, a), np.where(q[:, None], a, b); zs = np.linspace(V[:, 2].min(), V[:, 2].max(), 62)[1:-1]; wd = []
        for z in zs: k = (a[:, 2] <= z) & (b[:, 2] >= z) & (b[:, 2] > a[:, 2]); t = (z - a[k, 2]) / (b[k, 2] - a[k, 2]); wd.append(abs(a[k, 0] + t * (b[k, 0] - a[k, 0]) - s.mid).max())
        g = np.exp(-(np.arange(-6, 7) / 2.) ** 2); s.zs, s.wd = zs, np.convolve(np.pad(A(wd), 6, 'edge'), g / g.sum(), 'valid')      # how far her outline is from the middle at each height
    def edge(s, z): return np.interp(z, s.zs, s.wd)
    def terms(s, P): x = np.clip(abs(P[:, 0] - s.mid), 0, s.box[0]) / s.U; z = (np.clip(P[:, 1], s.box[1], s.box[2]) - s.chin) / s.H; return np.stack([x * 0 + 1, x ** 2, x ** 4, z, z ** 2, z ** 3, x ** 2 * z, x ** 2 * z ** 2], 1)
    def deep(s, P): return s.terms(P) @ s.p
    def free(s, P):
        """Nothing at the mouth, which has its own step: where eyes sit just above it they would bend it."""
        x, z = (P - s.m).T; return 1 - fade(abs(x), 1.05 * s.mw, .5 * s.mw + .2 * s.U) * fade(z, .08 * s.H, .12 * s.H)
    def eye(s, P):
        """The shape of each eye round its own middle, then its place: one small map after another, since added up in one they would fold the skin."""
        v = s.v
        for k in ('open', 'tilt', 'size', 'gap', 'height'):
            if v[k]: P = s.edged(P, s.push(P, k, v[k]) * s.free(P)[:, None])
        return P
    def push(s, P, k, v):
        D = np.zeros_like(P)
        for e in s.eyes:                                                 # they do not reach over the middle of the face: each is nothing there
            x, z = e.out(P); w = e.w(P); q = x / e.a; u = z / e.b
            if k == 'open': D[:, 1] += np.where(u > 0, 1., .16) * (.24 * e.b + .18 * e.a if v > 0 else .30 * e.b + .11 * e.a) * v * np.clip(u, -1, 1) * fade(abs(u) * e.b, e.b * 1.05, .95 * e.a + .3 * e.b) * w ** .5      # the upper lid makes the way, the lower little of it
            elif k == 'tilt': D[:, 1] += v * .24 * e.a * np.where(q > 0, np.minimum(q, 1.45), .45 * np.maximum(q, -1.)) * w
            elif k == 'size': D += np.stack([x * e.sd, z], 1) * (.17 * v * w)[:, None]
            elif k == 'gap': D[:, 0] += e.sd * v * .14 * e.a * w
        if k == 'height': e = s.eyes[0]; z = P[:, 1] - (s.eyes[0].c[1] + s.eyes[1].c[1]) / 2; D[:, 1] += v * .085 * s.H * np.where(z > 0, fade(z, e.b + 1.3 * e.a, 1.5 * e.a), fade(-z, e.b + .1 * e.a, max(e.c[1] - e.b - .1 * e.a - s.m[1] - .05 * s.H, .3 * s.H)))
        return D
    def edged(s, P, D):
        """Her outline stays: at the edge things only slide along it."""
        a, b = s.edge(P[:, 1]), s.edge(P[:, 1] + D[:, 1]); o = abs(P[:, 0] - s.mid) / a; D[:, 0] = D[:, 0] * (1 - ss((o - .72) / .28)) + (P[:, 0] - s.mid) * (b / a - 1) * ss((o - .55) / .45); return P + D
    def mouth(s, P):
        v = s.v; x, z = (P - s.m).T; hold = max(1.25 * s.mw, .35 * s.U); w = fade(abs(x), hold, .95 * hold) * np.where(z > 0, fade(z, .1 * s.H, .32 * s.H), fade(-z, .4 * (s.m[1] - s.chin), .52 * (s.m[1] - s.chin))) * fade(abs(P[:, 0] - s.mid) / s.edge(P[:, 1]), .5, .42)      # open mouths are wider than a small shut one: they go along whole
        q = np.minimum(abs(x) / s.now, 1.15); return P + np.stack([.3 * v['mouth_width'] * x * w, (.07 * s.H * v['mouth_up'] + .30 * max(s.mw, .16 * s.U) * v['mouth_curl'] * (q ** 2 - .35)) * w], 1)
    def jaw(s, P):
        k = s.v['jaw']; t = (P[:, 1] - s.chin) / s.H; h = np.interp(t, [-.9, -.2, .05, .2, .35, .5, .65, .8, .95], [.5, .85, 1, .93, .76, .52, .27, .08, 0]); lo = np.interp(t, [-.3, 0, .15, .3, .45], [1, 1, .6, .2, 0]); return np.stack([s.mid + (P[:, 0] - s.mid) * (1 + (.11 if k > 0 else .16) * k * h), P[:, 1] + (.02 if k > 0 else .05) * s.H * k * lo], 1)
    def flat(s, P): return s.mouth(s.eye(P))
    def skin(s, Q):
        P = Q[:, [0, 2]]; M = s.eye(P); R = s.mouth(M); y = Q[:, 1] + s.deep(M) - s.deep(P) + (s.deep(R) - s.deep(M)) * fade(s.m[1] - M[:, 1], .08 * s.H, .25 * s.H); J = s.jaw(R);      # well below the mouth its curl only slides the skin: drawn forward too, a notch stood in the outline of the jaw at 50 degrees
        return np.stack([J[:, 0], y, J[:, 1]], 1)
    def ride(s, Q, R, was, now, T, h):
        """Depth for thin parts that take another way than what lies under them: as far in front of it as they were."""
        a, b = X.front(Q[:, [0, 2]], was, T, h), X.front(R, now, T, h); d = b - a; g = s.deep(R) - s.deep(Q[:, [0, 2]]); return Q[:, 1] + np.where(np.isnan(d), g + (np.nanmean(d - g) if (~np.isnan(d)).any() else 0.), d)

def keys(o, f):
    """f(places, places at rest) for the part and each of its shape keys."""
    B = K.xyz(o); C.through(o, lambda Q: f(Q, B))
def through(o, s, wide):
    """C.through for the skin's map: the corners of the mouth are curled where they are in each shape (wide: half its width by key), or a small mouth opened wide gets kinks."""
    ks = o.data.shape_keys
    if not ks: C.put(o, s.skin(K.xyz(o))); return
    for kb in ks.key_blocks: Q = np.empty(len(o.data.vertices) * 3, np.float32); kb.data.foreach_get('co', Q); s.now = wide.get(kb.name, s.mw); kb.data.foreach_set('co', s.skin(Q.reshape(-1, 3).astype(float)).astype(np.float32).ravel())
    s.now = s.mw; Q = np.empty(len(o.data.vertices) * 3, np.float32); ks.reference_key.data.foreach_get('co', Q); C.put(o, Q.reshape(-1, 3))

def bend(ob, f, v):
    """The parts of a face item (name -> object) by these values. Returns what to say about it."""
    for n in [n for n in ob if v['wash'] and n.startswith('blush')]: bpy.data.objects.remove(ob.pop(n))
    if not any(v[k] for k in PARAMS): return []
    s = Bend(ob, f, v); was = {n: K.xyz(o) for n, o in ob.items()}; F0 = s.V; T = s.T; said = []; own = [n for n in ob if n.startswith(('brow', 'iris', 'blush'))]
    wide = {}; mk = ob['mouth_ink'].data.shape_keys
    for kb in mk.key_blocks if mk else (): Q = np.empty(len(kb.data) * 3, np.float32); kb.data.foreach_get('co', Q); wide[kb.name] = max(float(np.ptp(Q[::3])) / 2, s.mw)
    for n, o in ob.items():
        if n not in own: through(o, s, wide)
    F1 = K.xyz(s.F); lp = ob.get('mouth_lips'); G0, G1, GT = (F0, F1, T) if lp is None else (np.vstack([F0, was['mouth_lips']]), np.vstack([F1, K.xyz(lp)]), np.vstack([T, X.tris([tuple(p.vertices) for p in lp.data.polygons]) + len(F0)]))      # the skin round the mouth is a part of its own
    for n in own:
        o = ob[n]; e = s.eyes[0 if n.endswith('.L') else 1]
        if n.startswith('iris'):
            pl = ob['eye' + n[4:]]; PT = X.tris([tuple(p.vertices) for p in pl.data.polygons]); c = e.iris; c1 = s.jaw(s.flat(c[None]))[0]; k = 1 + .17 * v['size'] + .16 * v['iris_size']; h = max(e.r) / 12
            def go(Q, B, c=c, c1=c1, k=k, a=was['eye' + n[4:]], b=K.xyz(pl)): R = c1 + (Q[:, [0, 2]] - c) * k; y = s.ride(Q, R, a, b, PT, h); return np.stack([R[:, 0], y, R[:, 1]], 1)
        elif n.startswith('blush'):                                      # keeps its shape
            c = was[n][:, [0, 2]].mean(0); sh = s.jaw(s.flat(c[None]))[0] - c
            def go(Q, B, sh=sh): R = Q[:, [0, 2]] + sh; y = s.ride(Q, R, G0, G1, GT, .05 * s.H); return np.stack([R[:, 0], y, R[:, 1]], 1)
        else:
            B = was[n][:, [0, 2]]; c = B.mean(0); t = np.linalg.svd(B - c)[2][0]; t = t * (np.sign(t[0]) or 1); nn = A([-t[1], t[0]]); a_, b_ = (B - c) @ t, (B - c) @ nn; mid = np.polyval(np.polyfit(a_, b_, 2), a_); l = np.ptp(a_) / 2; fat = v['brow_thick']; D = nn * ((b_ - mid) * (.055 * e.a / abs(b_ - mid).max() * fat if fat > 0 else .5 * fat))[:, None]; sh = s.jaw(s.eye(c[None]))[0] - c      # thicker on both sides of its own line
            def go(Q, B3, c=c, D=D, sh=sh, sd=e.sd, l=l): P = Q[:, [0, 2]] + D; x = (P[:, 0] - c[0]) * sd; R = P + sh; R[:, 1] += v['brow_up'] * .30 * s.eyes[0].a + v['brow_tilt'] * .30 * x; y = s.ride(Q, R, F0, F1, T, .1 * l); return np.stack([R[:, 0], y, R[:, 1]], 1)
        keys(o, go)
    ar = lambda V: (lambda p, q: p[:, 0] * q[:, 2] - p[:, 2] * q[:, 0])(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); a0, a1 = ar(F0), ar(F1); big = abs(a0) > .3 * np.median(abs(a0)); n = int((big & (a1 * a0 < 0)).sum()); return said + ([f'face: {n} triangles of skin folded over, gentler values'] if n > 2 else [])

# ------------------------------------------------------------ paint
LUM = (.299, .587, .114)
def rgb(h): return A([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
def lab(c):
    l = np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4); m = np.cbrt(np.maximum(l @ A([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]]).T, 0)); return m @ A([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]]).T
def unlab(L):
    m = (L @ A([[1, .3963377774, .2158037573], [1, -.1055613458, -.0638541728], [1, -.0894841775, -1.2914855480]]).T) ** 3; l = np.clip(m @ A([[4.0767416621, -3.3077115913, .2309699292], [-1.2684380046, 2.6097574011, -.3413193965], [-.0041960863, -.7034186147, 1.7076147010]]).T, 0, 1); return np.where(l <= .0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - .055)

class Paper:
    """The picture some parts share, and where on her each of its texels lies."""
    def __init__(s, obs):
        m = obs[0].data.materials[0]; s.t = next(n for n in m.node_tree.nodes if n.type == 'TEX_IMAGE'); im = s.im = s.t.image; s.w, s.h = im.size; p = np.empty(s.w * s.h * 4, np.float32); im.pixels.foreach_get(p); s.p = p.reshape(s.h, s.w, 4); s.at = np.full((s.h, s.w, 3), np.nan, np.float32); s.on = np.zeros((s.h, s.w), bool)
        for o in obs: s.lay(o)
    def lay(s, o, edge=2.):
        o.data.calc_loop_triangles(); L = o.data.loop_triangles; uv = np.empty(len(o.data.loops) * 2, np.float32); o.data.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2) * [s.w, s.h] - .5; V = K.xyz(o); near = np.full((s.h, s.w), np.inf)
        for t in L:
            q = uv[list(t.loops)]; P = V[list(t.vertices)]; d = (q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[1, 1] - q[0, 1]) * (q[2, 0] - q[0, 0])
            if abs(d) < 1e-6: continue
            x0, y0 = np.maximum(np.floor(q.min(0) - edge).astype(int), 0); x1, y1 = np.minimum(np.ceil(q.max(0) + edge).astype(int) + 1, [s.w, s.h])
            if x1 <= x0 or y1 <= y0: continue
            gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); w = np.stack([((q[(i + 1) % 3, 0] - gx) * (q[(i + 2) % 3, 1] - gy) - (q[(i + 1) % 3, 1] - gy) * (q[(i + 2) % 3, 0] - gx)) / d for i in range(3)], -1); hi = [abs(d) / max(np.linalg.norm(q[(i + 2) % 3] - q[(i + 1) % 3]), 1e-6) for i in range(3)]; out = np.maximum(-(w * hi).min(-1), 0); n = near[y0:y1, x0:x1]; k = (out <= edge) & (out < n)      # a little over the edge too, or the old colour shows in the seam
            n[k] = out[k]; s.at[y0:y1, x0:x1][k] = (w[k] @ P); s.on[y0:y1, x0:x1] |= k
    def keep(s, only=None):
        i = bpy.data.images.new(s.im.name, s.w, s.h, alpha=True); i.pixels.foreach_set(np.clip(s.p, 0, 1).astype(np.float32).ravel()); i.pack()
        for o in only or [None]:
            if o is None: s.t.image = i; s.im = i
            else: m = o.data.materials[0].copy(); o.data.materials[0] = m; next(n for n in m.node_tree.nodes if n.type == 'TEX_IMAGE').image = i
    def lay_on(s, a, col, k=None):
        """This colour with strength a (one a texel of k)."""
        k = s.on if k is None else k; s.p[k, :3] += (A(col) - s.p[k, :3]) * a[:, None]

def fill(p, ok):
    """Colours for the texels that are not ok, from those round them (coarser and coarser)."""
    if ok.all() or min(ok.shape) < 2: return p
    h, w = ok.shape; H, W = (h + 1) // 2, (w + 1) // 2; q = np.zeros((H * 2, W * 2, 3)); k = np.zeros((H * 2, W * 2)); q[:h, :w] = p * ok[..., None]; k[:h, :w] = ok; q = q.reshape(H, 2, W, 2, 3).sum((1, 3)); k = k.reshape(H, 2, W, 2).sum((1, 3)); c = fill(q / np.maximum(k, 1e-9)[..., None], k > 0)
    y, x = (np.arange(h) - .5) / 2, (np.arange(w) - .5) / 2; i, j = np.clip(np.floor(y).astype(int), 0, H - 1), np.clip(np.floor(x).astype(int), 0, W - 1); i1, j1 = np.minimum(i + 1, H - 1), np.minimum(j + 1, W - 1); a, b = np.clip(y - i, 0, 1)[:, None, None], np.clip(x - j, 0, 1)[None, :, None]; up = (c[i][:, j] * (1 - b) + c[i][:, j1] * b) * (1 - a) + (c[i1][:, j] * (1 - b) + c[i1][:, j1] * b) * a; return np.where(ok[..., None], p, up)
def grow(m, n):
    for _ in range(n): m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    return m

def irises(ob, v):
    """The colour of the eyes, and a round pupil."""
    if not (v['iris'] or v['iris2'] or v['pupil']): return
    L, R = ob['iris.L'], ob['iris.R']; pg = [Paper([o]) for o in (L, R)]; shared = (pg[0].on & pg[1].on).mean() > .5 * pg[0].on.mean(); ask = lambda j: (v['iris'] and v['iris'][j], v['iris2'] and v['iris2'][j]); two = shared and ask(0) != ask(1)      # both eyes on one place of the picture: two colours need two pictures
    for j, o in enumerate((L, R)):
        if j and shared and not two: break
        g = pg[j]
        if j and not two: g.p = pg[0].p                                  # one picture, two places
        q = g.at[g.on]; B = K.xyz(o); c, r = (B.min(0) + B.max(0)) / 2, np.ptp(B, 0) / 2; x, z = (q[:, 0] - c[0]) / r[0], (q[:, 2] - c[2]) / r[2]; rr = np.hypot(x, z); p = g.p[g.on, :3].astype(float); lb = lab(p); ch = np.hypot(lb[:, 1], lb[:, 2]); white = ss((lb[:, 0] - .86) / .08) * (1 - ss((ch - .05) / .06))
        dark = (lb[:, 0] < .38) & (rr < 1.02) & ((abs(x) < .4) | (rr < .55)) & ((rr < .8) | (abs(x) < .2))
        if v['pupil'] and .01 < dark.mean() < .22:                         # one that is round and large already stays
            ink = np.median(p[dark], 0) if dark.sum() > 20 else A([.1, .07, .09]); M = np.zeros_like(g.on); M[g.on] = dark; M = grow(M, max(3, g.w // 200)); W = np.zeros_like(M); W[g.on] = white > .3; M &= ~W; P = fill(g.p[..., :3].astype(float), g.on & ~M); p = P[g.on]; rad = .42 * min(r[0], r[2]); d = np.hypot(q[:, 0] - c[0], q[:, 2] - c[2]); p += (ink - p) * (fade(d, rad * .96, rad * .08) * (1 - white))[:, None]; lb = lab(p); ch = np.hypot(lb[:, 1], lb[:, 2])
        a, b = ask(j)
        if a or b:
            k = (lb[:, 0] > .42) & (white < .1) & (rr < .9); k = k if k.sum() > 50 else white < .1; w = ch[k] + 1e-3; md = lambda y: (lambda i: y[i][np.searchsorted(np.cumsum(w[i]), w.sum() / 2)])(np.argsort(y)); m = A([md(lb[k][:, i]) for i in range(3)]); m[0] = np.percentile(lb[k][:, 0], [20, 80]).mean(); Cm = max(np.hypot(*m[1:]), .02); new = np.zeros_like(lb); share = ss((.25 - z) / .75) if b else np.zeros(len(z))
            for col, part in ((a, 1 - share), (b, share)):
                if col is None: new += lb * part[:, None]; continue
                t = lab(rgb(col)[None])[0]; Ct = np.hypot(*t[1:]); y = np.where(lb[:, 0] <= m[0], t[0] * lb[:, 0] / m[0], t[0] + (lb[:, 0] - m[0]) * min(.7, (1 - t[0]) / (1 - m[0]))); k_ = min(Ct / Cm, 2.5); q_ = np.arctan2(lb[:, 2], lb[:, 1]) - math.atan2(m[2], m[1]); q_ = .5 * ((q_ + math.pi) % (2 * math.pi) - math.pi) + math.atan2(t[2], t[1])
                new += np.stack([y, ch * k_ * np.cos(q_), ch * k_ * np.sin(q_)], 1) * part[:, None]      # hue turned, half as far apart: a painted second tone stays a second tone
            n = np.hypot(new[:, 1], new[:, 2]); new[:, 1:] *= (np.minimum(n, .26) / np.maximum(n, 1e-6))[:, None]; p = p + (unlab(new) - p) * (1 - white)[:, None]
        g.p[g.on, :3] = p; g.keep([o] if two else None)
        if shared and not two and j == 0: break

def recolour(ob, a, b):
    """Skin of colour a round the mouth becomes b: it lies in the mouth's picture, with tongue and teeth that keep theirs (wear.reskin does the face's)."""
    if 'mouth_lips' in ob: g = Paper([ob['mouth_lips']]); c = g.p[g.on, :3]; l = c / np.maximum(c.max(1, keepdims=True), 1e-3); w = 1 - ss((np.linalg.norm(l - a / a.max(), axis=1) - .10) / .16); g.p[g.on, :3] = np.clip(c * (1 + (b / np.maximum(a, 1e-3) - 1) * w[:, None]), 0, 1); g.keep()

def wash(ob, f, v, skin):
    """What was painted on her own character comes off; before the skin gets another colour, since it is told from skin by its colour."""
    if v['wash']: paint(ob, f, dict(v, iris=None, iris2=None, pupil=None, brow=None, marks=[]), skin, True)
def paint(ob, f, v, skin, washing=False):
    """Eyes, brows and marks; after the bending and after her skin has its colour."""
    irises(ob, v)
    if v['brow']: g = Paper([o for n, o in ob.items() if n.startswith('brow')]); l = g.p[g.on, :3] @ A(LUM); g.p[g.on, :3] = rgb(v['brow']) * np.clip(l / max(np.percentile(l, 75), 1e-3), 0, 1.15)[:, None]; g.keep()      # what is darker in it stays darker
    if not (washing or v['marks']): return []
    s = Bend(ob, f, {k: 0. for k in PARAMS}); H, U = s.H, s.U; by = {}; said = []
    for n in (f['part'], 'mouth_lips'):
        if n in ob: by.setdefault(ob[n].data.materials[0].name, []).append(ob[n])
    pages = [Paper(o) for o in by.values()]; [setattr(g, 'face', np.abs(np.median(g.p[g.on, :3], 0) - skin).max() < .07) for g in pages]; ink = K.xyz(ob['mouth_ink']); lum = lambda p: p @ A(LUM)
    def each(fn):
        """fn(x from the middle, z, place, page, texels) on every page, the front of her only."""
        for g in pages: k = g.on.copy(); q = g.at[g.on]; k[g.on] = q[:, 1] < s.deep(q[:, [0, 2]]) + .35 * f['W']; q = g.at[k]; fn(q[:, 0] - s.mid, q[:, 2], g, k)
    cheek = lambda e: (e.c[0] - s.mid + .25 * e.a * e.sd, max(e.c[1] - e.b - .42 * e.a, (e.c[1] - e.b + s.m[1]) / 2))
    if washing:
        def off(x, z, g, k):
            p = g.p[k, :3]; l = lum(p); M = np.zeros(len(x), bool); near = np.min([np.hypot(e.out(np.c_[x + s.mid, z])[0] / (1.25 * e.a), e.out(np.c_[x + s.mid, z])[1] / (e.b + .2 * e.a)) for e in s.eyes], 0)
            spot = (l < lum(skin) - .12) & (z < s.m[1] - .03 * H) & (z > s.chin + .12 * H) & (abs(x + s.mid - s.m[0]) < .6 * U) & g.face; red = (p[:, 0] - p[:, 1] > skin[0] - skin[1] + .035) & (l > .45) & (near > .72) & g.face
            for e in s.eyes: M |= red & (np.hypot(x - e.c[0] + s.mid, z - e.c[1]) < 2.1 * e.a) & (abs(x) > .3 * U) & (z > s.m[1] - .2 * H)
            for e in s.eyes: cx, cz = cheek(e); M |= (g is pages[0]) & (np.hypot((x - cx) / (1.25 * e.a), (z - cz) / (.62 * e.a)) < 1) & (z < e.c[1] - e.b - .16 * e.a) & (np.hypot(x - s.m[0] + s.mid, z - s.m[1]) > .3 * U)
            fur = (p[:, 0] - p[:, 2] < .45 * (skin[0] - skin[2])) & (l > .22) & (near > 1.); furry = fur.mean() > .04; fur &= furry; m = np.zeros_like(g.on); m[k] = fur | spot | red & M; m = grow(m, 5); d = np.zeros_like(m); d[k] = l < .2; m &= ~d; m[k] |= M; m &= g.on; ok = np.zeros_like(m); ok[k] = (abs(p - skin).max(1) < (.05 if furry else .16)) & (near > 1.); ok &= ~grow(~g.on, 3) & ~m      # filled in from clean skin only
            g.p[..., :3] = np.where(m[..., None], fill(g.p[..., :3].astype(float), ok), g.p[..., :3])
        each(off)
    for word, x_, col, size in v['marks']:
        c = rgb(col) if col else None
        if word == 'mole':
            a, _, sd = x_.partition('.'); i = 1 if sd == 'L' else -1; e = s.eyes[0 if sd == 'L' else 1]; at = {'eye': (e.c[0] - s.mid + .62 * e.a * i, e.c[1] - e.b - .42 * e.a), 'cheek': (e.c[0] - s.mid + .75 * e.a * i, (e.c[1] - e.b + s.m[1]) / 2), 'mouth': (s.m[0] - s.mid + i * (.75 * s.mw + .08 * U), s.m[1] - .13 * H), 'chin': (.12 * U, s.chin + .30 * H)}[a]; r = .036 * U * size
            each(lambda x, z, g, k: g.lay_on(fade(np.hypot(x - at[0], (z - at[1]) * 1.1), r * .75, r * .5) * .92, c if c is not None else skin * .22, k))
        elif word == 'freckles':
            n = int(10 + 26 * x_); R = np.random.default_rng(7); e = s.eyes[0]; P = np.stack([R.uniform(-1, 1, n * 3), R.normal(0, .42, n * 3)], 1); Q = []      # the same dots every time; none on another
            for a, b in P:
                q = (a * (abs(e.c[0] - s.mid) + .7 * e.a), cheek(e)[1] + b * .32 * e.a * (.55 + .45 * abs(a)))
                if len(Q) < n and not (abs(q[0] + s.mid - s.m[0]) < 1.25 * s.mw and abs(q[1] - s.m[1]) < .13 * H) and all(math.hypot(q[0] - u[0], q[1] - u[1]) > .1 * U for u in Q): Q.append((*q, R.uniform(.55, 1.)))
            def dots(x, z, g, k):
                al = np.zeros(len(x))
                for a, b, r in Q: r_ = .029 * U * r * size; i = (abs(x - a) < 2 * r_) & (abs(z - b) < 2 * r_); al[i] = np.maximum(al[i], fade(np.hypot(x[i] - a, z[i] - b), .4 * r_, .9 * r_) * (.5 + .5 * x_) * r)
                g.lay_on(al, c if c is not None else skin * [.66, .47, .38], k)
            each(dots)
        elif word == 'blush':
            def bl(x, z, g, k):
                al = np.zeros(len(x))
                for e in s.eyes: cx, cz = cheek(e); al = np.maximum(al, 1 - ss(np.hypot((x - cx) / (1.05 * e.a * size), (z - cz) / (.55 * e.a * size))))
                g.lay_on(al * x_ * .8, c if c is not None else np.clip(skin * [1.02, .66, .66], 0, 1), k)
            each(bl)
        elif word == 'shadow':
            lash = {}
            for e, sd in zip(s.eyes, 'LR'):
                Q = [X.dense(K.xyz(o), X.tris([tuple(p.vertices) for p in o.data.polygons])) for n, o in ob.items() if n.startswith('lash') and n.endswith('.' + sd)]; Q = np.vstack(Q); lash[e.sd] = np.stack(e.out(Q[:, [0, 2]]), 1)
            def lid(x, z, g, k):
                al = np.zeros(len(x))
                for e in s.eyes:
                    X_, Z_ = e.out(np.c_[x + s.mid, z]); R = e.ring; rx = (R[:, 0] - e.c[0]) * e.sd; rz = R[:, 2] - e.c[1]; o = np.argsort(rx); gx = np.linspace(-e.a, e.a, 41); up = A([np.interp(t, *(lambda q: (q[:, 0], q[:, 1]))(A(sorted((a, b) for a, b in zip(rx, rz) if b > np.interp(a, [rx[o[0]], rx[o[-1]]], [rz[o[0]], rz[o[-1]]]) - 1e-9)))) for t in gx]); t = lash[e.sd]; up = np.maximum(up, np.nan_to_num(A([np.percentile(t[abs(t[:, 0] - a) < .06 * e.a, 1], 80) if (abs(t[:, 0] - a) < .06 * e.a).sum() > 3 else np.nan for a in gx]), nan=-1)); up = np.array([up[max(0, i - 2):i + 3].max() for i in range(41)]); g_ = np.exp(-(np.arange(-8, 9) / 4.) ** 2); up = np.convolve(np.pad(up, 8, 'edge'), g_ / g_.sum(), 'valid'); h = Z_ - np.interp(X_, gx, up); q = X_ / e.a      # from the upper edge of the lash line on
                    top = .36 * e.a * np.interp(q, [-1.1, -.6, .2, .9, 1.5], [.35, .7, 1, 1.05, .5]) * size; al = np.maximum(al, (1 - ss(h / top)) * fade(-q, .85, .3) * np.where(q > .9, 1 - ss((q - .9) / .65), 1) * (h > -.3 * e.a))
                g.lay_on(al * .68 * ss((lum(g.p[k, :3]) - .3) / .25), c if c is not None else rgb(x_), k)      # not over ink
            each(lid)
        elif word == 'lips':
            mx = np.linspace(-1, 1, 25); I = ink[np.argsort(ink[:, 0])]; line = A([I[abs((I[:, 0] - s.m[0]) / s.mw - t) < .12][:, 2].mean() if (abs((I[:, 0] - s.m[0]) / s.mw - t) < .12).any() else np.nan for t in mx]); line = np.interp(mx, mx[~np.isnan(line)], line[~np.isnan(line)]); g_ = np.exp(-(np.arange(-4, 5) / 1.6) ** 2); line = np.convolve(np.pad(line, 4, 'edge'), g_ / g_.sum(), 'valid'); grin = s.mw > .75 * U or line[12] - min(line[7], line[17]) > .12 * s.mw; full = min(.34 * s.mw, .075 * H) * size      # a wide grin or a cat's mouth gets a lower lip in its middle only
            def lp(x, z, g, k):
                q = (x + s.mid - s.m[0]) / (s.mw * (.5 if grin else .92)); h = z - np.interp((x + s.mid - s.m[0]) / s.mw, mx, line); e_ = np.sqrt(np.clip(1 - q ** 2, 0, 1)); up = full * (.0 if grin else .62) * e_ * (1 - .28 * np.exp(-(q / .16) ** 2)) + 1e-6; dn = full * e_ + 1e-6; al = np.where(h > 0, fade(h, up * .8, up * .3), fade(-h, dn * .7, dn * .5)) * (abs(q) < 1); g.lay_on(al * .8, rgb(x_), k); gl = np.exp(-((q - .15) / .28) ** 2) * np.exp(-((h + .5 * dn) / (.2 * dn)) ** 2) * (abs(q) < 1); g.lay_on(gl * .35, [1, .95, .93], k)
            each(lp)
    for g in pages: g.keep()
    return said

if __name__ == '__main__':
    print(__doc__.split('\n\nHow:')[0] + '\n\n| slider | from | to | |\n|---|---|---|---|'); [print(f'| `{k}` | {d[0]:g} | {d[1]:g} | {d[2]} |') for k, d in PARAMS.items()]
    print('\npresets: ' + '; '.join(f'`{n}` (' + ', '.join(f'{k} {x:g}' for k, x in p.items()) + ')' for n, p in PRESETS.items())); print('\nmarks:'); [print(f'- `{k}` (default {d[0]}): {d[1]}') for k, d in MARKS.items()]
