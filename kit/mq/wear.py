"""A look put together from items (cut.py) on a frame: no modelling, no fitting by hand.
  blender -b --disable-autoexec -P mq/wear.py -- WORKSPACE LIB      reads WORKSPACE/look.json, writes out/model.blend, build.json, model.glb; then ./mq.sh rig and the clips as for any character

look.json: {"frame": "chibi", "wear": ["face/kaede", "ears/human", "hair/calico_bob", "top/kosode", "bottom/hakama", "waist/obi_bow", "shoes/zori"],
            "shape": {"legs": 1.1, "bust": 0.5}, "tint": {"hair": "#c86a7a", "bottom/hakama": "#7a2f4d"}, "skin": "#f3c9a8", "without": ["bow_*"],
            "cage": {"hair/calico_bob": {"crown": {"wide": 1.08}, "top": {"up": -10}}}}
  params: numbers of a part turned for her: {"dress/knit": {"length": 1}}; that version is built from the part's model.py (its param() lines say what there is) and lies in the library as SLOT/NAME@length=1.
  face: her face, a preset or sliders, eye colour and painted marks, visage.py: {"preset": "gentle", "iris": "#5a86d8", "marks": ["freckles"]}. build: her figure, a preset or its controls (height, weight, bust, muscle ...), figure.py: {"preset": "curvy", "height": 1.05}. cage: a piece bent to fit her by a few named handles, cage.py. size: a hat larger or smaller, {"hat/helmet": 1.3}: one that was cut for thinner hair presses this hair flat, and her head looks squeezed; with the cage bring it down and forward until its rim covers where the hair ends. shape: item shortcuts (shape.py) and dress.SLIDERS, 1 as the frame is (bust, belly, seat: 0). tint: a slot, an item or a part ("hair_ribbon*"; null: it keeps its own colours). skin: another skin; else the face's own, and the body takes it."""
import bpy, sys, os, json, math, functools
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mq import dress as D
from mq import fit as K
from mq import cut as C
from mq import cage as G, shape as SH
from mq import figure as FG
from mq import visage as VS
from mq import outline as O
from mq import hang as H
from mq import fasten as FS
from mq import over as OV, zones
A = np.array
HAIR = ('hair', 'hair_top', 'hair_ornament')
BARE = 250     # scalp seen beside a hat, in thousandths of her face's height squared: above this the crown is needed
SOFT_OUT = ('under', 'socks', 'bottom', 'dress', 'top', 'waist', 'neck', 'arm')      # cloth that lies over cloth, by its layer

def picture(o): return next(n for n in o.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE')
def pixels(im): p = np.empty(len(im.pixels), np.float32); im.pixels.foreach_get(p); return p.reshape(-1, 4)
def rgb(h): return A([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
def surface(obs):
    """The colours these parts show and how much of each: read where their faces lie on the picture, not from what is left over in it."""
    C, G = [], []
    for o in obs:
        im = picture(o).image; w, h = im.size; p = pixels(im).reshape(h, w, 4); uv = np.empty(len(o.data.loops) * 2, np.float32); o.data.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
        for q in o.data.polygons: u, v = uv[list(q.loop_indices)].mean(0); C.append(p[int(np.clip(v * h, 0, h - 1)), int(np.clip(u * w, 0, w - 1)), :3]); G.append(q.area)
    return A(C), A(G)
def main_colour(obs):
    """The colour most of their surface has, lines and shadows aside."""
    C, G = surface(obs); u, i = np.unique((C * 14).astype(int), axis=0, return_inverse=True); i = i.ravel(); c = np.median(C[i == np.bincount(i, G).argmax()], 0); return np.median(C[np.linalg.norm(C - c, axis=1) < .09], 0)
def reskin(obs, a, b):
    """Skin of colour a becomes b, its lines and shades with it; what is no skin (nails, what is painted under the clothes) stays."""
    for m in {o.data.materials[0] for o in obs}:
        t = next(n for n in m.node_tree.nodes if n.type == 'TEX_IMAGE'); p = pixels(t.image); c = p[:, :3]; l = c / np.maximum(c.max(1, keepdims=True), 1e-3); la = a / a.max(); w = 1 - K.smooth((np.linalg.norm(l - la, axis=1) - .10) / .16)
        q = l[:, 2] / np.maximum(l[:, 1], 1e-3); w = np.maximum(w, K.smooth((l[:, 1] - .30) / .08) * (1 - K.smooth((l[:, 1] - .90) / .05)) * K.smooth((q - .62) / .08) * (1 - K.smooth((q - 1.08) / .10)) * (l[:, 0] > .999) * K.smooth((c.max(1) - .25) / .12))      # the red of a fold or a blush in light skin is skin too: it would glow pink in brown skin
        p[:, :3] = np.clip(c * (1 + (b / np.maximum(a, 1e-3) - 1) * w[:, None]), 0, 1)
        i = bpy.data.images.new(t.image.name, *t.image.size, alpha=True); i.pixels.foreach_set(p.ravel()); i.pack(); t.image = i

def tone(obs):
    """How light the outside of these parts is: two thirds up from their darkest, since a lining is as large as the cloth over it and darker."""
    C, G = surface(obs); l = C @ A([.299, .587, .114]); k = l.argsort(); return float(l[k][np.searchsorted(np.cumsum(G[k]) / G.sum(), .66)])
def dye(obs, col, ref, whole=None):
    """These parts in another colour: what was as light as `ref` (tone) becomes col, darker stays darker and lighter lighter. One ref for hair and its crown, or two items of one head would differ."""
    if isinstance(col, dict):
        z = np.concatenate([K.xyz(o)[:, 2] for o in whole or obs])
        return zones.colour(obs, col, ref, (z.min(), z.max()))
    c = rgb(col); lum = A([.299, .587, .114]); r = max(ref, 1e-3)
    for m in {o.data.materials[0] for o in obs}:
        t = next(n for n in m.node_tree.nodes if n.type == 'TEX_IMAGE'); p = pixels(t.image); k = (p[:, :3] @ lum / r)[:, None]; d = np.clip(k, 0, 1); l = np.clip(k - 1, 0, 1); p[:, :3] = np.clip(c * d + (1 - c * d) * l * .8, 0, 1)
        i = bpy.data.images.new(t.image.name, *t.image.size, alpha=True); i.pixels.foreach_set(p.ravel()); i.pack(); t.image = i

def under_hat(X, hat, skull, gap=.004, inner=False, ease=0.):
    """Hair pressed in where a hat is: seen from the skull's middle, nothing of it may be further out than the hat's inside. inner: a scalp under hair, which has many layers: only what stands out through the outermost goes in."""
    c = Vector(skull.c); k = np.ones(len(X)); n = 0
    for i, x in enumerate(X):
        d = Vector(x) - c; r = d.length
        if r < 1e-6: continue
        if inner:
            h = hat.ray_cast(c + d / r * .5, -d / r, .5); h = (h[0], 0, 0, .5 - h[3]) if h[0] is not None else (None,)
            if h[0] is not None and h[3] < .6 * r: continue            # a lock far below, not the hair over this place
        else: h = hat.ray_cast(c, d / r, r + .03)
        if h[0] is not None: k[i] = min(1., (h[3] - gap) / r); n += k[i] < 1
    if ease and (k < .995).any():                                                          # what looks out under the rim comes out from under it by a slope (and so between a hat's own layers, padding and dome): pressed only as far as the hat goes, the hair stood out again below it like a sawn-off wall
        U = (X - skull.c) / np.maximum(np.linalg.norm(X - skull.c, axis=1), 1e-6)[:, None]; at = np.flatnonzero(k < .995); t, j = K.cKDTree(U[at]).query(U, k=range(1, min(160, len(at)) + 1), distance_upper_bound=ease); v = np.where(np.isfinite(t), 1 - (1 - np.r_[k[at], 1.][j]) * (1 - K.smooth(np.clip((t - .1) / (ease - .1), 0, 1))), 1.)
        v.sort(axis=1); k = np.minimum(k, v[:, :8].mean(1))
    return skull.c + (X - skull.c) * k[:, None], n

def bare_scalp(sc, F_sc, over, H):
    """How much of the scalp one sees, in thousandths of her face's height squared: from sixteen sides, level, a little from above and from below. Under hair it is a last resort, not a head of hair."""
    own = K.tree(sc, F_sc); P = A([sc[list(q)].mean(0) for q in F_sc]); n = A([np.cross(sc[q[2]] - sc[q[0]], sc[q[-1]] - sc[q[1]]) / 2 for q in F_sc]); area = np.linalg.norm(n, axis=1); n /= area[:, None] + 1e-12; n *= np.sign((n * (P - sc.mean(0))).sum(1))[:, None]; most = 0.
    for e in (-15, 5, 25):
        for a in range(0, 360, 45 // 2 + 1):
            a_, e_ = np.radians([a, e]); d = A([np.sin(a_) * np.cos(e_), -np.cos(a_) * np.cos(e_), np.sin(e_)]); see = 0.
            for p, m, w in zip(P, n, area):
                if m @ d > .15:
                    o = Vector(p + m * .0005)
                    if own.ray_cast(o, Vector(d), 2.)[0] is None and all(t.ray_cast(o, Vector(d), 2.)[0] is None for t in over): see += w * (m @ d)
            most = max(most, see)
    return most / H ** 2 * 1000

def close_under(o, sc, faces, neck, chin, H):
    """The head closed from below: the scalp ends at the nape and a face at its jaw, and between the two and the neck one looked into an empty head from the side and from behind. A shallow bowl from the neck up to
    whatever comes first going out, face or scalp; skin where it meets the face, hair behind. It is part of the scalp's mesh, whose picture has hair in its left half and skin in its right."""
    n = 32; me = o.data; old = [tuple(p.vertices) for p in me.polygons]; own = K.tree(sc, old); top = neck[:, 2].max(); ring = neck[neck[:, 2] > top - .012 * H / .08]; c = A([*ring[:, :2].mean(0), 0]); rn = np.linalg.norm(ring - c - [0, 0, 1] * ring, axis=1).mean(); lo = top - .16 * H; O_, skin = [], []
    for j in range(n):
        az = 2 * math.pi * j / n; d = A([math.sin(az), -math.cos(az), 0.]); got = None
        for z in np.arange(max(lo, chin - .05 * H), chin + 1.6 * H, .03 * H):
            hit = [(h[3], k) for k, t in enumerate((faces, own)) if (h := t.ray_cast(Vector(c + [0, 0, z]), Vector(d), .6))[0] is not None and h[3] > rn]
            if hit: got = (min(hit), z); break
        if got is None: return 0
        (r, k), z = got; O_.append((max(r - .03 * H, rn * 1.05), z + .03 * H)); skin.append(k == 0)
    R = A(O_); R[:, 1] = np.maximum(R[:, 1], lo); R[:, 1] = np.minimum(R[:, 1], np.maximum(np.maximum(np.roll(R[:, 1], 1), np.roll(R[:, 1], -1)), lo)); V, F_, sk = [], [], []; T = (0., .3, .65, 1.)
    for t in T:
        for j, (r, z) in enumerate(R): az = 2 * math.pi * j / n; q = rn * .6 + (r - rn * .6) * t; V.append(c + [math.sin(az) * q, -math.cos(az) * q, lo + (z - lo) * t ** 2])
    for i in range(len(T) - 1):
        for j in range(n): k = (j + 1) % n; F_.append((i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j)); sk.append(skin[j] and skin[k])
    a_ = [abs((360 * j / n + 180) % 360 - 180) for j in range(n)]; up = R.copy()      # below the ears the face's back edge and the scalp's front edge do not meet either: there the bowl's rim goes on up behind both, skin wherever it stands behind the face: that edge is cut in steps, and hair behind it showed every one
    was = skin
    for i in range(1, 5):
        now = []
        for j in range(n):
            az = 2 * math.pi * j / n; z = up[j][1] + .14 * H; hit = [(h[3], q) for q, t in enumerate((faces, own)) if (h := t.ray_cast(Vector(c + [0, 0, z]), Vector([math.sin(az), -math.cos(az), 0.]), .6))[0] is not None and h[3] > rn]; now.append(bool(hit) and min(hit)[1] == 0); up[j] = (min(hit)[0] - .03 * H if hit else up[j][0], z); V.append(c + [math.sin(az) * up[j][0], -math.cos(az) * up[j][0], z])
        for j in range(n):
            k = (j + 1) % n; b_ = (len(T) - 2 + i) * n
            if 55 <= a_[j] <= 125 and 55 <= a_[k] <= 125: F_.append((b_ + j, b_ + k, b_ + n + k, b_ + n + j)); sk.append(was[j] or was[k] or now[j] or now[k])
        was = now
    V = A(V); q = V[list(F_[0])]
    if np.cross(q[1] - q[0], q[2] - q[0])[2] > 0: F_ = [f[::-1] for f in F_]
    b = len(sc); smooth = [p.use_smooth for p in me.polygons]; m = me.materials[0]; me.clear_geometry(); me.from_pydata(np.vstack([sc, V]).tolist(), [], old + [tuple(x + b for x in f) for f in F_]); me.polygons.foreach_set('use_smooth', [True] * len(me.polygons)); me.uv_layers or me.uv_layers.new(name='UVMap'); uv = me.uv_layers[0].data
    if not me.materials: me.materials.append(m)
    for p in me.polygons:
        x0 = .6 if p.index >= len(old) and sk[p.index - len(old)] else .1
        for a, l in enumerate(p.loop_indices): uv[l].uv = (x0 + .3 * (a % 4 in (1, 2)), .1 + .8 * (a % 4 in (2, 3)))
    me.update(); C.weigh(o, [[('head', 1.)]] * len(me.vertices)); return len(F_)

def main(crown=False):
    a = sys.argv[sys.argv.index('--') + 1:]; ws, lib = map(os.path.abspath, a[:2]); L = json.load(open(ws + '/look.json')); os.makedirs(ws + '/out', exist_ok=True); bpy.ops.wm.read_factory_settings(use_empty=True)
    F = C.Frame(lib, L['frame']); bd, bad = FG.resolve(L.get('build'), L['frame']); body_sh, pieces, errors = SH.split(L.get('shape', {}), L['wear']); bad += errors; sh = dict(D.SLIDERS, **body_sh); bad += [f'no slider {k}' for k in set(sh) - set(D.SLIDERS)]
    if bad: print('WEAR build:', '; '.join(bad)); sys.exit(1)
    try:
        for t in L.get('tint', {}).values(): zones.check(t)
    except ValueError as e: print('WEAR tint:', e); sys.exit(1)
    vis, bad = VS.resolve(L.get('face'))
    if bad: print('WEAR face:', '; '.join(bad)); sys.exit(1)
    sh = {k: x * FG.sliders(bd).get(k, 1.) if D.SLIDERS[k] else x for k, x in sh.items()}; flesh = any(bd[k] for k in ('weight', 'muscle', 'bust', 'bust_up', 'bust_apart', 'seat', 'belly', 'thighs', 'cheeks'))
    IT = {}; note = []; turned = L.get('params', {}); lost = [k for k in turned if k not in L['wear']]
    if lost: print(f"WEAR params of {', '.join(lost)}: she does not wear that"); sys.exit(1)
    for it in L['wear']:
        q = turned.get(it) or {}; p = f"{lib}/{L['frame']}/{it}" + ('@' + ','.join(f'{k}={q[k]}' for k in sorted(q)) if q else '')      # a part with its numbers turned lies beside it in the library, under those numbers
        if q and os.path.exists(b := f"{lib}/{L['frame']}/{it}/item.json"):
            has = json.load(open(b)).get('params', {}); bad = [f'{k} (it has {", ".join(has) or "none"})' if k not in has else f"{k} goes from {has[k]['lo']} to {has[k]['hi']}" for k in q if k not in has or not has[k]['lo'] <= q[k] <= has[k]['hi']]
            if bad: print(f"WEAR params of {it}: {'; '.join(bad)}"); sys.exit(1)
        if not os.path.exists(p + '/item.json'): print(f'WEAR no item {os.path.relpath(p, lib)}'); sys.exit(1)
        i = json.load(open(p + '/item.json')); i['ob'] = {n: o for n, o in C.load(p + '/item.blend').items() if not K.match(n, L.get('without', []))}; IT[it] = i
        if q and any(k in L.get('tint', {}) for k in (it, i['slot'])):  # dye by the original tone: a longer skirt is no other colour
            was = C.load(f"{lib}/{L['frame']}/{it}/item.blend")
            sample = [o for n, o in was.items() if not any(k == n or '*' in k and K.match(n, [k]) for k in L['tint'])]
            if sample: i['tone'] = tone(sample)
            for o in was.values(): bpy.data.objects.remove(o)
    if (crown or not any(i['slot'] == 'hat' for i in IT.values())) and not any(i['slot'] == 'hair_top' for i in IT.values()):      # hair that was made under a hat brings the crown it needs without one, or under one that hides less (a table on her head)
        for i in [i for i in IT.values() if i.get('crown')]:
            p = f"{lib}/{L['frame']}/{i['crown']}"
            if os.path.exists(p + '/item.json'): j = json.load(open(p + '/item.json')); j['ob'] = {n: o for n, o in C.load(p + '/item.blend').items() if not K.match(n, L.get('without', []))}; IT[i['crown']] = j; note.append('with ' + i['crown'])
            else: note.append(f"no crown {i['crown']} in the library: a bare scalp shows")
    for i in IT.values():
        if i['slot'] in SOFT_OUT: i['stiff'] = FS.groups({n: K.xyz(o) for n, o in i['ob'].items()}, i.get('kinds', {}), F.info['joints'], [g for g in i['stiff'] if any(n in i['ob'] for n in g)])      # a part modelled for the kit names no solid things; its words do
    of = lambda *s: [i for i in IT.values() if i['slot'] in s]; face = next(iter(of('face')), None); scalp = F.ob['scalp']; X = lambda i: {n: K.xyz(o) for n, o in i['ob'].items()}
    def set_(i, V, old):
        """New places for the points of an item; its shape keys keep their distance to them."""
        for n, o in i['ob'].items():
            d = V[n] - old[n]; C.through(o, lambda Q, d=d: Q + d)
    def join(i, skip=()): V, Q, k = [], [], 0; [(V.append(K.xyz(o)), Q.extend([[j + k for j in p.vertices] for p in o.data.polygons]), k := k + len(o.data.vertices)) for n, o in i['ob'].items() if n not in skip]; return np.vstack(V), Q
    split_ = lambda d: np.vstack(list(d.values()))
    def split(i, V): out = {}; k = 0; [(out.__setitem__(n, V[k:k + len(o.data.vertices)]), k := k + len(o.data.vertices)) for n, o in i['ob'].items()]; return out
    f = face['face'] if face else F.face
    if face and L.get('face'):                                           # before hair and ears are laid round it. The swap face is a set of pictures of the face as it was: it goes
        for n in [n for n, o in face['ob'].items() if o.get('face_mode') == 'swap']: bpy.data.objects.remove(face['ob'].pop(n))
        if face.get('expr'): face['expr'] = dict(face['expr'], swap=[])
        note += VS.bend(face['ob'], f, vis)
    # ears go where this face's cheeks are; hair goes round this face, under the hat and over the clothes
    for i in of('ears'):
        if face and i['name'].startswith('human') and i['of'] != face['of']: old = X(i); dx = f['W'] - (F.face['W'] if i['of'] != F.info['run'] else F.face['W']); set_(i, {n: v + np.stack([np.sign(v[:, 0].mean()) * dx * np.ones(len(v)), 0 * v[:, 0], 0 * v[:, 0]], 1) for n, v in old.items()}, old)
    wide = lambda W: 1 + .5 * (f['W'] / W - 1); mid = lambda Q, k: (Q - [0, F.skull.c[1], 0]) * [k, k, 1] + [0, F.skull.c[1], 0]      # a wider face than the hair was made round: half the way
    skull = K.Skull(F.face, L['frame'], wide(F.face['W'])); sc = mid(K.xyz(scalp), wide(F.face['W'])); hats = [K.tree(*join(h)) for h in of('hat')]
    if face and not hats:                                                # a forehead higher than the skull goes in under it, or it stands through a crown
        o = face['ob'][f['part']]; Q = K.xyz(o); up = K.smooth((Q[:, 2] - f['chin'] - 1.7 * f['H']) / (.5 * f['H']))[:, None]; U = skull.unit(Q); n_ = np.linalg.norm(U, axis=1)[:, None]; d = (skull.back(U * np.minimum(1, .975 / n_)) - Q) * up; C.through(o, lambda P: P + d); note.append(f'forehead in by {np.linalg.norm(d, axis=1).max() * 1000:.0f} mm')
    if hats and not crown: [IT.pop(it) for it, i in list(IT.items()) if i['slot'] == 'hair_top']      # under a hat that hides it the hair ends as it was made (a crown would bulge out through a visor that stands open); if a bare scalp shows after all, everything once more with the crown, see below
    bare_ = not hats or bool(of('hair_top'))
    for i in of('hair', 'hair_top', 'hat', 'hair_ornament'):
        k = wide(i['W'])
        if abs(k - 1) > .005: [C.through(o, lambda Q: mid(Q, k)) for o in i['ob'].values()]
        z = L.get('size', {}).get(f"{i['slot']}/{i['name']}", 1.)
        if i['slot'] == 'hat' and abs(z - 1) > .005:                      # round the skull's middle, stiff pieces and all; what of it lies on her neck stays
            # A small hat sits higher. Shrinking it straight into her skull
            # used to leave most of the crown inside her hair.
            perch = 1.36 * skull.r[3] * max(0., 1 - z)
            for o in i['ob'].values():
                if K.xyz(o)[:, 2].mean() > f['chin']: C.through(o, lambda Q: (Q - skull.c) * z + skull.c + [0, 0, perch])
            note.append(f"{i['name']} {z:g} times as large")
    if bare_:                                                            # hair lies outside the skull, whichever head it was made on: this gives every head its round
        for i in of('hair', 'hair_top', 'hair_ornament'):
            old = X(i); V, Q_ = join(i); low = 1 - K.smooth((F.face['chin'] + F.face['H'] - V[:, 2]) / (.6 * F.face['H'])); Y = skull.lift(V, 1.02 if i['slot'] != 'hair_top' else 1.03, .045, Q_); V = V + (Y - V) * low[:, None]; w = np.linalg.norm(V - split_(old), axis=1).max()
            if w > .001: set_(i, split(i, V), old); note.append(f"{i['name']} out of the skull by up to {w * 1000:.0f} mm")
    try: auto = SH.apply(pieces, IT, F, f)
    except ValueError as e: print('WEAR shape:', e); sys.exit(1)
    # the cages: what an item carries as its default, then this look's, the piece before the slot before the whole head
    cg = L.get('cage', {}); hd = ('hair', 'hair_top', 'hat', 'hair_ornament', 'ears'); wrong = [f'cage of {k}: nothing she wears' for k in cg if k != 'head' and k not in L['wear'] and k not in {i['slot'] for i in IT.values()}]
    def cages(it, i):
        top = i['slot'] in ('hair_top', 'hair_ornament') or i['slot'] == 'ears' and not i['name'].startswith('human')
        hair = [k for k, j in IT.items() if top and j['slot'] == 'hair']
        keys = [i.get('cage')] + [IT[k].get('cage') for k in hair] + [auto.get(it)] + [auto.get(k) for k in hair]
        keys += [cg.get(it), cg.get(i['slot'])]
        if top: keys += [cg.get('hair')] + [cg.get(k) for k in hair]
        if i['slot'] in hd and not i['name'].startswith('human'): keys.append(cg.get('head'))
        return [s for s in keys if s]
    for it, i in IT.items(): wrong += [f'cage of {it}: {b}' for s in cages(it, i) for b in G.check(s, i['slot'] in hd)]
    wrong += [f'size of {k}: ' + ('no hat of hers' if not k.startswith('hat/') or k not in L['wear'] else 'from .7 to 1.6') for k, z in L.get('size', {}).items() if not k.startswith('hat/') or k not in L['wear'] or not .7 <= z <= 1.6]
    if wrong: print('WEAR', '; '.join(dict.fromkeys(wrong))); sys.exit(1)
    if any(cages(it, i) for it, i in IT.items() if i['slot'] in hd):
        hs = [o for i in of('hair', 'hair_top', 'face') for n, o in i['ob'].items() if i['slot'] != 'face' or n == f['part']]; np.savez_compressed(ws + '/out/uncaged.npz', P=(O.points(hs, .002) - [0, 0, f['chin']]) * sh['head'] + [0, 0, f['chin']], face=json.dumps(dict(f, W=f['W'] * sh['head'], H=f['H'] * sh['head'], ny=f['ny'] * sh['head'])))
    elif os.path.exists(ws + '/out/uncaged.npz'): os.remove(ws + '/out/uncaged.npz')
    tips = min([K.xyz(o)[:, 2].min() for i in of('hair') for o in i['ob'].values()], default=f['chin'])
    for it, i in IT.items():
        for s in cages(it, i):
            old = X(i)
            if i['slot'] in hd:
                bend = G.Head(skull, f, tips); g = lambda Q, bend=bend, s=s: bend(Q, s)
                if i['slot'] in ('ears', 'hair_ornament'):
                    new = {}
                    for sd in ('.L', '.R') if i['slot'] == 'ears' else ('',):
                        ns = [n for n in old if n.endswith(sd)]
                        if ns: Q = np.vstack([old[n] for n in ns]); d = (G.ride(Q, g) - Q)[0]; new.update({n: old[n] + d for n in ns})
                    new = {n: new.get(n, old[n]) for n in old}
                else: new = {n: g(v) for n, v in old.items()}
            else:
                W_ = {n: C.weights(o) for n, o in i['ob'].items()}; bend = G.Cloth(F.bones, min(v[:, 2].min() for v in old.values())); new = {n: bend(v, s, W_[n]) for n, v in old.items()}
                if i['slot'] != 'shoes': V, w = K.clear(split_(new), [F.skin.tree()], .002, reach=.03, wide=.02); new = split(i, V)
            for q in i['stiff']:
                q = [n for n in q if n in new]
                if q: r = K.rigid(np.vstack([old[n] for n in q]), np.vstack([new[n] for n in q]), .95, 1.05); new.update({n: r(old[n]) for n in q})
            set_(i, new, old); note.append(f"{i['name']} bent by its cage, up to {np.linalg.norm(split_(new) - split_(old), axis=1).max() * 1000:.0f} mm")
    if bare_:
        for i in of('hair', 'hair_top'): sc, _ = under_hat(sc, K.tree(*join(i)), skull, .004, inner=True)      # and the scalp stays in under it
    for h in hats: sc, _ = under_hat(sc, h, skull, .006)
    C.put(scalp, sc); hats = [K.tree(*join(h)) for h in of('hat')]
    if face and hats:                                                    # a high forehead under a low hat
        o = face['ob'][f['part']]; Q = K.xyz(o); up = K.smooth((Q[:, 2] - f['chin'] - 1.5 * f['H']) / (.4 * f['H']))[:, None]
        for h in hats: Y, n = under_hat(Q, h, F.skull, .008); d = (Y - Q) * up; C.through(o, lambda P: P + d); Q = Q + d
    if of('hair_top') and hats:                                          # hair and crown go in under the hat as one, or the lower would come through the upper
        js = of('hair', 'hair_top'); ol = [X(i) for i in js]; V = np.vstack([split_(o) for o in ol]); c_ = np.cumsum([0] + [len(split_(o)) for o in ol])
        for h in of('hat'): V, n = under_hat(V, K.tree(*join(h)), F.skull, ease=.5); note.append(f"{n} points of hair and crown under {h['name']}")
        for i, o, a_, b_ in zip(js, ol, c_, c_[1:]): set_(i, split(i, V[a_:b_]), o)
    for i in of('hair'):
        old = X(i); V, _ = join(i); V0 = V.copy()
        if face and face['of'] != i['of']:
            T = K.tree(K.xyz(face['ob'][f['part']]), [tuple(p.vertices) for p in face['ob'][f['part']].data.polygons]); front = (V[:, 1] < f['ny'] + 1.0 * f['W']).astype(float); V, w = K.clear(V, [T], .003 * f['W'] / .046, reach=.35 * f['W'], wide=.12 * f['W'], only=front); note.append(f'hair off the face {w * 1000:.0f} mm')
        for h in of('hat') if not of('hair_top') else []:
            HV, HQ = join(h); V, n = under_hat(V, K.tree(HV, HQ), F.skull, ease=.7); note.append(f"{n} points of hair under {h['name']}")
            if face: V, _ = K.clear(V, [K.tree(K.xyz(face['ob'][f['part']]), [tuple(p.vertices) for p in face['ob'][f['part']].data.polygons])], .003 * f['W'] / .046, reach=.2 * f['W'], wide=.12 * f['W'], only=(V[:, 1] < f['ny'] + 1.0 * f['W']).astype(float))
        body = [K.tree(F.skin.V, F.skin.F)] + [K.tree(*join(j)) for j in of('top', 'dress') if j['of'] != i['of']]; low = (V[:, 2] < F.bones['head'][0][2] + .01).astype(float)
        i['cords'] = OV.find(V0, OV.edges(join(i)[1]), F.bones['head'][0][2] + .01)
        for k in i['cords']: V[k.i] = V0[k.i]; low[k.i] = 0               # long thin locks: laid at the end, over all she has on
        if low.any() and (len(body) > 1 or True): V, w = K.clear(V, body, .005, reach=.04, wide=.02, only=low); note.append(f'hair off the clothes {w * 1000:.0f} mm') if w > .001 else None
        for j in of('tail') if low.any() else ():
            V, w = OV.drape(V, join(i)[1], join(j)[0], K.tree(*join(j)), F.bones['head'][0][:2], low); note.append(f"hair over the {j['name']} tail {w * 1000:.0f} mm") if w > .001 else None
        set_(i, split(i, V), old)
    if hats and not crown and any(i.get('crown') and os.path.exists(f"{lib}/{L['frame']}/{i['crown']}/item.json") for i in of('hair')) or hats and not crown and any(it.startswith('hair_top/') for it in L['wear']):
        fq = [tuple(p.vertices) for p in scalp.data.polygons]; q = bare_scalp(K.xyz(scalp), fq, [K.tree(*join(i)) for i in of('hair', 'hat', 'ears', 'hair_ornament', 'face')] + [K.tree(F.skin.V, F.skin.F)], f['H']); print(f'SCALP bare under {of("hat")[0]["name"]}: {q:.0f}')
        if q > BARE: print('WEAR once more, with the crown of her hair'); return main(True)
    if face: close_under(scalp, K.xyz(scalp), K.tree(K.xyz(face['ob'][f['part']]), [tuple(p.vertices) for p in face['ob'][f['part']].data.polygons]), F.skin.V[np.abs(F.skin.V[:, 0]) < .1], f['chin'], f['H'])
    # cloth over cloth: the outer item goes out where the inner one is, the same way for all its parts
    worn = sorted(of(*SOFT_OUT), key=lambda i: i['layer'])
    for k, i in enumerate(worn):
        inner = [j for j in worn[:k] if j['of'] != i['of'] and j['layer'] < i['layer']]
        if not inner: continue
        old = X(i); V, _ = join(i); V, w = K.clear(V, [K.tree(*join(j)) for j in inner], .0025, reach=.03, wide=.02); new = split(i, V)
        for g in i['stiff']:
            g = [n for n in g if n in new]
            if g: r = K.rigid(np.vstack([old[n] for n in g]), np.vstack([new[n] for n in g]), .95, 1.05); new.update({n: r(old[n]) for n in g})
        set_(i, new, old); note.append(f"{i['name']} over {', '.join(j['name'] for j in inner)} {w * 1000:.0f} mm") if w > .001 else None
    # what is covered goes in a little: her own shape stays whole for the rig, and nothing of her comes through
    N = np.zeros_like(F.skin.V)
    for q in F.skin.F: p = F.skin.V[q]; N[q] += np.cross(p[2] - p[0], p[-1] - p[1])
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; cov = {n: set() for n in F.info['parts']}; [cov[n].update(v) for i in IT.values() for n, v in i.get('covers', {}).items()]; h = A([float(j in cov[n]) for n, j in F.skin.own]); h = F.skin.blur(h[:, None], 8)[:, 0] if h.any() else h; SV = F.skin.V - N * (h * (.005 if L['frame'] == 'full' else .006))[:, None]; k = 0
    for n in F.info['parts']: m = len(F.ob[n].data.vertices); C.put(F.ob[n], SV[k:k + m]); k += m
    shod = {('L' if n.endswith('.L') else 'R') for i in of('shoes') if not i.get('open') for n in i['ob']}; toes = [n for n in F.info['parts'] if n not in ('body', 'hand.L', 'hand.R') and n[-1:] in shod]      # a closed shoe: the foot in it is drawn in, whatever its shape
    for sd in shod:
        b = 'left' if sd == 'L' else 'right'; o = F.ob['body']; Q = K.xyz(o); w = A([sum(x for c, x in v if c in (b + 'Foot', b + 'Toes')) for v in C.weights(o)])[:, None]; a = F.bones[b + 'Foot'][0]; C.put(o, Q + ((Q - a) * .55 + a + [0, 0, .004] - Q) * K.smooth(w))
    # the sliders: every part by its own weights, so all of it stays together
    class Src: bones = F.bones
    B1 = D.reshape(Src, sh); own = D.transforms({b: v for b, v in F.bones.items() if b in B1}, B1, lambda b: D.own_width(b, sh), legs=sh['legs']); lift = max(0., -min([float(K.xyz(o)[:, 2].min()) for i in of('shoes', 'socks') for o in i['ob'].values()], default=0.)); lift = lift if lift > .0015 else 0.      # she stands on the lowest thing she wears
    fold = lambda W: [[(b if b in own else ('left' if b.startswith('left') else 'right') + 'Hand' if any(x in b for x in D.FING) else 'head' if b == 'hair' else b, x) for b, x in w] for w in W]; plain = sh == dict(D.SLIDERS)
    one = lambda W, q: D.warp(A([q]), fold([W]), own)[0] if not plain else A(q); SOFTB = lambda m: [('chest', 1.)] if m.startswith('bust') else [('spine', 1.)] if m.startswith('belly') else [(('left' if m.endswith('.L') else 'right') + 'UpperLeg', 1.)] if m.startswith('thigh') else [('hips', 1.)]
    soft1 = {m: dict(root=one(SOFTB(m), v['root']), tip=one(SOFTB(m), v['tip']), r=v['r'] * sh['torso']) for m, v in F.info['soft'].items()}; fig = None      # what swings goes where the skin round it goes
    k_ = sh['head']; z_ = lambda q: float((q - F.bones['head'][0][2]) * k_ + B1['head'][0][2]); face1 = dict(part=f['part'], W=f['W'] * k_, chin=z_(f['chin']), H=f['H'] * k_, ny=float((f['ny'] - F.bones['head'][0][1]) * k_ + B1['head'][0][1]))
    if flesh:
        class Skin1: W = fold(F.skin.W); V = D.warp(F.skin.V, W, own) if not plain else F.skin.V
        fig = FG.Flesh(bd, B1, soft1, Skin1.V, Skin1.W, face1, L['frame']); fld = K.Field(Skin1, fig.on(Skin1.V, Skin1.W)); soft1 = fig.soft_(soft1, SOFTB)
    CL = [o for i in of(*SOFT_OUT) for o in i['ob'].values()]; lay_ = [i['layer'] for i in of(*SOFT_OUT) for o in i['ob'].values()]; bodies = [F.ob[n] for n in F.info['parts'] if n not in toes]
    def all_of(s): js = [join(i) for i in of(*s)]; k = np.cumsum([0] + [len(j[0]) for j in js]); return np.vstack([j[0] for j in js]), [[a + n for a in q] for j, n in zip(js, k) for q in j[1]]
    def bare(): V, Q, k = [], [], 0; [(V.append(K.xyz(o)), Q.extend([[j + k for j in p.vertices] for p in o.data.polygons]), k := k + len(o.data.vertices)) for o in bodies]; return K.tree(np.vstack(V), Q)
    X0 = [K.xyz(o) for o in CL]; bare0 = bare(); d_was = K.closest(bare0, np.vstack(X0), .05)[2] if CL and fig else None
    HL = [o for i in of(*HAIR) for o in i['ob'].values()] if fig else []; hair0 = H.buried(bare0, K.tree(*all_of(SOFT_OUT)) if CL else None, np.vstack([K.xyz(o) for o in HL]))[0] if HL else None
    def shape(o, slot):
        W = fold(C.weights(o)); low = B1['head'][0][2]
        def g(Q):
            Y = Q if plain else D.warp(Q, W, own)
            if not plain and slot not in C.HEAD + ('hair_top',): Y = Y + D.rounds(Y, sh, B1, F.skin.radius)
            if fig:
                if slot == 'body': Y = Y + fig.on(Y, W)
                elif slot in C.HEAD + ('hair_top',):
                    Y = Y + fig.head(Y); h = K.smooth((low - .01 - Y[:, 2]) / .04)
                    if h.any() and slot not in HAIR: Y = Y + fld.at(Y, W) * h[:, None]      # long hair is laid on her at the end, lock by lock (hang.py)
                else: Y = Y + fld.at(Y, W)
            if slot == 'hair' and sh['hair_length'] != 1: Y = Y.copy(); Y[:, 2] = np.where(Y[:, 2] < low, low + (Y[:, 2] - low) * sh['hair_length'], Y[:, 2])
            return Y + [0, 0, lift]
        C.through(o, g)
    todo = [(n, F.ob[n], 'body', dict(mat='body', kind='solid', sym=F.ob[n].get('sym', '')), F.info['run']) for n in F.info['parts'] if n not in toes] + [('hair_scalp', scalp, 'hair', dict(mat='hair', kind='solid', sym='hair_scalp'), 'frame')] + [(n, o, i['slot'], i['parts'][n], i['of']) for i in IT.values() for n, o in i['ob'].items()]
    for _, o, slot, *_ in todo: shape(o, slot)
    if d_was is not None:                                                # cloth as far off the new skin as it was off the old, all of it together
        V = np.vstack([K.xyz(o) for o in CL]) - [0, 0, lift]; lay = np.vstack([fld.at(V[k:k + len(o.data.vertices)], fold(C.weights(o))) for o, k in zip(CL, np.cumsum([0] + [len(o.data.vertices) for o in CL]))]); lay = np.linalg.norm(lay, axis=1); V = V + [0, 0, lift]; Z, w = K.clear(V, [bare()], np.where(np.isnan(d_was), -1., np.minimum(d_was * .9, .006) + np.minimum(.15 * lay, .002)), reach=.03, wide=.02, only=K.smooth(lay / .002)); k = 0      # only where flesh was laid on: a foot in its sock is as it was
        for o in CL: m = len(o.data.vertices); dd = (Z - V)[k:k + m]; C.through(o, lambda Q: Q + dd); k += m
        now = [K.xyz(o) for o in CL]; cut_ = np.cumsum([0] + [len(x) for x in X0]); new, far = K.layers(X0, now, [[tuple(q.vertices) for q in o.data.polygons] for o in CL], lay_, bare0, bare(), [K.smooth(lay[a:b] / .002) for a, b in zip(cut_, cut_[1:])], {k for k, (i, n) in enumerate((i, n) for i in of(*SOFT_OUT) for n in i['ob']) if any(n in g for g in i['stiff'])})
        for o, a, b in zip(CL, now, new): dd = b - a; C.through(o, lambda Q: Q + dd)
        if far > .001: note.append(f'layers kept apart by up to {far * 1000:.0f} mm')
        q = np.vstack(X0); own_ = np.concatenate([np.full(len(o.data.vertices), k) for k, (i, o) in enumerate((i, o) for i in of(*SOFT_OUT) for o in i['ob'].values())]); it_ = np.concatenate([np.full(sum(len(o.data.vertices) for o in i['ob'].values()), k) for k, i in enumerate(of(*SOFT_OUT))]); pr = K.cKDTree(q).query_pairs(3e-4, output_type='ndarray'); pr = pr[(own_[pr[:, 0]] != own_[pr[:, 1]]) & (it_[pr[:, 0]] == it_[pr[:, 1]])]
        if len(pr):                                                      # what was sewn together (a sleeve in its armhole) still is
            from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
            Z = np.vstack([K.xyz(o) for o in CL]); lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(q),) * 2), directed=False)[1]; n_ = np.bincount(lab); dd = np.stack([np.bincount(lab, Z[:, k]) / n_ for k in range(3)], 1)[lab] - Z; k = 0
            for o in CL: m = len(o.data.vertices); e = dd[k:k + m]; k += m; np.abs(e).max() > 1e-6 and C.through(o, lambda Q: Q + e)
            note.append(f'{len(pr)} sewn points together again, up to {np.linalg.norm(dd, axis=1).max() * 1000:.1f} mm') if np.abs(dd).max() > 1e-3 else None
        note.append(f'build: cloth off her by up to {w * 1000:.0f} mm')
    if CL:                                                               # what is solid is so again, what lost its hold gets one (fasten.py)
        say, more = FS.wear(list(IT.values()), CL, X0, bare0, bare, F.bones, lambda b: [(q - own[b][0]) @ own[b][2].T + own[b][1] + [0, 0, lift] if not plain else q + [0, 0, lift] for q in F.bones[b]], SOFT_OUT, {**{n: F.ob[n] for n in F.info['parts']}, **{n: o for i in IT.values() for n, o in i['ob'].items()}}); note += say
        for n, o, i in more: CL.append(o); todo.append((n, o, i['slot'], i['parts'][n], i['of']))
    if CL:
        P = np.vstack([K.xyz(F.ob[n]) for n in F.info['parts']]); N = np.zeros_like(P)      # and what is covered stays under the innermost cloth: a wide face of cloth cuts the round of a shoulder
        for q in F.skin.F: p = P[q]; N[q] += np.cross(p[2] - p[0], p[-1] - p[1])
        N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; T_ = K.tree(*all_of(SOFT_OUT)); need = np.zeros(len(P))
        for a in range(len(P)):
            deep = .03 if h[a] > .35 else .009; x = Vector(P[a] - N[a] * deep); t = T_.ray_cast(x, Vector(N[a]), deep + .003)      # nowhere may cloth lie just under bare skin; what is well covered may be looked for deeper
            if t[0] is not None and (h[a] > .35 or t[3] < deep): need[a] = np.clip(deep + .002 - t[3], 0, .02)
        i_, j_ = F.skin.E.T; m = need.copy(); np.maximum.at(m, i_, .6 * need[j_]); np.maximum.at(m, j_, .6 * need[i_]); P = P - N * m[:, None]; k = 0
        for n in F.info['parts']:
            c = len(F.ob[n].data.vertices)
            if n not in toes: C.put(F.ob[n], P[k:k + c])
            k += c
        if (need > .0005).any(): note.append(f'{int((need > .0005).sum())} points of skin drawn in under cloth, up to {need.max() * 1000:.0f} mm')
    was_ = {id(i): join(i)[0] for i in of('hair') if i.get('cords')}
    if HL:                                                               # hair last, over all she has on: cords of one length, not skin
        V = np.vstack([K.xyz(o) for o in HL]); n = np.cumsum([0] + [len(o.data.vertices) for o in HL]); E = np.vstack([A([e.vertices[:] for e in o.data.edges]) + k for o, k in zip(HL, n)]); up = [0, 0, lift]
        Y = H.hang(V, E, B1['head'][0][2] + lift, lambda X: fld.at(X - up, [[('head', 1.)]] * len(X)), hair0, functools.partial(H.buried, bare(), K.tree(*all_of(SOFT_OUT)) if CL else None)); w = np.linalg.norm(Y - V, axis=1).max()
        for o, a, b in zip(HL, n, n[1:]): d = (Y - V)[a:b]; np.abs(d).max(initial=0) > 1e-7 and C.through(o, lambda Q: Q + d)
        if w > .001: note.append(f'long hair laid on her anew, up to {w * 1000:.0f} mm')
    for i in of('hair'):
        if not i.get('cords'): continue
        V, Q, k = [], [], 0
        for o in bodies + CL + [o for j in of('tail') for o in j['ob'].values()]: V.append(K.xyz(o)); a = OV.off_arms(V[-1] - [0, 0, lift], C.weights(o), B1); Q += [[v + k for v in p.vertices] for p in o.data.polygons if a[list(p.vertices)].all()]; k += len(o.data.vertices)
        old = X(i); a = split_(old); b = a.copy()
        for c in i['cords']: b[c.i] = was_[id(i)][c.i]
        b, w = OV.lay(b, i['cords'], K.tree(np.vstack(V), Q), B1['head'][0][:2], B1['head'][0][2] + lift - .01); set_(i, split(i, b), old); note.append(f"{len(i['cords'])} long thin locks laid over all of it, out by up to {w * 1000:.0f} mm") if w > .001 else None
    if of('hair', 'hair_top') and not hats:
        T_ = K.tree(*all_of(('hair', 'hair_top')))
        for i in of('ears'):
            for sd in ('.L', '.R') if not i['name'].startswith('human') else ():
                ns = [n for n in i['ob'] if n.endswith(sd)]
                if not ns: continue
                old = X(i); V, Q, k = [], [], 0; [(V.append(old[n]), Q.extend([[v + k for v in p.vertices] for p in i['ob'][n].data.polygons]), k := k + len(old[n])) for n in ns]; V = np.vstack(V); W, w = OV.seat(V, Q, T_); new = dict(old); k = 0
                for n in ns: new[n] = W[k:k + len(old[n])]; k += len(old[n])
                set_(i, new, old); note.append(f"{i['name']}{sd} seated in her hair, {w * 1000:.0f} mm") if w > .003 else None
    if auto: SH.lining(auto, IT, B1)
    # colours: her skin is the face's, the scalp the hair's
    if face and L.get('face'): VS.wash(face['ob'], f, vis, main_colour([face['ob'][f['part']]]))
    base = main_colour([F.ob['body']]); hair_ = [o for i in of('hair') for o in i['ob'].values()]; skin = rgb(L['skin']) if L.get('skin') else main_colour([face['ob'][f['part']]]) if face else base; reskin([F.ob[n] for n in F.info['parts']], base, skin)
    print('SKIN of the frame', np.round(base, 2), 'of the face', np.round(skin, 2))
    if L.get('skin') and face: VS.recolour(face['ob'], main_colour([face['ob'][f['part']]]), skin); reskin([o for n, o in face['ob'].items() if o.get('mat') == 'face'], main_colour([face['ob'][f['part']]]), skin)
    if face and L.get('face'): note += VS.paint(face['ob'], f, vis, skin)
    for i in of('ears'):
        if i['name'].startswith('human'): reskin(list(i['ob'].values()), main_colour(list(i['ob'].values())), skin)
    tint = L.get('tint', {}); ref_hair = tone(hair_) if hair_ else None
    for it, i in IT.items():
        t = tint.get(it) or tint.get(i['slot']) or (tint.get('hair') if i['slot'] == 'hair_top' else None); own_ = {n: tint[k] for n in i['ob'] for k in tint if k == n or '*' in k and K.match(n, [k])}; g = [o for n, o in i['ob'].items() if n not in own_]
        for n in own_: i['ob'][n].data.materials[0] = i['ob'][n].data.materials[0].copy()      # its own picture, before the rest of the item is dyed
        if t and g:
            hair_tint = i['slot'] in ('hair', 'hair_top') and hair_
            dye(g, t, ref_hair if hair_tint else i.get('tone') or tone(g), hair_ if hair_tint else None)
        for n, o in i['ob'].items():
            if own_.get(n): dye([o], own_[n], tone([o]))
    s = main_colour(hair_) if hair_ else skin; im = picture(scalp).image; px = np.ones((8, 8, 4), np.float32); px[:, :4, :3] = s; px[:, 4:, :3] = skin; im.pixels.foreach_set(px.ravel()); im.pack()      # left hair, right skin (close_under)
    # as build.py leaves a model, and each part with the item it came from (an exported node carries it in its extras)
    from_ = {o.name_full: it for it, i in IT.items() for o in i['ob'].values()}; from_[scalp.name_full] = next((it for it, i in IT.items() if i['slot'] == 'hair'), 'frame')
    for _, o, *_ in todo: o['item'] = from_.get(o.name_full, 'frame')
    info = dict(parts={}, joints={}, texels=F.info.get('texels', {}), tris=0, look=L, soft={}, hands={}, held={}, expr=face.get('expr') if face else None); used = {}; col = bpy.context.scene.collection
    for n, o, slot, p, r in todo:
        m = n if n not in used else (f'{n[:-2]}_{r}{n[-2:]}' if n[-2:] in ('.L', '.R') else f'{n}_{r}'); used[m] = o; o.name = m; o.data.name = m; col.objects.link(o); o.vertex_groups.clear()
        if o.get('face_mode') == 'swap': o.hide_render = True; o.hide_set(True)
        t = sum(len(q.vertices) - 2 for q in o.data.polygons); info['tris'] += t; info['parts'][m] = dict(tris=t, mat=p.get('mat') or o.get('mat', ''), kind=p.get('kind', ''), sym=p.get('sym') or '', slot=slot, of=r)
    pt = lambda b, q: ((A(q) - own[b][0]) @ own[b][2].T + own[b][1] + [0, 0, lift]) if not plain else A(q) + [0, 0, lift]
    for j, v in F.info['joints'].items():
        b = {'neck': 'neck', 'shoulder': 'UpperArm', 'elbow': 'LowerArm', 'wrist': 'Hand', 'hip': 'UpperLeg', 'knee': 'LowerLeg', 'ankle': 'Foot'}[j.split('.')[0]]; b = b if j == 'neck' else ('left' if j.endswith('.L') else 'right') + b
        w = {'UpperArm': 'arm_width', 'LowerArm': 'arm_width', 'Hand': 'hands', 'UpperLeg': 'leg_width', 'LowerLeg': 'leg_width', 'Foot': 'feet'}.get(b.replace('left', '').replace('right', '')); info['joints'][j] = dict(part='body', at=[round(float(x), 5) for x in pt(b, v['at'])], r=v['r'] * (sh[w] if w else 1.))
    for h, v in F.info['hands'].items(): b = ('left' if h.endswith('.L') else 'right') + 'Hand'; info['hands'][h] = {g: [[round(float(x), 5) for x in pt(b, q)] for q in Q] for g, Q in v.items()}
    for m, v in soft1.items():
        q = {k: A(v[k]) for k in ('root', 'tip')}
        if not plain: q['tip'] = q['tip'] + D.rounds(A([q['tip']]), sh, B1, F.skin.radius)[0]
        info['soft'][m] = dict(root=(q['root'] + [0, 0, lift]).tolist(), tip=(q['tip'] + [0, 0, lift]).tolist(), r=v['r'])
    info['face'] = dict(face1, chin=face1['chin'] + lift)
    info['solid'] = [g for i in of(*SOFT_OUT) for q in i['stiff'] if len(g := [i['ob'][n].name for n in q if n in i['ob']]) > 1]
    json.dump(info, open(ws + '/out/build.json', 'w'), indent=1); names = set(info['parts']); kinds = {n: w for i in IT.values() for n, w in i.get('kinds', {}).items() if n in names and (':' not in w or w.split(':')[1] in names or w.split(':')[1] in F.bones)}
    if not os.path.exists(ws + '/clips.py') or open(ws + '/clips.py').readline().startswith('# by wear.py'): open(ws + '/clips.py', 'w').write('# by wear.py from what each item was in its own character; written anew every time as long as this line stands\nRIG = dict(classes=' + json.dumps(kinds, indent=1) + ')\n' + next(l for l in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'clips.py')) if l.startswith('ANIM = ')))
    if not os.path.exists(ws + '/model.py'): open(ws + '/model.py', 'w').write('# a look (look.json) put together by mq/wear.py: there is no model source here\n')
    for m in list(bpy.data.materials):
        if m.users == 0: bpy.data.materials.remove(m)
    bpy.ops.wm.save_as_mainfile(filepath=ws + '/out/model.blend'); bpy.ops.object.select_all(action='SELECT'); bpy.ops.export_scene.gltf(filepath=ws + '/out/model.glb', export_format='GLB', export_yup=True, export_extras=True, export_morph=True, export_morph_normal=False)
    if hair_ and not hats:                                               # her head's shape: what lies near the skull, tails and buns left out
        P = O.points([o for _, o, slot, *_ in todo if slot in ('hair', 'hair_top') or o is (face and face['ob'][f['part']])], .003); P = P[np.linalg.norm(K.Skull(dict(info['face'], W=F.face['W'] * sh['head']), L['frame'], wide(F.face['W'])).unit(P), axis=1) < 1.32]; m = O.measure(P, info['face'], L['frame'])
    else: m = None
    if m: print('HEAD ' + ' '.join(f'{k} {v:.2f}' for k, v in m.items() if k != 'says') + ': ' + m['says'])
    print(f"WORN {len(IT)} items, {len(todo)} parts, {info['tris']} triangles, {len(bpy.data.materials)} materials" + ('; ' + '; '.join(note) if note else '') + (f'; stands {lift * 1000:.0f} mm higher' if lift else ''))
if __name__ == '__main__': main()
