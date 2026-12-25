"""The lower half of a face made rounder: one smooth map of space below the eyes, for a face that is boxy or hollow at three quarters. The finished model stays as it is: cut.py lays this on when the face becomes an item, on every part and every shape key alike.

CUTS.py:  JAW = {'face/x': {'rows': [(height, wide, middle, half, side), ...], 'line': '#1b1416'}}
  rows   height: 0 chin, 1 eye line, rising. wide: times her width there. middle, half, side: depth in thousandths of the frame's height at the middle, at .5 and at .85 of her half width; more than 0 is back, less is forward.
         The last row must be the identity (wide 1, depths 0) and lie below the iris, or the eyes are bent with the cheeks. Between the rows a monotone curve: no swelling that no row asks for.
  under  (from, slope, side): the underside of the chin climbs towards the neck, from this many thousandths behind the tip of the nose on; at a quarter of her half width and beyond `side` later, since the jaw goes back there by itself (too little: the chin is a V from the front). A chin whose underside is level has a corner at three quarters instead of a round.
  soft   rounds of smoothing for the chin, its faces cut in four first: a few large faces make corners no map can take out. About 10; the shape keys keep what they do.
  line   a contour painted along the chin in this colour comes off: it is right from the front only, breaks up as she turns, and a game draws its own outline.
What to look for: turned 45 degrees, the far outline is (width + how far forward) of the cheek at each height. Hollow under the eye: wider and forward there (.5 to .7); a corner at the jaw: narrower and back at .1 to .3; no chin: `middle` forward at 0 to .1. Measure it: outline of the bare face every 10 degrees."""
import numpy as np
A = np.array

def curve(x, X, Y):
    """A monotone cubic through (X, Y), level beyond its ends."""
    X, Y = A(X, float), A(Y, float); h = np.diff(X); d = np.diff(Y) / h; m = np.zeros_like(Y); a, b = d[:-1], d[1:]; k = a * b > 0; w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]; m[1:-1][k] = ((w1 + w2)[k]) / (w1[k] / a[k] + w2[k] / b[k])
    x = np.clip(x, X[0], X[-1]); i = np.clip(np.searchsorted(X, x, 'right') - 1, 0, len(X) - 2); t = (x - X[i]) / h[i]; return Y[i] * (1 + 2 * t) * (1 - t) ** 2 + h[i] * m[i] * t * (1 - t) ** 2 + Y[i + 1] * t * t * (3 - 2 * t) + h[i] * m[i + 1] * t * t * (t - 1)

def bend(rows, f, under=None):
    """The map: places in, places out. f: the face's own measures (chin, H, W, ny) where the map is laid on."""
    R = A(rows, float); assert (np.diff(R[:, 0]) > 0).all() and abs(R[-1, 1:] - [1, 0, 0, 0]).max() < 1e-9, 'JAW rows: heights rise, the last row is (height, 1, 0, 0, 0)'
    ease = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
    def go(X):
        h = (X[:, 2] - f['chin']) / f['H']; w, m, c, s = (curve(h, R[:, 0], R[:, j]) for j in (1, 2, 3, 4)); u = abs(X[:, 0]) / f['W']; z = X[:, 2]
        if under: d = X[:, 1] - f['ny'] - (under[0] + under[2] * ease(u / .27)) / 1000; z = z + under[1] * .5 * (d + np.sqrt(d * d + .015 ** 2)) * (1 - ease(h / .45))      # runs in softly over 15 thousandths
        return np.stack([X[:, 0] * w, X[:, 1] + (m + (c - m) * ease(u / .5) + (s - c) * ease((u - .5) / .35)) / 1000, z], 1)
    return go

def soften(o, f, rounds, top=.42):
    """The faces of the chin, and beside it those of the cheek's rim up to twice as high, in four, then drawn smooth; open edges and all above stay where they are. Every shape key gets the same change. Returns how many triangles more."""
    import bmesh
    me = o.data
    def much(P): z = (P[:, 2] - f['chin']) / f['H']; e = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1)); return np.maximum(e((top - z) / (.4 * top)), e((abs(P[:, 0]) / f['W'] - .55) / .2) * e((2 * top - z) / (.8 * top)))      # beside mouth and eyes, not on them
    n0 = sum(len(p.vertices) - 2 for p in me.polygons); b = bmesh.new(); b.from_mesh(me); b.verts.ensure_lookup_table(); k = much(A([v.co[:] for v in b.verts], float)) > .25; E = [e for e in b.edges if all(k[v.index] for v in e.verts) and not e.is_boundary]
    bmesh.ops.subdivide_edges(b, edges=E, cuts=1, use_grid_fill=True); bmesh.ops.triangulate(b, faces=[q for q in b.faces if len(q.verts) > 4]); b.to_mesh(me)
    X = A([v.co[:] for v in b.verts], float); L = A([[v.index for v in e.verts] for e in b.edges]); hold = A([v.is_boundary for v in b.verts]); b.normal_update(); N = A([v.normal[:] for v in b.verts]); b.free(); w = (much(X) * ~hold)[:, None]; n = np.bincount(L.ravel(), minlength=len(X))[:, None]; Y = X.copy(); slip = np.clip((.45 - (X[:, 2:] - f['chin']) / f['H']) / .2, 0, 1)      # on the cheek straight in and out only: sideways it drags the blush along
    for k in range(2 * rounds):                                           # one step in, one a little less out: corners go, the size stays
        S = np.zeros_like(Y); np.add.at(S, L[:, 0], Y[L[:, 1]]); np.add.at(S, L[:, 1], Y[L[:, 0]]); d = S / n - Y; Y += (.5 if k % 2 == 0 else -.42) * w * (slip * d + (1 - slip) * N * (d * N).sum(1)[:, None])
    D = Y - X; ks = me.shape_keys
    for d in ([kb.data for kb in ks.key_blocks] if ks else []): Q = np.empty(len(X) * 3, np.float32); d.foreach_get('co', Q); d.foreach_set('co', (Q.reshape(-1, 3) + D).astype(np.float32).ravel())
    me.vertices.foreach_set('co', Y.astype(np.float32).ravel()); me.update(); return sum(len(p.vertices) - 2 for p in me.polygons) - n0

def unline(o, line, skin, f, top=.3):
    """Paint of this colour on the skin below `top` becomes skin; the half-tones at its rim too. Returns how many texels. o: the face part; skin: its colour, 0 to 1."""
    im = next(n for n in o.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE').image; w, h = im.size; px = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(px); px = px.reshape(h, w, 4); ink = A([int(line[i:i + 2], 16) / 255 for i in (1, 3, 5)]); skin = A(skin, float); hit = np.zeros((h, w), bool)
    uv = np.empty(len(o.data.loops) * 2, np.float32); o.data.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2) * [w, h]
    for p in o.data.polygons:                                             # the faces of the chin, by their box in the picture
        if min(o.data.vertices[i].co.z for i in p.vertices) > f['chin'] + top * f['H']: continue
        q = uv[list(p.loop_indices)]; a, b = np.maximum(np.floor(q.min(0) - 3), 0).astype(int), np.ceil(q.max(0) + 4).astype(int); hit[a[1]:b[1], a[0]:b[0]] = True
    d = ink - skin; t = ((px[..., :3] - skin) @ d) / (d @ d); off = np.linalg.norm(px[..., :3] - skin - t[..., None] * d, axis=-1); k = hit & (t > .015) & (off < .08); px[k, :3] = skin; im.pixels.foreach_set(px.ravel()); im.update(); im.pack(); return int(k.sum())
