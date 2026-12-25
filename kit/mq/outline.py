"""The head's outline in numbers and as lines: is it a round head or an egg, and what did a cage or a new crown change?
  blender -b --disable-autoexec -P mq/outline.py -- OUT.png RUN[:PATTERN,...] [RUN ...]      (./mq.sh outline OUT.png . OTHER)
RUN: a workspace (its out/model.blend and build.json). Hair, scalp and face count, above the chin; PATTERN,... instead of them. The first is filled, every one is a line (red, blue, green, orange, violet), from the front and from her left, chin on chin, at their real size.
One RUN with a cage in its look: the uncaged head first (cage.py), so the picture is before and after.
Printed for each: high, chin to top, in face heights H (chin to eye line); wide and deep over high, from .3 of the height up (below it hair hangs); `up`, how high the widest place lies (0 chin, 1 top); w70 w85 w95, the width there against the widest. A head drawn round has w85 near .75 and w95 near .45 (a circle standing on the chin: .71 and .44); an egg stood on its thick end has less."""
import bpy, sys, os, json, fnmatch
import numpy as np
A = np.array; COL = A([[.85, .1, .1], [.1, .25, .9], [.1, .6, .2], [.95, .55, .05], [.55, .2, .75]]); S = 1000; R = .34      # pixels a unit, half the picture

def points(objects, step=.0015):
    """Points thick over the surface of these parts."""
    P = []
    for o in objects:
        X = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', X); X = X.reshape(-1, 3); o.data.calc_loop_triangles()
        for t in o.data.loop_triangles: a, b, c = X[list(t.vertices)]; n = int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / step)) + 1; u, v = (g.ravel() for g in np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))); k = u + v <= 1.0001; P.append(a + u[k, None] * (b - a) + v[k, None] * (c - a))
    return np.vstack(P)
def cloud(run, pats):
    """The head's parts of a run as points."""
    I = json.load(open(run + '/out/build.json')); f = I['face']
    with bpy.data.libraries.load(run + '/out/model.blend') as (a, b): names = [n for n in a.objects if n in I['parts']]; b.objects = list(names)
    got = []
    for name, o in zip(names, b.objects):
        p = I['parts'][name]; s = p.get('slot')
        if not (any(fnmatch.fnmatch(name, q) for q in pats) if pats else s in ('hair', 'hair_top', 'face') if s else p.get('mat') in ('hair', 'face')): continue
        got.append(o)
    P = points(got); return P[P[:, 2] > f['chin'] - .02], f
def fill(M):
    """A mask without the holes a raster leaves, and its rim."""
    G = np.pad(M, 1); N = G.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1): N |= np.roll(G, (dx, dy), (0, 1))
    E = N.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1): E &= np.roll(N, (dx, dy), (0, 1))
    I = E.copy()
    for dx in (-2, 0, 2):
        for dy in (-2, 0, 2): I &= np.roll(E, (dx, dy), (0, 1))
    return E[1:-1, 1:-1], (E & ~I)[1:-1, 1:-1]
def measure(P, f, kind=None):
    """kind: tails beside the head are left out, and `says` names what is wrong with its shape."""
    if kind: P = P[(abs(P[:, 0]) < 1.55 * f['W']) & (P[:, 2] > f['chin'])]
    z = P[:, 2] - f['chin']; T = float(np.percentile(z, 99.98)); hs = np.linspace(.5, 1, 60) * T; ws = [np.ptp(P[abs(z - h) < .01 * T][:, 0]) if (abs(z - h) < .01 * T).sum() > 5 else 0. for h in hs]; T = float(max(h for h, w in zip(hs, ws) if w >= .2 * max(ws)))      # a curl or an antenna on top is not her head
    t = np.linspace(.02, .98, 49); w = [(lambda q: float(np.ptp(np.percentile(q, [.2, 99.8]))) if len(q) > 5 else 0.)(P[abs(z / T - k) < .012][:, 0]) for k in t]; d = [(lambda q: float(np.ptp(np.percentile(q, [.2, 99.8]))) if len(q) > 5 else 0.)(P[abs(z / T - k) < .012][:, 1]) for k in t]
    up = t >= .3; m = float(max(A(w)[up])); at = lambda k: float(np.interp(k, t, w)) / m; o = dict(high=T / f['H'], wide=m / T, deep=float(max(A(d)[up])) / T, up=float(t[up][int(np.argmax(A(w)[up]))]), w70=at(.7), w85=at(.85), w95=at(.95))
    if kind: o['says'] = ', '.join(s for s, x in (('an egg: too high for its width', o['high'] > dict(chibi=4., full=3.05)[kind] or o['wide'] < dict(chibi=.9, full=.7)[kind]), ('pointed at the top', o['w85'] < .62), ('flat on top', o['w95'] > .95)) if x) or 'round'
    return o
def main():
    a = sys.argv[sys.argv.index('--') + 1:]; out, runs = a[0], a[1:]; n = int(2 * R * S); IM = np.ones((n, 2 * n, 3), np.float32)
    all_ = []
    for r in runs:
        p, _, q = r.partition(':'); u = p + '/out/uncaged.npz'
        if len(runs) == 1 and os.path.exists(u): z = np.load(u); all_.append((p + ' uncaged', z['P'], json.loads(str(z['face']))))
        all_.append((p, *cloud(p, q.split(',') if q else [])))
    for i, (p, P, f) in enumerate(all_):
        m = measure(P, f); print('OUTLINE', os.path.basename(os.path.abspath(p)).ljust(28), ' '.join(f'{k} {v:.2f}' for k, v in m.items()))
        for j, h in ((0, P[:, 0]), (1, P[:, 1] - f['ny'] - f['W'])):
            M = np.zeros((n, n), bool); x = ((h + R) * S).astype(int); y = ((P[:, 2] - f['chin'] + .1) * S).astype(int); k = (x >= 0) & (x < n) & (y >= 0) & (y < n); M[y[k], x[k]] = True; E, rim = fill(M); V = IM[:, j * n:(j + 1) * n]
            if i == 0: V[E] = [.86, .86, .88]
            V[rim] = COL[i % 5]
    im = bpy.data.images.new('o', 2 * n, n, alpha=False); im.pixels.foreach_set(np.dstack([IM, np.ones((n, 2 * n), np.float32)]).ravel()); im.filepath_raw = os.path.abspath(out); im.file_format = 'PNG'; im.save()
if __name__ == '__main__': main()
