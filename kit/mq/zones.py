"""Spatial tints on a part's existing picture: use the actual triangles, not UV height.
A stripe crosses seams and neighbouring pieces at the same place. Mirrored UVs marked
by the modeller can take a second colour. Keep the working set to a batch of texels, not a 3D atlas."""
import numpy as np
from mq import paint, fit, visage

COLOURS = ('base', 'left', 'tips', 'inner', 'stripe', 'trim')
LIMITS = dict(start=(0, .98), scale=(.005, .5), width=(.001, .2))


def check(spec):
    if not isinstance(spec, dict): return
    for k in set(spec) | {'base'}:
        v = spec.get(k)
        if k in COLOURS:
            if not visage.hexa(v): raise ValueError(f'{k}: expected #rrggbb')
        elif k in LIMITS:
            lo, hi = LIMITS[k]
            if type(v) not in (int, float) or not lo <= v <= hi: raise ValueError(f'{k}: from {lo} to {hi}')
        else: raise ValueError(f'no tint zone {k}')


def unfold(group, pixels):
    """A symmetrical cap has one picture for two sides *inside* the same mesh.
    Give the right half a copy of just its strip of the atlas. No vertex splits."""
    h, w = pixels.shape[:2]; lo, hi, maps = h, 0, []
    for o in group:
        me = o.data
        uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv)
        uv = uv.reshape(-1, 2)
        if o.get('sym') == o.name:
            loops = [j for f in me.polygons if f.center.x < 0 for j in f.loop_indices]
            if loops:
                y = uv[loops, 1] * h
                lo = min(lo, max(0, int(y.min()) - 3))
                hi = max(hi, min(h, int(y.max()) + 4))
        else: loops = []
        maps.append((me, uv, loops))
    if hi <= lo: return pixels
    for me, uv, loops in maps:
        uv[:, 1] *= h
        uv[loops, 1] += h - lo
        uv[:, 1] /= h + hi - lo
        me.uv_layers[0].data.foreach_set('uv', uv.ravel())
    return np.concatenate([pixels, pixels[lo:hi]])


def colour(obs, spec, ref, bounds):
    import bpy
    colours = {k: visage.rgb(spec[k]).astype(np.float32) for k in COLOURS if k in spec}
    lo, hi = bounds; height = max(hi - lo, .001); start = spec.get('start', .57)
    scale = spec.get('scale', .04); width = spec.get('width', .012)
    smooth = fit.smooth
    groups = {}
    for o in obs:
        mat = o.data.materials[0]
        if 'left' in spec and o.get('sym') and o['sym'] != o.name:
            # One extra picture for the other half, never one per lock.
            groups.setdefault((mat, True), []).append(o)
        else: groups.setdefault((mat, False), []).append(o)
    for (mat, mirror), group in groups.items():
        if mirror:
            mat = mat.copy()
            for o in group: o.data.materials[0] = mat
    for (_, mirror), group in groups.items():
        tex = next(n for n in group[0].data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE')
        w, h = tex.image.size; pixels = np.empty((h, w, 4), np.float32); tex.image.pixels.foreach_get(pixels.ravel())
        if 'left' in spec and not mirror:
            pixels = unfold(group, pixels); h = len(pixels)
        tone = (pixels[:, :, :3] @ np.array(visage.LUM, np.float32)) / max(ref, .001)
        # Pad by two pixels. True interiors take precedence over a neighbour's padding.
        best = np.full((h, w), -3., np.float32)
        for o in group:
            me = o.data; me.calc_loop_triangles(); triangles = me.loop_triangles
            if not triangles: continue
            uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv)
            t = uv.reshape(-1, 2)[[q.loops[:] for q in triangles]] * [w, h]
            ids = np.array([q.vertices[:] for q in triangles]); V = fit.xyz(o)
            N = np.array([q.normal[:] for q in triangles])
            begin = np.floor(t.min(1) - 2).astype(int).clip(0)
            size = np.minimum(np.ceil(t.max(1) + 2).astype(int), [w, h]) - begin
            edges = np.linalg.norm(np.roll(t, 1, 1) - np.roll(t, -1, 1), axis=2)
            for r, x, y, weights, area in paint.scan(t, begin, size, 1e-8, -np.inf):
                d = np.min(weights * abs(area[r, None]) / np.maximum(edges[r], 1e-8), axis=1).astype(np.float32)
                np.maximum.at(best, (y, x), d); keep = (d >= -2) & (d == best[y, x])
                r, x, y = r[keep], x[keep], y[keep]
                X, Y, Z = paint.mix(weights[keep], V, ids[r]).T
                c = np.broadcast_to(colours['base'], (len(x), 3)).copy()
                def blend(k, a): c[:] += (colours[k] - c) * a[:, None]
                if 'left' in colours: blend('left', smooth(.5 + X / .004))
                if 'inner' in colours:
                    facing = (N[r, 0] * X + N[r, 1] * (Y - .01)) / np.maximum(np.hypot(X, Y - .01), .001)
                    blend('inner', smooth((-facing - .12) / .42))
                if 'tips' in colours: blend('tips', smooth(((hi - Z) / height - start) / (1 - start)))
                if 'stripe' in colours: blend('stripe', smooth((.16 - abs((Z - lo) / scale % 1 - .5)) * scale / .0015 + .5))
                if 'trim' in colours: blend('trim', smooth((lo + width - Z) / .0015 + .5))
                k = tone[y, x, None]; c *= np.clip(k, 0, 1)
                pixels[y, x, :3] = c + (1 - c) * np.clip(k - 1, 0, 1) * .8
        image = bpy.data.images.new(tex.image.name, w, h, alpha=True)
        image.pixels.foreach_set(pixels.ravel()); image.pack(); tex.image = image
