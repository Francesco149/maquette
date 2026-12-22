"""A figure cut out of its flat background (draw_refs.py cut, sheet_to_task.py --face-front)."""
import numpy as np
from PIL import Image
from scipy import ndimage as nd
KEY = {}                                                               # the background taken out last: clean() needs it
def alpha(p, bg=''):
    """The picture with a see-through background: its own, or the flat colour round the figures keyed out."""
    I = np.array(Image.open(p).convert('RGBA')).astype(float)
    KEY.clear()
    if (I[..., 3] < 128).mean() > .03: return I
    c = np.array([int(bg.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)], float) if bg else np.median(np.vstack([I[:20, :20], I[:20, -20:], I[-20:, :20], I[-20:, -20:]]).reshape(-1, 4), 0)[:3]
    d = np.sqrt(((I[..., :3] - c) ** 2).sum(-1)); far = np.clip((d - 14) / 60, 0, 1); l, _ = nd.label(far < .5); rim = set(np.unique(np.r_[l[0], l[-1], l[:, 0], l[:, -1]])) - {0}
    sat = c.max() - c.min() > 90; bg = (far < .5) if sat else np.isin(l, list(rim))           # a strong colour is background wherever it is; white or grey only from the edge inwards
    near = nd.binary_dilation(bg, iterations=2); al = np.where(near, far, 1.); al[bg] = np.minimum(al[bg], far[bg]); k = np.clip(al, .05, 1)[..., None]
    I[..., :3] = np.where(near[..., None], np.clip((I[..., :3] - c * (1 - k)) / k, 0, 255), I[..., :3]); I[..., 3] = al * 255; print('background', '#%02x%02x%02x' % tuple(int(x) for x in c), 'taken out'); KEY['bg'] = c; return I

def clean(I, bg=''):
    """What a strong background colour leaves behind: a tinted rim, spots shut in between strands. A pixel that leans the background's way, near the edge or in a small patch, takes the colour of the nearest sound one; a spot of nearly pure background is a hole. A part of hers in that colour is left alone inside."""
    c = np.array([int(bg.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)], float) if bg else KEY.get('bg'); a = I[..., 3]
    if c is None or c.max() - c.min() <= 90: return I
    u = c - c.mean(); u /= np.linalg.norm(u); h = I[..., :3] - I[..., :3].mean(-1, keepdims=True); d = h @ u; t = (a > 0) & (d > 24) & (d > .86 * np.linalg.norm(h, axis=-1)); n = max(3, round(np.ptp(np.flatnonzero((a > 127).any(1))) / 250)); deep = nd.distance_transform_edt(a > 127)
    l, k = nd.label(nd.binary_dilation(t, iterations=1) & (a > 0)); size = nd.sum(t, l, range(k + 1)); inner = nd.maximum(deep, l, range(k + 1)); fix = t & ((deep <= n) | ((size < 60 * n * n) & (inner < 2 * n + 12))[l] | (inner < 3 * n)[l]); hole = fix & (np.sqrt(((I[..., :3] - c) ** 2).sum(-1)) < 60)
    good = (a > 250) & ~nd.binary_dilation(t, iterations=2) & (deep > 2.5); fix |= nd.binary_dilation(fix, iterations=1) & (a > 0) & (d > 8) | (deep <= 2) & (a > 0) & (d < -8); j = nd.distance_transform_edt(~good, return_distances=False, return_indices=True); O = I.copy(); O[fix, :3] = I[..., :3][tuple(j)][fix]; O[hole, 3] = 0
    print(f"the background's colour out of {int(fix.sum())} pixels" + (f', {int(hole.sum())} of them holes' if hole.any() else '')); return O
