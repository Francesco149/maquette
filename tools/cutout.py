"""A figure cut out of its flat background (draw_refs.py cut, sheet_to_task.py --face-front)."""
import numpy as np
from PIL import Image
from scipy import ndimage as nd
def alpha(p, bg=''):
    """The picture with a see-through background: its own, or the flat colour round the figures keyed out."""
    I = np.array(Image.open(p).convert('RGBA')).astype(float)
    if (I[..., 3] < 128).mean() > .03: return I
    c = np.array([int(bg.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)], float) if bg else np.median(np.vstack([I[:20, :20], I[:20, -20:], I[-20:, :20], I[-20:, -20:]]).reshape(-1, 4), 0)[:3]
    d = np.sqrt(((I[..., :3] - c) ** 2).sum(-1)); far = np.clip((d - 14) / 60, 0, 1); l, _ = nd.label(far < .5); rim = set(np.unique(np.r_[l[0], l[-1], l[:, 0], l[:, -1]])) - {0}
    sat = c.max() - c.min() > 90; bg = (far < .5) if sat else np.isin(l, list(rim))           # a strong colour is background wherever it is; white or grey only from the edge inwards
    near = nd.binary_dilation(bg, iterations=2); al = np.where(near, far, 1.); al[bg] = np.minimum(al[bg], far[bg]); k = np.clip(al, .05, 1)[..., None]
    I[..., :3] = np.where(near[..., None], np.clip((I[..., :3] - c * (1 - k)) / k, 0, 255), I[..., :3]); I[..., 3] = al * 255; print('background', '#%02x%02x%02x' % tuple(int(x) for x in c), 'taken out'); return I
