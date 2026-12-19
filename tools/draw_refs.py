# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "scipy"]
# ///
"""One drawing becomes a turnaround to model from: the character as an UNLIT 3D model (no ink outline, no painted light), so the gates
compare like with like. Any image model that takes pictures as input can draw it.
  draw_refs.py prompts sheet|q|a65|bald [--note ...]     prints the prompt, what to attach and the shape, for an image tool of your own
  draw_refs.py draw sheet SRC OUT [--note ...] [--n 3]   front, left side, back, right side in one row, n tries, with $MQ_IMAGE (config.env)
  draw_refs.py draw extra SHEET SRC OUT [--note ...]     three-quarter, 65 degrees, bald head: to look at, not measured
  draw_refs.py cut PICTURE OUT name [name ...]           the figures left to right become OUT/name.png with a see-through background
--note: the design in words, above all what the drawing leaves open (empty hands, the length of every sleeve and skirt, how a wide sleeve opens)."""
import argparse, json, os, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy import ndimage as nd
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('cmd', choices=['prompts', 'draw', 'cut']); ap.add_argument('a', nargs='+'); ap.add_argument('--note', default=''); ap.add_argument('--n', type=int, default=3)
ap.add_argument('--only', default='q,a65,bald'); ap.add_argument('--heads', default='2.5', help='how many heads tall she is'); ap.add_argument('--bg', default='', help='cut: the flat background colour, if the picture has one (default: read off its corners)'); a = ap.parse_args()
LOOK = ('Style: the viewport of a finished hand-made anime game character model shown with UNLIT flat textures: clean flat colour areas, crisp edges, thin slightly darker lines only where cloth '
        'pieces or hair strands meet. NO black ink outline round the figure, NO drop shadows, NO glossy highlights on the hair, NO painted light. Transparent background if you can, else one flat colour '
        'that appears nowhere on the character (magenta, or bright green if she wears pink), no floor, no shadow, no text.')
SAME = f'The same character as in the picture: same face, proportions (about {a.heads} heads tall), hair and clothes. Hands empty. {a.note} '
R = 'Picture 1 is the approved turnaround of this character, picture 2 the original drawing. '
P = {'sheet': (SAME + 'Draw a modelling turnaround: four full-body views in ONE row, same size, same ground line, same head height, wide empty gaps between them. Left to right: (1) exact FRONT; (2) exact 90 degree side '
        'profile, nose to the LEFT edge of the picture; (3) exact BACK; (4) exact 90 degree side profile, nose to the RIGHT edge. Orthographic camera at chest height, no perspective, level. The same stiff A-pose in every view: both arms held '
        'straight, 40 degrees away from the body, so there is clear background between each arm and the body in the front and back views; fingers slightly apart, thumb forward; legs straight, feet a little apart. In the side views '
        'the near arm hangs in front of the body. Every length, hem and knot is at the same height in all four views. Every sleeve has the same cut in all four views: a wide kimono or robe sleeve is open along '
          'its WHOLE outer edge, so from the side one looks into a long opening as tall as that edge is in the front view, down to the lowest corner, the lining visible inside: never a small round cuff with a closed bag below it, unless the drawing shows one. ' + LOOK, '21:9', 'the drawing'),
     'q': (R + SAME + 'One full-body view of the model turned 40 degrees, so that her LEFT side comes towards us and her nose points towards the lower left of the picture. Same A-pose, same proportions, orthographic, level camera. ' + LOOK, '3:4', 'the chosen sheet, the drawing'),
     'a65': (R + SAME + 'Two full-body views side by side with a wide gap, same size and ground line, orthographic, level camera, same A-pose: (1) the model turned 65 degrees, almost a side view, nose to the left, the far eye only just visible; (2) the model seen from behind at three-quarter (145 degrees), her back towards us. ' + LOOK, '4:3', 'the chosen sheet, the drawing'),
     'bald': (R + SAME + 'Only the HEAD of this character as a modelling reference for the face under the hair: completely bald, no hair, smooth skull, ears visible, same eyes, brows, mouth and expression, neck cut off cleanly. Two views side by side, same size, same height: (1) exact front; (2) exact 90 degree side profile, nose to the LEFT edge. ' + LOOK, '16:9', 'the chosen sheet, the drawing')}

def call(kind, pics, out, tag):
    T = os.environ.get('MQ_IMAGE') or sys.exit('MQ_IMAGE is not set (config.env, docs/models.md). Without it: draw_refs.py prompts ' + kind + ', and draw with any image tool you have')
    prompt, aspect, _ = P[kind]; f = f'{out}/{tag}.png'; cmd = []
    for w in shlex.split(T):                                           # no shell: a note can hold any character
        cmd += [os.path.abspath(p) for p in pics] if w == '{images}' else [w.replace('{prompt}', prompt).replace('{aspect}', aspect).replace('{out}', os.path.abspath(f))]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or not os.path.exists(f): print(tag, 'no picture:', (r.stdout + r.stderr)[-400:]); return 1
    open(out + '/runs.jsonl', 'a').write(json.dumps(dict(t=time.strftime('%F %T'), tag=tag, prompt=prompt)) + '\n'); print(tag, 'ok'); return 0

def alpha(p):
    """The picture with a see-through background: its own, or the flat colour round the figures keyed out."""
    I = np.array(Image.open(p).convert('RGBA')).astype(float)
    if (I[..., 3] < 128).mean() > .03: return I
    c = np.array([int(a.bg.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)], float) if a.bg else np.median(np.vstack([I[:20, :20], I[:20, -20:], I[-20:, :20], I[-20:, -20:]]).reshape(-1, 4), 0)[:3]
    d = np.sqrt(((I[..., :3] - c) ** 2).sum(-1)); far = np.clip((d - 14) / 60, 0, 1); l, _ = nd.label(far < .5); rim = set(np.unique(np.r_[l[0], l[-1], l[:, 0], l[:, -1]])) - {0}
    sat = c.max() - c.min() > 90; bg = (far < .5) if sat else np.isin(l, list(rim))           # a strong colour is background wherever it is; white or grey only from the edge inwards
    near = nd.binary_dilation(bg, iterations=2); al = np.where(near, far, 1.); al[bg] = np.minimum(al[bg], far[bg]); k = np.clip(al, .05, 1)[..., None]
    I[..., :3] = np.where(near[..., None], np.clip((I[..., :3] - c * (1 - k)) / k, 0, 255), I[..., :3]); I[..., 3] = al * 255; print('background', '#%02x%02x%02x' % tuple(int(x) for x in c), 'taken out'); return I

if a.cmd == 'prompts':
    for k in a.a:
        if k not in P: sys.exit(f'one of {", ".join(P)}')
        print(f'## {k}\nattach: {P[k][2]}\naspect: {P[k][1]}, as large as it goes (4k)\nprompt: {P[k][0]}\n')
elif a.cmd == 'draw' and a.a[0] == 'sheet' and len(a.a) == 3:
    src, out = a.a[1:]; os.makedirs(out, exist_ok=True)
    with ThreadPoolExecutor(4) as ex: bad = sum(ex.map(lambda i: call('sheet', [src], out, f'sheet{i}'), range(a.n)))
    sys.exit(1 if bad == a.n else 0)
elif a.cmd == 'draw' and a.a[0] == 'extra' and len(a.a) == 4:
    sh, src, out = a.a[1:]; os.makedirs(out, exist_ok=True)
    with ThreadPoolExecutor(3) as ex: sys.exit(1 if sum(ex.map(lambda k: call(k, [sh, src], out, k), a.only.split(','))) else 0)
elif a.cmd == 'cut':
    p, out, *names = a.a; os.makedirs(out, exist_ok=True); I = alpha(p); col, al = I[..., :3], I[..., 3] / 255; m = nd.binary_opening(al > .5, iterations=2); l, n = nd.label(nd.binary_dilation(m, iterations=6))
    size = nd.sum(m, l, range(1, n + 1)); keep = sorted(np.argsort(size)[::-1][:len(names)] + 1, key=lambda k: np.where((l == k).any(0))[0][0])
    if len(keep) != len(names): sys.exit(f'{len(keep)} figures found, {len(names)} names given')
    for k, nm in zip(keep, names):
        A = np.where(l == k, al, 0); y, x = np.where(A > .5); s = (slice(max(y.min() - 8, 0), y.max() + 9), slice(max(x.min() - 8, 0), x.max() + 9)); Image.fromarray(np.dstack([col, A * 255]).round().clip(0, 255).astype('uint8')[s]).save(f'{out}/{nm}.png'); print(nm, np.ptp(x), 'x', np.ptp(y))
else: ap.error('see --help')
