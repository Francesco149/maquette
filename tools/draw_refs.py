# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "scipy", "opencv-python-headless"]
# ///
"""One drawing becomes a turnaround to model from: the character as an UNLIT 3D model (no ink outline, no painted light), so the gates
compare like with like. Any image model that takes pictures as input can draw it.
  draw_refs.py prompts sheet|front|side|back|q|a65|bald|head_front|head_side|head_q [--note ...]     prints the prompt, what to attach and the shape, for an image tool of your own
  draw_refs.py draw sheet SRC OUT [--note ...] [--n 3]   front, left side, back, right side in one row, n tries, with $MQ_IMAGE (config.env)
  draw_refs.py bend FRONT SIDE BACK OUT chin=.64/.667 waist=... crotch=... knee=...   the cut views bent to the design's heights, by the marks of compare: what to redraw from when the proportions drift (layout.py)
  draw_refs.py draw views BENT SRC OUT                   front, side and back once more, each a picture of its own, drawn over BENT/front.png, side.png, back.png
  draw_refs.py draw extra SHEET SRC OUT [--note ...]     whole body at three-quarter, 65 degrees, bald head: to look at
  draw_refs.py crop FRONT SIDE Q OUT --heads H           the head of each cut view, enlarged, in one square frame: what the heads are drawn over
  draw_refs.py draw heads FRONT SIDE Q SRC OUT --heads H   crop, then the three heads, a square picture each: head_front, head_side, head_q (measured: cut each, then task --face-front --face-side --face-q)
  draw_refs.py compare DESIGN FRONT OUT.jpg [chin=.79/.78 waist=... crotch=... knee=...]   the design and the front view at one height: what the turnaround made shorter or thicker (proportions.py)
  draw_refs.py onehead right=X,Y/-/X,Y left=X,Y/X,Y/X,Y nose=... mouth=... chin=...   do head_front, head_side, head_q show one head? her pupils, nose tip, mouth and chin in the pixels of each (onehead.py)
  draw_refs.py onehead --turn OUT NAME:TURN:PUPILS=FILE ...   the cheeks too, against the film of refs turn: q:40:183=head_q.png; which drawing to throw away (PUPILS: from pupil to pupil in that set's front head)
  draw_refs.py turn HEAD OUT right=X,Y left=X,Y nose=X,Y mouth=X,Y chin=X,Y [--kind full] [--film FILE]   her bald front head turned by the video model ($MQ_VIDEO): one head by nature. How deep cheek, eye and jaw lie, and the head at 0 to 60 degrees (headfilm.py)
  draw_refs.py around FRONT BACK OUT right=X,Y left=X,Y [--note ...] [--film FILE]   after turn, same OUT: her whole head, hair and hat, filmed from the front view round to the back view: head_q, head_65 as they must be between the two, head_side only for the depth of eye and cheek (right, left: her pupils in FRONT; --note: what a hat, hood or tail of hair is, seen from the side)
  draw_refs.py cut PICTURE OUT name [name ...]           the figures left to right become OUT/name.png with a see-through background
--note: the design in words, above all what the drawing leaves open (empty hands, the length of every sleeve and skirt, how a wide sleeve opens)."""
import argparse, json, os, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from cutout import alpha, clean
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('cmd', choices=['prompts', 'draw', 'compare', 'onehead', 'turn', 'around', 'bend', 'crop', 'cut']); ap.add_argument('a', nargs='+'); ap.add_argument('--note', default=''); ap.add_argument('--n', type=int, default=3)
ap.add_argument('--only', default='q,a65,bald'); ap.add_argument('--heads', default='2.5', help='how many heads tall she is'); ap.add_argument('--bg', default='', help='cut: the flat background colour, if the picture has one (default: read off its corners)'); ap.add_argument('--kind', default='chibi', help='turn: chibi or full'); ap.add_argument('--turn', help='onehead: OUT of refs turn'); ap.add_argument('--film', help='turn: a film made elsewhere'); a = ap.parse_args()
LOOK = ('Style: the viewport of a finished hand-made anime game character model shown with UNLIT flat textures: clean flat colour areas, crisp edges, thin slightly darker lines only where cloth '
        'pieces or hair strands meet. NO black ink outline round the figure, NO drop shadows, NO glossy highlights on the hair, NO painted light. Transparent background if you can, else one flat colour '
        'that appears nowhere on the character (magenta, or bright green if she wears pink), no floor, no shadow, no text.')
SAME = f'The same character as in the picture: same face, build (about {a.heads} heads tall), hair and clothes. Hands empty. {a.note} '
R = 'Picture 1 is the approved turnaround of this character, picture 2 the original drawing. '
TURN = 'turned 40 degrees, so that her LEFT side comes towards us and her nose points to the lower left: the far eye a little more than half as wide as the near one, its iris whole, a strip of skin between it and the outline; the far cheek one soft convex curve from under the eye round into the chin, no straight slope and no hollow; the nose once, no second one at the outline; the near ear in full view, of the far one only what stands out beyond the head (animal ears do, a human ear is hidden)'
BUILD = ('Her proportions are measured against the drawing: as if she only stood up straight. Chin, shoulders, waist, crotch and knees at the same share of her height, legs exactly as long, and waist, thighs, knees and calves exactly as slim or as '
         'full as in the drawing, all relative to her height. Do not make her cuter, shorter in the leg, thicker or larger in the head. ')
P = {'sheet': (SAME + BUILD + 'Draw a modelling turnaround: four full-body views in ONE row, same size, same ground line, same head height, wide empty gaps between them. Left to right: (1) exact FRONT; (2) exact 90 degree side '
        'profile, nose to the LEFT edge of the picture; (3) exact BACK; (4) exact 90 degree side profile, nose to the RIGHT edge. Orthographic camera at chest height, no perspective, level. The same stiff A-pose in every view: both arms held '
        'straight, 40 degrees away from the body, so there is clear background between each arm and the body in the front and back views; fingers slightly apart, thumb forward; legs straight, feet a little apart. In the side views '
        'the near arm hangs in front of the body. Every length, hem and knot is at the same height in all four views. Every sleeve has the same cut in all four views: a wide kimono or robe sleeve is open along '
          'its WHOLE outer edge, so from the side one looks into a long opening as tall as that edge is in the front view, down to the lowest corner, the lining visible inside: never a small round cuff with a closed bag below it, unless the drawing shows one. ' + LOOK, '21:9', 'the drawing'),
     'q': (R + SAME + 'One full-body view of the model ' + TURN + '. Same A-pose, same proportions, orthographic, level camera. ' + LOOK, '3:4', 'the chosen sheet, the drawing'),
     'a65': (R + SAME + 'Two full-body views side by side with a wide gap, same size and ground line, orthographic, level camera, same A-pose: (1) the model turned 65 degrees, almost a side view, nose to the left, the far eye only just visible; (2) the model seen from behind at three-quarter (145 degrees), her back towards us. ' + LOOK, '4:3', 'the chosen sheet, the drawing'),
     'bald': (R + SAME + 'Only the HEAD of this character as a modelling reference for the face under the hair: completely bald, no hair, smooth skull, ears visible, same eyes, brows, mouth and expression, neck cut off cleanly. Three views in one row, same size, same height: (1) exact front; (2) the head ' + TURN + '; (3) exact 90 degree side profile, nose to the LEFT edge. ' + LOOK, '21:9', 'the chosen sheet, the drawing')}

AGAIN = 'Same framing: the figure at exactly the same place and size, every outline, height and width exactly where picture 1 has it. Do not move, turn, zoom or mirror it, do not correct its proportions, add nothing and leave nothing out. Where picture 1 has a black ink outline, leave it out: the colour areas go right up to its outer edge. '
VIEW = 'Picture 1 is one view of a modelling turnaround, a rough layout; picture 2 the original drawing of the same character. Draw the view of picture 1 again, clean and sharp, on the same flat background colour: '
HEAD = 'Picture 1 is a small blurry crop of a finished character sheet. Redraw exactly this picture, sharp and in full detail, on the same flat background colour: '
EYES = 'Eyelids, lashes, irises, brows and the line of the mouth crisp and exact: they are measured from this picture. The other pictures show the same character: take colours and details from them, not the framing. '
STY = LOOK.replace('Transparent background if you can, else one flat colour that appears nowhere on the character (magenta, or bright green if she wears pink), no floor', 'No floor'); assert STY != LOOK
for k, w in (('front', 'exact FRONT view'), ('side', 'exact 90 degree side profile, her LEFT side, nose to the LEFT edge of the picture'), ('back', 'exact BACK view')): P[k] = (VIEW + w + ', orthographic, level, hands empty. ' + AGAIN + a.note + ' ' + STY, '2:3', f'the bent {k} view, the drawing')
for k, w in (('front', 'the head from exactly in FRONT'), ('side', 'the head in exact side profile, nose to the LEFT edge'), ('q', 'the head ' + TURN)): P['head_' + k] = (HEAD + w + '. ' + AGAIN + EYES + a.note + ' ' + STY, '1:1', f"in_{k}.png of refs crop, {'the drawing' if k == 'front' else 'the finished head_front'}")

def kit(): sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kit', 'mq')); import headfilm; return headfilm
def call(kind, pics, out, tag):
    T = os.environ.get('MQ_IMAGE') or sys.exit('MQ_IMAGE is not set (config.env, docs/models.md). Without it: draw_refs.py prompts ' + kind + ', and draw with any image tool you have')
    prompt, aspect, _ = P[kind]; f = f'{out}/{tag}.png'; cmd = []
    for w in shlex.split(T):                                           # no shell: a note can hold any character
        cmd += [os.path.abspath(p) for p in pics] if w == '{images}' else [w.replace('{prompt}', prompt).replace('{aspect}', aspect).replace('{out}', os.path.abspath(f))]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or not os.path.exists(f): print(tag, 'no picture:', (r.stdout + r.stderr)[-400:]); return 1
    open(out + '/runs.jsonl', 'a').write(json.dumps(dict(t=time.strftime('%F %T'), tag=tag, prompt=prompt)) + '\n'); print(tag, 'ok'); return 0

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
elif a.cmd == 'draw' and a.a[0] == 'views' and len(a.a) == 4:
    d, src, out = a.a[1:]; os.makedirs(out, exist_ok=True)
    with ThreadPoolExecutor(3) as ex: sys.exit(1 if sum(ex.map(lambda k: call(k, [f'{d}/{k}.png', src], out, k), ('front', 'side', 'back'))) else 0)
elif a.cmd == 'draw' and a.a[0] == 'heads' and len(a.a) == 6:
    f, s, q, src, out = a.a[1:]; import layout; layout.crops(dict(front=f, side=s, q=q), float(a.heads), out); r = call('head_front', [out + '/in_front.png', src], out, 'head_front')      # the other two take its colours
    with ThreadPoolExecutor(2) as ex: sys.exit(1 if r or sum(ex.map(lambda k: call('head_' + k, [f'{out}/in_{k}.png', out + '/head_front.png'], out, 'head_' + k), ('side', 'q'))) else 0)
elif a.cmd == 'bend' and len(a.a) >= 5: import layout; layout.bend(a.a[:3], ' '.join(a.a[4:]), a.a[3])
elif a.cmd == 'crop' and len(a.a) == 4: import layout; layout.crops(dict(zip(('front', 'side', 'q'), a.a)), float(a.heads), a.a[3])
elif a.cmd == 'compare' and len(a.a) >= 3: import proportions; proportions.compare(*a.a[:2], ' '.join(a.a[3:]), a.a[2])
elif a.cmd == 'onehead' and a.turn: sys.exit(kit().against(a.turn, a.a, alpha))
elif a.cmd == 'onehead': import onehead; sys.exit(onehead.main(' '.join(a.a)))
elif a.cmd == 'turn' and len(a.a) >= 6: headfilm = kit(); headfilm.turn(alpha(a.a[0], a.bg), headfilm.marks(a.a[2:]), a.a[1], a.kind, a.film, a.note)
elif a.cmd == 'around' and len(a.a) == 5: m = dict(w.split('=') for w in a.a[3:]); kit().around(alpha(a.a[0]), alpha(a.a[1]), *[tuple(map(float, m[k].split(','))) for k in ('right', 'left')], a.a[2], a.film, a.note)
elif a.cmd == 'cut':
    p, out, *names = a.a; os.makedirs(out, exist_ok=True); I = clean(alpha(p, a.bg), a.bg); col, al = I[..., :3], I[..., 3] / 255; m = nd.binary_opening(al > .5, iterations=2); l, n = nd.label(nd.binary_dilation(m, iterations=6))
    size = nd.sum(m, l, range(1, n + 1)); keep = sorted(np.argsort(size)[::-1][:len(names)] + 1, key=lambda k: np.where((l == k).any(0))[0][0])
    if len(keep) != len(names): sys.exit(f'{len(keep)} figures found, {len(names)} names given')
    for k, nm in zip(keep, names):
        A = np.where(l == k, al, 0); y, x = np.where(A > .5); s = (slice(max(y.min() - 8, 0), y.max() + 9), slice(max(x.min() - 8, 0), x.max() + 9)); Image.fromarray(np.dstack([col, A * 255]).round().clip(0, 255).astype('uint8')[s]).save(f'{out}/{nm}.png'); print(nm, np.ptp(x), 'x', np.ptp(y))
else: ap.error('see --help')
