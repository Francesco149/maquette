# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "scipy"]
# ///
"""Generated pictures become a task (no oracle). Cut-outs with alpha: front, side (her left: facing the picture's left
edge), back; --look adds pictures the agent only looks at (more angles, a bald head, the original).
  sheet_to_task.py OUT --front F --side S --back B --eye Z [--face-front HF] [--face-side HS] [--face-q HQ] [--design D --marks M] [--look NAME=FILE ...] [--folds JSON] [--parts NAME ...] [--kind chibi|full]
--face-front, --face-side: the same head drawn large (draw_refs.py: head), any size, see-through or on a flat colour. It is laid over the front or side picture by itself (headshot.py) and becomes the measured close-up
face_front / face_side: at full size the face in a turnaround is a hundred pixels wide, too few to trace an eyelid from. OUT/face_check.jpg shows how it lies.
--face-q: the same head from three-quarter. A picture of its own may be of another size than --face-front: found by itself and said, or --q-size. How far it is turned: by --pupils (from pupil to pupil, as in the files), else by fitting (headturn.py), which good heads allow within 4 degrees and odd ones not. It is measured too: the face that front and side leave open
--design, --marks: the picture it all began with, held against the front view: heads tall, legs, waist, knees (proportions.py). OUT/design_check.jpg is for the person, before anybody models
--eye: the eye line's height, 0 feet .. 1 top of the hair (read it off the front picture).
The views are brought to one scale and checked against each other BEFORE any modelling: a model cannot match pictures
that disagree. Exit 2 = regenerate the named view."""
import argparse, json, os, shutil, sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from cutout import alpha
import headshot, headturn, proportions
ap = argparse.ArgumentParser(); ap.add_argument('out'); [ap.add_argument('--' + k) for k in ('front', 'side', 'back')]; ap.add_argument('--face-front'); ap.add_argument('--face-side'); ap.add_argument('--face-q'); ap.add_argument('--pupils', default='', help='412/305: from pupil to pupil in the front head and in --face-q, in their own pixels'); ap.add_argument('--q-size', type=float, help='how many pixels of --face-q are one of --face-front; found by itself if not given'); ap.add_argument('--bald-turn', help='OUT of refs turn: her bald head at five known angles, off one film, becomes look_bald.png; ./mq.sh head holds the model against it'); ap.add_argument('--design'); ap.add_argument('--marks', default=''); ap.add_argument('--look', nargs='*', default=[], metavar='NAME=FILE'); ap.add_argument('--folds', type=json.loads, default={}, help='{"hakama": 12}: parts whose folds must be geometry'); ap.add_argument('--parts', nargs='*', default=[]); ap.add_argument('--contour', type=float, default=.0024, help='width of the drawn outer line, cut away: it is not a part'); ap.add_argument('--brief', default='', help='what the pictures cannot say'); ap.add_argument('--eye', type=float, required=True); ap.add_argument('--kind', default='chibi'); ap.add_argument('--asym', action='store_true', help='the design itself is lopsided'); a = ap.parse_args()
N, FR = 2048, 1.25; os.makedirs(a.out, exist_ok=True); bad = []
def load(p, centre):
    I = np.asarray(Image.open(p).convert('RGBA')).copy(); m = I[..., 3] > 127
    if m.mean() > .97: sys.exit(f'{p}: no transparent background, cut it out first')
    y, x = np.where(m); y0, y1 = y.min(), y.max(); k = N / FR / (y1 - y0 + 1); im = Image.fromarray(I); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    cx = (x.min() + x.max()) / 2 if centre == 'box' else np.median(x[y > y1 - (y1 - y0) * .12]); o = Image.new('RGBA', (N, N)); o.paste(im, (round(N / 2 - cx * k), round(N / 2 + N / FR / 2 - (y1 + 1) * k))); return o
def trim(i):
    I = np.asarray(i).copy(); r = round(a.contour * N / FR); y, x = np.mgrid[-r:r + 1, -r:r + 1]
    if r: I[..., 3] = np.minimum(I[..., 3], np.where(nd.binary_erosion(I[..., 3] > 127, x * x + y * y <= r * r), 255, 0))
    return Image.fromarray(I)
whole = dict(front=load(a.front, 'box'), side=load(a.side, 'feet'), back=load(a.back, 'box')); M = lambda i: np.asarray(i)[..., 3] > 127
iou = lambda p, q: (p & q).sum() / (p | q).sum()
# The middle of a picture's outline is not her middle: hair or a tail that reaches further in one view than in the other moves her aside. One body cannot match a front and a back
# whose middles differ, and 10 thousandths of her height cost a modeller hours: the shift at which the front covers the mirrored back best says by how much they do.
f, b = M(whole['front'])[::8], M(whole['back'])[::8, ::-1]; R = N // 16; k = max(range(-R, R + 1), key=lambda k: (iou(np.roll(f, k, 1), b), -abs(k))); off = abs(k) * FR / N
if off > .003:
    mid = lambda m: abs(np.median([np.ptp(x) / 2 + x[0] for x in map(np.flatnonzero, m) if len(x)]) - m.shape[1] / 2); n = 'front' if mid(f) >= mid(b) else 'back'
    o = Image.new('RGBA', (N, N)); o.paste(whole[n], (k, 0)); whole[n] = o; print(f'{n}: she stood {off * 1000:.0f} thousandths of her height beside the middle (measured against the other view, mirrored): moved. Look at {n}.png: nose, navel and the gap between the feet belong on the middle line')
F, S, B = (trim(whole[n]) for n in ('front', 'side', 'back'))
mb = iou(M(F), M(B)[:, ::-1]); print(f'front against the mirrored back: {mb:.3f} (want 0.90)'); mb < .90 and bad.append('back')
if not a.asym: s = iou(M(F), M(F)[:, ::-1]); print(f'front against itself mirrored: {s:.3f} (want 0.88: straight pose, level camera)'); s < .88 and bad.append('front')
wf, ws = M(F).sum(1) > 0, M(S).sum(1) > 0; rows = lambda i: np.array([np.ptp(np.where(r)[0]) if r.any() else 0 for r in M(i)])
# landmark rows: the neck is the narrowest place between head and body in both pictures
neck = lambda i: (lambda r: int(np.argmin(np.where((np.arange(N) > N * .25) & (np.arange(N) < N * .62) & (r > 0), r, 9999))))(rows(i)); d = abs(neck(F) - neck(S)) * FR / N; print(f'narrowest row between head and body, front against side: {d:.3f} of the height apart (a hint: long hair hides necks)')
for n, i in (('front', F), ('side', S), ('back', B)): i.save(f'{a.out}/{n}.png')
w = .36 if a.kind == 'chibi' else .19; big, seen, turn = {}, [], None; foc = [0, 0, a.eye + (.0 if a.kind == 'chibi' else -.005), w]
for n, i in (('front', F), ('side', S)):
    cx = N / 2 if n == 'front' else N / 2 + (np.where(M(S)[int(N * (.5 - (a.eye - .5) / FR))])[0].min() - N / 2) + w * .35 * N / FR
    if n == 'side': foc[1] = round((cx - N / 2) * FR / N, 4)
    h = w / FR * N / 2; cy = N * (.5 - (a.eye - .5) / FR); box = (round(cx - h), round(cy - h), round(cx + h), round(cy + h)); face = i.crop(box).resize((1536, 1536), Image.LANCZOS); shot = getattr(a, 'face_' + n)
    if shot:
        H, I, px = alpha(shot), np.asarray(whole[n]).astype(float), N / FR; side = n == 'side'; mid = N / 2 if not side else np.where(M(S)[int(cy)])[0].min(); r = headshot.register(H, I, px, N * (.5 - (max(.3, a.eye - 1.6 * (1 - a.eye)) - .5) / FR)); name = f'face_{n}: {os.path.basename(shot)}'
        if r is None: sys.exit(f'{name}: not found on the {n} picture')
        k, x, y, e = r; off = headshot.pieces(H, I, k, x, y, px, a.eye, mid, side); say = ', '.join(f"{q} {'%.2f' % (100 * np.hypot(u, v))}%" for q, u, v in off); print(f'{name}: laid over the {n} picture at {k:.4f} of its size; off by, in % of her height: {say}; what differs in all: {e:.0%}')
        far = []
        for q, u, v in off:
            lim = .008 if 'hair' in q else .004
            if abs(v) > lim: far.append(f"{q} {abs(v) * 100:.1f}% of her height too {'low' if v > 0 else 'high'}")
            if abs(u) > lim: far.append(f"{q} {abs(u) * 100:.1f}% too far {'left' if u > 0 else 'right'}")
        R, t = headshot.place(H, k, x, y, (box[0], box[1], box[2] - box[0]), 1536); q = round(a.contour * 1536 / w); yy, xx = np.mgrid[-q:q + 1, -q:q + 1]; e_ = nd.binary_erosion(np.pad(R[..., 3] > 127, 1, mode='edge'), xx * xx + yy * yy <= q * q)[1:-1, 1:-1] if q else True
        R[..., 3] = np.minimum(R[..., 3], np.where(e_ | ~nd.binary_erosion(t > .99, iterations=q + 2), 255, 0)); old = np.asarray(face).astype(float); on = lambda P: P[..., :3] * P[..., 3:] / 255 + 136 * (1 - P[..., 3:] / 255); seen.append(np.hstack([on(old), on(R), np.abs(on(old) - on(R)) * (t[..., None] > .5)]))
        t = np.clip(t * 4 - 3, 0, 1)[..., None]; face = Image.fromarray((R * t + old * (1 - t)).round().clip(0, 255).astype('uint8')); big[f'face_{n}'] = dict(scale=round(k, 5), at=[round(x, 1), round(y, 1)], off={q: round(float(np.hypot(u, v)), 4) for q, u, v in off})
        if k > 1.0: bad.append(f'the head close-up for {n}: only {1 / k:.2f} times as large as the sheet itself has her, it would be enlarged and blur. One square picture a head: refs draw heads')
        if far or e > .5: bad.append(f'the head close-up for {n} (' + ('; '.join(far) or 'it does not look like the same head') + f'): it must be the very head of the {n} picture, only larger')
    face.save(f'{a.out}/face_{n}.png')
if seen: Image.fromarray(np.vstack(seen).round().clip(0, 255).astype('uint8')).resize((1536, 512 * len(seen)), Image.LANCZOS).save(f'{a.out}/face_check.jpg'); print(f'{a.out}/face_check.jpg: the sheet, the close-up where it was laid, what differs')
if a.face_q:
    Q = alpha(a.face_q); px = N / FR; y = np.flatnonzero((Q[..., 3] > 127).any(1)); k0 = px / big['face_front']['scale'] if 'face_front' in big else np.ptp(y) + 1; C = [np.asarray(Image.open(f'{a.out}/face_{n}.png').convert('RGBA')) for n in ('front', 'side')]
    f = 1.
    if a.face_front:
        H = alpha(a.face_front); f, e = (a.q_size, 0) if a.q_size else headturn.size(H, Q, .85 * np.ptp(np.flatnonzero((H[..., 3] > 127).any(1)))); f = f if a.q_size or abs(f - 1) > .05 else 1.; k0 *= f
        if f != 1: print(f'--face-q: {f:.3f} of its pixels are one of --face-front ' + ('as you say' if a.q_size else f'(found by the heights of hair, eyes, mouth, misfit {e:.2f}; --q-size if that is wrong)'))
        if px / k0 > 1.0: bad.append(f'the three-quarter head is only {k0 / px:.2f} times as large as the sheet itself has her: one square picture a head, refs draw heads')
    p, q = map(float, a.pupils.split('/')) if a.pupils else (0, 0); q /= f; known = round(float(np.degrees(np.arccos(min(1., q / p)))), 1) if p else None      # both pupils lie equally deep: their distance shrinks with the cosine, whatever the face is like
    mid = [headturn.middle(np.asarray(whole[n]), 0, N / 2 - (a.eye - .5) * px) for n in ('front', 'side')]; r = headturn.fit(*C, Q, foc, k0, a.kind, [None if m is None else (m - N / 2) / px for m in mid], deg=known, loose=f != 1 and not a.q_size); name = f'the three-quarter head ({os.path.basename(a.face_q)})'
    if r is None: bad.append(name + ': not the head of the front view')
    elif not known and (r[4] > .45 or not 27 < r[0] < 58): bad.append(name + f': fitting is not sure how far it is turned ({r[0]:.0f} degrees, misfit {r[4]:.2f}). Measure from pupil to pupil in the front head and in this one, in their own pixels, and give --pupils FRONT/Q')
    else:
        d, k, x, y, e = r; h = w * k / 2; R = headshot.place(Q, 1., 0., 0., (x - h, y - h, 2 * h), 1536)[0]; c = round(a.contour * 1536 / w); yy, xx = np.mgrid[-c:c + 1, -c:c + 1]; m = np.pad(R[..., 3] > 127, c, mode='edge'); R[..., 3] = np.minimum(R[..., 3], np.where(nd.binary_erosion(m, xx * xx + yy * yy <= c * c)[c:-c or None, c:-c or None], 255, 0)); Image.fromarray(R.round().clip(0, 255).astype('uint8')).save(f'{a.out}/face_q.png'); turn = dict(yaw=round(float(d), 1), misfit=round(float(e), 2))
        print(f'{name}: turned {d:.0f} degrees ' + ('by its pupils' if known else 'as far as fitting can tell (misfit %.2f); --pupils FRONT/Q makes it sure' % e) + '; measured as face_q'); d < 27 and bad.append(name + f': turned only {d:.0f} degrees, which shows little that the front does not. Ask for more: the far eye half as wide as the near one'); d > 58 and bad.append(name + f': turned {d:.0f} degrees, nearly a side view')
for k in a.look: k, f = k.split('=', 1); shutil.copy(f, f'{a.out}/look_{k}.png')
if a.bald_turn: shutil.copy(a.bald_turn + '/bald_turn.png', a.out + '/look_bald.png')
json.dump(dict(views=dict(front=[0, 0], side=[90, 0], back=[180, 0]), face_focus=foc, kind=a.kind, generated=True, brief=a.brief, folds=a.folds, parts=a.parts, soft_views=dict(side=1.8, back=1.8, face_side=1.5, face_q=1.5), **({'closeups': big} if big else {}), **({'face_q': turn} if turn else {}), **({'bald': json.load(open(a.bald_turn + '/turn.json'))['turns']} if a.bald_turn else {})), open(a.out + '/task.json', 'w'), indent=1)
if a.design: proportions.compare(a.design, a.front, a.marks, a.out + '/design_check.jpg')
print('REGENERATE: ' + ', '.join(bad) if bad else 'the views agree'); sys.exit(2 if bad else 0)
