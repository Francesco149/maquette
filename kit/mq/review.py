# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow"]
# ///
"""The blind review and what becomes of it (./mq.sh review). A fault that a reviewer named stays open until another reviewer has seen it mended: the one who mended it is no judge of it.
  pack WS DIR     what the reviewer gets: the look_* sheets, the drawings, and the faces large, drawing beside model
  read WS         the reviewer's answer (out/review.md) becomes out/faults.json, numbered
  again WS DIR    the open faults only, each cut out of the pictures before and after
  close WS        his answer (out/review_again.md): closed, still there, worse, new
  done WS         the open faults; exit 0 when there are none, or NOTES.md gives a reason for each (a line "fault 3: why it stays")"""
import json, os, re, shutil, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FR = 1.25; BG = (136, 153, 170); cmd, W = sys.argv[1], os.path.abspath(sys.argv[2]); OUT = W + '/out/'; F = OUT + 'faults.json'; HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda: json.load(open(F)) if os.path.exists(F) else []
def save(L): json.dump(L, open(F, 'w'), indent=1)
def pic(p, box=None, n=900):
    I = Image.open(p).convert('RGBA'); B = Image.new('RGBA', I.size, (*BG, 255)); B.alpha_composite(I); B = B.crop([round(v) for v in box]) if box else B; k = n / B.height; return B.convert('RGB').resize((max(1, round(B.width * k)), n), Image.LANCZOS)
def row(ims, names, lines=False):
    S = Image.new('RGB', (sum(i.width for i in ims) + 6 * (len(ims) - 1), ims[0].height), (40, 40, 40)); D = ImageDraw.Draw(S); x = 0
    for i, n in zip(ims, names): S.paste(i, (x, 0)); D.text((x + 10, 8), n, fill=(255, 255, 80), font_size=26, stroke_width=2, stroke_fill=(0, 0, 0)); x += i.width + 6
    for k in range(1, 10) if lines else (): D.line([(0, S.height * k / 10), (S.width, S.height * k / 10)], fill=(90, 90, 110), width=2)
    return S

def sheets(D):
    """Everything the reviewer looks at, into D."""
    T = json.load(open(W + '/ref/task.json')); f = T['face_focus']; C, R = OUT + 'check/', W + '/ref/'
    def head(p):                                                       # of a whole figure: the head stands over the feet
        I = np.asarray(Image.open(p).convert('RGBA'))[..., 3] > 127; y = np.flatnonzero(I.any(1)); h = np.ptp(y); w = f[3] * h; cy = y[0] + (1.0 - f[2]) * h; x = np.flatnonzero(I[int(y[-1] - .1 * h):].any(0)); cx = (x[0] + x[-1]) / 2; return cx - w * .62, cy - w * .62, cx + w * .62, cy + w * .62
    for v, name in (('front', '1_front'), ('q', '2_quarter'), ('side', '3_side')):
        p = f'{R}face_{v}.png'; box = None
        if not os.path.exists(p) and v == 'q' and os.path.exists(R + 'look_q.png'): p = R + 'look_q.png'; box = head(p)
        if os.path.exists(C + f'face_{v}.png'): L = [(pic(p, box), 'drawing' + (', turned less or more' if v == 'q' else ''))] if os.path.exists(p) else []; L += [(pic(C + f'face_{v}.png'), 'model')] + ([(pic(C + 'faceclay_q.png'), 'model, clay')] if v == 'q' else []); row(*zip(*L)).save(f'{D}/face_{name}.jpg', quality=90)
    L = [(pic(f'{C}face_round{i}.png'), 'model, ' + n) for i, n in ((0, 'the other side'), (2, 'from below'), (3, 'from below')) if os.path.exists(f'{C}face_round{i}.png')]; L and row(*zip(*L)).save(D + '/face_4_round.jpg', quality=90)
    E = [C + f'face_{n}.png' for n in ('q', 'round0', 'round2', 'round3')]
    if all(map(os.path.exists, E)):                                    # the eyes once more, twice as near: skin where white belongs is a sliver
        S = Image.new('RGB', (2006, 1006), BG)
        for k, (p, x, y) in enumerate(zip(E, (.05, .35, .05, .35), (.33, .33, .23, .23))): n = Image.open(p).width; I = pic(p, (x * n, y * n, (x + .6) * n, (y + .3) * n), 500); S.paste(I, (k % 2 * 1006, k // 2 * 506))
        S.save(D + '/face_5_eyes.jpg', quality=92)
    def near(p, x0, y0, x1, y1, n=900, box=None): I = pic(p, box, 1000); w = I.width; I = I.crop((round(x0 * w), round(y0 * 1000), round(x1 * w), round(y1 * 1000))); return I.resize((round(I.width * n / I.height), n), Image.LANCZOS)
    q = R + 'face_q.png' if os.path.exists(R + 'face_q.png') else R + 'look_q.png'; far, neck, side = (0, .28, .55, .88), (.1, .5, .9, 1.), (0, .2, .6, .92)      # one place a picture, large: what nobody saw on the whole face was seen here (of a whole figure one only knows about where the head is: more of that drawing)
    if os.path.exists(E[0]) and os.path.exists(E[1]):
        L = [(near(q, *far) if q.endswith('face_q.png') else near(q, .1, .15, 1, .95, box=head(q)), 'drawing')] if os.path.exists(q) else []; row(*zip(*L, (near(E[0], *far), 'model'), (near(E[1], 1 - far[2], far[1], 1, far[3]), 'model, the other side'))).save(D + '/face_6_far.jpg', quality=92)
        row([near(p, *neck, n=640) for p in E[:2]], ['model', 'model, the other side']).save(D + '/face_7_neck.jpg', quality=92)
    if os.path.exists(R + 'face_side.png') and os.path.exists(C + 'face_side.png'): row([near(p + 'face_side.png', *side) for p in (R, C)], ['drawing', 'model']).save(D + '/face_8_profile.jpg', quality=92)
    tight = lambda p: pic(p, Image.open(p).convert('RGBA').getchannel('A').point(lambda a: 255 * (a > 127)).getbbox(), 1300)      # all at one height
    if os.path.exists(R + 'look_original.png'): row([tight(p) for p in (R + 'look_original.png', R + 'front.png', C + 'tex_front.png')], ['the design', 'the measured drawing', 'model'], True).save(D + '/body_design.jpg', quality=90)
    for p in os.listdir(OUT):
        if p.startswith('look_') and p.endswith('.jpg'): shutil.copy(OUT + p, D)

def faults(text, again=False):
    for l in text.splitlines():
        q = [c.strip(' *`') for c in l.strip().strip('|').split('|')]
        if again and len(q) >= 3 and (m := re.fullmatch(r'(?:fault )?(\d+)\.?', q[0], re.I)) and (s := re.match(r'closed|still|worse', q[1], re.I)): yield int(m[1]), s[0].lower(), ' | '.join(q[2:])
        elif len(q) >= 5 and re.fullmatch(r'\d+\.?|new', q[0], re.I) and re.match(r'serious|minor', q[1], re.I): m = re.match(r'\s*([\w.]+?)(?:\.jpg)?[\s:,]+\(?([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)', q[2]); yield 0, 'open', dict(grave='serious' in q[1].lower(), where=q[2], pic=m[1] if m else '', box=[min(1., float(v)) for v in m.groups()[1:]] if m else [], what=q[3], should=' | '.join(q[4:]))

if cmd == 'pack':
    n = 1 + max([int(d) for d in os.listdir(OUT + 'review')] if os.path.isdir(OUT + 'review') else [0]); D = f'{OUT}review/{n}'; os.makedirs(D); sheets(D); R = sys.argv[3]
    for p in os.listdir(D): shutil.copy(f'{D}/{p}', R)
    for p in os.listdir(W + '/ref'): p.endswith('.png') and shutil.copy(f'{W}/ref/{p}', f'{R}/ref_{p}')
elif cmd == 'read':
    n = max(int(d) for d in os.listdir(OUT + 'review')); old = [f for f in load() if f['state'] == 'open']; new = [f for _, _, f in faults(open(OUT + 'review.md').read())]
    if not new and 'PASS' not in open(OUT + 'review.md').read(): sys.exit('no faults could be read from out/review.md: one a line, as REVIEW.md asks')
    k = max([f['id'] for f in load()], default=0); save(load() + [dict(f, id=k + i + 1, state='open', round=n, said=[]) for i, f in enumerate(new)]); print(f"{len(new)} faults, {sum(f['grave'] for f in new)} of them SERIOUS: out/faults.json. Mend, ./mq.sh check, then ./mq.sh review --again" + (f'; {len(old)} from before are still open' if old else ''))
elif cmd == 'again':
    R = sys.argv[3]; L = [f for f in load() if f['state'] == 'open']; N = OUT + 'review/now'; shutil.rmtree(N, ignore_errors=True); os.makedirs(N); sheets(N); pages = []
    if not L: sys.exit('no fault is open')
    for f in L:
        a, b = f"{OUT}review/{f['round']}/{f['pic']}.jpg", f"{N}/{f['pic']}.jpg"; r = []
        if not os.path.exists(a) or not os.path.exists(b): a = b = None
        for p, t in ((a, 'before'), (b, 'after')):
            I = Image.open(p) if p else Image.new('RGB', (900, 500), BG); x0, y0, x1, y1 = f['box'] if p and len(f['box']) == 4 else (0, 0, 1, 1); w, h = max((x1 - x0) * I.width * 1.5, 160), max((y1 - y0) * I.height * 1.5, 160); cx, cy = (x0 + x1) / 2 * I.width, (y0 + y1) / 2 * I.height
            I = I.crop((round(max(0, cx - w / 2)), round(max(0, cy - h / 2)), round(min(I.width, cx + w / 2)), round(min(I.height, cy + h / 2)))); k = min(780 / I.width, 620 / I.height); S = Image.new('RGB', (780, 640), BG); I = I.resize((max(1, round(I.width * k)), max(1, round(I.height * k))), Image.LANCZOS); S.paste(I, ((780 - I.width) // 2, 20)); r.append((S, f"fault {f['id']} {t}"))
        pages.append(r)
    for i in range(0, len(pages), 2):                                  # two faults a picture
        S = [row(*zip(*p)) for p in pages[i:i + 2]]; P = Image.new('RGB', (S[0].width, sum(q.height + 6 for q in S))); [P.paste(q, (0, k * (q.height + 6))) for k, q in enumerate(S)]; P.save(f'{R}/faults_{i // 2 + 1}.jpg', quality=90)
    for p in ('face_1_front', 'face_2_quarter', 'face_3_side', 'face_4_round', 'face_5_eyes', 'face_6_far', 'face_7_neck', 'face_8_profile'): os.path.exists(f'{N}/{p}.jpg') and shutil.copy(f'{N}/{p}.jpg', R)
    open(R + '/AGENTS.md', 'w').write(open(HERE + '/REVIEW_AGAIN.md').read() + '\n' + '\n'.join(f"{f['id']} | {'SERIOUS' if f['grave'] else 'minor'} | {f['where']} | {f['what']} | {f['should']}" for f in L) + '\n')
elif cmd == 'close':
    L = load(); A = list(faults(open(OUT + 'review_again.md').read(), True)); by = {f['id']: f for f in L}; k = max(by, default=0); n = 1 + max([int(d) for d in os.listdir(OUT + 'review') if d.isdigit()], default=0); os.path.isdir(OUT + 'review/now') and os.rename(OUT + 'review/now', f'{OUT}review/{n}')
    for i, s, t in A:
        if s == 'open': k += 1; L.append(dict(t, id=k, state='open', round=n, said=[]))
        elif i in by: by[i]['state'] = 'closed' if s == 'closed' else 'open'; by[i]['said'].append(f'{s}: {t}')
    save(L); print(f"{sum(s == 'closed' for _, s, _ in A)} closed, {sum(s in ('still', 'worse') for _, s, _ in A)} still there or worse, {sum(s == 'open' for _, s, _ in A)} new")
if cmd in ('read', 'close', 'done', 'brief'):
    L = load(); N = open(W + '/NOTES.md').read() if os.path.exists(W + '/NOTES.md') else ''; why = {int(k) for l in re.findall(r'(?im)^\W*faults? ([\d, and-]+):\W*\S{3}', N) for a, b in re.findall(r'(\d+)(?:-(\d+))?', l) for k in range(int(a), int(b or a) + 1)}; o = [f for f in L if f['state'] == 'open']; free = [f for f in o if f['id'] not in why]
    if cmd != 'brief':
        for f in o: print(f"  {f['id']} {'SERIOUS' if f['grave'] else 'minor'}{' (reason in NOTES.md)' if f['id'] in why else ''} {f['where']}: {f['what']}" + (f" [{f['said'][-1]}]" if f['said'] else ''))
    print(f'open faults: {len(free)}' + (f', {len(o) - len(free)} more with a reason in NOTES.md' if len(o) > len(free) else '') if os.path.exists(F) else 'open faults: no review yet (./mq.sh review)')
    if cmd == 'done': sys.exit(0 if os.path.exists(F) and not free else 1)
