"""The design beside the turnaround. The modeller measures the turnaround, so whatever it changed about her is in the model for good: image models like to draw legs shorter and thicker and the head larger. Both figures at one height, feet
to top, a line through each landmark, and what is off. The pose differs, so the landmarks come from somebody who looks: a height each in design and turnaround, 0 the soles, 1 the top of the hair.
  compare(design, front, 'chin=.79/.78 waist=.62/.61 crotch=.47/.45 knee=.33/.29', out)      without the marks: the same picture with rulers to read them from
At waist, thigh and knee the width is measured across the limb as it stands (a leaning leg is not thicker). Where an arm, a skirt or a prop hides an edge, give the width yourself: knee=.33*.061/.29*.079 (shares of her height)."""
import numpy as np
from PIL import Image, ImageDraw
from cutout import alpha
H = 1400; TOL = .04; COL = dict(chin='#e0457b', shoulder='#d08020', waist='#2a8f4f', crotch='#3a62d0', thigh='#9a5ad0', knee='#c03030')

def figure(p):
    I = alpha(p); m = I[..., 3] > 127; y, x = np.where(m); I = I[y.min():y.max() + 1, x.min():x.max() + 1]; im = Image.fromarray(I.round().clip(0, 255).astype('uint8'), 'RGBA'); return im.resize((max(1, round(im.width * H / im.height)), H), Image.LANCZOS)
def across(M, ink, z, name):
    """Runs of figure along the row at height z: (width in heights, x0, x1 in pixels), each square to the way its limb goes, inside its drawn contour (the design has a thick one, the turnaround hardly any)."""
    def runs(y): r = np.flatnonzero(np.diff(np.r_[0, M[int(np.clip(y, 0, H - 1))].astype(int), 0])); return [(a, b) for a, b in zip(r[::2], r[1::2]) if b - a > .015 * H]
    y = (1 - z) * H; out = []
    for a, b in runs(y):
        c = []
        for d in (-.02 * H, .02 * H): n = [q for q in runs(y + d) if min(q[1], b) - max(q[0], a) > .5 * (b - a)]; c.append(np.mean(n[0]) if n else None)
        n = int(.012 * H); L, R_ = ink[int(y), a:a + n], ink[int(y), b - n:b][::-1]; a, b = a + (0 if L.all() else int(np.flatnonzero(L)[-1] + 1) if L.any() else 0), b - (0 if R_.all() else int(np.flatnonzero(R_)[-1] + 1) if R_.any() else 0)
        lean = 0 if None in c else (c[1] - c[0]) / (.04 * H); out.append(((b - a) / H / np.hypot(1, lean), a, b))
    return sorted(out, reverse=True)[:1 if name == 'waist' else 2]

def compare(design, front, marks, out):
    F = [figure(design), figure(front)]; at = {}; say = []
    for w in (marks or '').replace(',', ' ').split(): k, v = w.split('=', 1); at[k] = [tuple(float(q) for q in s.split('*')) for s in v.split('/')]
    W = [f.width + 150 for f in F]; S = Image.new('RGB', (sum(W), H + 60), (236, 238, 240)); D = ImageDraw.Draw(S); x0 = 0; M = [np.asarray(f)[..., 3] > 127 for f in F]; I = [np.asarray(f)[..., :3].max(-1) < 90 for f in F]; got = {}
    for i, f in enumerate(F):
        S.paste(f, (x0 + 100, 30), f); D.text((x0 + 104, 4), ('the design', 'the turnaround')[i], fill=(20, 20, 20), font_size=20)
        for k in range(0, 101): D.line([(x0 + 60, 30 + H * (1 - k / 100)), (x0 + (95 if k % 5 == 0 else 72), 30 + H * (1 - k / 100))], fill=(90, 90, 90)); k % 5 == 0 and D.text((x0 + 8, 20 + H * (1 - k / 100)), f'{k / 100:.2f}', fill=(60, 60, 60), font_size=18)
        for k in range(1, 20) if not at else (): D.line([(x0 + 95, 30 + H * k / 20), (x0 + W[i], 30 + H * k / 20)], fill=(150, 160, 175))
        for n, v in at.items():
            z = v[min(i, len(v) - 1)]; y = 30 + H * (1 - z[0]); c = COL.get(n, '#555555'); D.line([(x0 + 95, y), (x0 + W[i], y)], fill=c, width=2); D.text((x0 + 102, y - 24), f'{n} {z[0]:.3f}', fill=c, font_size=20)
            if n in ('waist', 'thigh', 'knee'):
                r = across(M[i], I[i], z[0], n); got[n, i] = z[1] if len(z) > 1 else float(np.mean([q[0] for q in r])) if r else None
                for _, a, b in r if len(z) < 2 else (): D.line([(x0 + 100 + a, y), (x0 + 100 + b, y)], fill=c, width=7)
        x0 += W[i]
    S.save(out, quality=92)
    if not at: print(f'{out}: read chin, shoulder, waist, crotch, knee off both rulers and give them: "chin=.79/.78 waist=... crotch=... knee=..." (design/turnaround; look close, a hundredth matters)'); return None
    def off(what, a, b, more, less):
        d = b / a - 1; bad = abs(d) > TOL; print(f"{'WARN' if bad else 'ok  '} {what}: {a:.3f} in the design, {b:.3f} in the turnaround ({d:+.0%})"); bad and say.append(f'{more if d > 0 else less} by {abs(d):.0%}')
    v = {n: (q[0][0], q[-1][0]) for n, q in at.items()}
    if 'chin' in v: off('heads tall', *(1 / (1 - z) for z in v['chin']), 'the head smaller', 'the head larger')
    for n, what in (('shoulder', 'shoulder height'), ('waist', 'waist height'), ('crotch', 'legs, sole to crotch'), ('knee', 'lower legs, sole to knee')):
        if n in v: off(what, *v[n], what.split(',')[0] + (' longer' if 'legs' in what else ' higher'), what.split(',')[0] + (' shorter' if 'legs' in what else ' lower'))
    for n in ('waist', 'thigh', 'knee'):
        if got.get((n, 0)) and got.get((n, 1)): off(f'{n}, how wide', got[n, 0], got[n, 1], f'{n} thicker', f'{n} thinner')
    print(f"{out}: show it to the person BEFORE anybody models" + (', and say it: in the turnaround ' + ', '.join(say) + '. Draw it again, or have their yes' if say else '')); return say
if __name__ == '__main__':
    import sys; compare(sys.argv[1], sys.argv[2], ' '.join(sys.argv[4:]), sys.argv[3])
