"""Are three drawings of a head one head? (refs onehead) An image model draws each view well and by itself: eyes that lie deeper from the side than at three quarters, a chin that is higher in one. Whoever models from them splits the difference, and the
face becomes nobody's. So before anything is modelled: the same five places, read off all three pictures in their own pixels, sizes free.
  marks: right=X,Y/-/X,Y left=X,Y/X,Y/X,Y nose=... mouth=... chin=...     in front / side / three quarters; right, left: HER pupils (the side picture has only the left one); mouth: where the middle line crosses it; - for what cannot be seen
  heads=FRONT.png,SIDE.png,Q.png, cut out: also whether crown, fringe and hat of the three can lie on one head (far outline: front width and side depth say how far it can reach at three quarters)
Heights must follow each other in every picture. Both pupils lie equally deep, so their distance says how far the head is turned, and then how far eyes and mouth lie behind the nose tip can be read off twice: at three quarters and from the side."""
import sys
import numpy as np
HEIGHT, DEPTH, EYES = .04, .10, (.12, .38)                             # shares of eye to chin; half face widths; half face widths behind the nose tip on heads that hold when turned
VIEW = ('front', 'side', 'three-quarter')

def reach(file, x, eye, tall, W, h):
    """How far to the left of column x a cut-out head reaches, in W, at heights h (0 chin, 1 eyes; tall: that in pixels): from the middle outwards, gaps between locks are no end."""
    from PIL import Image
    A = np.asarray(Image.open(file).convert('RGBA'))[..., 3] > 127; out = []
    for y in eye - (h - 1) * tall:
        z = np.flatnonzero(A[int(y), :int(x) + 1][::-1]) if 0 <= y < len(A) else []; g = np.flatnonzero(np.diff(z) > .22 * W) if len(z) else []; z = z[:g[0] + 1] if len(g) else z; out.append((z[-1] + 1) / W if len(z) > 9 and z[-1] < int(x) - 1 else np.nan)      # cut off by the picture's edge: unknown
    return np.array(out)

def round_(w, f, yaw, c=1.):
    """The far outline at yaw of a head w wide and f deep before the eyes, c from them to its widest place: (a round one's, the furthest any shape reaches). All in half face widths."""
    a = np.radians(yaw); return np.hypot(w * np.cos(a), (f + c) * np.sin(a)) - c * np.sin(a), w * np.cos(a) + f * np.sin(a)

def check(marks):
    """(lines to print, the pictures to draw again)"""
    M = {}; heads = None
    for w in marks.split():
        k, v = w.split('=', 1)
        if k == 'heads': heads = v.split(',') if v.count(',') == 2 else sys.exit('heads=FRONT.png,SIDE.png,Q.png'); continue
        p = [None if q in ('-', '') else np.array(list(map(float, q.split(',')))) for q in v.split('/')]
        if k not in ('right', 'left', 'nose', 'mouth', 'chin') or len(p) != 3: sys.exit(f'{w}: NAME=front/side/threequarter, one of right left nose mouth chin')
        M[k] = p
    if any(k not in M or M[k][0] is None or M[k][2] is None for k in ('right', 'left', 'nose')): sys.exit('right, left and nose are needed, in front and at three quarters')
    say, bad = [], set(); names = [k for k in ('left', 'nose', 'mouth', 'chin') if k in M]
    H = [{k: M[k][i][1] for k in names if M[k][i] is not None} for i in range(3)]; tall = max(H[0].values()) - H[0]['left']
    def off(i, j):                                                     # one picture's heights laid on the other's: size and place free
        k = [n for n in names if n in H[i] and n in H[j]]
        if len(k) < 3: return 0., ''
        a, b = np.array([H[i][n] for n in k]), np.array([H[j][n] for n in k]); f = np.polyfit(b, a, 1); r = (np.polyval(f, b) - a) / (max(a) - min(a)); n = int(abs(r).argmax()); return float(abs(r[n])), k[n].replace('left', 'eyes')
    E = {(i, j): off(i, j) for i, j in ((0, 1), (0, 2), (1, 2))}
    if len(names) < 4: say.append('heights: not checked, mouth and chin are missing')
    else:
        for (i, j), (e, n) in E.items(): say.append(f'heights, {VIEW[i]} against {VIEW[j]}: off by {e:.0%} of eye to chin' + (f', most at the {n}' if n and e > HEIGHT else ''))
    if max(e for e, _ in E.values()) > HEIGHT: bad.add(min(range(3), key=lambda k: next(e for p, (e, _) in E.items() if k not in p)) if sum(e > HEIGHT for e, _ in E.values()) > 1 else max(max(E, key=lambda p: E[p][0])))      # the two that agree are right; else the later one was drawn after the earlier
    size = lambda j: np.polyfit([H[j][n] for n in names if n in H[0] and n in H[j]], [H[0][n] for n in names if n in H[0] and n in H[j]], 1)[0]; s = {1: size(1) if len(H[1]) > 2 else 1., 2: size(2)}
    d = M['left'][0][0] - M['right'][0][0]; W = d / .95; c = (M['left'][2][0] - M['right'][2][0]) * s[2] / d; yaw = np.degrees(np.arccos(np.clip(c, -1, 1))); say.append(f'three quarters: turned {yaw:.0f} degrees'); x0 = (M['left'][0][0] + M['right'][0][0]) / 2
    if not 27 < yaw < 58: say.append('  asked for 40: such a picture says little about depth'); return say, sorted(bad | {2})
    if abs(M['nose'][0][0] - x0) > .08 * W: say.append('  the nose is not between the eyes in front: that head is turned'); bad.add(0)
    sn = np.sin(np.radians(yaw)); mid = (M['left'][2][0] + M['right'][2][0]) / 2; q = {'eyes': (mid - M['nose'][2][0]) * s[2] / sn / W}; side = {}
    if M['nose'][1] is not None and M['left'][1] is not None: side['eyes'] = (M['left'][1][0] - M['nose'][1][0]) * s[1] / W
    for n in ('mouth', 'chin'):
        if n in M and M[n][2] is not None and M['nose'][1] is not None and M[n][1] is not None: q[n] = (M[n][2][0] - M['nose'][2][0]) * s[2] / sn / W; side[n] = (M[n][1][0] - M['nose'][1][0]) * s[1] / W
    for n, a in q.items():
        b = side.get(n); say.append(f'{n} behind the nose tip, in half face widths: {a:.2f} at three quarters' + ('' if b is None else f', {b:.2f} from the side' + (f'  <- two heads, {abs(a - b):.2f} apart' if abs(a - b) > DEPTH else '')))
        if b is not None and abs(a - b) > DEPTH: bad.add((2 if n == 'eyes' and not EYES[0] <= a <= EYES[1] and EYES[0] <= b <= EYES[1] else 1))      # three quarters is what players see: it is right unless it cannot be
    if heads and 'chin' in M and M['left'][1] is not None:
        tall = [M['chin'][i][1] - M['left'][i][1] if M['chin'][i] is not None else None for i in range(3)]; t0 = tall[0]; mids = [x0, M['left'][1][0], mid]; h = np.arange(1.1, 3.4, .05); R = [reach(heads[i], mids[i], M['left'][i][1] if i < 2 else (M['left'][2][1] + M['right'][2][1]) / 2, t0 / (1 if i == 0 else s[i]), W / (1 if i == 0 else s[i]), h) for i in range(3)]; ro, box = round_(R[0], R[1], yaw)
        for n, lo, hi in (('brow', 1.1, 1.4), ('fringe', 1.45, 1.9), ('crown', 1.95, 2.4), ('top, hat', 2.45, 3.3)):
            k = (h >= lo) & (h <= hi) & ~np.isnan(ro + R[2])
            if k.sum() < 3: say.append(f'{n}: not seen whole in all three (an ear or the edge of a picture is in the way)'); continue
            a, b, c = (float(np.median(v[k])) for v in (R[2], ro, box)); no = a > c + .03 or a < float(np.median(R[1][k])) * np.sin(np.radians(yaw)) - .1; say.append(f'{n}, far outline at three quarters, half face widths from the middle of the eyes: {a:.2f} drawn, {b:.2f} on a round head as wide as in front and as deep as from the side' + (f', {c:.2f} the most any head has' if a > b + .2 else '') + ('  <- not this head' if no else '  <- only a head square at its corners: look whether that is meant (side locks, a brim)' if a > b + .3 else ''))
            if no: bad.add(2 if n != 'top, hat' or a > c else 1)
    return say, sorted(bad)

def main(marks):
    say, bad = check(marks); print('\n'.join(say)); print('ONE HEAD' if not bad else 'NOT ONE HEAD: draw again, over the others: ' + ', '.join(VIEW[i] for i in bad)); return 2 if bad else 0
if __name__ == '__main__': sys.exit(main(' '.join(sys.argv[1:])))
