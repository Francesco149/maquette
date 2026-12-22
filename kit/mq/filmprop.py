"""Where a held thing is in a film, and how it is turned: two flat plates of strong colours on a body of known size (prop.py) say more than any skin does. In every view and frame the patch of either colour has a middle and a spread; the plate's own, seen by that
camera, must have the same: place, tilt, and by the colour which side one sees. No point is followed from frame to frame, so nothing gets lost in a fast stroke, and a frame that is smeared or half hidden counts for less.
  observe(FILM, box, cam, prop, back) -> per frame: middle (px), spread (px^2), which plate (+1 the first, -1 the other), how sure"""
import numpy as np, cv2

def chroma(a):
    """Colour without its brightness (L*a*b*, brightness counted a third): a film shades what the start picture has flat."""
    q = cv2.cvtColor(np.asarray(a, np.float32) / 255, cv2.COLOR_BGR2LAB); q[..., 0] *= .33; return q
def plates(V0, prop, px, wh, r, u, o):
    """The two colours as the film shows them: as painted, corrected by what the first frame has where the plate must be."""
    want = [chroma(np.array([[c[::-1]]], np.uint8))[0, 0] for c in prop['rgb']]; return want

def observe(V, prop, cam):
    r, u, o, px = cam[:3], cam[3:6], cam[6:9], float(cam[9]); H, W = V[0].shape[:2]; d = np.cross(r, u); P = np.stack([r * px, -u * px]); m0 = P @ (prop['mid'] - o) + [W / 2, H / 2]; C = [chroma(np.array([[c[::-1]]], np.uint8))[0, 0] for c in prop['rgb']]; full = prop['area'] * px * px
    L0 = chroma(V[0]); see0 = float(prop['n'] @ d); k0 = 0 if see0 > 0 else 1; yy, xx = np.mgrid[:H, :W]; S0 = P @ prop['cov'] @ P.T; e = np.stack([xx - m0[0], yy - m0[1]], -1); near = np.einsum('...i,ij,...j->...', e, np.linalg.inv(S0 + np.eye(2) * 2), e) < 1.5
    if near.sum() > 30: q = np.median(L0[near], 0); C[k0] = q if np.linalg.norm(q - C[k0]) < 30 else C[k0]      # the film's own shade of it
    gap = np.linalg.norm(C[0] - C[1]); bg = np.median(L0.reshape(-1, 3), 0); out = []; prev = m0; vel = np.zeros(2)
    still = np.zeros((2, H, W), bool)
    for i in (0, 1):                                                       # what has that colour in the first frame and is not the plate (an eye, a bow) is not the plate later
        m = np.linalg.norm(L0 - C[i], axis=-1) < min(22, .4 * gap); m &= np.einsum('...i,ij,...j->...', e, np.linalg.inv(S0 + np.eye(2) * 9), e) > 7; still[i] = m
    for f in V:
        L = chroma(f); best = None; D = [np.linalg.norm(L - c, axis=-1) for c in C]
        for i in (0, 1):
            m = ((D[i] < min(30, .5 * gap)) & (D[i] < D[1 - i])).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m2 = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); n, lab, st, ce = cv2.connectedComponentsWithStats(m2)      # fingers across it cut it in two
            for j in range(1, n):
                a = int(st[j, 4])
                if a < .035 * full or a > 1.7 * full: continue
                g = lab == j; own = still[i][g].mean()
                if own > .6: continue
                y, x = np.nonzero(g & (m > 0)); q = np.stack([x, y], 1).astype(float); c = q.mean(0); K = np.cov(q.T) if len(q) > 8 else np.eye(2); ev = np.linalg.eigvalsh(K); solid = min(1., len(q) / (4 * np.pi * np.sqrt(max(np.linalg.det(K), 1e-6)))); big = np.sqrt(ev[1]) / np.sqrt(np.linalg.eigvalsh(prop['cov'])[-1] * px * px)
                jump = np.linalg.norm(c - prev - vel * .5) / px; sc = np.sqrt(a / full) * (.4 + .6 * solid) * np.exp(-jump / .35)
                if best is None or sc > best[0]: best = (sc, c, K, 1 if i == 0 else -1, float(np.clip((solid - .55) / .3, 0, 1) * np.clip((big - .45) / .4, 0, 1) * np.clip((1.35 - big) / .15, 0, 1)), float(big), a / full)
        if best is None: out.append((np.zeros(2), np.zeros((2, 2)), 0, 0., 0., 0.)); vel = vel * .5; continue
        vel = best[1] - prev if out and out[-1][2] else vel * 0; prev = best[1]; out.append(best[1:])
    return dict(c=np.array([x[0] for x in out]), K=np.array([x[1] for x in out]), side=np.array([x[2] for x in out]), sure=np.array([x[3] for x in out]), big=np.array([x[4] for x in out]), area=np.array([x[5] for x in out]), px=px)
