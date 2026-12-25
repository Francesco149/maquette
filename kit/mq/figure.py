"""Builds: one body made into many. A few controls that mean something (PARAMS) and named mixtures of them (PRESETS), kept in look.json; no mesh is made anew, so everything that fits the frame fits every build.

look.json:  "build": "curvy"      or      "build": {"preset": "chubby", "bust": 1.2, "height": 0.95}      (what is written replaces the preset's value)
Two steps: the bones are moved and widened (dress.SLIDERS: height, legs, shoulders, hips ...), then flesh is laid on the skin (weight, muscle, bust, belly, seat, thighs, cheeks): so much at this height of the trunk or this place along the limb, straight out from the bone.
Clothes take the flesh of the skin that lies under them (fit.Field), all layers alike; hair and face take the cheeks. `python3 figure.py` prints the table."""
import math
PARAMS = dict(                      # default, least, most, what it does
    height=(1., .8, 1.25, 'taller or shorter: legs most, then trunk and arms; the head hardly, so a short one has a large head for her size'),
    weight=(0., -1., 1.6, 'thin to chubby in ONE: belly, waist, hips, thighs, arms, chest, neck and cheeks together'),
    muscle=(0., 0., 1.2, 'trained: shoulders, back, arms, thighs and calves fuller, the waist firmer'),
    bust=(0., -1.2, 2., 'smaller or larger than the frame has it'),
    bust_up=(0., -1.5, 1.5, 'the tips higher or lower'),
    bust_apart=(0., -1., 1.5, 'the tips further apart or closer'),
    waist=(1., .8, 1.3, 'times: narrower or wider'), hips=(1., .85, 1.3, 'times, the legs along'), shoulders=(1., .85, 1.2, 'times, the arms along'),
    seat=(0., -.8, 1.5, 'behind'), belly=(0., -.5, 1.5, 'in front, low'), thighs=(0., -.8, 1.5, 'the upper legs alone'), cheeks=(0., -1., 1.5, 'the face below the eyes'),
    legs=(1., .8, 1.25, 'times, on top of height'), head=(1., .85, 1.2, 'times: larger is rounder and more of a mascot'), hands=(1., .8, 1.3, 'times'), feet=(1., .8, 1.3, 'times'))
PRESETS = dict(
    full=dict(
        petite=dict(height=.9, weight=-.35, bust=-1., hips=.95, shoulders=.94, thighs=-.2, seat=-.2, head=1.03), slim=dict(height=1.02, weight=-.8, bust=-.75, hips=.94, waist=.98, thighs=-.35, seat=-.2),
        model=dict(height=1.1, legs=1.05, weight=-.45, bust=-.35, hips=.98, head=.97), athletic=dict(height=1.03, weight=-.25, muscle=1., bust=-.55, seat=.3),
        curvy=dict(bust=.55, hips=1.06, waist=.94, seat=.5, thighs=.35, weight=.1), mature=dict(height=1.08, weight=.35, bust=.8, hips=1.06, seat=.4, thighs=.3, bust_up=-.2, head=.98),
        soft=dict(weight=.55, bust=.2, cheeks=.2), chubby=dict(height=.96, weight=1.25, bust=.5, belly=.35, cheeks=.3, seat=.3, thighs=.2), short_stack=dict(height=.84, weight=.4, bust=.9, hips=1.1, thighs=.7, seat=.7, waist=.98, head=1.06)),
    chibi=dict(
        petite=dict(height=.92, weight=-.3, hips=.95, shoulders=.95), slim=dict(height=1.06, weight=-.6), tall=dict(height=1.18, legs=1.06, weight=-.2, head=.97), athletic=dict(height=1.05, muscle=1., weight=-.1),
        curvy=dict(bust=1., hips=1.1, waist=.94, seat=.6, thighs=.5), mature=dict(height=1.14, weight=.25, bust=1.4, hips=1.12, waist=.97, seat=.6, thighs=.4, head=.97), soft=dict(weight=.6, bust=.3, cheeks=.2), chubby=dict(weight=1.2, bust=.6, belly=.4, cheeks=.4, height=.97), short_stack=dict(height=.86, weight=.45, bust=1.3, hips=1.14, thighs=.8, seat=.7, head=1.04)))
# how much flesh one unit of weight, muscle lays on. Trunk: height between hip joint 0 and shoulder joint 1 -> front, side, back, in halves of the waist's thickness. Limbs: place along the bone 0..1 -> in halves of the limb's own.
TRUNK = dict(weight=[(-.2, .10, .10, .12), (.0, .20, .22, .24), (.15, .34, .30, .26), (.32, .46, .38, .18), (.47, .36, .38, .16), (.62, .18, .24, .14), (.75, .08, .16, .12), (.97, .03, .06, .08), (1.1, .06, .06, .08)],
             muscle=[(-.2, .02, .04, .06), (.0, .02, .05, .12), (.15, .0, .04, .10), (.32, -.05, -.02, .04), (.47, -.05, -.03, .06), (.62, .0, .10, .10), (.75, .05, .17, .14), (.97, .04, .16, .14), (1.1, .05, .12, .12)])
LIMB = dict(weight=dict(UpperArm=[(0, .14), (.2, .30), (.5, .38), (.85, .20), (1, .14)], LowerArm=[(0, .14), (.25, .24), (.6, .14), (1, .03)], UpperLeg=[(0, .20), (.25, .30), (.5, .28), (.8, .17), (1, .10)], LowerLeg=[(0, .10), (.3, .24), (.6, .14), (1, .04)]),
            muscle=dict(UpperArm=[(0, .24), (.18, .34), (.5, .24), (.85, .06), (1, .05)], LowerArm=[(0, .06), (.22, .28), (.6, .08), (1, .0)], UpperLeg=[(0, .08), (.35, .18), (.6, .16), (.9, .04), (1, .02)], LowerLeg=[(0, .02), (.28, .28), (.6, .06), (1, .0)]),
            thighs=dict(UpperLeg=[(0, .24), (.25, .32), (.5, .24), (.8, .09), (1, .02)]))

def resolve(spec, kind):
    """What look.json says -> all values, and what is wrong with it in words."""
    spec = dict(preset=spec) if isinstance(spec, str) else dict(spec or {}); p = spec.pop('preset', None); bad = [f"no build {p} for {kind} ({', '.join(PRESETS[kind])})"] if p and p not in PRESETS[kind] else []; v = {k: d[0] for k, d in PARAMS.items()}; v.update(PRESETS[kind].get(p, {})); v.update({k: x for k, x in spec.items() if k in PARAMS})
    bad += [f'no control {k} ({", ".join(PARAMS)})' for k in spec if k not in PARAMS] + [f'{k} {v[k]}: from {d[1]} to {d[2]}' for k, d in PARAMS.items() if not d[1] <= v[k] <= d[2]]; return v, bad
def sliders(v):
    """The part of a build that the bones do (dress.SLIDERS)."""
    h, w, m = v['height'], v['weight'], v['muscle']; fat = max(w, 0)
    return dict(legs=h ** 1.2 * v['legs'], torso=h ** .9, arms=h, neck=h ** .6, head=h ** .2 * v['head'], hands=h ** .5 * v['hands'], feet=h ** .5 * v['feet'], shoulders=h ** .55 * v['shoulders'] * (1 + .05 * fat + .06 * m), chest=h ** .5 * (1 + .03 * m), waist=h ** .5 * v['waist'], hips=h ** .5 * v['hips'] * (1 + .05 * fat), arm_width=h ** .5, leg_width=h ** .5)

GAIN = dict(chibi=dict(weight=1.65, muscle=1.35, bust=1.7, lump=1.35), full=dict(weight=1.12, muscle=1.1, bust=1., lump=1.))      # a small round body has to show it more

class Flesh:
    """What is laid on the skin, once the bones stand where they shall (bones, soft: after the sliders; X, W: her skin there)."""
    def __init__(s, v, bones, soft, X, W, face, kind='full'):
        global np; import numpy as np
        from mq import fit as K, dress as D
        s.K = K; s.D = D; s.v = v; s.g = GAIN[kind]; s.b = bones; A = np.array; s.face = face; z0, z1 = bones['leftUpperLeg'][0][2], bones['leftUpperArm'][0][2]; s.z0, s.dz = z0, z1 - z0; main = A([max(w, key=lambda t: t[1])[0] if w else 'hips' for w in W]); tr = A([K.region(b) == 'trunk' for b in main])
        q = X[tr & (abs(X[:, 2] - (z0 + .47 * s.dz)) < .06 * s.dz + .008)]; s.yc = float((q[:, 1].min() + q[:, 1].max()) / 2); s.R = float((np.ptp(q[:, 0]) + np.ptp(q[:, 1])) / 4)      # the waist: half its thickness is the measure for the trunk
        s.r = {b: float(np.median(D.seg_dist(X[main == b], *bones[b]))) for b in {*main} if b in bones and (main == b).sum() > 5}
        s.bust = {}; s.dome = 'bust.L' not in soft
        for i, sd in ((1, 'L'), (-1, 'R')):
            if f'bust.{sd}' in soft: t = soft[f'bust.{sd}']; s.bust[i] = (A(t['root'], float), A(t['tip'], float), t['r'])
            else:                                                         # a frame with a small chest: where they would sit
                z = z0 + .74 * s.dz; f = X[tr & (abs(X[:, 2] - z) < .1 * s.dz) & (abs(X[:, 0]) < .6 * s.R)][:, 1].min(); s.bust[i] = (A([i * .44 * s.R, s.yc, z + .06 * s.dz]), A([i * .50 * s.R, f, z - .04 * s.dz]), .60 * s.R)
        s.hem = z0 - .2 * s.dz
    def trunk(s, X, tab, k):
        t = (X[:, 2] - s.z0) / s.dz; T = np.array(tab); u = X[:, :2] - [0, s.yc]; n = np.linalg.norm(u, axis=1)[:, None]; u = u / np.maximum(n, 1e-6); f, sd, b = (np.interp(t, T[:, 0], T[:, i]) for i in (1, 2, 3)); near = s.K.smooth(n[:, 0] / (.35 * s.R)); return np.c_[u, np.zeros(len(X))] * ((f * np.clip(-u[:, 1], 0, 1) ** 2 + sd * u[:, 0] ** 2 + b * np.clip(u[:, 1], 0, 1) ** 2) * near * k * s.R)[:, None]
    def limb(s, X, b, tab, k):
        """Straight out from the bone; an arm's flesh hangs, a thigh's grows less where the other one is."""
        p, q = s.b[b]; d = q - p; t = np.clip((X - p) @ d / (d @ d), 0, 1); o = X - p - t[:, None] * d; o /= np.linalg.norm(o, axis=1)[:, None] + 1e-9; T = np.array(tab); a = np.interp(t, T[:, 0], T[:, 1]); sd = 1 if b.startswith('left') else -1
        a = a * (1 - .3 * o[:, 2]) if 'Arm' in b else a * (1 - .55 * np.clip(-o[:, 0] * sd, 0, 1) ** 2); return o * (a * k * s.r.get(b, .03))[:, None]
    def chest(s, X):
        """The breasts larger or smaller from where they are rooted, not blown up: cloth over them keeps its distance, cloth between them goes along with both."""
        v = s.v; k = v['bust'] + .22 * v['weight']; g = (.40 * k if k > 0 else .5 * k / s.g['bust']) * s.g['bust']; D = np.zeros_like(X)
        if abs(g) + abs(v['bust_up']) + abs(v['bust_apart']) < 1e-6: return D
        if s.dome:                                                        # nothing there to make larger: two soft rounds on a flat chest
            for i, (root, tip, r) in s.bust.items():
                q = np.hypot((X[:, 0] - tip[0] - i * .18 * r * v['bust_apart']) / 1.45, (X[:, 2] - tip[2] - .3 * r * v['bust_up']) / 1.3) / r; f = np.clip(1 - q * q, 0, 1) ** 1.35 * s.K.smooth((s.yc + .15 * s.R - X[:, 1]) / (.7 * s.R)); own = s.K.smooth(X[:, 0] * i / (.35 * r) * .5 + .5); h = (.62 if k > 0 else .22) * r * k * s.g['bust'] / 1.35; D += np.stack([i * .14 * f * h, -f * h, -.10 * f * h], 1) * own[:, None]
            return D
        for i, (root, tip, r) in s.bust.items():
            ax = tip - root; L = np.linalg.norm(ax); ax = ax / L; rel = X - root; a = rel @ ax; lat = rel - a[:, None] * ax; n = np.linalg.norm(lat, axis=1); m = (1 - s.K.smooth((n - .7 * r) / (.8 * r))) * s.K.smooth((a + .1 * L) / (.55 * L)); own = s.K.smooth(X[:, 0] * i / (.3 * r) * .5 + .5); ac = np.clip(a, 0, 1.03 * L); lc = lat * (np.minimum(n, r) / np.maximum(n, 1e-9))[:, None] * .8
            lc[:, 0] *= np.where(lc[:, 0] * i < 0, s.K.smooth(abs(X[:, 0]) / (.7 * r)), 1); Q = (ac[:, None] * ax + lc) * g; f = ac / L; Q[:, 2] += f * L * (.16 * v['bust_up'] - .05 * max(g, 0) / .4); Q[:, 0] += i * f * L * .16 * v['bust_apart']; D += Q * (m * own)[:, None]
        return D
    def lump(s, X, c, rad, d):
        q = np.linalg.norm((X - c) / rad, axis=1); return s.K.smooth(1 - q)[:, None] * np.array(d, float)
    def on(s, X, W):
        """What a point of the skin (or of anything held by these bones) is moved by."""
        v = s.v; w = {}
        for i, q in enumerate(W):
            t = sum(x for _, x in q) or 1.
            for b, x in q: w.setdefault(b, np.zeros(len(X)))[i] += x / t
        w_tr = sum((x for b, x in w.items() if s.K.region(b) == 'trunk'), np.zeros(len(X))); D = np.zeros_like(X); wt = v['weight'] * (s.g['weight'] if v['weight'] > 0 else .62); mu = v['muscle'] * s.g['muscle']; lu = s.g['lump']
        for key, k in (('weight', wt), ('muscle', mu)):
            if k: D += s.trunk(X, TRUNK[key], k) * w_tr[:, None]
        for b, x in w.items():
            k = b.replace('left', '').replace('right', '')
            for key, a in (('weight', wt), ('muscle', mu), ('thighs', v['thighs'] * lu)):
                if a and k in LIMB[key] and b in s.b: D += s.limb(X, b, LIMB[key][k], a) * x[:, None]
        if 'neck' in w and wt: n = X[:, :2] - s.b['neck'][0][:2]; D[:, :2] += n / (np.linalg.norm(n, axis=1)[:, None] + 1e-9) * (w['neck'] * wt * .10 * s.r.get('neck', .026))[:, None]
        body = w_tr + sum((x for b, x in w.items() if 'UpperLeg' in b), np.zeros(len(X))); R = s.R
        if v['belly']: D += s.lump(X, np.array([0, s.yc - R, s.z0 + .28 * s.dz]), np.array([1.5, 1.5, 1.25]) * R, np.array([0, -.5, -.06]) * R * v['belly'] * lu) * body[:, None]
        if v['seat']:
            for i in (1, -1): D += s.lump(X, np.array([i * .6 * R, s.yc + 1.1 * R, s.z0 + .04 * s.dz]), np.array([1.25, 1.5, 1.25]) * R, np.array([i * .06, .42, .05]) * R * v['seat'] * lu) * body[:, None]
        return D + s.chest(X) * w_tr[:, None]
    def head(s, X):
        """The face below the eyes and all that lies on it."""
        c = s.v['cheeks'] + .55 * s.v['weight']; f = s.face
        if not c: return np.zeros_like(X)
        t = (X[:, 2] - f['chin']) / f['H']; k = np.interp(t, [-.6, -.1, .3, .65, 1.05], [0, .7, 1, .6, 0]); g = s.K.smooth((f['ny'] + 2.1 * f['W'] - X[:, 1]) / (.9 * f['W'])); m = np.minimum(abs(X[:, 0]) / f['W'], 1.); return np.stack([np.sign(X[:, 0]) * m ** 1.6 * f['W'] * .085 * c * k * g, 0 * k, -.02 * f['H'] * c * np.interp(t, [-.6, -.05, .3], [0, 1, 0]) * g], 1)
    def soft_(s, soft, W):
        """What swings, moved and grown along."""
        out = {}
        for n, t in soft.items():
            P = np.array([t['root'], t['tip']], float); Q = P + s.on(P, [W(n)] * 2); g = np.linalg.norm(Q[1] - Q[0]) / max(np.linalg.norm(P[1] - P[0]), 1e-6); out[n] = dict(root=Q[0].tolist(), tip=Q[1].tolist(), r=t['r'] * float(np.clip(g, .6, 1.8)))
        return out

if __name__ == '__main__':
    print('| control | default | from | to | |\n|---|---|---|---|---|'); [print(f'| `{k}` | {d[0]:g} | {d[1]:g} | {d[2]:g} | {d[3]} |') for k, d in PARAMS.items()]
    for k, p in PRESETS.items(): print(f'\n{k}: ' + ', '.join(f'`{n}`' for n in p))
