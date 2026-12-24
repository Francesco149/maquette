"""What an arm can do, and the elbow that goes with it. handfacts.py knows the palm against the forearm; here the whole arm is read as a doctor would, whatever pose it was modelled in, from four bones as her chest sees them.
  turned   the upper arm about its own length in the shoulder: 0 the elbow folds forward and up, + outward (a server's arm laid back: 90 and more), - inward (a hand behind her back)
  rolled   the hand about the forearm, against the elbow's hinge: 0 the thumb up, + the palm turned up, - the palm turned down; forearm and wrist together give some 100 either way
  bent, side   the wrist toward the palm (+) or its back, to the thumb's side (+) or the little finger's
A wrist's place and a palm leave a whole circle of elbows, and shoulder, forearm and wrist share the turn between them: `settle` takes over the whole clip the elbow a person would, only in a clip whose own goes past the end of a joint, and only near there: hand and what it holds stay to the millimetre. A hand that rolls right over and back within a second (a film's plate read wrong, a key on top that turns against it) is steadied, as little as will do; its wrist, and all of it at the hit, stay."""
import math
import numpy as np
END = dict(turned=(-88., 110.), rolled=(-110., 110.)); WRIST = (90., 62.); OVER, WHILE = 220., 24      # measured on the library, on films and on finished clips: what looks right stays inside but for a few frames another elbow mends; a hand rolls over by 195 at most in 24 frames
dot = lambda a, b: (a * b).sum(-1)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def about(v, ax, deg): a = np.radians(deg)[..., None]; return v * np.cos(a) + np.cross(ax, v) * np.sin(a) + ax * dot(ax, v)[..., None] * (1 - np.cos(a))
def mats(q): w, x, y, z = np.moveaxis(unit(np.asarray(q, float)), -1, 0); return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*w.shape, 3, 3)

def arm_of(B, rot, sd):
    """The arm in every frame: upper arm, the elbow's hinge, forearm, knuckles' way, palm's way. rot: bone -> its own turn (w x y z) a frame, as clip.py writes them; B: the rig's bones."""
    nm, g = ('left', 1) if sd == 'L' else ('right', -1); H = lambda b: np.array(B[nm + b].head_local); W = np.eye(3); D = {}
    for b in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand'): M = np.array(B[nm + b].matrix_local)[:3, :3]; W = W @ M @ mats(rot[nm + b]) @ M.T; D[b] = W
    a, l, m = H('LowerArm') - H('UpperArm'), H('Hand') - H('LowerArm'), H('MiddleProximal') - H('Hand'); p = np.cross(m, H('IndexProximal') - H('LittleProximal')) * g; on = lambda b, v: np.einsum('nij,j->ni', D[b], v)
    return on('UpperArm', a), on('UpperArm', unit(np.cross(a, (0., -1., 0.)))), on('LowerArm', l), on('Hand', unit(m)), on('Hand', unit(p)), g

def swung(R, deg): a, h, l, m, p, g = R; u = unit(a + l); return about(a, u, deg * g), about(h, u, deg * g), about(l, u, deg * g), m, p, g      # the elbow round the line from shoulder to wrist

def facts(R):
    a, h, l, m, p, g = R; d, l = unit(a), unit(l); h = unit(h - d * dot(h, d)[..., None]); d0 = np.broadcast_to(np.array((g * .5 ** .5, 0., -.5 ** .5)), d.shape); x = np.cross(d0, d)
    n = about(np.broadcast_to(np.array((-.5 ** .5, 0., -g * .5 ** .5)), d.shape), unit(x), np.degrees(np.arctan2(np.linalg.norm(x, axis=-1), dot(d, d0))))      # where the hinge lies in an arm swung there from her side the short way
    t = np.cross(p, m) * g; x = np.cross(m, l); t2 = about(t, unit(x), np.degrees(np.arctan2(np.linalg.norm(x, axis=-1), dot(m, l)))); s = lambda v: np.degrees(np.arcsin(np.clip(v, -1, 1)))
    return dict(turned=np.degrees(np.arctan2(dot(np.cross(n, h), d), dot(n, h))) * -g, elbow=np.degrees(np.arctan2(np.linalg.norm(np.cross(d, l), axis=-1), dot(d, l))), rolled=np.degrees(np.arctan2(-g * dot(t2, h), dot(t2, np.cross(h, l)))), bent=-s(dot(l, p)), side=-s(dot(l, t)))

def of_film(Z, s, rot=None):
    """The same of a film as it was read (filmfit.py's npz), or of a clip on that rig: rot, bone -> its own turn a frame. s: 'left' or 'right'."""
    ix = {str(b): i for i, b in enumerate(Z['bones'])}; R = Z['rest'][:, :3, :3]; H = lambda b: Z['rest'][ix[s + b]][:3, 3]; g = 1 if s == 'left' else -1; D = {}
    if rot is None: C = np.swapaxes(Z['G'][:, ix['upperChest'], :3, :3] @ R[ix['upperChest']].T, 1, 2); D = {b: C @ Z['G'][:, ix[s + b], :3, :3] @ R[ix[s + b]].T for b in ('UpperArm', 'LowerArm', 'Hand')}
    else:
        W = np.eye(3)
        for b in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand'): M = R[ix[s + b]]; W = W @ M @ mats(rot[s + b]) @ M.T; D[b] = W
    a, h = H('LowerArm') - H('UpperArm'), D['Hand'] @ R[ix[s + 'Hand']]; return facts((D['UpperArm'] @ a, D['UpperArm'] @ unit(np.cross(a, (0., -1., 0.))), D['LowerArm'] @ (H('Hand') - H('LowerArm')), h[:, :, 1], -h[:, :, 2], g))

def past(F):
    """How far past its end each joint is, in every frame (deg; 0 and less: it can)."""
    return {**{k: np.maximum(F[k] - b, a - F[k]) for k, (a, b) in END.items()}, 'wrist': (np.hypot(F['bent'] / WRIST[0], F['side'] / WRIST[1]) - 1) * WRIST[1]}
def wrap(x): return np.abs((x + 180) % 360 - 180)

def roll(F):
    """The hand's whole turn about the arm, shoulder's and forearm's together, and the most it does within WHILE frames: (roll, how much, from, to)."""
    s = np.degrees(np.unwrap(np.radians(F['turned'] + F['rolled']))); d = np.array([[s[min(i + k, len(s) - 1)] - x for k in range(WHILE + 1)] for i, x in enumerate(s)]); i, k = np.unravel_index(np.abs(d).argmax(), d.shape); return s, float(d[i, k]), int(i), int(min(i + k, len(s) - 1))
def steadied(F, hits):
    """What to turn the hand by (deg a frame) so that it no longer rolls over: the roll that changes least from frame to frame, near the clip's own, which holds at a hit and at both ends."""
    s, most, *_ = roll(F); n = len(s); x = np.zeros(n)
    if abs(most) <= OVER: return x
    w = np.full(n, 1.); i = np.arange(n); D = np.diff(np.eye(n), axis=0)
    for h in hits: w += 60 * np.exp(-.5 * ((i - h) / 2.) ** 2)
    w[[0, -1]] += 400
    for k in 2. ** np.arange(9):
        x = np.linalg.solve(np.diag(w) + k * D.T @ D, w * s) - s
        if abs(roll(dict(turned=s + x, rolled=0 * s))[1]) < 175: break
    return x

def hidden(info, sd): return any(n.endswith('.' + sd) for n in info.get('sheets') or {})      # in a wide sleeve nobody sees which way the elbow folds
SAY = dict(turned=('upper arm is turned {:.0f} deg {} in its shoulder', ('inward', 'outward')), rolled=('forearm is rolled {:.0f} deg, palm {}', ('down', 'up')), wrist=('wrist is bent {:.0f} deg', ('', '')))
def faults(name, B, data, info, film=None):
    out = []; look = lambda sd, i, j: f"Look first whether the film's arm does that: ./mq.sh hand {name} {film} {sd} arm {i}-{j}. If not, it was read wrong there: key its joints (moves.joints) or take it from another reading (moves.other). If it is a key of yours: " if film else ''
    for sd in 'LR':
        nm = 'left' if sd == 'L' else 'right'
        if hidden(info, sd) or any(nm + b not in B for b in ('Hand', 'MiddleProximal', 'IndexProximal', 'LittleProximal')): continue
        F = facts(arm_of(B, {nm + b: [d['rot'][nm + b] for d in data] for b in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand')}, sd))
        _, most, i, j = roll(F)
        if abs(most) > OVER: out.append(('arm', f'{name}: her {nm} hand rolls over by {abs(most):.0f} deg between frames {i + 1} and {j + 1}, shoulder and forearm together: no stroke does. {look(sd, i, j)}Take back the keys that turn the palm there (moves.wrist, facing), or give the way there more frames', list(range(i + 1, j + 2))))
        for k, x in past(F).items():
            bad = np.flatnonzero(x > 0)
            if not len(bad): continue
            i = int(x.argmax()); at = ', '.join(f'{q[0] + 1}-{q[-1] + 1}' for q in np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)); v = np.hypot(F['bent'], F['side'])[i] if k == 'wrist' else abs(F[k][i]); s, w = SAY[k]
            out.append(('arm', f"{name}: her {nm} {s.format(v, w[int(k != 'wrist' and F[k][i] > 0)])}: no arm does that, frames {at}, worst at {i + 1}. {look(sd, bad[0], bad[-1])}{'point the knuckles more along the forearm (moves.aim)' if k == 'wrist' else 'no other elbow helps, turn that hand less (moves.wrist, facing)'}, or take back the key that turns it", [int(j) + 1 for j in bad]))
    return out

STEP, MOST = 5., 90.
def settle(C, c, rot):
    """Per side the elbow's swing and the hand's roll (deg a frame) for a clip solved so far (rot: bone -> its turns), or nothing. The cheapest path through all frames (Viterbi): no joint past its end, none turning suddenly, no elbow in her, and the clip's own elbow wherever that will do."""
    out = {}; hits = [f for k, f, _ in c.marks if k == 'hit']
    for sd, (nm, g) in C.SIDES.items():
        if any(nm + b not in C.B for b in ('MiddleProximal', 'IndexProximal', 'LittleProximal')): continue
        R = arm_of(C.B, {b: rot[b] for b in (nm + 'Shoulder', nm + 'UpperArm', nm + 'LowerArm', nm + 'Hand')}, sd); F = facts(R); n = len(F['turned']); y = steadied(F, hits); most = roll(F)[1:]; R = (*R[:3], *(about(v, unit(R[2]), -g * y) for v in R[3:5]), g); F = facts(R); own = np.maximum(past(F)['turned'], past(F)['rolled']) > 0      # a wrist bent too far is the hand's own fault: an elbow swung for it takes the shoulder's cloth along and mends half of it
        if hidden(C.RIGI, sd): own[:] = False
        if np.abs(y).max() > 1.: out[sd] = np.stack([0 * y, y], 1); print(f'NOTE {c.name}: her {nm} hand rolled over by {abs(most[0]):.0f} deg between frames {most[1] + 1} and {most[2] + 1}: it is turned by up to {np.abs(y).max():.0f} deg (frame {int(np.abs(y).argmax()) + 1}) so that it comes round steadily, its wrist and the hit as they were')
        if not own.any(): continue
        X = np.arange(-MOST, MOST + 1, STEP); q = np.full(n, 12.); [q.__setitem__(slice(max(0, int(h) - 14), int(h) + 8), 26.) for h in hits]; E, Y, U = [], [], []; near = np.stack([np.interp(X, np.linspace(-MOST, MOST, 13), pen) for pen in inside(C, c, sd, n)])
        for x in X:
            S = swung(R, np.full(n, x)); f = facts(S); E.append(sum((np.clip(v + 12, 0, 60) / (7 if k != 'wrist' else 18)) ** 2 for k, v in past(f).items()) + .06 * (x / 10) ** 2); Y.append(np.stack([f['turned'], f['rolled']], 1)); U.append(unit(S[0]))
        E = np.array(E).T + (np.maximum(0, near) / .003) ** 2; Y, U = np.array(Y).transpose(1, 0, 2), np.array(U).transpose(1, 0, 2); m = 3 if c.loop else 1; cost = E[0].copy(); back = []
        if not c.loop:
            for i in (0, n - 1): E[i] += 0 if own[i] else X ** 2             # it begins and ends as the clip before and after it does
            cost = E[0].copy()
        for t in range(1, n * m):
            i, j = (t - 1) % n, t % n; dy = wrap(Y[i][:, None] - Y[j][None]); du = np.degrees(np.arccos(np.clip(U[i] @ U[j].T, -1, 1))); V = ((X[:, None] - X[None]) / 8) ** 2 + ((np.maximum(0, dy - q[j]) / 6) ** 2).sum(-1) + (np.maximum(0, du - q[j]) / 6) ** 2 + cost[:, None]; b = V.argmin(0); back.append(b); cost = V[b, np.arange(len(X))] + E[j]
        k = int(cost.argmin()); path = [k]
        for b in back[::-1]: k = int(b[k]); path.append(k)
        x = X[path[::-1]]; w = np.exp(-.5 * (np.arange(-8, 9) / 2.2) ** 2); x = np.convolve(np.pad(x, 8, mode='edge'), w / w.sum(), 'valid')[(m // 2) * n:(m // 2 + 1) * n]
        if np.abs(x).max() > 1.: out[sd] = np.stack([x, y], 1); i = int(np.abs(x).argmax()); print(f'NOTE {c.name}: her {nm} elbow is swung by up to {abs(x[i]):.0f} deg (frame {i + 1}), the hand where it is: as keyed the arm would turn further than an arm does (frames {np.flatnonzero(own)[0] + 1}-{np.flatnonzero(own)[-1] + 1})')
    return out

def inside(C, c, sd, n):
    """How deep upper arm and forearm would be in her with the elbow swung thirteen ways, frame by frame."""
    from mathutils import Quaternion
    nm, g = C.SIDES[sd]; out = []
    for f in range(n):
        C.pose_frame(c, f, contact_lock=C.contact_locks(c, f)); S, W = C.wpos(nm + 'UpperArm'), C.wpos(nm + 'Hand'); ax = (W - S).normalized(); L = C.arm_points(sd)[1:5]; lim = max(C.press(sd, 0), *(C.hull_pen(p, pressed=True)[0] + r for p, r in L)); row = []
        for x in np.linspace(-MOST, MOST, 13): q = Quaternion(ax, math.radians(x * g)); row.append(max(C.hull_pen(S + q @ (p - S), pressed=True)[0] + r for p, r in L) - lim)
        out.append(row)
    return out
