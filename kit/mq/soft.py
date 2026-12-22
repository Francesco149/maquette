"""Soft parts: bust, seat, thighs, belly move by themselves a little, each on one bone that swings, baked into the clip like hair.
model.py marks them (flesh.py: bust, swell(name=), mark), RIG = dict(soft=dict(bust=1., seat=.7, thigh=.6, belly=.4)) in clips.py says how much, 0 (or nothing) by default: then there is no bone at all.
  rig.py    bones() makes leftBustSoft, bellySoft ... from the marks; weigh() gives them a share of what the trunk or the limb had at that place, of skin and of the cloth over it alike: the cloth goes along, so nothing comes through it.
  clip.py   Swing: a weight on a spring at each bone's tip. It lags when she starts, goes on when she stops, bounces once or twice; leaning over, it hangs. Large parts swing slowly (a bust about three times a second,
            thighs six). A clip may say otherwise: c.spring('soft', bust=.4), and 0 holds it still.
At rest a soft bone changes nothing: every weight it has it took from the bone that carries it."""
import math
import numpy as np
SUF = 'Soft'
#            carried by                         swings a second (a part .05 large), how soon it dies down, furthest swing in its own radius
KIND = dict(bust=(('chest', 'upperChest'), 3.1, .17, .46), seat=(('hips',), 4.4, .26, .20), thigh=(('UpperLeg',), 5.4, .30, .15), belly=(('spine', 'hips'), 4.6, .30, .16))
GIVES = dict(bust=('spine', 'chest', 'upperChest', 'Shoulder'), seat=('hips',), thigh=('UpperLeg',), belly=('hips', 'spine', 'chest'))      # whose weight it takes
G = 5.9                                                                   # gravity in body heights a second squared, for somebody 1.65 m tall

def name(mark): k, _, s = mark.partition('.'); return {'L': 'left', 'R': 'right', '': ''}[s] + (k.capitalize() if s else k) + SUF
def carrier(b, parent):
    """The bone a soft bone belongs to (its parent), any other bone itself."""
    return parent[b] if b.endswith(SUF) else b

def ss(x): return np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
def reach(X, d):
    """How much each point belongs to a marked part (0..1): round the line from its root to its tip, and from the root outwards; what lies over it belongs to it like the skin."""
    p, q = np.array(d['root']), np.array(d['tip']); L = np.linalg.norm(q - p); ax = (q - p) / L; t = (X - p) @ ax / L; return ss((1 - np.linalg.norm(X - p - (t * L)[:, None] * ax, axis=1) / d['r']) * 1.35) * ss((t + .05) / .75)

def bones(rig):
    """rig.py: a bone for every mark that is to move."""
    want = rig.conf.get('soft', {}); rig.soft = {}
    bad = set(want) - set(KIND)
    if bad: rig.faults.append(f"soft: {sorted(bad)}? there are {', '.join(KIND)}")
    for m, d in rig.info.get('soft', {}).items():
        k = m.split('.')[0]; amt = float(want.get(k, 0) or 0)
        if amt <= 0 or k not in KIND: continue
        sd = {'L': 'left', 'R': 'right', '': ''}[m.partition('.')[2]]; root = np.array(d['root']); far = lambda b: abs((np.array(rig.bones[b][0]) + np.array(rig.bones[b][1]))[2] / 2 - root[2])
        par = min((b if b in rig.bones else sd + b for b in KIND[k][0]), key=far); rig.add(name(m), root, d['tip'], par, (0, 0, 1)); rig.soft[name(m)] = dict(kind=k, parent=par, r=d['r'], amount=amt)
    for k in want:
        if want[k] and k in KIND and not any(v['kind'] == k for v in rig.soft.values()): rig.faults.append(f'soft: {k} is to move and model.py marks none (flesh.py mark)')

def weigh(rig):
    """rig.py: its share of the weights, by place alone, the same for skin and for whatever lies over it. A skirt's columns, a head and a hand give nothing."""
    for n, (names, W) in list(rig.weights.items()):
        if rig.cls[n] in ('head', 'hair', 'shoe') or n.startswith('hand'): continue
        X = rig.V(n); W0 = W / (W.sum(1, keepdims=True) + 1e-12); names = list(names); W = W0.copy(); used = np.zeros(len(X)); add = []
        for b, d in rig.soft.items():
            p, q = rig.bones[b][:2]; sd = 'left' if b.startswith('left') else 'right'; cols = [names.index(c) for g in GIVES[d['kind']] for c in (g, sd + g) if c in names]
            if not cols: continue
            f = reach(X, dict(root=p, tip=q, r=d['r']))
            if b.startswith('left'): f = f * ss(X[:, 0] / .012 + .5)                      # the middle belongs to both sides, half each
            if b.startswith('right'): f = f * ss(-X[:, 0] / .012 + .5)
            take = W0[:, cols] * (f * (1 - used))[:, None]; used = np.minimum(1, used + f * (1 - used))
            if take.max() > .02: W[:, cols] = np.maximum(W[:, cols] - take, 0); add.append((b, take.sum(1)))
        if add: rig.weights[n] = (names + [b for b, _ in add], np.hstack([W, np.array([t for _, t in add]).T]))

class Swing:
    """clip.py: C is that module (its bones, set_world, delta). step() once a sub-frame, after the body is posed."""
    def __init__(s, C, info, more=None):
        s.C, s.B, s.x = C, {}, {}; more = more or {}
        for b, d in (info.get('soft') or {}).items():
            amt = float(more.get(d['kind'], d['amount'])); _, hz, damp, lim = KIND[d['kind']]; bn = C.B[b]; s.B[b] = dict(amt=amt, w=2 * math.pi * hz * math.sqrt(.05 / d['r']), damp=damp, lim=lim * d['r'] * min(1.5, max(amt, .01)), par=d['parent'], tip=bn.tail_local.copy())
    def step(s, dt, rest=1.):
        """rest: 1 it swings, 0 it lies as modelled (a clip that ends standing ends still: the next one begins there)."""
        from mathutils import Vector
        C = s.C; down = Vector((0, 0, -1))
        for b, d in s.B.items():
            par = C.P[d['par']]; T = C.arm.matrix_world @ (par.matrix @ C.B[d['par']].matrix_local.inverted() @ d['tip']); q = C.delta(d['par'])
            if b not in s.x: s.x[b] = [Vector(), Vector(), T.copy(), None]
            u, v, T0, V0 = s.x[b]; V = (T - T0) / dt; A = (V - V0) / dt if V0 is not None else Vector()      # u: how far the tip is from where her body carries it; it feels her body's speeding up the other way round
            v = v + (-A - u * d['w'] ** 2 - v * 2 * d['damp'] * d['w'] + (down - q @ down) * G) * dt; u = u + v * dt
            if u.length > 6 * d['lim']: u = u.normalized() * 6 * d['lim']; v = v * .5
            s.x[b] = [u, v, T, V]; o = u * d['amt'] * rest; o = o / (1 + o.length / d['lim'])      # it gives way less the further it goes: no stop one could see
            h = C.arm.matrix_world @ (par.matrix @ C.B[d['par']].matrix_local.inverted() @ C.B[b].head_local); r = T - h; C.set_world(C.arm, b, r.rotation_difference(r + o) @ q)
