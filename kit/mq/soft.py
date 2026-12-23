"""Soft parts: bust, seat, thighs, belly move by themselves a little, each on one bone that swings, baked into the clip like hair.
model.py marks them (flesh.py: bust, swell(name=), mark). A bust moves by itself, the more the larger it is (amount()); RIG = dict(soft=dict(bust=1., seat=.7, thigh=.6, belly=.4)) in clips.py says otherwise, 0: no bone at all.
  rig.py    bones() makes leftBustSoft, bellySoft ... from the marks; weigh() gives them a share of what the trunk or the limb had at that place, of skin and of the cloth over it alike: the cloth goes along, so nothing comes through it.
  clip.py   Swing: a weight on a spring at each bone's tip. It lags when she starts, goes on when she stops, bounces once or twice; leaning over, it hangs. Large parts swing slowly (a bust about three times a second,
            thighs six). A clip may say otherwise: c.spring('soft', bust=.4), and 0 holds it still.
  and it gives way: an arm in its sleeve, a hand, a thing she holds that touches a breast pushes it in and aside, up to GIVE of how far it stands out (Touch); further in than that the arm solve lets no arm (clip.py, hull `soft`).
            It comes back as a heavy thing does, without a bounce of its own.
At rest a soft bone changes nothing: every weight it has it took from the bone that carries it."""
import math
import numpy as np
SUF = 'Soft'
#            carried by                         swings a second (a part .05 large), how soon it dies down, furthest swing in its own radius
KIND = dict(bust=(('chest', 'upperChest'), 3.1, .17, .46), seat=(('hips',), 4.4, .26, .20), thigh=(('UpperLeg',), 5.4, .30, .15), belly=(('spine', 'hips'), 4.6, .30, .16))
GIVES = dict(bust=('spine', 'chest', 'upperChest', 'Shoulder'), seat=('hips',), thigh=('UpperLeg',), belly=('hips', 'spine', 'chest'))      # whose weight it takes
GIVE = dict(bust=.45)                                                       # how far it can be pressed in, in how far it stands out
G = 5.9                                                                   # gravity in body heights a second squared, for somebody 1.65 m tall

def name(mark): k, _, s = mark.partition('.'); return {'L': 'left', 'R': 'right', '': ''}[s] + (k.capitalize() if s else k) + SUF
def carrier(b, parent):
    """The bone a soft bone belongs to (its parent), any other bone itself."""
    return parent[b] if b.endswith(SUF) else b

def ss(x): return np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
def reach(X, d):
    """How much each point belongs to a marked part (0..1): round the line from its root to its tip, and from the root outwards; what lies over it belongs to it like the skin."""
    p, q = np.array(d['root']), np.array(d['tip']); L = np.linalg.norm(q - p); ax = (q - p) / L; t = (X - p) @ ax / L; return ss((1 - np.linalg.norm(X - p - (t * L)[:, None] * ax, axis=1) / d['r']) * 1.35) * ss((t + .05) / .75)

def amount(d):
    """What a bust gets that nobody said anything about: nothing up to a fiftieth of her height, .85 from a sixteenth on (more is jelly)."""
    return round(.85 * float(ss((np.linalg.norm(np.array(d['tip']) - np.array(d['root'])) - .02) / .042)), 2)

def trunk(o, most=.5):
    """The skin of her trunk without neck and arms: (its faces, whether each lies clear of the edge where it was cut: near that, inside and outside are not told apart)."""
    gi = {g.index: g.name for g in o.vertex_groups}; mine = lambda b: b in ('hips', 'spine', 'chest', 'upperChest') or b.endswith(SUF) and 'Thigh' not in b; w = [sum(g.weight for g in v.groups if mine(gi[g.group])) for v in o.data.vertices]; F = [tuple(p.vertices) for p in o.data.polygons if min(w[i] for i in p.vertices) > most]; n = {}
    for f in F:
        for a, b in zip(f, f[1:] + f[:1]): k = (min(a, b), max(a, b)); n[k] = n.get(k, 0) + 1
    rim = {i for k, c in n.items() if c == 1 for i in k}; return F, np.array([not rim & set(f) for f in F], bool)

def bones(rig):
    """rig.py: a bone for every mark that is to move."""
    said = rig.conf.get('soft', {}); M = rig.info.get('soft', {}); want = dict({'bust': max([amount(d) for m, d in M.items() if m.startswith('bust')], default=0.)}, **said); rig.soft = {}
    bad = set(want) - set(KIND)
    if bad: rig.faults.append(f"soft: {sorted(bad)}? there are {', '.join(KIND)}")
    for m, d in M.items():
        k = m.split('.')[0]; amt = float(want.get(k, 0) or 0)
        if amt <= 0 or k not in KIND: continue
        sd = {'L': 'left', 'R': 'right', '': ''}[m.partition('.')[2]]; root = np.array(d['root']); far = lambda b: abs((np.array(rig.bones[b][0]) + np.array(rig.bones[b][1]))[2] / 2 - root[2])
        par = min((b if b in rig.bones else sd + b for b in KIND[k][0]), key=far); rig.add(name(m), root, d['tip'], par, (0, 0, 1)); rig.soft[name(m)] = dict(kind=k, parent=par, r=d['r'], amount=amt)
    for k in said:
        if want[k] and k in KIND and not any(v['kind'] == k for v in rig.soft.values()): rig.faults.append(f'soft: {k} is to move and model.py marks none (flesh.py mark)')

def weigh(rig):
    """rig.py: its share of the weights, by place alone, the same for skin and for whatever lies over it. A skirt's columns, a head and a hand give nothing;
    nor does a sash, or anything within its height: it holds what it is tied over."""
    from scipy.spatial import cKDTree
    held = getattr(rig, 'band', None); skin = rig.V('body'); kd = cKDTree(skin); [d.update(rests=round(float(np.clip((held['hi'] + .03 - rig.bones[b][1].z + .7 * d['r']) / .03, 0, 1)), 2)) for b, d in rig.soft.items() if held and d['kind'] == 'bust' and rig.bones[b][1].z > held['hi']]; worn = {b: [] for b in rig.soft}; on_ = []
    for n, (names, W) in sorted(rig.weights.items(), key=lambda q: rig.cls[q[0]] == 'skin'):
        if rig.cls[n] in ('head', 'hair', 'shoe', 'band') or n.startswith('hand'): continue
        X = rig.V(n); near = None
        if rig.cls[n] == 'skin' and on_: q, i = cKDTree(np.vstack(on_)).query(X, 3); k = 1 / (q + .001); near = i, k / k.sum(1)[:, None], np.clip((.016 - q[:, 0]) / .007, 0, 1)      # and skin under cloth with that cloth, last
        if rig.cls[n] == 'cloth': on_.append(X)
        if rig.cls[n] != 'skin':                                         # cloth goes with the very skin it lies over: measured where that is, or one would come through the other
            q, i = kd.query(X, 4); k = 1 / (q + .001); on = np.clip((.045 - q[:, 0]) / .02, 0, 1)[:, None]; X = X * (1 - on) + (skin[i] * k[..., None]).sum(1) / k.sum(1)[:, None] * on
        W0 = W / (W.sum(1, keepdims=True) + 1e-12); names = list(names); W = W0.copy(); used = np.zeros(len(X)); add = []
        for b, d in rig.soft.items():
            p, q = rig.bones[b][:2]; sd = 'left' if b.startswith('left') else 'right'; cols = [names.index(c) for g in GIVES[d['kind']] for c in (g, sd + g) if c in names and not (g == 'spine' and rig.soft[b].get('rests', 0) > .5)]      # (what the sash holds stays held)
            f = reach(X, dict(root=p, tip=q, r=d['r']))
            if held and d['kind'] == 'bust': f = f * ss((X[:, 2] - held['hi'] + .004) / .05)
            if b.startswith('left'): f = f * ss(X[:, 0] / .012 + .5)                      # the middle belongs to both sides, half each
            if b.startswith('right'): f = f * ss(-X[:, 0] / .012 + .5)
            if rig.cls[n] == 'cloth': worn[b].append(f)
            if near: f = f * (1 - near[2]) + (np.concatenate(worn[b])[near[0]] * near[1]).sum(1) * near[2]
            if not cols: continue
            take = W0[:, cols] * (f * (1 - used))[:, None]; used = np.minimum(1, used + f * (1 - used))
            if take.max() > .02: W[:, cols] = np.maximum(W[:, cols] - take, 0); add.append((b, take.sum(1)))
        if add: rig.weights[n] = (names + [b for b, _ in add], np.hstack([W, np.array([t for _, t in add]).T]))

def off(X, a, q):
    """From the line a-q to each point: the way, and how long it is."""
    t = np.clip((X - a) @ (q - a) / ((q - a) @ (q - a)), 0, 1); v = X - a - t[:, None] * (q - a); return v, np.linalg.norm(v, axis=1) + 1e-9

class Touch:
    """What of her presses a soft part: points spread over it, skin and the cloth it carries, against her arms as they are dressed, her hands and what she holds."""
    def __init__(s, C, info, soft):
        import bpy
        s.C = C; s.at = {}; s.caps = []; s.held = []; cls = info['classes']; sheets = info.get('sheets') or {}; O = [o for o in bpy.data.objects if o.type == 'MESH' and o.get('face_mode') != 'swap']
        for b, d in soft.items():
            if d['kind'] not in GIVE: continue
            h, t = np.array(C.B[b].head_local), np.array(C.B[b].tail_local); X, N, W = [], [], []
            for o in O:
                g = o.vertex_groups.get(b)
                if g is None or cls.get(o.name) not in ('skin', 'cloth') or max(o.dimensions) < .1: continue
                for v in o.data.vertices:
                    w = next((q.weight for q in v.groups if q.group == g.index), 0.)
                    if w > .3 and v.normal.dot(C.B[b].tail_local - C.B[b].head_local) > 0: X.append(v.co[:]); N.append(v.normal[:]); W.append(w)      # (what looks back at her is lining)
            if len(X) < 8: continue
            X, N, W = np.array(X), np.array(N), np.array(W); c = [int(W.argmax())]; q = np.linalg.norm(X - X[c[0]], axis=1)
            while len(c) < min(90, len(X)): c.append(int(q.argmax())); q = np.minimum(q, np.linalg.norm(X - X[c[-1]], axis=1))
            s.at[b] = dict(X=X[c], N=N[c], w=W[c], yields=ss((W[c] - .3) / .4), h=h, out=float(np.linalg.norm(t - h)), par=d['parent'], most=GIVE[d['kind']] * float(np.linalg.norm(t - h)) + .014)      # and the cloth on both
        if not s.at: return
        for sd, (nm, g) in C.SIDES.items():
            for b, a0, a1 in (('UpperArm', .3, 1.), ('LowerArm', 0., 1.), ('Hand', 0., 1.7)):
                r = C.cap_of(nm + b); bn = C.B[nm + b]; p, q = np.array(bn.head_local), np.array(bn.tail_local); D = []
                for o in O:
                    if cls.get(o.name) != 'sleeve' or b == 'Hand' or np.mean([v.co.x for v in o.data.vertices]) * g < 0: continue
                    if o.name in sheets: r = max(r, C.cap_of(nm + b) + .013); continue      # one wall of a wide one, and the room it falls in (sleeve.py pad, on both sides)
                    V = np.array([v.co for v in o.data.vertices]); u = (V - p) @ (q - p) / ((q - p) @ (q - p)); m = (u > a0) & (u < a1); D += list(np.linalg.norm(V[m] - p - u[m, None] * (q - p), axis=1))
                s.caps.append((nm + b, p + (q - p) * a0, p + (q - p) * a1, max(r, float(np.percentile(D, 70))) if len(D) > 6 else r))
        for d in s.at.values(): d['room'] = [float(off(d['X'], p, q)[1].min()) for _, p, q, _ in s.caps]      # what lies on her as she is made presses nothing
        for n, I in (info.get('held') or {}).items():
            V = np.array([v.co for o in O if o.name in I['parts'] for v in o.data.vertices]); s.held.append((I['bone'], V[:: max(1, len(V) // 60)]))
    def now(s, b): M = np.array(s.C.arm.matrix_world @ s.C.P[b].matrix @ s.C.B[b].matrix_local.inverted()); return M[:3, :3], M[:3, 3]
    def look(s):
        """Where all that presses is at this moment."""
        s.solid = [(R @ a + t, R @ b + t, r) for n, a, b, r in s.caps for R, t in [s.now(n)]]; s.dots = [V @ R.T + t for b, V in s.held if s.C.P[b].scale.x > .5 for R, t in [s.now(b)]]
    def push(s, b, R, h, e):
        """How far this part must be moved (e: how far it is already) so that nothing is in it. R: how it is turned now, h: where it is rooted."""
        d = s.at[b]; w = d['w'][:, None]; Rp, tp = s.now(d['par']); X0 = d['X'] @ Rp.T + tp; X0 = X0 * (1 - w) + ((d['X'] - d['h']) @ R.T + h) * w; N = d['N'] @ R.T; e = e.copy()
        for _ in range(6):
            X = X0 + w * e; best = (.0004, None)
            for (a, q, r), room in zip(s.solid, d['room']):
                v, l = off(X, a, q); i = int(l.argmin()); over = v[i] @ N[i] > .8 * l[i] and l[i] < .7 * d['out']; need = min(r, room) + (l[i] if over else -l[i]); need *= d['yields'][i]      # its middle already under the skin: back out the way it came
                if need > best[0]: best = (need, -N[i] if over else v[i] / l[i])
            for V in s.dots:
                v = V[:, None] - X[None]; l = np.linalg.norm(v, axis=2); j = l.argmin(1); k = np.arange(len(V)); dp = -np.einsum('ij,ij->i', v[k, j], N[j]) + .002; dp = np.where(l[k, j] < .6 * d['out'], dp, 0) * d['yields'][j]; i = int(dp.argmax())
                if dp[i] > best[0]: best = (dp[i], -N[j[i]])
            if best[1] is None: break
            e = e + best[1] * best[0] * .8; l = np.linalg.norm(e)
            if l > d['most']: e *= d['most'] / l
        return e

class Swing:
    """clip.py: C is that module (its bones, set_world, delta). step() once a sub-frame, after the body is posed."""
    def __init__(s, C, info, more=None):
        s.C, s.B, s.x = C, {}, {}; more = more or {}
        for b, d in (info.get('soft') or {}).items():
            amt = float(more.get(d['kind'], d['amount'])); _, hz, damp, lim = KIND[d['kind']]; bn = C.B[b]; s.B[b] = dict(amt=amt, w=2 * math.pi * hz * math.sqrt(.05 / d['r']), damp=damp, lim=lim * d['r'] * min(1.5, max(amt, .01)), par=d['parent'], rests=d.get('rests', 0.), tip=bn.tail_local.copy())
        s.touch = Touch(C, info, info.get('soft') or {}) if s.B else None; s.e = {}; s.moved = {}; s.r = {b: d['r'] for b, d in (info.get('soft') or {}).items()}
    def bulge(s, p, out):
        """How much further out (along out) a point at her surface is than it was modelled, by what has swung or been pressed there."""
        x = 0.
        for b, (o, par) in s.moved.items(): q = s.C.P[par].matrix @ s.C.B[par].matrix_local.inverted(); r = np.array([(s.C.arm.matrix_world @ q).inverted() @ p]); bn = s.C.B[b]; x += float(reach(r, dict(root=bn.head_local, tip=bn.tail_local, r=s.r[b]))[0]) * o.dot(out)
        return x
    def step(s, dt, rest=1.):
        """rest: 1 it swings, 0 it lies as modelled (a clip that ends standing ends still: the next one begins there)."""
        from mathutils import Vector
        C = s.C; down = Vector((0, 0, -1)); T_ = s.touch if s.touch and s.touch.at else None; T_ and T_.look()
        for b, d in s.B.items():
            par = C.P[d['par']]; T = C.arm.matrix_world @ (par.matrix @ C.B[d['par']].matrix_local.inverted() @ d['tip']); q = C.delta(d['par'])
            if b not in s.x: s.x[b] = [Vector(), Vector(), T.copy(), None]
            u, v, T0, V0 = s.x[b]; V = (T - T0) / dt; A = (V - V0) / dt if V0 is not None else Vector()      # u: how far the tip is from where her body carries it; it feels her body's speeding up the other way round
            v = v + (-A - u * d['w'] ** 2 - v * 2 * d['damp'] * d['w'] + (down - q @ down) * G) * dt; u = u + v * dt
            if u.length > 6 * d['lim']: u = u.normalized() * 6 * d['lim']; v = v * .5
            s.x[b] = [u, v, T, V]; o = u * d['amt'] * rest; o = o / (1 + o.length / d['lim'])      # it gives way less the further it goes: no stop one could see
            low = q @ down; o = o - low * (max(0., o.dot(low)) * .75 * d['rests'])      # a sash right under a breast carries it: up it bounces, down it does not go through
            h = C.arm.matrix_world @ (par.matrix @ C.B[d['par']].matrix_local.inverted() @ C.B[b].head_local); r = T - h; Q = r.rotation_difference(r + o) @ q; C.set_world(C.arm, b, Q); s.moved[b] = (o, d['par'])
            if T_ and b in T_.at:                                         # pressed: at once as far as it must, and back in a fifth of a second, slowing down
                e, ev = s.e.get(b, (np.zeros(3), np.zeros(3))); w = 11.; ev = ev + (-e * w * w - ev * 2 * w) * dt; was = e; e1 = e + ev * dt; e = T_.push(b, np.array(Q.to_matrix()), np.array(h), e1); e = e - np.array(low) * (max(0., float(e @ np.array(low))) * .75 * d['rests'])
                if np.linalg.norm(e - e1) > 1e-5: ev = np.zeros(3)
                s.e[b] = (e, ev); s.moved[b] = (o + Vector(e), d['par']); M = C.arm.matrix_world.to_3x3() @ par.matrix.to_3x3() @ (C.B[d['par']].matrix_local.inverted() @ C.B[b].matrix_local).to_3x3(); C.P[b].location = M.inverted() @ Vector(e); ax = np.array((Q @ (C.B[b].tail_local - C.B[b].head_local)).normalized()); k = 1 + .35 * min(1., max(0., -float(e @ ax)) / T_.at[b]['out']); C.P[b].scale = (k, 1., k)      # and it spreads
