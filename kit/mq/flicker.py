"""What changes for a frame or two and back: the faults one sees at once in motion and never on a sheet of twelve frames. anim_check.py calls it for every clip (gate `flicker`).
  snap   cloth or hair that changes its pace from one frame to the next by far more than what carries it does: it takes another shape in one frame. Measured on the mesh, against the
         same points were they stiff on that bone, or on the trunk.
  tone   the same for the way its surface faces: in any light a patch flashes
  twitch a bone, or a patch of cloth or hair, that moves far more suddenly than anything round it in time does: its jolt (the change of its change of pace, thousandths of a body height in a frame of 1/30 s)
         against 1 + its mean speed over eleven frames. A hand that rests may not jump by five; an arm in a swing may. Measured on 37 clips of a professional chibi character: 99.9% of all bones and frames stay
         under 3, her idles between .6 and 2.5.
  flash  a patch of colour (cloth, lining, skin, skirt, the air behind) seen for one or two frames and neither before nor after near that place. Measured on flat pictures from four sides.
out/look_flicker_CLIP.jpg: the worst moments, flagged or not, one a row: five frames in a row, close to, the place ringed (red: a fault; grey: the steadiest clip has a worst moment too)
with its score against the limit; then the middle three laid over each other in red, green and blue: what is steady or moves evenly keeps thin, even fringes, what jumps shows a broad one."""""
import math, os
import numpy as np
from mq import deps
import bpy
from mathutils import Vector

VIEWS = {'q': (35, 8), 'f': (0, 5), 's': (90, 0), 'r': (-60, 8)}; RES = 440; WIDE = 1.15          # 383 pixels a body height
SNAP = dict(sleeve=9., hair=15., skirt=15., tail=27.); OWN = .25; TONE = 24.; TWITCH = dict(body=3., loose=3.5); NEAR = 6; SMALL = 26; GAP = .02                           # mm a frame, each frame, and on top this share of the carrier's own; degrees; pixels: how far off counts as the same place, the smallest patch that counts; body heights: further behind what is round it, it is seen through a gap

def axes(v):
    a, e = math.radians(v[0]), math.radians(v[1]); d = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]); r = np.array([math.cos(a), math.sin(a), 0.]); return r, np.cross(d, r), d

class Flicker:
    """K: anim_check's namespace (use, posed, cls, info, P, arm, shots, sc ...)."""
    def __init__(s, K):
        s.K = K; s.frame = (.5, 1.4); s.views = VIEWS if K.FLAT else {}; s.loose = [o for o in K.meshes if K.cls.get(o.name) in ('sleeve', 'hair', 'skirt') and len(o.data.vertices) > 20 and K.judged(o.name)]; sheets = K.info.get('sheets') or {}
        s.by = {o.name: ((sheets[o.name]['side'] + 'LowerArm') if o.name in sheets else ('left' if np.mean([v.co.x for v in o.data.vertices]) > 0 else 'right') + 'LowerArm' if K.cls[o.name] == 'sleeve' else 'head' if K.cls[o.name] == 'hair' else 'hips') for o in s.loose}
        s.nv = {o.name: sheets[o.name]['cloth'] if o.name in sheets else len(o.data.vertices) for o in s.loose}; s.V = {o.name: [] for o in s.loose}; s.J = {}; s.tree = {}; s.M3 = []; s.Hm = []; s.body = [b.name for b in K.arm.data.bones if not b.name.startswith(('sleeve', 'cuff', 'hair', 'skirt', 'tail_')) and not b.name.endswith(('Soft', 'Helper'))]; s.big = max(1., sum(K.C.REST['llenL']) / .305)      # long limbs: the same turn carries their ends further, and what counts as sudden grows with them (measured on a chibi, leg .305)
        s.Q = {o.name: [] for o in s.loose}; s.X = {o.name: np.array([v.co for v in o.data.vertices])[:s.nv[o.name]] for o in s.loose}; s.chain = {n: ([b for b in ('chest',) if b in K.P] + [c.replace('LowerArm', 'UpperArm'), c] if 'Arm' in c else [c]) for n, c in s.by.items()}; s.ri = {b: np.array(K.arm.data.bones[b].matrix_local.inverted()) for L in s.chain.values() for b in L}; s.N = {o.name: [] for o in s.loose}; s.C = {b: [] for b in ('hips', 'head', 'leftLowerArm', 'rightLowerArm', 'leftLowerLeg', 'rightLowerLeg')}; s.views and s.paint(sheets); s.M = {v: [] for v in s.views}

    # ---- the flat pictures: one colour a thing, cloth and lining apart, the face all one skin
    def paint(s, sheets):
        K = s.K; names = []; s.pal = [(0., 0., 0.)]; s.who = ['the air']
        for o in K.meshes:
            c = K.cls.get(o.name, 'cloth'); groups = [('its lining', lambda p, m=sheets[o.name]['cloth']: min(p.vertices) >= m), (o.name, None)] if o.name in sheets else [({'skin': 'skin', 'head': 'skin', 'hair': 'hair'}.get(c, 'skin' if o.get('mat') in ('face', 'eye', 'mouth') else o.name), None)]; ids = []
            for nm, f in groups:
                nm = f'{o.name} lining' if nm == 'its lining' else nm
                if nm not in s.who: s.who.append(nm)
                ids.append((s.who.index(nm), f))
            names.append((o, ids))
        k = math.ceil((len(s.who) + 1) ** (1 / 3)) + 1; grid = [(a / (k - 1), b / (k - 1), c / (k - 1)) for a in range(k) for b in range(k) for c in range(k)]; s.pal = np.array(grid[:len(s.who)]); s.code = {tuple(np.round(np.array(g) * (k - 1)).astype(int)): i for i, g in enumerate(grid[:len(s.who)])}; s.k = k
        for o, ids in names:
            at = o.data.color_attributes.new('mqid', 'FLOAT_COLOR', 'CORNER'); col = np.ones((len(o.data.loops), 4), np.float32); lin = lambda x: np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
            for p in o.data.polygons: i = next(i for i, f in ids if f is None or f(p)); col[p.loop_start:p.loop_start + p.loop_total, :3] = lin(s.pal[i])
            at.data.foreach_set('color', col.ravel()); o.data.color_attributes.active_color = at; o.data.color_attributes.render_color_index = list(o.data.color_attributes).index(at) if hasattr(o.data.color_attributes, 'render_color_index') else 0

    def flat(s, f):
        im = bpy.data.images.load(f); a = np.empty(RES * RES * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im); a = a.reshape(RES, RES, 4)
        g = np.round(a[..., :3] * (s.k - 1)).astype(int); lut = np.zeros((s.k,) * 3, np.uint8)
        for t, i in s.code.items(): lut[t] = i
        return np.where(a[..., 3] > .5, lut[g[..., 0], g[..., 1], g[..., 2]], 0).astype(np.uint8)

    def look(s):
        """This frame: where everything is."""
        K = s.K
        for o in s.loose: V, N, _ = K.posed(o); m = s.nv[o.name]; s.V[o.name].append(V[:m].copy()); s.N[o.name].append(np.array(N[:m], float)); Ts = [np.array(K.P[b].matrix) @ s.ri[b] for b in s.chain[o.name]]; s.Q[o.name].append(np.array([s.X[o.name] @ T[:3, :3].T + T[:3, 3] for T in Ts]))      # and where it would be, were it stiff on each bone that carries it (trunk, upper arm, forearm)
        for b in s.C: s.C[b].append(np.array(K.P[b].tail if b != 'hips' else K.P[b].head))
        for nm in s.by:
            for j in s.joints(nm): L = s.J.setdefault(j, []); L.append(np.array(getattr(K.P[j[0]], j[1]))) if len(L) < len(s.C['hips']) else None
        h = np.linalg.inv(np.array(K.P['hips'].matrix)); s.Hm.append(h); s.M3.append(np.array([[(h @ np.array([*q, 1.]))[:3] for q in (K.P[b].head, K.P[b].tail)] for b in s.body]).reshape(-1, 3))      # every bone's two ends as seen from the hips

    def snap(s):
        """And its flat pictures."""
        if not s.views: return
        K = s.K; sc = K.sc; sh = sc.display.shading; g = bpy.data.objects.get('mq_ground'); keep = (sh.light, sh.color_type, sc.display.render_aa, sc.render.film_transparent, g.hide_render if g else True, sh.show_backface_culling); sh.light, sh.color_type, sc.display.render_aa, sc.render.film_transparent = 'FLAT', 'VERTEX', 'OFF', True
        if g: g.hide_render = True
        c = s.C['hips'][len(next(iter(s.M.values())))] + (0, 0, .12)
        F = {f'{bpy.app.tempdir or "/tmp/"}mqflick_{os.getpid()}_{k}.png': (v, [c[0], c[1], c[2], WIDE]) for k, v in s.views.items()}
        K.shots.many(F, RES); [s.M[k].append(s.flat(f)) for k, f in zip(s.views, F)]
        sh.light, sh.color_type, sc.display.render_aa, sc.render.film_transparent, gh, sh.show_backface_culling = keep
        if g: g.hide_render = gh

    def gap(s, f, pts, m, box, view):
        """Does this patch lie well behind what is round it? Then something opened and let one see past: an arm swings, a gap appears and shuts. What comes through lies level with it or in front."""
        from scipy.ndimage import binary_dilation
        K = s.K; o, R, U, D, px = view
        if s.tree.get('f') != f: K.sc.frame_set(f + 1); bpy.context.view_layer.update(); s.tree = dict(f=f, t=K.scene_tree())
        big = np.pad(m, 8); ring = np.argwhere(binary_dilation(big, iterations=6) & ~binary_dilation(big, iterations=2)) - 8 + (box[0], box[2])
        def deep(P): h = [s.tree['t'].ray_cast(Vector(o + R * ((x + .5) / px - WIDE / 2) + U * ((y + .5) / px - WIDE / 2) + D * 3), Vector(-D), 6.) for y, x in P[::max(1, len(P) // 16)]]; return np.array([6. if q[0] is None else q[3] for q in h])
        return float(np.median(deep(pts)) - np.percentile(deep(ring), 30)) > GAP

    def rests(s):
        """How much of the time hands and head are nearly still (a gesture: go there, stay, come back)."""
        X = np.array(s.M3) * 1000; out = []
        if s.loop and s.n < 50: return []
        for nm, b in (('head', 'head'), ('left hand', 'leftHand'), ('right hand', 'rightHand')):
            v = np.linalg.norm(np.diff(X[:, 2 * s.body.index(b)], axis=0), axis=1)
            if v.max() > 4: out.append(f'{nm} {100 * (v < .15 * v.max()).mean():.0f}% in {int((np.diff(np.r_[0, (v > .25 * v.max()).astype(int)]) == 1).sum())} moves')
        return ['nearly still (a professional gesture: hands 60 to 70%, head 55 to 75%, one to three moves each): ' + ', '.join(out)] if out else []

    def ends(s, f, i): h = np.linalg.inv(s.Hm[f]); return h[:3, :3] @ s.M3[f][i] + h[:3, 3]

    def joints(s, nm): b = s.by[nm]; return [(b.replace('LowerArm', 'UpperArm'), 'head'), (b, 'head'), (b, 'tail')] if 'Arm' in b else []

    def strike(s, hits):
        """Is what she holds at its fastest where the clip says it hits (c.mark('hit'))? Read as lifted or shown, not struck, by every fresh eye: a stroke with its peak four frames early and less than half of it left at the hit, and one whose free hand flew faster than the racket.
        Measured on six strokes; the best read of them had its peak on the very frame, half again as fast as the other hand. -> (faults [(text, frames)], notes)"""
        P = [b for b in s.body if b.startswith('prop_')]; hands = [b for b in ('leftHand', 'rightHand') if b in s.body]; faults, notes = [], []
        if not P or len(hands) < 2 or s.loop: return faults, notes
        go = lambda i: np.array([s.ends(f, i) for f in range(s.n)]) * 1000; pace = lambda X: np.r_[0, np.linalg.norm(np.diff(X, axis=0), axis=1)]      # thousandths of a body height, from the frame before to this one
        for b in P:
            A, B = [go(2 * s.body.index(b) + e) for e in (0, 1)]; v = np.maximum(pace(A), pace(B)); H = {h: go(2 * s.body.index(h) + 1) for h in hands}
            for f in hits:
                w = range(max(1, f - 14), min(s.n, f + 11))
                if not len(w) or f + 1 >= s.n: continue
                own = min(hands, key=lambda h: min(np.linalg.norm(H[h][f] - A[f]), np.linalg.norm(H[h][f] - B[f]))); free = pace(H[next(h for h in hands if h != own)]); top = max(w, key=lambda i: v[i]); at = max(v[max(0, f - 1):f + 3]); o = max(w, key=lambda i: free[i]); far = abs(top - f)
                notes.append(f'the hit, frame {f + 1}: what she holds is fastest at {top + 1} ({v[top]:.0f} thousandths of her height a frame; {at:.0f} at the hit), her free hand at {o + 1} ({free[o]:.0f})')
                if at < .6 * v[top]: faults.append((f'what she holds is fastest at frame {top + 1} and has {100 * at / v[top]:.0f}% of that left at the hit, frame {f + 1}: it reads as lifted or laid down, not struck. {"Unwind later, or keep the arm open through the hit and fold it after" if top < f else "Start the arm sooner"}, so that the hit is its fastest frame (or the mark is not where she meets the ball)', [f + 1, top + 1]))
                if free[o] > v[top]: faults.append((f'her free hand is faster ({free[o]:.0f} at frame {o + 1}) than what she hits with ({v[top]:.0f} at {top + 1}): the eye follows the empty hand. Give the stroke a longer way or fewer frames, and the free arm less way or more frames', [o + 1, f + 1]))
        return faults, notes

    # ---- judged once the whole clip is in
    def judge(s, loop, strokes=()):
        # strokes: the frames of its hits (c.mark('hit')). An arm that crosses half her height in five frames, as smoothly as can be, scores 4.8 on `twitch`: within eight frames of a hit up to 5 is a stroke, not a twitch
        """-> (faults [(text, frames)], notes, moments [(score, frame, place, what)])"""
        s.n = n = len(s.C['hips']); s.loop = loop; i = np.arange(n); pv, nx = ((i - 1) % n, (i + 1) % n) if loop else (np.maximum(i - 1, 0), np.minimum(i + 1, n - 1)); s.hit = np.min([np.abs(i - f) for f in strokes], 0) <= 8 if len(strokes) else np.zeros(n, bool); ok = np.ones(n) if loop else ((i > 0) & (i < n - 1)) * 1.; step = np.zeros((n, 3))
        hip = np.array(s.C['hips']); C = {b: np.array(x) - hip for b, x in s.C.items()}; two = lambda X: (X[nx] - 2 * X + X[pv]) * 1000; faults, moments, pace = [], [], {}
        say = lambda fr: (f'frame {fr[0] + 1}' if len(fr) == 1 else 'frames ' + ', '.join(str(f + 1) for f in fr[:8]))
        for nm in s.V:
            N = np.array(s.N[nm]); A = two(np.array(s.V[nm]) - hip[:, None]) * ok[:, None, None]; Bs = [np.zeros_like(A)] + [two(q - hip[:, None]) * ok[:, None, None] for q in np.array(s.Q[nm]).transpose(1, 0, 2, 3)]; a = np.full(A.shape[:2], 1e9)
            hung = [np.zeros_like(A)] + [np.broadcast_to(two(np.array(s.J[j]) - hip)[:, None] * ok[:, None, None], A.shape) for j in s.joints(nm)]      # stiff on a bone, or hanging from a point of the arm between two joints: both are ways of being carried
            for B0, B in [*zip(Bs, Bs[1:]), *zip(hung, hung[1:])]: k = np.clip(np.einsum('fvi,fvi->fv', A - B0, B - B0) / np.maximum(np.einsum('fvi,fvi->fv', B - B0, B - B0), 1e-9), 0, 1); a = np.minimum(a, np.linalg.norm(A - B0 - k[..., None] * (B - B0), axis=2))
            p = np.percentile(a, 97, axis=1); own = np.percentile(np.linalg.norm(B, axis=2), 90, axis=1); own = np.maximum.reduce([own, own[pv], own[nx]]); kd = (s.K.info.get('kinds') or {}); tl_ = kd.get(nm, '').startswith('tail') or kd.get(kd.get(nm, '').partition(':')[2], '').startswith('tail'); lim = SNAP['tail' if tl_ else s.K.cls[nm]] * s.big + OWN * own; pace[nm] = (p, lim)      # what is left of its change of pace when a share between two neighbours of that chain is taken away. (A tail that bends is quick at its tip: a professional's 9 in a walk, 16 to 25 in reactions, 34 in a run. What is there for one frame `twitch` finds)
            t = np.degrees(np.arccos(np.clip(np.einsum('fvi,fvi->fv', N, (lambda q: q / np.maximum(np.linalg.norm(q, axis=2, keepdims=True), 1e-9))(N[pv] + N[nx])), -1, 1))) * ok[:, None]; tp = np.percentile(t, 92, axis=1); tl = TONE + OWN * own
            for what, x, l, arr, unit in (('snap', p, lim, a, 'mm a frame, each frame'), ('tone', tp, tl, t, 'degrees off its neighbours')):
                bad = np.flatnonzero(x > l); r = x / l
                for f in np.argsort(-r)[:2]: far = arr[f] >= np.percentile(arr[f], 97); moments.append((float(r[f]), int(f), np.array(s.V[nm])[f][far].mean(0), f'{nm} {what}'))
                if len(bad): w = int(r.argmax()); faults.append((f'{nm} {"takes another shape" if what == "snap" else "flashes: its surface turns"} for a moment ({what}), {say(bad)}, worst at {w + 1}: {x[w]:.0f} {unit}, at most {l[w]:.0f}', [int(f) + 1 for f in bad]))
        def jolt(X):
            """X: frames x points x 3, seen from the hips -> how sudden, frames x points (at the frame before the jolt's middle)."""
            if loop: X = np.concatenate([X[-6:], X, X[:6]])
            X = X * 1000; v = np.linalg.norm(np.diff(X, axis=0), axis=2); j = np.linalg.norm(np.diff(X, 3, axis=0), axis=2); m = len(j); cs = np.vstack([np.zeros((1, v.shape[1])), np.cumsum(v, 0)]); i = np.arange(m) + 1; lo, hi = np.maximum(i - 5, 0), np.minimum(i + 6, len(v)); r = j / (s.big + (cs[hi] - cs[lo]) / (hi - lo)[:, None]); r = np.vstack([np.zeros((1, r.shape[1])), r, np.zeros((2, r.shape[1]))]); return r[6:-6] if loop else r
        limb = lambda b: ('her left arm or hand' if b.startswith('left') else 'her right arm or hand') if any(q in b for q in ('Arm', 'Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little', 'Shoulder', 'Elbow', 'Forearm')) else ('her left leg' if b.startswith('left') else 'her right leg') if any(q in b for q in ('Leg', 'Foot', 'Toes', 'Knee')) else 'what she holds' if b.startswith('prop_') else 'her trunk or head'
        r = jolt(np.array(s.M3)); s.twitch = {}
        for nm in dict.fromkeys(limb(b) for b in s.body):
            ix = [2 * i + e for i, b in enumerate(s.body) if limb(b) == nm for e in (0, 1)]; q = r[:, ix]; f, k = np.unravel_index(int(q.argmax()), q.shape); bad = np.flatnonzero(q.max(1) > np.where(s.hit, 5., TWITCH['body'])); s.twitch[nm] = (float(q.max()), int(f)); moments.append((float(q.max() / TWITCH['body']), int(f), s.ends(f, ix[k]), f'{nm} ({s.body[ix[k] // 2]}) twitch'))
            if len(bad): faults.append((f'{nm} twitches ({s.body[ix[k] // 2]}), {say(bad)}, worst at {f + 1}: {q.max():.1f} where a professional clip stays under {TWITCH["body"]:.0f}', [int(x) + 1 for x in bad]))
        H = np.array(s.Hm)
        def track(name, bone, view='c', of='body'):
            """One row of the time picture (slice.py): where the part is in the close view at the clip's middle height, its speed and its jolts."""
            i = 2 * s.body.index(bone) + 1; X = np.array(s.M3)[:, i] * 1000; W = np.array([s.ends(f, i) for f in range(n)]); R, U, _ = axes(dict(c=(35, 8), d=(-35, 8), s=(90, 0), q=(35, 8))[view]); wide, up, c0 = (.66, .11, hip) if view in 'cd' else (s.frame[1], None, hip); q = W - (c0 + (0, 0, up) if up else np.stack([c0[:, 0], c0[:, 1], np.full(n, s.frame[0])], 1)); m = np.median(q, 0)
            sp = np.linalg.norm(np.diff(X, axis=0), axis=1); sp = np.append(sp, np.linalg.norm(X[0] - X[-1]) if loop else sp[-1]); jo = r[:, [i - 1, i]].max(1); s.rows.append(dict(name=name, view=view, at=[float(m @ R / wide + .5), float(.5 - m @ U / wide)], speed=sp.round(2).tolist(), jolt=jo.round(2).tolist(), worst=float(jo.max()), limit=TWITCH[of]))
        s.rows = []; [track(*q) for q in (('head', 'head', 'q'), ('left hand', 'leftMiddleProximal'), ('right hand', 'rightMiddleProximal', 'd'), ('chest', 'chest'), ('left foot', 'leftFoot', 's'), ('right foot', 'rightFoot', 's')) if q[1] in s.body]
        for nm in s.V:
            X = np.einsum('fij,fvj->fvi', H[:, :3, :3], np.array(s.V[nm])) + H[:, None, :3, 3]; p = np.percentile(jolt(X), 97, axis=1); f = int(p.argmax()); bad = np.flatnonzero(p > np.where(s.hit, 5.5, TWITCH['loose'])); s.twitch[nm] = (float(p[f]), f); moments.append((float(p[f] / TWITCH['loose']), f, np.array(s.V[nm])[f][jolt(X)[f] >= p[f]].mean(0), f'{nm} twitch'))
            if len(bad): faults.append((f'{nm} twitches, {say(bad)}, worst at {f + 1}: {p[f]:.1f} where a professional clip stays under {TWITCH["loose"]:.1f}', [int(x) + 1 for x in bad]))
        from scipy.ndimage import maximum_filter, label, binary_opening
        got = {}
        for k, v in s.views.items():
            R, U, D = axes(v); px = RES / WIDE; M = np.array(s.M[k]); go = {}
            for c in range(len(s.who)):
                nm = s.who[c]; b = s.by.get(nm.replace(' lining', ''), 'head' if nm in ('skin', 'hair') else 'hips'); bs = list(C) if nm in ('skin', 'the air') or s.K.cls.get(nm) in ('shoe', 'cloth', 'skin') else [b]; go[c] = [np.stack([C[b] @ R, C[b] @ U], 1) * px for b in bs]      # where its carrier is in the picture (which follows the hips); skin, small things and what shows between them may go with any limb
            def near(c, f, g, box):
                """Where c is in frame g, or was carried to by frame f, and a little round it."""
                y0, y1, x0, x1 = box; ds = [o[f] - o[g] for o in go[c]]; r = int(NEAR + .4 * max(np.hypot(*d) for d in ds)); m = np.zeros((y1 - y0, x1 - x0), bool); src = M[g] == c
                for dx, dy in {(0, 0), *((int(round(d[0])), int(round(d[1]))) for d in ds)}: q = np.zeros_like(src); H = RES; q[max(0, dy):H + min(0, dy), max(0, dx):H + min(0, dx)] = src[max(0, -dy):H + min(0, -dy), max(0, -dx):H + min(0, -dx)]; m |= maximum_filter(q[max(0, y0 - r):y1 + r, max(0, x0 - r):x1 + r], 2 * r + 1)[min(y0, r):, min(x0, r):][:y1 - y0, :x1 - x0]
                return m
            for f in range(n):
                for lo, hi in ((1, 1), (1, 2), (2, 1)):
                    g0, g1 = f - lo, f + hi
                    if not loop and (g0 < 0 or g1 >= n): continue
                    g0 %= n; g1 %= n; new = (M[f] != M[g0]) & (M[f] != M[g1])
                    if new.sum() < SMALL: continue
                    for c in np.unique(M[f][new]):
                        if not s.K.judged(s.who[c].replace(' lining', '')): continue
                        m = new & (M[f] == c)
                        if m.sum() < SMALL: continue
                        ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; m[y0:y1, x0:x1] = binary_opening(np.pad(m[y0:y1, x0:x1], 3), np.ones((5, 5) if c == 0 else (3, 3), bool))[3:-3, 3:-3]      # a slit of air or a thread's width is no patch. (Only where there is any: over the whole picture this took half of all the checks' time)
                        if m.sum() < SMALL: continue
                        ys, xs = np.nonzero(m); box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1); q = m[box[0]:box[1], box[2]:box[3]].copy(); q &= ~near(c, f, g0, box)
                        if q.sum() >= SMALL: q &= ~near(c, f, g1, box)
                        if q.sum() < SMALL: continue
                        L, z = label(q); z_ = np.bincount(L.ravel())[1:]; j = int(z_.argmax())
                        if z_[j] < SMALL: continue
                        yy, xx = np.nonzero(L == j + 1); at = hip[f] + (0, 0, .12) + R * ((xx.mean() + box[2]) / px - WIDE / 2) + U * ((yy.mean() + box[0]) / px - WIDE / 2); key = (s.who[c], f)
                        if z_[j] < 5 * SMALL and s.gap(f, np.stack([yy + box[0], xx + box[2]], 1), L == j + 1, box, (hip[f] + (0, 0, .12), R, U, D, px)): continue
                        if z_[j] > got.get(key, (0,))[0]: got[key] = (int(z_[j]), k, at)
        got = {k_: v_ for k_, v_ in got.items() if s.K.cls.get(k_[0]) != 'held' and not (s.hit[k_[1]] and (k_[0] == 'hair' or s.K.cls.get(k_[0]) in ('band', 'cloth', 'head', 'skirt')))}      # a racket shows its face for two frames, and what an arm sweeps over is seen for two: that is a stroke
        for nm in {k_[0] for k_ in got}:
            fr = sorted(f for a, f in got if a == nm); w = max(fr, key=lambda f: got[(nm, f)][0]); z, k, at = got[(nm, w)]; faults.append((f'{nm} flashes up for a frame or two where it is not before and after, {say(fr)}, worst at {w + 1}: {z / (RES / WIDE) ** 2 * 1e6:.0f} mm2 seen from {VIEWS[k][0]} deg', [f + 1 for f in fr]))
            for f in sorted(fr, key=lambda f: -got[(nm, f)][0])[:3]: moments.append((1 + got[(nm, f)][0] / 400, f, got[(nm, f)][2], f'{nm} flash', got[(nm, f)][1]))
        worst = {nm: float((p / l).max()) for nm, (p, l) in pace.items()}; tw = sorted(s.twitch.items(), key=lambda x: -x[1][0]); notes = s.rests() + ['most sudden (a professional idle .6 to 2.5, any clip under 3): ' + ', '.join(f'{nm} {v:.1f} at {f + 1}' for nm, (v, f) in tw[:5]), 'steadiness (worst change of pace against its limit, 1 is a fault): ' + ', '.join(f'{nm} {r:.2f} at {int((pace[nm][0] / pace[nm][1]).argmax()) + 1}' for nm, r in sorted(worst.items(), key=lambda x: -x[1])[:4])]; return faults, notes, moments

    def tracks(s, name):
        import json; json.dump(dict(frames=s.n, rows=s.rows), open(f'{s.K.OUT}/anim/{name}.tracks.json', 'w'))

    def sheet(s, name, moments, rows=6, r=.2):
        """The worst moments as rows of five frames in a row, close to."""
        K = s.K; pick = []
        for m in sorted(moments, key=lambda m: -m[0]):
            if all(min(abs(m[1] - q[1]), s.n - abs(m[1] - q[1]) if s.loop else 99) > 3 or np.linalg.norm(m[2] - q[2]) > .28 for q in pick): pick.append(m)
            if len(pick) == rows: break
        files = []
        for q, m in enumerate(pick):
            f, at = m[1], m[2]; out = at - s.C['hips'][f]; az = math.degrees(math.atan2(out[0], -out[1])); v = VIEWS[m[4]] if len(m) > 4 else min(VIEWS.values(), key=lambda v: abs((v[0] - az + 180) % 360 - 180) if abs(v[0]) < 80 else abs((v[0] - az + 180) % 360 - 180) + 15)
            b = next((s.by[n_] for n_ in s.by if m[3].startswith(n_)), 'hips'); row = []
            for d in range(-2, 3):
                g = (f + d) % s.n if s.loop else f + d
                if not 0 <= g < s.n: continue
                K.sc.frame_set(g + 1); bpy.context.view_layer.update(); c = at + (s.C[b][g] - s.C[b][f]); p = f'{K.OUT}/anim/fl_{name}_{q}_{d + 2}.png'; K.render(p, list(v), 440, Vector(c), 2 * r)
                if d == 0: s.ring(p, (1, .1, .1) if m[0] >= 1 else (.75, .8, .85))
                row.append(f'{g + 1}{"  " + m[3] + (f" {m[0]:.1f}x its limit" if len(m) < 5 else "") if d == 0 else ""}={p}')
            row += ['=' + row[-1].split('=', 1)[1]] * (5 - len(row)); files += row + [f'the middle three as red, green, blue={s.over(name, q)}']
        if files: K.shots.sheet(f'{K.OUT}/look_flicker_{name}.jpg', files, 6, '330x330', '#454f5c'); [os.remove(p) for p in {x.split('=', 1)[1] for x in files}]
    def over(s, name, q):
        """The frame before, this one and the one after in one picture, a colour each (the picture follows the limb: only what moves on its own has fringes)."""
        P = [f'{s.K.OUT}/anim/fl_{name}_{q}_{i}.png' for i in (1, 2, 3)]; P = [p if os.path.exists(p) else P[1] for p in P]; A = []
        for p in P: im = bpy.data.images.load(p); W, H = im.size; A.append(np.array(im.pixels[:]).reshape(H, W, 4)[..., :3] @ (.3, .59, .11)); bpy.data.images.remove(im)
        o = np.ones((H, W, 4)); o[..., :3] = np.stack(A, 2); im = bpy.data.images.new('over', W, H); im.pixels[:] = o.ravel(); p = f'{s.K.OUT}/anim/fl_{name}_{q}_o.png'; im.filepath_raw = p; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im); return p

    @staticmethod
    def ring(p, col):
        im = bpy.data.images.load(p); W, H = im.size; a = np.array(im.pixels[:]).reshape(H, W, 4); y, x = np.mgrid[:H, :W]; d = np.hypot(x - W / 2, y - H / 2); a[np.abs(d - W * .27) < 1.6, :3] = col; im.pixels[:] = a.ravel(); im.filepath_raw = p; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)
