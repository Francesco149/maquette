# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "scipy"]
# ///
"""The gates: out/check/* against ref/*. Writes out/report.json, out/report.md and the pictures to look at
(out/look_*.jpg). Exit 0 only when every gate passes. Thresholds: gates.json (calibrated on professional models)."""
import json, sys, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
import unseen
HERE = os.path.dirname(os.path.abspath(__file__)); FR = 1.25; BG = (136, 153, 170); ROUND = ((-40, 0), (70, 0), (30, -28), (-30, -28))

def rgba(p, res=None):
    im = Image.open(p).convert('RGBA')
    if res and im.size[0] != res:                                      # resize premultiplied: no dark fringes
        a = np.asarray(im, float); a[..., :3] *= a[..., 3:] / 255; im = Image.fromarray(a.astype('uint8'), 'RGBA').resize((res, res), Image.LANCZOS); a = np.asarray(im, float); a[..., :3] = np.clip(a[..., :3] / np.maximum(a[..., 3:], 1) * 255, 0, 255); return a
    return np.asarray(im, float)
def lab(rgb):
    c = rgb[..., :3] / 255; c = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92); M = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]); x = c @ M.T / [.9505, 1, 1.089]
    f = np.where(x > .008856, np.cbrt(x), 7.787 * x + 16 / 116); return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
def edge(m): return m & ~nd.binary_erosion(m)

def silhouette(R, M, px):
    r, m = R[..., 3] > 127, M[..., 3] > 127; iou = (r & m).sum() / max((r | m).sum(), 1); er, em = edge(r), edge(m)
    dr, dm = nd.distance_transform_edt(~er), nd.distance_transform_edt(~em); d = np.r_[dm[er], dr[em]] * px; return float(iou), float(np.percentile(d, 95)), dm * er * px, dr * em * px
def paint(R, M, px, tol=.005):
    """Share of shared pixels whose colour is right, allowing a shift of tol (a line two pixels off is not an error)."""
    s = 2; a, b = lab(R)[::s, ::s], lab(M)[::s, ::s]; k = (R[::s, ::s, 3] > 200) & (M[::s, ::s, 3] > 200); n = max(1, round(tol / px / s)); best = np.full(k.shape, 999.)
    ys, xs = np.where(k.any(1))[0], np.where(k.any(0))[0]
    if not len(ys): return 0., best * 0
    w = (slice(max(ys[0] - 9, 0), ys[-1] + 9), slice(max(xs[0] - 9, 0), xs[-1] + 9)); A = a[w].astype('f4'); B = b[w].astype('f4'); bw = best[w].astype('f4')
    for dy in range(-n, n + 1):
        for dx in range(-n, n + 1): d = A - np.roll(B, (dy, dx), (0, 1)); bw = np.minimum(bw, np.einsum('ijk,ijk->ij', d, d))
    best[w] = np.sqrt(bw)
    return float((best[k] < 14).mean()) if k.any() else 0., best * k
def lines(R, M, w):
    """F-score of the drawn lines and colour borders in a face close-up, matched within w pixels."""
    def e(I):
        L = lab(I); L[I[..., 3] < 128] = (60, 0, 0); g = sum(np.hypot(nd.gaussian_filter(L[..., i], 1.5, (0, 1)), nd.gaussian_filter(L[..., i], 1.5, (1, 0))) ** 2 for i in range(3)) ** .5; return g > 4
    a, b = e(R), e(M); da, db = nd.distance_transform_edt(~a), nd.distance_transform_edt(~b); p = (da[b] <= w).mean() if b.any() else 0; r = (db[a] <= w).mean() if a.any() else 0; return float(2 * p * r / (p + r + 1e-9)), a, b

def on(I): a = I[..., 3:] / 255; return I[..., :3] * a + np.array(BG) * (1 - a)
def sheet(rows, path, w=None):
    ims = [np.hstack(r) for r in rows]; m = max(i.shape[1] for i in ims); ims = [np.pad(i, ((0, 4), (0, m - i.shape[1]), (0, 0)), constant_values=40) for i in ims]; im = Image.fromarray(np.vstack(ims).clip(0, 255).astype('uint8'))
    if w and im.size[0] > w: im = im.resize((w, round(im.size[1] * w / im.size[0])), Image.LANCZOS)
    im.save(path, quality=90)
def tag(I, t): im = Image.fromarray(I.clip(0, 255).astype('uint8')); ImageDraw.Draw(im).text((8, 6), t, fill=(255, 255, 80), font_size=22); return np.asarray(im, float)

def main(ws):
    G = json.load(open(HERE + '/gates.json')); T = json.load(open(ws + '/ref/task.json')); C = ws + '/out/check/'; me = json.load(open(C + 'mesh.json')); out = []; quick = bool(os.environ.get('MQ_QUICK'))      # check --quick: a draft of the colours, so nothing about them, and only what shows her form
    G = {**G, **T.get('gates', {})}; full = T.get('kind') == 'full'; G['line_tol'] *= min(1., T['face_focus'][3] / .36)      # as fine on a face a seventh of her height as on a chibi's third
    def gate(stage, name, val, lim, ok, hint=''): out.append(dict(stage=stage, name=name, value=val if isinstance(val, (str, int)) else round(val, 4), limit=lim, ok=bool(ok), hint=hint))
    rows = []
    for v in T['views']:
        if not os.path.exists(f'{ws}/ref/{v}.png'): continue
        R, M = rgba(f'{ws}/ref/{v}.png', 1024), rgba(f'{C}tex_{v}.png'); px = FR / 1024; soft = T.get('soft_views', {}).get(v, 1.0)
        iou, p95, miss, extra = silhouette(R, M, px); pm, dE = paint(R, M, px)
        gate('shape', f'{v}: silhouette overlap', iou, f">= {1 - (1 - G['iou']) * soft:.3f}", iou >= 1 - (1 - G['iou']) * soft, where(R, M, v)); gate('shape', f'{v}: outline distance (95th pct, body heights)', p95, f"<= {G['p95'] * soft:.4f}", p95 <= G['p95'] * soft)
        if not quick: gate('paint', f'{v}: colours in the right place', pm, f">= {1 - (1 - G['paint']) * soft:.2f}", pm >= 1 - (1 - G['paint']) * soft)
        r, m = R[..., 3] > 127, M[..., 3] > 127; O = on(M) * .35 + 90; O[r & ~m] = (255, 40, 40); O[m & ~r] = (40, 90, 255); O[edge(r)] = (255, 255, 255); H = np.stack([np.clip(dE * 6, 0, 255)] * 3, -1).repeat(2, 0).repeat(2, 1)
        c = slice(90, 934); rows.append([tag(on(R)[c, c], f'{v}: reference'), tag(on(M)[c, c], 'model'), tag(O[c, c], 'red = missing, blue = too much'), tag(H[c, c], 'wrong colour')])
    sheet(rows, ws + '/out/look_views.jpg', 1900); S, stains = (None, []) if quick else unmeasured(ws, T, G, gate); rows = []; px = T['face_focus'][3] / 768; quarter = ''
    for v in ('front', 'q', 'side'):
        f = f'{ws}/ref/face_{v}.png'
        if not os.path.exists(f): continue
        R = rgba(f, 768); F, a, b, M = max(((*lines(R, M, G['line_tol'] / px), M) for M in (rgba(p) for p in (f'{C}face_{v}{k}.png' for k in ('', '_less', '_more')) if os.path.exists(p))), key=lambda t: t[0]); soft = T.get('soft_views', {}).get('face_' + v, 1.0); soft = max(soft, 2.) if v == 'side' and T.get('generated') else soft      # a drawn side view puts the eye further back than the front one allows: the skull is not bent for it
        if v == 'q' and T.get('generated'):                              # one more drawing, cut off at the neck, with its own idea of hair and ears: measured where it draws at all, and never a gate (a maker frayed good hair to reach it)
            k = nd.binary_dilation(R[..., 3] > 127, iterations=max(1, round(2 * G['line_tol'] / px))); w = G['line_tol'] / px; P, Q = ((nd.distance_transform_edt(~x)[y] <= w).mean() if x.any() and y.any() else 0. for x, y in ((a, b & k), (b, a))); F = 2 * P * Q / (P + Q + 1e-9)
            quarter = f'three-quarter drawing: {F:.0%} of the lines agree (look_face.jpg, second row). Do eyes, brows, mouth and the far cheek sit as drawn? Hair and ears are another drawing there: never bend them for this number'
        elif not quick: gate('face', f'face {v}: lines and borders match', F, f">= {1 - (1 - G['lines']) * soft:.2f}", F >= 1 - (1 - G['lines']) * soft)
        O = np.zeros((768, 768, 3)) + 25; O[a] = (255, 80, 80); O[b] = (80, 160, 255); O[a & b] = (255, 255, 255); rows.append([tag(on(R), f'face {v}: reference'), tag(on(M), 'model'), tag(O, 'red = reference lines, blue = model')])
    raw = [(np.array(v), on(rgba(f'{C}face_round{i}.png', 576))) for i, v in enumerate(ROUND) if os.path.exists(f'{C}face_round{i}.png')]      # round about, where no drawing looks
    if raw: rows.append([tag(I, 'model, %d deg%s' % (v[0], ' from below' if v[1] else '')) for v, I in raw])
    if raw and len(stains): rows.append([tag(unseen.mark(I, S, stains, v, T['face_focus']), 'red: painted dark, no drawing says so') for v, I in raw])
    K = G['face'][T.get('kind', 'chibi')]; f = me.get('face')
    if f is None: gate('face', 'face shell found', 'no', 'FACE = Face(...)', False, 'set FACE in model.py to the Face object')
    else:
        lo, hi = K['nose_z']; gate('face', 'nose tip height (0 chin, 1 eye)', f['nose_z'], f'{lo}..{hi}', lo <= f['nose_z'] <= hi)
        for key, lab_ in (('profile', 'middle profile depth at height'), ('across', 'forehead curve at'), ('cheek', 'cheek curve at')):
            for k, (lo, hi) in K[key].items():
                v = f[key].get(k)
                if v is not None and not lo <= v <= hi: gate('face', f'{lab_} {k}', v, f'{lo}..{hi}', False, 'half face widths behind the nose tip' if key == 'profile' else 'half face widths behind the middle')
        X = f.get('form', {}); lim = G['form']; bad = lambda k: X.get(k) is not None and (X[k] < lim[k] if k in ('room', 'iris') else X[k] > lim[k])
        for k, name, hint in (('room', 'far cheek at 40 degrees: from the middle line to the outline at the mouth', 'the far side of the face falls away and the mouth runs into its edge: the cheeks lie too far back. Leave them to Face (no depth, no y() of your own), or bring them forward with cheek=. Never bend the skull to reach the eye of the side picture: plate and lash go there'),
                              ('mouth', 'beside the mouth the face turns back by', 'a muzzle or a wedge: the profile belongs to the middle only (muzzle=), the cheek beside it is one upright plane'),
                              ('bump', 'far cheek standing out below the eye at 40 degrees', 'the outline swells at the cheek and falls back into the eye: a flatter cheek below the eye, or less of a hollow at the eye (out/look_face.jpg, last row)'),
                              ('corner', 'sharpest corner of the far jaw at 40 degrees', 'a box: let the jaw line turn over a longer stretch, in the outline and in depth'),
                              ('iris', 'far iris in sight at 40 degrees, against the near one', 'the far eye is a sliver: the face turns away too fast where it sits, or the plate lies too deep'),
                              ('skin', 'skin where one looks into the far eye', "the socket's wall shows as skin between lash and eye: leave it to Expr (socket.L), or paint it in the lash's ink and the white's shade; a shallower plate")):
            if X.get(k) is not None: gate('face', name, X[k], f"{'>=' if k in ('room', 'iris') else '<='} {lim[k]}", not bad(k), hint)
        if f.get('line'):                                               # the bare head turned, with the far outline and the middle line on it
            q, far, low = (on(rgba(f'{C}bare_{v}.png')) for v in ('q', 'far', 'low')); x, y, z, w = me['bare']; c, s_ = np.cos(np.radians(40)), np.sin(np.radians(40)); im = Image.fromarray(q.clip(0, 255).astype('uint8')); d = ImageDraw.Draw(im); px = lambda X_, Z: (((X_ - x * c - y * s_) / w + .5) * 768, (.5 - (Z - z) / w) * 768)
            d.line([px(a, h) for a, _, h in f['line'] if a == a], fill=(255, 40, 40) if any(bad(k) for k in ('room', 'bump', 'corner', 'mouth')) else (0, 150, 130), width=5); d.line([px(b, h) for _, b, h in f['line']], fill=(120, 90, 200), width=2)
            rows.append([tag(np.asarray(im, float), 'bare, 40 degrees: is this still her? (red outline = fails)'), tag(far, '55 degrees'), tag(low, 'from below')])
    if rows: sheet(rows, ws + '/out/look_face.jpg', 1700)
    if me['faults']:
        for p, t, n in me['faults']: gate('mesh', f'{p}: {t}', n, '0', False)
    else: gate('mesh', 'mesh hygiene, joints, bend test', 'clean', 'clean', True)
    arm = forearm(ws, C, me.get('arm'), gate, G)
    b = json.load(open(ws + '/out/bare.json')) or {} if os.path.exists(ws + '/out/bare.json') else {}
    if full and not quick and b.get('thigh') and b.get('upper') and G.get('arm') is not False: gate('mesh', 'upper arm against the mid thigh (look_body.jpg)', b['upper'] / b['thigh'], '>= 0.36', b['upper'] >= .36 * b['thigh'], f"thin beside such legs, and a sleeve slides: about {b['thigh'] * .4:.3f} thick halfway; body(arm=None) or arm(..., thigh=) does it")
    if not quick and b.get('leg') and G.get('leg') is not False: F = b['leg_faults']; gate('mesh', 'her leg from the side: the calf high, no step under the hip (look_legs.jpg)', len(F), '0', not F, '; '.join(f'{w}. Cure: {c}' for w, c in F))
    t = me['tris']; own = (json.load(open(ws + '/out/build.json')).get('expr') or {}).get('tris', 0) if quick else json.load(open(C + 'expr.json')).get('tris') or 0 if os.path.exists(C + 'expr.json') else 0; lim = T.get('tris', G['tris_full' if full else 'tris'])      # what the kit cuts into the face itself is not on the modeller's account
    gate('mesh', f'triangles (without the {own} of the kit\'s mouth and sockets)', t - own, f"<= {lim}", t - own <= lim)
    bad = []
    for v in ('front', 'q', 'side', 'back', 'ql'):                     # pixels where the first thing seen is the back of a face
        a, b = rgba(f'{C}id_{v}.png'), rgba(f'{C}cull_{v}.png'); bad.append((np.abs(a - b).max(-1) > 6).sum() / max((a[..., 3] > 127).sum(), 1))
    gate('mesh', 'inside-out surface in sight', float(max(bad)), f"<= {G['backface']}", max(bad) <= G['backface'], 'flip() the part, or close the hole it shows')
    parts = me['parts']; big = max(p['tris'] for p in parts.values()) / max(t, 1); gate('mesh', 'separate parts', len(parts), f">= {T.get('min_parts', 12)}", len(parts) >= T.get('min_parts', 12))
    if not T.get('raw'):
        for need in T.get('parts', []): 
            if not any(n == need or n.startswith(need) for n in parts): gate('mesh', f'part "{need}"', 'missing', 'present', False)
    I = lambda n: on(rgba(C + n + '.png')); clay = lambda: sheet([[I(f'clay_{v}') for v in ('front', 'q', 'side', 'backq')], [I(f'faceclay_{v}') for v in ('front', 'q', 'side', 'low')]], ws + '/out/look_clay.jpg', 1900)
    bend = lambda: sheet([[I('bend_clay_front'), I('bend_clay_q'), I('bend_clay_side'), I('bend_tex_q')]], ws + '/out/look_bend.jpg', 1900) if os.path.exists(C + 'bend_tex_q.png') and me.get('bend') is not None else None
    if quick:
        clay(); bend(); bad = [g for g in out if not g['ok']]; L = [f'QUICK: {len(bad)} of {len(out)} gates of shape, form and mesh fail'] + [f"  FAIL [{g['stage']}] {g['name']}: {g['value']} (want {g['limit']})" + (f"  -> {g['hint']}" if g['hint'] else '') for g in bad] + (['  look [arm] ' + arm] if arm else [])
        print('\n'.join(L + ['new: look_views.jpg look_face.jpg look_clay.jpg look_bend.jpg, colours as a draft. Colours, lines, expressions and every other picture: ./mq.sh check'])); sys.exit(2 if bad else 0)
    turn = [I(f'turn_{i:02d}') for i in range(12)] + [I('turn_hi'), I('turn_lo')]
    if len(stains): turn = [unseen.mark(p, S, stains, v, (0, 0, .5, FR)) for p, v in zip(turn, [(i * 30, 0) for i in range(12)] + [(35, 35), (-35, -20)])]
    sheet([turn[:7], turn[7:]], ws + '/out/look_turn.jpg', 1900); clay(); bend()
    if full: up = [I(f'upper_{i}') for i in range(8)]; sheet([up[:4], up[4:]], ws + '/out/look_upper.jpg', 2000)      # a full-size face is 60 pixels wide in look_turn: head and trunk again, twice as near
    sheet([[I('wire_q'), I('facewire_front'), I('facewire_q')]], ws + '/out/look_wire.jpg', 1900)
    n = len(me.get('details', [])); D = [[tag(I(f'detail_{m}_{i:02d}'), me['details'][i][0] if m == 'tex' else '') for i in range(n)] for m in ('tex', 'clay')]
    if n: pad = [np.zeros_like(D[0][0])] * (-n % 7); D = [r + pad for r in D]; sheet([r[k:k + 7] for k in range(0, len(D[0]), 7) for r in D], ws + '/out/look_detail.jpg', 2400)
    sheet([[I(f'hair_{i}') for i in range(4)], [I(f'hair_{i}') for i in range(4, 8)]], ws + '/out/look_hair.jpg', 2000)
    expr(ws, C, G, gate, I)
    ok = all(g['ok'] for g in out); json.dump(dict(ok=ok, gates=out), open(ws + '/out/report.json', 'w'), indent=1)
    L = [f"{'PASS' if ok else 'FAIL'}: {sum(g['ok'] for g in out)}/{len(out)} gates"]
    for st in ('shape', 'face', 'paint', 'mesh', 'expr'):
        for g in [g for g in out if g['stage'] == st]: L.append(f"  {'ok  ' if g['ok'] else 'FAIL'} [{st}] {g['name']}: {g['value']} (want {g['limit']})" + (f"  -> {g['hint']}" if g['hint'] and not g['ok'] else ''))
    if quarter: L.append('  look [face] ' + quarter)
    if arm: L.append('  look [arm] ' + arm)
    if me.get('sunk'): L.append('  look [detail] part of the outer side lies under cloth, lift it or say why in NOTES.md: ' + ', '.join(f'{k} {v:.0%}' for k, v in me['sunk'].items()))
    open(ws + '/out/report.md', 'w').write('\n'.join(L)); print('\n'.join(L)); n = len([1 for _ in open(ws + '/out/history.tsv')]) if os.path.exists(ws + '/out/history.tsv') else 0
    open(ws + '/out/history.tsv', 'a').write(f"{n + 1}\t{sum(g['ok'] for g in out)}/{len(out)}\t" + '\t'.join(f"{g['name'].split(':')[0]}={g['value']}" for g in out if g['stage'] in ('shape', 'paint') and 'distance' not in g['name']) + '\n')
    sys.exit(0 if ok else 2)

def unmeasured(ws, T, G, gate):
    """Paint where no drawing looks (unseen.py): the cloud and the points to show in red."""
    B = json.load(open(ws + '/out/build.json')) if os.path.exists(ws + '/out/build.json') else {}; none = np.zeros(0, int)
    if not os.path.exists(ws + '/out/check/mesh.npz'): return None, none
    S, F, _ = unseen.faults(ws, T, lab, rgba, (B.get('face') or {}).get('part', 'face'), [m[:4] for m in B.get('meant', [])]); fine = min(1., T['face_focus'][3] / .36) ** 2
    for f in F: f['times'] = f['area'] / (G['stain'] * (fine if f['part'] in ('face', 'mouth_lips') else 1))
    F = sorted([f for f in F if f['times'] > 1], key=lambda f: -f['times']); say = '; '.join(f"{f['part']} at {f['at']} {f['rgb']}" for f in F[:4])
    gate('paint', 'bare skin with ink or a stain where no drawing looks', len(F), '0', not F, say + '. Red in look_face.jpg and look_turn.jpg. The outline is the renderer\'s, never painted into skin; a cast shadow is one step down from the skin\'s tone. A mark you mean: meant()')
    R = unseen.robbed(ws, S, B.get('twice')); R = [r for r in R if r[0] > G['robbed'] and unseen.bare(r[1]['part'])]; gate('paint', 'bare skin: one texel wanted in two colours by two places in sight', len(R), '0', not R, '; '.join(f"{t['part']}: {t['at'][0]} wants {t['rgb'][0]}, {t['at'][1]} {t['rgb'][1]}, the later one wins" for _, t in R[:4]) + '. Unwrap them apart (`cut`), or paint both alike')
    return S, np.concatenate([f['pts'] for f in F]) if F else none

def expr(ws, C, G, gate, I):
    """The expressions (expr.py, expr_check.py): the face can move both ways, the lids shut, no skin folds."""
    if not os.path.exists(C + 'expr.json'): return
    E = json.load(open(C + 'expr.json')); g = G.get('expr', {})
    if not E.get('keys'): gate('expr', 'expressions declared', 'no', 'EXPR = Expr(FACE, mouth=...)', False, 'model.py declares EXPR (CRAFT.md "Expressions")'); return
    for k, v in E['cover'].items():
        lim = g.get('cover', .005); gate('expr', f'eye still showing with the lids shut ({k}), share of the open eye', v, f'<= {lim}', v <= lim, 'the lid line (FACE.rim or eye=) must be the lip of the opening; lashes ride on it')
    n = max(E['folds'].values()) if E['folds'] else 0; worst = max(E['folds'], key=E['folds'].get) if E['folds'] else ''
    gate('expr', f'skin folded over in a key (worst: {worst})', n, f"<= {g.get('folds', 6)}", n <= g.get('folds', 6), 'a denser face round the eye and mouth, or a smaller jaw (Expr); a few quads under a wide mouth are not seen')
    sk = E.get('sunk', {}); n = sum(sk.values()); gate('expr', 'lash, crease and lower lines behind the skin in a key' + (f" ({', '.join(f'{k} {v}' for k, v in sk.items())})" if sk else ''), n, '0', n == 0, 'a line that sinks at rest sinks in every key: lift it off the skin')
    for k, v in E.get('clip', {}).items():
        lim = g.get('clip', .002); gate('expr', f'{k}: share hidden by what should be behind it' + (' (in a key, beyond rest)' if k != 'iris' else ''), v['worst'], f'<= {lim}', v['worst'] <= lim,
                                       f"worst in {v['where']}: see look_expr_clip.jpg (red); lift the line off the skin, or the iris off the plate")
    T = lambda f, t: tag(I(f), t)
    rows = [[T(f'expr_m_{k}_front', k) for k in E['morph'][i:i + 7]] for i in range(0, len(E['morph']), 7)]
    rows += [[T(f'expr_m_{k}_q', k) for k in E['morph'][i:i + 7]] for i in range(0, len(E['morph']), 7)]
    rows += [[T(f'expr_m_blink_side_side', 'blink'), T(f'expr_m_aa_side_side', 'aa')]]
    rows += [[T(f'expr_s_{i}_front', 'swap ' + n) for i, n in enumerate(E['swap'])], [T(f'expr_s_{i}_q', 'swap ' + n) for i, n in enumerate(E['swap'])]]
    w = max(len(r) for r in rows); rows = [r + [np.zeros_like(r[0])] * (w - len(r)) for r in rows]; sheet(rows, ws + '/out/look_expr.jpg', 2400)
    cl = []                                                            # where something pokes through: red on the textured close-up
    for k, v in E.get('clip', {}).items():
        for key, view in v.get('show', []):
            g_ = v['group']; a, b, t = rgba(f'{C}expr_oc_{g_}_{key}_A_{view}.png'), rgba(f'{C}expr_oc_{g_}_{key}_B_{view}.png'), on(rgba(f'{C}expr_oc_{g_}_{key}_T_{view}.png'))
            lost = (b[..., 0] > 127) & (b[..., 3] > 127) & ~((a[..., 0] > 127) & (a[..., 3] > 127)); t = t * .7; t[lost] = (255, 30, 30); cl.append(tag(t, f'{k} {key} {view}'))
    if cl: sheet([cl[i:i + 6] + [np.zeros_like(cl[0])] * (-len(cl[i:i + 6]) % 6 if len(cl) > 6 else 0) for i in range(0, len(cl), 6)], ws + '/out/look_expr_clip.jpg', 2400)

def forearm(ws, C, a, gate, G):
    """A round wrist, a forearm that swells below the elbow and tapers (CRAFT.md "Arm and hand"); returns a remark if the front picture draws it fuller. gates: {"arm": false} in task.json for somebody whose arms are meant to be otherwise."""
    if not a or G.get('arm') is False: return ''
    A = np.array(a['at']); r = min(q[1] / q[2] for q in A if q[0] > .9); A = A[A[:, 0] < 1]; mean = A[:, 1:3].mean(1); wrist = mean[-1]; top = mean[A[:, 0] <= .55].max() / wrist; at = A[mean.argmax(), 0]
    gate('mesh', 'wrist: its thin side against its wide one', float(r), '>= 0.74', r >= .74, 'a ribbon: from the side the hand hangs on a strip. As deep as it is wide on a chibi, 0.85 at full size; arm=None in body() does it')
    ok = top >= 1.13 and at <= .55 and mean.min() >= .93 * wrist; gate('mesh', 'forearm: its fullest against the wrist', float(top), '>= 1.13, in the upper half', ok, f'a pipe or a waist (fullest at {at:.2f} of the way from the elbow): fullest a third below the elbow, then one long taper into the wrist')
    f = f'{ws}/ref/front.png'
    if not os.path.exists(f): return ''
    R, M = rgba(f, 1024)[..., 3] > 127, rgba(C + 'tex_front.png')[..., 3] > 127; px = FR / 1024; o = np.array(a['across'])[[0, 2]]; o = o / np.linalg.norm(o); q = []
    def run(I, x, z):                                                  # the drawn width through this point, across the arm
        n = []
        for s in (1, -1):
            for k in range(1, 90):
                i, j = round(512 + (x + o[0] * s * k * px) / px), round(512 - (z + o[1] * s * k * px - .5) / px)
                if not (0 <= i < 1024 and 0 <= j < 1024 and I[j, i]): break
            n.append(k)
        return (sum(n) - 1) * px if max(n) < 89 else 0.
    for u, _, _, w, x, _, z in A:
        m, r = run(M, x, z), run(R, x, z)
        if m and r and abs(m / w - 1) < .12: q.append(r / m)           # bare here: what the model shows is the arm and no sleeve
    return f'the front picture draws the bare forearm {np.median(q) - 1:.0%} wider than yours' if len(q) > 1 and np.median(q) > 1.1 else ''

def where(R, M, v):
    """Say where the silhouette is worst, in world coordinates, so the fix has an address."""
    r, m = R[..., 3] > 127, M[..., 3] > 127; px = FR / 1024; out = []
    for nm, d in (('missing', r & ~m), ('too much', m & ~r)):
        d = nd.binary_opening(d, iterations=2); l, n = nd.label(d)
        if not n: continue
        A = nd.sum(d, l, range(1, n + 1))
        for i in np.argsort(A)[::-1][:3]:
            if A[i] * px * px < 2e-4: continue
            y, x = np.where(l == i + 1); h = -1 if v == 'back' else 1; xs = sorted(((x.min() - 512) * px * h, (x.max() - 512) * px * h)); out.append(f"{nm} at {'y' if v == 'side' else 'x'} {xs[0]:.3f}..{xs[1]:.3f}, z {.5 - (y.max() - 512) * px:.3f}..{.5 - (y.min() - 512) * px:.3f}")
    return '; '.join(out)
if __name__ == '__main__': main(os.path.abspath(sys.argv[1]))
