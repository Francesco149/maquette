"""The expressions check: every shape key and every swap cell on the face, front and three-quarter; how much of the eye
still shows when the lids are shut (blend-shape face and swap face); skin that folds over itself in a key.
  blender -b --disable-autoexec -P mq/expr_check.py -- WORKSPACE   -> out/check/expr_*.png, out/check/expr.json"""
import bpy, sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import shots
WS = os.path.abspath(sys.argv[sys.argv.index('--') + 1]); OUT = WS + '/out/check'; os.makedirs(OUT, exist_ok=True)
info = json.load(open(WS + '/out/build.json')); task = json.load(open(WS + '/ref/task.json')); ex = info.get('expr')
if not ex:
    json.dump({'expr': None}, open(OUT + '/expr.json', 'w')); sys.exit(0)
shots.load(WS + '/out/model.blend'); ob = [o for o in bpy.data.objects if o.type == 'MESH']; fc = task['face_focus']
F = bpy.data.objects[info['face']['part']] if info.get('face') and info['face']['part'] in bpy.data.objects else None
UV0 = {}
for o in ob:
    if o.get('face_mode') == 'swap': a = np.zeros(len(o.data.uv_layers[0].data) * 2, np.float32); o.data.uv_layers[0].data.foreach_get('uv', a); UV0[o.name] = a

def key(name, v=1.0):
    for o in ob:
        k = o.data.shape_keys
        if k:
            for kb in k.key_blocks[1:]: kb.value = v if kb.name == name else 0
def mode(m):
    for o in ob: fm = o.get('face_mode', 'both'); o.hide_render = fm == ('swap' if m == 'morph' else 'morph')
def cell(i):
    gx, gy = ex['grid']; du, dv = (i % gx) / gx, -(i // gx) / gy
    for n, a in UV0.items(): b = a.copy(); b[0::2] += du; b[1::2] += dv; bpy.data.objects[n].data.uv_layers[0].data.foreach_set('uv', b); bpy.data.objects[n].data.update()

def shoot(tag, views, m='tex', res=420):
    shots.mode(m); shots.run(None, f'{OUT}/expr_{tag}', dict(mode=m, res=res, focus=fc, views=views))

def eye_px(tag):
    """Pixels of the eye plates and irises in sight, front and three-quarter."""
    keep = {o.name: tuple(o.color) for o in ob}
    for o in ob: o.color = (1, 1, 1, 1) if o.get('mat') == 'eye' else (0, 0, 0, 1)
    shoot('id_' + tag, {'front': [0, 0], 'q': [40, 0]}, 'id', 300); n = 0
    for v in ('front', 'q'):
        im = bpy.data.images.load(f'{OUT}/expr_id_{tag}_{v}.png'); a = np.zeros(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(-1, 4)
        n += int(((a[:, 0] > .5) & (a[:, 3] > .5)).sum()); bpy.data.images.remove(im)
    for o in ob: o.color = keep[o.name]
    return n

def folds(name):
    """Faces of the face shell that look at the viewer at rest and turn their back in the key: skin folded over. One that stands edge-on at rest (under the jaw) shows its back after a tilt of a few degrees: that is no fold."""
    if F is None or not F.data.shape_keys or name not in F.data.shape_keys.key_blocks: return 0
    def area(co):
        n = 0; out = []
        for p in F.data.polygons:
            P = co[list(p.vertices)]; x, z = P[:, 0], P[:, 2]; out.append(.5 * np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z))
        return np.array(out)
    b = F.data.shape_keys.key_blocks; r = np.zeros(len(F.data.vertices) * 3, np.float32); b['Basis'].data.foreach_get('co', r); k = r.copy(); b[name].data.foreach_get('co', k)
    a0, a1 = area(r.reshape(-1, 3)), area(k.reshape(-1, 3)); s = np.sign(np.median(a0[np.abs(a0) > 1e-8])); full = np.array([p.area for p in F.data.polygons]); big = s * a0 > np.maximum(2e-8 * min(1., info['face']['W'] / .115) ** 2, .2 * full)
    return int((big & (s * a1 < 0)).sum())

def oc(group, targets, hiders, keys, absolute=False):
    """Share of the targets' pixels that the hiders cover, per key and view, minus the share at rest: a lash that skin pokes
    through, an iris the plate cuts. Renders: A with the hiders, B without, T textured (for the red overlay)."""
    keep = {o.name: (tuple(o.color), o.hide_render) for o in ob}; res = {}; px = {}
    for k in ['rest'] + [k for k in keys if k in ex['keys']]:
        key('' if k == 'rest' else k)
        views = {'f': [0, 0], 'q': [35, 0], 'ql': [-35, 0], 's': [75, 0], 'sl': [-75, 0]}; near = {'f': 0, 'q': 1, 'ql': -1, 's': 1, 'sl': -1}   # each eye from the views that face it:
        for nr in (0, 1, -1):                                           # the far one may go behind her own cheek
            side = lambda o: np.sign(sum(c[0] for c in o.bound_box)); vs = {v: az for v, az in views.items() if near[v] == nr}
            for o in ob: o.color = (1, 1, 1, 1) if o in targets and (nr == 0 or side(o) == nr) else (0, 0, 0, 1)
            shoot(f'oc_{group}_{k}_A', vs, 'id', 600)
            for o in hiders: o.hide_render = True
            shoot(f'oc_{group}_{k}_B', vs, 'id', 600)
            for o in hiders: o.hide_render = keep[o.name][1]
        for o in ob: o.color = keep[o.name][0]
        shoot(f'oc_{group}_{k}_T', views, 'tex', 600)
        for v in views:
            A_, B_ = [np.zeros(600 * 600 * 4, np.float32) for _ in '01']
            for arr, t in ((A_, 'A'), (B_, 'B')):
                im = bpy.data.images.load(f'{OUT}/expr_oc_{group}_{k}_{t}_{v}.png'); im.pixels.foreach_get(arr); bpy.data.images.remove(im)
            a, b = A_.reshape(-1, 4), B_.reshape(-1, 4); ta, tb = (a[:, 0] > .5) & (a[:, 3] > .5), (b[:, 0] > .5) & (b[:, 3] > .5)
            L = (tb & ~ta).reshape(600, 600); n = sum(np.roll(L, d, a) for d in (1, -1) for a in (0, 1))
            res[(k, v)] = float((L & (n >= 2)).sum() / max(tb.sum(), 1))      # a one-pixel sliver where two edges meet is not clipping
    key('')
    if absolute: d = {kv: round(r, 4) for kv, r in res.items()}            # nothing may cover it, at rest either
    else: d = {kv: round(r - res[('rest', kv[1])], 4) for kv, r in res.items() if kv[0] != 'rest'}; d.update({('rest', v): 0 for v in ('f', 'q', 'ql', 's', 'sl')})
    worst = max(d, key=d.get); show = sorted(d, key=d.get, reverse=True)[:3]
    return dict(group=group, worst=d[worst], where=f'{worst[0]}, view {worst[1]}', rest={v: round(res[('rest', v)], 4) for v in ('f', 'q', 'ql', 's', 'sl')}, show=[list(x) for x in show if d[x] > .002])

rep = dict(keys=ex['keys'], tris=ex.get('tris', 0), cover={}, folds={}, morph=[], swap=[], sunk=ex.get('sunk', {}))
mode('morph'); key(''); open_px = eye_px('open'); rep['open_px'] = open_px
for k in ('blink', 'happy'):
    if k in ex['keys']: key(k); rep['cover'][k] = round(eye_px(k) / max(open_px, 1), 4)
for k in ex['keys']: rep['folds'][k] = folds(k)
lids = [o for o in ob if o.get('face_mode') == 'morph']; irises = [o for o in ob if o.name.startswith('iris')]
plates = [o for o in ob if o.get('mat') == 'eye' and o not in irises]; EK = ('blink', 'blinkLeft', 'happy', 'angry', 'sad', 'relaxed', 'surprised')
rep['clip'] = {}
if F is not None and lids: rep['clip']['lash lines'] = oc('lash', lids, [F], EK)
if irises and plates: rep['clip']['iris'] = oc('iris', irises, plates, ('lookUp', 'lookDown', 'lookLeft', 'lookRight'), absolute=True)
show = ['neutral'] + [k for k in ('blink', 'happy', 'angry', 'sad', 'deadpan', 'relaxed', 'surprised', 'aa', 'ih', 'ou', 'ee', 'oh', 'lookLeft', 'lookUp') if k in ex['keys']]
for k in show:
    key('' if k == 'neutral' else k); shoot('m_' + k, {'front': [0, 0], 'q': [40, 0]}); rep['morph'].append(k)
key('blink'); shoot('m_blink_side', {'side': [90, 0]}); key('aa'); shoot('m_aa_side', {'side': [90, 0]}); key('')
mode('swap'); key('swapOpen'); names = ex['cells']['eyecell']
for i, n in enumerate(names):
    cell(i); shoot(f's_{i}', {'front': [0, 0], 'q': [40, 0]}); rep['swap'].append(n + ('/' + ex['cells']['mouthcell'][i] if i < len(ex['cells']['mouthcell']) else ''))
cell(names.index('blink')); rep['cover']['swap blink'] = round(eye_px('swap') / max(open_px, 1), 4); cell(0); mode('morph')
json.dump(rep, open(OUT + '/expr.json', 'w'), indent=1); print('EXPR', json.dumps(rep['cover']), 'folds', sum(rep['folds'].values()))
