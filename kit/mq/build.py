"""Build: run the workspace's model.py, pack UVs, paint the textures, write out/model.blend and out/model.glb.
Called by ./mq build:  blender -b --disable-autoexec -P mq/build.py -- WORKSPACE
Texturing paints in reference coordinates: every texel knows its 3D position, so a polygon traced on the front
picture lands exactly there on the model. Layers run in order: see paint.py."""
import bpy, sys, os, json, math, time, traceback, glob, fnmatch
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from mq import geom, limbs, flesh, paint, expr, prop
WS = os.path.abspath(sys.argv[sys.argv.index('--') + 1])

def islands(p):
    """UV islands of a part as vertex sets (parts give one uv per vertex; a closed ring's last column is split)."""
    return p

def corners(p):
    """Per-face-corner UVs; on a tube the face that closes the ring gets its own far edge, so nothing smears back."""
    uv = p.uv; out = []
    span = np.ptp(uv[:, 0]) if len(uv) else 0
    for q in p.f:
        c = uv[q].copy(); own = getattr(p, 'cut', {}).get(frozenset(q)); c = np.array([own[i] for i in q]) if own else c
        if hasattr(p, 'wrap'):
            seg, per = p.wrap
            if np.ptp(c[:, 0]) > per / 2 and np.ptp(c[:, 1]) > 1e-9: c[c[:, 0] < per / 2, 0] += per      # an end cap lies on one line of the texture: it stays there
        out.append(c)
    return out

def pack(group, size):
    """Shelf packing of one box per part; a mirrored part sits on its original's box (shared texture)."""
    box = {}
    for p in group:
        if p.sym and p.sym != p.name and p.sym in geom.PARTS and not getattr(p, 'own_uv', False): continue
        cs = p.corner; a = np.vstack(cs); lo, hi = a.min(0), a.max(0); box[p.name] = (lo, (hi - lo) * p.texel + 1e-5)
    area = sum(b[1][0] * b[1][1] for b in box.values()); W = math.sqrt(area) * 1.02
    W = max(W, max(min(b[1]) for b in box.values()))
    while True:                                                        # grow the square until every box fits
        x = y = h = 0; pos = {}; ok = True; gap = W * 4 / size
        for n, (lo, wh) in sorted(box.items(), key=lambda kv: -min(kv[1][1])):
            rot = wh[1] > wh[0]; w, hh = (wh[1], wh[0]) if rot else wh     # lying flat
            if x + w + gap > W: x, y, h = 0, y + h, 0
            if w + gap > W or y + hh + gap > W: ok = False; break
            pos[n] = (x + gap / 2, y + gap / 2, rot); x += w + gap; h = max(h, hh + gap)
        if ok: break
        W *= 1.03
    for p in group:
        src = p.name if p.name in box else p.sym; lo, wh = box[src]; x, y, rot = pos[src]; t = geom.PARTS[src].texel; out = []
        for c in p.corner:
            d = (c - lo) * t; d = np.stack([d[:, 1], wh[0] - d[:, 0]], 1) if rot else d; out.append((d + [x, y]) / W)
        p.corner = out
    return size / W                                                    # pixels per world unit at texel 1

def main():
    t0 = time.time(); bpy.ops.wm.read_factory_settings(use_empty=True); geom.PARTS.clear(); geom.SCALE['face'] = 1.; os.makedirs(WS + '/out', exist_ok=True)
    env = {k: getattr(geom, k) for k in dir(geom) if not k.startswith('__')}; env.update({k: getattr(flesh, k) for k in flesh.API}); env.update({k: getattr(paint, k) for k in paint.API}); env.update({k: getattr(expr, k) for k in expr.API}); env.update({k: getattr(prop, k) for k in prop.API}); prop.HELD.clear(); env['WS'] = WS
    paint.reset(WS); expr.reset()
    def start_from(name, drop=()):
        """Begin with a finished character: run base/NAME.py (her whole source) here, then take away the parts that will be new
        (patterns: 'hair_*', 'hakama'). Body, hands, face, shoes, expressions and every helper she was made with stay to use and change."""
        exec(compile(open(f'{WS}/base/{name}.py').read(), f'base/{name}.py', 'exec'), env)
        gone = {n for n in geom.PARTS if any(fnmatch.fnmatch(n, d) for d in drop)}
        for n in gone: del geom.PARTS[n]
        nm = lambda q: getattr(q, 'name', q if isinstance(q, str) else None); paint.LAYERS[:] = [l for l in paint.LAYERS if nm(l[0]) not in gone]
        print(f'STARTED from {name}: {len(geom.PARTS)} parts kept, {len(gone)} taken away')
    env['start_from'] = start_from
    said = json.load(open(WS + '/params.json')) if os.path.exists(WS + '/params.json') else {}; PARAMS = {}
    def param(name, default, lo, hi, what='', *, alias=None):
        """A number somebody may turn later without reading the source: LENGTH = param('length', 1., .6, 1.5, 'of the whole crown'). params.json beside model.py says another; build.json lists them all."""
        PARAMS[name] = dict(default=default, lo=lo, hi=hi, what=what)
        if alias:
            if name in said and alias in said: raise ValueError(f'give {name} or its old name {alias}, not both')
            PARAMS[alias] = dict(PARAMS[name], alias_of=name)
            if alias in said: return type(default)(min(max(said[alias], lo), hi))
        return type(default)(min(max(said.get(name, default), lo), hi))
    env['param'] = param
    if os.path.exists(WS + '/frame.json'):                                # a part made for a frame (PART.md): her measures, and the egg all hair sits on
        fr = env['FRAME'] = json.load(open(WS + '/frame.json')); from mq import fit; e_ = fit.Skull(fr['face'], fr['kind']); env['EGG'] = geom.Skull(e_.c, *e_.r, p=e_.p)
        if os.path.exists(WS + '/frame.blend'): env['BODY'] = fit.body_part(WS + '/frame.blend', fr)      # what drape, shell and sleeve lie on; it is not part of what is built
    try:
        for f in [WS + '/model.py'] + sorted(glob.glob(WS + '/parts/*.py')): exec(compile(open(f).read(), os.path.relpath(f, WS), 'exec'), env)      # model.py, then parts/*.py in order, one namespace
    except Exception:
        tb = traceback.format_exc().splitlines(); print('BUILD FAILED\n' + '\n'.join(l for l in tb if 'exec(' not in l)); sys.exit(1)
    try: ex = expr.finish()                                            # the face's shape keys and swap decals (expr.py)
    except Exception:
        tb = traceback.format_exc().splitlines(); print('BUILD FAILED in Expr (the expressions)\n' + '\n'.join(tb[-6:])); sys.exit(1)
    parts = list(geom.PARTS.values()); conf = env.get('CONFIG', {}); tex = {}; CELLS = ('eyecell', 'mouthcell')
    for p in parts:
        if hasattr(p, 'grid') and hasattr(p, 'ends') and not hasattr(p, 'cut'): limbs.apart(p)
        p.corner = corners(p)
    info = {'parts': {}, 'joints': {}, 'texels': {}}
    todo = []
    for mat in sorted({p.mat for p in parts} - set(CELLS)):
        g = [p for p in parts if p.mat == mat]; size = conf.get('texture', {}).get(mat, 2048 if mat in ('body', 'cloth', 'face', 'hair') else 512 if mat == 'mouth' else 1024) // int(os.environ.get('MQ_DRAFT', 1))
        info['texels'][mat] = round(pack(g, size)); todo.append((mat, g, size))
    tex.update(paint.renders(todo)); tex.update(expr.bake(tex)); col = bpy.context.scene.collection; mats = {}
    for mat, a in tex.items():
        im = bpy.data.images.new('tex_' + mat, a.shape[1], a.shape[0], alpha=True); im.pixels.foreach_set(a[::-1].astype(np.float32).ravel()); im.filepath_raw = f'{WS}/out/tex_{mat}.png'; im.file_format = 'PNG'; im.save(); im.pack()
        m = bpy.data.materials.new(mat); nt = m.node_tree; nt.nodes.clear(); o = nt.nodes.new('ShaderNodeOutputMaterial'); e = nt.nodes.new('ShaderNodeEmission'); t = nt.nodes.new('ShaderNodeTexImage'); t.image = im
        nt.links.new(t.outputs[0], e.inputs[0])
        if a[..., 3].min() < .99:                                       # see-through cells: glTF reads alpha from a Principled BSDF
            nt.nodes.remove(e); b = nt.nodes.new('ShaderNodeBsdfPrincipled'); b.inputs['Base Color'].default_value = (0, 0, 0, 1)
            nt.links.new(t.outputs[0], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = 1; nt.links.new(t.outputs[1], b.inputs['Alpha']); nt.links.new(b.outputs[0], o.inputs[0])
        else: nt.links.new(e.outputs[0], o.inputs[0])
        m.use_backface_culling = False; mats[mat] = m
    tris = 0; pal = np.random.default_rng(3)
    for p in parts:
        me = bpy.data.meshes.new(p.name); me.from_pydata(p.v.tolist(), [], p.f); me.update(); uvl = me.uv_layers.new(name='UVMap')
        uvl.data.foreach_set('uv', np.vstack(p.corner).astype(np.float32).ravel()); me.materials.append(mats[p.mat]); me.shade_smooth()
        o = bpy.data.objects.new(p.name, me); col.objects.link(o); o.color = (*pal.random(3) * .8 + .15, 1); o['mat'] = p.mat; o['kind'] = p.kind; o['sym'] = p.sym or ''; o['shell'] = getattr(p, 'shell', 0); o['lined'] = getattr(p, 'lined', 0)
        if len(p.v) and me.validate(verbose=False): print('NOTE', p.name, 'had invalid faces, dropped')
        if getattr(p, 'keys', None) and len(me.vertices) == len(p.v):    # expressions as shape keys (VRM 1.0 names)
            o.shape_key_add(name='Basis', from_mix=False)
            for k, d in p.keys.items(): kb = o.shape_key_add(name=k, from_mix=False); kb.data.foreach_set('co', (p.v + d).astype(np.float32).ravel()); kb.value = 0
        if ex: o['face_mode'] = 'morph' if p.name in ex['morph'] else 'swap' if p.name in ex['swap'] else 'both'
        if ex and o['face_mode'] == 'swap': o.hide_render = True; o.hide_set(True)
        if getattr(p, 'held', None): o['held'] = p.held; o.hide_render = True; o.hide_set(True)      # what she holds is a thing of its own (prop.py): it comes into her hand with the rig
        n = sum(len(q) - 2 for q in p.f); tris += n; info['parts'][p.name] = dict(tris=n, mat=p.mat, kind=p.kind, sym=p.sym)
        if getattr(p, 'hinges', None): info.setdefault('hands', {})[p.name] = {f: [p.v[ids].mean(0).round(5).tolist() for ids in H] for f, H in p.hinges.items()}      # a hand of the kit's says where its knuckles are
        for j, (c, r) in p.joints.items(): info['joints'][j] = dict(part=p.name, at=[round(float(x), 4) for x in c], r=r)
    for n in ('hand.L', 'hand.R'):                                      # hand and forearm share their ring of points: one normal there, or a toon shader draws a bracelet
        a, b = bpy.data.objects.get('body'), bpy.data.objects.get(n)
        if not a or not b: continue
        N = [[v.normal.copy() for v in o.data.vertices] for o in (a, b)]; near = {tuple(round(x, 5) for x in v.co): v.index for v in a.data.vertices}; q = [(near[k], v.index) for v in b.data.vertices if (k := tuple(round(x, 5) for x in v.co)) in near]
        for i, j in q: N[0][i] = N[1][j] = (N[0][i] + N[1][j]).normalized()
        if q:
            for o, m in zip((a, b), N): o.data.normals_split_custom_set_from_vertices(m)
    os.path.exists(WS + '/out/twice.npz') and os.remove(WS + '/out/twice.npz')
    if paint.TWICE: np.savez(WS + '/out/twice.npz', **{t['part']: t.pop('lost') for t in paint.TWICE})      # what lost its colour, for unseen.py
    info['twice'] = paint.TWICE; info['meant'] = paint.MEANT
    for t in sorted(paint.TWICE, key=lambda t: -t['texels'])[:5]: print(f"NOTE {t['part']}: {t['texels']} texels are claimed by two places that want different colours, most at {t['at'][0]} {t['rgb'][0]} and {t['at'][1]} {t['rgb'][1]}")
    info['held'] = prop.HELD; info['soft'] = {k: v for p in parts for k, v in getattr(p, 'soft', {}).items()}; info['expr'] = ex; info['tris'] = tris; info['face'] = env.get('FACE') and dict(part=env['FACE'].part.name, W=env['FACE'].W, chin=env['FACE'].chin, H=env['FACE'].H, ny=env['FACE'].ny)
    info['params'] = PARAMS; json.dump(info, open(WS + '/out/build.json', 'w'), indent=1)
    bpy.ops.wm.save_as_mainfile(filepath=WS + '/out/model.blend')
    for o in bpy.data.objects:
        try: o.select_set(True)
        except RuntimeError: pass
    bpy.ops.export_scene.gltf(filepath=WS + '/out/model.glb', export_format='GLB', export_yup=True, export_extras=True, export_morph=True, export_morph_normal=False)
    print(f'BUILT {len(parts)} parts, {tris} triangles, texture pixels per height {info["texels"]}, {time.time() - t0:.1f}s')
main()
