"""Orthographic renders of any .blend/.glb at fixed views. One scale for every model: height 1 = 80% of the frame.
  blender -b --disable-autoexec -P shots.py -- IN OUTPREFIX '{"views":{"front":[0,0]},"res":768,"mode":"tex","focus":null}'
view = [azimuth deg (0 front, 90 the character's left side, 180 back), elevation deg]; mode: tex | clay | wire | id | normal | cull (id without back faces)
focus = [x, y, z, width] frames a part (a face) instead of the body.
"""
import bpy, sys, json, math, os, subprocess
from mathutils import Vector

ENG = 'BLENDER_WORKBENCH'

def sheet(out, files, cols, size, bg='#8a9aab'):
    """Pictures side by side (sheet.py, run by uv: Blender's own Python has no Pillow). files: paths or 'label=path'."""
    subprocess.run(['uv', 'run', '-q', '--script', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sheet.py'), out, '--cols', str(cols), '--size', size, '--bg', bg, *files], check=False)

def load(p):
    if p.endswith('.blend'): bpy.ops.wm.open_mainfile(filepath=p)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=p)

def camera(view, res, focus=None):
    s = bpy.context.scene
    cam = bpy.data.objects.get('mqcam')
    if not cam:
        d = bpy.data.cameras.new('mqcam'); d.type = 'ORTHO'; cam = bpy.data.objects.new('mqcam', d); s.collection.objects.link(cam)
    c = Vector(focus[:3]) if focus else Vector((0, 0, .5)); cam.data.ortho_scale = focus[3] if focus else 1.25
    a, e = math.radians(view[0]), math.radians(view[1])
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    cam.location = c + d * 5; cam.rotation_euler = (math.pi / 2 - e, 0, a); cam.data.clip_end = 20
    s.camera = cam; s.render.resolution_x = s.render.resolution_y = res; s.render.resolution_percentage = 100

def many(cams, res):
    """Several views of this one moment in one render ({path: (view, focus)}): what takes the time is working out the scene, and it is worked out once. The same pixels as one after the other, in less than half the time."""
    s = bpy.context.scene; r = s.render; wh = res if isinstance(res, (list, tuple)) else (res, res)
    if len(cams) == 1: (p, (v, f)), = cams.items(); camera(v, max(wh), f); r.resolution_x, r.resolution_y = wh; r.filepath = p; bpy.ops.render.render(write_still=True); return
    for v in r.views: v.use = False
    for i, (v, f) in enumerate(cams.values()):                            # Blender takes a view's camera by the end of its name
        camera(v, max(wh), f); o = s.camera; n = f'mqmany_{i}'; c = bpy.data.objects.get(n)
        if not c: c = bpy.data.objects.new(n, bpy.data.cameras.new(n)); s.collection.objects.link(c); c.data.type = 'ORTHO'
        c.location, c.rotation_euler, c.data.ortho_scale, c.data.clip_end = o.location, o.rotation_euler, o.data.ortho_scale, o.data.clip_end; w = r.views.get(f'mq{i}') or r.views.new(f'mq{i}'); w.camera_suffix = f'_{i}'; w.use = True
    r.resolution_x, r.resolution_y = wh; one = s.camera; s.camera = bpy.data.objects['mqmany_0']; r.use_multiview = True; r.views_format = 'MULTIVIEW'; t = next(iter(cams)); r.filepath = t + '.part'
    try: bpy.ops.render.render(write_still=True)
    finally: r.use_multiview = False; s.camera = one
    for i, p in enumerate(cams): os.replace(next(q for q in (f'{t}.part_{i}.png', f'{t}_{i}.part', f'{t}.part_{i}') if os.path.exists(q)), p)

def mode(m):
    s = bpy.context.scene; s.render.film_transparent = True; s.view_settings.view_transform = 'Standard'
    s.render.image_settings.file_format = 'PNG'; s.render.image_settings.color_mode = 'RGBA'
    s.render.engine = ENG; sh = s.display.shading
    s.display.render_aa = '8'
    sh.show_backface_culling = m == 'cull' or any(o.name in bpy.data.objects and o.get('shell') and any(x.use_backface_culling for x in o.data.materials if x) for o in bpy.data.objects if o.type == 'MESH'); sh.show_cavity = False      # a rigged wide sleeve is one-sided (rig.py sew)
    if m == 'tex': sh.light = 'FLAT'; sh.color_type = 'TEXTURE'; s.display.render_aa = '16'
    if m == 'cull': sh.light = 'FLAT'; sh.color_type = 'OBJECT'; s.display.render_aa = 'OFF'
    if m == 'clay': sh.light = 'STUDIO'; sh.color_type = 'SINGLE'; sh.single_color = (.8, .78, .76); sh.show_cavity = True
    if m == 'id': sh.light = 'FLAT'; sh.color_type = 'OBJECT'; s.display.render_aa = 'OFF'
    if m == 'normal': sh.light = 'MATCAP'; sh.studio_light = 'check_normal+y.exr'; sh.color_type = 'SINGLE'; sh.single_color = (1, 1, 1)
    if m == 'wire': sh.light = 'STUDIO'; sh.color_type = 'SINGLE'; sh.single_color = (.85, .85, .88)

def ink(on=True):
    """A thin dark line where one part passes in front of another: an arm over a breast is flat skin on flat skin, and without it reads as sunk in. For a close-up of a body only: on a face it is dirt at the corners of the mouth."""
    s = bpy.context.scene.display.shading; s.show_cavity = on; s.cavity_type = 'SCREEN'; s.curvature_ridge_factor = 0.; s.curvature_valley_factor = 1.4

def wires():
    for o in [o for o in bpy.data.objects if o.type == 'MESH' and not o.hide_render]:
        w = o.copy(); w.data = o.data.copy(); bpy.context.scene.collection.objects.link(w)
        w.data.materials.clear(); md = w.modifiers.new('w', 'WIREFRAME'); md.thickness = .0011; md.use_replace = True; md.offset = 1; md.use_boundary = True
        w.color = (.05, .1, .35, 1); o.color = (.85, .85, .88, 1)
    bpy.context.scene.display.shading.color_type = 'OBJECT'

def run(inp, pre, cfg):
    if inp: load(inp)
    for o in bpy.data.objects:
        if o.type == 'LIGHT': o.hide_render = True
    m = cfg.get('mode', 'tex'); mode(m)
    if m == 'wire': wires()
    out = []
    for n, v in cfg['views'].items():
        camera(v, cfg.get('res', 768), cfg.get('focus'))
        bpy.context.scene.render.filepath = f'{pre}_{n}.png'; bpy.ops.render.render(write_still=True); out.append(f'{pre}_{n}.png')
    return out

if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:]
    run(os.path.abspath(a[0]), os.path.abspath(a[1]), json.loads(a[2]))
