"""Item shortcuts in look.json's shape, alongside the original scalar body sliders.
Garment and hair bends are extra cages, after the item's own and before hand adjustments.
No Blender imports: the same table can be read by the catalogue and by editors."""
import math

HAIR = dict(length=(1., .72, 1.35, 'length below eye level; roots stay put'),
            volume=(1., .86, 1.22, 'fullness around the skull, including the crown'),
            tips=(0., -1., 1., 'draw the ends in or fan them out'),
            bangs=(0., -1., 1., 'lift or lower the fringe'),
            reverse=(0, 0, 1, '1 exchanges left and right, including the crown'))
SKIRT = dict(length=(1., .82, 1.12, 'drop from hip to hem'),
             flare=(1., .91, 1.22, 'width at the hem'),
             hem=(0., -1., 1., 'high-low: positive longer behind'))
EASE = dict(loose=(0., -.4, 1., 'ease around chest, waist and hips'))
ARM = dict(sleeve=(1., .84, 1.08, 'reach along the arm'),
           puff=(0., -.35, 1., 'fullness at elbow and upper arm'))
SIZE = dict(size=(1., .78, 1.28, 'size about the base of each ear'))


def controls(slot, parts):
    """Offer sleeve and skirt moves only when the piece has them."""
    if slot == 'hair': return HAIR
    if slot == 'hat': return dict(tilt=(0., -7., 7., 'roll on the head in degrees; positive lowers her left side'))
    if slot == 'ears': return SIZE
    if slot == 'shoes': return dict(sole=(1., .8, 1.4, 'sole thickness below the foot'))
    if slot == 'nails': return dict(length=(1., .8, 1.48, 'length along each fingertip, from its cuticle'))
    if slot == 'socks': return dict(height=(1., .8, 1.18, 'height above the ankle'))
    if slot == 'tail': return dict(length=(1., .72, 1.05, 'scale from the root, fluff included'))
    if slot in ('hair_ornament', 'ears_worn'): return dict(size=(1., .8, 1.24, 'size about the place of attachment'))
    if slot in ('waist', 'neck', 'arm'): return dict(height=(0., -1., 1., 'shift down or up a little along the body'))
    if slot not in ('top', 'under', 'dress', 'bottom'): return {}
    skirt = slot == 'bottom' or slot == 'dress' and any('skirt' in n for n in parts)
    arm = any('sleeve' in n or 'cuff' in n for n in parts)
    return {**(SKIRT if skirt else {}), **(EASE if slot != 'bottom' else {}), **(ARM if arm else {})}


def split(spec, worn):
    if not isinstance(spec, dict): return {}, {}, ['shape: expected an object']
    body, items, bad = {}, {}, []
    for k, v in spec.items():
        if '/' not in k:
            if type(v) not in (int, float) or not math.isfinite(v): bad.append(f'{k}: expected a number')
            else: body[k] = v
        elif k not in worn: bad.append(f'shape of {k}: not worn')
        elif not isinstance(v, dict): bad.append(f'shape of {k}: expected controls')
        else: items[k] = v
    return body, items, bad


def apply(spec, items, frame, face):
    import numpy as np
    from mq import cut, fit
    cages = {}
    for key, values in spec.items():
        if key not in items: raise ValueError(f'{key}: not present in the assembled look')
        item = items[key]; slot = item['slot']; opts = controls(slot, item['parts'])
        for k, v in values.items():
            if k not in opts: raise ValueError(f'{key}: no {k}; controls: {", ".join(opts) or "none"}')
            default, lo, hi, _ = opts[k]
            if type(v) not in (float, int) or not lo <= v <= hi or type(default) is int and v != int(v):
                raise ValueError(f'{key}: {k} from {lo} to {hi}' + (' (integer)' if type(default) is int else ''))
        v = {k: x for k, x in values.items() if x != opts[k][0]}
        if not v: continue
        obs = item['ob']
        if not obs: raise ValueError(f'{key}: all parts left out')
        if slot in ('ears', 'ears_worn', 'hair_ornament', 'tail'):
            paired = slot in ('ears', 'ears_worn')
            for suffix in ('.L', '.R') if paired else ('',):
                side = [o for n, o in obs.items() if n.endswith(suffix)]
                if not side: continue
                xyz = np.vstack([fit.xyz(o) for o in side])
                base = xyz.mean(0)
                if slot == 'tail':
                    # The closest small patch to the pelvis, not the end of a curled tail.
                    d = np.linalg.norm(xyz - frame.bones['hips'][0], axis=1)
                    base = xyz[d < d.min() + .008].mean(0)
                elif slot == 'ears_worn': base[2] = xyz[:, 2].max()
                elif slot == 'ears' and not item['name'].startswith('human'): base[2] = xyz[:, 2].min()
                scale = v.get('length', v.get('size'))
                for o in side: cut.through(o, lambda p: base + (p - base) * scale)
            continue
        if slot == 'hat':
            angle = math.radians(v['tilt']); co, si = math.cos(angle), math.sin(angle)
            turn = np.array([[co, 0, -si], [0, 1, 0], [si, 0, co]])
            c = frame.skull.c
            for o in obs.values():
                if fit.xyz(o)[:, 2].mean() > face['chin']: cut.through(o, lambda p: (p - c) @ turn + c)
            continue
        if slot == 'nails':
            # Nail names are free. Use the closest fingertip, not a global axis.
            fingers = [np.array(q[-2:]) for hand in frame.info['hands'].values() for q in hand.values()]
            if not fingers: raise ValueError(f'{key}: no fingertips on this frame')
            for o in obs.values():
                x = fit.xyz(o)
                joint, tip = min(fingers, key=lambda f: np.linalg.norm(f[1] - x.mean(0)))
                axis = (tip - joint) / np.linalg.norm(tip - joint)
                start = (x @ axis).min()
                cut.through(o, lambda p: p + np.outer(p @ axis - start, axis * (v['length'] - 1)))
            continue
        if slot in ('shoes', 'socks'):
            level = (frame.skin.V[:, 2].min() + .003 if slot == 'shoes' else
                     min(frame.bones[s + 'Foot'][0][2] for s in ('left', 'right')))
            # Some closed shoes end above the toes they replace. Count at least
            # the lowest strip of the shoe, or a platform slider can do nothing.
            if slot == 'shoes': level = max(level, min(fit.xyz(o)[:, 2].min() for o in obs.values()) + .012)
            scale = v.get('sole', v.get('height'))
            def stretch(p):
                dz = p[:, 2] - level
                return p + np.outer(np.minimum(dz, 0) if slot == 'shoes' else np.maximum(dz, 0), [0, 0, scale - 1])
            for o in obs.values(): cut.through(o, stretch)
            continue
        if slot in ('waist', 'neck', 'arm'):
            for o in obs.values(): cut.through(o, lambda p: p + [0, 0, v['height'] * (.008 if slot == 'waist' else .004)])
            continue
        c = {}
        if slot == 'hair':
            if v.get('reverse'):
                for i in items.values():
                    if i is item or i['slot'] == 'hair_top':
                        for o in i['ob'].values():
                            cut.through(o, lambda p: p * [-1, 1, 1]); o.data.flip_normals()
            h = face['H']; drop = face['chin'] - min(fit.xyz(o)[:, 2].min() for o in obs.values())
            fall = max(.5 * h, drop)
            grow = 1000 * (1 - v.get('length', 1)); width = v.get('volume', 1) - 1
            for name, gain in [('crown', .46), ('eyes', .38), ('jaw', .65), ('tips', .68)]:
                w = 1 + width * gain + (.16 * v.get('tips', 0) if name == 'tips' else 0)
                c[name] = dict(wide=w, deep=1 + .65 * (w - 1))
            # Crops end at the jaw, above the lowest cage row.
            if 'tips' in v:
                crop = max(0., 1 - drop / (.28 * h))
                c['jaw']['wide'] += .13 * min(crop, 1.) * v['tips']
            c['jaw']['up'] = grow * h * .65; c['tips']['up'] = grow * (fall + .65 * h)
            c['eyes.front'] = dict(up=-185 * h * v.get('bangs', 0))
        else:
            if any(k in v for k in SKIRT):
                fall = max(.04, frame.bones['leftUpperLeg'][0][2] - min(fit.xyz(o)[:, 2].min() for o in obs.values()))
                w = v.get('flare', 1); c['hem'] = dict(wide=w, deep=w, up=1000 * fall * (1 - v.get('length', 1)))
                bias = min(28, 140 * fall) * v.get('hem', 0)
                c['hem.front'] = dict(up=bias); c['hem.back'] = dict(up=-bias)
            if 'loose' in v:
                for k, mm in [('chest', 8), ('waist', 13), ('hips', 6)]: c[k] = dict(out=mm * v['loose'])
                # A matching belt is cut against this exact surface. The normal
                # layer pass intentionally skips such pairs; ease them together.
                for name, belt in items.items():
                    if belt['slot'] == 'waist' and belt['of'] == item['of']:
                        cages[name] = {k: c[k] for k in ('chest', 'waist', 'hips')}
            if 'puff' in v: c.update(sleeves=dict(out=7 * v['puff']), elbows=dict(out=14 * v['puff']))
            if 'sleeve' in v:
                for side in ('left', 'right'):
                    root = frame.bones[side + 'UpperArm'][0]
                    for k, p in [('elbows', frame.bones[side + 'LowerArm'][0]), ('cuffs', frame.bones[side + 'LowerArm'][1])]:
                        x, y, z = (p - root) * (v['sleeve'] - 1) * 1000
                        c[k + '.' + side] = dict(side=x, front=-y, up=z)
        if c and any(k != 'reverse' for k in v): cages[key] = c
    return cages


def lining(cages, items, bones):
    import numpy as np
    from mq import cut, fit
    for key in cages:
        obs = items[key]['ob']
        # Separate linings have a coarser mesh. After fitting the shell,
        # bring proud vertices inside it, including the corners by the binding.
        for n, o in obs.items():
            if not n.endswith('_lining') or n[:-7] not in obs: continue
            shell = obs[n[:-7]]
            tree = fit.tree(fit.xyz(shell), [f.vertices[:] for f in shell.data.polygons])
            x = fit.xyz(o); near, _, d = fit.closest(tree, x, .036)
            radial = x - bones['chest'][0]; radial[:, 2] = 0
            radial /= np.linalg.norm(radial, axis=1)[:, None] + 1e-8
            gap = np.where(np.isnan(d), 0, np.clip(.011 + d, 0, .031))
            delta = -gap[:, None] * radial
            # At an open edge the closest point runs back up the shell.
            # Seat that corner above the binding too, not only further in.
            delta[:, 2] = np.minimum(gap, np.maximum(0., near[:, 2] - x[:, 2]) * 1.5)
            # Ease in only the side corners, not the whole hem. Lifting
            # the entire lining turns a waist-length layer into a cape.
            height = np.ptp(x[:, 2])
            bottom = np.clip(1 - (x[:, 2] - x[:, 2].min()) / max(.001, .24 * height), 0., 1.)
            corner = fit.smooth((np.abs(radial[:, 0]) - .28) / .42)
            delta[:, 2] += bottom * corner * min(.014, .08 * height)
            cut.through(o, lambda p: p + delta)
