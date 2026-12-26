"""python3 mq/catalogue.py ROOT: read ROOT/parts and ROOT/cuts, or a built library.
Reads declarations only. No Blender, imports of part scripts or execution of cuts."""
import argparse
import ast
import json
from pathlib import Path
if __package__:
    from . import shape, visage
else:
    import shape, visage


def source(path):
    tree = ast.parse(path.read_text(), str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, 'id', '') == 'param':
            name, default, lo, hi, *desc = map(ast.literal_eval, node.args)
            alias = next((ast.literal_eval(k.value) for k in node.keywords if k.arg == 'alias'), None)
            yield name, (default, lo, hi, desc[0] if desc else '', alias)


def items(root):
    for path in root.glob('*/*/*/item.json'):
        if '@' in path.parent.name: continue
        data = json.loads(path.read_text()); params = data.get('params', {})
        aliases = {v['alias_of']: k for k, v in params.items() if 'alias_of' in v}
        yield path.parent.relative_to(root), (data['parts'], {
            k: (v['default'], v['lo'], v['hi'], v['what'], aliases.get(k))
            for k, v in params.items() if 'alias_of' not in v})
    for path in (root / 'cuts').glob('*.py'):
        defs = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(path.read_text(), str(path)).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in ('KIND', 'ITEMS')}
        for it, parts in defs.get('ITEMS', {}).items():
            if not it.startswith('held/'): yield Path(defs['KIND']) / it, (parts, {})
    for path in (root / 'parts').glob('*/*/*/model.py'):
        yield path.parent.relative_to(root / 'parts'), ([], dict(source(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    library = dict(items(parser.parse_args().root))
    if not library: parser.error('no parts here: give a library folder or the parent of parts/ and cuts/')
    if any(p.parts[1] == 'face' for p in library):
        print('Face sliders (all faces; added to the preset)')
        for k, (lo, hi, what) in visage.PARAMS.items():
            print(f'  face.{k}=0 [{lo:g}..{hi:g}]  {what}')
    for path, (parts, params) in sorted(library.items()):
        slot = path.parts[1]
        print(path.as_posix())
        for key, (d, lo, hi, what, alias) in params.items():
            old = f' (also {alias})' if alias else ''
            print(f'  params.{key}={d:g} [{lo:g}..{hi:g}]{old}  {what}')
        if not params or slot in ('hair', 'hat'):
            for key, (d, lo, hi, what) in shape.controls(slot, parts).items():
                if key not in params: print(f'  shape.{key}={d:g} [{lo:g}..{hi:g}]  {what}')
        if slot == 'hat': print('  size=1 [0.7..1.6]  scale around the skull; small sizes perch higher, check enclosing hats from behind')
        if slot == 'face': print('  face: proportions, expression and paint (python3 mq/visage.py)')
        elif not params and not shape.controls(slot, parts) and slot != 'hat': print('  tint / cage only')


if __name__ == '__main__': main()
