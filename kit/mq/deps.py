"""SciPy inside Blender: some Blenders run on the system's Python and have it, the official download does not. Fetched once with uv (a ready-made
wheel, nothing is compiled) into ~/.cache/maquette, beside Blender, never into it.     import mq.deps"""
import importlib.util, os, platform, subprocess, sys
def need(name='scipy'):
    if importlib.util.find_spec(name): return
    v = f'{sys.version_info[0]}.{sys.version_info[1]}'; d = os.path.join(os.environ.get('MQ_CACHE') or os.path.expanduser('~/.cache/maquette'), f'py{v}-{platform.system()}-{platform.machine()}'.lower())
    if not os.path.isdir(f'{d}/{name}'):
        print(f'fetching {name} for Blender\'s Python {v} into {d}')
        subprocess.run(['uv', 'pip', 'install', '-q', '--target', d, '--python-version', v, '--only-binary', ':all:', '--no-deps', name], check=True)
    sys.path.append(d); importlib.invalidate_caches()
need()
