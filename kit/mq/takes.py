"""One clip, from its source to what passes the checks:   python3 mq/takes.py CLIP [--draft | --fast | --anyway]   (./mq.sh anim)
  1. body, hands, face, hair, skirt (clip.py), and what is wrong with the motion by itself (anim_check.py --draft). --draft ends here, and so does a clip whose motion has a fault: no fall of cloth mends an arm
     that jumps, and the cloth is most of the time. --anyway goes on.
  2. the wide sleeves, side by side (fall.py), and what is wrong with each (anim_check.py --only).
  3. cloth is chance: a sleeve with a fault is taken again, that sleeve alone, as many takes at once as MQ_JOBS says and at most five (MQ_TAKES); the first without a fault or else the best is kept, and then all checks look at all of it, once. What jerks where its arm jerks is the arm's
     fault and costs no take.
What was laid stays as long as the source is the same (CLIP.takes.json, CLIP.takes/): a full bake after a draft begins with the cloth, one after --fast only draws, one after ./mq.sh vary --take finds what the candidate was."""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
TAKES = int(os.environ.get('MQ_TAKES') or 5); WS = os.getcwd(); JOBS = max(1, int(os.environ.get('MQ_HERE') or os.environ.get('MQ_JOBS') or 3)); BB = os.environ.get('MQ_BB', 'blender')
def stamp(p): s = os.stat(p); return f'{os.path.basename(p)} {s.st_size} {int(s.st_mtime)}'
def key(ws, clip, lend=''):
    """All a baked clip follows from: every clip's source (they share their names), the rig, the films and motions, the kit; and whose hair and skirt it borrows."""
    return hashlib.sha1('\0'.join([clip] + [f'{os.path.basename(p)}\n{open(p).read()}' for p in [f'{ws}/clips.py', *sorted(glob.glob(f'{ws}/clips/*.py'))] if os.path.exists(p)]
        + [stamp(p) for g in ('out/rig.*', 'motion/*', 'out/film/*.guide.npz', 'out/film/*.cloth.json', 'out/film/*.face.json', 'mq/*.py') for p in sorted(glob.glob(f'{ws}/{g}'))] + [lend and stamp(lend)]).encode()).hexdigest()
def said(n): return hashlib.sha1(b''.join(open(p, 'rb').read() for p in ('clips.py', f'clips/{n}.py', 'out/rig.json'))).hexdigest()
def lent(n):
    """A candidate of vary.py was taken and nothing was changed since: the file its hair and skirt came from (clip.py, MQ_LEND), and where it was baked."""
    try: T = json.load(open(f'out/vary/{n}/taken.json')); return (T['lend'], T.get('dir')) if T['said'] == said(n) and os.path.exists(T['lend']) else ('', None)
    except (OSError, ValueError, KeyError): return '', None

def blender(blend, script, *a, log=None, env=None):
    """One Blender, once a slot is free. -> what it said that matters"""
    p = subprocess.run([sys.executable, 'mq/slot.py', BB, '-setaudio', 'None', '-t', os.environ.get('MQ_THREADS', '2'), '-b', '--disable-autoexec', blend, '-P', f'mq/{script}.py', '--', *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=dict(os.environ, **(env or {})))
    if os.environ.get('MQ_WAITS'):
        with open(os.environ['MQ_WAITS'], 'a') as f: f.write(f'end {time.time():.2f}\n')
    if log:
        with open(log, 'a') as f: f.write(p.stdout)
    return [l for l in p.stdout.splitlines() if re.match(r'(BAKED|NOTE|CHECKED|LAID|PUT|LOD)', l) or re.search(r'Error|Traceback|line \d', l)]

def score(faults, part):
    """How bad a sleeve is, in frames. What it does where its own arm jumps or twitches is not counted: every take does it."""
    side = 'left' if part.endswith('.L') else 'right'; arm = [f for k, t, fr in faults for f in fr if k in ('pops', 'flicker') and re.search(rf'{side}(Upper|Lower)?(Arm|Hand|Shoulder|Elbow)|{side} arm', t)]; n = 0
    for k, t, fr in faults:
        if part not in t or k not in ('sleeve', 'lining', 'through', 'hang', 'pops', 'flicker', 'stretch') or k in ('pops', 'flicker') and fr and all(any(abs(f - g) <= 4 for g in arm) for f in fr): continue
        m = re.search(r'\((\d+) frames\)', t); n += int(m[1]) if m else 3
    return n

def main(clip, draft, fast, anyway):
    B = f'out/anim/{clip}'; log = B + '.log'; lend, was = lent(clip); env = dict(MQ_LEND=lend) if lend else {}; K = key('.', clip, lend); sheets = sorted(json.load(open('out/rig.json')).get('sheets') or {}); tf = B + '.takes.json'; check = B + '.check.log'
    try: J = json.load(open(tf))
    except (OSError, ValueError): J = {}
    save = lambda: json.dump(J, open(tf, 'w')); say = lambda L: print('\n'.join(L), flush=True) if L else None; have = lambda *x: all(os.path.exists(B + e) for e in x)
    pics = [] if fast else [lambda a=a: blender(B + '.blend', 'anim_check', WS, clip, *a, log=check) and [] for a in (('--draw', '0/2'), ('--draw', '1/2'), ('--trail',))] + ([] if have('.lod') and J.get('key') == K else [lambda: blender('out/rig.blend', 'clip', WS, clip, '--lod', log=check) and []])      # the simple version too: ./mq.sh merge wants it
    if J.get('key') == K and J.get('says') and not draft and have('.blend', '.md', '.gates.json'):      # baked and checked already, nothing has changed
        with ThreadPoolExecutor(JOBS) as ex: list(ex.map(lambda f: f(), pics))
        say(J['notes'] + J['says']); return 0
    J.pop('says', None)
    for e in ('.md', '.gates.json', '.faults.json'):
        if have(e): os.remove(B + e)
    if J.get('key') != K or not have('.blend', '.json', '.run'):            # 1. the body
        J = dict(key=K, now={p: 0 for p in sheets}, seen={}, notes=[]); shutil.rmtree(B + '.takes', True); [os.remove(p) for p in glob.glob(B + '.*') if os.path.isfile(p)]
        if was and os.path.exists(f'{was}/{B}.run'):                       # baked as a candidate, by the same source: there it is, its first take of cloth too
            for e in ('.blend', '.json', '.run'): shutil.copy(f'{was}/{B}{e}', B + e)
            shutil.copytree(f'{was}/{B}.takes', B + '.takes', dirs_exist_ok=True) if os.path.isdir(f'{was}/{B}.takes') else None; J['baked'] = ['as baked for ./mq.sh vary']
        else: J['baked'] = blender('out/rig.blend', 'clip', WS, clip, log=log, env=env)
        if not have('.blend', '.run'): say(J['baked']); return 1
    say(J['baked']); open(log, 'a').write('a draft\n')
    if draft or sheets and 'motion' not in J:                              # what is wrong before any cloth
        L = blender(B + '.blend', 'anim_check', WS, clip, '--draft', log=check); J['motion'] = len(json.load(open(B + '.faults.json'))) if have('.faults.json') else None; save(); say(L)
        if J['motion'] is None: return 1
        shutil.copy(B + '.faults.json', B + '.motion.json')
        if draft: return 0
    if J.get('motion') and not anyway:
        if not have('.md'): blender(B + '.blend', 'anim_check', WS, clip, '--draft', log=check)
        print(f"{clip}: STOPPED before its sleeves. The faults below are the motion's, no fall of cloth mends them. Mend the clip and look with --draft (under a minute), then bake it. To lay the cloth all the same: ./mq.sh anim {clip} --anyway"); return 0
    laid = lambda p, t: os.path.exists(f'{B}.takes/{p}.{t}.npz'); word = lambda now: ','.join(f'{p}:{t}' for p, t in now.items())
    def fall(p, t): return [] if laid(p, t) else [l for l in blender(B + '.blend', 'fall', WS, clip, f'{p}:{t}', log=log) if not l.startswith('LAID')]
    def take(p, t):                                                   # one take of one sleeve, and what is wrong with it beside the others as they are now
        L = fall(p, t); to = f'{clip}.{p}.{t}'; f = f'out/anim/{to}.faults.json'
        if laid(p, t) and (t or all(laid(q, 0) for q in sheets)): L = blender(B + '.blend', 'anim_check', WS, clip, '--only', p, '--with', word(J['now'] | {p: t}), '--to', to, log=check)
        if not os.path.exists(f): return p, t, None, L
        F = json.load(open(f)); os.remove(f); return p, t, score(F + json.load(open(B + '.motion.json')), p), L
    if sheets:                                                              # 2. the cloth: each sleeve by itself; 3. again while there is something wrong with it
        with ThreadPoolExecutor(JOBS) as ex:
            list(ex.map(lambda p: fall(p, 0), sheets))
            while True:
                S = J['seen']; [S.setdefault(p, {}) for p in sheets]; todo = [(p, t) for t in range(TAKES) for p in sheets if str(t) not in S[p] and (not S[p] and t == 0 or S[p] and min(S[p].values()))][:max(JOBS, len(sheets))]      # the next take of every sleeve that needs one, then the one after it, until all jobs have work
                if not todo: break
                for w in [ex.submit(take, p, t) for p, t in todo]:
                    p, t, n, L = w.result()
                    if n is None: say(L); return 1
                    S[p][str(t)] = n
                J['now'] = {p: int(min(S[p], key=lambda t: (S[p][t], int(t)))) for p in sheets}; save()
        J['notes'] = [l for l in blender(B + '.blend', 'fall', WS, clip, word(J['now']), '--put', log=log) if not l.startswith('PUT')]
        J['notes'] += [f"NOTE {clip}: {p}, {len(S[p])} takes: " + (f"the best has {S[p][str(J['now'][p])]} frames with a fault. More takes will not help: give the arm more room, or the move a frame or two" if S[p][str(J['now'][p])] else f"take {J['now'][p]} is clean") for p in sheets if len(S[p]) > 1]
        [os.remove(p) for p in glob.glob(B + '.takes/trunk*')]
    if sheets or any(json.load(open('out/rig.json')).get(k) for k in ('mantle', 'cuffs', 'riders')): J['notes'] = J['notes'] + [l for l in blender(B + '.blend', 'mantle', WS, clip, log=log)]
    open(log, 'w').write('\n'.join(J['baked'] + J['notes']) + '\n'); say(J['notes'])
    with ThreadPoolExecutor(JOBS) as ex: L = list(ex.map(lambda f: f(), [lambda: blender(B + '.blend', 'anim_check', WS, clip, log=check)] + pics))[0]      # and all of it together, once, while it is drawn
    say(L)
    if not have('.gates.json'): return 1
    J['says'] = L; save(); return 0

if __name__ == '__main__': sys.exit(main(sys.argv[1], '--draft' in sys.argv, '--fast' in sys.argv, '--anyway' in sys.argv))
