"""What happened in this workspace, kept by the kit itself: every ./mq.sh command goes through here, whatever program the agent runs in.
  python3 mq/journal.py run WORKSPACE COMMAND ...     (mq.sh starts itself again through this)
  python3 mq/journal.py list WORKSPACE [N]            the last N commands (./mq.sh journal; ./maquette journal LABEL)
  python3 mq/journal.py restore WORKSPACE ID DIR      her source as it was when command ID started: a folder to build in again
journal/ (or $MQ_JOURNAL):
  events.jsonl   start: id, t (time), cmd, state (its source, a commit), by (the agent program). end: exit, secs, waited (of those, only waiting for a Blender slot), transfer (of those, files on their way to another machine and back: MQ_REMOTE), cpu (seconds, all processes), rss_mb (the largest
                 process), gates {check | clip: 'passed/all'}, red (the names of those that fail), score (vary: the clip as it is, the best pair), made (pictures and films it wrote; `pic`: the copy kept), says (the end of what it printed)
  .git           every state of her source that a command saw. A git of its own: the agent's commits, resets and `git clean -fdx` do not touch it
  pics/          the pictures as they were, 1200 px wide, webp (made after the command is done, by a process of its own)
Nothing here may stop a command: what cannot be written is left out. Standard library only: it runs in 0.1 s."""
import fcntl, glob, json, os, re, shlex, shutil, signal, subprocess, sys, tempfile, threading, time
QUIET = {'look', 'help', 'names', 'study', 'journal', 'zoom', 'probe', 'column', 'outline'}      # they only read: no state, no check of the disk
SKIP = {'out', 'journal', '.git', '__pycache__', 'node_modules', '.venv'}
HEAVY = ('.blend', '.blend1', '.glb', '.mp4', '.npz', '.log', '.jsonl')
now = lambda: round(time.time(), 2)
def home(ws):
    try: at = [shlex.split(l.split('=', 1)[1])[0] for l in open(ws + '/agent.env') if re.match(r'(export )?MQ_JOURNAL=.', l)]      # asked from outside the workspace too
    except (OSError, ValueError, IndexError): at = []
    return at[-1] if at else os.environ.get('MQ_JOURNAL') or ws + '/journal'

class Lock:
    def __init__(s, p): s.p = p
    def __enter__(s): s.f = open(s.p, 'a'); fcntl.flock(s.f, fcntl.LOCK_EX); return s
    def __exit__(s, *_): s.f.close()

def write(J, e):
    with open(J + '/events.jsonl', 'a') as f: f.write(json.dumps(e, ensure_ascii=False) + '\n')      # one write in append mode: commands side by side do not mix

def events(J):
    out = []
    try:
        for l in open(J + '/events.jsonl', errors='replace'):
            try: out.append(json.loads(l))
            except ValueError: pass
    except OSError: pass
    return out

# ------------------------------------------------------------ the source, state by state
def sources(ws):
    for d, ds, fs in os.walk(ws):
        ds[:] = [x for x in ds if x not in SKIP and not os.path.islink(f'{d}/{x}')]
        for f in fs:
            p = f'{d}/{f}'
            if f == 'agent.env' or f.endswith(HEAVY) or os.path.islink(p): continue                   # agent.env: this machine's paths, perhaps a key
            try:
                if os.path.getsize(p) < 4e6: yield os.path.relpath(p, ws)
            except OSError: pass
    if not os.path.exists(ws + '/model.py'):                                                          # a workspace for clips only: the rig cannot be built here, so it is source
        for f in ('rig.blend', 'rig.json', 'build.json'):
            if os.path.exists(f'{ws}/out/{f}'): yield 'out/' + f

def git(J, ws, *a, **k):
    env = {v: x for v, x in os.environ.items() if not v.startswith('GIT_')} | dict(GIT_DIR=J + '/.git', GIT_WORK_TREE=ws, GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1')
    for w in ('AUTHOR', 'COMMITTER'): env |= {f'GIT_{w}_NAME': 'journal', f'GIT_{w}_EMAIL': 'journal@localhost'}
    r = subprocess.run(['git', '-c', 'core.fsync=none', '-c', 'core.autocrlf=false', *a], env=env, cwd=ws, capture_output=True, text=True, **k)
    if r.returncode: raise OSError(r.stderr[-300:])
    return r.stdout.strip()

def state(J, ws, what):
    """This moment's source as a commit; the last one if nothing changed."""
    with Lock(J + '/.lock'):
        if not os.path.exists(J + '/.git/HEAD'): git(J, ws, 'init', '-q'); git(J, ws, 'config', 'gc.auto', '600'); git(J, ws, 'config', 'gc.autoDetach', 'false')
        here = set(sources(ws)); had = set(filter(None, git(J, ws, 'ls-files', '-z').split('\0'))); git(J, ws, 'update-index', '-z', '--add', '--remove', '--stdin', input='\0'.join(sorted(here | had)) + '\0')
        gone = had - here
        if gone: git(J, ws, 'update-index', '-z', '--force-remove', '--stdin', input='\0'.join(gone) + '\0')
        tree = git(J, ws, 'write-tree')
        try: last = git(J, ws, 'rev-parse', '-q', '--verify', 'refs/heads/states')
        except OSError: last = None
        if last and git(J, ws, 'rev-parse', last + '^{tree}') == tree: return last[:12]
        c = git(J, ws, 'commit-tree', tree, '-m', what, *(['-p', last] if last else [])); git(J, ws, 'update-ref', 'refs/heads/states', c); git(J, ws, 'gc', '--auto', '-q'); return c[:12]

# ------------------------------------------------------------ what a command left behind
def made(ws, t0):
    out = []
    for d, ds, fs in os.walk(ws + '/out'):
        ds[:] = [x for x in ds if x in ('anim', 'play')]
        for f in fs:
            p = f'{d}/{f}'
            try:
                if f.endswith(('.jpg', '.mp4', '.glb')) and not f.endswith(('_q.mp4', '_f.mp4', '_s.mp4')) and os.path.getmtime(p) >= t0 - .01: out.append((os.path.getmtime(p), os.path.relpath(p, ws)))
            except OSError: pass
    return [p for _, p in sorted(out)]

def gates(ws, t0):
    g = {}
    try:
        if os.path.getmtime(ws + '/out/history.tsv') >= t0: g['check'] = open(ws + '/out/history.tsv').read().splitlines()[-1].split('\t')[1]
    except (OSError, IndexError): pass
    for f in glob.glob(ws + '/out/anim/*.gates.json'):
        try:
            if os.path.getmtime(f) >= t0:
                for n, r in json.load(open(f)).items(): ok = [bool(v if isinstance(v, bool) else v.get('ok') if isinstance(v, dict) else not v) for v in (r.values() if isinstance(r, dict) else r)]; g[n] = f'{sum(ok)}/{len(ok)}'
        except (OSError, ValueError, AttributeError): pass
    return g

def red(ws, g):
    """The names of the checks that fail, for each of these results."""
    out = {}
    for n in g:
        try:
            R = json.load(open(ws + ('/out/report.json' if n == 'check' else f'/out/anim/{n}.gates.json')))
            out[n] = [q['name'] for q in R['gates'] if not q['ok']] if n == 'check' else [k for k, v in R[n].items() if not (v if isinstance(v, bool) else v.get('ok') if isinstance(v, dict) else not v)]
        except (OSError, ValueError, KeyError, AttributeError, TypeError): pass
    return out

def score(ws, clip, t0):
    """What this round of vary found: the clip as it is, and the best of each side together (the table's score, lower is better)."""
    p = f'{ws}/out/vary/{clip}/table.json'
    try: return json.load(open(p))['score'] if os.path.getmtime(p) >= t0 else None
    except (OSError, ValueError, KeyError): return None

def budget(R):
    """One line when a clip has had more rounds than ANIM.md gives it, or a model ten checks that changed nothing; else ''. R: the commands so far, the last one just ended. No lock: a word at the moment where runs went on for hours."""
    s, e = R[-1]; is_ = lambda a: (a['cmd'] or [''])[0]; what = is_(s); mins = lambda Q: f"{sum(q['secs'] for _, q in Q) / 60:.0f} min"; few = lambda L: ', '.join(L[:4]) + (f' and {len(L) - 4} more' if len(L) > 4 else ''); done = [(a, b) for a, b in R if b]
    if what == 'check':
        Q = [(a, b) for a, b in done if is_(a) == 'check' and 'check' in b.get('red', {})]; n = 0; L = e.get('red', {}).get('check')
        for _, b in reversed(Q):
            if L is None or b['red']['check'] != L: break
            n += 1
        if n < 10 or n % 5: return ''
        return f"BUDGET: {n} checks in a row, {mins(Q[-n:])}, and no gate changed. " + (f'Still red: {few(L)}. The form is wrong, not the numbers: build that part anew, or say in NOTES.md why it stays, and go on to the next step.' if L else 'All are green: nothing here measures what you polish. ./mq.sh review, or ./mq.sh done.')
    if what not in ('anim', 'vary'): return ''
    names = lambda a, b: [x for w in a['cmd'][1:] if not w.startswith('--') for x in w.split(',')][:1 if what == 'vary' else None] or list(b.get('gates', {})); C = names(s, e)
    if len(C) != 1: return ''                                            # all her clips at once: nobody is trying things out
    c = C[0]; real = lambda a, b: is_(a) == what and names(a, b) == C and (b.get('score') if what == 'vary' else c in b.get('red', {})); Q = [(a, b) for a, b in done if real(a, b)]
    if len(Q) < 3 or Q[-1][0] is not s: return ''
    if what == 'vary':
        V = [(i + 1, a['id'], sum(b['score']['best'].values())) for i, (a, b) in enumerate(Q) if b['score'].get('draft') == Q[-1][1]['score'].get('draft')]; now = V[-1][2]; n, i, low = min(V, key=lambda v: v[2])      # drafts and cloth are measured by different scales
        out = f"BUDGET (ANIM.md: two): round {len(Q)} of vary for {c}, {mins(Q)}. The best pair: " + ' -> '.join(f'{v[2]:.0f}' for v in V[-4:]) + '. '
        if low < .9 * now: return out + f'Round {n} had it better ({low:.0f}): it has got worse since. Its clip and candidates: ./mq.sh journal restore {i} DIR. Take that one, bake it once, and stop.'
        return out + ('Less than a tenth gained: take the best (--take best, if the sheet agrees), bake it once, and write what is left into NOTES.md.' if len(V) > 1 and now >= .9 * V[-2][2] else 'If the sheet reads like the film, take it and stop; else name the ONE thing still wrong and try only that.')
    L, M = Q[-1][1]['red'][c], Q[-2][1]['red'][c]; k = next((i for i, (_, b) in enumerate(reversed(Q)) if b['red'][c] != L), len(Q)); out = f"BUDGET (ANIM.md: two): bake {len(Q)} of {c} with cloth, {mins(Q)}. "
    if not L: return out + 'Every check passes: watch it once and stop.'
    gone = [x for x in M if x not in L]; new = [x for x in L if x not in M]; out += (f'Green since the last: {few(gone)}. ' if gone else '') + (f'NEW red: {few(new)}. ' if new else '') + f'Still red: {few([x for x in L if x not in new] or L)}' + (f', the same for {k} bakes: that cure does not work. Look at the frame it names: a fault nobody can see goes into NOTES.md, else try another cause' if k > 2 else ': mend that ONE thing on a --draft') + '. Then stop.'
    return out

def waits(log, t0, t1):
    """Seconds in which this command had Blenders waiting for a slot and none at work."""
    E = []
    try:
        for l in open(log):
            k, t = l.split()[:2]; E.append((float(t), k))
    except (OSError, ValueError): return 0., 0
    E.sort(); w = r = 0; s = 0.; last = t0; n = 0
    for t, k in E + [(t1, '')]:
        if w > 0 and r <= 0: s += max(0., t - last)
        last = max(last, t)
        if k == 'ask': w += 1
        if k == 'got': w -= 1; r += 1; n += 1
        if k == 'end': r -= 1
    return round(s, 1), n

def sweep(ws):
    """What dead commands left: their temporary folders (a day old, or their process gone for an hour), old pictures of `look`, Blender's backup copies."""
    t = time.time()
    for d in glob.glob(tempfile.gettempdir() + '/maquette-[0-9]*-*') + glob.glob(ws + '/out/blender_*'):
        try:
            pid = re.search(r'/maquette-(\d+)-', d); alive = False
            if pid:
                try: os.kill(int(pid[1]), 0); alive = True
                except OSError: pass
            if t - os.path.getmtime(d) > (86400 if alive else 3600): shutil.rmtree(d, True)
        except OSError: pass
    for f in glob.glob(ws + '/out/looked/*'):
        try:
            if t - os.path.getmtime(f) > 7200: os.remove(f)
        except OSError: pass
    for f in glob.glob(ws + '/out/*.blend1') + glob.glob(ws + '/out/anim/*.blend1'):
        try: os.remove(f)
        except OSError: pass

def free_gb(p): s = os.statvfs(p); return s.f_bavail * s.f_frsize / 1e9

def agent():
    for v, n in (('FREEHAND_SESSION', 'freehand'), ('CLAUDECODE', 'claude'), ('CODEX_THREAD_ID', 'codex'), ('CODEX_SANDBOX', 'codex'), ('GEMINI_CLI', 'gemini')):
        if os.environ.get(v): return n
    return ''

def run(ws, cmd):
    """One command, start to end. With MQ_FAR set this is the other machine (MQ_REMOTE): the calling side keeps the journal, and only hears how long was waited here."""
    far = bool(os.environ.get('MQ_FAR')); what = cmd[0] if cmd else 'help'; J = home(ws); t0 = time.time(); i = f'{int(t0 * 1000):x}{os.getpid() % 4096:03x}'; ok = True; quiet = what in QUIET; e = dict(ev='start', id=i, t=round(t0, 2), cmd=cmd)
    try:
        if far: raise InterruptedError
        os.makedirs(J + '/pics', exist_ok=True); e['by'] = agent()
        if not quiet: e['state'] = state(J, ws, i + ' ' + ' '.join(cmd)[:200])
    except InterruptedError: pass
    except (OSError, subprocess.SubprocessError) as x: e['note'] = str(x)[-300:]
    try: far or write(J, e)
    except OSError as x: ok = False; print(f'journal: {x}', file=sys.stderr)
    tmp = None; env = dict(os.environ, MQ_RUN=ws); code = 1; tail = b''
    try:
        if not quiet:
            sweep(ws); low = float(os.environ.get('MQ_MINFREE') or 5); have = {p: free_gb(p) for p in (ws, tempfile.gettempdir())}; p = min(have, key=have.get)
            if have[p] < low:
                say = f'NOT STARTED: only {have[p]:.1f} GB are free on the disk of {p}, and nothing starts below {low:g} GB (MQ_MINFREE in agent.env). Free some space (old workspaces under runs/, frame folders out/anim/*/), then run this again. It is not a fault of your work.'
                print(say); tail = say.encode(); code = 75; return code
            tmp = tempfile.mkdtemp(prefix=f'maquette-{os.getpid()}-')
            if what not in ('review', 'review-anim'): env['TMPDIR'] = tmp                                # everything temporary of this command, Blender's too, goes when it is done. A reviewer's folder outlives it
            env['MQ_WAITS'] = tmp + '/waits'
        p = subprocess.Popen(['bash', ws + '/mq.sh', *cmd], env=env, stdout=None if what == 'look' else subprocess.PIPE)
        for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT): signal.signal(s, lambda n, _: p.send_signal(n))
        if p.stdout:
            def relay():
                nonlocal tail; gone = False
                while True:
                    b = os.read(p.stdout.fileno(), 65536)
                    if not b: break
                    tail = (tail + b)[-4000:]
                    try: None if gone else (sys.stdout.buffer.write(b), sys.stdout.buffer.flush())
                    except OSError: gone = True                                                          # `| head`: the work goes on
            th = threading.Thread(target=relay, daemon=True); th.start(); code = p.wait(); th.join(3)
        else: code = p.wait()
        return code
    finally:
        g = {}
        try:
            import resource; t1 = time.time(); u = resource.getrusage(resource.RUSAGE_CHILDREN); r = dict(ev='end', id=i, t=round(t1, 2), exit=code, secs=round(t1 - t0, 1)); w, n = waits(tmp + '/waits', t0, t1) if tmp else (0., 0)
            if far: print(f'REMOTE wait={w:g} transfer=0', flush=True); raise InterruptedError
            R = [[float(x) for x in m] for m in re.findall(r'^REMOTE wait=([\d.]+) transfer=([\d.]+)', tail.decode(errors='replace'), re.M)]
            if R: w += round(sum(x[0] for x in R), 1); r['transfer'] = round(sum(x[1] for x in R), 1)      # not work: a queue there, files going over
            r |= dict(waited=w, blenders=n, cpu=round(u.ru_utime + u.ru_stime, 1), rss_mb=round(u.ru_maxrss / (2 ** 20 if sys.platform == 'darwin' else 1024))); M = [] if quiet else made(ws, t0); new = []
            for f in M[:80]:
                m = dict(file=f)
                if f.endswith('.jpg'):
                    n_ = f"{i}_{f[4:-4].replace('/', '_')}"
                    try: shutil.copyfile(f'{ws}/{f}', f'{J}/pics/{n_}.jpg'); m['pic'] = n_ + '.webp'; new.append(n_)
                    except OSError: pass
                r.setdefault('made', []).append(m)
            g = {} if quiet else gates(ws, t0)
            if g: r['gates'] = g; r['red'] = red(ws, g)
            if what == 'vary' and len(cmd) > 1 and '--take' not in cmd and (v := score(ws, cmd[1], t0)): r['score'] = v
            r['says'] = tail.decode(errors='replace')[-3000:]
            if ok: write(J, r)
            if ok and not code and what == 'vary' or g:
                b = budget(pairs(J))
                if b: print(b, flush=True)
            if new: subprocess.Popen(['uv', 'run', '-q', '--script', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'journal_pics.py'), J + '/pics'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except InterruptedError: pass
        except (OSError, ValueError, KeyError, TypeError) as x: print(f'journal: {x}', file=sys.stderr)
        if tmp: shutil.rmtree(tmp, True)

# ------------------------------------------------------------ read back
def pairs(J):
    S = {}
    for e in events(J):
        if e.get('ev') == 'start': S[e['id']] = [e, None]
        elif e.get('ev') == 'end' and e.get('id') in S: S[e['id']][1] = e
    return list(S.values())

def line(s, e):
    g = ' '.join(f'{k} {v}' for k, v in (e or {}).get('gates', {}).items()); n = len((e or {}).get('made', [])); end = '  ... not finished' if e is None else f"{e['secs']:6.0f} s" + (f" (waited {e['waited']:.0f})" if e.get('waited', 0) >= 1 else '') + ('' if e['exit'] == 0 else f"  exit {e['exit']}")
    return f"{time.strftime('%d %H:%M', time.localtime(s['t']))}  {s['id']}  {end:<20} {' '.join(s['cmd'])[:70]}" + (f'  [{g}]' if g else '') + (f'  {n} files' if n else '')

def brief(ws):
    """One line for ./maquette status."""
    R = [r for r in pairs(home(ws)) if r[0]['cmd'][:1] not in (['look'], ['help'])]
    if not R: return ''
    E = [e for _, e in R if e]; g = {}
    for e in E: g.update(e.get('gates', {}))
    alive = [s for s, e in R if e is None and time.time() - s['t'] < 21600]
    return f"{len(R)} commands, {sum(e['secs'] for e in E) / 60:.0f} min at work, {sum(e.get('waited', 0) for e in E) / 60:.0f} waiting; {', '.join(f'{k} {v}' for k, v in g.items()) or 'no gates yet'}; {'now' if alive else 'last'}: {' '.join((alive or [R[-1][0]])[-1]['cmd'])[:60]}"

if __name__ == '__main__':
    mode, ws, *a = sys.argv[1:]; ws = os.path.abspath(ws); J = home(ws)
    if mode == 'run': sys.exit(run(ws, a))
    if mode == 'brief': print(brief(ws)); sys.exit()
    if mode == 'restore':
        if len(a) != 2 or os.path.exists(a[1]) and os.listdir(a[1]): sys.exit('journal restore ID DIR   (an ID of the list, an empty folder)')
        s = next((s for s, _ in pairs(J) if s['id'] == a[0] and s.get('state')), None)
        if not s: sys.exit(f'no command {a[0]} with a state in {J}')
        os.makedirs(a[1], exist_ok=True); p = subprocess.Popen(['git', '--git-dir', J + '/.git', 'archive', s['state']], stdout=subprocess.PIPE); r = subprocess.run(['tar', '-x', '-C', a[1]], stdin=p.stdout).returncode or p.wait()
        if os.path.exists(ws + '/agent.env'): shutil.copy(ws + '/agent.env', a[1])
        print(f"{a[1]}: her source before `{' '.join(s['cmd'])}`. Build there: ./mq.sh build (or check), rig, anim; a film's files (out/film) are not in it" if not r else 'failed'); sys.exit(r)
    R = pairs(J); n = int(a[0]) if a else 20; print('\n'.join(line(s, e) for s, e in R[-n:]) or f'nothing in {J} yet')
