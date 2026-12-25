"""slot.py COMMAND ...: Blender, once one of this machine's slots is free. MQ_SLOTS Blenders run at a time over all workspaces (by itself: as many as the cores and the memory carry); the others wait their turn.
A slot is a locked file; the lock belongs to the process and goes with it, however it ends. With a slot in hand it still waits, four minutes at most, while less than 1.5 GB of memory are free. Blender takes this process's place, so nothing stays in between. When it asked and when it got its slot goes to $MQ_WAITS."""
import fcntl, os, random, sys, time
def many():
    try: return max(1, int(os.environ['MQ_SLOTS']))
    except (KeyError, ValueError): pass
    try: gb = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2 ** 30
    except (OSError, ValueError): gb = 8
    return int(max(1, min((os.cpu_count() or 4) // 2, gb // 3)))
def say(k):
    p = os.environ.get('MQ_WAITS')
    if p:
        try:
            with open(p, 'a') as f: f.write(f'{k} {time.time():.2f}\n')
        except OSError: pass
D = os.environ.get('MQ_SLOTDIR') or f'/tmp/maquette-slots-{os.getuid()}'; n = many(); got = None; said = False; say('ask')
try: os.makedirs(D, mode=0o700, exist_ok=True)
except OSError: n = 0                                                            # nowhere to lock: better too many than none
row = None
while n and got is None:
    if row is None:                                                              # first come, first served among those who may use as many slots: only the head of the row looks for a free one. Without it a newcomer took what another had waited an hour for
        row = os.open(f'{D}/row{n}', os.O_RDWR | os.O_CREAT, 0o600)
        try: fcntl.flock(row, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            said = True; print(f'waiting in the row for one of the {n} Blender slots of this machine', file=sys.stderr); fcntl.flock(row, fcntl.LOCK_EX)
    for i in random.sample(range(n), n):
        fd = os.open(f'{D}/{i}', os.O_RDWR | os.O_CREAT, 0o600)
        try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); got = fd; break
        except OSError: os.close(fd)
    if got is None:
        if not said: said = True; print(f'waiting for one of the {n} Blender slots of this machine', file=sys.stderr)
        time.sleep(.2 + .3 * random.random())
if row is not None: os.close(row)                                                 # the next one's turn
def room():
    """Gigabytes a new process may still have (Linux says so; elsewhere: enough)."""
    try: return next(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemAvailable')) / 2 ** 20
    except (OSError, StopIteration, ValueError): return 99.
t = time.time()
while n and room() < 1.5 and time.time() - t < 240: time.sleep(1 + 2 * random.random())      # others fill the memory: a little later rather than into the swap. Not for ever: it may be their normal state
if got is not None: os.set_inheritable(got, True)
say('got'); os.execvp(sys.argv[1], sys.argv[1:])
