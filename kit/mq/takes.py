"""Is this take of the sleeves good?   python3 mq/takes.py CLIP [LAST]   (mq.sh anim1, after the quick check of a clip)
Reads out/anim/CLIP.md. A wide sleeve named in a fault goes to its next take (out/anim/CLIP.takes.json, which clip.py reads); with LAST the best take of each is put back.
Says `again` when the clip must be baked once more, else `keep`."""
import hashlib, json, os, re, sys
def said(n): return hashlib.sha1(b''.join(open(p, 'rb').read() for p in ('clips.py', f'clips/{n}.py', 'out/rig.json'))).hexdigest()
if __name__ == '__main__' and sys.argv[1] == '--lent':                             # a candidate of vary.py was taken and nothing was changed since: the file its hair and skirt came from (clip.py, MQ_LEND)
    try: T = json.load(open(f'out/vary/{sys.argv[2]}/taken.json')); print(T['lend'] if T['said'] == said(sys.argv[2]) and os.path.exists(T['lend']) else '')
    except (OSError, ValueError, KeyError): print('')
    sys.exit()
clip, last = sys.argv[1], 'last' in sys.argv[2:]; R = json.load(open('out/rig.json')).get('sheets') or {}; tf = f'out/anim/{clip}.takes.json'; J = json.load(open(tf)) if os.path.exists(tf) else dict(now={}, seen={})
bad = {p: 0 for p in R}
for l in open(f'out/anim/{clip}.md'):
    m = re.match(r'- FAIL (sleeve|lining|through|hang|pops|flicker|stretch): (.*)', l)
    if m:
        for p in R:
            if p in m[2]: n = re.search(r'\((\d+) frames\)', m[2]); bad[p] += int(n[1]) if n else 3
now = {p: J['now'].get(p, 0) for p in R}; again = False
for p in R: J['seen'].setdefault(p, {})[str(now[p])] = bad[p]
for p in R:
    if not bad[p]: continue
    seen = J['seen'][p]; k = min(seen, key=seen.get) if last else next((str(i) for i in range(6) if str(i) not in seen), min(seen, key=seen.get))
    if int(k) != now[p]: now[p] = int(k); again = True
J['now'] = now; json.dump(J, open(tf, 'w')); print('again' if again else 'keep')
