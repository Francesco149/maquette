# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "torchvision", "einops", "numpy", "opencv-python-headless"]
# ///
"""Where every pixel of a film's first frame goes: AllTracker (MIT, github.com/aharley/alltracker; fetched once into ~/.cache/maquette). An Nvidia or AMD card, a Mac's, else the processor (slow: ten minutes and more a view).
  track.py FILM OUT.npz X,Y,W,H [sSCALE]      the film ends as it begins, so it is followed from both ends
Its memory goes with the square of the pixels: s.5 fits 6 GB. A card that is short of it may return nonsense without a word: what cannot be so is done again."""
import sys, time, subprocess, os, json, numpy as np, torch
R = os.path.expanduser('~/.cache/maquette/alltracker'); REV = 'main'
if not os.path.exists(R + '/nets'): subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/aharley/alltracker', R], check=True)
if not os.path.exists(R + '/alltracker.pth'): torch.hub.download_url_to_file('https://huggingface.co/aharley/alltracker/resolve/main/alltracker.pth', R + '/alltracker.pth')
sys.path.insert(0, R); import cv2
DEV = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
if DEV != 'cuda': torch.Tensor.cuda = lambda s, *a, **k: s.to(DEV)
from nets.alltracker import Net
film, out, box, *a = sys.argv[1:]; x, y, w, h = map(int, box.split(',')); K = float(a[0][1:]) if a else .6 if DEV == 'cuda' else .45; cap = cv2.VideoCapture(film); V = []
while True:
    ok, f = cap.read()
    if not ok: break
    f = f[y:y + h, x:x + w, ::-1]; V.append(cv2.resize(f, (round(w * K / 8) * 8, round(h * K / 8) * 8), interpolation=cv2.INTER_AREA))
V = np.stack(V); net = Net(16); net.load_state_dict(torch.load(R + '/alltracker.pth', map_location='cpu')['model']); net.to(DEV).eval(); [p.requires_grad_(False) for p in net.parameters()]
def once(V):
    t = time.time(); X = torch.from_numpy(V.copy()).permute(0, 3, 1, 2)[None].float()
    with torch.no_grad(): f, c, _, _ = net.forward_sliding(X, iters=4, sw=None, is_training=False)
    f, c = f[0, :, :, ::2, ::2].numpy(), (c[0, :, 0] * c[0, :, 1])[:, ::2, ::2].numpy(); bad = sum(not np.isfinite(g).all() or np.percentile(np.abs(g), 99) > .8 * max(V.shape[1:3]) for g in f); mv = np.percentile(np.abs(f[0]), 99); print(f'TRACK {len(V)} frames {V.shape[2]}x{V.shape[1]} in {time.time() - t:.0f} s on {DEV}, sure {np.nanmean(c):.0%}', flush=True); return f.astype(np.float16), c.astype(np.float16), bad + (not mv < 1.5)
def go(V):
    best = None
    for _ in range(4):
        try: r = once(V)
        except RuntimeError as e:
            if 'memory' in str(e): raise
            continue
        best = r if best is None or r[2] < best[2] else best
        if not best[2]: return best[:2]
    if best is None: sys.exit('the tracker failed four times')
    print('NOTE the tracks are faulty after four tries: less memory (s.4)?'); return best[:2]
F, C = go(V); F2, C2 = go(V[::-1]); np.savez(out, flow=F, conf=C, flow2=F2[::-1], conf2=C2[::-1], size=V.shape[1:3], full=(h, w), box=[x, y, w, h])
