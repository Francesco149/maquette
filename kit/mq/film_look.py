# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless"]
# ///
"""What a video model makes of her body (./mq.sh film-look).   film_look.py CAMS.json OUT.jpg hands=FILM limbs=FILM
One picture a film, at full size: the first cell is her as built, the others are the same girl as somebody draws her who has seen a million of them. Where her skin shows: how wide the drawn arm is above the wrist, at its narrowest and across the hand."""
import sys, json, cv2, numpy as np
J = {v['name']: v for v in json.load(open(sys.argv[1]))['views']}; out = sys.argv[2]
for a in sys.argv[3:]:
    n, f = a.split('=', 1); cap = cv2.VideoCapture(f); V = []
    while True:
        ok, x = cap.read()
        if not ok: break
        V.append(x)
    b = J['front']['box']; s = J['side']['box']; T = len(V); X = np.stack([cv2.resize(x, (200, 112), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for x in V]); blur = np.r_[0, np.abs(np.diff(X, axis=0)).mean(1)]; blur = np.convolve(np.pad(blur, 2, mode='edge'), np.ones(5) / 5, 'valid'); d = np.abs(X - X[0]).mean(1); pick = [0]
    while len(pick) < 8: k = int((d / (1 + blur)).argmax()); pick.append(k); d = np.minimum(d, np.abs(X - X[k]).mean(1))      # the poses least like each other, and not the blur between them
    pick.sort()
    W = b[2]; C = [np.hstack([V[t][b[1]:b[1] + b[3], b[0]:b[0] + W], V[t][s[1]:s[1] + s[3], s[0]:s[0] + s[2]]]) for t in pick]
    if n == 'hands': c = J['face']['box']; C = [V[t][c[1]:c[1] + c[3], c[0]:c[0] + c[2]] for t in pick]      # close to, where the hands are
    for x, t in zip(C, pick): cv2.putText(x, 'as built' if t == 0 else f'{t}', (10, 36), 0, 1.1, (40, 40, 200), 2, cv2.LINE_AA)
    cols = 4; g = np.vstack([np.hstack(C[i:i + cols]) for i in range(0, 8, cols)]); k = min(1., 3200 / g.shape[1]); p = out.replace('.jpg', f'_{n}.jpg'); cv2.imwrite(p, cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90]); print(p)
