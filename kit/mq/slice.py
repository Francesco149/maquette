# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow", "numpy"]
# ///
"""Time as a picture: slice.py CLIP_FRAMES_DIR OUT TRACKS.json   (mq.sh anim, after the frames are drawn)
Each row follows one part of her (head, hands, feet, sleeve, hair) and lays the same strip of pixels through it side by side, frame after frame: left to right is time. A part at rest is a set of level
stripes, a move is a slope, and whatever snaps is a STEP, which no sheet of separate frames shows. Under each row its speed, red where it is more sudden than a professional clip ever is."""
import json, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
d, out, tr = sys.argv[1:4]; J = json.load(open(tr)); n = J['frames']; W = 1500; cw = max(3, W // n); L = 150; H = 110; G = 46; F = ImageFont.load_default(15); rows = J['rows']; S = Image.new('RGB', (L + cw * n + 10, len(rows) * (H + G + 14) + 24), '#2a2f36'); D = ImageDraw.Draw(S)
for k, r in enumerate(rows):
    y = k * (H + G + 14) + 6; D.text((6, y + 4), r['name'], fill='white', font=F); D.text((6, y + 24), f"worst {r['worst']:.1f}", fill='#ff7070' if r['worst'] > r['limit'] else '#a8d8b8', font=F); D.text((6, y + 42), f"(limit {r['limit']:.1f})", fill='#9aa5b1', font=F); top = max(max(r['speed']), 2.)
    for f in range(n):
        im = Image.open(f"{d}/{r['view']}_{f + 1:04d}.png").convert('RGB'); x, yy = r['at']; px, py = round(x * im.width), round(yy * im.height); s = im.crop((px - 12, py - H // 2, px + 13, py + H // 2)).resize((1, H), Image.BOX); S.paste(s.resize((cw, H)), (L + f * cw, y))      # a band wide enough that an edge which merely crosses it is a slope, not a step
        h = r['speed'][f] / top * (G - 6); D.rectangle((L + f * cw, y + H + G - 2 - h, L + f * cw + cw - 2, y + H + G - 2), fill='#ff5050' if r['jolt'][f] > r['limit'] else '#7fb8d8')
    D.text((L + 4, y + H + 2), f"speed, up to {max(r['speed']):.1f}", fill='#c8d2dc', font=ImageFont.load_default(12))
for f in range(0, n, 10): D.text((L + f * cw, S.height - 18), str(f + 1), fill='#9aa5b1', font=ImageFont.load_default(12))
S.save(out, quality=90)
