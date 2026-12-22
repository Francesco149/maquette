# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow"]
# ///
"""Pictures side by side as one: sheet.py OUT --cols N --size WxH [--bg #rrggbb] [--font N] [LABEL=]FILE ...
Each picture is fitted into its cell (never enlarged past it); a label goes under it. --rows N instead of --cols N."""
import argparse, math, os, sys
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('files', nargs='+'); ap.add_argument('--cols', type=int); ap.add_argument('--rows', type=int); ap.add_argument('--size', default='400x400'); ap.add_argument('--bg', default='#8a9aab'); ap.add_argument('--fg', default='#ffffff'); ap.add_argument('--font', type=int, default=16); ap.add_argument('--gap', type=int, default=2); ap.add_argument('--crop', type=float, default=1., help='only the middle of each picture, this much of its width'); a = ap.parse_args()
W, H = (int(x) for x in a.size.split('x')); L = [f.split('=', 1) if '=' in os.path.basename(f) or ('=' in f and not os.path.exists(f)) else ('', f) for f in a.files]; n = len(L)
cols = a.cols or (math.ceil(n / a.rows) if a.rows else math.ceil(n ** .5)); rows = math.ceil(n / cols); th = a.font + 8 if any(t for t, _ in L) else 0; g = a.gap
def cell(p):
    im = Image.open(p).convert('RGBA'); c = round(im.width * (1 - a.crop) / 2); im = im.crop((c, 0, im.width - c, im.height)) if c else im; k = min(W / im.width, H / im.height)
    if k != 1: im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    return im
with ThreadPoolExecutor(8) as ex: ims = list(ex.map(lambda x: cell(x[1]), L))
S = Image.new('RGB', (cols * (W + 2 * g), rows * (H + th + 2 * g)), a.bg); d = ImageDraw.Draw(S); F = ImageFont.load_default(a.font)
for i, ((t, _), im) in enumerate(zip(L, ims)):
    x, y = (i % cols) * (W + 2 * g) + g, (i // cols) * (H + th + 2 * g) + g; S.paste(im, (x + (W - im.width) // 2, y + (H - im.height) // 2), im)
    if t: d.text((x + W / 2, y + H + 3), t, fill=a.fg, font=F, anchor='ma')
S.save(a.out, quality=90)
