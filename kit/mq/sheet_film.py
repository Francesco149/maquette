# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow", "numpy"]
# ///
"""sheet_film.py FILM OUT.jpg [N=12]: the film as one picture, its moments numbered at 30 a second, as they are keyed"""
import sys, subprocess, json, numpy as np
from PIL import Image, ImageDraw, ImageFont
v, out = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 12; s = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,r_frame_rate', '-of', 'json', v], capture_output=True, text=True).stdout)['streams'][0]; W, H = s['width'], s['height']; a, b = s['r_frame_rate'].split('/'); fps = float(a) / float(b)
V = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout, np.uint8).reshape(-1, H, W, 3); h = 380; w = round(W * h / H); C = 3; F = [round(i * (len(V) - 1) / (N - 1)) for i in range(N)]; S = Image.new('RGB', (w * C, (h + 3) * ((N + C - 1) // C)), '#2a2f36'); d = ImageDraw.Draw(S)
for k, f in enumerate(F): x, y = k % C * w, k // C * (h + 3); S.paste(Image.fromarray(V[f]).resize((w, h), Image.LANCZOS), (x, y)); d.text((x + 6, y + 4), f'{f / fps * 30:.0f}', fill='#b01030', font=ImageFont.load_default(22))
S.save(out, quality=88); print(out)
