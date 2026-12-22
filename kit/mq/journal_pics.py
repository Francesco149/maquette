# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow"]
# ///
"""journal_pics.py FOLDER: the copies journal.py laid there (.jpg) become webp, 1200 px wide at most. Started after a command, on its own, so nobody waits for it; what an earlier one left behind is taken along."""
import fcntl, glob, os, sys
from PIL import Image
D = sys.argv[1]; lock = open(D + '/.lock', 'a'); fcntl.flock(lock, fcntl.LOCK_EX); os.nice(10); Image.MAX_IMAGE_PIXELS = None
for f in sorted(glob.glob(D + '/*.jpg')):
    try:
        im = Image.open(f).convert('RGB'); k = min(1., 1200 / im.width, 4000 / im.height); t = f[:-4] + '.tmp'
        im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS).save(t, 'WEBP', quality=78, method=4); os.replace(t, f[:-4] + '.webp'); os.remove(f)
    except (OSError, ValueError): pass
