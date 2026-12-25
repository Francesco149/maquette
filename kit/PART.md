# One new part on a frame

Not a whole character: one item (a crown, a hairstyle, a skirt) made straight on the frame everything else is fitted to, so there is nothing to fit afterwards and it goes with every look of its kind. World frame as always: height 1, feet at z = 0, she faces -Y, +X is HER LEFT.

Your workspace has `model.py` (yours, nothing but the new part), `frame.json` (the frame's measures) and the kit. `model.py` runs with every name of `mq/geom.py`, `mq/flesh.py`, `mq/paint.py` in place, and:

- `FRAME`: `FRAME['face']` (W, chin, H, ny), `FRAME['joints']`.
- `EGG`: the skull under all hair, a `Skull`: `EGG.at(az, el, lift)` is a point over it (az 0 front, 90 HER LEFT, 180 back; el 90 the top). The scalp lies just inside it. Hair stays at a lift of .003 or more. A chibi's hair ends 3.5 to 3.9 face heights over the chin and is about as wide as high; full size 2.8 to 3.0 (`mq/outline.py` measures, wear.py says HEAD ... round, an egg, pointed).
- `BODY`: her body as a `Part`, to make clothes on; it is not built. `drape(BODY, 'dress_skirt', levels, ...)` hangs cloth round trunk and legs at the air you give it (flesh.py), `shell(BODY, 'top_x', pick, off)` lays tight cloth on her skin (geom.py), `sleeve(...)` makes a wide one; `BODY.v`, `BODY.joints`, `BODY.arms` and `BODY.legs` (numbers of its points). The full-size body is not the same left and right: make each leg's stocking on its own leg, no mirror. Levels of `drape` lie close together where she is round (every .015 over bust and seat), or skin cuts through between two. Look at the finished clothes on several builds: `"build": "chubby"`, `"petite"`, `"mature"` in a look (mq/figure.py): cloth goes with the skin under it, so what lies cleanly on the frame lies on all of them.
- `param(name, default, lo, hi, 'what it does')`: **every number somebody may want to turn is one** (length, volume, how curly, how many locks, width, colours stay plain constants at the top). Build at the low and the high end of each once and look: nothing may break there.

Craft: `lock()` for blades of hair, three sizes, overlapping like tiles, no two parallel; a crown grows out of ONE whorl or parting and runs down into the hair that is there, its colours carried on where that hair's locks change colour. Thin soft lines, no thick black ones. Paint with `fill`, `grad`, `line`.
Names begin with the slot's word (`hair_top_*`), mirrored pairs end in `.L` and `.R`, and no name twice. Few triangles: a crown of a chibi under 1,500, a hairstyle under 5,000.
Look at every state from the front, three quarters, side and back, large, beside the finished characters. Silhouette first, then how it joins, then lines.
