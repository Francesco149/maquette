# One new part on a frame

Not a whole character: one item (a crown, a hairstyle, a skirt) made straight on the frame everything else is fitted to, so there is nothing to fit afterwards and it goes with every look of its kind. World frame as always: height 1, feet at z = 0, she faces -Y, +X is HER LEFT.

Your workspace has `model.py` (yours, nothing but the new part), `frame.json` (the frame's measures) and the kit. `model.py` runs with every name of `mq/geom.py`, `mq/flesh.py`, `mq/paint.py` in place, and:

- `FRAME`: `FRAME['face']` (W, chin, H, ny), `FRAME['joints']`.
- `EGG`: the skull under all hair, a `Skull`: `EGG.at(az, el, lift)` is a point over it (az 0 front, 90 HER LEFT, 180 back; el 90 the top). The scalp lies just inside it. Hair stays at a lift of .003 or more.
- `param(name, default, lo, hi, 'what it does')`: **every number somebody may want to turn is one** (length, volume, how curly, how many locks, width, colours stay plain constants at the top). Build at the low and the high end of each once and look: nothing may break there.

Craft: `lock()` for blades of hair, three sizes, overlapping like tiles, no two parallel; a crown grows out of ONE whorl or parting and runs down into the hair that is there, its colours carried on where that hair's locks change colour. Thin soft lines, no thick black ones. Paint with `fill`, `grad`, `line`.
Names begin with the slot's word (`hair_top_*`), mirrored pairs end in `.L` and `.R`, and no name twice. Few triangles: a crown of a chibi under 1,500, a hairstyle under 5,000.
Look at every state from the front, three quarters, side and back, large, beside the finished characters. Silhouette first, then how it joins, then lines.
