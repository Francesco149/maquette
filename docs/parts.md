# Many characters from the parts of one

Once a character is finished and rigged, she can be taken apart into items (face, hair, ears, tops, skirts, shoes) that fit any character of her kind. After that a new character is a small text file: which items, which colours, which figure. Putting her together takes about 15 seconds and no AI; only a part nobody has yet has to be modelled, and that is one part instead of a whole character.

This is newer than the rest and has been used by us only. Work on copies.

## 1. Take a character apart

`RUN` is the folder of a finished character (after `./mq.sh rig`), `LIB` a folder of your choice. `CUTS.py` says which of her parts make which item:

```python
KIND = 'chibi'                                            # or 'full': only characters of one kind share items
ITEMS = {
    'face/anna': ['face', 'eye.*', 'iris.*', 'lash_*', 'brow.*', 'mouth*', 'teeth*', 'tongue'],
    'ears/human': ['ear.*'],
    'hair/bob': ['hair_*'],
    'top/jacket': ['jacket', 'sleeve.*', 'collar'],
    'bottom/skirt': ['skirt'],
    'shoes/boots': ['boot.*', 'sole.*'],
}
```

```sh
cd kit
blender -b --disable-autoexec -P mq/cut.py -- frame RUN CUTS.py LIB      # her body becomes the frame everything of this kind is fitted to: once a kind
blender -b --disable-autoexec -P mq/cut.py -- items RUN CUTS.py LIB      # her items; the same line for every further character
```

The head of `kit/mq/cut.py` has the rest: pieces that must stay stiff, which layer lies on which, a default bend.

A bow, a badge, a bag with its flap and the parcel in it are solid: whatever figure is under them, they keep their shape and go with one place. A part modelled for the kit says so by its words (`on:hips`, `on:PART`, see `kit/RIG.md`): pieces with the same word that touch are one solid thing. What lies on a solid thing by its own word (`over:BOARD`) is part of it, and none turns by more than the cloth round it does. A bow cut from a sleeve that is not worn is tied round the bare limb with a band of its own. All of that is `kit/mq/fasten.py`.

## 2. Write a look

A folder with a `look.json`:

```json
{
 "frame": "chibi",
 "wear": ["face/anna", "ears/human", "hair/bob", "top/jacket", "bottom/skirt", "shoes/boots"],
 "face": {"preset": "gentle", "iris": "#5a86d8", "marks": ["freckles"]},
 "build": {"preset": "curvy", "height": 1.05},
 "tint": {"hair": "#6f86c9", "bottom/skirt": "#7a2f4d"},
 "cage": {"hair/bob": {"crown": {"wide": 1.06}}}
}
```

```sh
blender -b --disable-autoexec -P mq/wear.py -- LOOK_FOLDER LIB
```

It writes `out/model.blend` and `out/model.glb` there and says in one line what it had to do (cloth pushed off her skin, hair pressed under a hat) and whether her head came out round. Then she is a character like any other: `./mq.sh rig`, the clips, the delivery.

| In the file | Does | All of it |
|---|---|---|
| `build` | her figure: named presets, or height, weight, muscle, bust and more by number; clothes follow | `python3 mq/figure.py` |
| `face` | other proportions, eye colour, brows, painted marks on a face that is there | `python3 mq/visage.py` |
| `cage` | bends one piece by named handles (crown, eyes, jaw; waist, hem, cuffs), for hair that makes an egg of a head or a coat that is too tight | head of `mq/cage.py` |
| `size` | a hat larger or smaller: a helmet cut for thinner hair presses other hair flat and squeezes the head | head of `mq/wear.py` |
| `tint`, `skin`, `without` | colours by slot, item or part; parts left out | head of `mq/wear.py` |

A face that is boxy or hollow at three quarters is mended once, when it is cut out of its model: a `JAW` in the cuts file (head of `mq/jaw.py`).

Look at her in poses before you trust her (`out/look_rig.jpg` after the rig). Most new combinations need nothing; when one does, it is usually a `cage` line.

## Finding controls

From `kit/`, **`python3 mq/catalogue.py ROOT`** lists every item, default, range, meaning and old spelling. Give it a built library, or the directory containing `parts/KIND/SLOT/NAME/model.py` and `cuts/*.py` (literal `KIND`, `ITEMS`, `param` declarations). Nothing is executed.

- `"params": {"dress/coat": {"length": 0.8}}` picks a modelled variant. Build with those settings in the part workspace's `params.json`; take into the library as `dress/coat@length=0.8` (multiple pairs: sorted by key, comma-separated). Rebuild the base after changing declarations. Use one spelling per control.
- `"shape": {"hair/bob": {"length": 1.3, "volume": 0.9, "reverse": 1}}` works even on cut hair, no rebuild. Scalar body sliders can share this object. Garments can take sleeve reach, puff, ease or hem moves. These are small adjustments before your hand-written cage; prefer a part's own `params` if available. Try one end at a time: combinations need looking at.
- `tint` still takes plain colours, part patterns and null exceptions. For more than one colour use e.g. `"hair": {"base": "#272343", "left": "#e38f96", "inner": "#5c3767", "tips": "#eab361", "start": 0.6}` (her left, inward-facing surfaces, then a fade starting six tenths down). Or `"skirt": {"base": "#253155", "stripe": "#6689be", "scale": 0.04, "trim": "#ffeaaa", "width": 0.012}` (horizontal stripe spacing and bottom band depth, in frame heights). Height spans the whole selection: target a skirt rather than a whole outfit for its hem. For a left/right split the marked mirror halves get independent texture space. Unmarked overlaps still share a colour. Trim follows a level line, not a scalloped edge.

## 3. Model a part that is missing

[kit/PART.md](../kit/PART.md) is written for the agent: one hairstyle or garment, made straight on the frame, with its lengths and volumes as named numbers so that it serves more than one character. Expect 15 to 50 minutes. Then:

```sh
blender -b --disable-autoexec -P mq/cut.py -- take WORKSPACE chibi hair/twin_tails LIB
```

## Known limits

- Hair that was made under a hat has no crown of its own; without the hat a bare scalp shows, and `wear.py` says so. Model a `hair_top/...` for it once. Under a hat that hides less than the one it was made with (a table on her head, a folded towel) the crown comes along by itself: `SCALP bare under ...` is what was measured.
- An arm that comes out from behind her back passes once through a long tail of hair lying there.
- Arms straight up are the hardest test for stiff clothes such as armour.
