# Model this character

You are the character artist. `ref/` holds the reference; you deliver `out/model.blend` and `out/model.glb`: a clean,
textured, game-ready anime character that holds up in a cutscene close-up and that a rigger can pick up tomorrow.
No rig, no animation. Read `CRAFT.md` before you start: it is how professional anime models are built, with numbers.

## How you work here

You write one file, `model.py`. It is the model's source: every build starts from nothing and runs it, so a change is an
edit, never a patch on a patch. You do not place vertices by eye and you do not guess coordinates: you **trace** them.

| Command | What |
|---|---|
| `./mq.sh zoom front x0 z0 x1 z1` | a crop with a labelled coordinate grid -> `out/zoom.png`. `--model` puts your model beside it |
| `./mq.sh probe front 0.72 0.70` | every colour edge along a level line, to a thousandth |
| `./mq.sh column front 0.05`, `./mq.sh outline side 0.5 1 12` | the same down a line; the silhouette's edges |
| `./mq.sh build` | about 5 s: a draft with quarter-size textures; tells you what is wrong in `model.py` |
| `./mq.sh check` | a minute or two: full build, pictures, every gate. `out/report.md` says which fail and **where** |
| `./mq.sh check --quick` | half of that, for steps 2 to 7: silhouette, form of the face, mesh, bend; views, face and clay to look at |
| `./mq.sh look FILE...` | still pictures at a size you can read (a wide sheet in pieces). A sheet is for the whole; a fault is seen in a picture of one place, asked one question: is this edge one curve, this grip closed, this neck clean? |
| `./mq.sh film-look` | a video model films your model as it stands, hands up, arms over the head: how somebody who has seen a million such girls draws yours. Go on meanwhile; run it again to see |
| `./mq.sh review` | a fresh pair of eyes on your pictures, once the gates pass. It numbers what it finds |
| `./mq.sh review --again` | after mending: another fresh pair looks only at those places, before and after, and closes them or not (5 minutes) |
| `./mq.sh done` | the faults still open |

Pictures are named `front side back q face_front face_q face_side`. Look at every picture you make, with `look`: reading its file name is not looking.
World frame: height 1, feet at z = 0, she faces -Y, +X is her left (the right side of the front picture).
The pictures and the world share one frame: what you read is what you type.
**Eyes, lashes, brows and mouth are traced in `face_front` and `face_side`** (`zoom face_front ...`, `probe face_front Z`; same coordinates, many times the pixels), never in the whole-body picture; `stamp(part, 'face_front')` takes an iris from there.

The building blocks are in `mq/geom.py` (read its docstrings), for a full-size body also `mq/flesh.py` (`bust swell mark drape`), and the paint in `mq/paint.py`: `Face body arm hand tube lock
Skull shell sleeve curve Part`, `fill skin poly line ellipse grad stamp cell`. They give you quads with the loops in the right places;
the shape is yours. Anything they cannot do, make yourself: `Part(name, verts, quads, uvs, mat)`, `.bend(fn)`,
`.nudge(at, move, radius)`. Do not edit `mq/`: the score runs on an untouched copy.

## Start from a finished character

If there is a `base/` folder, you do not model a person again: `start_from('NAME', drop=['hair_*', ...])` in `model.py` runs her whole source and
takes away the parts you list. You keep a body with proven joints, hands, shoes, a face with every expression, and all her helper functions.
- Look at `base/look_*.jpg` and the reference side by side and list: what stays, what is only reshaped (`PARTS['body'].bend(fn)`, `.nudge`), repainted
  (a later `fill`, `poly`, `line` goes on top), and what is new.
- New garments and hair go into `parts/10_dress.py`, `parts/20_hair.py` ...: run after `model.py`, in order, in one namespace.
- A new face is her face traced again: give `Face` the new outline and eyes in a part file, and drop the old one with its eyes, lashes and brows.

## Where the time goes

Earlier runs passed every gate after a third of their time and spent the rest polishing. A call re-reads your whole context (25 seconds at 120k tokens).
- Keep the context small: one look per question, no re-reading of guides or sources, no long prints.
- Build a part, look at it once from 3/4 in clay and once painted, go on. Come back only in step 9.
- What no picture and no pose shows is done when it is tidy. Do not test for hidden crossings beyond what `check` tells you.
- One review, then only `--again`, twice at most.

## The order (each step passes before the next: later parts hide earlier mistakes)

1. **Read.** Zoom through the whole reference. Write into `NOTES.md`: the list of parts you will make (CRAFT.md "Parts"),
   the landmarks with coordinates (chin, eye line, nose tip, eye corners, shoulder, elbow, wrist, waist, crotch, knee,
   ankle, hem), the palette from `probe`, and what the pictures do not show and how you decided it.
2. **Bald head.** Only `FACE = Face(...)`, eyes with their iris discs, lashes, brows, ears and `EXPR = Expr(FACE, mouth=...)`
   (CRAFT.md "Expressions"). Judge it before any hair exists: the last row of `look_face.jpg`
   is the bare head at 40 and 55 degrees and from below. Is it still her? The `face` gates must be clean except the line match, which needs the hair.
   Then **`./mq.sh head`** lays it over every turned drawing (`look_head.jpg`, worst first), says where the bald drawing is wider (`outline=`) and which drawings contradict each other, and prints `FACE.reform([...])`: that line goes right
   behind `FACE = Face(...)`, a second one adds to it, until it says `nothing to reform` or HELD. No hair before that. `task.json` has no `bald`, but there is a video model: `./mq.sh film-head` first, it turns the bald drawing.
3. **Body** with `joints` marked, bare, hands included (the kit's own arm, leg and hand: CRAFT.md "Arm and hand"; at full size also "A full-size body"). Look at `./mq.sh bare` -> `look_body.jpg` (bare from four sides, elbow and knee at 90 and 130) and `look_legs.jpg` (one leg, large: calf fullest just below the knee, its hollow soft, the thigh flowing out of the hip?), now and again
   when she is dressed: would she pass in a swimsuit? A sleeve slides back, a skirt swings open; what they hide follows from what the drawing shows of her (CRAFT.md).
4. **Clothes**, one part per garment, inside to outside. Check after each.
5. **Hair**: cap, back mass, then bangs, side locks, loose strands: big, medium, small. Then `./mq.sh head` again: `look_lean.jpg` lays the far outline at three quarters over the drawing. Crown and fringe round from front to side, never a corner cut off; a lock before the far cheek where one is drawn; `FACE.hair` is its line.
6. **Let somebody else draw her**: `./mq.sh film-look`, once clothes and hair stand and base colours are on; CRAFT.md "Let somebody else draw her" says how to read it. No video model set up: skip it, and say so in `NOTES.md`.
7. **Accessories**, each its own part.
8. **Paint**: flat base colours first, then traced regions and lines, then irises (most care of all), then soft gradients.
9. **Grind.** `check`, open every `out/look_*.jpg` (`look_detail.jpg`: hands and each ornament close up, also from behind;
   `look_hair.jpg`: the hair in clay all the way round; `look_expr.jpg`: every expression, both faces; `look_expr_clip.jpg`: where something pokes through), fix the largest error, again. Red is missing, blue is too
   much. When two fixes in a row gain nothing, the form is wrong, not the numbers: rebuild that part differently.
10. **Review.** When all gates pass, `./mq.sh review`; mend, `check`, `./mq.sh review --again`. A fault you mended is open until a reviewer closes it. Finished is `./mq.sh done` at 0, or a line in `NOTES.md` for each that stays:
   `fault 7: why`. "Mended" is no reason.

## What the pictures do not show

The views leave gaps: under the arms, beneath the hair, the inner side of a sleeve, the far side of an ornament, everything
between two angles. **Those places get an educated guess, made to the same standard as the rest.** Never a plain patch, a
crushed copy or a smooth shortcut because nobody can check it.

- Guess from what you know: how this garment is really cut, tied and layered; what the same ornament looks like where it is
  visible; which way the hair grows. Continue pleats, hems, trims and locks all the way round at the same spacing and depth.
- An ornament that shows only edge-on in a picture is still the whole ornament: build it once, properly, and place it.
- Guess what must be there, not new design: no extra fold, strap or emblem that a visible area contradicts.
- Look for things that hide against their own colour: a loose lock in front of the fringe has the same colour as the fringe
  and shows only as a thin line or a bump in another view. Compare the views for such parts before modelling.
- List every guess in `NOTES.md` under "Guessed": what, where, why, how sure. The user reads that list.

## When the reference is drawn

`brief` in `ref/task.json`, if there is one, is the user's word on the design. If the file says `"generated": true`, the pictures are drawings, not renders of one model. `front`, `side` and `back` are
measured; `look_*.png` (more angles, a bald head for the face under the hair, the original drawing) are only to look at; `face_q`, if there, is compared but no gate: another drawing, with its own idea of hair and ears. Eyes, mouth and far cheek should sit as it shows, hair never bends for its lines.
They disagree in small things: front wins for widths, side for depths (but three quarters for how the face turns: CRAFT.md), `look_original.png` for the character's expression.
**The outline belongs to the renderer: never paint it into skin.** A jaw line inked along the front silhouette is a black zigzag from below. Lines inside,
where pieces meet, are worth painting thinly. A gate that can only be met by copying a drawing mistake: say so in `NOTES.md`
and leave it.

## Rules

- A gate is a floor, not the goal. **Never win a gate by a trick**: no reference picture projected over bad geometry, no
  slivers added to fill a silhouette, no part split or renamed to dodge a check. Runs are scored afterwards from angles you
  never see and against checks you do not know about.
- **Folds, pleats, frills and layers are geometry**, with paint on top, never paint alone. `task.json` `folds` names the parts
  where the gate counts them.
- Ornaments sit **on** the cloth, with a small gap or a visible knot, whole from every side. Nothing half sunk in, no stray speck.
- `stamp` (projecting the reference) is for irises, emblems and prints only.
- The front picture cannot show you a bad face. Judge faces at three-quarter and in profile, in clay.
- If the pictures disagree with each other, front wins for widths, side for depths; write down what you chose.
- Stay in this folder. No downloads, no other models (`film-look` is the one exception), no image-to-3D.
- Finish with `NOTES.md`: the part list, what you decided, what is still weak, and which tool you wished for.
