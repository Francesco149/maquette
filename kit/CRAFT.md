# How anime game characters are built

Measured on professional chibi and full-size anime models, then put in our own words. Numbers are body heights unless
they say otherwise.

## The idea

An anime model is not a small realistic person with big eyes. It is **a drawing that survives being turned round**. Form
carries the silhouette and a few clean planes; the drawing (eyes, brows, mouth, lines) is separate flat pieces and
paint. Detail goes into outline and colour, never into bumps. If clay looks busy, it is wrong.

## The face in numbers

The face is an **open mask**: chin to hairline, ear to ear, no back of the head. Hair and neck hide its rim. Unit below:
half the face's width at the eye line; heights run from 0 at the chin to 1 at the middle of the eyes.

| On the middle line | Height | Behind the nose tip (chibi) | (full size) |
|---|---|---|---|
| chin | 0 | 0.25-0.30 | 0.40 |
| mouth | 0.3 | 0.08-0.18 | 0.15-0.20 |
| nose tip | 0.55-0.65 (up to 0.9 for low, narrow eyes) | 0 | 0 |
| eye line | 1.0 | 0.08-0.20 | 0.15-0.22 |
| forehead | 1.5-1.8 | **0.03-0.15: it comes forward again** | 0.10-0.30 |

- **The profile is a wedge, not an egg.** From the nose a nearly straight line falls back to the chin; above it the face
  dips at the eyes, then the forehead swells out again almost as far as the nose. No lips, no muzzle, no nostrils.
- **The profile is the middle line only.** Beside it the cheek is one nearly upright plane from cheekbone to mouth: 0.13 back at 0.2 of the width, 0.2 at 0.4, 0.3 at 0.6, then
  quickly round to the ear, about 1.0 back. A ball and a flat plate are the beginner's faults; a profile swept across the whole face is a wedge with a sliver for its far eye.
- **Three quarters wins over side.** A drawn side view puts the eye further back than a good skull allows. Never bend the skull to reach it (no `depth`, no `y()` of your own; `./mq.sh head` weighs the drawings and
  `FACE.reform` bends it): move plate and lash a little.
- The cheek is widest just below the eyes; from there one clean curve runs to a small chin.
- The nose is one small point, visible in profile and at three-quarter, invisible from the front. Paint at most a dot.
- `Face()` does all this. Trace `profile` from the side picture where it shows skin and `outline` from the front one; leave the rest to it. What is hers goes into `cheek` (fuller, hollower),
  `muzzle` (how wide nose or snout reach), `tuck` (slips in under the hair).

## Eyes: holes with flat plates behind them

- The opening is a real hole with two or three edge loops round it. The wall behind it belongs to the eye, not to the skin: `Expr` makes it (`socket.L`, lid to plate, ink above, shaded white below). The eye is a **nearly flat plate**
  about 0.05 behind it: white and iris painted on. Never a ball: a ball turns the iris sideways at three-quarter.
- The iris is taller than wide, cut off by the upper lid, close to the lower one. Dark rim, dark top, light bottom, one
  large highlight and one small one on the opposite side.
- **The upper lash is its own ribbon**, thick at the outer corner, floating just off the skin, sometimes with two or three
  points. The lower lash is a short thin line. The crease is a thin line above. This dark frame is most of an anime face's
  look: get its weight and angle right before anything else.
- Brows are ribbons floating 0.02-0.04 off the skin, so a game can draw them through the bangs.
- Make the iris a disc of its own in front of the white plate (`iris(...)`): the plate keeps the white and its shade,
  the disc the iris and its highlights, so the eye can look round.

## Mouth

Give `Expr` the closed mouth's line, `mouth=(z, half width)`: the kit cuts a slit with loops and a pocket into the face
there and paints its inside. No mouth patch and no mouth line painted on the skin. The muzzle stays smooth.

## Expressions: the face moves two ways, both from your one model

`EXPR = Expr(FACE, mouth=(z, half width))` once the face, lids, brows and irises exist (`mq/expr.py` says what it needs).
The kit then makes:
- **the blend-shape face** (close-ups, cutscenes): the skin round each eye closes over it, the lash, pen and crease strips
  ride the lid, brows lift and knit, the mouth takes shapes traced from drawn anime (ink, teeth and tongue are parts of their own), the iris slides. Shape keys with VRM 1.0 names: `blink`
  `blinkLeft` `blinkRight` `happy` `angry` `sad` `relaxed` `surprised` `aa` `ih` `ou` `ee` `oh` `lookUp/Down/Left/Right`, plus
  `deadpan` (half-shut, unimpressed), `swapOpen` (used only by the swap face), and the pieces to mix: mouths (`smile smileopen laugh grin smirk
  frown upset wavy growl shout gasp sob cry`), lids (`eyeJoy eyeHalf eyeAngry eyeSad eyeFlat eyeWide eyeShock`), `irisSmall`, brows (`browUpLeft` ... `browAngry browSad`).
- **the swap face** (everything else on a phone): a decal over each eye and the mouth whose cells are front views of the
  blend-shape face at each expression, baked by the kit; the game moves the decal's UVs to a cell. The lash strips hide in
  this mode, the iris still slides behind the open cell's see-through hole.
So the lid line matters most: `FACE.rim` (or `eye=`) must be the lip of the opening, since the lids close from it; a blunt
outer corner is fine. Tune a character with `close`, `arch` (the happy ^^), `jaw` (how large the mouth opens), `line_w` (its ink), `shapes` (mouths of her own) and `clear` (how far lash lines
stay off the moving skin). The kit keeps shut lids in front of the eye and lash lines in front of the skin; the `expr` gates
say where it still fails: red in `look_expr_clip.jpg` is a line or iris covered by what should be behind it. Judge
`look_expr.jpg` like the neutral face.

## Parts: what a human artist keeps apart, and why

Split where things **move apart, swap or have another material**; keep whole what **stretches together**.

- One connected skin: trunk, arms, legs. Cutting it at a shoulder or hip opens a gap in the first pose.
- Apart: face shell; each eye plate, iris, lash, brow; ears; each hand at the wrist or cuff; each garment; each shoe; belt, bow,
  tie, emblem; hair cap; back hair; **every lock that should swing by itself**; each accessory.
- Cloth is a surface of its own with thickness at its hem and a gap to the body (0.004-0.01); the body under it is a
  little thinner so it never pokes through. Tight cloth repeats the loops below it (`shell`); loose cloth has its own.
- Sleeves are wider than the arm and end in a visible opening. **A wide sleeve (kimono, robe, bell) is `sleeve(...)`**: flat cloth folded over the arm, sewn underneath, open along its whole
  outer edge, lined. The front picture is its pattern: trace the upper outline, the lower one and the open edge. If the side picture closes it into a small round cuff, the pictures disagree:
  believe the long edge in front (unless the design is a pouch), say so in `NOTES.md`. Only such a sleeve hangs and swings right later.
- Skirts are a level tube with 24-40 columns, an even number
  so pleats and later bones fall on edges.
- A pleat is a fold with two sharp edges and a hidden return, deep enough to cast its own shade in clay: 0.006-0.015 at the hem,
  closing to nothing at the waistband. Put an edge on each crest and each valley; a ring of 24 columns cannot carry ten pleats.
- A bow is loops, knot and tails as separate closed shapes; a hand has a thumb with its own ball and direction, set below and
  in front of the palm, not a fifth finger.
- Names say what and which side: `sleeve.L`, `hair_bang_2`, `skirt`. Symmetric things are made once and mirrored.

## Loops a rig needs

- Quads, running along and across the limb. Triangles only where they cannot be seen or bent.
- **Elbow, knee, wrist, ankle, finger: three rings or more**, close together, the middle one on the joint. Between joints,
  as few as the outline needs.
- Shoulder: the arm grows out of an opening in the trunk's grid, so loops circle the shoulder. Hips: the legs divide at
  a crotch strip, with a ring where the thigh folds.
- A-pose, arms 35-45 degrees down, fingers slightly apart, legs a little apart, feet flat.
- Even density: neighbouring faces of similar size. Long needles shade badly; tiny faces waste weights.

## Body

- Chibi: 2.5-3 heads tall; the head with hair is about 0.35-0.4 of the height. Neck thin and short, shoulders narrower
  than the head, hands and feet small and simple. Full size anime: 6-7 heads, legs at least half the height.
- Limbs are never straight pipes. In side view the thigh goes forwards, the shin goes back: a soft S. The forearm is fullest a third below the elbow.
- **The leg from the side is hardly ever drawn, so leave it to the kit**: `body(..., arm, None)`, or `dict(front=[(z, inner x, outer x), ...])` for the leg with what the front view shows of it, a slit's worth is enough; `thigh=` its half width halfway to the knee if nothing shows.
- The trunk tilts: chest forwards, waist in, hips back. Trace it in the side picture.

## Arm and hand

Leave them to the kit unless the design says otherwise: `BODY = body(..., arm=None, joints=..., heads=2.7)`, `HAND = hand('hand.L', BODY)`, `HAND.mirror()`, `skin([BODY, 'hand.*'], SKIN, hand=HAND)`. What they do, and what any arm of your own must do (two sessions with films went into it):
- **The forearm swells and tapers**: fullest a third below the elbow (a quarter thicker than the wrist on a chibi, half as thick again at full size), then one long taper. No waist at the elbow, no pipe.
- **The wrist is round**, on a chibi as deep as it is wide (0.030 of her height), at full size 0.85. A ribbon looks right from the front and wrong in every film.
- **The hand continues it**: the same ring of points and the same slope, a heel as deep as the wrist, the flare to the knuckles only after a third of the palm. A fist about twice as wide as the wrist, no more.
- **Knuckles step down toward the little finger**, whose edge turns under; index and middle are high. That corner decides whether a fist looks soft or like a box.
- The thumb grows out of a ball at the heel, below and in front of the palm. In a fist it lies across the first two fingers from outside.
- Wrist to middle fingertip: 0.08 of her height at 2.7 heads, 0.10 at 6.5; there the palm is longer, all of it narrower and flatter, the fingers a third slimmer.
- **Skin lines**: without a warm line where fingers and thumb touch, a fist is one pale lump. They belong on the sides of the fingers, so that they show when it closes; never dark. A wrist inside a wide sleeve blushes (`cuff=1`).
`check` measures wrist and forearm (`arm` in the report). After the rig, `./mq.sh hands` shows every shape and says LOOK where light shines through a fist or the thumb sits in a finger, `./mq.sh hands arm` the bare arm.

## A full-size body, slim to curvy

`task.json` says `"kind": "full"`: `Face(..., kind='full')`, `body(..., seg=32)`. Thousandths of her height for a grown woman of 6.5 to 7 heads; slim | very curvy:

| | Height | Half width | | Height | Half width |
|---|---|---|---|---|---|
| chin, eyes | 850, 900 | face 40-45 | hips (widest) | 510-530 | 80 \| 98 |
| neck | 825-850 | 17-20 | crotch | 470-480 | thighs meet |
| shoulder joint | 765 | 83 | thigh | 435 | 35 \| 48 |
| bust, highest point | 700 | stands out 25 \| 60 | knee, ankle | 268, 52 | 25-31, 16 |
| waist | 630 | 52 \| 61 | wrist, hand | hip height | hand 98 long |

- **Volumes, not a wavy tube.** Draw the trunk slim, then add what is soft: `bust(BODY, ...)` cuts loops of its own round each breast into the grid (both share the middle line: that is the cleavage), `swell(BODY, ...)` pushes seat, hips and belly out of it.
  A breast is a drop, not a ball: a long slope above, full and round below, the tip a little outward, the base inside the ribs' outline. Give the seat three rings between crotch and thigh, or its underside is a corner.
- **Thighs press together**: from the crotch a hand's width down the inner sides are 2 to 6 apart at rest, no gap to see. A sock or strap presses in: the skin just above it 2 to 4 wider than its edge.
- **Cloth hangs on a bust, it is not shrunk onto it**: `drape(BODY, name, levels)`. It spans the hollow between the breasts and falls from the highest point (`hang` .6 to .9 loose, .2 fitted, 0 a corset). `shell` is for socks, gloves and sleeves. Open jackets and wrapped skirts are
  `drape(..., edge=)`: lined, because one looks into them.
- **What clothes hide follows from what shows.** A turnaround in sleeves draws no upper arm: make it 1.05 to 1.35 times the forearm's thickest and 0.4 of the mid thigh (never under 0.36), the elbow 0.9 of the forearm. `body(arm=None)` does it; else `arm(..., thigh=radius halfway to the knee)`, kept when you shape the shoulder.
- **The budget** is 20,000 to 28,000 triangles: the body is most of what one sees (5,000 with hands), face as for a chibi, hair 4,000-7,000, clothes 6,000-10,000. Lash, iris and ink distances follow the face's size by themselves; so do the gates' tolerances.
- `look_upper.jpg` is head and trunk near to; judge the face in `look_face.jpg` and `look_expr.jpg`, never in the whole-body sheets.
- **Soft parts swing**: a bust by itself, by its size; the rest once the rig is told: `RIG = dict(soft=dict(seat=.7, thigh=.6, belly=.4))` in `clips.py`. `bust` and `swell(name='seat.L')` mark the places, `mark(BODY, 'thigh.L', root, tip, r)` any other.

## Let somebody else draw her

The reference shows her standing still, arms out. What it hides you guess, and after a day you no longer see a bad guess. `./mq.sh film-look` has a video model move her; `out/look_drawn_hands.jpg` and `_limbs.jpg` open with your model as built, and go on with
the same girl **drawn by somebody else**. Every place where she is drawn differently from how you built her is an opinion. Go through them one by one, in `NOTES.md`:

| Look at | Yours is wrong if |
|---|---|
| forearm, from wrist to elbow | the drawn one is clearly fuller, or widens toward the elbow and yours is a pipe. The most common fault |
| wrist, neck, ankle | yours pinches where the drawn one runs through |
| hand against face, open and as a fist | size or fingers differ in the same way in several cells |
| sleeve on a raised arm | it is drawn hanging from the wrist in a bell and yours could not (cut too short, too narrow, sealed) |
| skirt in a wide step or a bow, hair seen from the side | there is less cloth or hair than it takes; what comes into view underneath has not been modelled |
| shoulders with the arms up, the back when she bows | you have nothing there |

Change it when **both films, or several cells, say the same** and the reference does not contradict. The reference wins: the film may shorten a skirt or add a finger. One round, at most a second after big changes; it judges proportions, not details.

## Hair

- **A cap, a back mass, then strands.** The cap follows the skull a little larger; the bangs hang in front of the
  forehead with air behind them: they touch the head only at the root.
- Each strand is a closed blade with a ridge: thick at the root, widest at a third, ending in a point that curves. Flat cards
  look like paper from the side; sausages look like clay.
- Strands start from one whorl or parting and flow. **Rhythm: big, medium, small**; never evenly spaced, never the same
  length. Overlap them; let a few escape the silhouette.
- **Clean edges.** A lock's outer edge is one smooth curve or one crisp ridge; no lumps, steps or notches where it passes the
  shoulder or meets the next lock. Straight hair is a few broad sheets with sharp cut ends, not a row of equal tubes.
- A long lock falls plumb, and where she is in the way it lies on her, a hair's breadth off. Aslant in the air it floats: from the front it looks right, look from the side.
- Trace the tips: the gaps between bang tips are what people recognise.
- The inner side of long hair gets a darker, cooler colour.

## Paint

- Flat colours that a toon shader can light. No painted light and shade on skin beyond a blush and a soft shadow under the
  bangs; hair a gentle gradient to the tips; cloth flat with thin, darker fold and seam lines. A fold in skin is a `crease`, not a `line` (that tears at an armpit), one tone darker than the skin, and only where it folds as she stands.
- No dark shade and no crease line painted round an armhole or in an armpit: when she lifts the arm it is in the light, stretched, and reads as a tear.
- Shadows shift in hue (skin towards red, white towards lilac), never towards grey. **A cast shadow on skin (jaw on neck, hair on brow) is one step down from the skin's tone, never ink**, also where the front cannot look: at three-quarter one sees it.
  `check` holds bare skin against the drawn tones all the way round (red in `look_face.jpg`); a mark you mean there: `meant((x, y, z), r, 'why')`.
- Give pixels to what people look at: the eyes most, then the face, then emblems. Mirrored parts share their texture: paint both alike, or give one `own_uv = True`.

## Budget

About 10,000-16,000 triangles for a chibi (full size: above): face 700-1,500, hair 2,500-5,000, clothes 4,000-7,000, each hand about 500. Spend them on the
outline and on joints.
