# Rig and animate this character

You are the animator. The model in `out/model.blend` is finished (do not change it), the rig is built by code, and every clip starts
from a **ready move** (`mq/moves.py`) that already fits her legs, shoes, skirt and sleeves and passes the checks. Your work is what code
cannot do: **who she is.** Timing, poses, hands, gaze, face; appealing, alive, never stiff. Mostly she is a chibi (head about a third
of her height; a grown woman of 6 to 7 heads: "At full size" below): bigger, bouncier and snappier than a real person, with clear poses and soft follow-through.

## Spend your time where it counts

Every call re-reads your whole context: at 120k tokens that is 25 seconds before you write a word, and a nine-hour run was mostly that.
- **Stay small.** One look per question, one sheet per look. Do not re-read guides, notes or sources you have read. Do not print long files.
- **Do not build tools.** The commands below cover what earlier runs wrote by hand (pose sheets, clearances, exports, readbacks, reels). If
  one is missing, say so in `NOTES.md` and go on.
- **A fault nobody can see is no fault.** The checks look from eight sides. Do not hunt for hidden crossings inside sleeves or pleats,
  between frames or at half frames, and never repaint weights for them.
- **Judge poses before motion**, early: eight candidates in one `lab` picture cost one call, a re-timed clip costs ten.
- **Watch a clip once when you think it is done**, not after every change; after a change look at the frames it touched.
- Stop when the checks pass, you have watched it once all through, and you would not be embarrassed by it. Polish notes go to `NOTES.md`.

## Commands

| Command | What |
|---|---|
| `./mq.sh study [CLIP ...]` | the library; or a clip as one picture (twelve moments, three views, speed over time) and its sizes |
| `./mq.sh anim CLIP --draft` | half a minute: body, hands, face and hair, wide sleeves stiff, no checks. **Work on hands and face with this**, look with `beside` and `eye` |
| `./mq.sh anim CLIP --fast` | with wide sleeves 3 to 10 minutes: the clip with its cloth, and every check; prints FAIL lines with frames, and notes |
| `./mq.sh anim CLIP` | 1 min: the same, and the pictures: `out/look_anim_CLIP.jpg` (12 frames; 3/4, front, side, then close up from both sides and dead ahead: look at the sleeves and hands there), `out/look_trail_CLIP.jpg` (paths), `out/look_worst_CLIP.jpg`, `out/anim/CLIP.mp4`, `CLIP_close.mp4` |
| (both) | `out/look_flicker_CLIP.jpg`: the moments where cloth, hair or a patch of colour changes most from one frame to the next: five frames in a row each, close to, the place ringed (red: a fault), then the middle three over each other in red, green and blue (a broad fringe is a jump). **Look at it every time**: a flicker of one frame is the first thing a player sees and on no other sheet. `out/look_time_CLIP.jpg`: time as a picture, a strip of pixels through head, hands and feet frame after frame with their speed under it: what snaps is a step and a red bar; good motion is even humps |
| `./mq.sh lab [FILE]` | 10 s: many candidate poses in one picture, from a frame of a clip. The file (default `lab.py`): `BASE = ('walk', 12)`, `TRY = {'name': {'armL.out': 40, ...}, ...}`, optional `FOCUS = [x, y, z, width]`, `VIEWS` |
| `./mq.sh watch CLIP [START END]` | the clip as ONE picture (3/4, front, side in each cell): 12 frames spread over it, or every frame from START to END seconds (at most 12). `watch CLIP close START END`: the same close to, from both sides, for sleeves and hair. Never attach video frames one by one |
| `./mq.sh eye CLIP FRAME [handL \| handR \| face \| a bone]` | **your magnifying glass**: that part at that moment, large, from six sides (`out/look_eye_CLIP.jpg`), and the facts: which way the palm faces, how far each finger is bent, what every fingertip touches or how far it is from the nearest thing, and the line that would bring it there. `eye CLIP all`: what each hand touches through the whole clip |
| `./mq.sh beside CLIP FILM [body \| face \| handL \| handR] [FRAMES]` | the film above, your clip below, through the film's own cameras, large; a hand or the face followed in both. FRAMES: `12`, `20,24,28` or `20-60` |
| `./mq.sh hand CLIP FILM L [arm] [FRAMES]` | **one hand followed through the whole clip**, 5 s: `look_hand_CLIP_L.jpg` the film above, yours below, through every camera that sees it; `look_round_CLIP_L.jpg` the same moments on your hand alone, from its palm, its back, the thumb's edge, the fingertips; and in words, over every frame: where the wrist bends or twists further than a wrist goes, where hand or finger snap, how far it is from the film, how wide arm and hand are drawn in both. `arm`: the forearm. FRAMES as above |
| `./mq.sh hands` | her hand in every named shape, from four sides, with what she holds; in words how close it closes, LOOK where it does not. `hands arm`: the bare arm |
| `./mq.sh look FILE...` | still pictures at a size you can read: shown to you, or a path to open with your own picture tool |
| `./mq.sh anim` | every clip side by side, then `out/anim.glb` |
| `./mq.sh review-anim` | a fresh pair of eyes. Once, when you are done |
| `./mq.sh deliver NAME` | `out/play/`: GLB for any viewer (read back and compared), Blender file on one timeline, reel |
| `./mq.sh rig` | only if a weight picture shows a fault (`RIG` below); usually never |

World frame: height 1, feet at z = 0, she faces -Y, +X is her left. Frames at 30 per second. Do not edit `mq/`.

## Start from a film of her

A video model acts it out on her, seen by three cameras at once (front, side, her face close to), and the kit reads the film back onto her bones: every pixel of the first frame is a known point of her body, so where the points go is how she moves.
```sh
./mq.sh film-make wave "She sees a friend, her face lights up, she lifts one hand beside her head, palm to the viewer, and waves three times, the other hand resting at her belt"
        # one action, with its reason; which hand; what the other does; what the face does. Not right? MQ_SEED=n, or other words. No MQ_VIDEO: it says how to make the film yourself, then ./mq.sh film wave FILE
        # -> out/look_film_wave.jpg the film; motion/wave.clip.gz body, arms, feet and face; clips/wave.py, which plays it
./mq.sh anim wave --draft && ./mq.sh beside wave wave && ./mq.sh hand wave wave R && ./mq.sh hand wave wave L
```
Body, head, feet, timing and face come out close to the film by themselves. Do not re-key them: **what is left is small, and only your eyes find it.** Go through the clip beat by beat (each pose it rests in, and the way there) and answer for each, from `hand ... L`, `R` (first all through, then eight frames in a row over every fast stretch and every landing), `beside ... face` and `eye`, never from a whole-body sheet:

| Ask | In the film | In the clip | If not the same |
|---|---|---|---|
| Each hand: its shape? | a fist, flat, a pinch ... | every finger and the thumb | `moves.shape(c, 15, 70, 'R', 'fist')`: fist point v pinch thumbup flat open unfurl cup soft; holding: grip penhold (a racket) pinch_ball palm_ball |
| Which way does the palm face? | | | `moves.facing(c, 'R', [(15, (0, 1, 0)), (70, (0, 1, 0))])`: the back of the hand looks back, so the palm to the viewer; a small change: `moves.turn(c, 15, 70, 'R', side=10, bend=5)` |
| What does it touch, and does it really? | hair, cheek, sash, the other hand, nothing | `eye` says touches, or how far off | the `moves.turn(... x= y= z=)` line `eye` prints; a hand that rests lies ON something |
| Does anything go through anything, or stand off it? | | fingers in hair, hand in sleeve | a few thousandths of x y z |
| Sleeves, skirt, hair? | they follow the film by themselves | | `c.spring('free')`: simulated instead, if the film's cloth does something hers cannot |
| Eyes, brows, mouth? | | | `c.key(f, {'face.laugh': .8})`: an offset on top of the film's |
Write the table's answers for the beats into `NOTES.md` before you change anything: what you have not looked at close to, you have not checked. The film can be wrong (six fingers, an arm too long, a hand that melts): then do what it means, not what it shows.
A clip you are happy with goes into the library for every other character: `./maquette keep LABEL CLIP`.

## What she holds

A racket, a fan, a slipper is modelled apart (`racket()` or `hold()` in model.py, see `mq/prop.py`), lies on a bone of its own under her hand, and is there only in clips that say so.
```python
c = moves.play('forehand', 'forehand', time=[(0, 0), (14, 45), (19, 62), (24, 74), (60, 154)])      # filmed slowly, played at its real pace: (frame here, frame there)
c.hold('racket')                             # all through, fingers closed on it; hold('ball', end=20): let go at 20
c.mark('hit', 19)                            # a moment the game needs: name, frame, the racket's middle and the way its first side looks go out with the clip
```
- **Film from a stance that holds it**: a baked `ready` clip with `c.hold`, then `./mq.sh film-start ready`. Its two sides get two colours nothing else of her has, the cameras stand further off and on the side of that hand; the film's text says what it is by itself. The racket then says where the hand is and how it is turned: do not re-key that hand.
- **Fast things are filmed slowly**: begin the text with "Extreme slow motion:" and "the single stroke lasts the whole shot", describe wind-up, stroke, end and way back with left and right; then `time=` gives it its pace: a stroke's fast part 4 to 6 frames, the wind-up 10 to 14, the end held 6 to 10, home in 20 to 25.
- `held` in the checks: it goes through nothing of her, and her fingers lie on it.

## Or from motion made by people

`moves.play` puts a clip of the library on her too: somebody's acting, her body, her legs and clothes. `ACTIONS.md` says what each action looks like and which clips show it (read the general part and your action's line).
```python
c = moves.play('talk', 'idle_talking')        # ./mq.sh study: what there is; ./mq.sh study idle_talking: what it looks like and its numbers; your own clips: motion/ (./maquette motion FILE CLIP --out motion)
c = moves.play('nod', 'yes', speed=.9, amount=1.2, mirror=True, carriage=.85, happy=.3)   # time; larger about its mean; the other hand; how far she holds herself as herself
c.key(20, {'head.side': 4}).key(40, {'head.side': 0})        # every channel keyed on it is an offset on top of the clip; hand_ik, the face, layers, cloth and checks as always
```
Make it hers with few, large decisions: the carriage, the tempo, how big, one pose held longer, the face. Do not re-key what the clip already does well.

## Or from a ready move

```python
c = moves.walk('walk', step=.62, bounce=1.2, sway=.8, swing=1.1, out=27)   # idle, walk, march, jump, greet; the parameters are in mq/moves.py (read that one function, not the file)
c.add(head__side=3)                          # a constant offset on any channel, over the whole clip
l = c.layer(); l.key(0, {'armR.fwd': 0}).key(9, {'armR.fwd': 12}).key(18, {'armR.fwd': 0})   # an added layer: a correction without touching the keys under it
c.key(14, {'face.happy': .6})                # or key over it: a key on the same frame replaces the one there
moves.arm(c, 20, 'R', out, fwd, twist, elbow, roll, bend, side, curl)       # a whole arm, or moves.body(c, f, x, y, z, hip, back, look), in one call
```
A move of your own: the same channels from nothing, feet by `c.plant` (below). `BODY` holds her measures (leg, arm, hang, sash, lapel, hem ...).

## Channels (degrees unless said; a channel you never key stays at the rest pose)

| Channel | Meaning |
|---|---|
| `root.x .y .z` | offset of the whole body (z down for a squash, up for a hop). Clip `travel` adds walking distance per cycle |
| `hips. spine. chest. upperChest. neck. head.` + `bend side turn` | bend: forward (+) / back; side: top leans to her left (+); turn: faces her left (+) |
| `armL.out`, `armL.fwd`, `armL.twist` | where the upper arm points: out = raised sideways (0 hanging, 90 level, 180 up), fwd = raised forward (negative: back). Rest is about out 45 |
| `elbowL` | bend (0 straight, 140 fully folded); `forearmL.twist` |
| `handL.bend .side` | wrist toward the palm (+) / to the thumb side |
| `fingersL.curl .spread`, `thumbL.curl`, `indexL.curl` ... `littleL.curl` | degrees a joint; relaxed is 20-35, from 85 her own fist. Never leave hands flat and stiff; for a clear shape use `moves.shape` |
| `shoulderL.up .fwd` | the collarbone: shrugs and reaches |
| `legL.out .fwd .twist`, `kneeL`, `footL` (toes up +), `toesL` | the leg like the arm: fwd = thigh raised forward |
| `handL.x .y .z .w` | with `clip.hand_ik('L', 'head')`: put the hand at an offset from a bone (head, chest, hips...) with weight w (0..1). Use it for touching: cheeks, mouth, a wave by the face, hands on hips |
| `face.laugh`, `face.blink` ... | 0..1, to mix. Mouth: `aa ih ou ee oh smile smileopen laugh grin smirk frown upset wavy growl shout gasp sob cry`. Lids: `blink blinkLeft blinkRight eyeJoy eyeHalf eyeAngry eyeSad eyeFlat eyeWide eyeShock`, with `irisSmall` for a fright. Brows: `browUpLeft browUpRight browDownLeft browDownRight browAngry browSad`. Gaze: `lookUp lookDown lookLeft lookRight`. Whole faces: `happy angry sad relaxed surprised deadpan` |
| `shapeL.fist` ... | 0..1, the hand's named shapes (`moves.shape` keys them) |
`R` in place of `L` for the right side: every channel exists for both sides.

```python
c = Clip('walk', 24, loop=True, travel=(0, -.32, 0))      # name, frames, loop, distance per cycle
c.key(0, {'legL.fwd': 24, 'kneeL': 4, 'root.z': -.014})    # frame, channels; ease='auto' (default), 'linear', 'hold', 'fast', 'slow'
c.plant('L', 0, 17, at=(0, -.09), strike=20, off=36, roll=(3, 5))   # the foot stands there from frame 0 to 17: lands on the heel, rolls over the toes; swings and hip height are solved
c.stand(); c.air(12, 27)                                   # both feet down all clip; off the ground (the keyed legs) from 12 to 27
c.drag = {'head': 2, 'armL': 1}                            # these channel groups follow 2 / 1 frames late: overlap
c.spring('hair', stiff=.05, damp=.1, grav=1., limit=35)    # optional: hair, skirt (wide sleeves are cloth, below)
ANIM = dict(arm_pad=.004)                                  # optional, whole file: extra clearance for the arms
RIG = dict(paint=[('kosode', (.08, .01, .55), .03, 'leftUpperArm', .6)], smooth={'kosode': 8}, classes={})
```
`RIG['paint']` pulls the weights inside a sphere (you read the position off `look_weights.jpg` and the pose pictures, which
share the world frame) toward one bone; `smooth` blurs a part's weights. Run `./mq.sh rig` after a change.

## The order

1. **Look** at the ready move (`look_anim_CLIP.jpg` is already there) next to `ref/`. Write three lines in `NOTES.md`: who she is, what this clip
   should say about her, and the two or three things you will change.
2. **Pose.** `lab` the poses that carry the clip (a contact, the apex, the gesture, the hold). A clear silhouette from 3/4 AND from the front,
   weight over the supporting foot, left and right never twins, hands alive.
3. **Key** it: parameters first, then layers, then keys. `--fast` until green, then once with pictures.
4. **Look close**: the table above for every beat, both hands and the face. Then watch it once, window by window. Fix what you see. Paths in `look_trail` should be arcs, dots close where it eases, wide where it is fast.
5. **Review** once, fix what is serious, stop.

## Craft: what reads as alive (chibi, 30 fps)
**At full size** (6 to 7 heads): the ready moves and library clips already step, jump and sink in her leg lengths. What changes is taste: turns of head and chest at two thirds of what is said here, hips and shoulders against each other a little more, weight arrives later (one or two frames), a wave of 2.5 to 4 s
in an idle; hands reach the crown and cross on the chest, and go round the bust, not through it (`eye` says). `twitch` and `snap` allow her longer limbs their longer arcs by themselves.

- **Sizes, measured on 37 clips of a professional chibi** (thousandths of her height): an **idle** is one slow even wave of 2 to 5 s: hips 3-5, head 1-4, hands 4-9, chest 2-3 deg; hair and cloth move most (12-28). A hand at rest stays at
  rest. A calm **walk**: 1.1-1.3 s for two steps, feet 220-300 fore and aft, pelvis 15-18 deg against the chest, hips up and down 20, the **head nearly still** (2-4 deg). Big arcs (200-400) belong to reactions, greetings, jumps.
- **Timing.** Run 14-18 frames. A blink every 60-100 frames (3-4 frames shut). Jump: anticipation 6-10 frames (deep squash), launch 2-3, air 10-20, landing squash 3-5 deeper than you think, settle with an overshoot 6-10. Emotes: go there, **stay**, come back;
  hands and head rest for more than half of a gesture (breath and cloth keep it alive).
- **Nothing is sudden.** No part of her gets anywhere in fewer than 4-5 frames, and what rests does not twitch: the check holds every bone to what a professional clip does (`twitch`, under 3). Keys are rounded by about a frame for you.
- **Overlap and follow-through.** Nothing starts or stops together. Hips lead, chest 1 frame later, head 2-3, arms 1-3,
  hair and sleeves by the springs. Use `drag` and keys offset by a frame or two. A body part that arrives overshoots and
  settles back (one extra key, 3-6 frames later, a few degrees past and back).
- **Arcs.** Hands, head and feet travel on curves: add a breakdown key off the straight line.
- **Squash and stretch.** The body has no scale: squash with `root.z` down, knees bent, spine bent and head dipped;
  stretch with root up, legs straight, arms up, head up.
- **Exaggeration for chibi** is for emotes, jumps and reactions, not for rest and walking: there head turns and tilts 1.5-2x what a person does, hands open wide or curl tight. Feet lift clearly off the ground.
- **Walks.** `walk` is the everyday one; `march` is big and proud: arms wide, knees high. Pick the one that is her.
- **Wide sleeves are cloth** (simulated when a clip is baked: weight, air, the arm inside, her clothes beside them) and baked onto bones. Key the arm and the hand, never the sleeve. A sleeve a check finds
  fault with is taken again by itself, up to five times (`out/anim/CLIP.takes.json`). If it still fails, the arm asks too much of it: give it room (a few degrees more `out`), or a frame or two more for
  the move. **Soft parts** (bust, seat, thighs, belly) swing by themselves when `RIG = dict(soft=dict(bust=1., seat=.7, thigh=.6))` says so (then `./mq.sh rig`); less in one clip: `c.spring('soft', bust=.4)`. Do not key them. Heavier, lighter, stiller cloth: `RIG = dict(cloth=dict(grav=9.8, air=14, drag=1.6))`, then `./mq.sh rig`.
- **The arms.** They hang as close as her clothes let them (`BODY['hang']`); arms held off the body all the time read as a doll. A hand that
  rests must rest ON something (`moves.fold`, `hand_ik` to a bone), never hover; in an idle the arms are at rest and head, eyes and breath do the acting (a hand held up reads as a pose). They are short: a hand reaches her cheek only with the elbow out and up.
- **Contacts.** Feet are planned (`plant`), not keyed: never tune leg angles to make a foot stand still.
- **Appeal.** Asymmetry, a slight head tilt in holds, the face playing along (`face.happy` in a cheerful walk, blinks).

## Done when

`./mq.sh anim` passes every check, you have watched every clip once all through, and the review's serious points are fixed. In `NOTES.md`:
what you decided, what you would do with more time, which tool you wished for.
