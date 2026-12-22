# Rig and animate this character

You are the animator. The model in `out/model.blend` is finished (do not change it), the rig is built by code. Your work is what code cannot do: **who she is**, and seeing what is wrong.
Best start is a **film of her**: a video model acts the action out, the kit reads body, hands' places, cloth and face back onto her bones. Then a library clip, then a ready move.

## The loop

```sh
./mq.sh film-make wave "She sees a friend, her face lights up, she lifts one hand beside her head, palm to the viewer, and waves three times, the other hand resting at her belt"
        # one action, with its reason; which hand; what the other does; the face. No MQ_VIDEO: it says how to make the film yourself, then ./mq.sh film wave FILE. -> out/look_film_wave.jpg, clips/wave.py (skip this if clips/wave.py and out/film/wave.mp4 are there)
./mq.sh anim wave --draft; ./mq.sh hand wave wave R; ./mq.sh hand wave wave L; ./mq.sh beside wave wave face          # 1. look at the beats
./mq.sh vary wave                     # 2. what is usually wrong, measured against the film and tried: one sheet, a table, the best of each side put together. 10 to 40 minutes: run it in the background and look at nothing else meanwhile
./mq.sh vary wave --take best         #    or --take L=soft+crook_a*1.6 R=path, whatever the SHEET says
./mq.sh anim wave                     # 3. once in full, with every check and picture
./mq.sh watch wave                    # 4. once all through; then done
```
**1. Look at the beats** (each pose she rests in, the fastest moment on the way, each landing) and write one line for each into `NOTES.md`: shape of each hand, which way the palm faces, what it touches, face; film against clip. Never from a whole-body sheet. The film can be wrong (six fingers, a melting hand): then do what it means.
Set right by hand only what `vary` cannot know, a line each: the **shape** of a hand `moves.shape(c, 15, 70, 'R', 'fist')` (fist point v pinch thumbup flat open unfurl cup soft; holding: grip penhold pinch_ball palm_ball), the palm `moves.facing(c, 'R', [(15, (0, 1, 0)), (70, (0, 1, 0))])` (the back of the hand looks back, so the palm to the viewer), a **touch** (the line `eye` prints), the face `c.key(f, {'face.laugh': .8})` on top of the film's. Body, head, feet, timing are the film's: do not re-key them.

**2. Candidates, not tries.** Never bake one idea after the other: every idea about an arm, a hand, a cuff is a function in `vary/CLIP.py`, and eight are baked and drawn side by side in one go. The first call writes that file for you from what the clip shows; read the sheet, add what you see is missing, call it again (what is baked already is not baked twice).
```python
def soft(c, s, k=1.):                                   # s: 'L' or 'R', it is called for both; k: how much, so that it can be made stronger and weaker by itself; only='L': one side
    moves.offset(c, s, [(20, dict(elbow=9 * k)), (30, dict(elbow=9 * k)), (40, dict(elbow=0))])
```
| `moves.` | Changes on one arm of a played clip; signs are mirrored, so the same numbers do the same on both sides |
|---|---|
| `offset(c, s, [(f, dict(out= fwd= elbow= bend= side= up= reach= x= y= z=)), ...])` | arm path and elbow; x y z (body heights): a hand that touches her, moved. `turn(c, a, b, s, elbow=9)` is the same held from a to b |
| `crook(c, s, [(f, deg), ...])` | the elbow swung round, the hand where it is: takes over a wrist's twist, turns the hanging corner of a sleeve in or out. Try both signs |
| `wrist(c, s, [(f, deg), ...])`, `aim(c, s, [(f, (x, y, z)), ...])`, `facing` | the palm turned about the hand's length; where the knuckles point; where the back of the hand looks |
| `lag(c, s, a, b, frames)` | this side later (or sooner) than the other: two arms never move as one |
| `sleeve(c, s, bare=.15, reach=.25, take=1)` | how much of a raised forearm shows, how far the sleeve grows with it, another fall of the same cloth |

The table's score is outline, place, bare forearm, wrist and cloth faults added up. It cannot see a melted fist or a dead pose: **the sheet decides, the table only says where to look first.** It hardly sees which way an open hand points. Cloth is chance: two rows less than 3 apart are level; one that is good in several rows is better than one that was lucky once. Left and right are chosen apart.

**Budget for a clip that has a film: an hour, about 25 calls, two `vary`, two full bakes.** Stop when the checks pass, you have watched it once and the sheet's top row reads like the film's at every beat. Stop too when a second `vary` gains less than a tenth: what is left goes into `NOTES.md`. A fault nobody can see is no fault: no hunting inside sleeves or pleats, between frames, or for weights.
Every call re-reads your whole context: one look per question, one sheet per look, no re-reading of guides, no long files. Do not build tools; if one is missing, say so in `NOTES.md`. Every command, its pictures and your source at that moment are kept by themselves (`./mq.sh journal`; `journal restore ID DIR` brings a state back): no copies of your own.

## Commands

| Command | What |
|---|---|
| `./mq.sh vary CLIP [FILE] [NAMES] [--draft] [--at L:20,50 R:18] [--view side] [--rounds 1]` | above. NAMES: only these, and sums: `tuck*1.4+cuff soft+cuff`. `--draft`: no cloth, no checks, for hands and fingers. -> `out/look_vary_CLIP.jpg` |
| `./mq.sh anim CLIP --draft` | 1 to 3 minutes: body, hands, face and hair, wide sleeves stiff, no checks. Look with `beside`, `hand`, `eye` |
| `./mq.sh anim CLIP [--fast]` | with its cloth and every check: FAIL lines with frames. A sleeve with a fault is taken again by itself, up to five times. Without `--fast` the pictures too: `out/look_anim_CLIP.jpg`, `look_trail_CLIP.jpg` (paths), `look_worst_CLIP.jpg`, `out/anim/CLIP.mp4`, `CLIP_close.mp4` |
| (both) | `out/look_flicker_CLIP.jpg`: the moments where something changes most from one frame to the next (red: a fault). **Look at it every time**: on no other sheet. `out/look_time_CLIP.jpg`: time as a picture; what snaps is a step |
| `./mq.sh hand CLIP FILM L [arm] [FRAMES]` | one hand followed through the clip under the film's, and on its own from four sides; in words where wrist or fingers go too far, how far it is from the film. FRAMES: `12`, `20,24,28` or `20-60` |
| `./mq.sh beside CLIP FILM [body \| face \| handL \| handR] [FRAMES]` | the film above, your clip below, through the film's cameras, large |
| `./mq.sh eye CLIP FRAME [handL \| handR \| face \| a bone]` | that part at that moment from six sides, and the facts: palm, fingers, what each fingertip touches, and the line that would bring it there. `eye CLIP all`: what each hand touches through the whole clip |
| `./mq.sh watch CLIP [close] [START END]` | the clip as one picture: 12 frames over it, or every frame from START to END seconds (at most 12); `close`: sleeves and hair from both sides |
| `./mq.sh lab [FILE]` | many poses in one picture, before anything is keyed: `BASE = ('walk', 12)`, `TRY = {'name': {'armL.out': 40, ...}, ...}`, optional `FOCUS = [x, y, z, width]`, `VIEWS` |
| `./mq.sh study [CLIP ...]`, `hands`, `look FILE...` | the library, or a clip of it as one picture; her hand in every shape and with what she holds, LOOK where it does not close (`hands arm`: the bare arm); pictures at a size you can read |
| `./mq.sh anim`, `review-anim`, `deliver NAME` | every clip and `out/anim.glb`; a fresh pair of eyes, once, when you are done; the files to hand over |

World frame: height 1, feet at z = 0, she faces -Y, +X is her left. 30 frames per second. Do not edit `mq/`. "waiting for a Blender slot": other work shares this machine, your command goes on by itself. "NOT STARTED: only ... GB are free": make room, it is not your clip.
A clip you are happy with goes into the library for every other character: `./maquette keep LABEL CLIP`.

## Without a film: motion made by people

`moves.play` puts a clip of the library on her too: somebody's acting, her body, her legs and clothes. `ACTIONS.md` says what each action looks like and which clips show it (read the general part and your action's line).
```python
c = moves.play('talk', 'idle_talking')        # ./mq.sh study: what there is; ./mq.sh study idle_talking: what it looks like and its numbers; your own clips: motion/ (./maquette motion FILE CLIP --out motion)
c = moves.play('nod', 'yes', speed=.9, amount=1.2, mirror=True, carriage=.85, happy=.3)   # time; larger about its mean; the other hand; how far she holds herself as herself
c.key(20, {'head.side': 4}).key(40, {'head.side': 0})        # every channel keyed on it is an offset on top of the clip; hand_ik, the face, layers, cloth and checks as always
```
Make it hers with few, large decisions: the carriage, the tempo, how big, one pose held longer, the face. Do not re-key what the clip already does well.
Without a film `vary` still bakes, checks and draws candidates side by side; it ranks them by their faults alone.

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

## A clip that is keyed

`lab` the poses that carry it (a contact, the apex, the hold): a clear silhouette from 3/4 and from the front, weight over the supporting foot, left and right never twins. Then parameters, then layers, then keys. `--fast` until green, once with pictures, look at both hands and the face with `eye`, watch it once. Paths in `look_trail` are arcs: dots close where it eases, wide where it is fast.

## Craft: what reads as alive
**[chibi]** marks what was measured or tuned on a figure with a head a third of her height.
**At full size** (6 to 7 heads): the ready moves and library clips already step, jump and sink in her leg lengths. What changes is taste: turns of head and chest at two thirds of what is said here, hips and shoulders against each other a little more, weight arrives later (one or two frames), a wave of 2.5 to 4 s
in an idle; hands reach the crown and cross on the chest, and go round the bust, not through it (`eye` says). `twitch` and `snap` allow her longer limbs their longer arcs by themselves.

- **Sizes [chibi], measured on 37 clips of a professional** (thousandths of her height): an **idle** is one slow even wave of 2 to 5 s: hips 3-5, head 1-4, hands 4-9, chest 2-3 deg; hair and cloth move most (12-28). A hand at rest stays at
  rest. A calm **walk**: 1.1-1.3 s for two steps, feet 220-300 fore and aft, pelvis 15-18 deg against the chest, hips up and down 20, the **head nearly still** (2-4 deg). Big arcs (200-400) belong to reactions, greetings, jumps.
- **Timing.** Run 14-18 frames. A blink every 60-100 frames (3-4 frames shut). Jump: anticipation 6-10 frames (deep squash), launch 2-3, air 10-20, landing squash 3-5 deeper than you think, settle with an overshoot 6-10. Emotes: go there, **stay**, come back;
  hands and head rest for more than half of a gesture (breath and cloth keep it alive).
- **Nothing is sudden.** No part of her gets anywhere in fewer than 4-5 frames, and what rests does not twitch: the check holds every bone to what a professional clip does (`twitch`, under 3). Keys are rounded by about a frame for you.
- **Overlap and follow-through.** Nothing starts or stops together. Hips lead, chest 1 frame later, head 2-3, arms 1-3,
  hair and sleeves by the springs. Use `drag` and keys offset by a frame or two. A body part that arrives overshoots and
  settles back (one extra key, 3-6 frames later, a few degrees past and back).
- **Arcs.** Hands, head and feet travel on curves: add a breakdown key off the straight line.
- **Squash and stretch [chibi: strong; full size: a third of it].** The body has no scale: squash with `root.z` down, knees bent, spine bent and head dipped;
  stretch with root up, legs straight, arms up, head up.
- **Exaggeration [chibi]** is for emotes, jumps and reactions, not for rest and walking: there head turns and tilts 1.5-2x what a person does, hands open wide or curl tight. Feet lift clearly off the ground.
- **Walks.** `walk` is the everyday one; `march` is big and proud: arms wide, knees high. Pick the one that is her.
- **Wide sleeves are cloth** (simulated when a clip is baked: weight, air, the arm inside, her clothes beside them) and baked onto bones. Key the arm and the hand, never the sleeve. A sleeve a check finds
  fault with is taken again by itself, up to five times (`out/anim/CLIP.takes.json`). If it still fails, the arm asks too much of it: give it room (a few degrees more `out`), or a frame or two more for
  the move. **Soft parts** (bust, seat, thighs, belly) swing by themselves when `RIG = dict(soft=dict(bust=1., seat=.7, thigh=.6))` says so (then `./mq.sh rig`); less in one clip: `c.spring('soft', bust=.4)`. Do not key them. Heavier, lighter, stiller cloth: `RIG = dict(cloth=dict(grav=9.8, air=14, drag=1.6))`, then `./mq.sh rig`.
- **The arms.** They hang as close as her clothes let them (`BODY['hang']`); arms held off the body all the time read as a doll. A hand that
  rests must rest ON something (`moves.fold`, `hand_ik` to a bone), never hover; in an idle the arms are at rest and head, eyes and breath do the acting (a hand held up reads as a pose). [chibi] They are short: a hand reaches her cheek only with the elbow out and up.
- **Contacts.** Feet are planned (`plant`), not keyed: never tune leg angles to make a foot stand still.
- **Appeal.** Asymmetry, a slight head tilt in holds, the face playing along (`face.happy` in a cheerful walk, blinks).

## Done when

`./mq.sh anim` passes every check, you have watched the clip once all through, and one `review-anim` is dealt with (only what it calls serious). In `NOTES.md`: what you decided, what you would do with more time, which tool you wished for.
