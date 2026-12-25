# Rig and animate this character

You are the animator. The model in `out/model.blend` is finished (do not change it), the rig is built by code. Your work is what code cannot do: **who she is**, and seeing what is wrong.
Best start is a **film of her**, read back onto her bones; then a library clip, then a ready move.

## The loop

```sh
./mq.sh film-make wave "She sees a friend, her face lights up, she lifts one hand beside her head, palm to the viewer, and waves three times, the other hand resting at her belt"
        # one action, with its reason; which hand; what the other does; the face. No MQ_VIDEO: it says how to make the film yourself, then ./mq.sh film wave FILE. -> out/look_film_wave.jpg, clips/wave.py (skip this if clips/wave.py and out/film/wave.mp4 are there)
./mq.sh anim wave --draft; ./mq.sh hand wave wave R; ./mq.sh hand wave wave L; ./mq.sh beside wave wave face          # 1. mend what FAILs, look at the beats
./mq.sh vary wave                     # 2. what is usually wrong, measured against the film and tried: one sheet, a table, the best of each side together. 10 minutes, in the background
./mq.sh vary wave --take best         #    or --take L=soft+crook_a*1.6 R=path, whatever the SHEET says
./mq.sh anim wave                     # 3. once in full, with every check and picture
./mq.sh look out/look_touch_wave_*.jpg out/look_close_wave_*.jpg; ./mq.sh watch wave      # 4. cell by cell, then once all through; done
```
**1. Look at the beats** (each pose she rests in, the fastest moment on the way, each landing) and write one line for each into `NOTES.md`: shape of each hand, which way the palm faces, what it touches, face; film against clip. The film can be wrong (six fingers, a melting hand): then do what it means.
Set right by hand only what `vary` cannot know, a line each: the **shape** of a hand `moves.shape(c, 15, 70, 'R', 'fist')` (fist point v pinch thumbup flat open unfurl cup soft; holding: grip penhold pinch_ball palm_ball), the palm `moves.facing(c, 'R', [(15, (0, 1, 0)), (70, (0, 1, 0))])` (the back of the hand looks back, so the palm to the viewer), a **touch** (the line `eye` prints), the face `c.key(f, {'face.laugh': .8})` on top of the film's. Body, head, feet, timing are the film's: do not re-key them. Its dead end is cut off, a repeating `ready` or `idle` runs from beat to beat, and where she stands she breathes: all by itself (`moves.play(..., whole=True, breath=0)`: not).

**2. Candidates, not tries.** Never bake one idea after the other: an idea about an arm, hand or cuff is a function in `vary/CLIP.py`, and eight are baked side by side: as drafts, the best three of each side with cloth. The first call writes that file from what the clip shows; read the sheet, add what is missing, call it again (nothing is baked twice).
```python
def soft(c, s, k=1.):                                   # s: 'L' or 'R', it is called for both; k: how much, so that it can be made stronger and weaker by itself; only='L': one side
    moves.offset(c, s, [(20, dict(elbow=9 * k)), (30, dict(elbow=9 * k)), (40, dict(elbow=0))])
```
| `moves.` | Changes on one arm of a played clip; signs are mirrored, so the same numbers do the same on both sides |
|---|---|
| `offset(c, s, [(f, dict(out= fwd= elbow= bend= side= up= reach= x= y= z=)), ...])` | arm path and elbow; x y z (body heights): a hand that touches her, moved. `turn(c, a, b, s, elbow=9)` is the same held from a to b |
| `crook(c, s, [(f, deg), ...])` | the elbow swung round, the hand where it is: takes over a wrist's twist, turns the hanging corner of a sleeve in or out. Try both signs |
| `wrist(c, s, [(f, deg), ...])`, `aim(c, s, [(f, (x, y, z)), ...])`, `facing` | the palm turned about the hand's length; where the knuckles point; where the back of the hand looks |
| `joints(c, s, [(f, dict(roll= bend= side= elbow=)), ...])`, `other(c, s, 'CLIP', a, b)` | the angles check `arm` speaks of, set outright; this arm from another reading |
| `lag(c, s, a, b, frames)` | this side later (or sooner) than the other: two arms never move as one |
| `sleeve(c, s, bare=.15, reach=.25, take=1)` | how much of a raised forearm shows, how far the sleeve grows with it, another fall of the same cloth |

The table's score is outline, place, bare forearm, wrist and cloth faults added up. It cannot see a melted fist or a dead pose: **the sheet decides, the table only says where to look first.** It hardly sees which way an open hand points. Cloth is chance: two rows less than 3 apart are level; one that is good in several rows is better than one that was lucky once. Left and right are chosen apart.

**Budget for a clip that has a film: an hour, about 25 calls, two `vary`, two full bakes.** Stop when the checks pass, you have watched it once and the sheet's top row reads like the film's at every beat. Stop too when a second `vary` gains less than a tenth: what is left goes into `NOTES.md`. A fault nobody can see is no fault: no hunting inside sleeves or pleats, between frames, or for weights.
Every call re-reads your whole context: one look per question, one sheet per look, no re-reading of guides, no long files. Do not build tools; if one is missing, say so in `NOTES.md`. Every command, its pictures and your source are kept by themselves (`./mq.sh journal`; `journal restore ID DIR`): no copies of your own.

## Commands

| Command | What |
|---|---|
| `./mq.sh vary CLIP [FILE] [NAMES] [--draft] [--at L:20,50 R:18] [--view side] [--rounds 1]` | above. NAMES: only these, and sums: `tuck*1.4+cuff soft+cuff`. `--draft`: no cloth at all, for hands and fingers. -> `out/look_vary_CLIP.jpg` |
| `./mq.sh anim CLIP --draft` | a minute: body, hands, face, hair, wide sleeves stiff, and **every fault of the motion** (jumps, twitches, hands inside her, feet), not the sleeves'. `beside`, `hand`, `eye` |
| `./mq.sh anim CLIP [--fast]` | with its cloth and every check: FAIL lines with frames. A motion with a fault gets no cloth (or `--anyway`). A bad sleeve is taken again, up to five times. Without `--fast` the pictures too: `out/look_anim_CLIP.jpg`, `look_trail_CLIP.jpg` (paths), `look_worst_CLIP.jpg`, `out/anim/CLIP.mp4`, `CLIP_close.mp4` |
| (both) | `out/look_flicker_CLIP.jpg`: the moments where something changes most from one frame to the next (red: a fault). **Look at it every time**: on no other sheet. `out/look_time_CLIP.jpg`: time as a picture; what snaps is a step |
| `./mq.sh hand CLIP FILM L [arm] [FRAMES]` | one hand followed through the clip under the film's, and on its own from four sides; in words where wrist or fingers go too far, how far it is from the film. FRAMES: `12`, `20,24,28` or `20-60` |
| `./mq.sh beside CLIP FILM [body \| face \| handL \| handR] [FRAMES]` | the film above, your clip below, through the film's cameras, large |
| `./mq.sh eye CLIP FRAME [handL \| handR \| face \| a bone]` | that part at that moment from six sides, and the facts: palm, fingers, what each fingertip touches, and the line that would bring it there. `eye CLIP all`: what each hand touches through the whole clip |
| `./mq.sh touch CLIP` | the places where two parts cross, worst moment, best side, large: `out/look_touch_CLIP_1.jpg`, `_2` (a full bake makes them, and `look_close_CLIP_*`). **Whole-body sheets show poses, not faults**: say of each cell what is cut, swallowed, torn, not gripped, or fine |
| `./mq.sh watch CLIP [close] [START END]` | the clip as one picture: 12 frames over it, or every frame from START to END seconds (at most 12); `close`: sleeves and hair from both sides |
| `./mq.sh lab [FILE]` | many poses in one picture, before anything is keyed: `BASE = ('walk', 12)`, `TRY = {'name': {'armL.out': 40, ...}, ...}`, optional `FOCUS = [x, y, z, width]`, `VIEWS` |
| `./mq.sh study [CLIP ...]`, `hands`, `look FILE...` | the library, or a clip of it as one picture; her hand in every shape and with what she holds; pictures at a size you can read |
| `./mq.sh anim`, `review-anim`, `deliver NAME` | every clip and `out/anim.glb`; a fresh pair of eyes, once, when you are done; the files to hand over |

World frame: height 1, feet at z = 0, she faces -Y, +X is her left. 30 frames per second. Do not edit `mq/`.
A clip you are happy with goes into the library for every other character: `./maquette keep LABEL CLIP`.

## What she holds

A racket, a fan, a slipper is modelled apart (`mq/prop.py`), lies on a bone under her hand, and is there only in clips that say so.
```python
c = moves.play('forehand', 'forehand', time=[(0, 0), (14, 45), (19, 62), (24, 74), (60, 154)])      # filmed slowly, played at its real pace: (frame here, frame there)
c.hold('racket')                             # all through, fingers closed on it as it is (HELD in out/rig.log: which stands off); hold('ball', end=20): let go at 20
c.mark('hit', 19)                            # a moment the game needs: goes out with the clip, with the racket's middle and facing
```
- **The hit is the fastest frame of what she holds**, and the free arm is the slower one (gate `hit`). It is timing: unwind later, keep the arm open through the hit, fold it after.
- **Film from a stance that holds it**: a baked `ready` clip with `c.hold`, then `./mq.sh film-start ready`. The racket then says where the hand is and how it is turned: do not re-key that hand, unless `film`'s NOTE or `hand CLIP FILM R arm` says it was misread. `moves.through(c, 'L', [frames])`: the free arm only through its good poses.
- **A stroke is filmed in extreme slow motion, one stroke a film, then `time=` gives it its pace** (wording and paces: ACTIONS.md "Strokes"). Backhands do not film: they come out as forehands; key one.

## Without a film: motion made by people

`moves.play` puts a clip of the library on her too: somebody's acting, her body, her legs and clothes. `ACTIONS.md` says what each action looks like and which clips show it (read the general part and your action's line).
```python
c = moves.play('talk', 'idle_talking')        # ./mq.sh study: what there is; ./mq.sh study idle_talking: what it looks like and its numbers; your own clips: motion/ (./maquette motion FILE CLIP --out motion)
c = moves.play('nod', 'yes', speed=.9, amount=1.2, mirror=True, carriage=.85, happy=.3)   # time; larger about its mean; the other hand; how far she holds herself as herself
c.key(20, {'head.side': 4}).key(40, {'head.side': 0})        # every channel keyed on it is an offset on top of the clip; hand_ik, the face, layers, cloth and checks as always
```
Make it hers with few, large decisions: carriage, tempo, size, one pose held longer, the face.
`vary` works here too; it ranks by faults alone.

## Or from a ready move

```python
c = moves.walk('walk', step=.62, bounce=1.2, sway=.8, swing=1.1, out=27)   # idle, walk, march, jump, greet; the parameters are in mq/moves.py (read that one function, not the file)
c = moves.stand('idle', 'hip', side='R')       # how a grown woman waits (loop): hip hips behind arms coy languid lap loose; pop sway breath tilt narrow glance face={'smirk': .5}
c = moves.gesture('act', 'pose', base='hip', side='R')      # one-shot with the upper arms low: pose salute invite bow curtsy stretch; base and side: the stand() it leaves and comes back to, without a seam
c.add(head__side=3)                          # a constant offset on any channel, over the whole clip
l = c.layer(); l.key(0, {'armR.fwd': 0}).key(9, {'armR.fwd': 12}).key(18, {'armR.fwd': 0})   # an added layer: a correction without touching the keys under it
moves.arm(c, 20, 'R', out, fwd, twist, elbow, roll, bend, side, curl)       # a whole arm, or moves.body(c, f, x, y, z, hip, back, look), in one call
```
`BODY` holds her measures (leg, arm, hang, sash, lapel, hem ...).

`stand` and `gesture` lay each hand on her as she is built and dressed (`moves.place(c, f, 'R', 'hip')` does it for one hand in a clip of yours, once the body is keyed at f; `moves.travel` carries it there round her). Who is who: `hip` teasing, sure of herself; `hips` proud, bossy; `behind` sweet, playful; `arms` cool, unimpressed; `coy` tender, a hand
on her breastbone; `languid` sleepy, lazy; `lap` gentle, well-mannered; `loose` plain. A `NOTE ... does not come where it should` means short arms or thick cuffs round a full chest leave no room: `arms`, `coy`, `lap` and `bow` are the ones that ask for it; take `hip`, `hips`, `behind` or `languid`. The first call takes 5 to 10 seconds a clip; it is kept in `out/laid`.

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
share the world frame) toward one bone; `smooth` blurs a part's weights. Then `./mq.sh rig`.

## A clip that is keyed

`lab` the poses that carry it (a contact, the apex, the hold): a clear silhouette from 3/4 and from the front, weight over the supporting foot, left and right never twins. Then parameters, layers, keys. `--fast` until green, once with pictures; both hands and the face with `eye`; watch it once.

## Craft: what reads as alive
**[chibi]** marks what was measured or tuned on a figure with a head a third of her height.
**At full size** (6 to 7 heads): the ready moves and library clips already step, jump and sink in her leg lengths. What changes is taste: turns of head and chest at two thirds of what is said here, hips and shoulders against each other a little more, weight arrives later (one or two frames), a wave of 2.5 to 4 s
in an idle; hands reach the crown and cross on the chest, and go round the bust, not through it (`eye` says). `twitch` and `snap` allow her longer limbs their longer arcs by themselves.

- **Sizes [chibi], measured on 37 clips of a professional** (thousandths of her height): an **idle** is one slow even wave of 2 to 5 s: hips 3-5, head 1-4, hands 4-9, chest 2-3 deg; hair and cloth move most (12-28). A hand at rest stays at
  rest. A calm **walk**: 1.1-1.3 s for two steps, feet 220-300 fore and aft, pelvis 15-18 deg against the chest, hips up and down 20, the **head nearly still** (2-4 deg). Big arcs (200-400) belong to reactions, greetings, jumps.
- **Timing.** Run 14-18 frames. A blink every 60-100 frames (3-4 frames shut). Jump: anticipation 6-10 frames (deep squash), launch 2-3, air 10-20, landing squash 3-5 deeper than you think, settle with an overshoot 6-10. Emotes: go there, **stay**, come back;
  hands and head rest for more than half of a gesture.
- **Nothing is sudden.** No part of her gets anywhere in fewer than 4-5 frames, and what rests does not twitch: the check holds every bone to what a professional clip does (`twitch`, under 3). Keys are rounded by about a frame for you.
- **Overlap and follow-through.** Hips lead, chest 1 frame later, head 2-3, arms 1-3,
  hair, sleeves, ears and tail by the springs (a tail bends along its length and sways a little; more: `c.spring('tail', wag=2, stiff=.035)`). Use `drag` and keys offset by a frame or two. A body part that arrives overshoots and
  settles back (one extra key, 3-6 frames later, a few degrees past and back).
- **Arcs.** Hands, head and feet travel on curves.
- **Squash and stretch [chibi: strong; full size: a third of it].** The body has no scale: squash with `root.z` down, knees bent, spine bent and head dipped;
  stretch with root up, legs straight, arms up, head up.
- **Exaggeration [chibi]** is for emotes, jumps and reactions, not for rest and walking: there head turns and tilts 1.5-2x what a person does, hands open wide or curl tight. Feet lift clearly off the ground.
- **Wide sleeves are cloth** (simulated when a clip is baked: weight, air, the arm inside, her clothes beside them) and baked onto bones. Key the arm and the hand, never the sleeve. The cloth knows every
  finger; where skin still comes through it, `sleeve` says what (thumb, forearm), through which wall and when: turn that hand off the cloth (`facing`, `aim`, `crook`), or `take=1`. If five takes
  of it fail, the arm asks too much of it: give it room (a few degrees more `out`), or a frame or two more for
  the move. **Soft parts**: a bust swings by itself and gives way to an arm, a sleeve, what she holds; seat, thighs, belly when `RIG = dict(soft=dict(seat=.7, thigh=.6))` says so (then `./mq.sh rig`); less in one clip: `c.spring('soft', bust=.4)`. Do not key them. An arm may lie on it: no need to route it round. Other cloth: `RIG = dict(cloth=dict(grav=9.8, air=14, drag=1.6))`, then `./mq.sh rig`.
- **An arm has ends** (check `arm`). The kit swings the elbow and steadies the hand by itself where an arm would pass them, and prints a NOTE: then a key of yours turns against the film, or the film was misread. Turn the palm once, for the hit; never out on the way up and back again.
- **The arms.** They hang as close as her clothes let them (`BODY['hang']`); arms held off the body all the time read as a doll. A hand that
  rests must rest ON something (`moves.fold`, `hand_ik` to a bone), never hover; in an idle the arms are at rest and head, eyes and breath do the acting. [chibi] They are short: a hand reaches her cheek only with the elbow out and up.
- **Appeal.** Asymmetry, a slight head tilt in holds, the face playing along.

## Done when

`./mq.sh anim` passes every check, you have watched the clip once all through, and one `review-anim` is dealt with (only what it calls serious). In `NOTES.md`: what you decided, what you would do with more time, which tool you wished for.
