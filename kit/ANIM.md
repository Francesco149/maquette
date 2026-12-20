# Rig and animate this character

You are the animator. The model in `out/model.blend` is finished (do not change it), the rig is built by code, and every clip starts
from a **ready move** (`mq/moves.py`) that already fits her legs, shoes, skirt and sleeves and passes the checks. Your work is what code
cannot do: **who she is.** Timing, poses, hands, gaze, face; appealing, alive, never stiff. The character is a chibi (head about a third
of her height): bigger, bouncier and snappier than a real person, with clear poses and soft follow-through.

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
| `./mq.sh anim CLIP --fast` | 20 s (a minute or two with wide sleeves): bake the clip and run every check; prints FAIL lines with frames, and notes |
| `./mq.sh anim CLIP` | 1 min: the same, and the pictures: `out/look_anim_CLIP.jpg` (12 frames; 3/4, front, side, then close up from both sides and dead ahead: look at the sleeves and hands there), `out/look_trail_CLIP.jpg` (paths), `out/look_worst_CLIP.jpg`, `out/anim/CLIP.mp4`, `CLIP_close.mp4` |
| (both) | `out/look_flicker_CLIP.jpg`: the moments where cloth, hair or a patch of colour changes most from one frame to the next: five frames in a row each, close to, the place ringed (red: a fault), then the middle three over each other in red, green and blue (a broad fringe is a jump). **Look at it every time**: a flicker of one frame is the first thing a player sees and on no other sheet. `out/look_time_CLIP.jpg`: time as a picture, a strip of pixels through head, hands and feet frame after frame with their speed under it: what snaps is a step and a red bar; good motion is even humps |
| `./mq.sh lab [FILE]` | 10 s: many candidate poses in one picture, from a frame of a clip. The file (default `lab.py`): `BASE = ('walk', 12)`, `TRY = {'name': {'armL.out': 40, ...}, ...}`, optional `FOCUS = [x, y, z, width]`, `VIEWS` |
| `./mq.sh watch CLIP [START END]` | the clip as ONE picture (3/4, front, side in each cell): 12 frames spread over it, or every frame from START to END seconds (at most 12). `watch CLIP close START END`: the same close to, from both sides, for sleeves and hair. Never attach video frames one by one |
| `./mq.sh look FILE...` | still pictures at a size you can read: shown to you, or a path to open with your own picture tool |
| `./mq.sh anim` | every clip side by side, then `out/anim.glb` |
| `./mq.sh review-anim` | a fresh pair of eyes. Once, when you are done |
| `./mq.sh deliver NAME` | `out/play/`: GLB for any viewer (read back and compared), Blender file on one timeline, reel |
| `./mq.sh rig` | only if a weight picture shows a fault (`RIG` below); usually never |

World frame: height 1, feet at z = 0, she faces -Y, +X is her left. Frames at 30 per second. Do not edit `mq/`.

## Start from motion made by people

`moves.play` puts a clip of the library on her: somebody's acting, her body, her legs and clothes. **This comes first; key from nothing only what the library does not have.** `ACTIONS.md` says what each action looks like and which clips show it (read the general part and your action's line).
```python
c = moves.play('talk', 'idle_talking')        # ./mq.sh study: what there is; ./mq.sh study idle_talking: what it looks like and its numbers; your own clips: motion/ (./maquette motion FILE CLIP --out motion)
c = moves.play('nod', 'yes', speed=.9, amount=1.2, mirror=True, carriage=.85, happy=.3)   # time; larger about its mean; the other hand; how far she holds herself as herself
c.key(20, {'head.side': 4}).key(40, {'head.side': 0})        # every channel keyed on it is an offset on top of the clip; hand_ik, the face, layers, cloth and checks as always
```
Make it hers with few, large decisions: the carriage, the tempo, how big, one pose held longer, the face. Do not re-key what the clip already does well.

## Or let her act it out first

What the library does not have is not invented: see it on her, then take it over. A video model is given her own first frame; `film.py` reads the film by comparison with renders of herself and writes the clip.
```sh
./mq.sh film-make wave "She sees a friend, smiles, lifts one hand beside her head, palm to the viewer, and waves slowly, the other hand resting at her belt"
        # out/film/wave.jpg: twenty moments, and every frame of the quickest second; wave.md: hands, head, back, eyes, mouth over time, and where they rest; clips/wave.py: a draft of the whole clip.
        # No MQ_VIDEO set: it says how to make the film yourself; ./mq.sh film FILE wave reads it
./mq.sh anim wave --fast && ./mq.sh film-beside wave wave      # her clip under the film, same camera, same moments: the test
```
Most drafts pass the checks as they are. What is left is yours:
- **Look at the film first.** A hand with six fingers is fine; an action you do not believe is not: make another (`MQ_SEED`). Ask for **one** action, with its reason ("she sees a friend"), which hand, what the other does.
- **The shape of a hand is not read**: `moves.shape(c, 15, 70, 'R', 'point')` (fist, point, v, flat, open, cup, soft), after the hands are keyed. Nor which way the palm faces: `moves.hand(c, f, 'R', .25, .15, roll=-40, side=10)` adds to the arm that goes with that place (try eight at once: `./mq.sh lab`).
- `not seen` in the `.md`: the hand was behind something; the draft goes straight from the last place to the next. Look at the picture and put it where it is.
- **Keep its rests.** Between two beats the same pose twice, nothing in between but breath. Delete keys that only follow the film's wobble.
- The film knows nothing of her rig, and its arms grow: where a check and the film disagree, the check wins.

A clip you are happy with goes into the library for every other character: `./maquette keep LABEL CLIP` (hands find the same places on her: mouth, belt, each other).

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
| `fingersL.curl .spread`, `thumbL.curl`, `indexL.curl` ... `littleL.curl` | degrees a joint; relaxed is 20-35, a fist 80-95. Never leave hands flat and stiff |
| `shoulderL.up .fwd` | the collarbone: shrugs and reaches |
| `legL.out .fwd .twist`, `kneeL`, `footL` (toes up +), `toesL` | the leg like the arm: fwd = thigh raised forward |
| `handL.x .y .z .w` | with `clip.hand_ik('L', 'head')`: put the hand at an offset from a bone (head, chest, hips...) with weight w (0..1). Use it for touching: cheeks, mouth, a wave by the face, hands on hips |
| `face.happy`, `face.blink` ... | 0..1, the face's expression keys: `aa ih ou ee oh happy angry sad relaxed surprised deadpan blink blinkLeft blinkRight lookUp lookDown lookLeft lookRight` |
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
4. **Watch** it once, window by window. Fix what you see. Paths in `look_trail` should be arcs, dots close where it eases, wide where it is fast.
5. **Review** once, fix what is serious, stop.

## Craft: what reads as alive (chibi, 30 fps)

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
  the move. Heavier, lighter, stiller cloth: `RIG = dict(cloth=dict(grav=9.8, air=14, drag=1.6))`, then `./mq.sh rig`.
- **The arms.** They hang as close as her clothes let them (`BODY['hang']`); arms held off the body all the time read as a doll. A hand that
  rests must rest ON something (`moves.fold`, `hand_ik` to a bone), never hover; in an idle the arms are at rest and head, eyes and breath do the acting (a hand held up reads as a pose). They are short: a hand reaches her cheek only with the elbow out and up.
- **Contacts.** Feet are planned (`plant`), not keyed: never tune leg angles to make a foot stand still.
- **Appeal.** Asymmetry, a slight head tilt in holds, the face playing along (`face.happy` in a cheerful walk, blinks).

## Done when

`./mq.sh anim` passes every check, you have watched every clip once all through, and the review's serious points are fixed. In `NOTES.md`:
what you decided, what you would do with more time, which tool you wished for.
