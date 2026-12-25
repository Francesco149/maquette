# Finish the rig of this character

You are the rigger. The model in `out/model.blend` is finished, code has given it bones and weights. Your work is what code cannot do: **look, and see what is left behind.** Every clip and every film is made on this rig: what is wrong here is wrong in all of them, and nobody after you will look at it.

## The loop (a round takes 2 to 3 minutes; ten rounds are normal)

```sh
./mq.sh rig                     # bones, weights, eleven test poses. Reads RIG in clips.py. -> out/rig_report.md
```
1. **Read `out/rig_report.md`**: the gates, what is wrong with its cure, and at the end what each part was taken for. Go through that list once against the pictures in `ref/`: a tail that is `cloth`, trousers that are a `skirt`, a nail that is not `on:hand.L` are wrong even where no gate says so.
2. **Look at `out/look_rig.jpg`** (eleven poses, three views), large, at `out/look_armpit.jpg` (both armholes close to, arms up, across, forward: skin, lining or a torn edge showing here shows in every clip) and at `out/look_weights.jpg` (red: all of that bone, blue: nothing). Close to:
   `./mq.sh poses arms_up,lunge '{"focus":[0,0,.5,.4],"views":{"front":[0,0],"back":[180,0],"side":[90,10]},"stiff":1}'` -> `out/look_rig_zoom.jpg` (focus: x, y, z, width; she is 1 high, her left is +x, front is -y; stiff: wide sleeves do not fall, seconds instead of minutes).
3. **Mend the cause, all you saw at once**, and go again. First words, then weights, then the model. A line for each into `NOTES.md`: what was wrong, what you did.

## RIG, in clips.py

```python
RIG = dict(classes={'tail_ribbon': 'on:tail', 'poncho': 'cloth'}, smooth={'poncho': 8}, paint=[('poncho', (.08, .01, .55), .03, 'leftUpperArm', .6)])
```
| Word | For | How it moves |
|---|---|---|
| `suit` | trousers, shorts, leggings, overalls, a shirt with its arms in one piece | each point with the limb it goes round; the skin under it goes along |
| `tight` | a skirt or dress that clings (knit dress, pencil skirt) | with the thighs under it, half and half between them; no columns, no swing |
| `cloth` | shirt, vest, robe, cape, sock | with the skin under it; on the trunk no arm moves it |
| `skirt` | one wall round both legs, loose | eight columns that clear the legs and swing |
| `sleeve` | cloth on one arm | tight: with the arm; wide: real cloth |
| `band` | belt, sash | stiff on her waist, holds what is tucked into it |
| `tail`, `tail:spine` | tail, long ear, the free end of a big bow or a scarf | a chain that swings, from where it is rooted; after the colon the bone, if the guess is wrong |
| `on:leftLowerArm`, `on:belt`, `on` | cuff, choker, knee pad, nail, buckle, pouch, board, helmet | stiff: on that bone, or with the spot of that part it touches; `on` alone finds the part |
| `over:suit`, `over` | trim, patch, thin strap, ribbon lying on something | bends with that part, point by point |
| `span` | hose, shoulder strap in the air | both ends held where they touch, the middle gives |
| `shoe` `head` `hair` | | stiff on the foot; stiff on the head; hangs from the head |

`smooth`: rounds of blur over a part's weights (4 to 16) where it tears or creases. `paint`: (part, place, radius, bone, how much): pulls the weights in that ball to a bone; for a patch, never for a whole part: that is a wrong word. `soft=dict(seat=.7, thigh=.6)`: what swings besides the bust (that by itself; `bust=0`: stiff).
Bones: hips spine chest upperChest neck head, left/right + Shoulder UpperArm LowerArm Hand UpperLeg LowerLeg Foot Toes, IndexProximal...

## Which cure

- **behind, floats**: a wrong word. What sits on a limb: `on:` that limb or that part. Round a limb and long: `suit`.
- **pulled**: it passes a hand or a leg it does not belong to: `tail` if it swings, `on:` if it is stiff, else `paint` that patch to the trunk.
- **skin**: first the words of both parts. Then `smooth`. If it stays, the garment lies too close there: more room in `model.py` (3 to 6 thousandths, or slimmer skin where nobody sees it), then `./mq.sh check` and `./mq.sh rig`.
- **stretch**: two ends of one part go with two bones. `smooth`; if it is really two things (a glove with its cuff, a bag with its strap), split it in `model.py`.
- **limb**: her own arm or leg is pinched, straight or folded: look at `look_body.jpg`, `look_legs.jpg`; no `paint` across that joint, else its shape in `model.py`.
- **chain**: the part is not where it is rooted: `tail:BONE`, or build its root into her in `model.py`.

## Done when

- every gate of `out/rig_report.md` passes, and you looked at `look_rig.jpg` large after the last round: nothing left behind, nothing floating, no skin through clothes in any pose;
- `./mq.sh anim` (idle, walk, jump, greet): no `covered`, `seen`, `stretch`, `inside` in `out/anim_report.md`, and you looked at `out/look_anim_idle.jpg` and `look_anim_walk.jpg`. `./mq.sh anim idle,walk --fast` is enough between rounds. Faults of the motion (`pops`, `flicker`, `feet`, `hang`) are the animator's.
- What is left after three honest tries on one fault goes into `NOTES.md`: part, pose, what you tried.

**Leave alone**: `mq/`, `mq.sh`, `library/`; her shape, colours and face; the clips' movements. Never dodge: no pose taken out, no part hidden or deleted, no key that keeps an arm away from a fault. A gate that is wrong about a picture you looked at: say so in `NOTES.md`. How clips are made: `ANIM.md`, for the animators after you.
