# Rig and animation: work in progress

The model is the finished part of this project. Rig and animation run and come out clean: nothing snaps or flickers. Natural is harder than clean: there the kit now copies instead of inventing, from a small library of clips by a professional animator and from films of her made by a video model. This page says what is there, what is weak, and where help is welcome.

## What is there

- **A rig by code**, no AI: a humanoid skeleton with VRM bone names and three bones a finger, helper bones that keep elbows and knees from collapsing, chains for hair and skirt, bones spread over wide sleeves, weights by kind of part.
- **Clips as source files** (`clips/*.py`): angles in named channels (`armL.out`, `elbowR`, `hips.turn`), feet that are planted by plan and solved, layers on top. Five ready moves that fit themselves to her legs, skirt and sleeves: idle, walk, march, jump, greet.
- **A library**: 38 clips by a professional animator (CC0) and 28 everyday gestures of our own, that play on any body the kit rigs, and a measured description of what each action looks like. See below.
- **Checks**: feet that slide or sink, skin through cloth, cloth through cloth, joints that pop, edges that stretch, sleeves that do not hang, jerk, or let one look through them; and
  whatever changes for a frame or two and back.
- **Cloth baked into bones**: hair, skirt and sleeves are simulated while the clip is made and stored as ordinary bone keys. `anim.glb` plays anywhere; there is no simulation at run time.
- **Wide sleeves as real cloth**, described below.

## What is weak

- **The five ready moves are hand-written**: clean poses, less life between them than a good animator gives. Prefer the library, or a film of her.
- **The library is small and half of it athletic.** Running, sitting and throwing need a short skirt or trousers. A floor-length one only walks, talks and gestures.
- **Films say nothing about fingers and palms**: the reader gets hands, head, back, weight and face, and the draft mostly passes the checks as it is; the shape of a hand is still the agent's. Video models also drift: about one film in five does something else than it was asked, and is made again.
- Clips made by separate agents can end in slightly different resting poses: blend between them.
- About 140 bones with hair and two wide sleeves (24 a sleeve); some game engines want fewer: `RIG = dict(cloth=dict(bones=16))` carries the cloth less closely.
- Hanging hair gives way to an arm in its sleeve, but the two are not simulated together: tips can still touch a sleeve that flies.

## Wide sleeves

Four tries failed before this one, each in its own way: a sleeve glued to its arm dives into the skirt; one pulled back to the shape it was modelled in floats; a cloth solver let loose on that model tore itself apart; and
good cloth, repaired and baked one frame at a time, flickered.

1. **The cut comes first.** Image models draw a kimono sleeve as a long open edge from the front and as a small round cuff with a sealed bag from the side. Modelled as drawn, it cannot hang: there is nowhere for the cloth to go.
   `sleeve()` in `kit/mq/geom.py` takes the front picture as the sewing pattern: flat cloth folded over the arm, closed underneath, open along its whole edge, lined.
2. **The cloth** (`kit/mq/sleeve.py`, NumPy, no extra software) is one layer of about 540 points: many small position-based steps with gravity, air, the arm and hand inside, her clothes beside it. It shears easily and hardly
   stretches, like woven cloth. The two hanging walls are tied to the surface midway between them, so they open and sway but can never swap sides. A contact places a point and never throws it: that alone stopped the jitter.
3. **The whole clip at once** (`kit/mq/steady.py`). What falls is not yet clean: a thread too long, a wall through a wall, an arm too near. Put right frame by frame, each frame finds its own answer, and a sleeve takes another shape for a
   frame or two. So time is one more thread: every point is tied to itself a frame earlier and later, as seen from the arm that carries it, and all frames are solved together. The bones are fitted the same way, each tied to itself in the
   frames beside, and so are the columns of a skirt, which open a frame early for a foot that comes through.
4. **The bones learn it.** Before there is any clip the rig rehearses: the arms swing, reach, fold, and every point learns which four of 24 bones carry it best, its direction as well as its place.
5. **Takes.** Cloth is chance. The checks judge each bake; a sleeve with a fault is simulated again in slightly thicker or thinner air, up to five times, and the best take is kept.
6. **One-sided cloth.** In a tight fold a lining can come out through its cloth by a millimetre. The sleeve's material does not draw backs, so one sees what belongs there.

A sleeve modelled some other way works too, also a closed one or a shawl over the arms; it is made ready by the rig. A sleeve that is a pouch by design stays one.

## Nothing decides by itself what one frame looks like

The same fault came back in three places, and each time it was the method, not the number: something is worked out for one frame alone (cloth put right, a skirt panel aimed, a resting hand pushed out of the body), the next frame finds another
answer, and a part of her jumps. Filtering afterwards does not cure it: it breaks the contact, the contact is put right again, frame by frame. Motion editing has known this since the nineties (Gleicher's spacetime constraints and motion displacement maps):
**a correction is a slow curve over the whole clip.** So, in `kit/mq/clip.py`:

- every frame only says what it lacks (an arm 4 degrees inside her robe); the slowest curve that gives it is laid over all frames, and they are asked again;
- keys are curves without corners: their acceleration is continuous, not only their speed;
- a leg near full length is eased into it (soft IK), or its knee pops;
- **every bone is held to what a professional does.** How sudden a movement is, against the movement round it in time, was measured on 37 clips of a professional chibi character: 99.9% of all bones and frames stay under 3, her idles between 0.6 and 2.5.

## Seeing what lasts one frame

A sheet of twelve frames cannot show a fault that lasts one, and an agent that looks at sheets never sees it; a person sees it at once. `kit/mq/flicker.py` looks at every frame and its neighbours:

- **snap** and **tone**: cloth or hair that changes its pace, or the way its surface faces, by far more than the body part that carries it;
- **flash**: a patch of colour (lining, skin, hair, the air behind) that is there for one or two frames and neither before nor after near that place.

- **twitch**: any bone, fingers included, more sudden than a professional clip ever is.

It fails the check, names the frames, and draws `out/look_flicker_CLIP.jpg`: the worst moments, five frames in a row each, close to, the place ringed. `out/look_time_CLIP.jpg` is time as a picture: the same strip of
pixels through head, hands and feet, frame after frame, side by side; a part that snaps is a step. `./mq.sh watch CLIP close START END` shows any stretch frame by frame from near.

## Teaching an agent what an action looks like

An agent knows the words "she waves" and the poses that belong to them, and little of what lies between. Asked to key from nothing it makes every joint move all the time. Measured against a professional that is the difference one feels: in a
professional gesture the hands are nearly still for 60 to 70% of the time and the head for 55 to 75%, with one to three moves each; in our hand-written greeting the waving hand rested for 11%. Three things help, in this order.

**1. Play what a person has already acted.** `kit/library/` holds 38 clips by Quaternius (CC0): standing, talking, nodding, giving, working, walks, a jog, jumps, sitting. They are stored without a body: directions of limbs, the trunk's turns, feet in leg lengths,
when each foot is down. `moves.play('talk', 'idle_talking')` puts one on her: her own stance and proportions, feet planted and solved, hands kept out of her clothes by slow corrections over the whole clip, steps no longer than her skirt
allows, her cloth and hair, and the same checks as for any clip. What you key on top is added to it.

**2. Read what an action is.** `./mq.sh study CLIP` draws a clip as twelve moments from three sides with the speed of hands, head and hips, and gives its sizes and rests as numbers. `kit/ACTIONS.md` holds the result for forty kinds of
action: how far, how fast, what leads, what stays still, and what her clothes allow. Every clip you bake is measured the same way, so the agent reads how much hers fidgets.

**3. Let her act it out.** For what no library has, `./mq.sh film-make giggle "she hears something funny ..."` renders her, as rigged, and has an image-to-video model act from that picture. Such models are poor at bodies and very good at acting:
beats, weight, what the face does when. The film itself is never the result: its hands melt and its arms grow. It is read, in three steps that need no trained model:

- **She is her own key.** With the first picture the kit renders her again with one small change at a time: the head nodded by 12 degrees, the back bent, the eyes shut, the mouth open. How her picture changes then is how it will change in the film. Where skin appears as
  she blinks are her eyes; colours the blinking picture lacks are her irises; so it works for whoever was rendered. Head, back, weight, lids, smile or blink, mouth: solved frame by frame from a handful of such measurements, smoothed, reduced to the few keys a curve needs.
- **Hands are patches of skin**, followed together: a patch may be one hand, both, one at her chin, or an ear. What cannot be seen is called hidden, not guessed.
- **The clip writes itself**: hands to the places the film has them, with the arm that goes with each place (found once, on finished clips), within her reach and no faster than cloth can follow. Then `./mq.sh film-beside` lays it under the film, same camera, same moments, and the agent corrects what it sees.

The idea of a video model as the animator is AnimaMimic's ([arXiv 2512.14133](https://arxiv.org/abs/2512.14133)).

**4. Keep it for everybody.** `./maquette keep LABEL CLIP` puts a finished clip into the library. Directions alone would lose what matters in a gesture: on a rounder head a hand at the mouth ends in the cheek. So a touch is stored as a place on her surface (height along the bone,
angle round it, clearance in hands), two hands by how they lie against each other, and whoever plays the clip finds the same places on herself, from her own resting stance and back to it. All of it as slow curves over the whole clip, like every correction here.

## Bring your own motion

If you have an animation library you may use (Mixamo, motion capture, a pack you bought), it joins ours:

```sh
./maquette motion walk_cute.fbx --out runs/LABEL/motion        # glb, gltf, vrm, fbx, bvh, blend
```

It draws twelve frames from three sides, writes ranges, timing and poses as numbers, and stores the clip in the library's form, so `moves.play` finds it by name. Skeletons with VRM, Mixamo, Unreal, 3ds Max Biped or common BVH names are known;
`--map upperArmL=Bone_017` names the rest. Your files stay on your machine and out of git; mind their licence for what you publish.

## Suggestions welcome

Open an issue if you know this craft, or have tried something: free clips worth adding, above all small everyday gestures; reading fingers and palms off a film; a motion model whose output survives chibi proportions; the same cloth at run time
instead of baked; what makes a two-second idle feel alive. A clip that looks right beats an argument.
