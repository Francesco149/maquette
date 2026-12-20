# Rig and animation: work in progress

The model is the finished part of this project. Rig and animation run, pass their checks, and still need a person's hand. This page says what is there, what is weak, and where help is welcome.

## What is there

- **A rig by code**, no AI: a humanoid skeleton with VRM bone names and three bones a finger, helper bones that keep elbows and knees from collapsing, chains for hair and skirt, bones spread over wide sleeves, weights by kind of part.
- **Clips as source files** (`clips/*.py`): angles in named channels (`armL.out`, `elbowR`, `hips.turn`), feet that are planted by plan and solved, layers on top. Five ready moves that fit themselves to her legs, skirt and sleeves: idle, walk, march, jump, greet.
- **Checks**: feet that slide or sink, skin through cloth, cloth through cloth, joints that pop, edges that stretch, sleeves that do not hang, jerk, or let one look through them; and
  whatever changes for a frame or two and back.
- **Cloth baked into bones**: hair, skirt and sleeves are simulated while the clip is made and stored as ordinary bone keys. `anim.glb` plays anywhere; there is no simulation at run time.
- **Wide sleeves as real cloth**, described below.

## What is weak

- **The motion reads stiff.** Hand-written keys have clean poses and little life between them. In the ready walk the knees never fully straighten and the trunk hardly gives.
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

## Seeing what lasts one frame

A sheet of twelve frames cannot show a fault that lasts one, and an agent that looks at sheets never sees it; a person sees it at once. `kit/mq/flicker.py` looks at every frame and its neighbours:

- **snap** and **tone**: cloth or hair that changes its pace, or the way its surface faces, by far more than the body part that carries it;
- **flash**: a patch of colour (lining, skin, hair, the air behind) that is there for one or two frames and neither before nor after near that place.

It fails the check, names the frames, and draws `out/look_flicker_CLIP.jpg`: the worst moments, five frames in a row each, close to, the place ringed. `./mq.sh watch CLIP close START END` shows any stretch frame by frame from near.

## What helps now: bring your own motion

An agent copies good motion far better than it invents it. If you have an animation library you may use (Mixamo, motion capture, a pack you bought), give it one:

```sh
./maquette motion walk_cute.fbx --out runs/LABEL/motion        # glb, gltf, vrm, fbx, bvh, blend
```

It draws twelve frames from three sides and writes the clip out in the kit's own channels: ranges, which part leads and which follows, when each foot is down, the poses as numbers. The agent keys from that: timing, spacing and poses of the
reference, fitted to her body. Skeletons with VRM, Mixamo, Unreal, 3ds Max Biped or common BVH names are known; `--map upperArmL=Bone_017` names the rest. Your files stay on your machine and out of git; mind their licence for what you publish.

## Suggestions welcome

Open an issue if you know this craft, or have tried something: retargeting a library clip onto a three-head-tall body without sliding feet; a motion model whose output survives chibi proportions; the same cloth at run time instead of baked;
what makes a two-second idle feel alive. A clip that looks right beats an argument.
