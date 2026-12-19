# Rig and animation: work in progress

The model is the finished part of this project. Rig and animation run, pass their checks, and still need a person's hand. This page says what is there, what is weak, and where help is welcome.

## What is there

- **A rig by code**, no AI: a humanoid skeleton with VRM bone names and three bones a finger, helper bones that keep elbows and knees from collapsing, chains for hair, skirt and wide sleeves, weights by kind of part.
- **Clips as source files** (`clips/*.py`): angles in named channels (`armL.out`, `elbowR`, `hips.turn`), feet that are planted by plan and solved, layers on top. Five ready moves that fit themselves to her legs, skirt and sleeves: idle, walk, march, jump, greet.
- **Checks**: feet that slide or sink, skin through cloth, cloth through cloth, joints that pop, edges that stretch, sleeves that do not hang.
- **Cloth baked into bones**: hair, skirt and sleeves are simulated while the clip is made and stored as ordinary bone keys. `anim.glb` plays anywhere; there is no simulation at run time.

## What is weak

- **The motion reads stiff.** Hand-written keys have clean poses and little life between them. In the ready walk the knees never fully straighten and the trunk hardly gives.
- **Wide sleeves can float** where they should drop and lie against the wrist. The reason is known: `kit/mq/sleeve.py` pulls the cloth back to the shape it was modelled in, arms held out, and has no gravity of its own. A first test
  with a real cloth solver (position-based, with gravity and capsules for arms and body, the cuff held at the wrist) already hangs and folds much better at well under a millisecond a frame. That is the direction.
- The idle's lapel gesture turns the arm over on characters with very short arms (`moves.idle(gesture='none')` avoids it).
- Clips made by separate agents can end in slightly different resting poses: blend between them.
- More than 64 bones with hair and wide sleeves; some game engines want fewer.

## What helps now: bring your own motion

An agent copies good motion far better than it invents it. If you have an animation library you may use (Mixamo, motion capture, a pack you bought), give it one:

```sh
./maquette motion walk_cute.fbx --out runs/LABEL/motion        # glb, gltf, vrm, fbx, bvh, blend
```

It draws twelve frames from three sides and writes the clip out in the kit's own channels: ranges, which part leads and which follows, when each foot is down, the poses as numbers. The agent keys from that: timing, spacing and poses of the
reference, fitted to her body. Skeletons with VRM, Mixamo, Unreal, 3ds Max Biped or common BVH names are known; `--map upperArmL=Bone_017` names the rest. Your files stay on your machine and out of git; mind their licence for what you publish.

## Suggestions welcome

Open an issue if you know this craft, or have tried something: retargeting a library clip onto a three-head-tall body without sliding feet; a motion model whose output survives chibi proportions; cloth at run time with colliders and constraints instead of baking;
what makes a two-second idle feel alive. A clip that looks right beats an argument.
