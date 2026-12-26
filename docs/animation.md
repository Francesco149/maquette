# Rig and animation: work in progress

The model is the finished part of this project. Rig and animation run and come out clean: nothing snaps or flickers. Natural is harder than clean: there the kit copies instead of inventing. A video model acts a clip out on her, seen by three cameras at once; the kit reads the film back onto her bones and face; an agent with sharp eyes puts right what is left, finger by finger. This page says what is there, what is weak, and where help is welcome.

## What is there

- **A rig by code**, no AI: a humanoid skeleton with VRM bone names and three bones a finger, helper bones that keep elbows and knees from collapsing, chains for hair and skirt, bones spread over wide sleeves, weights by kind of part. What a part is, its shape and place say (`kit/mq/sort.py`): one wall round both legs is a skirt, a tube round each is trousers, a thing rooted at one end and free at the other a tail; a buckle goes with the spot it sits on. Eleven test poses are then measured (`kit/mq/rig_check.py`): what stayed behind, floats, tears or shows skin, and an agent looks at them and mends by a few words (`kit/RIG.md`).
- **Clips as source files** (`clips/*.py`): angles in named channels (`armL.out`, `elbowR`, `hips.turn`), feet that are planted by plan and solved, layers on top. Five ready moves that fit themselves to her legs, skirt and sleeves: idle, walk, march, jump, greet.
- **A library**: 38 clips by a professional animator (CC0) and 28 everyday gestures of our own, that play on any body the kit rigs, and a measured description of what each action looks like. See below.
- **Checks**: feet that slide or sink, skin through cloth, cloth through cloth, joints that pop, edges that stretch, sleeves that do not hang, jerk, or let one look through them; and
  whatever changes for a frame or two and back.
- **Cloth baked into bones**: hair, skirt and sleeves are simulated while the clip is made and stored as ordinary bone keys. `anim.glb` plays anywhere; there is no simulation at run time.
- **Wide sleeves as real cloth**, described below.

## What is weak

- **The five ready moves are hand-written**: clean poses, less life between them than a good animator gives. Prefer the library, or a film of her.
- **The library is small and half of it athletic.** Running, sitting and throwing need a short skirt or trousers. A floor-length one only walks, talks and gestures.
- **Fingers are not read off a film**, and how a hand is rolled only roughly: the agent sets them, looking close (`./mq.sh hand`, `eye`). A hand hidden behind a sleeve in one view is guessed between the moments it was seen.
- A deep crouch flares a floor-length skirt, unless a film shows it folding.
- A film of a full turn keeps its three views in step all the way round, but the kit cannot read it yet: every point it follows goes behind her.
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
   Every bone of palm, thumb and fingers is in there as thick as the skin on it, and meets the middles of the cloth's faces as well as its points. A point is pushed out on the side it came from, not the one it lies on, and what an arm presses against
   her body stays between the two: pushed off the robe regardless, that wall climbed over the forearm and tore open on it.
3. **The whole clip at once** (`kit/mq/steady.py`). What falls is not yet clean: a thread too long, a wall through a wall, an arm too near. Put right frame by frame, each frame finds its own answer, and a sleeve takes another shape for a
   frame or two. So time is one more thread: every point is tied to itself a frame earlier and later, as seen from the arm that carries it, and all frames are solved together. The bones are fitted the same way, each tied to itself in the
   frames beside, and so are the columns of a skirt, which open a frame early for a foot that comes through.
   Hair is laid the same way (`Settle` in `kit/mq/lies.py`): it swings through the clip as if nothing were in its way, then all frames together are laid on her and round her arms, and only the push is spread over time, never the swing.
4. **The bones learn it.** Before there is any clip the rig rehearses: the arms swing, reach, fold, and every point learns which four of 24 bones carry it best, its direction as well as its place.
5. **Takes.** Cloth is chance. A sleeve with a fault is laid again, that sleeve alone (`kit/mq/fall.py`, `takes.py`), in slightly thicker or thinner air, up to five times, and the best take is kept. No fall of cloth mends an arm that jumps: a clip whose motion has a fault gets no cloth at all until it is mended.
6. **One-sided cloth.** In a tight fold a lining can come out through its cloth by a millimetre. The sleeve's material does not draw backs, so one sees what belongs there.

A sleeve modelled some other way works too, also a closed one or a shawl over the arms; it is made ready by the rig. A sleeve that is a pouch by design stays one.

## Cloth on the shoulders

A short cape, a sailor collar, a wide collar worn off the shoulders lie on trunk and arms and are sewn to neither (`kit/mq/mantle.py`). Carried by the trunk they let every arm through. They are found by where they lie (out over the upper arm, nothing of them in the armpit; `RIG = dict(mantle=['part'])` names them, `mantle=[]` is none), get up to 30 bones of their own, and are laid last, once the sleeves lie:
every point starts where trunk and arm carry it between them, then all frames together get threads of one length, what lies out over an arm hangs, and everything is pushed off skin, clothes and sleeves as they are in that frame. Two things it took: **which way is out goes with the cloth as it was sewn**, for in a fold a face's own normal turns over; and a bone leans on the turn of its whole neighbourhood, for a few points in a row do not say how they are turned (without it a cape's tip jumped 60 mm in a frame).
A sleeve that ends about the elbow (`cuffs`, `shorts`) goes with the blouse all round its armhole and then where the upper arm points, never rolling with it: rolled, a hand on the hip drew its underside across the flank. A long sleeve's bag that fell to a cord under a steep arm is carried broad and flat, as such sleeves are drawn (`bags`). And a hand that sinks into her clothes as they really hang (a robe on a hip pushed out hangs plumb, beside the hull the arms are solved against) is brought out by a slow curve, and the clip baked again (`hands_out`). A still pose (`poses`, `lab`) lays short sleeves, shoulder cloth and the net over the flanks as a clip does (`still` in `mantle.py` and `yield_.py`): left to their parent bones they show a stretch no clip has.

## Long hair over a bow, a tail, a skirt

A long thin lock pushed off her clothes point by point goes into a bow on one side and comes out on the other, with a kink at each. So it is a cord (`kit/mq/over.py`): its middle line is lifted by one slow curve until all of the lock lies outside the outermost thing under it, at its old length. A braid counts as one cord,
and from the ribbon near its end on it is one solid thing with one bone. `wear.py` lays cords last, over all she has on; `rig.py` gives them bones of about 55 thousandths of her height, up to nine and one for the end; in a clip it hangs plumb whatever her head does, and is kept off what lies under it as seen
from outside: the nearest surface alone does not know the right side of a bow. A curtain of hair goes over a tail as one soft hill, all its locks the same way. Where a tail is long and curls up beside her hair, a cage in the look gives it a place of its own: `"cage": {"tail/NAME": {"chest": {"front": 20}}}`.

## Small things that ride on cloth

A snail or a bird on a shoulder (`on:leftShoulder` in the part, touching a wide sleeve or a cape with its foot only) gets a bone of its own (`kit/mq/rider.py`). Hung on the collarbone it was swallowed by the sleeve of a raised arm. Last of all, over the whole clip, it is laid on the spot of cloth it sat on, nearly upright, and lifted until its foot is no deeper in any cloth than it was made.
A sleeve that runs into a firm cuff (`on:leftLowerArm`, all the way round) goes with that cuff from its edge on (`fasten.cuffed`): a third of its last ring on the upper arm opened a window of bare arm at every bent elbow.
A hand that hangs beside a wide skirt is looked for from outside (`mantle.under_skirt`): the nearest cloth of a skirt of several layers is often the one inside. It is brought out sideways, as a slow curve, and the clip is baked again.

## A garment slipped off one shoulder

Its armhole lies a third of the way down the upper arm. Sewn to collarbone and trunk like any other it stands still while the arm swings, and with a hand on her hip the arm leaves it over the edge. `kit/mq/slip.py` finds such a side by itself (the top of the armhole more than
a fifth of the way to the elbow) and hangs the cloth round that edge on 18 bones (`leftSlip1Helper` ..), most of them along the edge. They follow from the pose, like the elbow's helpers: with the trunk and with the edge's own place on the arm, each by its share, turned where the arm points and never rolled with it.
Then each comes out of what lies under the garment (some 220 points of skin, breast and inner clothes, posed with her): between her back and an arm swung forward the straight way is through her. The sleeve is sewn to the same weights. An arm keeps clear of the garment as if it had not slipped: cloth that follows an arm must not push it.

Any wide sleeve, slipped or not, whose edge lies within 15 mm of an armhole all along is laid just under that armhole's edge, and every corner of the armhole gets a point of the sleeve's edge: fitted to her figure one by one the two had left a few millimetres of skin between them.

## Soft parts

Bust, seat, thighs and belly each get one bone: a bust always, by its size (`soft.amount`; `bust=0` for none), the others if a character asks for them (`RIG = dict(soft=dict(seat=.7))`). A weight on a spring at its tip lags, overshoots once or twice and dies down; how fast depends on the size of the part.
The bone takes its weights from the trunk or limb that carries it, by place alone, so the skin and every garment over it move together and nothing comes through; at rest it changes nothing. It gives way less the further it goes, so there is no stop to be seen. A walk moves a large bust by about a
A breast also **gives way**: an arm (as thick as its sleeve makes it), a hand or a held thing that touches it moves the bone in and aside and spreads it a little (position and scale keys, any engine plays them), up to 45% of how far it stands out; the arm solve knows how far that is and pushes the arm out from there on. Pressed at once, back in a fifth of a second.
hundredth of her height, a jump by twice that. All of it is baked, as hair is; `mq_springs` on the exported rig holds the numbers for an engine that wants to do it live (`kit/mq/soft.py`).

## Bulky clothes

A boxy coat or a padded suit keeps an arm off if it is taken as solid, and she stands like a doll. `kit/mq/yield_.py` lays a net of up to 30 bones over the flanks wherever cloth stands off her skin. The arm solve may go in down to her skin and a tenth of the cloth's room; once the clip is posed the cloth
is pressed home there, over all frames together, before the sleeves fall. Each layer gives by the room under it, so layers keep their order. What is carried at her side (a bag) does not give. What lies under another garment takes its weights, so neither comes through the other. A sleeve that ends in a gathered ring before the wrist is rolled up: a firm cuff, never loose cloth. Skin and layers deep under a bulky garment stay in the rig and are left out of the model that is played. So does her trunk wherever cloth goes all the way round it (a hoodie, a dress with its sleeves sewn on; never near a neckline or a hem), and the arm in a sleeve but for its last centimetres. The arm in a rolled sleeve takes that sleeve's weights. A cup as thick as a fist at her side is as solid as a bag. The inside of a sleeve closed round the wrist is painted like its outside. Weak: a coarse coat lets a speck of what is under it through at a full breast.

## A skirt goes over her legs

The columns of a skirt are kept off her legs, but there a leg is a few round rods and a wall two bones, and afterwards the clip is made slow: between two columns a thigh came out through a short skirt, and through the ribbed hem of a long hoodie. `kit/mq/hems.py` has the last word: every frame's skirt is skinned as an engine will, and from
outside, level, it is looked toward every place of its cloth. A leg (skin, shorts, hose) met on the way stands out by that much; the columns that carry the place open by it, as slow curves over the clip, and all is looked at again. A slit stays as open as it was made. The same look is the check (`crossed.py`), however far from the leg the cloth hung at rest.

## An arm and what she wears

A hand on the hip has two elbows that serve: beside her, and behind her back. A short arm on a wide skirt found the second, through the bow. `place('hip')` now counts a place as reached only with the upper arm out to the side and all of the arm, as thick as its sleeve, before what is on her back; else the hand goes further to the front, more level, its palm on the slope of the skirt.
Where one arm lies on the other (folded arms, a hand on an elbow), a wide sleeve falls round both hands, not only its own: it knew nothing of the other's thumb. The check names an arm that goes through a bow, a belt or a pouch (`inside`).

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

## Candidates side by side

What a film leaves open is one arm by a few degrees: an elbow a little too straight on the way up and the cuff slides off the wrist, turned a little otherwise and the sleeve's corner stands out like a wing. No rule says which; it has to be tried. An agent that tries one after the other
spends a day on a clip, most of it writing scripts to bake and lay out what it tries. `./mq.sh vary CLIP` does that part:

- the clip as it is is held against its film, in the film's own cameras: outline of arm, sleeve and hand (each window follows its own hand, so shape and place are judged apart), how far the hand is off, how much forearm shows between hand and cuff, how far the wrist is bent and twisted, what the cloth checks say. What is looked at longest counts most;
- what is usually wrong is written down as candidates with the numbers read off the film (`vary/CLIP.py`, plain functions; the agent adds its own);
- each is baked as a draft, a minute each: body, hair and skirt, wide sleeves stiff, the motion checked. The best three of each side then get their cloth, which costs three times as much. Where candidates really differ, the best draft is the best with cloth or among its first three; where they are level, which one wins is the cloth's chance. Left and right come from the same bakes and are chosen apart. The best are put together, made stronger and weaker, and tried again; the pair that won is baked once more;
- one sheet: the film on top, a row a candidate, the moments that carry the clip as columns. The numbers rank, the eye decides.

A candidate borrows hair and skirt from the first bake, gets one take of cloth and the checks that concern an arm; the full bake at the end has the last word. Cloth is chance: the same arm scored up to 8 points apart when only the other arm had changed, so small differences mean nothing.

## Teaching an agent what an action looks like

An agent knows the words "she waves" and the poses that belong to them, and little of what lies between. Asked to key from nothing it makes every joint move all the time. Measured against a professional that is the difference one feels: in a
professional gesture the hands are nearly still for 60 to 70% of the time and the head for 55 to 75%, with one to three moves each; in our hand-written greeting the waving hand rested for 11%. Three things help, in this order.

**1. Play what a person has already acted.** `kit/library/` holds 38 clips by Quaternius (CC0): standing, talking, nodding, giving, working, walks, a jog, jumps, sitting. They are stored without a body: directions of limbs, the trunk's turns, feet in leg lengths,
when each foot is down. `moves.play('talk', 'idle_talking')` puts one on her: her own stance and proportions, feet planted and solved, hands kept out of her clothes by slow corrections over the whole clip, steps no longer than her skirt
allows, her cloth and hair, and the same checks as for any clip. What you key on top is added to it.

**2. Read what an action is.** `./mq.sh study CLIP` draws a clip as twelve moments from three sides with the speed of hands, head and hips, and gives its sizes and rests as numbers. `kit/ACTIONS.md` holds the result for forty kinds of
action: how far, how fast, what leads, what stays still, and what her clothes allow. Every clip you bake is measured the same way, so the agent reads how much hers fidgets.

**3. Let her act it out.** `./mq.sh film-make cheer "she has won ..."` renders her as rigged and has an image-to-video model act from that picture. Such models are poor at bodies and very good at acting: beats, weight, what the face does when. So the film is not the
result, it is motion capture:

- **Three cameras in one picture.** The first frame shows her from the front, from the side and her face close to, three renders of one body at one moment; it is also the last frame. A good model (we use MiniMax H3) then keeps all three in step for the whole film. We tried
  four ways to say so in the prompt, a split screen, two viewports of a 3D program, a mirror, and nothing at all, on a slow and a fast action: no difference. One rigid head explains both body views to within two thousandths of her height in the slow film. The picture does it, not the words.
- **Every pixel of the first frame is a known point of her.** It is a render, so the kit knows which bones carry the skin or cloth under each pixel (`filmpts.py`). A point tracker, [AllTracker](https://github.com/aharley/alltracker) (MIT), says where each goes. Then one pose a frame is sought,
  for all frames at once, whose points land where the film has them, in every view (`filmfit.py`). Two views give depth. Bones keep their length: a film's arms grow, hers do not.
- **What went wrong and what helped.** Points slide off a fast hand onto her cheek, and stay there, sure of themselves: so hands are also sought as patches of skin where none of her own skin is, one path for both over the whole film, and points that travel with her face no longer count. Hair swings and
  slides over a drawn face: the head is fitted on the face. A point that is seen must look at the camera: that says which way a palm faces.
- **The face is unrolled.** The head's pose is known, so the film's face can be laid out on her own, from dead ahead, whatever the head does (`faceread.py`). There the outline of the mouth is taken apart into her mouth shapes, her eyes are compared with pictures of her own eyes in every state, and her
  brows follow their points.

- **The cloth is followed too** (`filmcloth.py`, under two minutes a film, no AI). Whoever draws such a film knows how hair streams and how a skirt bells out. Hair and skirt track better than anything else on her: a thousand points a view, each of which hangs on known bones; the bones are turned until points and outline lie where the
  film has them, and what keeps hair off her shoulders and a skirt off her knees still has the last word. White sleeves are the opposite: they turn inside out as an arm goes up, no tracker follows that. There the cloth solver stays in charge and the drawn outline only leads what hangs free (`sleeve.Guide`); what lies on the arm is left to the arm.
  What it is worth, as overlap with the film from the side over a whole clip, against the same clip with simulated cloth: the skirt in a wide stance .79 -> .83, sleeves .70 -> .73 there and .72 -> .77 in a quiet clip, hair .87 -> .89; a skirt that just hangs does not change. So: something where cloth flies, little where she stands. `c.spring('free')` goes back to
  simulation, and a sleeve the checks find fault with leans on the film less with every new take.

**Expressions come from films too.** The mouths in `kit/mq/mouths.json` were traced (`mouthtrace.py`) from films of a face shouting, laughing, crying: lip outline, teeth, tongue. `Expr` gives them to any face, scaled by the distance of the eyes; teeth, tongue and ink are parts of their own behind the lips.
A character may have her own: `Expr(FACE, mouth=..., shapes='mouths.json')`.

**4. Look close.** What is left after that is small, and no check finds it: a fist with the thumb sticking out, a hand that stops short of the hair it should touch. Whole-body sheets hide it; an agent with sharp eyes sees it at once when it is shown large. So there are three tools for nothing but looking:
`./mq.sh hand` follows one hand through the whole clip, film above and clip below through every camera that sees it, then the clip's hand alone from its palm, its back, the thumb's edge and the fingertips, and says where the wrist bends or twists further than a wrist goes; `./mq.sh beside` does the same for body and face, and `./mq.sh eye` shows one part at one moment from six sides and says what every fingertip touches or misses, and by how much. Hand shapes are solved for each hand (`hands.py`): how far its own fingers
reach, where its thumb lies across them.

The idea of a video model as the animator is AnimaMimic's ([arXiv 2512.14133](https://arxiv.org/abs/2512.14133)).

**5. Keep it for everybody.** `./maquette keep LABEL CLIP` puts a finished clip into the library. Directions alone would lose what matters in a gesture: on a rounder head a hand at the mouth ends in the cheek. So a touch is stored as a place on her surface (height along the bone,
angle round it, clearance in hands), two hands by how they lie against each other, and whoever plays the clip finds the same places on herself, from her own resting stance and back to it. All of it as slow curves over the whole clip, like every correction here.

## Bring your own motion

If you have an animation library you may use (Mixamo, motion capture, a pack you bought), it joins ours:

```sh
./maquette motion walk_cute.fbx --out runs/LABEL/motion        # glb, gltf, vrm, fbx, bvh, blend
```

It draws twelve frames from three sides, writes ranges, timing and poses as numbers, and stores the clip in the library's form, so `moves.play` finds it by name. Skeletons with VRM, Mixamo, Unreal, 3ds Max Biped or common BVH names are known;
`--map upperArmL=Bone_017` names the rest. Your files stay on your machine and out of git; mind their licence for what you publish.

## Suggestions welcome

Open an issue if you know this craft, or have tried something: free clips worth adding, above all small everyday gestures; reading fingers off a film; a motion model whose output survives chibi proportions; the same cloth at run time
instead of baked; what makes a two-second idle feel alive. A clip that looks right beats an argument.
