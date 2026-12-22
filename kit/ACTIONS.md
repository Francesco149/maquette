# What actions look like

Measured, not remembered: on 38 clips by a professional animator (the library, `./mq.sh study NAME` shows each), on 37 of a professional chibi character, and on films of her made by a video model (`./mq.sh film-make`). Sizes in thousandths of her height, hands and head as seen from the hips; frames at 30 a second.
Read the general part once and only your action's line. **Play a library clip before you key one** (`moves.play`), and study two before you change one; what it lacks, film first (ANIM.md).

## What separates them from keyed motion

- **They rest.** In a gesture the hands are nearly still for 60 to 70% of the time and the head for 55 to 75%: go there, stay, come back. Keyed motion fidgets all the way through (a greeting of ours: the waving hand still for 11%, the head nine moves).
  One idea, one or two moves a limb; let the pose be read.
- **Going is faster than coming back.** Out in 8 to 12 frames, held, back in 15 to 25.
- **Something leads.** Eyes or head first by 2 to 5 frames in a reaction; the hips first in a step or a jump; in a small gesture the hand alone, and the body answers by 5 to 10.
- **The other side does next to nothing**: 5 to 30 where the acting hand travels 150 to 300. Never both arms alike unless the action is made of both.
- **A small overshoot**, then rest: past by a twentieth of the way, back in 4 to 6 frames.
- **The feet stay** unless the action is a step. Standing actions move the hips by 1 to 5, a lively one by 20 to 45.

## By action

| Action | Library | What it is |
|---|---|---|
| Stand | idle, idle_foldarms, idle_rail, idle_lantern | one even breath of 2 to 2.5 s (a calm one up to 5); chest 2-3 deg, head 2-6, hands 4-12, hips 1-5 |
| Stand, and look at something | idle_curious | the eyes go first, the head follows by 34 deg over 25 frames, stays there for 1.5 s (a blink in it), and comes back in 25; the body does nothing |
| Stand, half asleep | idle_sleepy | the lids sink in 20, the head forward by 10 after them; 1 s like that, then a small start, eyes wide for a second, two blinks |
| Talk | idle_talking, idle_talkingphone, sitting_talking | hands close to the body, small beats of 15 to 35 on the stressed words, 3 or 4 in 3 s, each 5 to 8 frames and then rest; the head nods with them (30), the chest 6 deg |
| Nod yes | yes | a hand up in 10 frames, held; four nods of 8 to 10 frames each, the first the largest; hand down in 20 |
| Shake no | idle_no | the head alone, 25 deg to a side, three or four turns, smaller each time; shoulders almost still |
| Call out to somebody far | idle_rail_call | one hand, 80 up and down at the mouth or from the wrist, the trunk leans 10 toward them |
| Give, press, take | interact, chest_open, pickup_table | the hand straight there in 10 to 12 (120 to 190), eyes on it before it leaves; 5 to 8 frames at it; back slower. From the waist: the chest turns 50 deg, the head only 30 |
| Eat, drink | consume | hand to the mouth, not the mouth to the hand: 150 up in 12, the head dips 20 to meet it, rest of 10 |
| Pour, sprinkle | farm_watering, farm_plantseed | a slow swing of 160 fore and aft over 3 to 4 s, the weight going with it (13), the free hand keeps balance |
| Greet, wave | wave | hand up 250 to 300 in 8 to 20, head tips 30 to 80 toward them a moment later, the weight onto one leg, the other hand at rest on the belt. Lively: two or three waves from the wrist, 1.5 to 2 s in all. Calm (`wave`): five half swings of 55, 14 frames each, the forearm does it and the upper arm stands still |
| Joy, victory | dance | the whole body for one second, then a held pose with one arm high (290), still; breath only |
| Giggle behind the hands | giggle | both hands to the mouth in 17 to 21, up one line and no detour; held there for 3 s while only the shoulders and head beat four times, each smaller; eyes shut 15 after the hands arrive; down in 24, slower than up |
| Hit | hit_head, hit_chest | 3 to 5 frames there, head last by 2, 15 to 25 back; nothing before it |
| Startled | startle | a dip of 6 frames, then the hands fly apart and up (200 to each side) in 12, eyes wide and one blink on the way, hang for 8, come together at the chest in 12, held for 40 while the breath comes back; the sigh takes them home in 25 |
| Bow | bow | from the hips, back and head one line, down in 24, the eyes closing on the way; still for 10; up in 24, slower at the end, the eyes open last |
| Think | think | one hand to the chin in 13, the other arm under its elbow; then nothing moves for 3 s but the eyes; the idea: the fist lifts off the chin, a blink and a nod, home in 20 |
| Shy | shy | hands clasped under the chin in 15, the head tips 8 to the side and stays down for 2 s; a blink, then she looks up with wide eyes and an open smile for 1 s |
| Clap | clap | palms together, fingers up, before the chin; 13 frames a clap, apart by no more than a hand's width; eyes shut in a smile; the last one stays together for a second |
| Cheer, victory | cheer | both fists high in 18, held for 1 s; one comes down to the chest, the other stays up for 1.5 s more: the pose one remembers |
| Point the way | point | arm out level in 15, one finger, the head looks along it, held for 1.7 s; it sinks to her side, she looks back; only then the hands fold |
| Sad, a tear | sad | shoulders and head sink first (12), then a fist to one eye, there for 1.7 s, taken off slowly; the other hand just hangs |
| Offended | pout | hands to the hips in 14, elbows wide; eyes shut and chin up for 2 s; one look back from the side |
| Yawn | yawn | a hand to the mouth in 22, the head goes back by 16 as the mouth opens wide; 2.5 s, most of it still; shoulders sink after it |
| Shrug, "no idea" | shrug | both hands out, palms up, level with the waist in 20; the head tips to one side only when they are there; held for 2 s |
| Refuse politely | refuse | both palms up before the shoulders in 12, small quick waves of 20 to 30 from the wrists, the head down and eyes shut at the end |
| Call over | beckon | leans forward by 12 and stays there; the hand before the shoulder, the fingers call four times, 23 frames each, the last the smallest |
| Pray | pray | palms together, head down, eyes shut 18 after the start; nothing moves for 3 s |
| Tuck hair behind the ear | hair | one hand up the side of the head in 20, along the ear in 15, down in 25; the other arm hangs |
| Present, "here you are" | present | one arm sweeps out, the other follows 8 later and lower; the eyes go to the viewer, not to the hands |
| Laugh out loud | laugh | head back by 10 and eyes shut within 8; mouth wide for 2.5 s, the shoulders shake; the eyes open first, the smile goes last |
| Sigh | sigh | shoulders up with the breath for 1.5 s, then everything sinks: head to the side, hands apart and down, eyes shut for 1.2 s |
| Sneeze | sneeze | eyes shut, head far back for 1 s with the hands before the face; then the whole upper body forward in 8, down there for half a second, up slowly |
| Too hot | hot | one hand fans beside the cheek, 7 frames a stroke and small, the other at the collar; two goes with a breath between |
| Photo, V sign | peace | head tipped 10 and eyes shut in a smile; two fingers beside the cheek, the other hand on the hip; held for 3 s |
| Blow a kiss | kiss | fingertips on the lips for 1 s with shut eyes, then the arm goes out, palm up; the eyes open only when it is there |
| Scold | scold | leaning forward, a hand on the hip, one finger up, six small shakes of 6 frames each |
| Listen | listen | a hand behind the ear, the trunk leans 15 toward the sound and stays; the eyes move, nothing else |
| Walk | walk, walk_formal, walk_carry | 1.1 to 1.4 s for two steps, 2 s with a load; the heel lands with the leg straight, the knee bends to 50-90 deg as it passes; hips up and down 13 to 20, sideways 15 to 26; head level and still (2 to 4 deg); arms from the shoulder, 20 to 100 |
| Run, jog | jog_fwd, sprint | 0.7 to 0.9 s; each foot down for only 5 frames; hips 90 up and down, chest turning against them, elbows at 90 |
| Jump | jump_start, jump, jump_land | crouch of 130 to 180 in 8 to 10 frames, off in 2 to 3; the trunk straightens before the legs; landing as deep as the crouch, up again in 20 to 25 with the arms last |
| Sit down, get up | sitting_enter, sitting_exit, sitting_idle | the trunk leans 140 forward before the hips go back and down (90 back, 125 down in 25 frames); up: lean first, then rise |
| Lie, get up | laytoidle | 1.5 s: elbow, hip, knee, then up; never in one go |

## Strokes (a racket in her hand; measured on films of a right-hander, frames at the real pace)

| Action | What it is |
|---|---|
| Ready | knees soft, trunk 10 deg forward, racket before the belly; small even sinkings of 7, 16 frames each, weight from foot to foot; eyes never leave the other side. Films well at natural speed |
| Forehand | hips and chest turn away 50 to 60 deg in 17, racket low beside the hip, held 5; stroke in 5 to 7, hips first, to above the other eye; the hit in the middle; the end held 7 to 10; home in 16 to 26. The free arm folds before the chest and is flung out at the hit |
| Backhand | **does not film.** From before the other hip, the elbow stays, the forearm unfolds: back 10, stroke 4 to 5, home 15 (not measured) |
| Smash | step back and crouch in 17 to 24, racket behind the head; off the ground 6 to 8 before the hit, hit at the top over the head; racket down in 10; lands 12 after the hit, deep knees 6, home in 15 to 20. A floor-length skirt stretches and flares |
| Serve | ball on the open palm, a dip of 18, tossed in 8, eyes and chin follow it, hips turn away; brush of 4 to 5 before the belly, home in 15 |

**The film's text.** Begin: "Extreme slow motion: she is a table tennis player and plays one [stroke], the single stroke lasts the whole shot." One stroke a film. Then the phases in order, with left and right and heights: which foot steps, which way hips and shoulders turn, where the racket goes back to, the swing from where to where, which leg has the weight at the end, "and slowly comes back to her ready stance". What the free arm does; for a smash "shouting with a wide open mouth". The kit adds the racket's own sentence. Not "no ball"; for a serve name the ball. What worked:
- forehand: "... plays one strong forehand topspin drive, the single stroke lasts the whole shot. Slowly she turns her hips and shoulders to her right and takes the racket back low beside her right hip, stepping back with the right foot, her weight on the right leg; then hips and shoulders turn to the left and the racket sweeps forward and up in front of her to above her left eyebrow, her weight now on the left leg; she follows through and slowly comes back to her ready stance."
- smash: "... plays one jumping smash, the single stroke lasts the whole shot. Slowly she steps back with her right foot, turns her right shoulder back and raises the racket high behind her head, her left arm pointing up in front of her, her knees deeply bent; she jumps off the ground, and high in the air she swings the racket from above her head forward and down in front of her, shouting with a wide open mouth; she lands on both feet with bent knees and slowly comes back to her ready stance."

## What her body and clothes allow

**A chibi's** arm ends at her cheek: a hand over the eyes, on the crown or stretched above the head does not work (a film will show it all the same), one at the mouth, the ear or the cheek does. Arms crossed on the chest collide. **A full-size figure** can do all of these; what limits her is her clothes. The sizes above are of chibis: hers are larger in arms and legs, smaller in the head, and a third slower.

A floor-length skirt: standing actions, walks (the stride is shortened by itself), small hops. Not: running, sitting, deep crouches, lunges, throws with a step. A short skirt or trousers: everything. Wide sleeves with `walk_formal`: its arms hang so close that the sleeve bunches against the hip; take `walk`. Wide sleeves: everything slow; a hand that whips (throw, punch)
turns them over. Long hair: anything but lying down. A red check on such a clip is the clothes talking: choose another clip, do not fight it.
