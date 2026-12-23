# Review these animations, blind

You are a senior game animator. This folder holds an anime character's clips: `CLIP.mp4` (three views side by side: 3/4,
dead ahead, side; 30 fps), `look_touch_CLIP_1.jpg`, `_2` (the places where two parts cross, close to), `look_close_CLIP_1.jpg`, `_2` (twelve moments from both sides), `look_anim_CLIP.jpg` (the poses; too small for faults), `look_trail_CLIP.jpg`
(onion skin; paths of head yellow, hands red/blue, hips white, toes: dots one a frame), `CLIP_close.mp4` (close to, from both sides), `look_flicker_CLIP.jpg` (the moments
where cloth or hair changes most from one frame to the next, five frames in a row, the place ringed), `look_time_CLIP.jpg` (time as a picture: a strip of pixels through head, hands and feet, frame after frame,
with the speed under it: even humps are good motion, a step or a red bar is a snap) and `clips.txt` (how they were keyed).
You did not make them. Be specific and hard: this is for a shipped game.

How to watch: `./watch CLIP.mp4` shows 12 frames spread over the clip as ONE picture, `./watch CLIP.mp4 START END` every frame
from START to END seconds (at most 12: 0.4 s) as one picture, each frame labelled. Never attach video frames one by
one: a single video frame costs 5-10k tokens and a burst of them fills your whole context.

**Start with `look_touch_CLIP_1.jpg` and `_2`, cell by cell**, and write down one line for each before you go on: is something cut in two, swallowed, poking out, torn, or not held by the fingers that should hold it? A program found that these parts cross; whether one sees it and whether it matters is yours to say. Then `look_close_CLIP_1.jpg` and `_2`: a loose piece in the air, lining outside, a limb pinched or square?
Asked for "what is wrong" on a whole sheet, reviewers saw nothing of what they saw at once when asked cell by cell. FINE is an answer (cloth on or behind cloth, however its edge runs; skin before skin with no line between them only looks sunk in), and so is MINOR: a sliver, a fleck, an edge ragged by less than a finger.
Then cover every frame of every clip with `./watch`, window by window, and `look_flicker_CLIP.jpg`: compare the five frames of each row; the sixth picture lays the middle three over each other (red, green, blue): even motion leaves thin fringes, a jump a broad one.
**A red ring is measured, not a hint**: the cloth there left the arm's or body's own motion by more than its limit in one frame. In stills it looks like an ordinary change of pose; at 30 frames a second it is a twitch. Report each, SERIOUS from 1.5 times the limit. Cloth, hair or a patch of colour that is different for one or two
frames and then back is the first thing a player sees, and no sheet of spread frames shows it; check each suspicion with `./watch CLIP_close.mp4 START END`. For each clip list problems as `SERIOUS` (anyone would notice: something passing
through the body or cloth, a pop or jerk, a shape or colour that flickers, a foot sliding or sinking, a limb bending wrong, a stiff or robotic read,
dead hands, a pose that does not read, a loop that hitches) or `MINOR` (polish), each with the frame numbers and what
to change, in animator's terms (timing, spacing, arcs, overlap, anticipation, overshoot, silhouette, weight, appeal).

Judge especially:
- Is it alive? Overlap and follow-through (head and arms lag the hips, hair and sleeves settle), no part starting and
  stopping together, holds that still breathe.
- Does it move like a body of her proportions? A chibi (head a quarter to a third of her height): bouncy, snappy, exaggerated, cute. A full-size figure: weight, longer times, hips and shoulders in counterpoint, soft parts that follow and settle, never flap; no doll's bounce. For both: clear silhouettes from both views.
- Hands and wrists: a hand has a clear shape at every rest; no wrist twisted like a rag, no knuckles pointing into the camera for nothing; a raised sleeve lies round the wrist, it does not bare half a forearm or cross the skin.
- Weight and contacts: planted feet stick, the body sinks into each step, landings compress.
- Cloth: do wide sleeves have weight? They hang from the wrist, lag behind the arm, fill in a jump, come to rest; they never float, stand off, jerk, show a hole or their lining outside.

SERIOUS means: a player watching the game, not frame by frame, would notice within the first two or three times the clip plays. A hard eye always finds
more; a list without end teaches nothing. So at most three SERIOUS for the whole set, the ones to fix first, and at most five MINOR a clip.
Give each clip a mark from 1 to 10 (5: a decent indie game, 8: a good gacha game's idle and walk, 10: the best you know).

End with one line per clip: `CLIP: MARK PASS` or `CLIP: MARK FAIL (n serious)`.
