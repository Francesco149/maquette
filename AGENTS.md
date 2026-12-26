# maquette: guide for the agent

**If the folder you are in has an `mq.sh`, you are in a workspace: stop reading here and follow that folder's own AGENTS.md.**

You turn one drawing of an anime character into a clean, textured, rig-ready 3D model in Blender, by writing code and looking at
pictures. The person who asked may know nothing about 3D or about models. You run everything; they decide taste, money and time.

## 1. See what is there

`./maquette doctor` says what is installed, set and missing. `./maquette selftest` then proves the whole chain on two test dolls (a chibi, a full-size woman) in a few
minutes, without any AI. Offer to install what is missing (Blender 5.3 or newer, [uv](https://docs.astral.sh/uv/), ffmpeg); do not install
system software without a yes. In Codex, its sandbox blocks the graphics card and `uv`: `./maquette` and `./mq.sh` must run outside it. macOS and Linux are tested; on Windows use WSL2 (not tested yet, say so).

## 2. Ask once, only what you cannot find out

Look first: `doctor`, `config.env`, which agent program you are, which model you run on, whether you have an image tool. Then send **one** message
with only the open questions, each with your recommended answer, and wait. Never ask for an API key in the chat: the person sets it
in their own environment or signs in with the program's own login.

| Open | Ask | Recommend |
|---|---|---|
| No drawing named | Which picture? Is it their design, or may they use it? | one clear full-body picture, nothing cropped |
| The design leaves something open | Only what changes the model: empty hands? what is under the cape? who is she (two sentences help the animation later) | your best guess, stated |
| You are neither Claude Opus nor GPT-6.3 Astra (`doctor` says what you are, if it can tell), and `MQ_AGENT` is not set | Which model shall do the modelling? By a plan, an API key, a gateway? | **Claude Opus** at medium or **GPT-6.3 Astra** at high effort |
| They have neither | Which of the models they have? You yourself are an answer | the strongest one that sees fine detail in pictures. Say that only these two have finished characters so far |
| No turnaround (front, side, back) and no image tool of your own, `MQ_IMAGE` not set | Can they draw or supply one? Else which image generator can they use? | **Nano Banana 3**; any generator that takes a picture as input will do |
| Always: the video model | Nothing to ask, something to **tell**. `doctor` says whether this machine can run one. If it can, say: "I will film her with MiniMax H3 on this machine (about 41 GB to download once, 5 to 8 minutes a film): early on to see whether her arms, hands and clothes read well, later as the model for her movements. Say so if you do not want that." Then set `MQ_VIDEO` ([how](docs/models.md#a-film-of-her)). If it cannot: which service or other machine could they use? Going without is fine | filming: recommended, never required |
| Always, before a long run | Time and cost: a chibi with four clips takes about 8 hours, 0.5 million output and 70 million cached input tokens; full size longer. On a plan that is usage; with an API key it is real money | a run in the background, with a look at it after the face and the body |

How to reach each model, and the exact `config.env` line for each program: [docs/models.md](docs/models.md). Why these: they see
fine detail in pictures, and this work is looking. The project has no affiliation with OpenAI, Google, Microsoft or anyone else named here.

Write the answers into `config.env` (copy `config.example.env`), so that nobody is asked twice.

## 3. The turnaround

The modeller measures front, side and back, so these must be flat, level, and agree with each other.

1. They have one: go to 3. Else `./maquette refs draw sheet DRAWING work/NAME --heads 2.5 --note "..."` (`--heads`: how many heads tall she is; 6.5 for full size). With an image tool of your own instead:
   `./maquette refs prompts sheet --note "..."` prints the prompt, what to attach and the shape. Make three.
2. Look at all three beside the drawing: same face and clothes, arms away from the body, same heights in every view, no ink rim, nothing invented. **Sleeves have one cut**: a wide sleeve whose outer edge is long in front is open just as tall from the side (image
   models like to close it into a round cuff with a sealed bag; that is another garment, it cannot hang, and the model copies it). **Show the best
   one to the person and get a yes**: everything after it copies it. 
   **Her build too**: image models shorten and thicken legs and enlarge heads, and every gate then enforces it. `refs cut SHEET work/NAME front side back side_r`, then `./maquette refs compare DRAWING work/NAME/front.png work/NAME/design_check.jpg` puts both at one height with rulers; read chin, shoulder, waist, crotch, knee off it
   and run it again with `chin=.79/.78 knee=.27/.25 ...` (drawing/turnaround): it warns over 4%. A width it cannot measure (tail, arm) you give: `knee=.27*.07/.25*.08`. **Over 4%, do not draw the sheet again, it drifts again**: `refs bend FRONT SIDE BACK work/NAME/bent MARKS` moves the views to the drawing's heights,
   `refs draw views work/NAME/bent DRAWING OUT` draws each once more over that; cut, compare. **Show the person design_check.jpg before anybody models** and get a yes.
3. The heads, a square picture each, drawn over the enlarged head of its own view: `refs draw extra SHEET DRAWING work/NAME` (whole body `q`, `a65`, `bald`: only to look at), cut `q`, then `refs draw heads FRONT SIDE Q DRAWING work/NAME --heads 2.5` and cut each. (Own image tool: `refs crop`, `refs prompts front side back head_front head_side head_q`.)
   **At full size they are not optional**: in the sheet her face is 100 pixels wide. `task` lays them over the sheet (look at `face_check.jpg`) and refuses one that is too small or whose eyes, mouth or crown sit more than 0.4% of her height elsewhere: draw it again. `head_q`, the view players see most, is measured too: pupil to pupil in `head_front` and `head_q`, in pixels.
   **Three drawn heads are never one; a head that turns in a film is.** `refs turn BALD work/NAME/turn right=X,Y left=X,Y nose=X,Y chin=X,Y` (front of `bald`, no animal ears), then `refs around FRONT BACK work/NAME/turn right=X,Y left=X,Y`: `head_q`, to use or draw over. **Right up to about 60 degrees; its profile is an animal's (no lips, no chin): take only the depth of eye and cheek from it.** Keep the drawn side head, cut out eye, lash, brow and blush, fill the skin, set them there.
   `refs onehead --turn work/NAME/turn q:40:PUPILS=FILE ...` names drawn heads to throw away; `task --bald-turn work/NAME/turn`. No video model: `refs onehead right=X,Y/-/X,Y left=... nose=... mouth=... chin=... heads=F.png,S.png,Q.png`
4. `./maquette task NAME --kind chibi|full --front F --side S --back B --eye Z --face-front HF --face-side HS --face-q HQ --pupils 412/305 --design DRAWING --marks 'MARKS' --look original=DRAWING q=... bald=... --folds '{"skirt": 12}' --parts held --brief "..."`; `--asym` if the design is lopsided, `--contour .001` if no ink was drawn round her (default .0024)
   `--eye`: height of the eye line, 0 at the feet, 1 at the top of the hair. `--folds`: parts whose pleats must be real geometry. `--parts`: names that must exist. It checks the views against each other and
   names the one to draw again. `side` is her left side: nose to the LEFT edge of the picture.

## 4. The model

`./maquette new TASK LABEL` makes the workspace `runs/LABEL`. Then one of:

- **You model**, if you run on a model fit for it: go into the workspace and follow its AGENTS.md from there on.
- **A separate agent models**: `./maquette new TASK LABEL --go` starts `MQ_AGENT` in the background. `./maquette status LABEL` every few minutes: gates passed, commands so far, time at work and time spent waiting for a Blender slot, last change; `./maquette journal LABEL restore ID DIR` brings back her source as it was before any command. If nothing has changed for
  half an hour, read the end of `run.log`.

**Let somebody else draw her, early** (recommended, needs `MQ_VIDEO` or a service the person has). As soon as body, hands, clothes and hair stand, `./mq.sh film-look` in her workspace has a video model film the unrigged model: hands up and
turned, arms over the head, a wide step, a deep bow. A modeller who only compares with three still pictures sees nothing of what those hide, and gets used to it: the rig had shrunk Kaede's forearms by a third, no check and no review noticed, and the first film showed it. The modelling agent does this by itself (GUIDE.md step 6);
if you model or supervise, look at `out/look_drawn_*.jpg` yourself.

Headless agents run shell commands without asking. Tell the person that before the first `--go`; the workspace is a folder of its own, not a sandbox.

`--base OTHER` starts from a finished character: her body, hands, face and expressions stay, only what is new is modelled. Much less work for a second one.

Done means: `./mq.sh check` passes, `./mq.sh done` says `open faults: 0` (a blind reviewer named them, and a second one, not the modeller, closed them; read the reasons in `NOTES.md` for any that stay), and **you have looked at
every `out/look_*.jpg` yourself**. Then show the person `look_turn.jpg`, `look_face.jpg`, `look_expr.jpg`, read them the "Guessed" list from `NOTES.md`, and give them `out/model.glb` and `out/model.blend`.

## 5. Rig and animation: work in progress

Say this before you start: **rig and animation work and come out clean; how natural they are depends on where the motion comes from.** Clips read off a film of her come out best, then library clips, the hand-written ready moves last. Weights may want painting.

1. `./maquette rig FROM LABEL --go`: skeleton (VRM names), weights, a check of the rig in eleven poses, idle and walk on trial, a few minutes without AI; then an agent looks at it and finishes it by `kit/RIG.md` (half an hour). Without `--go` it says what failed: do that work yourself in `runs/LABEL`.
   **Do not go on to films and clips before every gate of `out/rig_report.md` passes and you looked at `out/look_rig.jpg`**: what is wrong there is wrong in every clip.
2. Which actions do they want? `kit/ACTIONS.md` says which of the 38 library clips shows each and what her clothes allow; `moves.play` fits one to her. Ask too whether they have an animation library they may use (Mixamo, mocap, a pack
   they bought: glb, fbx, bvh, vrm, blend): `./maquette motion FILE [CLIP] --out runs/LABEL/motion` adds a clip under its name. Their files stay out of git.
   **Best of all: a film.** A video model with a first and a last frame acts it out on a render of her, seen by three cameras at once, and the kit reads body and face back (`./mq.sh film-make`; `MQ_VIDEO`, [models](docs/models.md)). Ask which video model they can use.
3. `./maquette animate LABEL 'who she is, in two sentences'`: one agent a clip, with sharp eyes (Opus at medium will do: xhigh is a touch smoother, half as slow again): what a film leaves open is fingers, touches, cuffs and small things in the face. `./mq.sh vary` bakes many candidates of an arm, a hand, a sleeve side by side under the film, measures and ranks them, and takes the best of each side: an hour a clip instead of a day; or do a clip yourself by `runs/LABEL/ANIM.md`. Then `./maquette join LABEL NAME`.

What is known to be weak and what would help: [docs/animation.md](docs/animation.md).

## Rules

- `runs/`, `tasks/`, `work/`, `config.env` and every model file are ignored by git: people's characters and settings never enter the repo. Check `git status` before any commit.
- Do not edit the kit inside a workspace. A fault in it: fix `kit/` here, run `./maquette selftest`, offer the person a pull request.
- Report what is so: gates that fail, what the review said, what you guessed. A green report does not replace looking.

## The repo

| Path | What |
|---|---|
| `maquette` | the commands (`./maquette help`) |
| `kit/` | what every workspace gets a copy of: `GUIDE.md` and `CRAFT.md` (modelling), `RIG.md` (finishing a rig), `ANIM.md` and `ACTIONS.md` (animation; what each action looks like, measured), `library/` (motion made by people, for any body), `mq.sh`, `mq/` (the code) |
| `kit/mq/` | every file says in its first lines what it does. **Model**: `geom` blocks, `limbs` arm, leg and hand, `paint`, `expr`, `build`; checks `gates` `inspect_mesh` `faceform` `unseen` `bare` (the body under the clothes); `headfit` `lean` `headfilm` (her head against drawings and films), `film_look`, `review`. **Rig**: `rig` `sort` (what each garment is, by its shape) `poses` `rig_check` `soft` `fasten`. **Clips**: films in and out `still` `filmpts` `track` `filmfit` `filmclip` `filmcloth` `facemap` `facedict` `faceread` `mouthtrace`; `clip` the solver, `armfacts` what an arm can do, `library` `moves` `adjust` `vary` `varyshot`; `prop` `hands` what she holds; `sleeve` `steady` `fall` `takes` cloth; `slip` slipped garments; `hems` a skirt over her legs; `lies` hair on her; checks `anim_check` `crossed` `flicker` `slice`; looking close `hand` `beside` `eye` `touch`. Around it: `journal` (every command, her source state by state: `./maquette journal LABEL`), `slot` (how many Blenders at once), `dress` (mix finished characters) |
| `tools/` | pictures into tasks, reference motion, films from your own ComfyUI (`comfy_film.py`), background runs |
| `examples/doll/`, `examples/doll_full/`, `examples/hands/` | the test dolls, chibi and full size: the building blocks in 80 lines each; a bare figure for arms and hands (`tools/hands.sh OUTDIR 2.5 4 6.5`: built, rigged, every hand shape drawn) |
| `docs/` | [models](docs/models.md), [animation](docs/animation.md), [how it works](docs/how-it-works.md), [more characters from the parts of one](docs/parts.md) |
| `site/` | the project page |

Style: small files, dense code, comments say why. `kit/*.md` is written for the modelling agent: every line there costs context in every call of a run, so add a line only for something a run got wrong.
