# Which models, and how to reach them

maquette brings no model and no key. It needs one agent that can look at pictures and run commands, and, if you only have a single drawing, one image generator. December 2026.

## The agent

**Recommended: GPT-6.3 Astra** (`gpt-6.3-astra`) at `high` effort. The work is mostly looking: is this lash two pixels too thick, does this sleeve sink into the skirt. Astra sees finer detail than any other model we
tried. We are not affiliated with OpenAI and get nothing for saying so. It is also the only model that has finished a character with this kit so far: if you try another, please tell us how it went.

Ways to it: a ChatGPT plan (sign in with Codex or Freehand, the runs count against the plan), an OpenAI API key, or a gateway that carries it.

`MQ_AGENT` in `config.env` is the command that starts a fresh agent on one task, without questions, in the current folder. It takes the prompt as its last argument, must be able to run shell commands, and must be able to **look at
picture files**. It is used for background runs and for the blind review.

| Program | `MQ_AGENT` | Tried |
|---|---|---|
| [Freehand](https://github.com/microsoft/FreeHand) | `freehand --model gpt-6.3-astra --effort high -p` | yes: it made the first character. Stops after 1000 turns; the kit continues the session |
| [Codex CLI](https://developers.openai.com/codex/cli) | `codex exec --model gpt-6.3-astra -c model_reasoning_effort=high --sandbox danger-full-access --skip-git-repo-check` | short test. Its sandbox blocks the graphics card and `uv`, so Blender hangs in it: it has to run without |
| [Claude Code](https://code.claude.com/docs) | `claude --model opus --effort high --permission-mode acceptEdits --allowedTools Bash,Read,Edit,Write -p` | short test, no whole character yet |
| any other | a command of that shape; a small wrapper script is fine | |

These commands let the agent run shell commands on its own. Read your program's documentation on sandboxing first, and use a container or a spare machine if that worries you.

No `MQ_AGENT` at all also works: the agent you are talking to does the modelling itself, and starts a fresh subagent for the review when `./mq.sh review` tells it to.

**Looking at pictures.** `./mq.sh look FILE` shrinks a picture to a readable size and prints where it is; the agent opens it with its own picture tool. In Freehand it is shown directly. If your program needs a command to show a picture, set `MQ_LOOK`.

**What a run takes.** The first character, from nothing, at the highest effort: 15 hours, 1,438 calls, 154 million input tokens (94% of them cached), 0.79 million output tokens. At OpenAI's list prices of December 2026 that is
roughly 160 to 190 US dollars; on a ChatGPT plan it is usage. The kit has since learned to stop earlier and to start from a finished character (`--base`), which should cost far less; that is not measured yet. All checks passed for the first time after less than five hours.

## The image generator

Only for making a turnaround (front, side, back in one row) out of a single drawing. If you have a turnaround, you need none.

**Recommended: Nano Banana 3** (`gemini-nano-banana-3`), which can draw on a transparent background. Ways to it: the Gemini app by hand, the Gemini API, or a service that carries it (we used Higgsfield). Anything that takes a picture as input and keeps a design
consistent will do, also a local model. A picture without transparency is fine as long as the background is one flat colour: `refs cut` takes it out.

Three ways to use one:

1. **The agent's own image tool**, if it has one: `./maquette refs prompts sheet` prints the prompt and what to attach.
2. **By hand**: the same prompt, pasted into any image app; save the result.
3. **A command**: `MQ_IMAGE` in `config.env`. `{prompt}`, `{aspect}` and `{out}` are filled in, `{images}` becomes the paths of the pictures to attach. For a service with an API, let your agent write a ten-line script of that shape.

```sh
MQ_IMAGE='my-image-tool --prompt {prompt} --aspect {aspect} --image {images} --out {out}'
```

Whatever drew it: look at the turnaround hard before going on. The model can only be as consistent as the pictures it is measured from, and `./maquette task` refuses views that disagree.

## Acting out a new clip (optional)

The best clips come from a film: a video model acts the action out on a render of her, and the kit reads it back as motion (`./mq.sh film-make`, [animation](animation.md)). It takes two things.

**A video model** that takes a **first and a last frame** and holds a still camera for five seconds. We use MiniMax H3 (open weights) with the six-step Pika Flex LoRA in ComfyUI, on our own cards: 1600x896, 5 to 8 minutes a film on an RTX 3080 10 GB with 64 GB of memory. Wan 2.2 acts
stiffer and softens the face. `MQ_VIDEO` in `config.env` is the command: `{image}` is her first frame, `{last}` the last (the same picture), `{prompt}` the action, `{out}` the film to write.

```sh
MQ_VIDEO='my-video-tool --first {image} --last {last} --prompt {prompt} --seconds 5 --out {out}'
```

Without it the kit says which picture and which text to use, and you make the film wherever you like: `./mq.sh film NAME FILE`.

**A point tracker**, AllTracker, fetched by itself on first use (a few GB with PyTorch). It wants a graphics card with 6 GB or more, about a minute a view; on a processor it is slow. To run it on another machine, set `MQ_TRACK`: a command with `{film}`, `{out}` (an .npz) and `{box}` (x,y,width,height of the view), see `kit/mq/track.py`.
