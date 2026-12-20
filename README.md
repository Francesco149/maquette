# maquette

An AI agent models a 3D anime character from one drawing: clean quads, textures, a face with every expression, in Blender.
You bring the drawing, the agent and the models.

https://github.com/user-attachments/assets/88c540b5-bef9-4c29-bb12-edae681e7eb0

*Fifteen hours of work in 74 seconds. Every state is the agent's own; the last turn shows her with her sleeves cut again. [Full size, and how it works](https://francesco149.github.io/maquette/).*

## Use it

Open the agent you use, in an empty folder, and say:

> Read AGENTS.md in https://github.com/Francesco149/maquette and turn my drawing into a 3D model: my-character.png

It checks what is installed, asks you once for what is missing, and goes to work. [AGENTS.md](AGENTS.md) is written for it; you need not read it.

What you need:

- **An agent that can look at pictures and run commands.** We recommend **GPT-6.3 Astra**, in [Freehand](https://github.com/microsoft/FreeHand) or Codex, only because it sees finer detail than any other model we tried. We are not affiliated with OpenAI.
  Claude Code and others can be plugged in; nobody has finished a character with them yet.
- **An image generator**, if you have a single drawing and no front, side and back view. We used Nano Banana 3. Most generators that take a picture as input will do.
- **[Blender](https://www.blender.org/download/) 5.3**, [uv](https://docs.astral.sh/uv/) and ffmpeg, on macOS or Linux. Windows: WSL2 should work, nobody has tried.
- **Patience.** The first character took 15 hours and 154 million input tokens, most of them cached. That is usage on a ChatGPT plan, or roughly 160 to 190 US dollars at API list prices. Which models, how to reach them, what they cost: [docs/models.md](docs/models.md).

To see whether your machine can do it, without any AI and in a few minutes:

```sh
git clone https://github.com/Francesco149/maquette && cd maquette
./maquette doctor
./maquette selftest      # builds, checks, rigs and animates a small test doll
```

## What you get

- `model.glb` and `model.blend`: named parts, all quads, loops at every joint, about 16,000 triangles for a chibi, packed textures for flat or toon shading
- a face with blend shapes under VRM 1.0 names, and a cheaper swap face for small screens, both from the same model
- `model.py`: the character as source code, which builds again from nothing
- a list of everything the agent had to guess

## State of things

| | |
|---|---|
| Modelling a chibi from a turnaround | works: two characters finished so far |
| Full-size figures | the kit has the proportions, nobody has made one |
| Starting a second character from a finished one | works, speed not measured |
| **Rig and animation** | **work in progress.** The ready moves are clean (nothing snaps, cloth included, each joint as steady as in professional clips) but not as natural as a good animator's. Next: a library of good motion to study and to fit to any body |

For animation we recommend **bringing your own library as reference**: `./maquette motion clip.fbx` turns a clip into poses and timing the agent can key from. We are looking for a better way, and
[suggestions are very welcome](https://github.com/Francesco149/maquette/issues). Where it stands: [docs/animation.md](docs/animation.md).

## How it works, in short

The drawing and the 3D scene share one coordinate frame, so the agent reads positions off the drawing instead of guessing them. It writes one source file; a kit turns shapes into clean edge flow; checks say what is wrong and at which
coordinates; at the end a fresh agent reviews it blind. More: [the project page](https://francesco149.github.io/maquette/), [docs/how-it-works.md](docs/how-it-works.md).

Agents started in the background run shell commands without asking you each time. Each works in a folder of its own, but that is not a sandbox: use a container or a spare machine if that worries you.

## Licence

The code is [MIT](LICENSE). What you make with it is yours. Kaede, the character in the film, with her drawing, pictures and film, is not part of the licence. The page's fonts are under the [OFL](site/fonts/OFL.txt).
Not affiliated with OpenAI, Google, Microsoft, Anthropic or the Blender Foundation.
