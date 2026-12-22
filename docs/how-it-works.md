# How it works

Language models draw well and place vertices badly, and a front view hides their mistakes. Everything here follows from that.

1. **The character is one source file.** `model.py` is compiled from nothing at every build: no hand-edited mesh, no patch on a patch. A change is an edit, and any earlier state can be built again.
2. **Pictures and world share one frame.** Height 1, feet at 0, the same in the drawing and in Blender. `zoom` lays a labelled grid over the drawing, `probe` lists every colour edge along a line. The agent reads a number and types it in: it traces, it does not guess.
3. **Edge flow is the kit's job.** A face mask with loops round the eyes and a depth profile measured on professional models; one connected body with rings at every joint; hands with five fingers; blades of hair; cloth with a hem. The agent decides shapes. Where the blocks end, it writes its own.
4. **Paint goes on in picture coordinates.** Every texel knows its place in space, so a polygon traced on the front view lands where it was traced.
5. **Checks say what is wrong, and where.** "Missing at x 0.121..0.146, z 0.31..0.36" can be fixed; "looks off" cannot.
6. **A stranger looks at the end.** A fresh agent that knows nothing of the run judges the pictures as an art lead would. It sees the face large, drawing beside model. Its faults are numbered, and each stays open until a second stranger, shown that place before and after, closes it: whoever mended a fault is no judge of it.

## The checks

| Stage | What |
|---|---|
| shape | outline against the drawing in every view, with the address of the worst spots |
| face | drawn lines in the close-ups; the depth profile inside the range of professional anime faces |
| paint | the right colour in the right place; where no drawing looks, no ink and no stain on bare skin; no two places on one texel in two colours |
| mesh | quads, holes, winding, folds, symmetry, loops at joints, triangles, how it bends |
| expr | lids that really close, no skin folding over, nothing poking through, in every expression |
| review | the strangers |

Why depth is measured: we flattened a finished face on purpose. The front view's line match did not move (0.4155 to 0.4158); the true error of the face tripled. A picture cannot see a bad face. A profile can.

## One face, two ways to move it

`EXPR = Expr(FACE, mouth=...)` gives the one modelled face blend shapes with VRM 1.0 names (blinks, moods, vowels, gaze) for close-ups, and a swap face for small screens: decals whose cells are pictures of the blend-shape face, baked by the kit, so the two can never disagree.

## What the first character taught

- **Two thirds of the time went by after every check was green**, polishing what nobody sees. Hence one review of the whole, then only the places it named, and a rule to stop.
- **Waiting was context, not Blender.** Each call re-reads everything so far: about 25 seconds at 120,000 tokens before a word is written. Short sessions with small contexts beat one long one.
- **More than half of what the agent wrote was its own helper scripts**, the same ones in each run. They are commands now.
- **A green check can be blind.** Four times the pictures showed a fault every check passed. Each became a check. And a sheet of pictures can be blind too: a sleeve that flickers for one frame is on none of twelve spread frames. It took a person
  watching the clip; now a check compares every frame with its neighbours and shows the agent five in a row.
- **Two views of one drawing can contradict each other**, and the model then copies both. Her sleeves were open along their whole edge from the front and closed round the wrist from the side; they could not hang. They were cut again later,
  from the front picture, as the garment is sewn ([how](animation.md#wide-sleeves)).

Two ideas were taken up from [octopus7](https://github.com/octopus7)'s experiments with Astra: a bald head as reference for the face under the hair, and more texture for the eyes.
