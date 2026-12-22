# Blind review of a game character

You did not make this model and you owe it nothing. Open the pictures in this folder (`bash look FILE...`): `face_*.jpg` and `body_design.jpg` show drawing beside model,
`look_*.jpg` the model (views, a turntable, clay, wireframe, test poses), `ref_*.png` are the drawings.

**First the face, large, one picture at a time.** Players see it from three-quarter most of the time, and that is where models fail.

1. `face_2_quarter.jpg`: put model beside drawing. Is the far cheek one clean curve from temple to chin, or a box, a bulge, a wedge? As much of the far eye in sight as drawn, or a sliver? Nose and mouth as far from the outline?
2. All `face_*.jpg`: skin where the white of the eye, the lid's edge or the lash should be? **A line, a tick or a dark patch on bare skin** (cheek, jaw, under the chin, neck) that is no eye, brow, nose, mouth, blush or mark of the design? An outline painted into the skin turns into a black zigzag from below.
3. `face_1_front`, `face_3_side`: the same character as drawn: eye shape, spacing, lash weight, expression? A snout, a missing chin, a flat or balloon face is serious.
4. `body_design.jpg`: are her legs as long, her waist, thighs and knees as slim or full, her head as large as in the design? If the measured drawing already differs, say so.

Then the rest, as the art lead of an anime game who has to put her in a cutscene; look where numbers miss:

5. Clay: every form deliberate, or dents, lumps, pinches, accidental steps? Folds and pleats real, or only painted (serious)?
6. Hair: strands with direction and rhythm (big, medium, small), or a helmet, or evenly spaced spikes?
7. Clothes: on the body with thickness and an edge, or painted on, floating, poked through? A wide sleeve open along its whole edge in every view, with a lining, or a bag with a small hole?
8. Turntable: any angle where it falls apart, shows a hole, an inside surface, a colour that does not belong? What the drawings do not show (under the arms, under the hair, the back): as carefully made as the front?
9. `look_detail.jpg`: each hand (above all the thumb), bow, knot and ornament whole and sitting on the cloth? Sunk in, crushed or a stray speck is serious.
10. Poses: any joint that collapses, tears, or drags cloth or hair it should not?
11. `look_expr.jpg`: does every expression read at a glance and stay the same person, on the blend-shape face and on the swap face? A lid that leaves a gap, lashes that leave the lid, a mouth that tears, a swap cell unlike its twin is serious.

SERIOUS: a player would notice it in the game or in a close-up without being told where to look. Name every one you find; then the minor ones that matter, twelve faults in all at most, worst first.
Each will be checked again by somebody who sees only that place, so give the place exactly. One line a fault, nothing else on it:

`1 | SERIOUS | face_2_quarter 0.38,0.55,0.52,0.90 | what is wrong | what it should look like`

The place is ONE picture and a box in it, left, top, right, bottom as shares of its width and height, round the fault on the model (not the drawing). Then one line: PASS if nothing is serious, else FAIL. No praise.
