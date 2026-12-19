"""Ready moves in the character's own measures: the finished clips of earlier characters, opened up as parameters. Start from one,
then make it hers: change the parameters, add a `c.layer()`, or key over it. Sizes scale with her leg (U: 1 for the first character).
  c = moves.walk('walk')      (also march, idle, jump, greet) the feet, hips, spine, head and arms of a good walk, with no tuning of contacts
Every function returns the Clip. Angles as in ANIM.md; `arm` mirrors twist, roll and side for the right arm."""
Clip = None; BODY = {}; chan = None; ankle_up = None                                                        # set by clip.py
HANG = 34.                                                                   # the first character's: the angles below were keyed for it
def U(): return BODY['leg'] / .305

REST_ROLL, REST_BEND, REST_SIDE = -40, 10, 0                                    # forearm roll, wrist bend and side of the hand on the sash

def follow(c, head=2.6, wrists=2.2):
    """Overlap: the spine, head, arms and fingers trail the hips by fractions of a frame up to a few frames."""
    c.drag.update({'spine': .35, 'chest': .85, 'upperChest': 1.1, 'neck': head - .6, 'head': head})
    for sd, t in (('L', 0.), ('R', .6)):
        for g, d in (('arm', .9), ('elbow', 1.45), ('forearm', 1.6), ('hand', wrists), ('fingers', wrists + .4), ('thumb', wrists + .2), ('index', wrists + .1),
                     ('middle', wrists + .3), ('ring', wrists + .6), ('little', wrists + .85)): c.drag[g + sd] = d + t
    return c

def body(c, f, x=0, y=0, z=0, hip=(0, 0, 0), back=(0, 0, 0), look=(0, 0, 0)):
    """Hips moved by x y z (thousandths of her height at U 1); hip, back, look = (bend, side, turn) of the hips, the spine in all, the head in all."""
    u = U() * .001; c.key(f, root=(x * u, y * u, z * u))
    for g, w, (b, s, t) in (('hips', 1, hip), ('spine', .22, back), ('chest', .48, back), ('upperChest', .30, back), ('neck', .27, look), ('head', .73, look)):
        c.key(f, {g + '.bend': b * w, g + '.side': s * w, g + '.turn': t * w})

def arm(c, f, s, out, fwd, twist=0, elbow=20, roll=0, bend=0, side=0, curl=24, spread=4, up=0, reach=0):
    m = 1 if s == 'L' else -1; w = max(0., BODY.get('hang', HANG) - HANG); out += w * max(0., min(1., (80 - out) / 35.))      # a wider skirt: the hanging arm further out, the raised arm as keyed
    c.key(f, {f'arm{s}.out': out, f'arm{s}.fwd': fwd, f'arm{s}.twist': m * twist, f'elbow{s}': elbow, f'forearm{s}.twist': m * roll, f'hand{s}.bend': bend, f'hand{s}.side': m * side,
              f'fingers{s}.curl': curl, f'fingers{s}.spread': spread, f'thumb{s}.curl': .34 * curl + 1, f'index{s}.curl': curl * .68, f'ring{s}.curl': curl * 1.08,
              f'little{s}.curl': curl * 1.18, f'shoulder{s}.up': up, f'shoulder{s}.fwd': reach})

def walk(name='walk', frames=28, step=.58, bounce=1., sway=1., twist=1., lean=1.5, narrow=.12, out=27., swing=1., elbow=1., head=1., strike=20., off=36., lift=.15, toe_out=4., face=.2):
    """Two steps. step: step length in leg lengths; out: how far the upper arms hang from the body; swing: how far they swing;
    narrow: how far the feet come toward the middle line (0..1); lift: of the swinging foot, in leg lengths."""
    L = BODY['leg']; st = step * L; H = frames / 2; c = Clip(name, frames, loop=True, travel=(0, -2 * st, 0)); follow(c, 3.2, 2.4); e = lambda x: x * H / 14.
    for s, i, j in (('L', 0, 1), ('R', H, -1)):
        c.plant(s, i, i + e(17.2), at=(-j * narrow * BODY['ankle'], -st * i / H - st * .50), yaw=j * toe_out, strike=strike, off=off, roll=(e(3.2), e(5.5)), lift=lift * L, out=.08 * L)
        u = bounce
        dp = 1 + .12 * j                                                  # the second step lands a little lighter
        body(c, i, 1 * j * sway, 0, -20 * u - 2, (1, .3 * j * sway, -4 * j * twist), (lean + 1, 1 * j * sway, 8 * j * twist), (-2 * head, 1.6 * j * sway, -3 * j * twist))
        body(c, i + e(3), 13 * j * sway, 0, -32 * u * dp, (2, 2.2 * j * sway, -3 * j * twist), (lean + 4.5, 1.6 * j * sway, 7 * j * twist), (1.5 * head, 1.6 * j * sway, -3.4 * j * twist))
        body(c, i + e(7.4), 20 * j * sway, 0, -6 * u, (0, 2.6 * j * sway, 0), (lean - 1.5, -2.6 * j * sway, 0), (-2.4 * head, -2.4 * j * sway, 0))
        body(c, i + e(10.4), 12 * j * sway, 0, 4 * u, (0, 1.2 * j * sway, 2.6 * j * twist), (lean - .5, -1.2 * j * sway, -5 * j * twist), (-4.2 * head, -1 * j * sway, 2 * j * twist))
        o = out; w = swing * (1 if j > 0 else .9); el = elbow; h = 1 if j > 0 else .82     # this side's arm is back when this side's foot lands, forward half a cycle later; never twins
        for d, a in ((0, (o + 2, -17 * w, -12, 9 * el, 6, -3, 6, 15, 6, -1.5, -4)), (e(2.6), (o + 3, -20 * w, -14, 7 * el, 7, -9, 8, 13, 7, -2, -5)),
                     (e(5.5), (o + 1, -12 * w, -8, 14 * el, 4, 12 * h, 6, 26, 5, -1, -2)), (e(9), (o - 1, 6 * w, 4, 27 * el, -2, 16 * h, 3, 33, 4, .5, 1)),
                     (e(13.6), (o - 2, 24 * w, 16, 42 * el, -9, 2, -3, 24, 5, 2, 4)), (e(16.4), (o - 1, 28 * w, 18, 44 * el, -11, -12 * h, -6, 14, 8, 2, 5)),
                     (e(20), (o, 17 * w, 11, 34 * el, -7, -15 * h, -4, 17, 7, 1, 2)), (e(24), (o + 1, -2 * w, -2, 19 * el, 0, -8, 2, 22, 5, -.5, -1))):
            arm(c, (i + d) % frames, s, *a)
    for f, h in ((0, face), (.3, face * 1.4), (.65, face * 1.1)): c.key(f * frames, {'face.happy': h})
    return c

def march(name='march', frames=26, step=.57, bounce=1., sway=1., twist=1., out=47., swing=1., head=1., lift=.17, apart=.092, face=.25):
    """The big walk: a proud, bouncy step with the arms held wide and swinging, knees high, the chest turning against the hips (the first character's
    first walk). For a cheerful or cocky character, a parade, a small child's walk; `walk` is the everyday one.
    apart: how far each foot stands outside its rest place, in leg lengths."""
    L = BODY['leg']; st = step * L; H = frames / 2; c = Clip(name, frames, loop=True, travel=(0, -2 * st, 0)); follow(c, 3.85, 2.45); e = lambda x: x * H / 13.; u = bounce
    for s, i, j in (('L', 0, 1), ('R', H, -1)):
        c.plant(s, i + e(.4), i + e(14.6), at=(j * apart * L, -st * i / H - st * .58), yaw=j * 3, strike=9, off=31, roll=(e(1.6), e(2.8)), lift=lift * L, out=.02 * L, drop=24)
        body(c, i, 0, 0, -21 * u, (0, 0, -4 * j * twist), (5, 1 * j, 13 * j * twist), (-5.2 * head, 2 * j * sway, 4 * j * twist))
        body(c, i + e(2.6), 13 * j * sway, 1, (-31 + 1.5 * j) * u, (0, 1.3 * j * sway, -3 * j * twist), (7, 1.7 * j, 10 * j * twist), (-2.7 * head, 2 * j * sway, 4.4 * j * twist))
        body(c, i + e(7), 20.8 * j * sway, -1, (-5.2 - .5 * j) * u, (0, 1.65 * j * sway, 0), (1.2, 2.35 * j, -1 * j * twist), (-2.8 * head, -3.6 * j * sway, -.4 * j * twist))
        body(c, i + e(10.8), 11 * j * sway, -.5, (-10.65 - 1.15 * j) * u, (0, .6 * j * sway, 3 * j * twist), (3, 1.4 * j, -11 * j * twist), (-5.5 * head, -2.3 * j * sway, -4.2 * j * twist))
        o, w = out - 47., swing
        for d, a in ((-.85, (46 + o, -12.8 * w, -42, 2, 30, -1, 7, 17, 6, -4, -4)), (2.1, (47 + o, -5 * w, -31, 4, 24, 4, 10, 19, 6, -2, -3)), (6.6, (49.5 + o, 10 * w, 14, 20, -13, 1, 5, 23, 4, -.9, 0)),
                     (12.8, (47 + o, (39 + 2 * j) * w, 14, 42 + j, -13, 9, -7, 29 + j, 3, 4, 5)), (18.2, (49 + o, 16 * w, 22, 32, -18, 9, -3, 23, 4, 3, 2)), (22, (47 + o, -4 * w, -14, 12, 13, 1, 1, 20, 5, -3, -3))):
            arm(c, (i + e(d)) % frames, s, *a)
    for f, h, aa in ((0, 1., .13), (4, 1.28, .09), (9, .72, .18), (17, 1.4, .12), (22, .88, .21)): c.key(f * frames / 26., {'face.happy': h * face, 'face.aa': aa})
    return c

def on_sash(c, f, w=1., dx=0., dy=0., dz=0.):
    """Her left hand lies on the sash: the wrist solved to it, the palm on the cloth, fingers soft and pointing in and a little down."""
    x, y, z = BODY.get('sash', (.035, -.08, -.02)); h = BODY.get('hand', .08); c.hand_ik('L', 'chest'); c.key(f, {'handL.w': w, 'handL.x': x + h * .55 + dx, 'handL.y': y - h * .12 + dy, 'handL.z': z + h * .04 + dz})

def settle(c, f, look=(-2.2, 3.8, 2), happy=.17):
    """The resting stance both one-shots and the idle start and end in: one hand laid on the sash, the other hanging, weight even, head a little tilted."""
    body(c, f, 0, 0, -5, (0, 0, 0), (1.2, -1, 1.2), look); on_sash(c, f)
    arm(c, f, 'L', 40, 30, 40, 72, REST_ROLL, REST_BEND, REST_SIDE, 14, 5, 1.2, 3); arm(c, f, 'R', 34, 3, 40, 26, -34, 8, -2, 24, 4, 0, 0); c.key(f, {'face.happy': happy})

def idle(name='idle', frames=96, breath=1., shift=1., gesture='collar', tilt=1., happy=.17, dart=1.):
    """Breath, a weight shift, a glance that the eyes start and the head follows, one gesture on the way, a blink on the way back. A loop.
    gesture: 'collar' (a hand comes up from the sash and tidies her lapel), 'none'."""
    k = frames / 96.; c = Clip(name, frames, loop=True); follow(c, 2.4, 2.4); c.stand(); settle(c, 0, happy=happy); b = breath; w = shift
    for f, x, y, z, hip, back, look in (
        (10, 4, -2, 0, (0, -.5, -1), (-3.2 * b, -1, 2), (-1.6, 4.4, 2)), (18, 8, -3, -1, (0, -.9, -1), (-2.4 * b, .6, 2.6), (-1.2, 2.2, 1.5)), (24, 13, -3, -7, (0, -.2, -2), (2.4, -.4, 6), (-1.5, 3.2, 8.5)),
        (33, 23, 1, -7, (0, 1.3, -3), (.6, -2.6, 10), (1.5, 11.5 * tilt, 13)), (42, 22, 1, -8.5, (0, .8, -2), (1.8, -2.4, 9), (3.5, 11 * tilt, 11)), (50, 10, -2, -11.5, (0, -1, -1), (4.4, .8, 4), (2.6, 5.5, 4)),
        (58, -6, -3, -7, (0, -.7, 1), (-.8 * b, 2.2, -2), (-2.6, -2, -2)), (67, -20, 2, -3, (0, 1.1, 2), (-2.8 * b, 1.6, -6), (-1.6, -6.5, -5)), (78, -13, 0, -6.5, (0, 1.2, 1), (2.6 * b, -.8, -3), (-.4, -2, 0)), (88, -4, 1, -3, (0, .4, .6), (-.4, -.6, 0), (-2.4, 2.2, 2))):
        body(c, f * k, x * w, y, z, hip, back, look)
    A = lambda f, s, *a: arm(c, f * k, s, *a)
    for f, up in ((10, 4.2), (24, .8), (58, 3.4), (67, 4.4), (78, 1.)): A(f, 'L', 40 + (up - 2) * .4, 30, 40, 72, REST_ROLL, REST_BEND + (up - 2) * .8, REST_SIDE, 14 + (up - 2) * 2.4, 5, up * b, 3)
    if gesture == 'collar':                                                # the eyes lead; fingertips to the lapel, a tiny tug, let go, the wrist falls before the elbow
        A(26, 'L', 41, 34, 38, 76, -38, 6, 1, 18, 5, 2.4, 4); A(31, 'L', 47, 54, 23, 100, -14, 4, 6, 24, 6, 4.6, 8); A(36, 'L', 52, 62, 14, 112, 16, 14, 6, 38, 3, 5.2, 9); A(40, 'L', 53, 60, 14, 112, 16, 20, 4, 48, 2, 4.6, 8)
        A(44, 'L', 52, 60, 15, 110, 16, 8, 6, 24, 7, 4.2, 8); A(49, 'L', 46, 48, 26, 92, -8, 20, 3, 30, 4, 2.4, 5); A(55, 'L', 41, 34, 38, 72, -36, 12, 0, 24, 4, 1.4, 3)
        lx, ly, lz = BODY.get('lapel', (.02, -.08, .05)); hl = BODY.get('hand', .05); T = lambda f, x=0., y=0., z=0.: c.key(f * k, {'handL.w': 1., 'handL.x': lx + hl * .62 + x, 'handL.y': ly - hl * .36 + y, 'handL.z': lz - hl * .22 + z})
        on_sash(c, 25.5 * k); T(30, .022, -.03, -.03); T(34.5, .004, -.006); T(36.5); T(39, .003, -.007, -.006); T(41, .002, -.003, -.003); T(43.5, .004, -.010, .003); T(48.5, .018, -.028, -.045); on_sash(c, 54.5 * k, dy=-.004, dz=.006); on_sash(c, 57.5 * k)
    for f, a in ((13, (35, 5, 40, 31, -34, 10, -2, 24, 4, 3.4 * b, 0)), (24, (36, 4, 40, 30, -34, 14, -5, 30, 3, .8, 0)), (36, (41, 11, 33, 27, -34, 4, 2, 18, 6, 2.4, 2)), (45, (40, 9, 36, 29, -34, 8, -1, 22, 5, 1.8, 2)),
                 (54, (36, 5, 40, 30, -34, 16, -6, 32, 3, .6, 1)), (62, (37, 9, 37, 34, -32, 9, -2, 25, 4, 2.8 * b, 1)), (71, (36, 9, 36, 33, -33, 5, 0, 20, 5, 2.4, 1)), (82, (34, 4, 40, 30, -34, 13, -5, 29, 3, .6, 0))): A(f, 'R', *a)
    d = dart
    for f, ch in ((0, {'lookLeft': 0, 'lookUp': 0}), (16, {'lookLeft': 0, 'lookUp': 0}), (18, {'lookLeft': .95 * d, 'lookUp': .3 * d}), (24, {'lookLeft': .9 * d, 'lookUp': .28 * d}), (30, {'lookLeft': .45 * d, 'lookUp': .05}), (42, {'lookLeft': .4 * d, 'lookUp': 0}), (47, {'lookLeft': 0, 'lookUp': 0}),
                  (14, {'happy': happy * .8}), (34, {'happy': happy * 2.2}), (43, {'happy': happy * 2.}), (46.5, {'happy': 0, 'blink': 0}), (49.2, {'blink': 1}), (53, {'blink': 1}), (55, {'blink': .55}), (58, {'blink': 0}), (61, {'happy': happy * .9}), (63, {'lookRight': .3 * d}), (59, {'lookRight': 0}), (70, {'lookRight': .25 * d}), (78, {'lookRight': 0}),
                  (79, {'blink': 0}), (80.5, {'blink': 1}), (81.2, {'blink': 1}), (83.2, {'blink': 0}), (22, {'aa': 0}), (27, {'aa': .16}), (34, {'aa': .04}), (40, {'aa': 0})):
        c.key(f * k, {'face.' + q: v for q, v in ch.items()})
    return c

def jump(name='jump', frames=45, height=1., squash=1., tuck=1., arms=1., land=None, reach=18.):
    """land: the frame the feet meet the floor (None: when her hips have come down to where her legs reach it). In place, standing to standing: coil with the arms swept back, push through the toes, float with one knee up, land on the balls of the feet, sink, recoil."""
    k = frames / 45.; c = Clip(name, frames); follow(c, 2.7, 1.8); c.spring('skirt', stiff=.5, damp=.36, grav=.64, limit=25); c.spring('sleeve', stiff=.075, damp=.14, grav=.85, limit=55); h = height; q = squash * min(1., max(.45, BODY.get('hem', .3) / .078 / U())); K = lambda f: f * k      # a floor-length skirt lets her crouch as deep as its hem is high
    for f in (0, 1, 42, 45): settle(c, K(f))
    for q_ in 'wxyz': c.keys['handL.' + q_].pop(float(K(1)), None)          # the hand is already leaving the sash at frame 1
    ZK = ((12.8, 13), (15, 92 * h), (19.8, 146 * h), (22.6, 130 * h), (25.4, 74 * h), (27.6, 12), (29.4, -34 * q), (31.8, -66 * q))
    if land is None:                                                       # the moment the falling hips are a nearly straight leg above the pointed foot
        t = Clip('_land', 60); [t.key(f, {'z': z * .001 * U()}) for f, z in ZK]; land = 24.
        while land < 29. and BODY['hip'] + chan(t, 'z', land) - ankle_up(-26) > .955 * BODY['leg']: land += .1
        from sys import modules
        for m in ('__main__', 'mq.clip'): getattr(modules.get(m), 'CLIPS', {}).pop('_land', None)
    for s, j in (('L', 1), ('R', -1)):
        c.plant(s, 0, K(12.4), off=36, roll=(0, K(4.8))); c.plant(s, K(land), frames + 1, strike=-26, roll=(K(3.4), 0))
        for f, a in ((11, (4, 8, -20)), (12.4, (9, 25, -36)), (13.4, (7, 20, -38)), (15.4, (7, 19, -33)), (18.2, (18 + 8 * j * tuck, 42 + 12 * j * tuck, -16 + 8 * j)), (21, (24 + 13 * j * tuck, 54 + 18 * j * tuck, -8 + 12 * j)), (23.4, (21 + 8 * j * tuck, 46 + 10 * j * tuck, -10 + 6 * j)),
                     (25.4, (11 + 3 * j, 24 + 3 * j, -25)), (land, (8, reach, -26)), (31, (10, 20, 0))):
            c.key(K(f), {f'leg{s}.fwd': a[0], f'knee{s}': a[1], f'foot{s}': a[2], f'leg{s}.out': BODY['legL'][0] + (2.4 + 1.4 * (j > 0)) * min(1., max(0., (f - 13) / 5.)) * min(1., max(0., (26.5 - f) / 4.))})
    c.air(K(12.4), K(land), K(5.5))
    for f, x, y, z, hip, back, look in (
        (2.8, -1, 1, -2, (0, 0, 0), (-2.4, 0, 0), (-3, 4, 3)), (6, 1, 10, -26 * q, (3, -2, -1), (9, .5, 4), (5, 3, 2)), (8.8, 2, 18, -56 * q, (7, -2, 0), (17, -1, 6), (-3, 4, 0)), (10.3, 1, 13, -33 * q, (4, -1.5, -1), (11, -1, 5), (-1, 4, 0)),
        (11.6, 0, 6, -9, (0, -1, -1), (3, 0, 5), (2, 3, 1)), (12.8, 0, 2, 13, (-2, 0, -1), (-3, 0, 6), (1, 2, 3)), (15, 2, -3, 92 * h, (-2, .6, 3), (-5, 1, 14), (-6, 1, 8)), (19.8, 4, -7, 146 * h, (0, 1, 4), (0, .5, 24), (-5, -2, 15)), (22.6, 3, -6, 130 * h, (1, .8, 2), (3, 1, 22), (-3, 2, 14)),
        (25.4, 1, -4, 74 * h, (0, 0, -1), (4, 2, 14), (1, 2, 9)), (27.6, 0, -1, 12, (0, 0, 0), (4, 1, 5), (2, 1, 2)), (29.4, -1, 12, -34 * q, (4, 2, 0), (16, -1, -3), (3, -2, 2)), (31.8, 0, 20, -66 * q, (9, 2, 0), (20, 0, -7), (6, -5, 5)), (33.2, -1, 19, -60 * q, (8, 2.2, 0), (19, -1, -7), (8, -4, 5)),
        (35.2, -2, 12, -34 * q, (4, 2.4, 1), (11, -2, -5), (5, -2, 4)), (37.6, -2, -3, 4, (-1, 0, -1), (-4.5, -2, 2), (-7, 5, 1)), (40.6, -1, 0, -10, (.6, 0, 0), (3.4, -1.4, 2), (1.2, 4, 2))): body(c, K(f), x, y, z, hip, back, look)
    A = lambda f, s, *a: arm(c, K(f), s, *a); m = arms; on_sash(c, 0); on_sash(c, K(9.6), 0., dy=-.04, dx=.03); on_sash(c, K(33), 0., dy=-.03); on_sash(c, K(45))
    for f, a in ((2, (41, 26, 36, 62, -39, 6, -2, 17, 5, 2, 3)), (4.2, (45, 10, 22, 50, -27, -4, 2, 18, 6, 2.4, 0)), (6.4, (50, -16, 6, 38, -20, -14, 8, 24, 4, 0, -5)), (8.8, (52, -40 * m, -14, 24, -12, -22, 14, 30, 3, -1, -9)), (10.8, (55, -24 * m, -20, 14, -5, -6, 10, 26, 4, 1, -6)), (13, (68, 4, -27, 20, 0, 10, 6, 18, 7, 4, 0)),
                 (15.6, (87, 8, -38, 19, -4, 12, 6, 9, 10, 7, 1)), (18.2, (101, -6, -52, 15, -4, 0, 5, 3, 12, 9, 0)), (21, (98, -12, -56, 16, -2, -10, 4, 4, 13, 7, -1)), (24, (103, -11, -56, 15, -3, -15, 0, 6, 11, 7, 0)), (26.4, (91, 1, -35, 21, -10, -8, -2, 13, 9, 5, 1)), (28.8, (77, 12, -12, 29, -16, 0, -4, 21, 6, 2, 3)),
                 (32.4, (59, 20, 14, 40, -18, 12, 5, 32, 3, 1, 3)), (35.4, (49, 10, 32, 38, -24, 10, 5, 26, 3, 1, 0)), (38, (45, 16, 37, 50, -30, 0, 1, 14, 7, 3, 1)), (40.8, (41, 27, 41, 64, -38, 8, 0, 22, 4, 1.6, 3))): A(f, 'L', *a)
    for f, a in ((3, (38, 4, 32, 26, -28, 8, 0, 26, 3, 2, 1)), (6.2, (46, -20, 10, 16, -6, -10, 8, 28, 2, -1, -5)), (8.8, (48, -44 * m, -10, 9, 6, -20, 13, 32, 1, -1, -9)), (11, (54, -22 * m, -10, 15, 0, -4, 10, 27, 3, 1, -5)), (13.4, (71, 12, -14, 24, -8, 10, 7, 19, 6, 4, 1)),
                 (16, (93, 28, -24, 26, -14, 8, 5, 11, 9, 7, 4)), (18.8, (111, 27, -37, 17, -13, -6, 12, 4, 11, 9, 4)), (21.6, (122, 20, -42, 20, -13, -20, 14, 3, 12, 11, 3)), (24, (111, 28, -33, 18, -14, -15, 9, 7, 11, 6, 3)), (26.6, (92, 32, -17, 26, -16, -6, 3, 13, 8, 3, 3)), (29.2, (73, 27, 2, 33, -17, 0, 3, 21, 5, 2, 4)),
                 (33, (57, 22, 20, 38, -21, 14, 2, 32, 2, 2, 3)), (36, (46, 8, 32, 28, -26, 6, 0, 24, 2, 2, 0)), (39, (38, 1, 38, 28, -33, 2, 1, 20, 5, 1, 0)), (41.4, (34, 3, 40, 31, -34, 14, -5, 31, 3, 0, 0))): A(f, 'R', *a)
    for f, hp, b, sp, aa, o in ((3, .13, 0, .2, 0, .16), (6, 0, .12, 0, 0, .06), (8, 0, 1, 0, 0, 0), (10.2, 0, 1, 0, 0, 0), (12.8, 0, 0, .45, .12, .4), (16, .2, 0, .1, .5, .12), (19, .5, 0, 0, .6, 0), (23, .55, 0, 0, .46, 0), (26, .3, 0, 0, .27, 0), (28.4, .1, .1, 0, .1, 0), (30, 0, 1, 0, .04, 0), (32.6, 0, 1, 0, 0, 0), (35.4, .3, 0, 0, 0, 0), (38.5, .42, 0, 0, .12, 0), (43, .17, 0, 0, 0, 0)):
        c.key(K(f), {'face.happy': hp, 'face.blink': b, 'face.surprised': sp, 'face.aa': aa, 'face.oh': o})
    return c

def greet(name='greet', frames=72, size=1., waves=3, bow=1., tilt=1.):
    """She sees you on her left, lifts the right hand beside her face, waves in a loose oval (the wrist leads, the fingertips trail), closes her eyes in a smile with a little bow."""
    k = frames / 72.; c = Clip(name, frames); follow(c, 3, 2.3); c.stand(); K = lambda f: f * k; c.spring('sleeve', stiff=.08, damp=.14, grav=.85, limit=55)
    for f in (0, 1, 69, 72): settle(c, K(f))
    for f, x, y, z, hip, back, look in (
        (5.5, 5, 7, -21, (2, 1.3, 1), (7, -2, -3), (1, 5, 7)), (10, 10, 0, -4, (0, -.5, 1), (-2, 4.5, 7), (-4, 4, 8)), (14, 16, -2, -1, (0, 0, 2), (-3, 6.4, 12), (-7, 4 * tilt, 6)), (19, 17, -3, -5, (0, 0, 2), (.6, 6, 12), (-3, 9 * tilt, 5)),
        (26, 12, -5, -10, (0, -.5, 0), (3.4, 4, 11), (-1, 3, 7)), (33, 16, -3, -3.6, (0, -.2, 2), (-1.4, 5.8, 13), (-6, 8 * tilt, 5)), (39, 13, -4, -8, (0, -.3, 1), (2, 4.8, 11), (-3, 4, 7)), (45.5, 17, -3, -4.2, (0, -.3, 2), (0, 5.8, 12), (-6, 7 * tilt, 6)),
        (50, 14, -1, -8, (1, 0, 1), (4, 4.6, 10), (-1, 4, 6)), (54.5, 7, 5, -19 * bow, (3 * bow, .8, 0), (11 * bow, 3, 8), (6 * bow, -2, 5)), (57.4, 5, 5, -18 * bow, (2.6 * bow, .8, 0), (10 * bow, 2.4, 7), (6.6 * bow, -3.4, 5)), (60.5, 0, 2, -9, (1, .6, 0), (4, .6, 4), (2, -2, 3)), (63, -5, -2, -2, (0, .6, 0), (-1.5, -1.6, 2), (-4, 2, 2)), (66.5, -2, 0, -6, (0, .2, 0), (2, -.4, 1), (-1.6, 3, 1))): body(c, K(f), x, y, z, hip, back, look)
    on_sash(c, K(1)); on_sash(c, K(6)); on_sash(c, K(14), 0., dy=-.03); on_sash(c, K(45), 0., dy=-.03); on_sash(c, K(54)); on_sash(c, K(72)); L = lambda f, *a: arm(c, K(f), 'L', *a); R = lambda f, *a: arm(c, K(f), 'R', *a); g = size
    for f, a in ((5, (40, 32, 41, 72, -40, 11, 0, 20, 3, 2, 3)), (12, (45, 24, 35, 52, -28, 0, 4, 18, 5, 3, 2)), (20, (46, 16, 32, 34, -12, 4, 2, 16, 6, 1.5, 0)), (32, (43, 12, 38, 29, -20, 12, -3, 26, 4, .4, 1)), (43, (40, 19, 41, 40, -10, 7, -1, 24, 4, 1, 2)), (52, (40, 33, 38, 66, -34, 6, 0, 18, 5, 2.4, 4)),
                 (57, (40, 33, 39, 72, -40, 12, 0, 20, 4, 2, 4)), (63, (40, 30, 40, 70, -41, 9, 0, 16, 4, 1.4, 3))): L(f, *a)                     # the other arm: one long settling arc, back to the sash before the wave ends
    R(4, 40, 2, 28, 22, -26, 16, 2, 40, 1, 1, 0); R(6.6, 52, 14, 8, 32, -18, 22, 6, 36, 2, 1, 4); R(9.4, 70, 28, -13, 52, -12, 16, 12, 28, 5, 4, 5); R(12.8, 95, 12, -38, 50, -10, -2, 5, 12, 9, 8, 2)
    hi, lo = (104, 3, -50, 44, -9, -17, -8, 3, 13, 10, 1), (91, 20, -40, 30, -12, -5, 26, 9, 9, 8, 3); T = [16.5, 24, 29.6, 34.4, 39.2, 43.6, 48.6][:2 * waves + 1]
    for i, t in enumerate(T):                                              # out and in; between them the arm passes in front (out) and behind (in): an oval, not a line
        a = list(hi if i % 2 == 0 else lo); sh = (1.12, .92, .72, .6)[min(3, i // 2)] * g; mid = [(x + y) / 2 for x, y in zip(hi, lo)]; a = [m_ + (v - m_) * sh for v, m_ in zip(a, mid)]; R(t, *a)
        if i + 1 < len(T): b = [(x + y) / 2 for x, y in zip(hi, lo)]; b[1] += 6 * (1 if i % 2 == 0 else -1); b[5] += 9 * (1 if i % 2 == 0 else -1); b[7] += 5 * (1 if i % 2 == 0 else -1); R((t + T[i + 1]) / 2, *b)
    R(53, 98, 32, -38, 48, -13, -12, 2, 10, 9, 7, 7); R(57, 84, 36, -24, 50, -13, 6, 8, 18, 6, 5, 6); R(60.5, 64, 26, 0, 45, -16, 16, 5, 27, 4, 2, 3); R(64, 45, 12, 28, 32, -28, 18, 0, 34, 2, 0, 1); R(67, 35, 2, 40, 31, -34, 16, -6, 31, 3, 0, 0)
    for f, hp, b, sp, aa, o in ((2, .1, 0, .2, 0, .14), (5, 0, 0, .45, 0, .34), (7, 0, .36, 0, 0, .2), (8, 0, 1, 0, .1, .1), (9.6, 0, 1, 0, .25, 0), (12.4, .15, 0, .12, .52, 0), (16, .28, 0, 0, .65, 0), (22, .42, 0, 0, .44, 0), (27, .4, 0, 0, .25, 0), (32, .52, 0, 0, .58, 0), (38, .42, 0, 0, .34, 0), (44, .48, 0, 0, .5, 0),
                                (49.5, .6, 0, 0, .3, 0), (53, 1, 0, 0, .16, 0), (57.5, 1, 0, 0, .1, 0), (61, .3, 0, 0, .04, 0), (65, .3, 0, 0, 0, 0)):
        c.key(K(f), {'face.happy': hp, 'face.blink': b, 'face.surprised': sp, 'face.aa': aa, 'face.oh': o})
    for f, v in ((0, 0), (2.5, .5), (8, .3), (15, .1), (46, .1), (54, 0)): c.key(K(f), {'face.lookLeft': v})
    return c
