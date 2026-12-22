"""Juno, the second test doll: a grown woman, full size (6.7 heads) and curvy, from the kit's blocks, nothing traced. What Pim (examples/doll) proves for a chibi she proves for the
other kind of body: a face a seventh of her height, a bust with loops of its own, cloth that hangs on it, thighs that touch, a jacket worn open, a wrapped skirt with a slit. Not a quality sample."""
SKIN, BLUSH, INK, HAIR, JACKET, TOP, SKIRT, SOCK, SHOE, TRIM = '#f8ddcd', '#eeb0a0', '#33222e', '#4b4f7d', '#b04a43', '#f3ece0', '#38445c', '#2b2a36', '#5a3630', '#e2c48a'
def pair(p, color): fill(p, color); fill(p.mirror(), color); return p
import math
K = lambda *rows: [tuple(v / 1000 for v in r) for r in rows]                # thousandths of her height

# ---- face: the same calls as a chibi's, a third as wide (.044 against .128), the full-size profile, narrower eyes set higher
EYE = K((13.0, 896.8), (14.0, 900.8), (16.2, 904.2), (19.2, 906.2), (22.6, 906.9), (26.2, 906.4), (29.8, 904.6), (32.6, 901.8), (33.6, 898.6), (32.6, 895.6), (30.4, 893.2), (27.4, 891.8), (24.0, 891.3), (20.4, 891.8), (17.2, 893.0), (14.6, 894.8))
FACE = Face(.044, .852, .899, -.045, EYE, kind='full', nose_z=.8795, texel=1.6); fill('face', SKIN); ellipse('face', 'front', (.0275, .8835), (.0072, .0032), BLUSH, mirror=True, soft=.9)
P = FACE.plate('eye.L', grow=1.2); pair(P, '#ffffff')
IR = iris('iris.L', 'eye.L', (.0232, .8990), (.0080, .0093)); pair(IR, '#43294f')
for s in ('iris.L', 'iris.R'):
    k = 1 if s.endswith('L') else -1
    ellipse(s, 'front', (k * .0232, .8965), (.0065, .0060), '#a874b8'); ellipse(s, 'front', (k * .0232, .8990), (.0031, .0041), '#23142c'); ellipse(s, 'front', (k * .0232 + .0025, .9030), (.0021, .0025), '#ffffff')
pair(FACE.strip('lash.L', K((12.0, 898.0), (14.0, 902.6), (17.6, 906.2), (22.8, 908.2), (28.6, 907.2), (33.4, 903.8), (36.8, 900.6)), [.0013, .0020, .0024, .0027, .0028, .0027, .0012], lift=.02), INK)
pair(FACE.strip('lowlash.L', K((19.0, 890.6), (24.5, 890.0), (30.0, 891.6)), .0008, lift=.014), '#8a5a5e')
pair(FACE.strip('crease.L', K((16.5, 910.2), (22.6, 912.2), (29.0, 911.2)), .0006, lift=.012), BLUSH)
pair(FACE.strip('brow.L', K((13.0, 919.0), (21.0, 922.6), (31.0, 920.2)), .0020, lift=.03), '#3a3d63')
pair(FACE.ear('ear.L', size=.030), SKIN)
EXPR = Expr(FACE, mouth=(.8655, .0056), arch=.2, close=.30)

# ---- body: more columns than a chibi (32), rings where she curves; the bust is cut into the grid, seat and belly swell out of it
TRUNK = K((505, 10, 98, 60, 60), (530, 11, 98, 61, 60), (556, 9, 89, 59, 60), (584, 6, 76, 54, 51), (610, 3, 65, 49, 43), (632, 2, 61, 46, 40), (655, 1, 64, 48, 42), (680, 1, 70, 51, 45), (707, 2, 74, 53, 48), (735, 4, 77, 53, 49),
          (762, 6, 77, 48, 46), (788, 9, 71, 37, 38), (802, 9, 57, 30, 33), (813, 9, 38, 25, 28), (824, 9, 25, 21, 23), (845, 7, 20, 19, 21), (870, 5, 20, 19, 21))
ARM = K((89, 8, 763, 28, 28, 28), (102, 8, 750, 27, 27, 27), (118, 9, 735, 24, 25, 25), (137, 9, 720, 23, 22, 23), (160, 10, 698, 21, 21, 21), (181, 11, 678, 20, 20, 19), (190, 12, 670, 19, 20, 19), (197, 12, 663, 19, 19, 19), (205, 11, 655, 19, 20, 19),
        (221, 10, 639, 19, 20, 19), (243, 9, 616, 18, 19, 18), (264, 7, 595, 15, 17, 16), (281, 6, 577, 12, 15, 15), (289, 5, 569, 11, 14, 14), (296, 5, 562, 10, 14, 14))
LEG = K((50, 9, 468, 48, 56, 56), (51, 8, 452, 48, 56, 52), (51, 7, 432, 47, 55, 50), (52, 5, 395, 44, 51, 47), (52, 4, 362, 41, 47, 44), (52, 4, 348, 38, 44, 41), (52, 4, 322, 36, 42, 39), (52, 4, 292, 32, 38, 35), (52, 4, 268, 31, 36, 33), (52, 5, 246, 30, 34, 33),
        (52, 8, 220, 31, 32, 37), (53, 11, 184, 31, 30, 39), (53, 13, 145, 26, 26, 33), (53, 14, 105, 20, 21, 25), (53, 14, 75, 17, 18, 21), (53, 14, 58, 16, 18, 20), (53, 13, 42, 17, 19, 21))
JOINTS = {'neck': (0, .007, .842, .021), 'shoulder.L': (.083, .008, .770, .030), 'elbow.L': (.197, .012, .663, .024), 'wrist.L': (.296, .005, .562, .014), 'hip.L': (.050, .008, .500, .048), 'knee.L': (.052, .004, .268, .034), 'ankle.L': (.053, .014, .052, .018)}
BODY = body('body', TRUNK, ARM, LEG, seg=32, shoulder=(4, 6), joints=JOINTS)
swell(BODY, (.046, .037, .484), (.046, .052, .047), name='seat.L', root=(.045, .015, .500))
swell(BODY, (0, -.018, .575), (.056, .037, .046), name='belly', root=(0, .005, .580))
bust(BODY, (.0405, .713), (.0400, .047), .058, rows=(6, 10), sag=.24, splay=.38)
mark(BODY, 'thigh.L', (.050, .006, .440), (.052, .055, .415), .062); fill('body', SKIN)
pair(hand('hand.L', (.296, .005, .562), (.70, -.05, -.71), (.70, 0, .72), .098), SKIN)

# ---- clothes: a top that hangs from the bust, a short jacket worn open over it, a wrapped skirt with a slit, high socks that press into the thigh
HOLE = (.009, .764, .026, .034)                                         # where the arms leave a garment, seen from her side
fill(drape(BODY, 'top', [(.788, .003, 0), (.765, .004, 0), (.742, .004, 0), (.720, .004, .1), (.700, .004, .35), (.680, .004, .55), (.660, .005, .55), (.640, .005, .4), (.618, .003, 0), (.600, .003, 0)], seg=40,
           skip=lambda x, y, z: z > .765 and abs(x) < .048, armhole=HOLE, lined=False), TOP)
front = lambda z: 23 + 16 * max(0., (z - .74) / .07) + 8 * max(0., (.70 - z) / .08)
fill(drape(BODY, 'jacket', [(.815, .006, 0), (.800, .008, 0), (.780, .010, 0), (.757, .011, 0), (.735, .012, .2), (.712, .012, .5), (.688, .012, .8), (.664, .012, .8), (.644, .012, .8), (.636, .011, .8)],
           edge=lambda z: (front(z), 360 - front(z)), seg=40, armhole=HOLE), JACKET)
def on_arm(x, y, z): t = (x - .083) * .72 - (z - .768) * .69; return (t > -.016 or z > .772 and x > .050) and x < .285 and math.hypot(x - .083 - .72 * t, z - .768 + .69 * t, y - .010) < .042      # along the arm, near its middle line
pair(shell(BODY, 'sleeve.L', on_arm, .0085), JACKET)
SLIT = 34
fill(drape(BODY, 'skirt', [(.624, .009, 0), (.606, .008, 0), (.580, .007, .1), (.550, .007, .2), (.520, .007, .2), (.490, .007, .3), (.460, .008, .5), (.430, .009, .6), (.400, .011, .7), (.385, .012, .7)], seg=44, wind=.006,
           edge=lambda z: (SLIT + 4 - 26 * min(1, max(0, (z - .43) / .19)), SLIT + 360 - 14 * min(1, max(0, (.47 - z) / .10)))), SKIRT)
for v in ('front', 'back'): line('skirt', v, [(-.2, .614), (.2, .614)], .012, TRIM, smooth=False)
pair(shell(BODY, 'sock.L', lambda x, y, z: x > 0 and .045 < z < .347, .0035), SOCK); line('sock.L', 'any', [(-.2, .338), (.2, .338)], .008, TRIM, smooth=False)
pair(tube('shoe.L', K((53, 46, 21, 11, 13, 21), (53, 40, 22, 19, 26, 21), (53, 20, 22, 22, 32, 21), (53, -6, 20, 24, 25, 19), (54, -34, 17, 26, 19, 16), (54, -58, 14, 22, 15, 13), (54, -70, 12, 12, 10, 10)), seg=16, caps=(True, True), up=(0, 0, 1), sq=2.4, mat='cloth'), SHOE)

# ---- hair: cap, a long back, a fringe
SKULL = Skull((0, .010, .925), .051, .049, .063, .071, .066); C = (0, .010, .915)
fill(SKULL.cap(hem=[(0, 22), (40, 8), (70, -20), (100, -52), (180, -58)], lift=.004, seg=28), HAIR)
def strand(n, az, el0, tip, w, mid=0.):
    a = SKULL.at(az, el0, .002); m = SKULL.at(az, (el0 + tip[1]) / 2, .007 + mid); b = SKULL.at(tip[0], tip[1], .005); return lock(n, [a, m, b], w, thick=.30, out=C, n=14)
fill(strand('hair_bang_mid', 2, 66, (5, 2), .023), HAIR)
for n, az, tip, w in (('hair_bang_a.L', 22, (25, -1), .023), ('hair_bang_b.L', 42, (47, -7), .022), ('hair_bang_c.L', 34, (35, 3), .011), ('hair_side.L', 60, (62, -56), .020), ('hair_side_b.L', 92, (90, -66), .027)): pair(strand(n, az, 60, tip, w), HAIR)
def long(n, az, x, y, z): return lock(n, [SKULL.at(az, 74, .001), SKULL.at(az, 20, .006), SKULL.at(az, -14, .008), (x * 1.05, y - .001, .850), (x * 1.05, y + .004, (.850 + z) / 2), (x, y, z)], .040, thick=.26, out=C, n=18, peak=.5)
for i, a in enumerate(((112, .052, .055, .770), (134, .040, .068, .735), (156, .022, .075, .715))): pair(long(f'hair_back_{i}.L', *a), HAIR)      # clear of the jacket's back
fill(long('hair_back_m', 180, 0, .078, .705), HAIR); grad('hair*', 'z', (.72, '#34365c'), (.90, HAIR))
