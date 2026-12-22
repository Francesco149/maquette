"""Pim, the test doll: a whole character from the kit's building blocks and their defaults, nothing traced.
She proves an installation (./maquette selftest) and shows how the blocks are called. She is not a quality sample: a real
character is traced from pictures, with several times as many parts (kit/GUIDE.md, kit/CRAFT.md)."""
import math
SKIN, BLUSH, INK, HAIR, DRESS, TRIM, SHOE = '#fbe3d4', '#f3b7a4', '#3a2430', '#c9704a', '#3f6f8f', '#f4efe3', '#4a3a36'
def pair(p, color): fill(p, color); fill(p.mirror(), color); return p

# ---- face: the kit's average profile and outline, a traced eye opening, the moving parts of the expressions
EYE = [(.033, .716), (.036, .727), (.043, .736), (.053, .742), (.065, .745), (.077, .744), (.088, .739), (.096, .731), (.098, .721), (.095, .710), (.088, .701), (.078, .696), (.066, .694), (.054, .695), (.044, .699), (.036, .706)]
FACE = Face(.128, .622, .720, -.126, EYE, nose_z=.692, texel=1.6); fill('face', SKIN); ellipse('face', 'front', (.078, .676), (.020, .010), BLUSH, mirror=True, soft=.9)
P = FACE.plate('eye.L', grow=1.2); pair(P, '#ffffff')
IR = iris('iris.L', 'eye.L', (.066, .719), (.0235, .0265)); pair(IR, '#2c4a3a')
for s in ('iris.L', 'iris.R'):
    k = 1 if s.endswith('L') else -1
    ellipse(s, 'front', (k * .066, .712), (.019, .017), '#6fa870'); ellipse(s, 'front', (k * .066, .719), (.009, .012), '#1c2b25'); ellipse(s, 'front', (k * .066 + .007, .730), (.006, .007), '#ffffff')
pair(FACE.strip('lash.L', [(.030, .719), (.036, .732), (.046, .742), (.063, .749), (.080, .748), (.094, .740), (.104, .729)], [.004, .006, .007, .008, .008, .008, .004], lift=.02), INK)
pair(FACE.strip('crease.L', [(.046, .754), (.062, .760), (.080, .758)], .0014, lift=.012), BLUSH)
pair(FACE.strip('brow.L', [(.040, .780), (.060, .788), (.082, .783)], .005, lift=.03), '#8a4a34')
pair(FACE.ear('ear.L', size=.074), SKIN)
EXPR = Expr(FACE, mouth=(.655, .013), arch=.2, close=.36)

# ---- body: one connected skin with rings at every joint, hands welded to nothing, five fingers each
UP = 1.022                                                             # the whole body a little taller: a chibi's neck is short
TRUNK = [(z / 1000 * UP, y / 1000, r / 1000, f / 1000, b / 1000) for z, y, r, f, b in [
    (355, 6, 62, 50, 50), (380, 7, 62, 52, 50), (412, 6, 57, 49, 45), (445, 5, 52, 46, 41), (478, 4, 55, 49, 42), (508, 5, 58, 49, 42), (532, 7, 58, 45, 40),
    (552, 9, 55, 38, 36), (568, 11, 44, 32, 31), (580, 12, 30, 27, 27), (592, 11, 24, 24, 25), (612, 10, 23, 23, 25), (636, 8, 25, 24, 27)]]
ARM = [(x / 1000, y / 1000, z / 1000 * UP, a / 1000, b / 1000, c / 1000) for x, y, z, a, b, c in [
    (76, 12, 530, 20, 20, 21), (96, 13, 512, 18, 19, 19), (118, 14, 491, 16, 17, 17), (134, 14, 476, 15, 16, 16), (142, 14, 468, 15, 16, 16), (150, 14, 460, 15, 16, 16),
    (166, 13, 444, 15, 15, 15), (186, 12, 424, 13, 13, 13), (200, 11, 410, 11, 12, 12), (208, 11, 402, 10, 12, 12), (216, 11, 394, 10, 12, 12)]]
LEG = [(x / 1000, y / 1000, z / 1000 * UP, a / 1000, b / 1000, c / 1000) for x, y, z, a, b, c in [
    (34, 5, 326, 30, 36, 36), (35, 3, 300, 29, 33, 33), (36, 2, 262, 26, 29, 29), (37, 2, 216, 23, 25, 24), (37, 3, 196, 22, 24, 23), (37, 4, 184, 22, 23, 23),
    (37, 5, 172, 21, 22, 23), (37, 8, 146, 21, 21, 24), (38, 10, 112, 18, 19, 21), (38, 11, 78, 15, 16, 17), (38, 11, 62, 15, 16, 16), (38, 11, 48, 15, 17, 16)]]
JOINTS = {'neck': (0, .010, .606, .024), 'shoulder.L': (.070, .011, .536, .028), 'elbow.L': (.142, .014, .468, .022), 'wrist.L': (.216, .011, .394, .013),
          'hip.L': (.034, .004, .352, .034), 'knee.L': (.037, .004, .184, .026), 'ankle.L': (.038, .011, .058, .017)}
JOINTS = {k: (x, y, z * UP, r) for k, (x, y, z, r) in JOINTS.items()}
BODY = body('body', TRUNK, ARM, LEG, seg=20, shoulder=(4, 6), joints=JOINTS); fill('body', SKIN)
pair(hand('hand.L', (.216, .011, .394 * UP), (.70, -.06, -.71), (.70, 0, .72), .078), SKIN)

# ---- clothes: a dress that repeats the body's loops above the waist and has its own pleated skirt, a sash, sleeves, shoes
pair(shell(BODY, 'sleeve.L', lambda x, y, z: x > .066 and z > .500 and x < .122, .006), DRESS)
fill(shell(BODY, 'bodice', lambda x, y, z: abs(x) < .075 and .405 < z < .588, .007), DRESS)
R = []
for z, r in ((.452, .062), (.430, .070), (.395, .084), (.350, .098), (.300, .110), (.255, .120), (.236, .124)): R.append((0, .005, z * UP, r, r * .92, r * .88))
SK = tube('skirt', R, seg=36, axis=(0, 0, 1), mat='cloth')
def pleat(x, y, z):
    t = min(1, max(0, (.452 * UP - z) / .16)); a = math.atan2(x, -(y - .005)); k = 1 + .07 * t * (1 if round(a / (2 * math.pi / 36)) % 2 else -1); return (x * k, .005 + (y - .005) * k, z)
SK.bend(pleat); fill('skirt', DRESS)
for v in ('front', 'back'): line('skirt', v, [(-.14, .252), (.14, .252)], .008, TRIM, smooth=False)
fill(tube('sash', [(0, .005, z * UP, .0615 + g, .056 + g, .052 + g) for z, g in ((.438, .004), (.442, .008), (.455, .009), (.468, .006), (.472, .002))], seg=24, axis=(0, 0, 1), mat='cloth'), TRIM)
fill(tube('collar', [(0, .011, z * UP, r * 1.05, r, r) for z, r in ((.563, .056), (.574, .048), (.583, .037), (.589, .030), (.587, .027))], seg=20, axis=(0, 0, 1), mat='cloth'), TRIM)
pair(tube('shoe.L', [(.038, y, .020, r, h, .019) for y, r, h in ((.040, .010, .012), (.034, .019, .024), (.014, .022, .032), (-.010, .023, .026), (-.034, .024, .022), (-.052, .019, .017), (-.060, .009, .009))],
          seg=12, caps=(True, True), up=(0, 0, 1), sq=2.4, mat='cloth'), SHOE)

# ---- hair: cap, a blunt back, a fringe of blades in three sizes
SKULL = Skull((0, .018, .800), .150, .140, .165, .190, .200)
fill(SKULL.cap(hem=[(0, 22), (40, 8), (70, -20), (100, -52), (180, -58)], lift=.006), HAIR)
C = (0, .018, .78)
def strand(n, az, el0, tip, w, mid=0.):
    a = SKULL.at(az, el0, .004); m = SKULL.at(az, (el0 + tip[1]) / 2, .016 + mid); b = SKULL.at(tip[0], tip[1], .010); return lock(n, [a, m, b], w, thick=.30, out=C, n=14)
fill(strand('hair_bang_mid', 2, 66, (4, -3), .066), HAIR)
for n, az, tip, w in (('hair_bang_a.L', 22, (24, -5), .062), ('hair_bang_b.L', 42, (46, -9), .058), ('hair_bang_c.L', 34, (35, -2), .030), ('hair_side.L', 58, (58, -44), .058), ('hair_side_b.L', 96, (98, -62), .070)): pair(strand(n, az, 60, tip, w), HAIR)
for i, az in enumerate((118, 141, 165)): pair(strand(f'hair_back_{i}.L', az, 64, (az, -66), .082, .004), HAIR)
grad('hair*', 'z', (.60, '#a95538'), (.80, HAIR))

# ---- something to hold: a thing of its own, in her hand only where a clip says so (clips.py)
racket('racket')
