"""The chibi frame: the plain body every chibi part is fitted to (mq/cut.py, mq/wear.py). 2.6 heads, bare feet, a whole skull. Nothing on her is a design: a face to measure by, and a body that has everything clothes may leave uncovered.
Her mesh is the contract: an item remembers which of these points it covers, so a change here means cutting every item again."""
import math
SKIN, INK, UNDER = '#fde4d6', '#3a2a30', '#e9e4e6'
def pair(p, color): fill(p, color); fill(p.mirror(), color); return p

EYE = [(.033, .716), (.036, .727), (.043, .736), (.053, .742), (.065, .745), (.077, .744), (.088, .739), (.096, .731), (.098, .721), (.095, .710), (.088, .701), (.078, .696), (.066, .694), (.054, .695), (.044, .699), (.036, .706)]
FACE = Face(.128, .622, .720, -.126, EYE, nose_z=.692, texel=1.6); fill('face', SKIN)
P = FACE.plate('eye.L', grow=1.2); pair(P, '#ffffff'); pair(iris('iris.L', 'eye.L', (.066, .719), (.0235, .0265)), '#8a8f98')
pair(FACE.strip('lash.L', [(.030, .719), (.036, .732), (.046, .742), (.063, .749), (.080, .748), (.094, .740), (.104, .729)], [.004, .006, .007, .008, .008, .008, .004], lift=.02), INK)
pair(FACE.strip('brow.L', [(.040, .780), (.060, .788), (.082, .783)], .005, lift=.03), '#8a8f98'); pair(FACE.ear('ear.L', size=.074), SKIN)
EXPR = Expr(FACE, mouth=(.655, .013), arch=.2, close=.36)

UP = 1.022
TRUNK = [(z / 1000 * UP, y / 1000, r / 1000, f / 1000, b / 1000) for z, y, r, f, b in [
    (352, 7, 63, 47, 51), (376, 7, 63, 48, 51), (392, 6.5, 60.5, 47, 48.5), (408, 6, 57, 45, 45), (424, 5.5, 53.5, 43, 42), (440, 5, 51, 42, 40), (457, 4.5, 51, 42.5, 39), (474, 4, 52, 43, 39), (491, 4.5, 53.5, 42.8, 39.5), (508, 5, 55, 42, 40), (520, 6, 56.3, 40.8, 39.7), (532, 7, 57, 39, 39),      # rings close enough for a build (figure.py) to give her a bust and a belly that are round
    (552, 9, 54, 34, 36), (568, 11, 43, 29, 31), (580, 12, 29, 25, 27), (592, 11, 23, 22, 24), (612, 10, 22, 21, 24), (636, 8, 24, 22, 26)]]
JOINTS = {'neck': (0, .010, .606, .024), 'shoulder.L': (.070, .011, .536, .028), 'elbow.L': (.142, .014, .468, .022), 'wrist.L': (.216, .011, .394, .013),
          'hip.L': (.040, .004, .350, .034), 'knee.L': (.050, .003, .190, .026), 'ankle.L': (.057, .011, .062, .017)}
JOINTS = {k: (x, y, z * UP, r) for k, (x, y, z, r) in JOINTS.items()}
# her foot: the leg's own rings go on, turn forward over the heel and close at the toes
AX = JOINTS['ankle.L'][0]; FOOT = [(AX + dx, y / 1000, z / 1000, r / 1000, f / 1000, b / 1000) for dx, y, z, r, f, b in
    [(0, 11, 52, 16.5, 17, 18), (.0005, 8, 41, 17.5, 19.5, 21), (.001, 1, 30.5, 19, 21, 25.5), (.002, -12, 22.5, 20.5, 17.5, 20.5), (.003, -27, 17.5, 21.5, 14, 16.5), (.0035, -41, 14, 21, 11.5, 13), (.003, -51.5, 12, 17, 9, 11), (.0025, -58, 11, 10, 6, 7)]]
BODY = body('body', TRUNK, None, dict(thigh=.034, foot=FOOT), seg=20, shoulder=(4, 6), joints=JOINTS, heads=2.6); close(BODY, 'leg.L', 'leg.R')
BODY.bend(lambda x, y, z: (x, y, z if z > .004 else .004 * math.exp((z - .004) / .006)))      # she stands on a sole, not on a round
HAND = hand('hand.L', BODY); HAND.mirror(); skin([BODY, 'hand.*'], SKIN, hand=HAND)
# what she wears under everything: painted, so a look can never leave her bare
for v in ('front', 'back'): poly('body', v, [(-.075, .428), (.075, .428), (.075, .368), (.050, .352), (.016, .322), (-.016, .322), (-.050, .352), (-.075, .368)], UNDER); poly('body', v, [(-.052, .580), (-.030, .588), (-.024, .556), (.024, .556), (.030, .588), (.052, .580), (.058, .520), (.060, .478), (-.060, .478), (-.058, .520)], UNDER)
