"""A bare figure of MQ_HEADS heads (2.7), nothing but the kit's own skin: to see its arms and hands. tools/hands.sh builds, rigs and draws her."""
import os
CONFIG = dict(texture=dict(body=8192)); HEADS = float(os.environ.get('MQ_HEADS', 2.7)); t = max(-.1, min(1.1, (HEADS - 2.7) / 3.8)); SKIN = '#fde8d9'
m = lambda a, b: a * (1 - t) + b * t                                   # chibi to full size
z_ = lambda z: float(np.interp(z, (0, .18, .35, .47, .55, .60, .66, 1), (0, m(.18, .28), m(.35, .50), m(.47, .62), m(.55, .81), m(.60, .845), m(.66, .885), 1)))
R = m(1, .86)
TRUNK = [(z_(z), y, a * R, b * R, c * R) for z, y, a, b, c in [(.360, .007, .064, .055, .051), (.379, .008, .065, .057, .051), (.411, .007, .062, .054, .049), (.447, .005, .057, .053, .044), (.479, .004, .063, .061, .046), (.513, .005, .066, .061, .046),
         (.536, .007, .069, .053, .044), (.558, .010, .069, .044, .040), (.576, .012, .059, .039, .034), (.586, .012, .042, .033, .030), (.596, .012, .025, .026, .027), (.622, .010, .023, .024, .030), (.647, .007, .027, .025, .032), (.668, .005, .032, .028, .034)]]
LEG = [(.036, y, z_(z), a * R, b * R, c * R) for y, z, a, b, c in [(.007, .332, .032, .041, .040), (.003, .312, .030, .036, .037), (0, .279, .027, .034, .032), (0, .204, .021, .024, .022), (.002, .186, .021, .022, .022), (.003, .173, .020, .021, .022), (.007, .147, .022, .023, .024), (.013, .09, .016, .019, .018), (.014, .067, .015, .017, .017), (.014, .055, .015, .017, .017), (.014, .043, .016, .018, .018)]]
S = (.074, .012, z_(.551)); L1, L2 = m(.108, .165), m(.103, .150); E = (S[0] + L1 * .69, .018, S[2] - L1 * .724); W = (E[0] + L2 * .641, .018, E[2] - L2 * .767)
JOINTS = {'neck': (0, .009, z_(.618), .024), 'shoulder.L': (*S, .028), 'elbow.L': (*E, .026), 'wrist.L': (*W, .0158), 'hip.L': (.034, .004, z_(.36), .034), 'knee.L': (.036, .003, z_(.184), .026), 'ankle.L': (.036, .011, z_(.055), .017)}
BODY = body('body', TRUNK, None, LEG, seg=16, shoulder=(6, 8), joints=JOINTS, sq=2.1, heads=HEADS); HAND = hand('hand.L', BODY); HAND.mirror()
rx = .5 / HEADS; HEAD = tube('head', [(0, 0, 1 - rx + rx * math.sin(a), *[max(rx * math.cos(a), .004)] * 3) for a in np.linspace(-1.5, 1.5, 12)], seg=24, axis=(0, 0, 1), caps=(True, True), mat='body')
fill(HEAD, SKIN); skin(BODY, SKIN, hand=HAND); skin([HAND, 'hand.R'], SKIN, hand=HAND)
