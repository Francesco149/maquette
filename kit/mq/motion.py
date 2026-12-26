"""Posing a rig from rig.py: rotations in the rest frame's world axes, the skirt that follows the legs, chains that hang.
Front is -Y, up +Z, her left +X. A pose is {bone: [(axis, degrees), ...]}; a left-side bone name mirrors to the right
with `mirror()`. Useful axes: +Y lowers her left arm, -X swings a leg forward, +X bends a knee back, nods the head and
bends the spine forward, +Z turns the head to her left, -Z swings her left arm forward. 'lx' etc. is the bone's own axis
(fingers curl on -lx)."""
import math
import bpy
from mathutils import Vector, Quaternion, Matrix
from mq import slip

AX = {'x': Vector((1, 0, 0)), 'y': Vector((0, 1, 0)), 'z': Vector((0, 0, 1))}

def mirror(P):
    out = dict(P)
    for b, rs in P.items():
        if b.startswith('left'):
            out['right' + b[4:]] = [(mir(a), d) for a, d in rs]
    return out

def mir(a):
    if isinstance(a, str) and a[0] == 'l': return a
    v = AX[a] if isinstance(a, str) else Vector(a)
    return (v.x, -v.y, -v.z)

def reset(arm):
    for pb in arm.pose.bones: pb.rotation_mode = 'QUATERNION'; pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0); pb.scale = (1, 1, 1)

def rot(arm, bone, axis, deg):
    """Rotate a bone about a world axis of its rest frame, on top of what it has."""
    pb = arm.pose.bones[bone]
    if isinstance(axis, str) and axis[0] == 'l': loc = AX[axis[1]]                   # 'lx': the bone's own axis
    else: loc = pb.bone.matrix_local.to_3x3().inverted() @ (AX[axis] if isinstance(axis, str) else Vector(axis))
    pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(loc.normalized(), math.radians(deg))

def pose(arm, P, root=(0, 0, 0)):
    reset(arm)
    for b, rs in P.items():
        if b not in arm.pose.bones: continue
        for a, d in rs: rot(arm, b, a, d)
    arm.pose.bones['hips'].location = arm.pose.bones['hips'].bone.matrix_local.to_3x3().inverted() @ Vector(root)
    bpy.context.view_layer.update(); helpers(arm); follow(arm); hang(arm)

def world_dir(arm, b):
    pb = arm.pose.bones[b]; return (arm.matrix_world.to_3x3() @ (pb.tail - pb.head)).normalized()

def rest_dir(arm, b):
    bn = arm.data.bones[b]; return (bn.tail_local - bn.head_local).normalized()

THIGH = (.25, .4, .55, .7, .85)
def follow(arm, margin=1.6, drape=.75):
    """Skirt columns clear the knees and ankles: the upper bone of a column aims just outside any knee in its sector,
    the lower bone hangs toward gravity (it drapes over the knee) unless an ankle is in the way. No knee ever pokes
    through, and a column with no leg in it stays at rest."""
    cols = sorted({b.name.split('.')[0] for b in arm.data.bones if b.name.startswith('skirt')})
    if not cols: return
    N = len(cols); M = arm.matrix_world; P = arm.pose.bones
    pts = [(M @ P[sd + 'LowerLeg'].head, P[sd + 'LowerLeg'].bone.length * .22) for sd in ('left', 'right')]
    pts += [(M @ P[sd + 'UpperLeg'].head).lerp(M @ P[sd + 'UpperLeg'].tail, t) for sd in ('left', 'right') for t in (.15, .35, .55, .75)]
    pts = pts[:2] + [(p, arm.pose.bones['leftUpperLeg'].bone.length * .21) for p in pts[2:]]
    shins = [((M @ P[sd + 'LowerLeg'].head).lerp(M @ P[sd + 'LowerLeg'].tail, t), P[sd + 'LowerLeg'].bone.length * r) for sd in ('left', 'right') for t, r in ((.35, .17), (.65, .15))]
    feet = [(M @ P[sd + 'Foot'].head, P[sd + 'Foot'].bone.length * .3) for sd in ('left', 'right')]
    feet += [((M @ P[sd + 'Foot'].head) * 1.75 - (M @ P[sd + 'Foot'].tail) * .75, P[sd + 'Foot'].bone.length * .22) for sd in ('left', 'right')]      # and the heel (a sandal's reaches further than a foot's): it swings up behind as the toes push off
    hem = min((M @ arm.data.bones[c + '.1'].tail_local).z for c in cols); girth = arm.get('mq_girth'); short = girth and hem > (M @ arm.data.bones['leftLowerLeg'].head_local).z      # it ends on her thighs: a thigh coming up carries it, lying on top of it
    over = [(M @ P[sd + 'UpperLeg'].head, M @ P[sd + 'UpperLeg'].tail, [girth[0], *[g * 1.04 + .005 for g in girth], girth[-1]]) for sd in ('left', 'right')] if short else []
    cy = (M @ P['hips'].head).y; ctr = M @ P['hips'].head
    def aim(b, targets, rest_w):
        pb = P[b]; h = M @ pb.head; r = rest_dir(arm, b); cur = world_dir(arm, b); th = 2 * math.pi * int(b[5:].split('.')[0]) / N
        out = Vector((math.sin(th), -math.cos(th), 0)); best = cur.slerp(Vector((0, 0, -1)), rest_w) if rest_w else cur; base = best
        for K, rad in targets:                                     # never inside a knee, thigh or ankle in this column's sector
            k = K - ctr; phi = math.atan2(k.x, -k.y); da = abs((phi - th + math.pi) % (2 * math.pi) - math.pi); w = max(0, 1 - da / (2 * math.pi / N))
            want = (K + out * rad * margin) - h
            if w <= 0 or want.length < 1e-6: continue
            cand = base.slerp(want.normalized(), min(1, 4 * w))           # both columns either side clear it
            if cand.dot(out) > best.dot(out): best = cand
        if over:                                                       # a short skirt: turned up as far as it takes to lie on the thigh under it, all along
            L = pb.bone.length; up = (out + Vector((0, 0, .9))).normalized()
            def deep(d, h, over):                                               # how far this wall would be inside a thigh; two fifths of the way to the next column on both sides counts too
                x = -1.
                for a, q, rr in over:
                    ab = q - a; l2 = ab.length_squared
                    for s_ in (.4, .7, 1.):
                        for w_ in (-.4, 0., .4): v = h + d * L * s_ + side_ * w_ * wide * (1 + (.3 if b.endswith('.1') else 0.)) - a; t = max(0., min(1., v.dot(ab) / l2)); u = t * (len(rr) - 1); k_ = min(int(u), len(rr) - 2); x = max(x, rr[k_] + (rr[k_ + 1] - rr[k_]) * (u - k_) - (v - ab * t).length)
                return x
            side_ = Vector((math.cos(th), math.sin(th), 0)); wide = (Vector((h.x, h.y, 0)) - Vector((ctr.x, ctr.y, 0))).length * 2 * math.pi / N; k = 0.; first = best
            bn = pb.bone; stand = [(arm.data.bones[sd + 'UpperLeg'].head_local, arm.data.bones[sd + 'UpperLeg'].tail_local, o_[2]) for sd, o_ in zip(('left', 'right'), over)]; q0 = delta(arm, 'hips').inverted()
            lift = max((q0 @ (o_[1] - o_[0])).angle(s_[1] - s_[0], 0.) for o_, s_ in zip(over, stand)); free = max(0., deep((bn.tail_local - bn.head_local).normalized(), bn.head_local, stand)) * max(0., 1 - lift / .6) + .002      # as she stands it lies as close as it was made
            while k < 1. and deep(best, h, over) > free: k += .08; best = first.slerp(up, min(k, 1.))
        set_world(arm, b, r.rotation_difference(best)); bpy.context.view_layer.update()
    for c in cols:
        aim(c + '.0', pts, 0); aim(c + '.1', feet + shins + pts[:2], drape)
    smooth_ring(arm, cols)

def smooth_ring(arm, cols, k=.3):
    """Each column turns partly with its neighbours, so the cloth between two columns never tears open."""
    for seg in ('.0', '.1'):
        bpy.context.view_layer.update(); Q = [arm.pose.bones[c + seg].rotation_quaternion.copy() for c in cols]; N = len(Q)
        for i, c in enumerate(cols):
            avg = Q[(i - 1) % N].slerp(Q[(i + 1) % N], .5); arm.pose.bones[c + seg].rotation_quaternion = Q[i].slerp(avg, k)
    bpy.context.view_layer.update()

def set_world(arm, b, q):
    """Give a bone the world rotation q (relative to its rest) whatever its parent does."""
    pb = arm.pose.bones[b]; bn = pb.bone; par = pb.parent
    Mp = (par.matrix @ par.bone.matrix_local.inverted()) if par else Matrix.Identity(4)
    R = Mp.to_3x3().to_quaternion().inverted() @ q
    rl = bn.matrix_local.to_3x3().to_quaternion(); pb.rotation_quaternion = rl.inverted() @ R @ rl

def hang(arm, amount=.8, which=('hair', 'sleeve')):
    """Chains turn toward gravity by `amount`, from the root down (a still pose's settle; anim.py adds the swing)."""
    g = Vector((0, 0, -1)); chains = {}
    for b in arm.data.bones:
        if b.name.split('_')[0] in which and '.' in b.name: chains.setdefault(b.name.rsplit('.', 1)[0], []).append(b.name)
    for c, bs in chains.items():
        for b in sorted(bs):
            bpy.context.view_layer.update(); d = world_dir(arm, b); r = rest_dir(arm, b)
            # how far the bone has been carried away from its rest direction by its parents
            q = d.rotation_difference(r); q = Quaternion().slerp(q, amount)
            pb = arm.pose.bones[b]; cur = pb.matrix.to_3x3().to_quaternion() @ pb.bone.matrix_local.to_3x3().to_quaternion().inverted()
            set_world(arm, b, q @ cur)
    bpy.context.view_layer.update()


def delta(arm, b):
    pb = arm.pose.bones[b]; return (pb.matrix.to_3x3() @ pb.bone.matrix_local.to_3x3().inverted()).to_quaternion()

SWELL = .22
FOLD = ((0, 0, 0), (20, .02, .02), (45, .08, .10), (90, .20, .26), (130, .08, .36), (180, 0, .45))      # a bent elbow or knee, by degrees: how much thicker across the fold, how far its point comes out (in the skin's radii there)
def fold(d): j = next(i for i in range(1, len(FOLD)) if d <= FOLD[i][0] + 1e-6); (a, *u), (b, *v) = FOLD[j - 1:j + 1]; return [x + (y - x) * (d - a) / (b - a) for x, y in zip(u, v)]
def helpers(arm):
    """Drive rig.py's helper bones from the pose: a joint helper turns halfway between the upper and the lower limb, the
    forearm twist bone takes half of the hand's twist about the forearm. Call after the limbs are posed."""
    for sd in ('left', 'right'):
        for up, lo, h in (('Shoulder', 'UpperArm', 'ShoulderHelper'), ('UpperArm', 'LowerArm', 'ElbowHelper'), ('UpperLeg', 'LowerLeg', 'KneeHelper')):
            if sd + h in arm.pose.bones:
                qa, qb = delta(arm, sd + up), delta(arm, sd + lo); set_world(arm, sd + h, qa.slerp(qb if qa.dot(qb) >= 0 else -qb, .5))
                pb = arm.pose.bones[sd + h]; bend = qa.rotation_difference(qb).angle; f = min(1, bend / math.pi * 1.4)
                if h[0] == 'S': k = 1 + SWELL * f; pb.scale = (k, k, k); continue      # and swells as the joint folds: keeps its volume
                q = qb @ qa.inverted(); ax = Vector((q.x, q.y, q.z)); rl = pb.bone.matrix_local.to_quaternion(); out = rest_dir(arm, sd + up) - (qa.inverted() @ qb) @ rest_dir(arm, sd + lo)
                if ax.length < 1e-4 or out.length < 1e-4: pb.scale = (1, 1, 1); pb.location = (0, 0, 0); continue
                ax = rl.inverted() @ (qa.inverted() @ ax.normalized()); w = 1 - ax.y * ax.y; k, o = fold(math.degrees(2 * math.acos(min(1, abs(q.w)))))
                pb.scale = (1 + k * w * (1 - ax.x * ax.x), 1, 1 + k * w * (1 - ax.z * ax.z)); pb.location = rl.inverted() @ out.normalized() * (o * w * pb.bone.length)      # elbow and knee: across the fold, never along the hinge. Skin shared by two bones cuts the corner: the point of the joint comes out, the crook gives way
        slip.drive(arm, sd, delta, rest_dir)                                # the edge of a garment slipped off that shoulder
        t = sd + 'ForearmTwist'
        if t in arm.pose.bones:
            bpy.context.view_layer.update(); ql, qh = delta(arm, sd + 'LowerArm'), delta(arm, sd + 'Hand'); rel = ql.inverted() @ qh
            ax = rest_dir(arm, sd + 'LowerArm'); v = Vector((rel.x, rel.y, rel.z)); p = ax * v.dot(ax); tw = Quaternion((rel.w, p.x, p.y, p.z))
            if tw.magnitude < 1e-6: continue
            tw.normalize(); set_world(arm, t, ql @ Quaternion().slerp(tw, .5))
    bpy.context.view_layer.update()
