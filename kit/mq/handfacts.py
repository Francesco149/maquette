"""How a hand is held, frame after frame, from the bones alone (handcam.py, varyshot.py): facts(rig, 'L', go, frames) -> a dict a frame."""
import math
FI = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')
def axes(h, f, g):
    """Fingers' way, palm's way, thumb's way of a hand given its points."""
    m = (f('MiddleProximal') - h).normalized(); a = f('IndexProximal') - f('LittleProximal'); p = m.cross(a).normalized() * g; return m, p, p.cross(m).normalized() * -g
def rest(arm, s): nm = 'left' if s == 'L' else 'right'; B = arm.data.bones; return axes(B[nm + 'Hand'].head_local, lambda n: B[nm + n].head_local, 1 if s == 'L' else -1)
def facts(arm, s, go, frames):
    P, B, M = arm.pose.bones, arm.data.bones, arm.matrix_world; nm = 'left' if s == 'L' else 'right'; g = 1 if s == 'L' else -1; H = lambda n: M @ P[nm + n].head; _, p0, _ = rest(arm, s); F = []
    for f in frames:
        go(f); m, p, t = axes(H('Hand'), H, g); fo = (H('Hand') - H('LowerArm')).normalized(); up = math.degrees(math.asin(max(-1, min(1, fo.dot(p))))); side = math.degrees(math.asin(max(-1, min(1, fo.dot(t)))))
        Rl = (M @ P[nm + 'LowerArm'].matrix).to_3x3() @ B[nm + 'LowerArm'].matrix_local.to_3x3().inverted(); q = (Rl @ p0); q = (q - fo * q.dot(fo)).normalized(); w = (p - fo * p.dot(fo)).normalized(); twist = math.degrees(math.atan2(q.cross(w).dot(fo), q.dot(w)))      # the palm against the forearm, round the forearm
        c = []; mm = M.to_3x3().inverted() @ m
        for x in FI: j = [nm + x + k for k in (('Proximal', 'Intermediate', 'Distal') if x != 'Thumb' else ('Metacarpal', 'Proximal', 'Distal'))]; d = [(P[b].tail - P[b].head).normalized() for b in j]; c.append(round(math.degrees(mm.angle(d[0]) + d[0].angle(d[1]) + d[1].angle(d[2]))))
        el = math.degrees((H('LowerArm') - H('UpperArm')).angle(H('Hand') - H('LowerArm')))
        F.append(dict(m=[*m], p=[*p], up=round(up, 1), side=round(side, 1), twist=round(twist, 1), curl=c, elbow=round(el), hand=[*(H('Hand').lerp(H('MiddleProximal'), .8))], wrist=[*H('Hand')], el=[*H('LowerArm')], sh=[*H('UpperArm')]))
    return F
