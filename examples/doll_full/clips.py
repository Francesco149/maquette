"""Pim's clips on a full-size body, and what only she can show: a jump, soft parts that swing (RIG soft), the library's gestures with arms that must go round a bust."""
RIG = dict(soft=dict(bust=1., seat=.7, thigh=.6, belly=.4))
ANIM = dict(arm_pad=.001, springs=dict(hair=dict(stiff=.09, damp=.21, grav=.78, limit=28), skirt=dict(stiff=.32, damp=.28, grav=.56, limit=23)))
idle = moves.idle('idle')
walk = moves.walk('walk')
jump = moves.jump('jump')
nod = moves.play('nod', 'yes')
stroll = moves.play('stroll', 'walk')
giggle = moves.play('giggle')
