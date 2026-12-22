"""A ready move and one of our own gestures, in the doll's own measures (mq/moves.py, mq/library.py); the rest is in long.py (./maquette selftest --long)."""
RIG = dict()
ANIM = dict(arm_pad=.001, springs=dict(hair=dict(stiff=.09, damp=.21, grav=.78, limit=28), sleeve=dict(stiff=.11, damp=.2, grav=.82, limit=44), skirt=dict(stiff=.32, damp=.28, grav=.56, limit=23)))
walk = moves.walk('walk')
giggle = moves.play('giggle')                                         # one of our own gestures: hands find her mouth and each other, her face comes along
