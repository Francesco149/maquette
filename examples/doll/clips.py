"""The ready moves and three clips of the library, in the doll's own measures (mq/moves.py, mq/library.py)."""
RIG = dict()
ANIM = dict(arm_pad=.001, springs=dict(hair=dict(stiff=.09, damp=.21, grav=.78, limit=28), sleeve=dict(stiff=.11, damp=.2, grav=.82, limit=44), skirt=dict(stiff=.32, damp=.28, grav=.56, limit=23)))
idle = moves.idle('idle', gesture='none')                             # 'collar' wants a lapel and arms that reach it
walk = moves.walk('walk')
nod = moves.play('nod', 'yes')                                        # motion made by a person, on the doll (kit/library)
stroll = moves.play('stroll', 'walk')
giggle = moves.play('giggle')                                         # one of our own gestures: hands find her mouth and each other, her face comes along
