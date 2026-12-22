"""The ready moves and three clips of the library, in the doll's own measures (mq/moves.py, mq/library.py)."""
RIG = dict()
ANIM = dict(arm_pad=.001, springs=dict(hair=dict(stiff=.09, damp=.21, grav=.78, limit=28), sleeve=dict(stiff=.11, damp=.2, grav=.82, limit=44), skirt=dict(stiff=.32, damp=.28, grav=.56, limit=23)))
idle = moves.idle('idle', gesture='none')                             # 'collar' wants a lapel and arms that reach it
walk = moves.walk('walk')
nod = moves.play('nod', 'yes')                                        # motion made by a person, on the doll (kit/library)
stroll = moves.play('stroll', 'walk')
giggle = moves.play('giggle')                                         # one of our own gestures: hands find her mouth and each other, her face comes along
ready = Clip('ready', 32, loop=True).hold('racket').mark('low', 8); ready.stand(at={'L': (.02, -.01), 'R': (-.02, .016)})      # a racket in her hand, the weight from foot to foot
for f, z, w in ((0, -24, 0), (8, -30, 5), (16, -24, 0), (24, -30, -5), (32, -24, 0)): moves.body(ready, f, w, 0, z, (6, w * .3, 3), (8, -w * .3, 2), (-8, w * .2, -4)); moves.hand(ready, f, 'R', .135, -.03, y=-.150, roll=20); moves.hand(ready, f, 'L', .150, .035, y=-.125, out=8)
