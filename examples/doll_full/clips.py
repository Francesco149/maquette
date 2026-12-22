"""What only a full-size body can show: a jump, with soft parts that swing (RIG soft), arms up in a jacket, a skirt with a slit; the rest is in long.py (./maquette selftest --long)."""
RIG = dict(soft=dict(bust=1., seat=.7, thigh=.6, belly=.4))
ANIM = dict(arm_pad=.001, springs=dict(hair=dict(stiff=.09, damp=.21, grav=.78, limit=28), skirt=dict(stiff=.32, damp=.28, grav=.56, limit=23)))
jump = moves.jump('jump')
