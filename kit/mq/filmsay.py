"""filmsay.py CAMERAS.json: what the film's text says about the thing in her hand (still.py knows it): one thing, that hand, two colours. A model that is not told lets it change hands, grow or show one colour on both sides."""
import json, sys
p = json.load(open(sys.argv[1])).get('prop')
if p: a, b = p['colors']; h = {'L': 'left', 'R': 'right'}[p['hand']]; n = p['name'].replace('_', ' '); print(f" She holds one {'table tennis racket' if n == 'racket' else n} firmly in her {h} hand, one side of it is {a}, the other side is {b}; it never leaves that hand and keeps its shape and size.")
