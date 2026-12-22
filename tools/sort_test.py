# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Does kit/mq/sort.py know an outfit when it sees one? Plain shapes on a plain figure, chibi and full size, no Blender: uv run --script tools/sort_test.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kit'))
from mq import sort

def tube(path, r, n=16, ry=None):
    """A tube along these points, round (or ry wide in y)."""
    P = np.array(path, float); r = np.broadcast_to(r, len(P)); ry = r if ry is None else np.broadcast_to(ry, len(P)); V = []; F = []
    for i, p in enumerate(P):
        d = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]; d /= np.linalg.norm(d); u = np.cross(d, (0, 1, 0) if abs(d[1]) < .8 else (1, 0, 0)); u /= np.linalg.norm(u); w = np.cross(d, u); a = np.arange(n) / n * 2 * np.pi; V.append(p + np.outer(np.cos(a) * r[i], u) + np.outer(np.sin(a) * ry[i], w))
        if i: F += [(n * (i - 1) + k, n * i + k, n * i + (k + 1) % n) for k in range(n)] + [(n * (i - 1) + k, n * i + (k + 1) % n, n * (i - 1) + (k + 1) % n) for k in range(n)]
    return np.vstack(V), np.array(F)
def join(*T): k = 0; V, F = [], []; [(V.append(v), F.append(f + k), k := k + len(v)) for v, f in T]; return np.vstack(V), np.vstack(F)
def steps(a, b, n=9): return np.linspace(a, b, n)
def box(c, h): V, F = tube([(c[0], c[1], c[2] - h[2]), (c[0], c[1], c[2] + h[2])], h[0] * 1.4, 4, h[1] * 1.4); return V, F

def figure(J, R):
    L = {}
    for k, v in J.items(): L[k] = np.array(v, float)
    for k in list(L):
        if k.endswith('.L'): L[k[:-2] + '.R'] = L[k] * (-1, 1, 1); R[k[:-2] + '.R'] = R[k]
    J = L; hz, sz = J['hip.L'][2], J['shoulder.L'][2]; mid = lambda z: (0, 0, z); hx = J['hip.L'][0]; w = hx + R['hip.L']; T = []
    for s in ('.L', '.R'):
        T += [tube(steps(J['shoulder' + s], J['elbow' + s]), R['elbow' + s]), tube(steps(J['elbow' + s], J['wrist' + s]), R['wrist' + s] * 1.3), tube(steps(J['hip' + s], J['knee' + s]), np.linspace(R['hip.L'], R['knee.L'], 9)), tube(steps(J['knee' + s], J['ankle' + s] * (1, 1, .2)), R['ankle.L'] * 1.2)]
    P = {'body': join(tube([mid(z) for z in steps(hz - R['hip.L'] * .7, J['neck'][2])], w * .9, 20, R['hip.L'] * 1.1), *T)}
    leg = lambda s, k, z1: tube([J['hip' + s] + (J['knee' + s] - J['hip' + s]) * t for t in steps(.12, z1)], R['hip.L'] * k); el, wr = J['elbow.L'], J['wrist.L']; ax = wr - el; wz = hz + .3 * (sz - hz)
    want = {}
    def part(n, g, k, mat='cloth'): P[n] = g; want[n] = k
    part('slacks', join(tube([mid(z) for z in steps(hz - R['hip.L'] * .6, wz)], w * 1.05, 20, R['hip.L'] * 1.3), leg('.L', 1.12, .95), leg('.R', 1.12, .95)), 'suit')
    part('kilt', tube([mid(z) for z in steps(hz - .3 * (hz - J['knee.L'][2]), wz)], np.linspace(w * 1.7, w * 1.15, 9), 24), 'skirt')
    part('gown', tube([mid(z) for z in steps(J['ankle.L'][2] * 1.5, wz)], np.linspace(w * 2.2, w * 1.2, 9), 24), 'skirt')
    part('girdle', tube([mid(wz - .012), mid(wz + .012)], w * 1.3, 24, R['hip.L'] * 1.6), 'band')
    part('bangle', tube(steps(el + ax * .75, el + ax * .95, 3), R['wrist.L'] * 1.9), 'on:leftLowerArm')
    part('garter', tube(steps(J['hip.L'] * .4 + J['knee.L'] * .6, J['hip.L'] * .35 + J['knee.L'] * .65, 3), R['hip.L'] * 1.05), 'on:leftUpperLeg')
    b = np.array((.02, R['hip.L'] * 1.3, hz + .03)); part('brush', tube([b + np.array((.1 * t, .16 * t, -.08 * t + .16 * t * t)) for t in steps(0, 1.2, 12)], np.linspace(.012, .022, 12)), 'tail')
    part('bead', box(wr + ax * .02 + np.array((0, -R['wrist.L'] * 1.4, 0)), (.006, .004, .006)), 'on:body')
    part('pouch', box((w * 1.3 + .012, 0, wz - .02), (.012, .03, .03)), 'on:girdle')
    hose = [np.array((-.03, -R['hip.L'] * 1.15 - .05 * np.sin(np.pi * t), hz + .02 + (sz - hz) * .75 * t)) for t in steps(0, 1, 14)]; part('pipe', tube(hose, .006, 8), 'span')
    sock = tube(steps(J['knee.L'] * .6 + J['ankle.L'] * .4, J['ankle.L']), R['ankle.L'] * 1.35); part('stocking', sock, 'cloth')
    info = dict(joints={k: dict(at=list(v), r=R[k]) for k, v in J.items()}, face=dict(chin=J['neck'][2] + .01)); return P, want, info

FIG = dict(chibi=(dict(neck=(0, 0, .64), **{'shoulder.L': (.09, 0, .58), 'elbow.L': (.15, 0, .51), 'wrist.L': (.21, 0, .44), 'hip.L': (.055, 0, .36), 'knee.L': (.065, 0, .22), 'ankle.L': (.07, 0, .08)}), {'neck': .028, 'shoulder.L': .034, 'elbow.L': .026, 'wrist.L': .017, 'hip.L': .045, 'knee.L': .034, 'ankle.L': .022}),
           full=(dict(neck=(0, 0, .82), **{'shoulder.L': (.09, 0, .77), 'elbow.L': (.17, 0, .66), 'wrist.L': (.25, 0, .58), 'hip.L': (.055, 0, .5), 'knee.L': (.07, 0, .3), 'ankle.L': (.085, 0, .07)}), {'neck': .023, 'shoulder.L': .031, 'elbow.L': .023, 'wrist.L': .014, 'hip.L': .055, 'knee.L': .036, 'ankle.L': .02}))
bad = 0
for who, (J, R) in FIG.items():
    P, want, info = figure(J, dict(R))
    for n, k in want.items():                                             # each garment by itself with what it needs beside it: nobody wears all of this at once
        with_ = {'pouch': ('girdle',)}.get(n, ()); got = sort.sort({m: (*P[m], 'body' if m == 'body' else 'cloth') for m in ('body', n, *with_)}, info).kind[n]
        if got != k: bad += 1; print(f'{who}: {n} is {got}, not {k}')
    said = sort.sort({m: (*P[m], 'body' if m == 'body' else 'cloth') for m in ('body', 'kilt', 'bead')}, info, {'kilt': 'cloth', 'bead': 'on', 'body': 'skin'}); bad += said.kind['kilt'] != 'cloth' or not said.kind['bead'].startswith('on:'); bad += not sort.sort({m: (*P[m], 'cloth') for m in ('body', 'kilt')}, info, {'kilt': 'trousers'}).notes
print(f'SORT {"FAILED" if bad else "passes"}: {sum(len(figure(J, dict(R))[1]) for J, R in FIG.values())} garments'); sys.exit(bool(bad))
