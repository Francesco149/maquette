"""A finished model as its own reference: ref/*.png and the face close-ups of a workspace, rendered from its out/model.blend, as the gates
expect them. Used by the self-test; also a way to give an agent the pictures of a model you already have.
  blender -b --disable-autoexec -P tools/refs_from_model.py -- WORKSPACE"""
import bpy, sys, os, json
ws = os.path.abspath(sys.argv[sys.argv.index('--') + 1]); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../kit/mq')); import shots
T = json.load(open(ws + '/ref/task.json')); V = T['views']; shots.load(ws + '/out/model.blend')
shots.run(None, ws + '/ref/x', dict(mode='tex', res=2048, views=V)); shots.run(None, ws + '/ref/face', dict(mode='tex', res=1536, focus=T['face_focus'], views={k: v for k, v in V.items() if k != 'back'}))
for v in V: os.replace(f'{ws}/ref/x_{v}.png', f'{ws}/ref/{v}.png')
print('REFS', ', '.join(sorted(os.listdir(ws + '/ref'))))
