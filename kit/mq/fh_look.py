"""Show a picture to the model inside Freehand (https://github.com/microsoft/FreeHand): its prompt says to add the picture to the session's
transcript.json; this does it in one call, in the format of the session's provider.     python3 fh_look.py PICTURE.png [label]"""
import base64, json, os, sys, tempfile
p = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(p); S = os.environ['FREEHAND_SESSION']; T = S + '/transcript.json'
b = base64.b64encode(open(p, 'rb').read()).decode(); prov = json.load(open(S + '/config.json')).get('provider', 'openai-responses'); mime = 'image/jpeg' if p.lower().endswith(('jpg', 'jpeg')) else 'image/png'
msg = {'openai-responses': {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': label}, {'type': 'input_image', 'detail': 'high', 'image_url': f'data:{mime};base64,{b}'}]},
       'anthropic': {'role': 'user', 'content': [{'type': 'text', 'text': label}, {'type': 'image', 'source': {'type': 'base64', 'media_type': mime, 'data': b}}]},
       'openai-chat': {'role': 'user', 'content': [{'type': 'text', 'text': label}, {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{b}'}}]}}.get(prov)
if not msg: sys.exit(f'unknown provider {prov}: add the picture to {T} yourself: {p}')
old = open(T, 'rb').read(); d = json.loads(old); (d if isinstance(d, list) else d['items']).append(msg)
f, t = tempfile.mkstemp(dir=S); os.write(f, json.dumps(d, ensure_ascii=False).encode()); os.close(f)
if open(T, 'rb').read() != old: os.remove(t); sys.exit('the session changed meanwhile: run it again, on its own')
os.replace(t, T); print(f'attached {label}: you see it in your next turn')
