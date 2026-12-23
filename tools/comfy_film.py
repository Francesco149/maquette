#!/usr/bin/env python3
"""comfy_film.py IMAGE LAST PROMPT OUT.mp4     a film from a first and a last frame (LAST -: it may end anywhere), made by MiniMax H3 (open weights, with the six-step Pika H3 Flex LoRA) in your own ComfyUI. Python alone, nothing to install.
  config.env:  MQ_VIDEO='python3 /path/to/maquette/tools/comfy_film.py {image} {last} {prompt} {out}'      MQ_COMFY=http://127.0.0.1:8188 (where ComfyUI listens)      MQ_SEED=11 (another number, another take)      MQ_FRAMES=124 (24 a second)
comfy_film.py --check     what that ComfyUI has and lacks. The model files (about 41 GB) come with ComfyUI's own template "video_pika_h3_flex_fl2va": open it once, it offers the downloads."""
import json, os, struct, sys, time, urllib.error, urllib.parse, urllib.request, uuid
U = os.environ.get('MQ_COMFY', 'http://127.0.0.1:8188').rstrip('/')
FILES = dict(UNETLoader=('unet_name', 'minimax_h3_fl2va_pruned_int8_convrot.safetensors'), LoraLoaderModelOnly=('lora_name', 'pika_h3_flex_fl2va_v1_avg_rank_56_bf16.safetensors'), CLIPLoader=('clip_name', 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'), VAELoader=('vae_name', 'minimax_h3_video_vae_int8_convrot.safetensors'))
def call(path, data=None, kind='application/json', raw=False):
    with urllib.request.urlopen(urllib.request.Request(U + path, data=data, headers={'Content-Type': kind} if data is not None else {}), timeout=60) as r: b = r.read()
    return b if raw else json.loads(b or b'{}')
def upload(path):
    name = f'mq_{uuid.uuid4().hex[:8]}.png'; b = uuid.uuid4().hex; body = f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n'.encode() + open(path, 'rb').read() + f'\r\n--{b}--\r\n'.encode()
    return call('/upload/image', body, f'multipart/form-data; boundary={b}')['name']
def check():
    try: s = call('/system_stats')
    except OSError as e: sys.exit(f'no ComfyUI at {U} ({e}): start it, or set MQ_COMFY')
    d = s['devices'][0]; print(f"ComfyUI {s['system'].get('comfyui_version', '?')} at {U}: {d['name']}, {d['vram_total'] / 2**30:.0f} GB, {s['system'].get('ram_total', 0) / 2**30:.0f} GB of memory"); bad = 0; have = call('/object_info')
    for n, (k, f) in FILES.items():
        o = have.get(n, {}).get('input', {}).get('required', {}).get(k, [[]]); o = o[0] if isinstance(o[0], list) else (o[1] or {}).get('options', []); ok = f in o; bad += not ok; print('ok     ' if ok else 'MISSING', f)
    for n in ('MiniMaxH3ImageToVideo', 'ManualSigmas', 'CreateVideo', 'SaveVideo'):
        if n not in have: bad += 1; print('MISSING node', n, '(update ComfyUI)')
    return bad
if sys.argv[1:] == ['--check']: sys.exit(1 if check() else 0)
if len(sys.argv) != 5: sys.exit(__doc__)
first, last, prompt, out = sys.argv[1:]; w, h = struct.unpack('>II', open(first, 'rb').read(24)[16:]); T = int(os.environ.get('MQ_FRAMES', 124))      # frames, 24 a second: the model counts in 17k + 5
free = last == '-'; text = 'How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video' + ('' if free else f'; Picture 2 (from Shot 1) aligns with the {T / 24:.2f}-second mark of the target video') + f'.\n\nintegrated_multimodal_description: [Shot 1] {prompt} The shot begins exactly on Picture 1' + ('' if free else ' and ends exactly on Picture 2') + '. No sound, no speech.'
N = lambda t, **k: dict(class_type=t, inputs=k); F = {k: v[1] for k, v in FILES.items()}
G = {'1': N('UNETLoader', unet_name=F['UNETLoader'], weight_dtype='default'), '2': N('LoraLoaderModelOnly', model=['1', 0], lora_name=F['LoraLoaderModelOnly'], strength_model=1.), '3': N('CLIPLoader', clip_name=F['CLIPLoader'], type='minimax', device='default'), '4': N('VAELoader', vae_name=F['VAELoader']),
     '5': N('LoadImage', image=upload(first)), **({} if free else {'6': N('LoadImage', image=upload(last))}), '7': N('MiniMaxH3ImageToVideo', clip=['3', 0], vae=['4', 0], prompt=text, width=w // 32 * 32, height=h // 32 * 32, length=T, first_frame=['5', 0], **({} if free else dict(last_frame=['6', 0]))), '8': N('RandomNoise', noise_seed=int(os.environ.get('MQ_SEED', 11))),
     '9': N('BasicGuider', model=['2', 0], conditioning=['7', 0]), '10': N('KSamplerSelect', sampler_name='lcm'), '11': N('ManualSigmas', sigmas='1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0'), '12': N('SamplerCustomAdvanced', noise=['8', 0], guider=['9', 0], sampler=['10', 0], sigmas=['11', 0], latent_image=['7', 1]),
     '13': N('VAEDecode', samples=['12', 0], vae=['4', 0]), '14': N('CreateVideo', images=['13', 0], fps=24), '15': N('SaveVideo', video=['14', 0], filename_prefix='maquette/film', format='auto', codec='auto')}
try: i = call('/prompt', json.dumps(dict(prompt=G)).encode())['prompt_id']
except urllib.error.HTTPError as e: check(); sys.exit(f'ComfyUI refused: {e.read().decode()[:600]}')
t0 = time.time(); miss = 0; print('filming: 5 to 8 minutes on a 10 GB card', file=sys.stderr)
while True:
    time.sleep(5)
    try: H = call(f'/history/{i}').get(i); q = call('/queue'); here = i in json.dumps(q)
    except OSError: miss += 1; H, here = None, miss < 24
    if H and H.get('outputs'): break
    if H and H.get('status', {}).get('status_str') == 'error': sys.exit('ComfyUI failed: ' + json.dumps(H['status'])[-900:])
    if not H and not here:
        time.sleep(3); H = call(f'/history/{i}').get(i)                    # between queue and history for a moment
        if not (H and H.get('outputs')): sys.exit('ComfyUI no longer knows the job (restarted?)')
        break
    if time.time() - t0 > 3600: sys.exit('an hour and no film: is the card busy or too small?')
v = next(x for o in H['outputs'].values() for k in ('images', 'videos', 'gifs', 'video') for x in o.get(k, []) if isinstance(x, dict) and x['filename'].endswith('.mp4'))
open(out, 'wb').write(call('/view?' + urllib.parse.urlencode(dict(filename=v['filename'], subfolder=v.get('subfolder', ''), type=v.get('type', 'output'))), raw=True)); print(f'{out} ({time.time() - t0:.0f} s)')
