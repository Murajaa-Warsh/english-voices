import json, sys, time, torch, soundfile as sf
from pathlib import Path
from qwen_tts import Qwen3TTSModel
O = Path('out/qwen'); O.mkdir(parents=True, exist_ok=True); T = json.load(open('texts.json')); torch.set_num_threads(4)
what = sys.argv[1]; L = lambda n: Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-' + n, device_map='cpu', dtype=torch.float32)
def go(name, f):
    a = time.time(); s = 0
    for i, x in enumerate(T): w, r = f(x); sf.write(O / f'{name}-{i}.wav', w[0], r); s += len(w[0]) / r; print(name, i, round(len(w[0]) / r, 1), round(time.time() - a), flush=True)
    print(name, 'seconds of speech', round(s, 1), 'made in', round(time.time() - a, 1), flush=True)
torch.manual_seed(7)
if what == 'men':
    m = L('CustomVoice')
    for v in ('Ryan', 'Aiden'): go(v, lambda x: m.generate_custom_voice(text=x, language='English', speaker=v))
else:
    m = L('VoiceDesign')
    D = {'Woman1': 'A warm, friendly American woman in her thirties, an English teacher. Clear, natural pronunciation, calm and pleasant, medium pitch, unhurried pace.', 'Woman2': 'A young British woman with a bright, clear and kind voice. Standard British accent, natural storytelling, careful articulation.'}
    R = {}
    for k, ins in D.items():
        ref = 'Good morning, everyone. Today we are going to read a short story together, and then I will ask you a few questions.'
        w, r = m.generate_voice_design(text=ref, language='English', instruct=ins); sf.write(O / f'{k}-ref.wav', w[0], r); R[k] = (w[0], r, ref); print(k, 'ref', len(w[0]) / r, flush=True)
    del m; import gc; gc.collect(); b = L('Base')
    for k, (w, r, ref) in R.items():
        P = b.create_voice_clone_prompt(ref_audio=(w, r), ref_text=ref, x_vector_only_mode=False); go(k, lambda x: b.generate_voice_clone(text=x, language='English', voice_clone_prompt=P))
