import json, time, traceback, numpy as np, torch, soundfile as sf, torchaudio
from pathlib import Path
import ptts
O = Path('out'); O.mkdir(exist_ok=True); T = json.load(open('texts.json'))
US = dict(f='Zoey Juniper Everly Harper Hadley Delia Marlowe Brooklyn'.split(), m='Easton Micah Trevor Russell Preston Miles Sterling'.split())
UK = dict(f='Maeve Freya Pippa Elodie-Rose Imogen Lottie Bryony Tilly'.split(), m='Alfie Hugh Edwin Spencer Toby Teddy Reuben'.split())
mos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True)
def score(p): y, r = sf.read(p, dtype='float32'); y = y if y.ndim == 1 else y[:, 0]; return float(mos(torch.from_numpy(y)[None], r))
from faster_whisper import WhisperModel
W = WhisperModel('small.en', device='cpu', compute_type='int8'); import re
norm = lambda s: re.sub(r'[^a-z ]', '', s.lower().replace("'", '')).split()
def heard(p): return ' '.join(x.text for x in W.transcribe(str(p), beam_size=5)[0])
def line(name, ps):
    s = [score(p) for p in ps]; e = [i for i, p in enumerate(ps) if norm(heard(p)) != norm(T[i])]
    print('RESULT', name, 'mos', round(float(np.mean([x for i, x in enumerate(s) if i != 3])), 3), 'word', round(s[3], 2), 'not heard:', e, 'sec', round(sum(sf.info(str(p)).duration for p in ps), 1), flush=True)
t = ptts.TTS('hf://gradium/phonon-31m-en', lang='en')
for ac, D in (('us', US), ('uk', UK)):
    for g in 'fm':
        for v in D[g]:
            try:
                ps = [O / f'phonon-{ac}-{g}-{v}-{i}.wav' for i in range(len(T))]
                for i, x in enumerate(T): t.save(str(ps[i]), x, voice=v)
                line(f'phonon {ac} {g} {v}', ps)
            except Exception: traceback.print_exc()
from kokoro import KPipeline
for v in ('af_heart', 'am_fenrir', 'am_michael', 'bf_emma', 'bm_george'):
    P = KPipeline(lang_code=v[0], repo_id='hexgrad/Kokoro-82M'); ps = []
    for i, x in enumerate(T):
        y = np.concatenate([r.audio.numpy() for r in P(x, voice=v, speed=0.95) if r.audio is not None]); p = O / f'kokoro-{v}-{i}.wav'; sf.write(p, y, 24000); ps.append(p)
    line('kokoro ' + v, ps)
