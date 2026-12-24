"""Short sentences of level 0 said by each woman's voice, made as in the app, to choose one."""
import sys, subprocess, re, numpy as np
from kokoro import KPipeline
from record import tidy, cut, leads, SAY
V = {1: 'af_heart', 2: 'af_bella', 3: 'af_sarah', 4: 'af_kore', 5: 'af_aoede', 6: 'bf_emma'}
T = ['Good morning!', 'How are you?', 'My name is Karim.', 'I live in Oran.', 'She likes tea.', 'Where is the bus station?', 'I need a new book.', 'We play soccer on Friday.', 'Thank you very much.', 'See you tomorrow!', "I work at a small café near the station. My sister likes tea, but she drinks juice in the evening. Listen, and repeat after me: book, bridge, sweets, weather."]
P = {}
for n, v in V.items():
    if v[0] not in P:
        P[v[0]] = KPipeline(lang_code=v[0], repo_id='hexgrad/Kokoro-82M')
        for w, ph in SAY['words'].items(): P[v[0]].g2p.lexicon.golds[w] = ph
    o = []
    for t in T:
        y = None
        for lead, k in leads(t) + [('', 0)]:
            parts = []; toks = []; off = 0.0
            for r in P[v[0]](lead + t, voice=v, speed=0.95):
                if r.audio is None: continue
                x = r.audio.detach().cpu().numpy()
                for q in r.tokens or []: toks.append((q.text, None if q.start_ts is None else q.start_ts + off))
                off += len(x) / 24000; parts.append(x)
            y = np.concatenate(parts); y = cut(y, toks, k) if lead else y
            if y is not None: break
        o += [tidy(y), np.zeros(19200, dtype='float32')]
    x = np.concatenate(o); print(n, v, round(len(x) / 24000, 1), 's', flush=True)
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'f32le', '-ar', '24000', '-ac', '1', '-i', '-', '-c:a', 'libmp3lame', '-b:a', '96k', f'{sys.argv[1]}/woman-{n}.mp3'], input=x.tobytes(), check=True)
