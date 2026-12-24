"""The same short text said by each man's voice, to choose one."""
import sys, subprocess, numpy as np
from kokoro import KPipeline
from record import tidy, SAY
V = {1: 'am_fenrir', 2: 'am_puck', 3: 'am_eric', 4: 'am_liam', 5: 'am_onyx', 6: 'am_echo', 7: 'am_adam', 8: 'bm_george', 9: 'bm_fable', 0: 'am_michael'}
T = "Good morning! My name is Karim. I live in Oran, and I work at a small café near the station. Do you want some coffee? My sister likes tea, but she drinks juice in the evening. Listen, and repeat after me: book, bridge, sweets, weather."
P = {}
for n, v in V.items():
    if v[0] not in P:
        P[v[0]] = KPipeline(lang_code=v[0], repo_id='hexgrad/Kokoro-82M')
        for w, ph in SAY['words'].items(): P[v[0]].g2p.lexicon.golds[w] = ph
    x = np.concatenate([r.audio.detach().cpu().numpy() for r in P[v[0]](T, voice=v, speed=0.95) if r.audio is not None]); x = tidy(x)
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'f32le', '-ar', '24000', '-ac', '1', '-i', '-', '-c:a', 'libmp3lame', '-b:a', '96k', f'{sys.argv[1]}/voice-{n}-{v}.mp3'], input=x.tobytes(), check=True)
    f = np.abs(np.fft.rfft(x)); q = np.fft.rfftfreq(len(x), 1 / 24000); print(n, v, round(len(x) / 24000, 1), 's', flush=True)
