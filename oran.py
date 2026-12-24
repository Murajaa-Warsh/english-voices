import numpy as np
from kokoro import KPipeline
from record import tidy, opus, marked
from judge import Judge, pcm
P = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M'); J = Judge(P.g2p, marked)
for ph in ('Oɹˈɑn', 'ˌɔɹˈɑn', 'ˌOɹˈɑn', 'ɔɹˈæn', 'ˌɔɹˈæn', 'ˈɔɹɑn', 'ˈɔɹˌɑn', 'ˈOɹˌɑn', 'wəhɹˈɑn'):
    for v in ('af_heart', 'am_fenrir'):
        o = []
        for t in ('We live in Oran.', 'He works in Oran.', 'Oran is a beautiful city.', 'I travel to Oran on Friday.'):
            x = np.concatenate([r.audio.detach().cpu().numpy() for r in P(t.replace('Oran', f'[Oran](/{ph}/)'), voice=v, speed=0.95)]); opus(tidy(x), '/tmp/o.opus'); y = pcm(open('/tmp/o.opus', 'rb').read())
            L = J.logits(y).argmax(-1); o.append(J.heard(y, t)[1] + ' [' + ' '.join(J.cls[c] for i, c in enumerate(L) if c and (i == 0 or L[i - 1] != c)) + ']')
        print('ORAN', ph, v, ' | '.join(o), flush=True)
