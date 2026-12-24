"""The doubtful recordings, heard by a phoneme recogniser (wav2vec2, no dictionary: it writes the sounds, not words) and by
a stronger Whisper; new takes are made and the best are kept. python check.py <shard> <shards> <out>"""
import sys, json, re, io, zipfile, subprocess, lzma, time
from pathlib import Path
import numpy as np, torch
from scipy.signal import resample_poly
from record import cut, tidy, opus, marked, spoken, SAY, ASK
K, N, OUT = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
# name -> (right sounds: variants, wrong ones that it could be mistaken for)
MODE = sys.argv[4]
W = {l.split('\t')[0]: l.rstrip('\n').split('\t')[1:] for l in open('want.tsv', encoding='utf8') if l.strip()}
ALL = {l.split('\t')[0]: l.split('\t')[1:] for l in lzma.decompress(open('lists/L0.xz', 'rb').read()).decode().split('\n') if l}
site = json.loads(Path('site/voices.json').read_text())['packs']['0']; NOW = {}
for p, _ in site['parts']:
    z = zipfile.ZipFile('site/' + p)
    for n in z.namelist(): NOW[n] = (p, n)
def published(n): return zipfile.ZipFile('site/' + NOW[n][0]).read(n)
def pcm(b): return np.frombuffer(subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', '-', '-f', 'f32le', '-ar', '16000', '-ac', '1', '-'], input=b, capture_output=True, check=True).stdout, dtype='float32')

from transformers import Wav2Vec2ForCTC
from huggingface_hub import hf_hub_download
M = 'facebook/wav2vec2-lv-60-espeak-cv-ft'; vocab = json.load(open(hf_hub_download(M, 'vocab.json'))); net = Wav2Vec2ForCTC.from_pretrained(M).eval()
G = {'i': 'iː i', 'ɪ': 'ɪ ᵻ', 'eɪ': 'eɪ e eː', 'ɛ': 'ɛ', 'æ': 'æ', 'ɑ': 'ɑː ɑ a aː ɔ ɒ ɔː', 'oʊ': 'oʊ o oː əʊ', 'ʊ': 'ʊ', 'u': 'uː u', 'ə': 'ʌ ɐ ə', 'ɚ': 'ɜː ɚ', 'aɪ': 'aɪ', 'aʊ': 'aʊ', 'ɔɪ': 'ɔɪ',
     'oɹ': 'oːɹ ɔːɹ', 'ɑɹ': 'ɑːɹ', 'ɛɹ': 'ɛɹ', 'ɪɹ': 'ɪɹ', 'ʊɹ': 'ʊɹ', 'əl': 'əl', 'ɹ': 'ɹ r', 'g': 'ɡ g', 'iə': 'iə', 'aɪɚ': 'aɪɚ', 'n̩': 'n̩'}
for c in 'p b t d k f v θ ð s z ʃ ʒ tʃ dʒ m n ŋ l w j h ɾ ʔ'.split(): G[c] = c
cls = ['_'] + list(G); ids = [[vocab['<pad>']]] + [[vocab[t] for t in v.split() if t in vocab] for v in G.values()]; at = {c: i for i, c in enumerate(cls)}
def logits(x):                                        # log-probabilities of the groups of sounds
    x = np.pad(x, 3200); x = (x - x.mean()) / (x.std() + 1e-7)
    with torch.no_grad(): p = net(torch.tensor(x)[None]).logits[0].softmax(-1)
    q = torch.stack([p[:, i].sum(-1) if i else torch.zeros(len(p)) for i in ids], -1) + 1e-6
    return (q / q.sum(-1, keepdim=True)).log()
def ll(L, seq):
    t = torch.tensor([at[c] for c in seq]); return -float(torch.nn.functional.ctc_loss(L[:, None], t[None], torch.tensor([len(L)]), torch.tensor([len(t)]), reduction='sum', zero_infinity=False))
def greedy(L):
    b = L.argmax(-1).tolist(); return [cls[c] for i, c in enumerate(b) if c and (i == 0 or b[i - 1] != c)]
def judge(x, right, wrong):
    L = logits(x); g = greedy(L); r = [(ll(L, v.split()), v) for v in right]; best = max(r); w = max([ll(L, v.split()) for v in wrong] or [-1e9])
    free = max(ll(L, g) if g else -1e9, best[0]); n = len(best[1].split())
    return {'fit': (best[0] - free) / n, 'margin': best[0] - w, 'hears': ' '.join(g)}
from faster_whisper import WhisperModel
asr = WhisperModel('medium.en', device='cpu', compute_type='int8', cpu_threads=4)
def hear(x):
    seg, _ = asr.transcribe(np.pad(x, 4000).astype('float32'), language='en', beam_size=5, without_timestamps=True, condition_on_previous_text=False)
    return ' '.join(s.text.strip() for s in seg)


PIPE = None
def g2p(t):
    global PIPE
    if PIPE is None:
        from kokoro import KPipeline
        PIPE = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M', **({'model': False} if MODE == 'scan' else {}))
        for w, ph in SAY['words'].items():
            for x in (w, w.capitalize()): PIPE.g2p.lexicon.golds[x] = ph
    return PIPE.g2p(t)[0]
KO = [('ɑɹ', 'ɑɹ'), ('ɔɹ', 'oɹ'), ('ɛɹ', 'ɛɹ'), ('ɪɹ', 'ɪɹ'), ('ʊɹ', 'ʊɹ'), ('ɜɹ', 'ɚ'), ('əɹ', 'ɚ'), ('ᵊl', 'əl'), ('əl', 'əl'), ('A', 'eɪ'), ('I', 'aɪ'), ('O', 'oʊ'), ('W', 'aʊ'), ('Y', 'ɔɪ'), ('ʤ', 'dʒ'), ('ʧ', 'tʃ'), ('T', 'ɾ'),
      ('ᵊ', 'ə'), ('ʌ', 'ə'), ('ɐ', 'ə'), ('ᵻ', 'ɪ'), ('ɔ', 'ɑ'), ('ɡ', 'g'), ('ɾ', 'ɾ')] + [(c, c) for c in G if len(c) == 1]
def classes(ph):
    ph = re.sub('[ˈˌː ,.!?;:—…"“”]', '', ph); o = []
    while ph:
        for a, b in KO:
            if ph.startswith(a): o.append(b); ph = ph[len(a):]; break
        else: ph = ph[1:]
    return o
def versions(o):                                      # the same word may be heard in other right ways
    s = ' '.join(o); v = {s}
    for a, b in (('ɾ', 'd'), ('ɾ', 't'), ('əl', 'ə l'), ('əl', 'oʊ'), ('ɚ', 'ə ɹ'), ('n t s', 'n s'), ('n d z', 'n z'), ('oɹ', 'oʊ ɹ'), ('ɛɹ', 'eɪ ɹ'), ('ɪɹ', 'i ɹ'), ('ɪ', 'i'), ('ɪ', 'ə'), ('æ', 'ɛ'), ('ʊ', 'oʊ'), ('l ', 'əl '), ('t j u', 'tʃ u')):
        for x in list(v):
            if (' ' + a + ' ') in ' ' + x + ' ': v.add((' ' + x + ' ').replace(' ' + a + ' ', ' ' + b + ' ').strip())
    return list(v)[:60]

g2p('a')
small = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=4)
def hear2(x):
    seg, _ = small.transcribe(np.pad(x, 4000).astype('float32'), language='en', beam_size=5, without_timestamps=True, condition_on_previous_text=False)
    return ' '.join(s.text.strip() for s in seg)
simple = lambda t: re.sub(r"[^a-z0-9]+", ' ', t.lower().replace('’', '').replace("'", '')).strip()
def snd(t):
    t = re.sub(r'[ˈˌː ,.!?;:—…"“”]', '', g2p(t) or '')
    for a, b in (('ʌ', 'ə'), ('ɐ', 'ə'), ('ᵻ', 'ɪ'), ('ɔ', 'ɑ'), ('T', 't'), ('nts', 'ns'), ('ndz', 'nz'), ('ss', 's'), ('ᵊ', 'ə')): t = t.replace(a, b)
    return t
def total(j, x, text, forms):
    ok = {snd(f) for f in forms}; a, b = hear(x), hear2(x); same = [simple(h) == simple(text) or snd(h) in ok for h in (a, b)]
    j.update(med=a, sm=b, same=same, T=max(j['fit'], -3) + 0.6 * same[0] + 0.4 * same[1] + 0.1 * max(-3, min(3, j['margin']))); return j
def edges(x, toks, n, m):                             # between the silence before the word n+1 and the one before the last m words
    words = [t for t in toks if re.search('[A-Za-z0-9]', t[0])]; e = np.array([np.sqrt((x[i:i + 240] ** 2).mean()) for i in range(0, len(x) - 240, 240)]); quiet = e < 0.008 * e.max()
    a = cut(x, toks, n)
    if a is None or words[-m][1] is None: return None
    i = int(words[-m][1] * 100); run = 0; end = None
    for k in range(min(len(quiet) - 1, i + 25), max(0, i - 70), -1):   # back from the first word of the end
        if quiet[k]: run += 1
        else:
            if run >= 8: end = k + 1; break
            run = 0
    if end is None: return None
    y = x[len(x) - len(a):(end + 8) * 240]; return y if len(y) > 2400 else None

def say(text, voice, speed, lead, tail):
    parts = []; toks = []; off = 0.0
    for r in PIPE(lead[0] + text + (' ' + tail[0] if tail else ''), voice=voice, speed=speed):
        if r.audio is None: continue
        x = r.audio.detach().cpu().numpy()
        for t in r.tokens or []: toks.append((t.text, None if t.start_ts is None else t.start_ts + off))
        off += len(x) / 24000; parts.append(x)
    x = np.concatenate(parts); x = edges(x, toks, lead[1], tail[1]) if tail else cut(x, toks, lead[1]); return None if x is None else tidy(x)
SP = {l.split('\t')[0]: l.rstrip('\n').split('\t')[1:] for l in open('make.tsv', encoding='utf8') if l.strip()}
for n in [l.strip() for l in open('retake.txt') if l.strip()][K::N]:
    who, text = ALL[n]; one = len(text.split()) == 1; punct = text.strip()[-1:] in '.!?"…'; own = ASK['female'] if who == 'f' else ASK['male']; m = marked(text)
    if n in SP: right, wrong, forms = SP[n][1].split(' / '), [v for v in SP[n][2].split(' / ') if v], SP[n][3].split(' / ')
    else:
        right = versions(classes(g2p(m))); forms = [m] if punct else [m + '.', m + '!']
        wrong = [' '.join(v.split()[:-1]) for v in right if len(v.split()) > 1 and v.split()[-1] in 'p b t d k g f v s z tʃ dʒ m n'.split()]
        wrong = [v for v in wrong if v not in right]
    last = text.split()[-1]
    if re.search(r"[ptkf]e?s$|t's$", last) and not punct:   # the s after p, t, k is often lost at the end: said longer
        ph = re.sub('[.!?]', '', g2p(last)); forms += [m[:len(m) - len(last)] + f'[{last}](/{ph}s/).' if m.endswith(last) else m + '.']
    b = published(n); x = pcm(b); now = total(judge(x, right, wrong), x, text, forms)
    print(f"\n### {text} ({who}) {n}\nNOW  T {now['T']:.2f} fit {now['fit']:.2f} margin {now['margin']:.1f} | {now['hears']} | {now['med']} | {now['sm']}", flush=True); best = None
    others = {'m': ['am_fenrir', 'am_puck'], 'f': ['af_bella', 'af_sarah']}[who] if one else []
    for voice in [own] + others:
        c = []
        for f in forms:
            for lead, tail in ([(l, None) for l in ((('The next word is: ', 4), ('Now, say this word. ', 4), ('Repeat after me: ', 3), ('Please repeat. ', 2)) if not punct else (('Now, say this. ', 3), ('Repeat after me: ', 3), ('Please repeat. ', 2)))] + [(('The next word is: ', 4), ('Again, please.', 2)), (('Repeat after me: ', 3), ('Is it clear?', 3))]):
                for sp in (0.8, 0.88, 0.96):
                    x = say(f, voice, sp, lead, tail)
                    if x is None or not 0.2 < len(x) / 24000 < 1.2 + 0.12 * len(text): continue
                    opus(x, OUT / 't.opus'); b = (OUT / 't.opus').read_bytes(); y = pcm(b); j = judge(y, right, wrong)
                    j.update(b=b, x=y, how=f'{voice} {f} | {lead[0].strip()} {sp} {tail and tail[0]}', secs=len(x) / 24000); j['s'] = max(j['fit'], -3) + 0.1 * max(-3, min(3, j['margin'])); c.append(j)
        c.sort(key=lambda j: -j['s'])
        for j in c[:7]:
            total(j, j['x'], text, forms); j['T'] -= 0 if voice == own else 0.2
            if best is None or j['T'] > best['T']: best = j
            if all(j['same']): break
        if best and all(best['same']) and best['fit'] > -0.4: break
    (OUT / 't.opus').unlink(missing_ok=True); j = best
    if j is None: print('NONE'); continue
    k = j['T'] > now['T'] + 0.15
    print(f"{'NEW ' if k else 'KEEP'} T {j['T']:.2f} fit {j['fit']:.2f} margin {j['margin']:.1f} {j['secs']:.2f}s | {j['hears']} | {j['med']} | {j['sm']} | {j['how']}", flush=True)
    if k: (OUT / n).write_bytes(j['b'])
