"""The doubtful recordings, heard by a phoneme recogniser (wav2vec2, no dictionary: it writes the sounds, not words) and by
a stronger Whisper; new takes are made and the best are kept. python check.py <shard> <shards> <out>"""
import sys, json, re, io, zipfile, subprocess, lzma, time
from pathlib import Path
import numpy as np, torch
from scipy.signal import resample_poly
from record import cut, tidy, opus, marked, spoken, SAY, ASK
K, N, OUT = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
# name -> (right sounds: variants, wrong ones that it could be mistaken for)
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

if K == 0:                                            # known good recordings: what is a normal result?
    from phonemizer import phonemize; from phonemizer.separator import Separator
    back = {t: c for c, v in G.items() for t in v.split()}; rng = np.random.RandomState(3); names = [n for n in ALL if n in NOW and re.fullmatch(r'[a-z]{3,8}', ALL[n][1])]
    fits = []
    for n in rng.permutation(names)[:60]:
        ph = phonemize(ALL[n][1], language='en-us', backend='espeak', strip=True, separator=Separator(phone=' ', word=' ')).split()
        if any(p not in back for p in ph): continue
        j = judge(pcm(published(n)), [' '.join(back[p] for p in ph)], []); fits.append(j['fit']); print('CONTROL', f"{j['fit']:.2f}", ALL[n][1], ' '.join(ph), '|', j['hears'], flush=True)
    print('CONTROL fits', np.round(np.percentile(fits, [5, 10, 25, 50, 75]), 2), flush=True)

from kokoro import KPipeline
pipe = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M')
for w, ph in SAY['words'].items():
    for x in (w, w.capitalize()): pipe.g2p.lexicon.golds[x] = ph
def say(text, voice, speed, lead):
    parts = []; toks = []; off = 0.0
    for r in pipe(lead[0] + text, voice=voice, speed=speed):
        if r.audio is None: continue
        x = r.audio.detach().cpu().numpy()
        for t in r.tokens or []: toks.append((t.text, None if t.start_ts is None else t.start_ts + off))
        off += len(x) / 24000; parts.append(x)
    x = cut(np.concatenate(parts), toks, lead[1]); return None if x is None else tidy(x)
LEADS = [('The next word is: ', 4), ('Now, say this word. ', 4), ('Listen. ', 1), ('Please repeat. ', 2), ('Repeat after me: ', 3)]
for n in sorted(W)[K::N]:
    who, text = ALL[n]; right, wrong = W[n][1].split(' / '), [v for v in W[n][2].split(' / ') if v] if len(W[n]) > 2 else []
    voice = ASK['female'] if who == 'f' else ASK['male']; j = judge(pcm(published(n)), right, wrong); b = published(n)
    print(f"\n### {text} ({who}) {n}  Kokoro: {pipe.g2p(marked(text))[0]}\nNOW   fit {j['fit']:.2f} margin {j['margin']:.1f} | {j['hears']} | {hear(pcm(b))}", flush=True)
    if W[n][0] != text: print('!! other text in want.tsv:', W[n][0])
    c = []; word = text[-1] not in '.!?'
    for lead in LEADS[0 if word else 1:]:
        if not word and 'word' in lead[0]: lead = ('Now, say this. ', 3)
        for sp in (0.78, 0.86, 0.95, 1.04):
            for tail in (('.', '!') if word else ('',)):
                x = say(marked(text) + tail, voice, sp, lead)
                if x is None: continue
                opus(x, OUT / 't.opus'); b = (OUT / 't.opus').read_bytes(); j = judge(pcm(b), right, wrong); j.update(b=b, how=f'{lead[0].strip()} {sp}{tail}', secs=len(x) / 24000, sp=sp)
                j['s'] = max(j['fit'], -3) + 0.12 * min(j['margin'], 6) - (0.15 if sp < 0.8 else 0); c.append(j)
    (OUT / 't.opus').unlink(missing_ok=True); c.sort(key=lambda j: -j['s'])
    for i, j in enumerate(c[:5]):
        print(f"{i} s {j['s']:.2f} fit {j['fit']:.2f} margin {j['margin']:.1f} {j['secs']:.2f}s | {j['hears']} | {hear(pcm(j['b']))} | {j['how']}", flush=True); (OUT / f'{n[:-5]}.{i}.opus').write_bytes(j['b'])
