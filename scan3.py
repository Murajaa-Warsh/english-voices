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
FIX = {p.name: p for p in Path('fixed/L0').glob('*.opus')}
def published(n): return FIX[n].read_bytes() if n in FIX else zipfile.ZipFile('site/' + NOW[n][0]).read(n)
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
        PIPE = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M', **({'model': False} if MODE != 'make' else {}))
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
ONLY = set(open('only.txt').read().split()) if MODE == 'only' else set()

# Every recording: what Whisper writes, and for each sound of the text how clearly it is heard at its place (CTC alignment).
SOFT = {'ɾ': 't d', 't': 'ɾ ʔ d', 'd': 'ɾ t', 'ɪ': 'ə i eɪ', 'ə': 'ɪ ɑ ɛ æ ʊ', 'æ': 'ɛ ɑ ə eɪ', 'ɛ': 'æ ɪ eɪ ə', 'ɑ': 'ə æ oʊ aʊ oɹ ɑɹ', 'oʊ': 'ɑ ə aʊ oɹ əl', 'ʊ': 'ə u ɑ oʊ ʊɹ', 'u': 'ʊ oʊ', 'ɚ': 'ə ɹ oɹ', 'i': 'ɪ iə', 'z': 's', 's': 'z', 'v': 'f', 'f': 'v', 'ð': 'd θ', 'θ': 'ð f',
        'ŋ': 'n', 'n': 'ŋ n̩ m', 'aʊ': 'æ ɑ', 'aɪ': 'ɑ aɪɚ', 'ɔɪ': 'oʊ', 'eɪ': 'ɛ ɪ', 'oɹ': 'oʊ ʊɹ ɹ ɚ ɑɹ', 'ɑɹ': 'ɑ ɹ', 'ɛɹ': 'ɛ eɪ ɹ', 'ɪɹ': 'i ɪ ɹ ɚ', 'ʊɹ': 'oɹ ʊ u ɹ ɚ', 'əl': 'l ə oʊ ʊ', 'l': 'əl oʊ', 'ɹ': 'ɚ oɹ ɑɹ ɛɹ ɪɹ ʊɹ', 'k': 'g', 'g': 'k', 'p': 'b', 'b': 'p', 'm': 'n', 'dʒ': 'tʃ ʒ d', 'tʃ': 'dʒ t ʃ', 'ʃ': 'tʃ s', 'ʒ': 'dʒ ʃ z', 'j': 'i', 'w': 'u', 'h': '', 'ʔ': ''}
def words(text):                                      # [word, its sounds]
    o = []
    for t in PIPE.g2p(marked(text))[1]:
        c = classes(t.phonemes or '')
        if not c: continue
        if o and re.fullmatch(r"'\w+", t.text): o[-1][0] += t.text; o[-1][1] += c
        else: o.append([t.text, c])
    return o
def align(L, seq):                                    # for each sound: its best log-probability on the frames that it gets
    L = L.numpy(); hard = np.stack([L[:, at[c]] for c in seq], 1)
    E = np.stack([np.max([L[:, at[c]]] + [L[:, at[x]] - 1.0 for x in SOFT.get(c, '').split()], 0) for c in seq], 1); T, n = E.shape; S = 2 * n + 1
    e = np.empty((T, S), 'float32'); e[:, 0::2] = L[:, :1]; e[:, 1::2] = E; D = np.full(S, -1e9, 'float32'); D[:2] = e[0, :2]; B = np.zeros((T, S), 'int8')
    skip = np.zeros(S, bool); skip[3::2] = [seq[i] != seq[i - 1] for i in range(1, n)]
    for t in range(1, T):
        a = D; b = np.concatenate([[-1e9], D[:-1]]); c = np.where(skip, np.concatenate([[-1e9, -1e9], D[:-2]]), -1e9); m = np.stack([a, b, c]); k = m.argmax(0); D = m[k, np.arange(S)] + e[t]; B[t] = k
    s = S - 1 if D[S - 1] > D[S - 2] else S - 2; best = np.full(n, -99.0); fr = np.zeros(n, int)
    for t in range(T - 1, -1, -1):
        if s % 2:
            if E[t, s // 2] > best[s // 2]: best[s // 2] = E[t, s // 2]; fr[s // 2] = t
        s -= int(B[t, s])
    return best, fr
rows = sorted(((n, *r) for n, r in ALL.items() if n in NOW and (MODE != 'only' or n in ONLY)), key=lambda r: (len(r[2]), r[0]))[K::N]; t0 = time.time()
for i, (n, who, text) in enumerate(rows):
    x = pcm(published(n)); w = words(text); seq = [c for _, cs in w for c in cs]; L = logits(x); b, fr = align(L, seq); weak = []; p = 0
    for wd, cs in w:
        for q, c in enumerate(cs):
            if b[p] < -2.3: weak.append(f"{wd}:{q + 1}/{len(cs)}:{c}:{b[p]:.1f}")
            p += 1
    e = np.sqrt(np.convolve(x ** 2, np.ones(320) / 320, 'same'))[::160]; q = e < 0.01 * e.max(); run = mx = 0
    for v in q[8:-8]: run = run + 1 if v else 0; mx = max(mx, run)
    seg, _ = asr.transcribe(np.pad(x, 4000).astype('float32'), language='en', beam_size=2 if len(text) > 25 else 5, without_timestamps=len(x) < 28 * 16000, condition_on_previous_text=False); h = ' '.join(s.text.strip() for s in seg)
    print('\t'.join(['FULL', n, who, text, h, f'{len(x) / 16000:.2f}', str(len(seq)), f'{b.mean():.2f}', f'{mx / 100:.2f}', ' '.join(weak), ' '.join(greedy(L))]), flush=True)
    if i % 50 == 0: print('at', i, len(rows), round(time.time() - t0), flush=True)
