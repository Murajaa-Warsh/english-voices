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


small = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=4)
def text_of(m, x):
    seg, _ = m.transcribe(np.pad(x, 4000).astype('float32'), language='en', beam_size=5, without_timestamps=len(x) < 28 * 16000, condition_on_previous_text=False); return ' '.join(s.text.strip() for s in seg)
def snd(t):
    t = re.sub(r'[ˈˌː ,.!?;:—…"“”]', '', g2p(t) or '')
    for a, b in (('ʌ', 'ə'), ('ɐ', 'ə'), ('ᵻ', 'ɪ'), ('ɔ', 'ɑ'), ('T', 't'), ('nts', 'ns'), ('ndz', 'nz'), ('ss', 's'), ('ᵊ', 'ə')): t = t.replace(a, b)
    return t
from difflib import SequenceMatcher
plain = lambda t: re.sub(r"[^a-z0-9' ]+", ' ', re.sub(r'(?<=\d)[:](?=\d)', ' ', t.lower().replace('’', "'"))).split()
def wrong_words(text, h):                             # the words that Whisper writes otherwise (not those that sound the same)
    a, b = plain(text), plain(h); o = []
    for op, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == 'equal': continue
        p, q = snd(' '.join(a[i:j])) if j > i else '', snd(' '.join(b[k:l])) if l > k else ''
        if p == q or (p and q and SequenceMatcher(None, p, q, autojunk=False).ratio() > 0.84 and any(w.capitalize().split("'")[0] in SAY['words'] for w in a[i:j])): continue
        o.append(f"{' '.join(a[i:j])}>{' '.join(b[k:l])}")
    return o
def look(x, text):
    w = words(text); seq = [c for _, cs in w for c in cs]; b, fr = align(logits(x), seq); weak = []; p = 0; cost = 0.0
    for wd, cs in w:
        for q, c in enumerate(cs):
            if b[p] < -2.3: weak.append(f"{wd}:{q + 1}/{len(cs)}:{c}:{b[p]:.1f}"); cost += min(5, -b[p] - 1.8) / 5
            p += 1
    return {'weak': weak, 'cost': cost, 'mean': float(b.mean())}
def full(j, x, text):
    a, b = wrong_words(text, text_of(asr, x)), wrong_words(text, text_of(small, x)); j.update(med=a, sm=b, T=-j['cost'] + 0.3 * j['mean'] - len(a) - 0.6 * len(b)); return j
def say(text, voice, speed, lead, tail):
    parts = []; toks = []; off = 0.0
    for r in PIPE((lead[0] if lead else '') + text + (' ' + tail[0] if tail else ''), voice=voice, speed=speed):
        if r.audio is None: continue
        x = r.audio.detach().cpu().numpy()
        for t in r.tokens or []: toks.append((t.text, None if t.start_ts is None else t.start_ts + off))
        off += len(x) / 24000; parts.append(x)
    x = np.concatenate(parts)
    if lead: x = edges(x, toks, lead[1], tail[1]) if tail else cut(x, toks, lead[1])
    return None if x is None else tidy(x)
SP = {l.split('\t')[0]: l.rstrip('\n').split('\t')[4].split(' / ') for l in open('make.tsv', encoding='utf8') if l.strip()}
MORE = {l.split('\t')[0]: l.rstrip('\n').split('\t')[1].split(' / ') for l in open('forms.tsv', encoding='utf8') if l.strip()}
todo = [l.strip() for l in open('redo.txt') if l.strip()][K::N]; t0 = time.time()
for z, n in enumerate(todo):
    who, text = ALL[n]; one = len(text.split()) == 1; punct = text.strip()[-1:] in '.!?"…'; own = ASK['female'] if who == 'f' else ASK['male']; m = marked(text)
    forms = MORE.get(n) or SP.get(n) or ([m] if punct else [m + '.', m + '!'])
    if n not in MORE and n not in SP and not punct and re.search(r"[ptkf]e?s$|t's$", text.split()[-1]) and m.endswith(text.split()[-1]):
        last = text.split()[-1]; forms = forms + [m[:len(m) - len(last)] + f"[{last}](/{re.sub('[.!?]', '', g2p(last))}s/)."]
    x = pcm(published(n)); now = full(look(x, text), x, text); best = None
    print(f"\n### {text} ({who}) {n}\nNOW  T {now['T']:.2f} | {' '.join(now['weak'])} | {now['med']} | {now['sm']}", flush=True)
    if not now['weak'] and not now['med'] and not now['sm']: print('FINE'); continue
    voices = [own] + ({'m': ['am_fenrir', 'am_puck'], 'f': ['af_bella', 'af_sarah']}[who] if one else [])
    leads = [('The next word is: ', 4), ('Now, say this word. ', 4), ('Repeat after me: ', 3), ('Please repeat. ', 2)] if not punct else [('Now, say this. ', 3), ('Listen to this sentence. ', 4), ('Repeat after me: ', 3), ('Please repeat. ', 2)]
    plan = [(l, None, sp) for sp in (0.95, 0.88, 0.82, 1.0) for l in leads] + [(l, t, 0.88) for l in leads[:2] for t in (('Again, please.', 2), ('Is it clear?', 3))] + ([(None, None, sp) for sp in (0.95, 0.88, 0.82)] if len(text) > 40 else [])
    for voice in voices:
        c = []; enough = 0
        for lead, tail, sp in plan:
            for f in forms:
                x = say(f, voice, sp, lead, tail)
                if x is None or not 0.2 < len(x) / 24000 < 1.3 + 0.13 * len(text): continue
                opus(x, OUT / 't.opus'); b = (OUT / 't.opus').read_bytes(); y = pcm(b); j = look(y, text); j.update(b=b, x=y, how=f'{voice} {f[:40]} | {lead and lead[0].strip()} {sp} {tail and tail[0]}', secs=len(x) / 24000)
                j['s'] = -j['cost'] + 0.3 * j['mean']; c.append(j)
                if not j['weak']:                     # all its sounds are clear: is it also understood?
                    full(j, y, text); enough += not j['med'] and not j['sm']
            if enough >= 2: break
        c.sort(key=lambda j: -j['s'])
        for j in c[:6]:
            if 'T' not in j: full(j, j['x'], text)
        for j in c:
            if 'T' in j:
                v = j['T'] - (0 if voice == own else 0.25)
                if best is None or v > best['T']: j['T'] = v; best = j
        if best and best['T'] > -0.6: break
    (OUT / 't.opus').unlink(missing_ok=True); j = best
    if j is None: print('NONE'); continue
    k = j['T'] > now['T'] + 0.1
    print(f"{'NEW ' if k else 'KEEP'} T {j['T']:.2f} {j['secs']:.2f}s | {' '.join(j['weak'])} | {j['med']} | {j['sm']} | {j['how']}", flush=True)
    if k: (OUT / n).write_bytes(j['b'])
print('done', len(todo), round(time.time() - t0))
