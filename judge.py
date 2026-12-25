"""Listens to a recording in two ways: a recogniser of sounds (wav2vec2, no dictionary: how clearly is each sound of the text
heard at its place?) and a recogniser of words (Whisper medium). A recording is clean when every sound that matters is there,
nothing is heard before or after the text, and Whisper writes the same words (or words that sound the same)."""
import json, re, subprocess
from difflib import SequenceMatcher
import numpy as np, torch
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2ForCTC
from faster_whisper import WhisperModel

G = {'i': 'iː i', 'ɪ': 'ɪ ᵻ', 'eɪ': 'eɪ e eː', 'ɛ': 'ɛ', 'æ': 'æ', 'ɑ': 'ɑː ɑ a aː ɔ ɒ ɔː', 'oʊ': 'oʊ o oː əʊ', 'ʊ': 'ʊ', 'u': 'uː u', 'ə': 'ʌ ɐ ə', 'ɚ': 'ɜː ɚ', 'aɪ': 'aɪ', 'aʊ': 'aʊ', 'ɔɪ': 'ɔɪ',
     'oɹ': 'oːɹ ɔːɹ', 'ɑɹ': 'ɑːɹ', 'ɛɹ': 'ɛɹ', 'ɪɹ': 'ɪɹ', 'ʊɹ': 'ʊɹ', 'əl': 'əl', 'ɹ': 'ɹ r', 'g': 'ɡ g', 'iə': 'iə', 'aɪɚ': 'aɪɚ', 'n̩': 'n̩'}      # groups of sounds
for c in 'p b t d k f v θ ð s z ʃ ʒ tʃ dʒ m n ŋ l w j h ɾ ʔ'.split(): G[c] = c
VOWELS = set('i ɪ eɪ ɛ æ ɑ oʊ ʊ u ə ɚ aɪ aʊ ɔɪ oɹ ɑɹ ɛɹ ɪɹ ʊɹ əl iə aɪɚ'.split())
SOFT = {'ɾ': 't d', 't': 'ɾ ʔ d', 'd': 'ɾ t', 'ɪ': 'ə i eɪ', 'ə': 'ɪ ɑ ɛ æ ʊ', 'æ': 'ɛ ɑ ə eɪ', 'ɛ': 'æ ɪ eɪ ə', 'ɑ': 'ə æ oʊ aʊ oɹ ɑɹ', 'oʊ': 'ɑ ə aʊ oɹ əl', 'ʊ': 'ə u ɑ oʊ ʊɹ', 'u': 'ʊ oʊ', 'ɚ': 'ə ɹ oɹ', 'i': 'ɪ iə', 'z': 's', 's': 'z', 'v': 'f', 'f': 'v', 'ð': 'd θ', 'θ': 'ð f',
        'ŋ': 'n', 'n': 'ŋ n̩ m', 'aʊ': 'æ ɑ', 'aɪ': 'ɑ aɪɚ', 'ɔɪ': 'oʊ', 'eɪ': 'ɛ ɪ', 'oɹ': 'oʊ ʊɹ ɹ ɚ ɑɹ', 'ɑɹ': 'ɑ ɹ', 'ɛɹ': 'ɛ eɪ ɹ', 'ɪɹ': 'i ɪ ɹ ɚ', 'ʊɹ': 'oɹ ʊ u ɹ ɚ', 'əl': 'l ə oʊ ʊ', 'l': 'əl oʊ', 'ɹ': 'ɚ oɹ ɑɹ ɛɹ ɪɹ ʊɹ', 'k': 'g', 'g': 'k', 'p': 'b', 'b': 'p', 'm': 'n', 'dʒ': 'tʃ ʒ d', 'tʃ': 'dʒ t ʃ', 'ʃ': 'tʃ s', 'ʒ': 'dʒ ʃ z', 'j': 'i', 'w': 'u'}
KO = [('ɑɹ', 'ɑɹ'), ('ɔɹ', 'oɹ'), ('ɛɹ', 'ɛɹ'), ('ɪɹ', 'ɪɹ'), ('ʊɹ', 'ʊɹ'), ('ɜɹ', 'ɚ'), ('əɹ', 'ɚ'), ('ᵊl', 'əl'), ('əl', 'əl'), ('A', 'eɪ'), ('I', 'aɪ'), ('O', 'oʊ'), ('W', 'aʊ'), ('Y', 'ɔɪ'), ('ʤ', 'dʒ'), ('ʧ', 'tʃ'), ('T', 'ɾ'),
      ('ᵊ', 'ə'), ('ʌ', 'ə'), ('ɐ', 'ə'), ('ᵻ', 'ɪ'), ('ɔ', 'ɑ'), ('ɡ', 'g'), ('ɾ', 'ɾ')] + [(c, c) for c in G if len(c) == 1]      # Kokoro's letters
LIGHT = set("our to do want and will your you his him her he with at am are is in it the a an of from for have has had i we them they that this these those there where what when who how was were be been can could would should must may me my us or not don't won't didn't doesn't isn't aren't wasn't weren't can't it's that's what's you're she i'd i'll as but so if than then too did does get got go some go just next last".split())
NAMES = {'karim', 'nabil', 'yacine', 'rania', 'huda', 'yasmine', 'amina', 'hamza', 'rami', 'bejaia', 'sara', 'laila', 'lina', 'nora', 'anna', 'salma', 'sami', 'ali', 'omar', 'mona', 'leo', 'nadia', 'maya', 'fennouk', 'tlemcen', 'oran', 'kabylie', 'chedda'}
SHORT = [("i am", "i'm"), ("is not", "isn't"), ("do not", "don't"), ("cannot", "can't"), ("can not", "can't")] + [(f'{w} is', f"{w}'s") for w in 'where there here it that she he what who how'.split()] + [(f'{w} are', f"{w}'re") for w in 'you we they'.split()]

def pcm(b): return np.frombuffer(subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', '-', '-f', 'f32le', '-ar', '16000', '-ac', '1', '-'], input=b, capture_output=True, check=True).stdout, dtype='float32')

class Judge:
    def __init__(self, g2p, marked):                  # g2p(text) -> (sounds, tokens) of Kokoro; marked(text): the text with its pronunciations
        self.g2p, self.marked = g2p, marked; M = 'facebook/wav2vec2-lv-60-espeak-cv-ft'
        v = json.load(open(hf_hub_download(M, 'vocab.json'))); self.net = Wav2Vec2ForCTC.from_pretrained(M).eval()
        self.cls = ['_'] + list(G); self.at = {c: i for i, c in enumerate(self.cls)}; self.ids = [[v['<pad>']]] + [[v[t] for t in x.split() if t in v] for x in G.values()]
        self.asr = WhisperModel('medium.en', device='cpu', compute_type='int8', cpu_threads=4)

    def logits(self, x):                              # frames x groups of sounds
        x = np.pad(x, 3200); x = (x - x.mean()) / (x.std() + 1e-7)
        with torch.no_grad(): p = self.net(torch.tensor(x)[None]).logits[0].softmax(-1)
        q = torch.stack([p[:, i].sum(-1) if i else torch.zeros(len(p)) for i in self.ids], -1) + 1e-6
        return (q / q.sum(-1, keepdim=True)).log().numpy()

    def words(self, text):                            # [word, its sounds]
        o = []
        for t in self.g2p(self.marked(text))[1]:
            ph = re.sub('[ˈˌː ,.!?;:—…"“”]', '', t.phonemes or ''); c = []
            while ph:
                for a, b in KO:
                    if ph.startswith(a): c.append(b); ph = ph[len(a):]; break
                else: ph = ph[1:]
            if not c: continue
            if o and re.fullmatch(r"'\w+", t.text): o[-1][0] += t.text; o[-1][1] += c
            else: o.append([t.text, c])
        return o

    def align(self, L, seq):                          # the best log-probability of each sound on the frames that it gets, and the frame
        hard = lambda c: L[:, self.at[c]]; T, n = len(L), len(seq); S = 2 * n + 1
        E = np.stack([np.max([hard(c)] + [hard(x) - 1.0 for x in SOFT.get(c, '').split()], 0) for c in seq], 1)
        e = np.empty((T, S), 'float32'); e[:, 0::2] = L[:, :1]; e[:, 1::2] = E; D = np.full(S, -1e9, 'float32'); D[:2] = e[0, :2]; B = np.zeros((T, S), 'int8')
        skip = np.zeros(S, bool); skip[3::2] = [seq[i] != seq[i - 1] for i in range(1, n)]
        for t in range(1, T):
            m = np.stack([D, np.concatenate([[-1e9], D[:-1]]), np.where(skip, np.concatenate([[-1e9, -1e9], D[:-2]]), -1e9)]); k = m.argmax(0); D = m[k, np.arange(S)] + e[t]; B[t] = k
        s = S - 1 if D[S - 1] > D[S - 2] else S - 2; best = np.full(n, -99.0); fr = np.zeros(n, int)
        for t in range(T - 1, -1, -1):
            if s % 2 and E[t, s // 2] > best[s // 2]: best[s // 2] = E[t, s // 2]; fr[s // 2] = t
            s -= int(B[t, s])
        return best, fr

    def look(self, x, text):                          # the sounds: weak = those that are missing or unclear and matter
        w = self.words(text); seq = [c for _, cs in w for c in cs]; L = self.logits(x); b, fr = self.align(L, seq); weak = []; cost = 0.0; p = 0; few = len(w) <= 2
        for wd, cs in w:
            m = len(cs); wl = wd.lower()
            for q, c in enumerate(cs, 1):
                v = b[p]; p += 1
                if v > -2.3: continue
                if few: s = v < -3
                elif wl in LIGHT: s = v < -5 and c not in ('t', 'd', 'h', 'ð', 'ə', 'ʊ', 'ɚ', 'u', 'j', 'ɪ', 'æ', 'ʊɹ', 'ɑɹ', 'n') and not wl in ('our', 'next', 'just', 'last')
                elif c in ('s', 'z') and q == m: s = v < -2.6
                elif c in ('t', 'd', 'ɾ'): s = v < -3.5 and (q == 1 or (q == m and m <= 3) or c == 'ɾ')
                elif c in VOWELS: s = v < -4.5 and c not in ('ə', 'ɪ', 'əl')
                else: s = v < -3 and wl != 'usually'
                if s: weak.append(f'{wd}:{q}/{m}:{c}:{v:.1f}'); cost += min(5, -v - 1.8) / 5
        a = L.argmax(-1); runs = [(t, self.cls[c]) for t, c in enumerate(a) if c and (t == 0 or a[t - 1] != c)]
        extra = [c for t, c in runs if t < fr[0] - 2 and c not in ('ʔ', 'h', seq[0], *SOFT.get(seq[0], '').split())] + [c for t, c in runs if t > fr[-1] + 3 and c not in ('ʔ', 'h', seq[-1], *SOFT.get(seq[-1], '').split())]
        return {'weak': weak + ['+' + c for c in extra], 'cost': cost + 0.5 * len(extra), 'mean': float(b.mean())}

    def snd(self, t):
        t = re.sub(r'[ˈˌː ,.!?;:—…"“”]', '', self.g2p(t)[0] or '')
        for a, b in (('ʌ', 'ə'), ('ɐ', 'ə'), ('ᵻ', 'ɪ'), ('ɔ', 'ɑ'), ('T', 't'), ('nts', 'ns'), ('ndz', 'nz'), ('ss', 's'), ('ᵊ', 'ə')): t = t.replace(a, b)
        return t

    def heard(self, x, text):                         # the words that Whisper writes otherwise
        seg, _ = self.asr.transcribe(np.pad(x, 4000).astype('float32'), language='en', beam_size=5 if len(text) < 25 else 2, without_timestamps=len(x) < 28 * 16000, condition_on_previous_text=False)
        h = ' '.join(s.text.strip() for s in seg)
        def plain(t):
            t = t.lower().replace('’', "'").replace('é', 'e'); t = re.sub(r'\$(\d+)', r'\1 dollars', t); t = re.sub(r'\b([ap])\.? ?m\b\.?', r' \1 m ', re.sub(r'(\d)([ap]\.?m)', r'\1 \2', t)); t = re.sub(r'(\d):(\d)', r'\1 \2', t)
            return [w.strip("'") for w in re.sub(r"[^a-z0-9' ]+", ' ', t).split() if w.strip("'")]
        a, b = plain(text), plain(h); o = []
        for op, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op == 'equal': continue
            u, v = ' '.join(a[i:j]), ' '.join(b[k:l])
            if (u, v) in SHORT or (v, u) in SHORT: continue
            p, q = self.snd(u) if u else '', self.snd(v) if v else ''
            if p == q or (p and q and any(w.split("'")[0].rstrip('s') in NAMES or w.split("'")[0] in NAMES for w in a[i:j]) and SequenceMatcher(None, p, q, autojunk=False).ratio() > 0.7 and 'iran' not in v): continue
            o.append(f'{u}>{v}')
        return o, h
