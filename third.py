"""The recordings on which the two judges did not agree: a third one (Whisper large-v3), and for each doubt the sounds of the
right text against those of the wrong one. What stays doubtful is said again. python third.py <shard> <shards> <out>"""
import sys, re, json, zipfile, time
from pathlib import Path
import numpy as np
from kokoro import KPipeline
from faster_whisper import WhisperModel
from record import cut, edges, tidy, opus, marked, leads, SAY, ASK, rows
from judge import Judge, pcm, SOFT
K, N, OUT = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(exist_ok=True); W = {r[0]: r for r in rows('all')}
P = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M')
for w, ph in SAY['words'].items():
    for x in (w, w.capitalize()): P.g2p.lexicon.golds[x] = ph
J = Judge(P.g2p, marked); medium = J.asr; large = WhisperModel('large-v3', device='cpu', compute_type='int8', cpu_threads=4)
site = json.loads(Path('site/voices.json').read_text())['alts']['0']['m2']; Z = {}
for p, _ in site['parts']:
    z = zipfile.ZipFile('site/' + p); Z.update((n, z) for n in z.namelist())
def path(L, seq):                                     # the log-probability of these sounds (the best path)
    hard = lambda c: L[:, J.at[c]]; n = len(seq); S = 2 * n + 1; E = np.stack([np.max([hard(c)] + [hard(x) - 1.0 for x in SOFT.get(c, '').split()], 0) for c in seq], 1)
    e = np.empty((len(L), S)); e[:, 0::2] = L[:, :1]; e[:, 1::2] = E; D = np.full(S, -1e9); D[:2] = e[0, :2]; skip = np.zeros(S, bool); skip[3::2] = [seq[i] != seq[i - 1] for i in range(1, n)]
    for t in range(1, len(L)): D = np.max([D, np.concatenate([[-1e9], D[:-1]]), np.where(skip, np.concatenate([[-1e9, -1e9], D[:-2]]), -1e9)], 0) + e[t]
    return max(D[-1], D[-2])
def seq(t): return [c for _, cs in J.words(t) for c in cs]
def ear(m, x, text): J.asr = m; return J.heard(x, text)
def same(d): return [w for w in d if not re.search(r'karim.*>kareem|rania.*>ranya|^an>anne?$|twelve to ten>12|twenty cents>20|one forty>140|>1234566|>624917|one dollar>1|adam.s>atoms|putting>pudding', w)]
def test(x, text, wrong, full=True):
    j = J.look(x, text); L = J.logits(x); right = path(L, seq(text)); j['margin'] = min([right - path(L, seq(w)) for w in wrong] or [9.0])
    if full: j['med'], j['hm'] = ear(medium, x, text); j['lar'], j['hl'] = ear(large, x, text); j['med'], j['lar'] = same(j['med']), same(j['lar'])
    return j
def T(j): return -j['cost'] - len(j.get('med', ())) - 1.5 * len(j.get('lar', ())) + max(-1.5, min(1.5, j['margin'] / 2))
def fine(j): return not j['lar'] and j['margin'] > 0.5 and not [w for w in j['weak']]
def show(j): return f"T {T(j):.2f} margin {j['margin']:.1f} | {' '.join(j['weak'])} | {j['hm']} | {j['hl']}"
def say(text, voice, speed, lead, tail):
    parts = []; toks = []; off = 0.0
    for r in P((lead[0] if lead else '') + text + (' ' + tail[0] if tail else ''), voice=voice, speed=speed):
        if r.audio is None: continue
        x = r.audio.detach().cpu().numpy(); toks += [(t.text, None if t.start_ts is None else t.start_ts + off) for t in r.tokens or []]; off += len(x) / 24000; parts.append(x)
    x = np.concatenate(parts)
    if lead: x = edges(x, toks, lead[1], tail[1]) if tail else cut(x, toks, lead[1])
    return None if x is None else tidy(x)
for l in [l.rstrip('\n').split('\t') for l in open('left.tsv', encoding='utf8')][K::N]:
    n, text, weak, diff = l; who = W[n][1]; t0 = time.time(); wrong = []; doubt = {w.split(':')[0] for w in weak.split() if ':' in w}
    for u, v in re.findall(r"((?:[^\s>]+ ?)+)>((?:[^\s>]+(?: (?![^>]*>))?)+)", diff) if diff.count('>') == 1 else [x.split('>') for x in diff.split() if '>' in x]:
        u, v = u.strip(), v.strip(); y = re.sub(r'\b' + re.escape(u) + r'\b', v, text, count=1, flags=re.I)
        if u and v and y != text and not re.search(r'\d|kareem|ranya|anne|atoms|pudding', v): wrong.append(y); doubt.add(u.split()[0])
    for w in list(doubt):                             # a lost s: the same text without it
        if re.search(r'[a-z]s$', w.lower()) and w.lower() not in ('this',): wrong.append(re.sub(r'\b' + re.escape(w) + r'\b', w[:-1], text, count=1))
    now = test(pcm(Z[n].read(n)), text, wrong); print(f"\n### {text} ({who}) {n} [{weak} {diff}] wrong: {wrong}\nNOW  {show(now)}", flush=True)
    if fine(now): print('FINE', flush=True); continue
    special = json.load(open('special.json', encoding='utf8')).get(n)
    m = marked(text); forms = [m] if text.strip()[-1:] in '.!?"…' else [m + '.', m + '!']
    for w in doubt:                                   # the doubtful word said more strongly, or its last sound longer
        q = re.search(r'(?<![\w/\[])' + re.escape(w) + r"(?![\w'\]])", m, re.I)
        if not q: continue
        ph = re.sub('[.!?,]', '', P.g2p(q[0])[0]).strip(); s = ph.replace('ˌ', 'ˈ') if 'ˈ' in ph or 'ˌ' in ph else None
        for y in ([ph + ph[-1], s + s[-1] if s else None, s if s != ph else None]):
            if y: f = m[:q.start()] + f'[{q[0]}](/{y}/)' + m[q.end():]; forms.append(f if f.strip()[-1:] in '.!?"…' else f + '.')
    if special: forms = special
    l1, l2 = leads(text); voice = ASK['female'] if who == 'f' else ASK['male']; c = []; good = 0
    for sp in (0.95, 0.88, 0.8, 1.03, 0.74, 0.91, 0.84, 0.99):
        for f in forms:
            for lead, tail in ((l1, None), (('Repeat after me: ', 3), None), (l2, ('Is it clear?', 3)), (l2, None), (('Please repeat. ', 2), None), (None, None)):
                x = say(f, voice, sp, lead, tail)
                if x is None or not 0.15 < len(x) / 24000 < 1.4 + 0.14 * len(text): continue
                opus(x, OUT / 't.opus'); b = (OUT / 't.opus').read_bytes(); y = pcm(b); j = test(y, text, wrong, False); j.update(b=b, x=y, how=f'{f[:60]} | {sp} {lead and lead[0]} {tail and tail[0]}'); c.append(j)
                if not j['weak'] and j['margin'] > 0.5:
                    j.update(test(y, text, wrong)); good += fine(j) and not j['med']
            if good > 1: break
        if good > 1 or time.time() - t0 > 700: break
    for j in sorted(c, key=lambda j: -T(j))[:7]:
        if 'lar' not in j: j.update(test(j['x'], text, wrong))
    j = max((j for j in c if 'lar' in j), key=T); k = T(j) > T(now) + 0.1
    print(f"{'NEW ' if k else 'KEEP'} {'fine' if fine(j) else 'DOUBT'} {show(j)} | {j['how']}", flush=True)
    if k: (OUT / n).write_bytes(j['b'])
(OUT / 't.opus').unlink(missing_ok=True)
