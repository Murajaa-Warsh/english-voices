"""How Kokoro says every word of a level (after say.json): the new words, the words said in two ways, the numbers."""
import re, json, collections, lzma, sys
from kokoro import KPipeline
LV = sys.argv[1]; SAY = json.load(open('say.json', encoding='utf8')); P = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M', model=False)
for w, ph in SAY['words'].items():
    for x in (w, w.capitalize()): P.g2p.lexicon.golds[x] = ph
def rows(l): return [x.split('\t') for x in lzma.decompress(open(f'lists/L{l}.xz', 'rb').read()).decode().split('\n') if x.strip()]
old = {w for l in range(int(LV)) for r in rows(l) for w in re.findall(r"[a-z']+", r[2].lower())}
H = set("read live lives close use used uses excuse minute tear tears wind lead object present presents record records second polish house houses invite separate perfect wound does row bow content desert project projects progress contract import export permit produce refuse suspect moped sow bass dove number tie attribute conduct conflict contest contrast insult protest rebel subject transport upset wear increase decrease increases research address estimate graduate moderate appropriate alternate advocate associate deliberate delegate duplicate elaborate intimate approximate coordinate update upgrade finance resume process access addict compact complex concert console conscript converse convert convict decrease defect detail discount escort essay exploit extract ferment fragment frequent impact implant incline intern invalid mobile outrage overlap overcount pervert present proceed proceeds purport recall recount refund relay remake reprint reject retail rewrite segment survey swap torment transfer transplant traverse undercut learned beloved blessed legged ragged wicked crooked dogged aged august mr mrs dr st us it on may march job nice said used supposed".split())
W = collections.defaultdict(lambda: collections.defaultdict(list)); D = []
for _, _, t in rows(LV):
    m = SAY['texts'].get(t, t); g, toks = P.g2p(m)
    if re.search(r'\d|%', t): D.append((t, g))
    for k in toks:
        if re.search('[A-Za-z]', k.text): W[k.text.lower()][re.sub('[ˈˌ]', '', k.phonemes or '?')].append((k.phonemes, t))
print('=====DIGITS')
for t, g in D: print('D', t, '=>', g)
print('=====TWO')
for w in sorted(W):
    if w in H or (len(W[w]) > 1 and w not in ('the', 'a', 'to', 'an', 'am', 'of', 'and')):
        for ph, l in W[w].items():
            if len(W[w]) > 1 or w in ('read', 'live', 'lives', 'close', 'use', 'lead', 'wind', 'tear', 'record', 'present', 'object', 'used', 'minute', 'second', 'increase', 'separate', 'content', 'produce', 'research', 'graduate', 'learned'):
                l = sorted({x for _, x in l}, key=len); print('H', w, ph, len(l), '|', ' || '.join(l[:60 if w in ('read', 'live', 'lives', 'close', 'use', 'lead', 'used', 'wind', 'tear', 'record', 'present', 'object') else 12])[:4500])
print('=====WORDS')
print('; '.join(f"{w} {'/'.join(sorted({p for v in W[w].values() for p, _ in v if p}))}" for w in sorted(W) if w not in old))
print('=====END')
