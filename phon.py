import re,json,collections,lzma
from kokoro import KPipeline
P=KPipeline(lang_code='a',repo_id='hexgrad/Kokoro-82M',model=False)
rows=[l.split('\t') for l in lzma.decompress(open('lists/L0.xz','rb').read()).decode().split('\n') if l.strip()]
H=set("read live lives close use used uses excuse minute minutes tear tears wind lead object present presents record second polish house houses invite separate perfect wound does row bow content desert lives project projects progress contract import export permit produce refuse suspect moped sow bass dove number tie content attribute conduct conflict contest contrast insult protest rebel subject transport upset wear a.m. p.m. am us it on may march august mr mrs dr st no the a to".split())
F=collections.defaultdict(lambda:collections.defaultdict(list)); W=collections.defaultdict(collections.Counter)
for _,_,t in rows:
    g,toks=P.g2p(t)
    for k in toks:
        w=k.text
        if not re.search('[A-Za-z]',w): continue
        W[w][k.phonemes]+=1
        if w.lower() in H: F[w.lower()][k.phonemes].append(t)
print('=====HET')
for w in sorted(F):
    for ph,l in F[w].items(): print('H',w,ph,len(l),'|',' || '.join(sorted(l,key=len)[:4])[:260])
print('=====READ')
for ph,l in F['read'].items():
    for t in l: print('R',ph,t[:110])
for w in ('live','lives','close','use','minute','used','present','record','object','second','tear','house','houses','excuse','separate','perfect','project'):
    if len(F[w])>1:
        for ph,l in F[w].items():
            for t in l[:40]: print('V',w,ph,t[:110])
print('=====WORDS')
for w in sorted(W): print('W',w,' '.join(f'{p}:{n}' for p,n in W[w].most_common()))
print('=====END')
