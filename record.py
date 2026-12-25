"""Records one level of the app's voices with Kokoro and makes its pack (see README.md). ask.json says what to record.

    python record.py plan                             the list of shards, for the workflow
    python record.py record --shard 0 --out out       records one shard: out/<name>.opus
    python record.py pack --shards shards --site site puts the pack of the level in site/: L0/v1-01.zip..., voices.json, samples

A second man's voice (ask.json: "alt": "m2", "what": "m"): its recordings go to L0/m2-v1-01.zip..., and voices.json gets
{"alts":{"0":{"m2":{...}}}}, a pack with the same woman's recordings (the same files) and this man's: the learner chooses.

fixed/L<level>/<name>.opus: takes chosen by hand after a closer check; they are always used in place of the others.

lists/L<level>.xz: one line per recording, <name> <tab> f|m <tab> text (made by tools/voice_list.cjs --level N).
"""
import argparse, io, json, lzma, subprocess, sys, time, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ASK = json.loads((HERE / 'ask.json').read_text())
PART = 5_000_000                                      # about 5 MB for each part of a pack
SAY = json.loads((HERE / 'say.json').read_text(encoding='utf-8'))   # words and texts that Kokoro says wrongly: how to say them
AGAIN = set(json.loads((HERE / 'again.json').read_text()))              # recordings to make again, with those of "what"

def marked(text): return SAY['texts'].get(text, text)

def rows(what=None):
    t = lzma.decompress((HERE / 'lists' / f"L{ASK['level']}.xz").read_bytes()).decode('utf-8')
    r = [l.split('\t') for l in t.split('\n') if l.strip()]
    w = what or ASK.get('what', 'all'); r = [x for x in r if w == 'all' or x[1] == w or x[0] in AGAIN]      # what: all, m, f, or again (only the names of again.json)
    if ASK.get('alt') and not what: r = [x for x in r if x[1] == 'm']     # a second man: only his recordings
    n = None if what else ASK.get('limit')                              # a trial takes texts from the whole list
    r = r[::max(1, len(r) // n)][:n] if n else r
    return sorted(r, key=lambda x: x[1])             # the woman's recordings, then the man's: a new voice changes only its parts

def shard_of(k):                                      # texts of every length in each shard
    r = sorted(rows(), key=lambda x: (len(x[2]), x[0])); return r[k::ASK['shards']]

def spoken(text):                                     # a word alone is said better as a sentence
    t = text.strip()
    return t if t[-1:] in '.!?"…' else t + '.'

# Kokoro often begins with a small "uh" (tennis: "a dennis"; in a trial, 74 words of 101 were heard rightly alone, 95 like
# this): each text is said after a short sentence, and the recording starts after it, at the silence before the text.
def leads(text):                                      # (what is said before, its number of words)
    word = text.strip()[-1:] not in '.!?"…'
    return [('The next word is: ', 4), ('Now, say this word. ', 4)] if word else [('Now, say this. ', 3), ('Listen to this sentence. ', 4)]

def cut(x, toks, n):                                  # the sound from the silence before the word number n+1 of the tokens
    import numpy as np, re
    words = [t for t in toks if re.search('[A-Za-z0-9]', t[0])]
    if len(words) <= n or words[n][1] is None: return None
    e = np.array([np.sqrt((x[i:i + 240] ** 2).mean()) for i in range(0, len(x) - 240, 240)]); quiet = e < 0.01 * e.max()
    i = int(words[n][1] * 100); best = None; run = most = 0       # the longest silence there (the p of "spicy" is a short one)
    for k in range(max(0, i - 60), min(len(quiet), i + 25)):
        if quiet[k]: run += 1
        else:
            if run >= 6 and run > most: best = k; most = run
            run = 0
    return None if best is None else x[(best - 5) * 240:]

def tidy(wav):                                        # cut the silence at both ends (60 ms stay), the same loudness for all
    import numpy as np
    w = np.asarray(wav, dtype='float32'); loud = np.abs(w) > 0.01 * max(1e-6, float(np.abs(w).max()))
    if not loud.any(): return None
    i, j = int(loud.argmax()), len(w) - int(loud[::-1].argmax()); pad = 1440
    w = w[max(0, i - pad):min(len(w), j + pad)]
    act = w[np.abs(w) > 0.02]; rms = float(np.sqrt((act ** 2).mean())) if len(act) else 0
    if rms > 0: w = w * min(0.1 / rms, 0.95 / float(np.abs(w).max()))
    return np.concatenate([w, np.zeros(1200, dtype='float32')])

def opus(wav, dst):
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'f32le', '-ar', '24000', '-ac', '1', '-i', '-', '-c:a', 'libopus',
                    '-b:a', ASK['bitrate'], '-application', 'voip', '-map_metadata', '-1', '-f', 'ogg', str(dst)], input=wav.tobytes(), check=True)

def edges(x, toks, n, m):                             # as cut, and it ends at the silence before the last m words
    import numpy as np, re
    words = [t for t in toks if re.search('[A-Za-z0-9]', t[0])]; e = np.array([np.sqrt((x[i:i + 240] ** 2).mean()) for i in range(0, len(x) - 240, 240)]); quiet = e < 0.008 * e.max()
    a = cut(x, toks, n)
    if a is None or words[-m][1] is None: return None
    i = int(words[-m][1] * 100); run = 0
    for k in range(min(len(quiet) - 1, i + 25), max(0, i - 70), -1):
        if quiet[k]: run += 1
        elif run >= 8:
            y = x[len(x) - len(a):(k + 9) * 240]; return y if len(y) > 2400 else None
        else: run = 0

def record(k, out):
    """Each recording is judged (judge.py). When a sound is missing or a word is not understood, the text is said again a little
    differently, until it is clean; the best try is kept, and what is still not clean goes to the report."""
    import numpy as np, re
    from kokoro import KPipeline
    from judge import Judge, pcm
    out = Path(out); out.mkdir(parents=True, exist_ok=True); todo = shard_of(k); t0 = time.time(); report = []; again = 0
    pipe = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M')
    for w, ph in SAY['words'].items():
        for x in (w, w.capitalize()): pipe.g2p.lexicon.golds[x] = ph
    judge = Judge(pipe.g2p, marked)
    def say(text, voice, speed, lead, tail):
        parts = []; toks = []; off = 0.0
        for r in pipe((lead[0] if lead else '') + text + (' ' + tail[0] if tail else ''), voice=voice, speed=speed):
            if r.audio is None: continue
            x = r.audio.detach().cpu().numpy()
            for t in r.tokens or []: toks.append((t.text, None if t.start_ts is None else t.start_ts + off))
            off += len(x) / 24000; parts.append(x)
        if not parts: return None
        x = np.concatenate(parts)
        if lead: x = edges(x, toks, lead[1], tail[1]) if tail else cut(x, toks, lead[1])
        return None if x is None else tidy(x)
    def score(j): return -j['cost'] + 0.3 * j['mean'] - len(j.get('diff', ()))
    for i, (name, who, text) in enumerate(todo, 1):
        voice = ASK['female'] if who == 'f' else ASK['male']; sp = ASK['speed']; m = marked(text); word = text.strip()[-1:] not in '.!?"…'; last = text.split()[-1]
        l1, l2 = leads(text); l3, l4 = ('Repeat after me: ', 3), ('Please repeat. ', 2); forms = [m + '.', m + '!'] if word else [m]
        if text in SAY.get('more', {}): forms = SAY['more'][text]
        elif word and re.search(r"[ptkf]e?s$|t's$", last) and m.endswith(last):        # the s after p, t, k is often lost at the end: said longer
            forms.append(m[:len(m) - len(last)] + f"[{last}](/{re.sub('[.!?]', '', pipe.g2p(last)[0])}s/).")
        plan = [(f, l, None, sp * q) for q in (1, 0.93, 0.86) for f in forms for l in (l1, l2, l3, l4)]
        plan += [(f, l, t, sp * 0.93) for f in forms for l in (l1, l3) for t in (('Again, please.', 2), ('Is it clear?', 3)) if len(text) < 60]; plan += [(f, None, None, sp * q) for f in forms for q in (1, 0.93, 0.86)]
        plan += [(f, l, None, sp * q) for q in (0.8, 1.06) for f in forms for l in (l1, l3)] if len(text) < 30 else []
        takes = []; done = None
        for n, (f, l, t, v) in enumerate(plan):
            if n == 1: again += 1
            if len(text) > 120 and n > 14: break
            wav = say(f, voice, v, l, t)
            if wav is None or not 0.15 < len(wav) / 24000 < 1.3 + 0.13 * len(text): continue
            opus(wav, out / 'try.opus'); b = (out / 'try.opus').read_bytes(); x = pcm(b); j = judge.look(x, text); j.update(b=b, x=x, how=f'{f[:30]}|{l and l[0].strip()}|{v:.2f}|{t and t[0]}', secs=len(wav) / 24000); takes.append(j)
            if not j['weak']:
                j['diff'], j['h'] = judge.heard(x, text)
                if not j['diff']: done = j; break
        if done is None and takes:
            for j in sorted(takes, key=lambda j: -score(j))[:5]:
                if 'diff' not in j: j['diff'], j['h'] = judge.heard(j['x'], text)
            done = max((j for j in takes if 'diff' in j), key=score)
            report.append(f"{score(done):.2f}\t{name}\t{text}\t{' '.join(done['weak'])}\t{' '.join(done['diff'])}\t{done['how']}"); print('NOT CLEAN\t' + report[-1], flush=True)
        if done is None: report.append(f'NO SOUND\t{name}\t{text}'); print(report[-1], flush=True); continue
        (out / name).write_bytes(done['b'])
        if i % 25 == 0 or i == len(todo): print(f'{i}/{len(todo)} in {(time.time() - t0) / 60:.0f} min, {again} said again, {len(report)} not clean', flush=True)
    (out / 'try.opus').unlink(missing_ok=True); (out / f'report-{k}.txt').write_text('\n'.join(sorted(report)), encoding='utf-8')

def fixed(): return {p.name: p for p in (HERE / 'fixed' / f"L{ASK['level']}{ASK.get('alt') or ''}").glob('*.opus')}

def pack(shards, site):
    lv, v = ASK['level'], ASK['version']; site = Path(site); (site / f'L{lv}').mkdir(parents=True, exist_ok=True); need = rows()
    new = {p.name: p.read_bytes() for p in Path(shards).rglob('*.opus')} | {n: p.read_bytes() for n, p in fixed().items()}
    report = [l for p in Path(shards).rglob('report-*.txt') for l in p.read_text(encoding='utf-8').split('\n') if l]; miss = [r for r in need if r[0] not in new]
    print(f'{len(need)} recordings asked, {len(miss)} missing, {len(report)} not clean'); print('\n'.join(sorted(report)[:400]))
    if len(miss) > len(need) * 0.002: sys.exit('too many recordings are missing')
    if ASK.get('limit'): return                       # a trial
    idx = site / 'voices.json'; j = json.loads(idx.read_text()) if idx.exists() else {'packs': {}}
    if ASK.get('alt'): return second(j, idx, site, new, report)
    old = j['packs'].get(str(lv), {'v': 0, 'parts': []}); now = {}
    if old['v'] >= v: sys.exit('ask.json: the version must be newer than the published one')
    for part, _ in old['parts']:
        z = zipfile.ZipFile(site / part); now.update((n, z.read(n)) for n in z.namelist())
    names = [r[0] for r in rows('all')]; change = [n for n in names if n in new and now.get(n) != new[n]]; few = old['parts'] and sum(len(new[n]) for n in change if n in now) < 0.2 * sum(b for _, b in old['parts'])
    parts = list(old['parts']) if few else []; first = len(parts); every = now | new; todo = change if few else [n for n in names if n in every]; who = {r[0]: r[1] for r in rows('all')}; buf = z = None; last = ''
    def close():
        z.close(); name = f'L{lv}/v{v}-{len(parts) - first + 1:02d}.zip'; (site / name).write_bytes(buf.getvalue()); parts.append([name, len(buf.getvalue())])
    for n in todo:
        if z is None or buf.tell() > PART or who[n] != last:
            if z is not None: close()
            buf = io.BytesIO(); z = zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED); last = who[n]
        z.writestr(zipfile.ZipInfo(n, (2026, 1, 1, 0, 0, 0)), every[n])
    if z is not None: close()
    for f in (site / f'L{lv}').glob('*.zip'):
        if f'L{lv}/{f.name}' not in [p for p, _ in parts] + [p for a in j.get('alts', {}).get(str(lv), {}).values() for p, _ in a['parts']]: f.unlink()
    j['packs'][str(lv)] = {'v': v, 'n': len(set(names) & set(every)), 'bytes': sum(b for _, b in parts), 'parts': parts}
    print(f"level {lv}, version {v}: {len(todo)} recordings written, {len(parts)} parts, {sum(b for _, b in parts) / 1048576:.0f} MB, {len(set(names) - set(every))} texts without a recording")
    idx.write_text(json.dumps(j, separators=(',', ':'))); (site / f'L{lv}' / 'report.txt').write_text('\n'.join(sorted(report)), encoding='utf-8')
    s = site / 'samples'; s.mkdir(parents=True, exist_ok=True); html = []
    for f in s.glob(f'L{lv}-*'): f.unlink()
    al = rows('all'); pick = [r for w in 'fm' for r in ([x for x in al if x[1] == w and len(x[2]) < 9][:3] + [x for x in al if x[1] == w and 35 < len(x[2]) < 90][:4]) if r[0] in every]
    for i, (name, _, text) in enumerate(pick):
        f = f'L{lv}-{i + 1:02d}.ogg'; (s / f).write_bytes(every[name]); html.append(f'<p dir="ltr">{text}<br><audio controls preload="none" src="samples/{f}"></audio></p>')
    (site / 'index.html').write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>English voices</title><h1>English voices</h1>' + ''.join(html), encoding='utf-8')

def second(j, idx, site, new, report):               # the pack of a second man's voice: the parts of the main pack that hold the woman, then his
    lv, v, alt = ASK['level'], ASK['version'], ASK['alt']; main = j['packs'][str(lv)]; old = j.setdefault('alts', {}).setdefault(str(lv), {}).get(alt, {'v': 0, 'parts': []}); have = {}; now = {}; parts = []
    if old['v'] >= v: sys.exit('ask.json: the version must be newer than the published one')
    for part, size in main['parts']:
        n = zipfile.ZipFile(site / part).namelist()
        if any(x.endswith('-f.opus') for x in n): parts.append([part, size]); have.update((x, 1) for x in n if x.endswith('-f.opus'))
    his = [x for x in old['parts'] if f'/{alt}-v' in x[0]]
    for part, _ in his:
        z = zipfile.ZipFile(site / part); now.update((n, z.read(n)) for n in z.namelist())
    men = [r[0] for r in rows('all') if r[1] == 'm']; change = [n for n in men if n in new and now.get(n) != new[n]]; few = his and sum(len(new[n]) for n in change if n in now) < 0.2 * sum(b for _, b in his)
    every = now | new; todo = change if few else [n for n in men if n in every]; parts += his if few else []; buf = z = None; k = 0
    def close():
        nonlocal k
        z.close(); k += 1; name = f'L{lv}/{alt}-v{v}-{k:02d}.zip'; (site / name).write_bytes(buf.getvalue()); parts.append([name, len(buf.getvalue())])
    for n in todo:
        if z is None or buf.tell() > PART:
            if z is not None: close()
            buf = io.BytesIO(); z = zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED)
        z.writestr(zipfile.ZipInfo(n, (2026, 1, 1, 0, 0, 0)), every[n])
    if z is not None: close()
    for f in (site / f'L{lv}').glob(f'{alt}-v*.zip'):
        if f'L{lv}/{f.name}' not in [p for p, _ in parts]: f.unlink()
    n = len(have) + len(set(men) & set(every)); j['alts'][str(lv)][alt] = {'v': v, 'n': n, 'bytes': sum(b for _, b in parts), 'parts': parts}
    print(f"level {lv}, {alt} version {v}: {len(todo)} recordings written, {n} in the pack, {len(parts)} parts, {sum(b for _, b in parts) / 1048576:.0f} MB, {len(set(men) - set(every))} texts without a recording")
    idx.write_text(json.dumps(j, separators=(',', ':'))); (site / f'L{lv}' / f'report-{alt}.txt').write_text('\n'.join(sorted(report)), encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['plan', 'record', 'pack'])
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--out', default='out'); ap.add_argument('--shards', default='shards'); ap.add_argument('--site', default='site')
    a = ap.parse_args()
    if a.what == 'plan': print('shards=' + json.dumps(list(range(min(ASK['shards'], max(1, len(rows())))))))
    elif a.what == 'record': record(a.shard, a.out)
    else: pack(a.shards, a.site)
