"""Records one level of the app's voices with Kokoro and makes its pack (see README.md). ask.json says what to record.

    python record.py plan                             the list of shards, for the workflow
    python record.py record --shard 0 --out out       records one shard: out/<name>.opus
    python record.py pack --shards shards --site site puts the pack of the level in site/: L0/v1-01.zip..., voices.json, samples

lists/L<level>.xz: one line per recording, <name> <tab> f|m <tab> text (made by tools/voice_list.cjs --level N).
"""
import argparse, io, json, lzma, subprocess, sys, time, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ASK = json.loads((HERE / 'ask.json').read_text())
PART = 5_000_000                                      # about 5 MB for each part of a pack
SAY = json.loads((HERE / 'say.json').read_text(encoding='utf-8'))   # words and texts that Kokoro says wrongly: how to say them
AGAIN = set(json.loads((HERE / 'again.json').read_text())) if ASK.get('patch') else set()

def marked(text): return SAY['texts'].get(text, text)
def touched(r):                                       # the recordings that a patch makes again
    import re
    return r[0] in AGAIN or r[2] in SAY['texts'] or re.search(r'\b(' + '|'.join(SAY['words']) + r')\b', r[2], re.I)

def rows():
    t = lzma.decompress((HERE / 'lists' / f"L{ASK['level']}.xz").read_bytes()).decode('utf-8')
    r = [l.split('\t') for l in t.split('\n') if l.strip()]
    if ASK.get('patch'): r = [x for x in r if touched(x)]
    n = ASK.get('limit')                              # a trial takes texts from the whole list
    return r[::max(1, len(r) // n)][:n] if n else r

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
    i = int(words[n][1] * 100); best = None; run = 0
    for k in range(max(0, i - 60), min(len(quiet), i + 25)):
        if quiet[k]: run += 1
        else:
            if run >= 6: best = k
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

def odd(text, secs):                                  # too short or too long for its text: to be heard
    n = len(text); return secs < 0.12 + n * 0.03 or secs > 1.6 + n * 0.14

def record(k, out):
    """Each recording is heard again by a speech recogniser (Whisper): when what it hears is far from the text, the text is
    said again a little differently and the best try is kept; what stays doubtful goes to the report."""
    import numpy as np, re
    from concurrent.futures import ThreadPoolExecutor
    from difflib import SequenceMatcher
    from kokoro import KPipeline
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    out = Path(out); out.mkdir(parents=True, exist_ok=True); todo = shard_of(k); pipes = {}; t0 = time.time(); total = 0.0; report = []
    asr = WhisperModel('small.en' if ASK.get('patch') else 'base.en', device='cpu', compute_type='int8', cpu_threads=4)
    def pipe(v):
        if v[0] not in pipes:
            p = pipes[v[0]] = KPipeline(lang_code=v[0], repo_id='hexgrad/Kokoro-82M')
            for w, ph in SAY['words'].items():
                for x in (w, w.capitalize()): p.g2p.lexicon.golds[x] = ph
            for t in ("Rami's sister and Karim read with Yasmine, Yacine and Rania.", 'Amina catches ninety. I read a lot. Huda is drawing.', *map(marked, list(SAY['texts'])[:4])): print(t, '=>', p.g2p(t)[0], flush=True)
        return pipes[v[0]]
    def say(text, voice, speed, lead=None):
        parts = []; toks = []; off = 0.0
        for r in pipe(voice)((lead[0] if lead else '') + spoken(marked(text)), voice=voice, speed=speed):
            if r.audio is None: continue
            x = r.audio.detach().cpu().numpy()
            for t in r.tokens or []: toks.append((t.text, None if t.start_ts is None else t.start_ts + off))
            off += len(x) / 24000; parts.append(x)
        if not parts: return None
        x = np.concatenate(parts)
        if lead: x = cut(x, toks, lead[1])
        return None if x is None else tidy(x)
    plain = lambda t: re.sub(r"[^a-z0-9' ]+", ' ', t.lower().replace('’', "'")).split()
    def sounds(t, voice): return re.sub(r'[^a-zA-Z\u0250-\u02af\u03b8\u00e6\u00f0\u014b]', '', pipe(voice).g2p(t)[0] or '')
    def heard(text, wav, voice):                      # 1 = the same words, or words that sound the same (son / sun)
        seg, _ = asr.transcribe(np.pad(resample_poly(wav, 2, 3).astype('float32'), 4000), language='en', beam_size=1, without_timestamps=True, condition_on_previous_text=False)
        h = ' '.join(x.text.strip() for x in seg)
        a, b = plain(text), plain(h)
        if a == b: return 1.0, h
        if not b: return 0.0, h
        r = SequenceMatcher(None, sounds(marked(text), voice), sounds(h, voice), autojunk=False).ratio()
        if a and a[0] != b[0] and sounds(a[0], voice) != sounds(b[0], voice): r -= 0.1      # another first word: cut badly?
        return r, h
    with ThreadPoolExecutor(2) as ex:
        jobs = []; again = 0
        for i, (name, who, text) in enumerate(todo, 1):
            voice = ASK['female'] if who == 'f' else ASK['male']; sp = ASK['speed']; best = None
            l1, l2 = leads(text); tries = [(l1, sp), (l2, sp), (l1, sp * 0.9), (l2, sp * 1.05), (None, sp)]
            if name in AGAIN: tries = tries[:4] + [(l, sp * q) for q in (0.84, 0.95, 1.1) for l in (l1, l2, ('Listen. ', 1), ('Please repeat. ', 2))] + tries[4:]
            for n, (l, v) in enumerate(tries):
                wav = say(text, voice, v, l)
                if wav is None: continue
                secs = len(wav) / 24000; score, h = heard(text, wav, voice)
                if odd(text, secs): score -= 0.3
                if best is None or score > best[0] + (0.02 if l else 0.1): best = (score, wav, h, secs)
                if best[0] >= (0.93 if name in AGAIN else 0.86): break
                if n == 0: again += 1
            if best is None: report.append(f'NO SOUND\t{name}\t{text}'); continue
            score, wav, h, secs = best; total += secs
            if score < 0.8: report.append(f'{score:.2f}\t{secs:.1f} s\t{name}\t{text}\t=> {h}')
            jobs.append(ex.submit(opus, wav, out / name))
            if i % 100 == 0 or i == len(todo): print(f'{i}/{len(todo)}: {total / 60:.0f} min of speech in {(time.time() - t0) / 60:.0f} min, {again} said again, {len(report)} doubtful', flush=True)
        for j in jobs: j.result()
    (out / f'report-{k}.txt').write_text('\n'.join(sorted(report)), encoding='utf-8')

def pack(shards, site):
    lv, v = ASK['level'], ASK['version']; site = Path(site); need = rows()
    files = {p.name: p for p in Path(shards).rglob('*.opus')}; miss = [r for r in need if r[0] not in files]
    report = [l for p in Path(shards).rglob('report-*.txt') for l in p.read_text(encoding='utf-8').split('\n') if l]
    print(f'{len(need)} recordings asked, {len(miss)} missing, {len(report)} doubtful'); print('\n'.join(sorted(report)[:400]))
    if len(miss) > len(need) * 0.002: sys.exit('too many recordings are missing')
    if not ASK.get('limit'):                          # a trial (limit > 0) only makes samples
        d = site / f'L{lv}'; d.mkdir(parents=True, exist_ok=True)
        idx = site / 'voices.json'; j = json.loads(idx.read_text()) if idx.exists() else {'packs': {}}
        parts = list(j['packs'][str(lv)]['parts']) if ASK.get('patch') else []; first = len(parts); buf = None; z = None
        for old in d.glob('*.zip'):
            if f'L{lv}/{old.name}' not in [p for p, _ in parts]: old.unlink()
        def close():
            z.close(); name = f'L{lv}/v{v}-{len(parts) - first + 1:02d}.zip'; (site / name).write_bytes(buf.getvalue()); parts.append([name, len(buf.getvalue())])
        for name, _, _ in need:                           # in the order of the list
            if name not in files: continue
            if z is None or buf.tell() > PART:
                if z is not None: close()
                buf = io.BytesIO(); z = zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED)
            z.write(files[name], name)
        close()
        names = {n for p, _ in parts for n in zipfile.ZipFile(site / p).namelist()}
        j['packs'][str(lv)] = {'v': v, 'n': len(names), 'bytes': sum(b for _, b in parts), 'parts': parts}
        print(f"level {lv}: {len(parts)} parts, {sum(b for _, b in parts) / 1048576:.0f} MB")
        idx.write_text(json.dumps(j, separators=(',', ':'))); (site / f'L{lv}' / 'report.txt').write_text('\n'.join(report), encoding='utf-8')
    s = site / 'samples'; s.mkdir(parents=True, exist_ok=True); html = []
    for old in s.glob(f'L{lv}-*'): old.unlink()
    pick = [r for w in 'fm' for r in ([x for x in need if x[1] == w and len(x[2]) < 9][:3] + [x for x in need if x[1] == w and 35 < len(x[2]) < 90][:4]) if r[0] in files]
    for i, (name, who, text) in enumerate(pick):
        f = f'L{lv}-{i + 1:02d}.ogg'; (s / f).write_bytes(files[name].read_bytes()); html.append(f'<p dir="ltr">{text}<br><audio controls preload="none" src="samples/{f}"></audio></p>')
    (site / 'index.html').write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>English voices</title><h1>English voices</h1>' + ''.join(html), encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['plan', 'record', 'pack'])
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--out', default='out'); ap.add_argument('--shards', default='shards'); ap.add_argument('--site', default='site')
    a = ap.parse_args()
    if a.what == 'plan': print('shards=' + json.dumps(list(range(min(ASK['shards'], max(1, len(rows())))))))
    elif a.what == 'record': record(a.shard, a.out)
    else: pack(a.shards, a.site)
