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

def rows():
    t = lzma.decompress((HERE / 'lists' / f"L{ASK['level']}.xz").read_bytes()).decode('utf-8')
    r = [l.split('\t') for l in t.split('\n') if l.strip()]
    n = ASK.get('limit')                              # a trial takes texts from the whole list
    return r[::max(1, len(r) // n)][:n] if n else r

def shard_of(k):                                      # texts of every length in each shard
    r = sorted(rows(), key=lambda x: (len(x[2]), x[0])); return r[k::ASK['shards']]

def spoken(text):                                     # a word alone is said better as a sentence
    t = text.strip()
    return t if t[-1:] in '.!?"…' else t + '.'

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
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from kokoro import KPipeline
    out = Path(out); out.mkdir(parents=True, exist_ok=True); todo = shard_of(k); pipes = {}; t0 = time.time(); total = 0.0; report = []
    def say(text, voice, speed):
        if voice[0] not in pipes: pipes[voice[0]] = KPipeline(lang_code=voice[0], repo_id='hexgrad/Kokoro-82M')
        parts = [r.audio.detach().cpu().numpy() for r in pipes[voice[0]](spoken(text), voice=voice, speed=speed) if r.audio is not None]
        return tidy(np.concatenate(parts)) if parts else None
    with ThreadPoolExecutor(2) as ex:
        jobs = []
        for i, (name, who, text) in enumerate(todo, 1):
            voice = ASK['female'] if who == 'f' else ASK['male']; wav = None
            for speed in (ASK['speed'], ASK['speed'] * 0.9, ASK['speed'] * 1.05):      # an odd length: try again a little differently
                w = say(text, voice, speed)
                if w is not None: wav = w
                if w is not None and not odd(text, len(w) / 24000): break
            if wav is None: report.append(f'NO SOUND\t{name}\t{text}'); continue
            s = len(wav) / 24000; total += s
            if odd(text, s): report.append(f'{s:.2f} s\t{name}\t{text}')
            jobs.append(ex.submit(opus, wav, out / name))
            if i % 100 == 0 or i == len(todo): print(f'{i}/{len(todo)}: {total / 60:.0f} min of speech in {(time.time() - t0) / 60:.0f} min', flush=True)
        for j in jobs: j.result()
    (out / f'report-{k}.txt').write_text('\n'.join(report), encoding='utf-8')

def pack(shards, site):
    lv, v = ASK['level'], ASK['version']; site = Path(site); need = rows()
    files = {p.name: p for p in Path(shards).rglob('*.opus')}; miss = [r for r in need if r[0] not in files]
    report = [l for p in Path(shards).rglob('report-*.txt') for l in p.read_text(encoding='utf-8').split('\n') if l]
    print(f'{len(need)} recordings asked, {len(miss)} missing, {len(report)} of an odd length'); print('\n'.join(report[:60]))
    if len(miss) > len(need) * 0.002: sys.exit('too many recordings are missing')
    if not ASK.get('limit'):                          # a trial (limit > 0) only makes samples
        d = site / f'L{lv}'; d.mkdir(parents=True, exist_ok=True)
        for old in d.glob('*.zip'): old.unlink()
        parts = []; buf = None; z = None
        def close():
            z.close(); name = f'L{lv}/v{v}-{len(parts) + 1:02d}.zip'; (site / name).write_bytes(buf.getvalue()); parts.append([name, len(buf.getvalue())])
        for name, _, _ in need:                           # in the order of the list
            if name not in files: continue
            if z is None or buf.tell() > PART:
                if z is not None: close()
                buf = io.BytesIO(); z = zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED)
            z.write(files[name], name)
        close()
        idx = site / 'voices.json'; j = json.loads(idx.read_text()) if idx.exists() else {'packs': {}}
        j['packs'][str(lv)] = {'v': v, 'n': len(need) - len(miss), 'bytes': sum(b for _, b in parts), 'parts': parts}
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
