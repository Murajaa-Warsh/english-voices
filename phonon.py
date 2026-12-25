import json, sys, time, traceback
from pathlib import Path
from huggingface_hub import snapshot_download
import ptts, soundfile as sf
O = Path('out/phonon'); O.mkdir(parents=True, exist_ok=True); T = json.load(open('texts.json'))
d = Path(snapshot_download('gradium/phonon-voices', allow_patterns=['*.md', '*.json', '*.txt']))
for f in d.rglob('*'):
    if f.is_file(): print('==', f.relative_to(d)); print(f.read_text(errors='replace')[:9000])
t = ptts.TTS('hf://gradium/phonon-31m-en', lang='en'); print([x for x in dir(t) if x[0] != '_'])
V = sys.argv[1].split(',')
for v in V:
    try:
        a = time.time(); s = 0
        for i, x in enumerate(T): t.save(str(O / f'{v}-{i}.wav'), x, voice=v); y, r = sf.read(O / f'{v}-{i}.wav'); s += len(y) / r
        print(v, 'seconds of speech', round(s, 1), 'made in', round(time.time() - a, 1), flush=True)
    except Exception: traceback.print_exc()
