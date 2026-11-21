"""Read-only verification of completed images and Kaggle archive."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
DATA=Path('E:/dmd_prepared/dmd_3_distraction11_v1')
if not (DATA/'READY').is_file() or not DATA.with_suffix('.zip').is_file():raise RuntimeError('Preparation/packaging not complete yet')
meta=json.loads((DATA/'metadata.json').read_text())
assert hashlib.sha256((DATA/'samples.csv').read_bytes()).hexdigest()==meta['samples_sha256']
with (DATA/'samples.csv').open(newline='') as f:rows=list(csv.DictReader(f))
assert len(meta['classes']['action'])==11
assert set(meta['excluded_actions'])=={'change_gear','standstill_or_waiting'}
counts={s:[0]*11 for s in ['train','val','test']};sets={s:set() for s in counts};seen=set()
for r in rows:
    path=(DATA/r['image']).resolve()
    assert path.is_relative_to(DATA.resolve())
    assert r['image'] not in seen;seen.add(r['image'])
    assert int(r['subject']) in meta['split_subjects'][r['split']]
    sets[r['split']].add(r['subject']);counts[r['split']][int(r['action'])]+=1
    with Image.open(path) as im:im.load();assert im.size==(224,224) and im.mode=='RGB'
for a,b in [('train','val'),('train','test'),('val','test')]:assert not sets[a]&sets[b]
for s in counts:
    assert counts[s]==meta['counts'][s]['action']
    if s in ('train','val'):assert all(counts[s])
with zipfile.ZipFile(DATA.with_suffix('.zip')) as z:
    assert z.testzip() is None
    names=set(z.namelist());assert all(re.fullmatch(r'[A-Za-z0-9_./-]+',n) for n in names)
    mname=next(n for n in names if n.endswith('/metadata.json'));prefix=mname.rsplit('/',1)[0]
    packed_meta=z.read(mname);pm=json.loads(packed_meta)
    raw=z.read(prefix+'/samples.csv');assert hashlib.sha256(raw).hexdigest()==pm['samples_sha256']
    packed_rows=list(csv.DictReader(io.StringIO(raw.decode())))
    assert len(packed_rows)==len(rows)
    for a,b in zip(rows,packed_rows):
        assert a==b
        assert prefix+'/'+b['image'] in names
    digest=hashlib.sha256(packed_meta).hexdigest()
result=dict(ready=True,samples=len(rows),by_split={s:sum(v) for s,v in counts.items()},
    classes=meta['classes']['action'],counts=counts,excluded_actions=meta['excluded_actions'],
    archive_bytes=DATA.with_suffix('.zip').stat().st_size,metadata_sha256=digest,test_evaluated=False)
(ROOT/'reports/distraction11_ready.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
