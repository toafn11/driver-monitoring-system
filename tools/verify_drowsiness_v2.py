import csv
import hashlib
import json
from pathlib import Path
import re
import zipfile
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
DATA=Path('E:/dmd_prepared/dmd_2_drowsiness_face_v1')
if not (DATA/'READY').exists() or not DATA.with_suffix('.zip').exists():raise RuntimeError('Preparation not complete')
meta=json.loads((DATA/'metadata.json').read_text())
assert hashlib.sha256((DATA/'samples.csv').read_bytes()).hexdigest()==meta['samples_sha256']
with (DATA/'samples.csv').open(newline='') as f:rows=list(csv.DictReader(f))
counts={s:{h:[0]*len(c) for h,c in meta['classes'].items()} for s in ['train','val','test']}
totals={s:0 for s in counts};missing={s:{h:0 for h in meta['classes']} for s in counts};seen=set()
for r in rows:
    assert r['image'] not in seen;seen.add(r['image'])
    assert int(r['subject']) in meta['split_subjects'][r['split']]
    totals[r['split']]+=1
    for h,c in meta['classes'].items():
        i=int(r[h]);assert -1<=i<len(c)
        if i>=0:counts[r['split']][h][i]+=1
        else:missing[r['split']][h]+=1
    path=(DATA/r['image']).resolve();assert path.is_relative_to(DATA.resolve())
    with Image.open(path) as im:im.load();assert im.size==(224,224) and im.mode=='RGB'
assert counts==meta['counts']
for s in ['train','val']:
    for v in counts[s].values():assert all(v)
assert meta['crop']['samples']==len(rows)
with zipfile.ZipFile(DATA.with_suffix('.zip')) as z:
    assert z.testzip() is None
    assert all(re.fullmatch(r'[A-Za-z0-9_./-]+',n) for n in z.namelist())
    raw=z.read(next(n for n in z.namelist() if n.endswith('/metadata.json')))
    packed=json.loads(raw);manifest=z.read(next(n for n in z.namelist() if n.endswith('/samples.csv')))
    assert hashlib.sha256(manifest).hexdigest()==packed['samples_sha256']
result=dict(ready=True,samples=len(rows),by_split=totals,classes=meta['classes'],counts=counts,
    missing_labels=missing,crop=meta['crop'],metadata_sha256=hashlib.sha256(raw).hexdigest(),
    archive_bytes=DATA.with_suffix('.zip').stat().st_size,test_evaluated=False)
(ROOT/'reports/drowsiness_face_ready.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
