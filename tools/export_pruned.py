"""Export the fine-tuned 30% pruned branches as INT8 TorchScript and time every variant on CPU.

Run on an idle computer: the timings are part of the result.
"""
import argparse
import json
import platform
import warnings
from pathlib import Path
import torch
from training.compress import BRANCHES,calibration_rows,load_locked,load_pruned,load_rows,loader,quantize,sha,speed

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--gaze-root',default='E:/dmd_prepared');p.add_argument('--data-root',default='E:/dmd_prepared')
p.add_argument('--folder',default='exports/prune30_v1',help='Holds <kind>_prune30.pt; INT8 files are written here')
p.add_argument('--report',required=True);a=p.parse_args()
out=Path(a.folder);torch.set_num_threads(4);files={};models={}
if (out/'manifest.json').exists():raise FileExistsError('Already exported')
for kind in ('gaze','drowsiness'):
    b=BRANCHES[kind];source=out/f'{kind}_prune30.pt';path=out/f'{kind}_prune30_int8.ts'
    original,config=load_locked(Path('exports')/b['folder'],kind);pruned,new=load_pruned(source)
    if new['classes']!=config['classes'] or new['samples_sha256']!=config['samples_sha256']:raise ValueError('Wrong pruned checkpoint')
    data=Path(a.gaze_root if kind=='gaze' else a.data_root)/b['data']
    picked=calibration_rows(load_rows(data,config)['train'],list(config['classes'])[0])
    batches=list(loader(data,picked,config,32));x=batches[0][0][:4]
    q=quantize(pruned,batches);full=quantize(original,batches)
    with warnings.catch_warnings(),torch.inference_mode():
        warnings.simplefilter('ignore')
        torch.jit.trace(q,x[:1],strict=False).save(str(path));back=torch.jit.load(str(path));want,got=q(x),back(x)
    for h in want:torch.testing.assert_close(want[h],got[h])
    files[kind]=dict(file=path.name,sha256=sha(path),size_mb=path.stat().st_size/1e6,source_checkpoint_sha256=sha(source),
        classes=config['classes'],input_shape=[1,*x.shape[1:]],calibration_images=len(picked))
    models[kind]=({'float32':original,'int8':full,'prune30':pruned,'prune30_int8':q},tuple(x.shape[1:]))
(out/'manifest.json').write_text(json.dumps(dict(format='TorchScript, CPU onednn INT8 encoder, float32 heads',torch=str(torch.__version__),models=files),indent=2))
result={k:speed(m,s) for k,(m,s) in models.items()}
Path(a.report).write_text(json.dumps(dict(speed=result,processor=platform.processor(),torch=str(torch.__version__),note='Network only, batch 1.'),indent=2))
for k,v in result.items():
    for n,r in v.items():print(k,n,{c:(round(t['median_ms'],1),round(t['p95_ms'],1)) for c,t in r.items()})
print({k:round(f['size_mb'],2) for k,f in files.items()})
