"""Export INT8 TorchScript files for the three locked branches and measure batch-1 CPU speed."""
import argparse
import json
import platform
import warnings
from pathlib import Path
import torch
from training.compress import BRANCHES,calibration_rows,load_locked,load_rows,loader,prune,quantize,sha,speed

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--gaze-root',default='E:/dmd_prepared');p.add_argument('--data-root',default='E:/dmd_prepared')
p.add_argument('--output',default='exports/int8_v1');p.add_argument('--report',required=True);a=p.parse_args()
out=Path(a.output);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);files={};models={}
for kind,b in BRANCHES.items():
    model,config=load_locked(Path('exports')/b['folder'],kind);data=Path(a.gaze_root if kind=='gaze' else a.data_root)/b['data']
    train=load_rows(data,config)['train'];picked=calibration_rows(train,list(config['classes'])[0])
    q=quantize(model,loader(data,picked,config,32));x=next(iter(loader(data,picked[:4],config)))[0]
    path=out/f'{kind}_int8.ts'
    with warnings.catch_warnings(),torch.inference_mode():
        warnings.simplefilter('ignore')
        torch.jit.trace(q,x[:1],strict=False).save(str(path));back=torch.jit.load(str(path));want,got=q(x),back(x)
    for h in want:torch.testing.assert_close(want[h],got[h])
    files[kind]=dict(file=path.name,sha256=sha(path),size_mb=path.stat().st_size/1e6,source_checkpoint_sha256=sha(Path('exports')/b['folder']/'best.pt'),
        classes=config['classes'],input_shape=[1,*x.shape[1:]],calibration_images=len(picked))
    models[kind]=({'float32':model,'int8':q,'prune30':prune(model,.3),'prune50':prune(model,.5)},tuple(x.shape[1:]))
(out/'manifest.json').write_text(json.dumps(dict(format='TorchScript, CPU onednn INT8 encoder, float32 heads',torch=str(torch.__version__),models=files),indent=2))
result={k:speed(m,s) for k,(m,s) in models.items()}
Path(a.report).write_text(json.dumps(dict(speed=result,processor=platform.processor(),torch=str(torch.__version__),
    note='Network only, batch 1. prune30/prune50 timings use the pruned shape; accuracy needs retraining.'),indent=2))
for k,v in result.items():
    for n,r in v.items():print(k,n,{c:(round(t['median_ms'],1),round(t['p95_ms'],1),round(t['fps'])) for c,t in r.items()})
print({k:round(f['size_mb'],2) for k,f in files.items()})
