"""Fair backbone comparison on the frozen Distraction11 split: same data, split, seeds and recipe."""
import csv
import gc
import io
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from training.dmd_train import DMDNet, Images, evaluate, metrics, run

ARCHITECTURES=['resnet18','mobilenet_v2','yolov8n_cls']


def preflight(classes,architectures=ARCHITECTURES,pretrained=True):
    """Fail before hours of training: weights load, shapes match, checkpoints can be restored."""
    for a in architectures:
        model=DMDNet(classes,pretrained=pretrained,architecture=a).eval()
        with torch.inference_mode():out=model(torch.zeros(2,3,224,224))
        for h,c in classes.items():
            if out[h].shape!=(2,len(c)):raise ValueError(f'{a}: wrong output shape')
        DMDNet(classes,pretrained=False,architecture=a).load_state_dict(model.state_dict(),strict=True)
        print('Preflight OK:',a,flush=True)


def timed(model,x,warmup,rounds):
    cuda=x.device.type=='cuda';times=[]
    with torch.inference_mode():
        for i in range(warmup+rounds):
            if cuda:torch.cuda.synchronize()
            t=time.perf_counter();model(x)
            if cuda:torch.cuda.synchronize()
            if i>=warmup:times.append(1000*(time.perf_counter()-t))
    return times


def benchmark(classes,architectures=ARCHITECTURES,warmup=20,rounds=50,repeats=4,threads=(1,),use_cuda=None):
    """Model-only speed, batch 1. Weights do not affect it. Models are interleaved across repeats."""
    from torch.utils.flop_counter import FlopCounterMode
    use_cuda=torch.cuda.is_available() if use_cuda is None else use_cuda
    models={a:DMDNet(classes,pretrained=False,architecture=a).eval() for a in architectures};result={}
    for a,m in models.items():
        buffer=io.BytesIO();torch.save(m.state_dict(),buffer)
        with FlopCounterMode(display=False) as counter,torch.no_grad():m(torch.zeros(1,3,224,224))
        result[a]=dict(params=sum(p.numel() for p in m.parameters()),size_mb=len(buffer.getvalue())/1e6,
            gmacs=counter.get_total_flops()/2e9)
    old=torch.get_num_threads()
    settings=[('cpu',n) for n in threads]+([('cuda',old)] if use_cuda else [])
    try:
        for device,n in settings:
            torch.set_num_threads(n);x=torch.randn(1,3,224,224,device=device)
            times={a:[] for a in models}
            for m in models.values():m.to(device)
            for _ in range(repeats):
                for a,m in models.items():times[a]+=timed(m,x,warmup,rounds)
            key='gpu' if device=='cuda' else f'cpu{n}'
            for a,t in times.items():
                med=statistics.median(t)
                result[a][key]=dict(median_ms=med,p95_ms=float(np.percentile(t,95)),fps=1000/med)
            for m in models.values():m.to('cpu')
    finally:torch.set_num_threads(old)
    return result


def mean_std(values):
    return float(np.mean(values)),float(np.std(values,ddof=1)) if len(values)>1 else 0.0


def test_checkpoint(data,folder,rows,classes,device,workers):
    ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True);c=ck['config']
    model=DMDNet(classes,pretrained=False,architecture=c['architecture'].removesuffix('_multihead'),dropout=c['dropout'])
    model.load_state_dict(ck['state_dict'],strict=True);model.to(device)
    loader=DataLoader(Images(data,rows,['action']),batch_size=64,num_workers=workers,pin_memory=device.startswith('cuda'))
    report,y,prob=evaluate(model,loader,device,classes)
    subjects=np.array([r['subject'] for r in rows]);pred=prob['action'].argmax(1)
    np.savez_compressed(folder/'test_predictions.npz',labels=y,subjects=subjects,action=prob['action'])
    by={s:metrics(y[subjects==s,0],pred[subjects==s],len(classes['action']))['macro_f1'] for s in sorted(set(subjects))}
    return dict(report['action'],by_subject_macro_f1=by)


def compare(data,output,seeds=(42,43,44),architectures=ARCHITECTURES,epochs=20,batch_size=64,workers=2,
        device='cuda',pretrained=True,evaluate_test=True,speed=None):
    data,out=Path(data),Path(output);out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((data/'metadata.json').read_text());classes=meta['classes']
    preflight(classes,architectures,pretrained)
    speed=benchmark(classes,architectures,**(speed or {}));(out/'speed.json').write_text(json.dumps(speed,indent=2))
    runs=[]
    for a in architectures:
        for seed in seeds:
            folder=out/f'{a}_seed{seed}'
            factory=None if pretrained else (lambda c,a=a:DMDNet(c,pretrained=False,architecture=a))
            started=time.monotonic()
            run(data,folder,'distraction',epochs=epochs,batch_size=batch_size,workers=workers,seed=seed,
                device=device,architecture=a,freeze_bn=True,model_factory=factory)
            v=json.loads((folder/'validation.json').read_text());done=json.loads((folder/'complete.json').read_text())
            m=v['heads']['action']
            runs.append(dict(architecture=a,seed=seed,best_epoch=done['best_epoch'],seconds=time.monotonic()-started,
                checkpoint_sha256=done['checkpoint_sha256'],validation=m,
                validation_by_subject={s:r['action']['macro_f1'] for s,r in v['by_subject'].items()}))
            (out/'runs.json').write_text(json.dumps(runs,indent=2));gc.collect()
            if device.startswith('cuda'):torch.cuda.empty_cache()
    order=sorted(architectures,key=lambda a:-np.mean([r['validation']['macro_f1'] for r in runs if r['architecture']==a]))
    # Written before any test image is opened: validation alone ranks the architectures.
    (out/'validation_ranking.json').write_text(json.dumps(order))
    if evaluate_test:
        with (data/'samples.csv').open(encoding='utf-8') as f:rows=[r for r in csv.DictReader(f) if r['split']=='test']
        for r in runs:
            r['test']=test_checkpoint(data,out/f"{r['architecture']}_seed{r['seed']}",rows,classes,device,workers)
        (out/'runs.json').write_text(json.dumps(runs,indent=2))
    table=[]
    for a in architectures:
        row=dict(architecture=a,params_million=speed[a]['params']/1e6,size_mb=speed[a]['size_mb'],gmacs=speed[a]['gmacs'])
        for split in ('validation','test') if evaluate_test else ('validation',):
            for k in ('accuracy','macro_f1'):
                mean,sd=mean_std([100*r[split][k] for r in runs if r['architecture']==a])
                row[f'{split}_{k}_mean']=mean;row[f'{split}_{k}_sd']=sd
        for k,v in speed[a].items():
            if isinstance(v,dict):row.update({f'{k}_median_ms':v['median_ms'],f'{k}_p95_ms':v['p95_ms'],f'{k}_fps':v['fps']})
        table.append(row)
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    import platform
    environment=dict(torch=str(torch.__version__),python=platform.python_version(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        note='Speed covers the network only: no camera, face detection, preprocessing or alert logic.')
    (out/'comparison.json').write_text(json.dumps(dict(table=table,validation_ranking=order,seeds=list(seeds),
        epochs=epochs,pretrained=pretrained,environment=environment,test_evaluated=evaluate_test),indent=2))
    return table
