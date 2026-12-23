"""Compression of the three locked ResNet18 branches: static INT8 and structured channel pruning.

Locked checkpoints are only read. INT8 is calibrated on training images. Channel pruning removes
whole channels inside each residual block, so the network really becomes smaller and faster.
"""
import argparse
import copy
import csv
import hashlib
import io
import json
import random
import statistics
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from training.dmd_train import DMDNet, FaceEyeBackbone, Images, evaluate, run, stable_eye_labels

BRANCHES={
    'gaze':dict(folder='gaze_v3_locked_seed43',data='dmd_1_gaze_faceeyes_v1',
        sha='9c6e90e7a50ad7dd5bafe2c7021b75bf4c3cc1be5ec27087b86b1568a9505717'),
    'drowsiness':dict(folder='drowsiness_v3_locked_seed43',data='dmd_2_drowsiness_face_v1',sha=None),
    'distraction':dict(folder='distraction11_locked_seed43',data='dmd_3_distraction11_v1',
        sha='bab541c67d87b904fc15cb04e5042fe389e1d976a37d0f622b26ad4c264ec3fc')}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_model(config):
    """Same layers as training, without needing torchvision."""
    from driver_system.gaze_runtime import Encoder
    if config['input_view']=='face_eye':backbone,embedding=FaceEyeBackbone(Encoder()),1024
    else:backbone,embedding=Encoder(),512
    return DMDNet(config['classes'],backbone=backbone,embedding=embedding,dropout=config['dropout'])


def load_locked(bundle,kind):
    bundle=Path(bundle);expected=BRANCHES[kind]['sha'] or json.loads((bundle/'drowsiness_lock.json').read_text())['checkpoint_sha256']
    if sha(bundle/'best.pt')!=expected:raise ValueError('Locked checkpoint hash mismatch')
    ck=torch.load(bundle/'best.pt',map_location='cpu',weights_only=True)
    if ck['config']['kind']!=kind:raise ValueError('Wrong branch')
    model=new_model(ck['config']);model.load_state_dict(ck['state_dict'],strict=True)
    return model.eval(),ck['config']


def load_rows(data,config):
    data=Path(data)
    if sha(data/'samples.csv')!=config['samples_sha256']:raise ValueError('Dataset differs from the one used in training')
    with (data/'samples.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
    if config.get('eye_policy')=='stable_binary_v1':
        rows,classes=stable_eye_labels(rows,json.loads((data/'metadata.json').read_text())['classes'])
        if classes!=config['classes']:raise ValueError('Class order changed')
    return {s:[r for r in rows if r['split']==s] for s in ('train','val','test')}


def loader(data,rows,config,batch_size=64,workers=0):
    return DataLoader(Images(data,rows,list(config['classes']),input_view=config['input_view']),batch_size=batch_size,num_workers=workers)


def encoder_of(model):return model.backbone.encoder if hasattr(model.backbone,'encoder') else model.backbone


def set_encoder(model,encoder):
    if hasattr(model.backbone,'encoder'):model.backbone.encoder=encoder
    else:model.backbone=encoder


def calibration_rows(rows,head,count=256,seed=42):
    """Training images only, round-robin over classes so rare classes are represented."""
    rng=random.Random(seed);groups={}
    for r in rows:
        if int(r[head])>=0:groups.setdefault(int(r[head]),[]).append(r)
    for g in groups.values():rng.shuffle(g)
    out=[]
    while len(out)<count and any(groups.values()):
        for k in sorted(groups):
            if groups[k] and len(out)<count:out.append(groups[k].pop())
    return out


def quantize(model,calibration):
    """Static INT8 of the encoder. The tiny linear heads stay in float32."""
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import prepare_fx,convert_fx
    torch.backends.quantized.engine='onednn'
    q=copy.deepcopy(model).cpu().eval()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        prepared=prepare_fx(encoder_of(q),get_default_qconfig_mapping('onednn'),(torch.zeros(1,3,224,224),))
        set_encoder(q,prepared)
        with torch.inference_mode():
            for x,_ in calibration:q(x)
        set_encoder(q,convert_fx(prepared))
    return q.eval()


def narrow_block(block,keep):
    """Keep selected conv1 output channels; conv2 output and the skip connection are unchanged."""
    c1,b1,c2=block.conv1,block.bn1,block.conv2;n=len(keep)
    a=nn.Conv2d(c1.in_channels,n,c1.kernel_size,c1.stride,c1.padding,bias=False)
    b=nn.BatchNorm2d(n);c=nn.Conv2d(n,c2.out_channels,c2.kernel_size,c2.stride,c2.padding,bias=False)
    with torch.no_grad():
        a.weight.copy_(c1.weight[keep]);c.weight.copy_(c2.weight[:,keep])
        for k in('weight','bias','running_mean','running_var'):getattr(b,k).copy_(getattr(b1,k)[keep])
    block.conv1,block.bn1,block.conv2=a,b,c


def blocks(encoder):return [b for i in range(1,5) for b in getattr(encoder,f'layer{i}')]


def prune(model,ratio):
    """Drop the channels with the smallest L1 weight norm inside every residual block."""
    if not 0<ratio<1:raise ValueError('Ratio must be between 0 and 1')
    p=copy.deepcopy(model)
    for b in blocks(encoder_of(p)):
        score=b.conv1.weight.detach().abs().sum((1,2,3));n=max(8,int(round(len(score)*(1-ratio)/8))*8)
        narrow_block(b,score.topk(min(n,len(score))).indices.sort().values)
    return p.eval()


def recalibrate_batchnorm(model,batches,device='cpu'):
    """Pruning shifts activations, so measure BatchNorm statistics again on training images."""
    model=model.to(device).eval();layers=[m for m in model.modules() if isinstance(m,nn.BatchNorm2d)];old=[m.momentum for m in layers]
    for m in layers:m.reset_running_stats();m.momentum=None;m.train()
    with torch.no_grad():
        for x,_ in batches:model(x.to(device))
    for m,v in zip(layers,old):m.momentum=v;m.eval()
    return model


def finetune_pruned(kind,bundle,data,output,ratio,epochs=20,batch_size=64,workers=2,seed=43,device='cuda',calibration=1024):
    """Prune a locked model, then retrain it with the original recipe. Validation only; test stays closed."""
    model,config=load_locked(bundle,kind);rows=load_rows(data,config)['train']
    pruned=prune(model,ratio);picked=calibration_rows(rows,list(config['classes'])[0],calibration,seed)
    recalibrate_batchnorm(pruned,loader(data,picked,config,batch_size,workers),device)
    def factory(classes):
        if classes!=config['classes']:raise ValueError('Class order changed')
        return pruned
    return run(data,output,kind,epochs=epochs,batch_size=batch_size,workers=workers,seed=seed,device=device,
        model_factory=factory,architecture=f'resnet18_prune{round(100*ratio)}',freeze_bn=True,
        input_view=config['input_view'],eye_policy=config.get('eye_policy','original'))


def load_pruned(path):
    """Rebuild a fine-tuned pruned network from the channel counts stored in its checkpoint."""
    ck=torch.load(path,map_location='cpu',weights_only=True);model=new_model(ck['config']);state=ck['state_dict']
    prefix='backbone.encoder.' if hasattr(model.backbone,'encoder') else 'backbone.'
    for i in range(1,5):
        for j,b in enumerate(getattr(encoder_of(model),f'layer{i}')):
            narrow_block(b,torch.arange(state[f'{prefix}layer{i}.{j}.conv1.weight'].shape[0]))
    model.load_state_dict(state,strict=True);return model.eval(),ck['config']


def size_mb(model):
    f=io.BytesIO();torch.save(model.state_dict(),f);return len(f.getvalue())/1e6


def summary(report):
    heads={h:dict(accuracy=m['accuracy'],macro_f1=m['macro_f1'],recall=m['recall'],confusion=m['confusion']) for h,m in report.items()}
    return dict(mean_macro_f1=float(np.mean([m['macro_f1'] for m in heads.values()])),heads=heads)


def speed(models,shape,threads=(1,4),warmup=5,rounds=20,repeats=4):
    """Batch-1 CPU latency, interleaving variants so background load affects all of them."""
    x=torch.randn(1,*shape);old=torch.get_num_threads();result={k:{} for k in models}
    try:
        for n in threads:
            torch.set_num_threads(n);times={k:[] for k in models}
            with torch.inference_mode():
                for _ in range(repeats):
                    for k,m in models.items():
                        for i in range(warmup+rounds):
                            t=time.perf_counter();m(x);t=1000*(time.perf_counter()-t)
                            if i>=warmup:times[k].append(t)
            for k,t in times.items():
                med=statistics.median(t);result[k][f'cpu{n}']=dict(median_ms=med,p95_ms=float(np.percentile(t,95)),fps=1000/med)
    finally:torch.set_num_threads(old)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('kind',choices=BRANCHES)
    p.add_argument('--variant',choices=['float32','int8','prune30','prune50'],required=True)
    p.add_argument('--pruned',help='Fine-tuned pruned best.pt; use with --variant float32 or int8')
    p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--data-root',default='E:/dmd_prepared')
    p.add_argument('--threads',type=int,default=4);p.add_argument('--limit',type=int);p.add_argument('--output',required=True)
    a=p.parse_args();torch.set_num_threads(a.threads);b=BRANCHES[a.kind];data=Path(a.data_root)/b['data']
    model,config=load_locked(Path('exports')/b['folder'],a.kind)
    if a.pruned:
        if a.variant not in('float32','int8'):p.error('--pruned needs --variant float32 or int8')
        model,new=load_pruned(a.pruned)
        if any(new[k]!=config[k] for k in('kind','classes','samples_sha256','input_view')):raise ValueError('Pruned checkpoint does not match this branch')
    groups=load_rows(data,config);rows=groups[a.split][:a.limit]
    if a.variant=='int8':
        head=list(config['classes'])[0];model=quantize(model,loader(data,calibration_rows(groups['train'],head),config,32))
    elif a.variant!='float32':model=prune(model,int(a.variant[5:])/100)
    started=time.monotonic();report,y,prob=evaluate(model,loader(data,rows,config),'cpu',config['classes'])
    out=dict(kind=a.kind,variant=a.variant,pruned_checkpoint_sha256=sha(a.pruned) if a.pruned else None,split=a.split,samples=len(rows),size_mb=size_mb(model),
        seconds=time.monotonic()-started,torch=str(torch.__version__),**summary(report))
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(out,indent=2))
    print(a.kind,a.variant,a.split,len(rows),'F1',{h:round(100*m['macro_f1'],2) for h,m in report.items()},round(out['size_mb'],2),'MB',round(out['seconds']),'s',flush=True)


if __name__=='__main__':main()
