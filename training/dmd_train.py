"""Shared masked multi-head trainer for three independent DMD image baselines."""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


def metrics(y,p,n):
    cm=np.zeros((n,n),dtype=np.int64);np.add.at(cm,(y,p),1)
    tp=np.diag(cm); support=cm.sum(1); predicted=cm.sum(0)
    precision=tp/np.maximum(predicted,1);recall=tp/np.maximum(support,1)
    f1=2*precision*recall/np.maximum(precision+recall,1e-12)
    return dict(accuracy=float(tp.sum()/max(cm.sum(),1)),macro_f1=float(f1.mean()),
        precision=precision.tolist(),recall=recall.tolist(),f1=f1.tolist(),support=support.tolist(),confusion=cm.tolist())


class Images(Dataset):
    def __init__(self,root,rows,heads,augment=False,input_view='rgb'):
        self.root,self.rows,self.heads,self.augment=Path(root),rows,heads,augment
        self.input_view=input_view
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i];path=(self.root/row['image']).resolve()
        if not path.is_relative_to(self.root.resolve()): raise ValueError('Unsafe image path')
        with Image.open(path) as im:
            im=im.convert('RGB')
            missing_eye=False
            if self.input_view in ('face_only','face_eye'):
                if im.size!=(448,224):raise ValueError('Expected paired 448x224 image')
                missing_eye=not np.asarray(im)[:,224:].any()
                if self.input_view=='face_only':im=im.crop((0,0,224,224))
            if self.augment:
                im=ImageEnhance.Brightness(im).enhance(random.uniform(.85,1.15))
                im=ImageEnhance.Contrast(im).enhance(random.uniform(.85,1.15))
            a=np.asarray(im,dtype=np.float32)/255
            if self.input_view=='face_eye' and missing_eye:a[:,224:]=0
        a=(a-np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)
        return torch.from_numpy(a.transpose(2,0,1).copy()), torch.tensor([int(row[h]) for h in self.heads])


class FaceEyeBackbone(nn.Module):
    """Shared visual encoder; zero missing-eye features instead of inventing detail."""
    def __init__(self,encoder):
        super().__init__();self.encoder=encoder
    def forward(self,x):
        if x.shape[-2:]!=(224,448):raise ValueError('Face-eye model requires 224x448')
        face,eye=x[:,:,:,:224],x[:,:,:,224:]
        black=x.new_tensor([-.485/.229,-.456/.224,-.406/.225])[None,:,None,None]
        present=((eye-black).abs().amax(dim=(1,2,3))>1e-5).to(x.dtype)[:,None]
        features=self.encoder(torch.cat([face,eye],dim=0))
        a,b=features.chunk(2,dim=0)
        return torch.cat([a,b*present],dim=1)


class YoloClsBackbone(nn.Module):
    """YOLOv8n-cls features. Its ImageNet weights expect RGB in 0..1, so undo mean/std first."""
    def __init__(self,pretrained=True):
        super().__init__()
        from ultralytics import YOLO
        layers=list(YOLO('yolov8n-cls.pt' if pretrained else 'yolov8n-cls.yaml').model.float().model.children())
        head=layers[-1]
        self.features=nn.Sequential(*layers[:-1],head.conv,nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None],persistent=False)
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None],persistent=False)
    def forward(self,x):return self.features(x*self.std+self.mean)


class DMDNet(nn.Module):
    def __init__(self,classes,pretrained=True,backbone=None,embedding=576,architecture='mobilenet_v3_small',dropout=.2):
        super().__init__()
        if backbone is None:
            if architecture=='mobilenet_v3_small':
                from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
                backbone=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
                backbone.classifier=nn.Identity();embedding=576
            elif architecture in ('resnet18','resnet18_face_eyes'):
                from torchvision.models import resnet18, ResNet18_Weights
                backbone=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
                backbone.fc=nn.Identity();embedding=512
                if architecture=='resnet18_face_eyes':backbone=FaceEyeBackbone(backbone);embedding=1024
            elif architecture=='mobilenet_v2':
                from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
                backbone=mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained else None)
                backbone.classifier=nn.Identity();embedding=1280
            elif architecture=='yolov8n_cls':backbone=YoloClsBackbone(pretrained);embedding=1280
            else: raise ValueError('Unsupported architecture')
        self.backbone=backbone
        self.heads=nn.ModuleDict({h:nn.Sequential(nn.Dropout(dropout),nn.Linear(embedding,len(c))) for h,c in classes.items()})
    def forward(self,x):
        z=self.backbone(x)
        return {h:layer(z) for h,layer in self.heads.items()}


@torch.inference_mode()
def evaluate(model,loader,device,classes):
    model.eval();labels=[];probabilities={h:[] for h in classes}
    for x,y in loader:
        pred=model(x.to(device));labels.append(y.numpy())
        for h in classes: probabilities[h].append(pred[h].softmax(1).cpu().numpy())
    y=np.concatenate(labels);probs={h:np.concatenate(v) for h,v in probabilities.items()}
    report={}
    for k,(h,c) in enumerate(classes.items()):
        valid=y[:,k]>=0
        report[h]=metrics(y[valid,k],probs[h][valid].argmax(1),len(c))
    return report,y,probs


def freeze_batchnorm(module):
    """Keep pretrained population statistics; affine parameters can still learn."""
    for layer in module.modules():
        if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.eval()


def stable_eye_labels(rows, classes):
    """Mask motion labels only for the eye loss; retain their yawn supervision."""
    if classes.get('eyes') != ['close','closing','open','opening']:
        raise ValueError('Stable-eye policy requires the original four-class order')
    mapped=[]
    for row in rows:
        row=dict(row)
        row['eyes']=str({-1:-1,0:0,1:-1,2:1,3:-1}[int(row['eyes'])])
        mapped.append(row)
    return mapped,{**classes,'eyes':['close','open']}


def run(data,output,expected_kind,epochs=20,batch_size=64,workers=2,seed=42,device='cuda',model_factory=None,
        architecture='mobilenet_v3_small',freeze_bn=False,backbone_lr=1e-4,head_lr=5e-4,
        dropout=.2,patience=5,input_view='rgb',eye_policy='original'):
    data,out=Path(data),Path(output)
    if device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('Enable Kaggle GPU first')
    if not (data/'READY').exists(): raise ValueError('Dataset preparation is incomplete')
    meta=json.loads((data/'metadata.json').read_text());classes=meta['classes'];heads=list(classes)
    if meta['kind']!=expected_kind or meta['format']!='dmd-rgb-v1': raise ValueError('Wrong prepared dataset')
    if meta.get('smoke_only'): raise ValueError('Smoke dataset is not for real training')
    if input_view not in ('rgb','face_only','face_eye'):raise ValueError('Unknown input view')
    paired=meta.get('layout')=='face224_eye224_horizontal_v1'
    if paired!=(input_view in ('face_only','face_eye')):raise ValueError('Dataset layout and input view mismatch')
    if model_factory is None and (architecture=='resnet18_face_eyes')!=(input_view=='face_eye'):
        raise ValueError('Architecture and input view mismatch')
    digest=hashlib.sha256((data/'samples.csv').read_bytes()).hexdigest()
    if digest!=meta['samples_sha256']: raise ValueError('Manifest integrity check failed')
    with (data/'samples.csv').open(encoding='utf-8') as f: rows=list(csv.DictReader(f))
    groups={s:[r for r in rows if r['split']==s] for s in ('train','val','test')}
    if sum(map(len,groups.values()))!=len(rows): raise ValueError('Unknown split')
    for row in rows:
        if int(row['subject']) not in meta['split_subjects'][row['split']]:
            raise ValueError('Subject does not match frozen split manifest')
        for h,c in classes.items():
            if not -1 <= int(row[h]) < len(c): raise ValueError(f'Invalid label index: {h}')
    for key in ('subject','session','image'):
        sets={s:{r[key] for r in group} for s,group in groups.items()}
        if sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test']: raise ValueError(f'Split leakage: {key}')
    if eye_policy not in ('original','stable_binary_v1'):raise ValueError('Unknown eye policy')
    if eye_policy=='stable_binary_v1':
        if expected_kind!='drowsiness':raise ValueError('Eye policy only supports drowsiness')
        rows,classes=stable_eye_labels(rows,classes)
        groups={s:[r for r in rows if r['split']==s] for s in ('train','val','test')}
    for s in ('train','val'):
        for h,c in classes.items():
            present={int(r[h]) for r in groups[s] if int(r[h])>=0}
            if present!=set(range(len(c))): raise ValueError(f'{s}/{h} missing classes; review dataset coverage before training')
    if any(len(c)<2 for c in classes.values()): raise ValueError('Every head needs at least two classes')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    out.mkdir(parents=True,exist_ok=False)
    # Only train and validation images are opened. Test remains untouched.
    primary='eyes' if expected_kind=='drowsiness' else heads[0]
    counts={}
    for r in groups['train']:
        key=(r['subject'],r[primary]);counts[key]=counts.get(key,0)+1
    subjects_by_class={label:{subj for subj,l in counts if l==label} for subj,label in counts}
    weights=[1/(counts[(r['subject'],r[primary])]*len(subjects_by_class[r[primary]])) for r in groups['train']]
    sampler=WeightedRandomSampler(weights,len(weights),generator=torch.Generator().manual_seed(seed))
    loaders={s:DataLoader(Images(data,groups[s],heads,s=='train',input_view=input_view),batch_size=batch_size,
        sampler=sampler if s=='train' else None,num_workers=workers,pin_memory=device.startswith('cuda')) for s in ('train','val')}
    model=(model_factory(classes) if model_factory else DMDNet(classes,architecture=architecture,dropout=dropout)).to(device)
    opt=torch.optim.AdamW([{'params':model.backbone.parameters(),'lr':backbone_lr},
                          {'params':model.heads.parameters(),'lr':head_lr}],weight_decay=1e-3)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=2,factor=.5)
    scaler=torch.amp.GradScaler('cuda',enabled=device.startswith('cuda'))
    config=dict(architecture=architecture+'_multihead',classes=classes,kind=expected_kind,
        data_metadata_sha256=hashlib.sha256((data/'metadata.json').read_bytes()).hexdigest(),
        samples_sha256=digest,seed=seed,epochs=epochs,batch_size=batch_size,size=meta['size'],
        mean=[.485,.456,.406],std=[.229,.224,.225],preprocessing=meta['preprocessing'],
        selection='mean validation macro F1 across heads',test_evaluated=False,eye_policy=eye_policy,
        torch_version=str(torch.__version__),smoke_model=model_factory is not None,
        freeze_bn=freeze_bn,backbone_lr=backbone_lr,head_lr=head_lr,dropout=dropout,patience=patience,input_view=input_view)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    (out/'split_subjects.json').write_text(json.dumps(meta['split_subjects'],indent=2))
    history=[];best=-1;stale=0
    for epoch in range(1,epochs+1):
        start=time.monotonic();model.train();frozen=epoch<=2
        for p in model.backbone.parameters():p.requires_grad_(not frozen)
        if frozen:model.backbone.eval()
        if freeze_bn:freeze_batchnorm(model.backbone)
        total=0
        for x,y in loaders['train']:
            x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda' if device.startswith('cuda') else 'cpu',enabled=device.startswith('cuda')):
                logits=model(x);losses=[]
                for k,h in enumerate(heads):
                    valid=y[:,k]>=0
                    if valid.any(): losses.append(nn.functional.cross_entropy(logits[h][valid],y[valid,k],label_smoothing=.05))
                if not losses:continue
                loss=torch.stack(losses).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update()
            total+=loss.item()*len(y)
        report,_,_=evaluate(model,loaders['val'],device,classes)
        score=float(np.mean([v['macro_f1'] for v in report.values()]))
        if not frozen:scheduler.step(score)
        history.append(dict(epoch=epoch,loss=total/len(groups['train']),validation=report,score=score,seconds=time.monotonic()-start))
        (out/'history.json').write_text(json.dumps(history,indent=2))
        print(f'{expected_kind} epoch {epoch}/{epochs}: val mean F1={score:.4f}; {time.monotonic()-start:.1f}s',flush=True)
        if score>best+1e-6:
            best=score;stale=0
            torch.save(dict(config=config,epoch=epoch,score=score,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}),out/'best.pt')
        elif not frozen:
            stale+=1
            if stale>=patience:break
    checkpoint=torch.load(out/'best.pt',map_location=device,weights_only=True);model.load_state_dict(checkpoint['state_dict'])
    report,y,probs=evaluate(model,loaders['val'],device,classes)
    by_subject={}
    subjects=np.array([r['subject'] for r in groups['val']])
    for subject in sorted(set(subjects)):
        by_subject[subject]={}
        for k,(h,c) in enumerate(classes.items()):
            valid=(subjects==subject)&(y[:,k]>=0)
            by_subject[subject][h]=metrics(y[valid,k],probs[h][valid].argmax(1),len(c))
    (out/'validation.json').write_text(json.dumps(dict(heads=report,by_subject=by_subject),indent=2))
    np.savez_compressed(out/'validation_predictions.npz',labels=y,subjects=subjects,
        images=np.array([r['image'] for r in groups['val']]),**probs)
    (out/'complete.json').write_text(json.dumps(dict(best_epoch=checkpoint['epoch'],score=checkpoint['score'],
        checkpoint_sha256=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest(),test_evaluated=False),indent=2))
    print('TRAIN COMPLETE:',out,flush=True)
    return report


def main(expected_kind=None):
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--part',required=expected_kind is None,default=expected_kind,choices=['gaze','drowsiness','distraction']);p.add_argument('--epochs',type=int,default=20)
    a=p.parse_args();run(a.data,a.output,a.part,epochs=a.epochs)


if __name__=='__main__':main()
