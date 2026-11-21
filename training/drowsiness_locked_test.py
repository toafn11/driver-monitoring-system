"""Evaluate the preselected Drowsiness v3 checkpoint once, without training or tuning."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from training.dmd_train import DMDNet, Images, evaluate, metrics, stable_eye_labels

CHECKPOINT_SHA256='01eb9e1288444b74bc9957fa9d4a40d13402ffddd4e0bf11fd0887471ca0b83f'
METADATA_SHA256='a66595b847473dc50d854959ab49e7709f09a17c4e72af7cfab8e12739319186'
CLASSES={'eyes':['close','open'],'yawn':['no_yawn','yawning_with_hand','yawning_without_hand']}
SOURCE_CLASSES={**CLASSES,'eyes':['close','closing','open','opening']}
SPLITS={'train':[1,6,9,10,14,28,33,37],'val':[5,13,29],'test':[7,23,36]}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_rows(rows,split_subjects,expected_test_count=7629):
    if split_subjects!=SPLITS:raise ValueError('Frozen subject split changed')
    groups={s:[] for s in SPLITS}
    seen=set()
    for row in rows:
        s=row['split']
        if s not in groups or int(row['subject']) not in SPLITS[s]:raise ValueError('Subject split mismatch')
        for h,labels in SOURCE_CLASSES.items():
            if not -1<=int(row[h])<len(labels):raise ValueError('Invalid source label')
        if row['image'] in seen:raise ValueError('Duplicate sample')
        seen.add(row['image']);groups[s].append(row)
    for field in ('subject','session'):
        sets=[{r[field] for r in groups[s]} for s in SPLITS]
        if any(sets[i]&sets[j] for i in range(3) for j in range(i+1,3)):raise ValueError('Split leakage')
    if len(groups['test'])!=expected_test_count:raise ValueError('Test count mismatch')
    if {int(r['subject']) for r in groups['test']}!=set(SPLITS['test']):raise ValueError('Test subjects missing')
    return groups['test']


def run_locked_test(data,bundle,output,device='cuda',workers=2):
    data,bundle,out=Path(data),Path(bundle),Path(output)
    if out.exists():raise FileExistsError('Output already exists; do not overwrite test results')
    if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Enable GPU T4')
    lock=json.loads((bundle/'drowsiness_lock.json').read_text())
    if lock['checkpoint_sha256']!=CHECKPOINT_SHA256 or sha(bundle/'best.pt')!=CHECKPOINT_SHA256:
        raise ValueError('Wrong locked checkpoint')
    if lock['data_metadata_sha256']!=METADATA_SHA256 or sha(data/'metadata.json')!=METADATA_SHA256:
        raise ValueError('Wrong frozen dataset revision')
    meta=json.loads((data/'metadata.json').read_text())
    if not (data/'READY').is_file():raise ValueError('Incomplete dataset')
    if meta['kind']!='drowsiness' or meta['classes']!=SOURCE_CLASSES:raise ValueError('Layout or class order changed')
    if sha(data/'samples.csv')!=meta['samples_sha256']:raise ValueError('Manifest changed')
    with (data/'samples.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    test_rows=validate_rows(rows,meta['split_subjects'])
    test_rows,_=stable_eye_labels(test_rows,SOURCE_CLASSES)
    checkpoint=torch.load(bundle/'best.pt',map_location='cpu',weights_only=True)
    c=checkpoint['config']
    if checkpoint['epoch']!=6 or c['seed']!=43 or c['architecture']!='resnet18_multihead':raise ValueError('Selection changed')
    if c['input_view']!='rgb' or c['classes']!=CLASSES or c.get('eye_policy')!='stable_binary_v1' or c['data_metadata_sha256']!=METADATA_SHA256:
        raise ValueError('Checkpoint configuration mismatch')
    if c['mean']!=[.485,.456,.406] or c['std']!=[.229,.224,.225]:raise ValueError('Normalization changed')
    if c['samples_sha256']!=meta['samples_sha256'] or lock['samples_sha256']!=meta['samples_sha256']:raise ValueError('Checkpoint manifest mismatch')
    if c.get('smoke_model'):raise ValueError('Smoke model rejected')
    # pretrained=False: every weight comes from the locked checkpoint, no download.
    model=DMDNet(c['classes'],pretrained=False,architecture='resnet18',dropout=c['dropout'])
    model.load_state_dict(checkpoint['state_dict'],strict=True);model.to(device)
    loader=DataLoader(Images(data,test_rows,list(CLASSES),augment=False,input_view='rgb'),
        batch_size=64,num_workers=workers,pin_memory=device.startswith('cuda'))
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    report,y,prob=evaluate(model,loader,device,c['classes'])
    subjects=np.array([r['subject'] for r in test_rows])
    by_subject={}
    for subject in sorted(set(subjects)):
        by_subject[subject]={}
        for j,(head,labels) in enumerate(CLASSES.items()):
            mask=(subjects==subject)&(y[:,j]>=0)
            by_subject[subject][head]=metrics(y[mask,j],prob[head][mask].argmax(1),len(labels))
    result=dict(checkpoint_sha256=CHECKPOINT_SHA256,data_metadata_sha256=METADATA_SHA256,
        samples_sha256=meta['samples_sha256'],seed=43,epoch=6,decision_rule='argmax per head; stable eyes only; no threshold tuning',
        test_samples=len(test_rows),test_subjects=[7,23,36],classes=CLASSES,heads=report,by_subject=by_subject,
        test_evaluated=True,alert_policy_evaluated=False,physiological_drowsiness_evaluated=False,
        limitation='Stable eye-state and yawn frame evaluation; transition eye labels masked. Not physiological drowsiness or temporal alarm evaluation.')
    out.mkdir(parents=True,exist_ok=False)
    (out/'test_report.json').write_text(json.dumps(result,indent=2))
    (out/'drowsiness_lock.json').write_text(json.dumps(lock,indent=2))
    np.savez_compressed(out/'test_predictions.npz',labels=y,subjects=subjects,
        images=np.array([r['image'] for r in test_rows]),**prob)
    with (out/'per_class.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['head','class','precision','recall','f1','support'])
        for h,labels in CLASSES.items():
            for i,label in enumerate(labels):w.writerow([h,label]+[report[h][k][i] for k in ['precision','recall','f1','support']])
    (out/'COMPLETE.json').write_text(json.dumps(dict(test_evaluated=True,report_sha256=sha(out/'test_report.json')),indent=2))
    return result
