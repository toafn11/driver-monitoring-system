"""Evaluate the preselected Distraction11 checkpoint once, without training or tuning."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from training.dmd_train import DMDNet, Images, evaluate, metrics

CHECKPOINT_SHA256='bab541c67d87b904fc15cb04e5042fe389e1d976a37d0f622b26ad4c264ec3fc'
METADATA_SHA256='4f2f3be60138f30b2bfc1815d7864bbaa560a0198dc26c646bf5ff3e4d1b2c4a'
CLASSES=['drinking', 'hair_and_makeup', 'phonecall_left', 'phonecall_right', 'radio', 'reach_backseat', 'reach_side', 'safe_drive', 'talking_to_passenger', 'texting_left', 'texting_right']
SPLITS={'train':[1,6,9,10,14,28,33,37],'val':[5,13,29],'test':[7,23,36]}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_rows(rows,split_subjects,expected_test_count=6321):
    if split_subjects!=SPLITS:raise ValueError('Frozen subject split changed')
    groups={s:[] for s in SPLITS}
    seen=set()
    for row in rows:
        s=row['split']
        if s not in groups or int(row['subject']) not in SPLITS[s]:raise ValueError('Subject split mismatch')
        if not 0<=int(row['action'])<len(CLASSES):raise ValueError('Invalid action label')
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
    lock=json.loads((bundle/'distraction_lock.json').read_text())
    if lock['checkpoint_sha256']!=CHECKPOINT_SHA256 or sha(bundle/'best.pt')!=CHECKPOINT_SHA256:
        raise ValueError('Wrong locked checkpoint')
    if lock['data_metadata_sha256']!=METADATA_SHA256 or sha(data/'metadata.json')!=METADATA_SHA256:
        raise ValueError('Wrong frozen dataset revision')
    meta=json.loads((data/'metadata.json').read_text())
    if not (data/'READY').is_file():raise ValueError('Incomplete dataset')
    if meta['kind']!='distraction' or meta['classes']!={'action':CLASSES}:raise ValueError('Layout or class order changed')
    if sha(data/'samples.csv')!=meta['samples_sha256']:raise ValueError('Manifest changed')
    with (data/'samples.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    test_rows=validate_rows(rows,meta['split_subjects'])
    checkpoint=torch.load(bundle/'best.pt',map_location='cpu',weights_only=True)
    c=checkpoint['config']
    if checkpoint['epoch']!=8 or c['seed']!=43 or c['architecture']!='resnet18_multihead':raise ValueError('Selection changed')
    if c['input_view']!='rgb' or c['classes']!={'action':CLASSES} or c['data_metadata_sha256']!=METADATA_SHA256:
        raise ValueError('Checkpoint configuration mismatch')
    if c['mean']!=[.485,.456,.406] or c['std']!=[.229,.224,.225]:raise ValueError('Normalization changed')
    if c.get('smoke_model'):raise ValueError('Smoke model rejected')
    # pretrained=False: every weight comes from the locked checkpoint, no download.
    model=DMDNet(c['classes'],pretrained=False,architecture='resnet18',dropout=c['dropout'])
    model.load_state_dict(checkpoint['state_dict'],strict=True);model.to(device)
    loader=DataLoader(Images(data,test_rows,['action'],augment=False,input_view='rgb'),
        batch_size=64,num_workers=workers,pin_memory=device.startswith('cuda'))
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    report,y,prob=evaluate(model,loader,device,c['classes'])
    subjects=np.array([r['subject'] for r in test_rows]);pred=prob['action'].argmax(1)
    by_subject={s:metrics(y[subjects==s,0],pred[subjects==s],len(CLASSES)) for s in sorted(set(subjects))}
    result=dict(checkpoint_sha256=CHECKPOINT_SHA256,data_metadata_sha256=METADATA_SHA256,
        samples_sha256=meta['samples_sha256'],seed=43,epoch=8,decision_rule='argmax over 11 classes; no threshold tuning',
        test_samples=len(test_rows),test_subjects=[7,23,36],classes=CLASSES,metrics=report['action'],by_subject=by_subject,
        test_evaluated=True,alert_policy_evaluated=False,
        limitation='Frame-level driver-action evaluation; does not measure alarm false positives/hour or detection delay.')
    out.mkdir(parents=True,exist_ok=False)
    (out/'test_report.json').write_text(json.dumps(result,indent=2))
    (out/'distraction_lock.json').write_text(json.dumps(lock,indent=2))
    np.savez_compressed(out/'test_predictions.npz',labels=y,subjects=subjects,
        images=np.array([r['image'] for r in test_rows]),action=prob['action'])
    with (out/'per_class.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['class','precision','recall','f1','support'])
        for i,label in enumerate(CLASSES):w.writerow([label]+[report['action'][k][i] for k in ['precision','recall','f1','support']])
    (out/'COMPLETE.json').write_text(json.dumps(dict(test_evaluated=True,report_sha256=sha(out/'test_report.json')),indent=2))
    return result
