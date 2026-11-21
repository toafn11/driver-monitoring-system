"""Validation-only operating-point analysis; does not replace the deployed lock."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import torch
from training.locked20 import digest, verify, report
from training.train20 import predict_batches


def target_threshold(y, probability, target):
    y, probability = np.asarray(y), np.asarray(probability)
    if not math.isfinite(target) or not 0 < target <= 1:
        raise ValueError('Recall target must be in (0,1]')
    if y.ndim != 1 or probability.shape != y.shape or set(y.tolist()) != {0,1}:
        raise ValueError('Both binary classes and equal one-dimensional arrays required')
    if not np.isfinite(probability).all() or np.any((probability<0)|(probability>1)):
        raise ValueError('Invalid probabilities')
    positive = np.sort(probability[y==1])[::-1]
    # Largest threshold reaching the required TP count. >= includes all ties.
    required = math.ceil(target*len(positive)-1e-12)
    return float(positive[required-1])


def curve(y, probability):
    order=np.argsort(-probability,kind='stable')
    scores=probability[order]; truth=y[order]
    tp=np.cumsum(truth==1);fp=np.cumsum(truth==0)
    indices=np.r_[np.flatnonzero(np.diff(scores)!=0),len(scores)-1]
    positives=int((y==1).sum());negatives=int((y==0).sum())
    return [dict(threshold=float(scores[i]),recall=float(tp[i]/positives),
                 precision=float(tp[i]/(tp[i]+fp[i])),false_positive_rate=float(fp[i]/negatives),
                 true_positive=int(tp[i]),false_positive=int(fp[i])) for i in indices]


def analyze(data, checkpoint, lock_path, output, target=.9):
    data, output=Path(data),Path(output)
    if output.exists(): raise ValueError('Use a new output directory')
    original_hash=digest(lock_path)
    lock=json.loads(Path(lock_path).read_text())
    model,saved=verify(checkpoint,lock)
    if digest(data/'metadata.json')!=lock['data_metadata_sha256'] or digest(data/'val.npz')!=lock['validation_npz_sha256']:
        raise ValueError('Validation dataset changed')
    with np.load(data/'val.npz',allow_pickle=False) as a:
        x,y,subjects=a['X'],a['y'],a['subjects']
    torch.set_num_threads(1)
    probs=predict_batches(model,x,'cpu',256)
    selected=target_threshold(y,probs[:,1],target)
    points=curve(y,probs[:,1])
    comparisons=[]
    for threshold in sorted({.5,float(lock['threshold']),selected},reverse=True):
        comparisons.append(dict(threshold=threshold,**report(y,probs,subjects,threshold,saved['config']['classes'])))
    candidate=next(r for r in comparisons if r['threshold']==selected)
    constraints=[]
    for limit in (.1,.2,.3,.4):
        feasible=[r for r in points if r['false_positive_rate']<=limit]
        best=max(feasible,key=lambda r:(r['recall'],r['precision'])) if feasible else None
        constraints.append(dict(false_positive_rate_cap=limit,best=best,
            reaches_target=best is not None and best['recall']>=target))
    result=dict(split='validation',target_recall=target,selected_threshold=selected,
        criterion='Largest P(DROWSY)>=threshold reaching target pooled window recall; minimizes FPR at this recall constraint',
        comparisons=comparisons,false_positive_constraints=constraints,
        subject_macro_recall=float(np.mean([v['per_class']['DROWSY']['recall'] for v in candidate['by_subject'].values()])),
        worst_subject_recall=min(v['per_class']['DROWSY']['recall'] for v in candidate['by_subject'].values()),
        checkpoint_sha256=digest(checkpoint),original_lock_sha256=original_hash,
        validation_npz_sha256=digest(data/'val.npz'),prediction_batch_size=256,
        test_read=False,deployment_changed=False,
        caveat='Post-hoc validation exploration after prior test was reported. Not a new independent test result. Overlapping windows; pooled recall does not guarantee per-driver recall.')
    output.mkdir(parents=True)
    (output/'analysis.json').write_text(json.dumps(result,indent=2))
    with (output/'operating_curve.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)
    candidate_lock=dict(lock,threshold=selected,selection=result['criterion'],target_recall=target,
        status='EXPERIMENTAL_VALIDATION_ONLY',original_lock_sha256=original_hash,
        test_used_for_this_selection=False,independent_test_required=True,deployment_changed=False)
    (output/'candidate_threshold.json').write_text(json.dumps(candidate_lock,indent=2))
    assert digest(lock_path)==original_hash
    print(json.dumps({k:v for k,v in result.items() if k not in ('comparisons',)},indent=2))
    print(json.dumps({k:v for k,v in candidate.items() if k!='by_subject'},indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--checkpoint',default='models/selected20/best.pt')
    p.add_argument('--lock',default='models/selected20/threshold_lock.json');p.add_argument('--target',type=float,default=.9)
    a=p.parse_args();analyze(a.data,a.checkpoint,a.lock,a.output,a.target)
