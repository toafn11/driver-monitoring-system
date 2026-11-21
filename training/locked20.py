"""Validation threshold selection and fingerprint-locked test evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from models.temporal20 import load_checkpoint
from training.train20 import metrics, predict_batches


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def report(y, probs, subjects, threshold, classes):
    pred = (probs[:, 1] >= threshold).astype(int)
    result = metrics(y, pred, classes)
    result['false_positive_rate'] = 1 - result['per_class']['ALERT']['recall']
    result['by_subject'] = {str(s): metrics(y[subjects == s], pred[subjects == s], classes)
                            for s in sorted(set(subjects))}
    return result


def verify(checkpoint, lock):
    if digest(checkpoint) != lock['checkpoint_sha256']:
        raise ValueError('Checkpoint hash mismatch')
    model, saved = load_checkpoint(checkpoint, 'cpu')
    if saved['data_metadata_sha256'] != lock['data_metadata_sha256']:
        raise ValueError('Dataset fingerprint mismatch')
    if model.config['classes'] != ['ALERT', 'DROWSY']:
        raise ValueError('Unexpected class ordering')
    return model, saved


def run(data, checkpoint, output, mode='select', lock_path=None):
    data, output = Path(data), Path(output)
    if output.exists():
        raise ValueError('Output exists; preserve prior evaluation and use a new path')
    model, saved = load_checkpoint(checkpoint, 'cpu')
    if digest(data/'metadata.json') != saved['data_metadata_sha256']:
        raise ValueError('Wrong dataset')
    meta = json.loads((data/'metadata.json').read_text())
    if meta['preprocessing'] != saved['preprocessing'] or model.config['classes'] != ['ALERT', 'DROWSY']:
        raise ValueError('Preprocessing/class mismatch')
    split = 'val' if mode == 'select' else 'test'
    if mode == 'test':
        lock = json.loads(Path(lock_path).read_text())
        model, saved = verify(checkpoint, lock)
    with np.load(data/f'{split}.npz', allow_pickle=False) as a:
        x, y, subjects = a['X'], a['y'], a['subjects']
    probs = predict_batches(model, x, 'cpu', 256)
    output.mkdir(parents=True)
    if mode == 'select':
        grid = []
        for threshold in np.arange(5, 96) / 100:
            r = report(y, probs, subjects, threshold, meta['classes'])
            grid.append(dict(threshold=float(threshold), macro_f1=r['macro_f1'],
                drowsy_recall=r['per_class']['DROWSY']['recall'], false_positive_rate=r['false_positive_rate']))
        chosen = max(grid, key=lambda r: (r['macro_f1'], r['drowsy_recall'], -abs(r['threshold']-.5)))
        lock = dict(checkpoint_sha256=digest(checkpoint), data_metadata_sha256=digest(data/'metadata.json'),
            threshold=chosen['threshold'], comparison='P(DROWSY) >= threshold',
            selection='validation macro-F1 on grid 0.05..0.95 step0.01; ties: recall then closest to0.5',
            validation_npz_sha256=digest(data/'val.npz'), test_used=False,
            preprocessing=saved['preprocessing'])
        (output/'threshold_lock.json').write_text(json.dumps(lock, indent=2))
        (output/'threshold_sweep.json').write_text(json.dumps(grid, indent=2))
        (output/'validation_at_050.json').write_text(json.dumps(report(y, probs, subjects, .5, meta['classes']), indent=2))
    r = report(y, probs, subjects, lock['threshold'], meta['classes'])
    r.update(threshold=lock['threshold'], split=split, checkpoint_sha256=digest(checkpoint))
    (output/f'{split}_metrics.json').write_text(json.dumps(r, indent=2))
    np.savez_compressed(output/f'{split}_predictions.npz', probabilities=probs, y=y, subjects=subjects)
    (output/'complete.json').write_text(json.dumps(dict(split=split, threshold=lock['threshold'])))
    print(json.dumps({k:v for k,v in r.items() if k!='by_subject'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True); p.add_argument('--mode', choices=['select','test'], default='select')
    p.add_argument('--lock')
    a = p.parse_args(); run(a.data, a.checkpoint, a.output, a.mode, a.lock)
