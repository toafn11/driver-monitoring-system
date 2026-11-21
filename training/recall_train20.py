"""Train GRU12 with subject-aware sampling; compare validation FPR at recall90. No test loading."""
import hashlib
import json
import random
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from models.temporal20 import Temporal20, save_checkpoint, load_checkpoint
from training.train20 import fit_normalizer, metrics, predict_batches


def sampling_weights(labels, subjects, mode):
    labels, subjects = np.asarray(labels), np.asarray(subjects)
    if mode == 'class':
        return 1 / np.bincount(labels)[labels]
    weights = np.empty(len(labels), dtype=np.float64)
    for label in np.unique(labels):
        people = np.unique(subjects[labels == label])
        for subject in people:
            mask = (labels == label) & (subjects == subject)
            weights[mask] = 1 / (len(people) * mask.sum())
    return weights


def operating_point(y, probs, target=.9):
    positives = np.sort(probs[y == 1, 1])[::-1]
    threshold = float(positives[math.ceil(target * len(positives) - 1e-12) - 1])
    result = metrics(y, (probs[:, 1] >= threshold).astype(int), ['ALERT', 'DROWSY'])
    result['threshold'] = threshold
    result['false_positive_rate'] = 1 - result['per_class']['ALERT']['recall']
    return result


def run_experiments(data, output, seeds=(42, 43, 44), epochs=40, patience=8, device=None):
    data, output = Path(data), Path(output)
    if output.exists():
        raise ValueError('Use a new experiment directory')
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)
    metadata = json.loads((data / 'metadata.json').read_text())
    if metadata['classes'] != ['ALERT', 'DROWSY'] or metadata['preprocessing']['schema'] != 'geometric20-v2':
        raise ValueError('Wrong dataset schema/classes')
    splits = {}
    for split in ('train', 'val'):
        with np.load(data / f'{split}.npz', allow_pickle=False) as a:
            splits[split] = {k: a[k] for k in ('X', 'y', 'subjects', 'videos')}
        d = splits[split]
        assert d['X'].shape == (len(d['y']), 40, 20)
        assert np.isfinite(d['X']).all()
        assert set(d['y'].tolist()) == {0, 1}
    tr, va = splits['train'], splits['val']
    for key in ('subjects', 'videos'):
        assert not set(tr[key]) & set(va[key]), f'Overlapping {key}'
    fingerprint = hashlib.sha256((data / 'metadata.json').read_bytes()).hexdigest()
    configs = {
        'baseline': dict(hidden=32, dropout=0.4, lr=3e-4, weight_decay=1e-2, sampler='class', drowsy_cost=1.),
        'subject_balanced': dict(hidden=32, dropout=0.4, lr=3e-4, weight_decay=1e-2, sampler='subject_class', drowsy_cost=1.),
        'subject_cost15': dict(hidden=32, dropout=0.4, lr=3e-4, weight_decay=1e-2, sampler='subject_class', drowsy_cost=1.5),
    }
    output.mkdir(parents=True)
    results = []
    for name, config in configs.items():
        for dim in (12,):
            for seed in seeds:
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
                folder = output / f'{name}_gru{dim}_seed{seed}'
                folder.mkdir()
                model = Temporal20(metadata['classes'], hidden=config['hidden'],
                                   dropout=config['dropout'], feature_dim=dim)
                fit_normalizer(model, tr['X']); model.to(device)
                counts = np.bincount(tr['y'])
                sampler = WeightedRandomSampler(
                    torch.as_tensor(sampling_weights(tr['y'], tr['subjects'], config['sampler']), dtype=torch.double),
                    len(tr['y']), replacement=True,
                    generator=torch.Generator().manual_seed(seed))
                loader = DataLoader(TensorDataset(torch.from_numpy(tr['X']),
                    torch.from_numpy(tr['y'])), batch_size=128, sampler=sampler,
                    num_workers=0, pin_memory=device.startswith('cuda'))
                optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'],
                                              weight_decay=config['weight_decay'])
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode='min', patience=3, factor=0.5)
                # Cost is intentional preference, not a second inverse-frequency balancing weight.
                loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.,config['drowsy_cost']], device=device), label_smoothing=0.05)
                history, best, stale = [], float('inf'), 0
                (folder / 'run.json').write_text(json.dumps(dict(
                    config=config, seed=seed, feature_dim=dim, epochs=epochs,
                    patience=patience, data_metadata_sha256=fingerprint), indent=2))
                for epoch in range(1, epochs + 1):
                    model.train(); total = 0.
                    for x, y in loader:
                        x, y = x.to(device), y.to(device)
                        optimizer.zero_grad(set_to_none=True)
                        logits, _ = model(x); loss = loss_fn(logits, y)
                        if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        optimizer.step(); total += loss.item() * len(y)
                    probs = predict_batches(model, va['X'], device, 128)
                    report = operating_point(va['y'], probs)
                    score = report['false_positive_rate']; scheduler.step(score)
                    history.append(dict(epoch=epoch, train_loss=total/len(tr['y']), validation=report))
                    (folder / 'history.json').write_text(json.dumps(history, indent=2))
                    print(folder.name, epoch, round(score, 4), flush=True)
                    if score < best - 1e-6:
                        best, stale = score, 0
                        save_checkpoint(folder / 'best.pt', model, metadata['preprocessing'],
                            epoch=epoch, seed=seed, validation=report, data_metadata_sha256=fingerprint)
                    else:
                        stale += 1
                        if stale >= patience: break
                model, saved = load_checkpoint(folder / 'best.pt', device)
                probs = predict_batches(model, va['X'], device, 128)
                report = operating_point(va['y'], probs)
                pred = (probs[:,1] >= report['threshold']).astype(int)
                report['by_subject'] = {str(s): metrics(va['y'][va['subjects']==s],
                    pred[va['subjects']==s], metadata['classes']) for s in sorted(set(va['subjects']))}
                (folder / 'threshold_candidate.json').write_text(json.dumps(dict(threshold=report['threshold'], checkpoint_sha256=hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest(), data_metadata_sha256=fingerprint, selected_on='validation', target_recall=.9, test_evaluated=False), indent=2))
                (folder / 'validation.json').write_text(json.dumps(report, indent=2))
                np.savez_compressed(folder / 'validation_predictions.npz', probabilities=probs,
                                    y=va['y'], subjects=va['subjects'], videos=va['videos'])
                results.append(dict(config=name, feature_dim=dim, seed=seed,
                    best_epoch=saved['epoch'], macro_f1=report['macro_f1'], threshold=report['threshold'], false_positive_rate=report['false_positive_rate'],
                    drowsy_recall=report['per_class']['DROWSY']['recall']))
                (output / 'results.json').write_text(json.dumps(results, indent=2))
    summary = []
    for name in configs:
        for dim in (12,):
            rows = [r for r in results if r['config']==name and r['feature_dim']==dim]
            summary.append(dict(config=name, feature_dim=dim,
                mean_false_positive_rate=float(np.mean([r['false_positive_rate'] for r in rows])),
                std_false_positive_rate=float(np.std([r['false_positive_rate'] for r in rows])),
                mean_macro_f1=float(np.mean([r['macro_f1'] for r in rows])),
                std_macro_f1=float(np.std([r['macro_f1'] for r in rows])),
                mean_drowsy_recall=float(np.mean([r['drowsy_recall'] for r in rows]))))
    summary.sort(key=lambda r:r['mean_false_positive_rate'])
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    (output / 'complete.json').write_text(json.dumps(dict(runs=len(results), test_evaluated=False, selection='minimum mean validation FPR at pooled recall >= 0.90; three seeds')))
    print(json.dumps(summary, indent=2))
