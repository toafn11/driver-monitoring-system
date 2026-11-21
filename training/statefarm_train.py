"""Standalone Kaggle State Farm baseline. Held-out people are never evaluated here."""
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

CLASSES = ['safe_driving', 'texting_right', 'phone_right', 'texting_left',
           'phone_left', 'radio', 'drinking', 'reaching_behind', 'hair_makeup',
           'talking_passenger']
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def split_people(frame, seed=42):
    people = np.array(sorted(frame.subject.unique()))
    if len(people) < 10:
        raise ValueError('Need at least 10 drivers; check original CSV')
    np.random.default_rng(seed).shuffle(people)
    n = max(2, round(len(people) * .15))
    groups = {'holdout': people[:n], 'val': people[n:2*n], 'train': people[2*n:]}
    result = frame.copy()
    result['split'] = result.subject.map({p: s for s, ps in groups.items() for p in ps})
    for split in groups:
        if set(result.loc[result.split == split, 'classname']) != {f'c{i}' for i in range(10)}:
            raise ValueError(f'{split} is missing classes; review split before training')
    return result


class DriverImages(Dataset):
    def __init__(self, frame, root, augment=False):
        self.frame = frame.reset_index(drop=True)
        self.root = Path(root)
        # Preserve full frame and left/right labels: no horizontal flip or face-only crop.
        ops = [transforms.Resize((224, 224))]
        if augment:
            ops += [transforms.ColorJitter(brightness=.2, contrast=.2, saturation=.15)]
        self.transform = transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(self.root / row.classname / row.img) as image:
            x = self.transform(image.convert('RGB'))
        return x, int(row.classname[1:])


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    probabilities, labels = [], []
    for x, y in loader:
        probabilities.append(model(x.to(device)).softmax(1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def train_statefarm(csv_path, image_root, output, epochs=20, batch_size=64,
                    workers=2, seed=42, device='cuda', pretrained=True):
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Enable GPU in Kaggle settings first')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frame = pd.read_csv(csv_path, dtype=str)
    if not {'subject', 'classname', 'img'} <= set(frame.columns):
        raise ValueError('Original driver_imgs_list.csv is required')
    if frame[['subject', 'classname', 'img']].isna().any().any() or frame.img.duplicated().any():
        raise ValueError('Missing values or duplicate image names in CSV')
    frame = split_people(frame, seed)
    frame.to_csv(output / 'split_manifest.csv', index=False)
    train = frame[frame.split == 'train']
    val = frame[frame.split == 'val']
    for row in pd.concat([train, val]).itertuples():
        if not (Path(image_root) / row.classname / row.img).is_file():
            raise FileNotFoundError(f'Missing image: {row.classname}/{row.img}')
    print(frame.groupby('split').agg(images=('img', 'size'), drivers=('subject', 'nunique')), flush=True)
    loaders = {name: DataLoader(DriverImages(part, image_root, name == 'train'),
                batch_size=batch_size, shuffle=name == 'train', num_workers=workers,
                pin_memory=device.startswith('cuda')) for name, part in [('train', train), ('val', val)]}
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 10)
    model.to(device)
    optimizer = torch.optim.AdamW([
        {'params': model.features.parameters(), 'lr': 1e-4},
        {'params': model.classifier.parameters(), 'lr': 5e-4}], weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=.5)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=.05)
    scaler = torch.amp.GradScaler('cuda', enabled=device.startswith('cuda'))
    config = dict(architecture='mobilenet_v3_small', classes=CLASSES, seed=seed,
        epochs=epochs, batch_size=batch_size, pretrained=pretrained,
        preprocessing=dict(resize=[224,224], color='RGB', mean=MEAN, std=STD),
        split_sha256=hashlib.sha256((output/'split_manifest.csv').read_bytes()).hexdigest(),
        csv_sha256=hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
        torch_version=str(torch.__version__), selection='maximum validation macro F1',
        holdout_evaluated=False)
    (output/'config.json').write_text(json.dumps(config, indent=2))
    best, stale, history = -1., 0, []
    for epoch in range(1, epochs+1):
        started = time.monotonic()
        model.train()
        frozen = epoch <= 2
        for parameter in model.features.parameters():
            parameter.requires_grad_(not frozen)
        if frozen:
            model.features.eval()
        total = 0.
        for x, y in loaders['train']:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda' if device.startswith('cuda') else 'cpu', enabled=device.startswith('cuda')):
                loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer); scaler.update()
            total += loss.item() * len(y)
        y, probabilities = predict(model, loaders['val'], device)
        score = float(f1_score(y, probabilities.argmax(1), labels=list(range(10)), average='macro', zero_division=0))
        if not frozen:
            scheduler.step(score)
        history.append(dict(epoch=epoch, loss=total/len(train), val_macro_f1=score,
                            seconds=time.monotonic()-started))
        (output/'history.json').write_text(json.dumps(history, indent=2))
        print(f'Epoch {epoch}/{epochs}: loss={total/len(train):.4f} val_macro_f1={score:.4f} seconds={history[-1]["seconds"]:.0f}', flush=True)
        if score > best + 1e-6:
            best, stale = score, 0
            torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            config=config, epoch=epoch, val_macro_f1=score), output/'best.pt')
        elif not frozen:
            stale += 1
            if stale >= 5:
                break
    checkpoint = torch.load(output/'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    y, probabilities = predict(model, loaders['val'], device)
    report = classification_report(y, probabilities.argmax(1), labels=list(range(10)), target_names=CLASSES, output_dict=True, zero_division=0)
    report['confusion_matrix'] = confusion_matrix(y, probabilities.argmax(1), labels=list(range(10))).tolist()
    report['best_epoch'] = checkpoint['epoch']
    report['holdout_evaluated'] = False
    (output/'validation.json').write_text(json.dumps(report, indent=2))
    np.savez_compressed(output/'validation_predictions.npz', y=y, probabilities=probabilities,
                        subjects=val.subject.to_numpy(dtype=str), images=val.img.to_numpy(dtype=str))
    (output/'complete.json').write_text(json.dumps(dict(status='complete', best_epoch=checkpoint['epoch'],
        validation_macro_f1=checkpoint['val_macro_f1'], holdout_evaluated=False,
        checkpoint_sha256=hashlib.sha256((output/'best.pt').read_bytes()).hexdigest()), indent=2))
    print('COMPLETE:', output, flush=True)
    return report
