"""Replay manually labelled sessions; select on validation, evaluate locked test."""
import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
import numpy as np
from core.distraction_monitor import DistractionConfig, DistractionMonitor

LABELS = {'CALIBRATION', 'FORWARD', 'GLANCE', 'AWAY', 'UNKNOWN'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(path):
    path = Path(path)
    entries = json.loads(path.read_text(encoding='utf-8'))['sessions']
    ownership, names = {}, set()
    for row in entries:
        if row['split'] not in ('train', 'val', 'test'):
            raise ValueError('Split must be train/val/test')
        subject = row['subject_id']
        if not subject or ownership.setdefault(subject, row['split']) != row['split']:
            raise ValueError('Subject leakage between splits')
        key = row['session_id']
        if key in names: raise ValueError('Duplicate session ID')
        names.add(key)
        row['directory'] = str((path.parent / row['directory']).resolve())
    return entries


def load_session(entry):
    folder = Path(entry['directory'])
    meta = json.loads((folder/'session.json').read_text(encoding='utf-8'))
    if meta.get('reviewed') is not True:
        raise ValueError(f'Human annotation review required: {folder}')
    if meta.get('completed') is not True:
        raise ValueError(f'Interrupted recording must be repaired/reviewed before evaluation: {folder}')
    if meta['subject_id'] != entry['subject_id'] or meta['session_id'] != entry['session_id']:
        raise ValueError('Session identity mismatch')
    if meta.get('pose_convention') != 'camera-v2': raise ValueError('Wrong pose convention')
    with (folder/'poses.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    times = np.array([float(r['timestamp_s']) for r in rows])
    if len(times) < 2 or not np.isfinite(times).all() or not (np.diff(times)>0).all():
        raise ValueError('Invalid frame timestamps')
    with (folder/'annotations.csv').open(newline='', encoding='utf-8') as f:
        events = [dict(start=float(r['start_s']), end=float(r['end_s']), label=r['label']) for r in csv.DictReader(f)]
    if not events or events[0]['label'] != 'CALIBRATION':
        raise ValueError('Session must start with explicit forward calibration')
    for i, event in enumerate(events):
        if event['label'] not in LABELS or not math.isfinite(event['start']) or not math.isfinite(event['end']) or event['end'] <= event['start']:
            raise ValueError('Invalid annotation')
        if i and abs(event['start']-events[i-1]['end']) > 1e-5:
            raise ValueError('Annotations must be contiguous; mark uncertain intervals UNKNOWN')
        if i and event['label'] == 'CALIBRATION': raise ValueError('Only initial calibration supported')
    if abs(events[0]['start']-times[0])>1e-5 or abs(events[-1]['end']-times[-1])>1e-5:
        raise ValueError('Annotations must cover the recorded timestamp range')
    return rows, times, events


def replay(session, config):
    rows, times, events = session
    monitor = DistractionMonitor(config)
    calibration_end = events[0]['end']
    alerts, unknown_seconds = [], 0.
    positive = [e for e in events if e['label']=='AWAY']
    matched, delays = set(), []
    false_positive = false_on_negative = ignored = duplicates = 0
    negative_s = scored_s = 0.
    index = 0
    for i, (t, row) in enumerate(zip(times, rows)):
        while index+1 < len(events) and t >= events[index]['end']: index += 1
        label = events[index]['label']
        if t >= calibration_end and monitor.baseline is None:
            raise ValueError('Calibration did not complete before evaluation; redo session setup')
        yaw = float(row['yaw']) if row['yaw'] else None
        pitch = float(row['pitch']) if row['pitch'] else None
        r = monitor.update(float(t), yaw, pitch)
        # Integrate labelled intervals exactly, including unknown camera time as missing coverage.
        end = float(times[i+1]) if i+1<len(times) else float(t)
        for e in events[index:]:
            if e['start'] >= end: break
            duration = max(0., min(end,e['end'])-max(float(t),e['start']))
            if e['label'] in ('FORWARD','GLANCE'): negative_s += duration
            if e['label'] in ('FORWARD','GLANCE','AWAY'):
                scored_s += duration
                if r['state']=='UNKNOWN' or end-t>config.max_gap_s: unknown_seconds += duration
        if r['alert'] and label != 'CALIBRATION':
            alerts.append(float(t))
            if label=='UNKNOWN': ignored += 1; continue
            event_id = next((j for j,e in enumerate(positive) if e['start']<=t<e['end']), None)
            if event_id is not None and event_id not in matched:
                matched.add(event_id); delays.append(float(t-positive[event_id]['start']))
            else:
                false_positive += 1
                if label in ('FORWARD','GLANCE'): false_on_negative += 1
                if event_id is not None: duplicates += 1
    return dict(tp=len(matched), fp=false_positive, fn=len(positive)-len(matched),
        false_on_negative=false_on_negative, negative_s=negative_s, delays_s=delays,
        scored_s=scored_s, unknown_s=unknown_seconds, ignored_alerts=ignored,
        duplicate_alerts=duplicates, alert_timestamps_s=alerts)


def summarize(rows):
    sums = {k:sum(r[k] for r in rows) for k in ('tp','fp','fn','false_on_negative','negative_s','scored_s','unknown_s','duplicate_alerts','ignored_alerts')}
    tp, fp, fn = sums['tp'], sums['fp'], sums['fn']
    delays = [v for r in rows for v in r['delays_s']]
    return dict(sums, event_precision=tp/max(tp+fp,1), event_recall=tp/max(tp+fn,1),
        event_f1=2*tp/max(2*tp+fp+fn,1),
        false_alerts_per_negative_hour=sums['false_on_negative']*3600/sums['negative_s'] if sums['negative_s'] else None,
        unknown_fraction=sums['unknown_s']/sums['scored_s'] if sums['scored_s'] else None,
        latency_p50_s=float(np.median(delays)) if delays else None,
        latency_p95_s=float(np.percentile(delays,95)) if delays else None)


def run(manifest, output, mode, lock_path=None):
    entries = load_manifest(manifest)
    split = 'val' if mode=='select' else 'test'
    selected = [r for r in entries if r['split']==split]
    if not selected: raise ValueError(f'No {split} sessions')
    out = Path(output)
    if out.exists(): raise ValueError('Use a new output folder; do not overwrite results')
    code_hash = sha(Path(__file__))
    monitor_hash = sha(Path(__file__).parents[1]/'core/distraction_monitor.py')
    if mode=='test':
        lock = json.loads(Path(lock_path).read_text())
        if lock['manifest_sha256']!=sha(manifest) or lock['evaluator_sha256']!=code_hash or lock['monitor_sha256']!=monitor_hash:
            raise ValueError('Locked manifest/code changed')
        for item in lock['validation_files']:
            if sha(item['path'])!=item['sha256']: raise ValueError('Validation data changed after selection')
        configs = [DistractionConfig(**lock['config'])]
    else:
        configs = [DistractionConfig(yaw_enter_deg=y, pitch_enter_deg=p, warning_after_s=t)
                   for y in (25.,30.,35.) for p in (15.,20.,25.) for t in (1.,1.5,2.)]
    # Only selected split data is read. Test frames and annotations stay unopened during selection.
    sessions = [load_session(r) for r in selected]
    if not any(e['label']=='AWAY' for s in sessions for e in s[2]) or not any(e['label'] in ('FORWARD','GLANCE') for s in sessions for e in s[2]):
        raise ValueError('Both positive events and negative exposure are required')
    candidates = []
    for config in configs:
        detail = [dict(replay(s, config), subject_id=e['subject_id'], session_id=e['session_id']) for e,s in zip(selected,sessions)]
        subjects = {subject:summarize([r for r in detail if r['subject_id']==subject]) for subject in sorted({r['subject_id'] for r in detail})}
        candidates.append(dict(config=asdict(config), metrics=summarize(detail), by_subject=subjects, sessions=detail))
    best = max(candidates, key=lambda r:(r['metrics']['event_f1'], -r['metrics']['false_alerts_per_negative_hour'], r['metrics']['event_recall']))
    out.mkdir(parents=True)
    if mode=='select':
        fingerprints = [dict(path=str(Path(e['directory'])/name),sha256=sha(Path(e['directory'])/name))
                        for e in selected for name in ('session.json','poses.csv','annotations.csv')]
        lock = dict(config=best['config'],manifest_sha256=sha(manifest),evaluator_sha256=code_hash,
                    monitor_sha256=monitor_hash,validation_files=fingerprints,
                    criterion='Pooled event F1; ties fewer false alerts/negative hour then recall',test_used=False)
        (out/'distraction_lock.json').write_text(json.dumps(lock,indent=2))
        (out/'sweep.json').write_text(json.dumps(candidates,indent=2))
    else:
        best['lock_sha256']=sha(lock_path)
    best['split']=split
    best['input_files']=[dict(path=str(Path(e['directory'])/name),sha256=sha(Path(e['directory'])/name))
                        for e in selected for name in ('session.json','poses.csv','annotations.csv')]
    (out/'report.json').write_text(json.dumps(best,indent=2))
    print(json.dumps(best['metrics'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['select','test'],default='select');p.add_argument('--lock')
    a=p.parse_args();run(a.manifest,a.output,a.mode,a.lock)
