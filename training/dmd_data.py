"""DMD OpenLABEL -> portable sampled RGB dataset. No third-party annotation code runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np
from training.dmd_pack import safe_component

SPLIT = {'train': [1,6,9,10,14,28,33,37], 'val': [5,13,29], 'test': [7,23,36]}
GAZE = ['left_mirror','left','front','center_mirror','front_right','right_mirror','right','infotainment','steering_wheel']


def split_for(subject):
    matches = [s for s, ids in SPLIT.items() if int(subject) in ids]
    if len(matches) != 1:
        raise ValueError(f'Unregistered DMD subject: {subject}')
    return matches[0]


def read_annotation(path):
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'openlabel' not in doc:
        raise ValueError(f'Expected current OpenLABEL: {path}')
    return doc['openlabel']


def normalized(s):
    return re.sub(r'[^a-z0-9]+','_',s.lower()).strip('_')


def head_label(kind, action_type):
    prefix, sep, label = action_type.partition('/')
    prefix, label = normalized(prefix), normalized(label)
    if not sep:
        return None
    if kind == 'gaze' and prefix == 'gaze_zone':
        if label == 'not_valid': return None
        if label not in GAZE: raise ValueError(f'Unknown gaze label: {label}')
        return 'gaze', label
    if kind == 'distraction' and prefix == 'driver_actions':
        if label in ('unclassified','not_valid'): return None
        return 'action', label
    if kind == 'drowsiness':
        if prefix in ('eyes_state','eye_state','eyes'):
            if label in ('undefined','unknown','not_valid','unclassified'): return None
            aliases={'opened':'open','openend':'open','closed':'close'}
            label=aliases.get(label,label)
            if label not in ('open','close','opening','closing'): raise ValueError(f'Unknown eye state: {label}')
            return 'eyes', label
        if prefix in ('yawning','yawn'): return 'yawn', label
    return None


def camera_delay(doc, camera):
    # Official DEx: shifts are relative to Face, annotation starts with earliest camera.
    shifts = {c: int(doc['streams'][c+'_camera']['stream_properties']['sync']['frame_shift'])
              for c in ('face','body','hands')}
    return shifts[camera] - min(shifts.values())


def intervals(action):
    for iv in action.get('frame_intervals',[]):
        a,b = int(iv['frame_start']),int(iv['frame_end'])
        if a < 0 or b < a: raise ValueError('Invalid annotation interval')
        yield a,b


def labels_at(doc, kind, frame, camera):
    found = {}
    for a in doc.get('actions',{}).values():
        if not any(start <= frame <= end for start,end in intervals(a)): continue
        typ = a['type']; token = normalized(typ)
        if 'occlusion' in token and camera in token: return {}
        item = head_label(kind,typ)
        if item:
            head,label=item
            if head in found and found[head] != label: raise ValueError('Conflicting labels in same head')
            found[head]=label
    return found


def inventory(root, kind):
    root=Path(root).resolve()
    camera='body' if kind=='distraction' else 'face'
    records=[]; vocabulary={}; errors=[]
    for ann in sorted(root.rglob('*.json')):
        if not ('ann' in ann.name.lower()): continue
        doc=read_annotation(ann)
        relevant=[head_label(kind,a['type']) for a in doc.get('actions',{}).values()]
        relevant=[x for x in relevant if x]
        if not relevant: continue
        try:
            stream=doc['streams'][camera+'_camera']
            uri=PurePosixPath(stream['uri'].replace('\\','/'))
            if uri.is_absolute() or '..' in uri.parts: raise ValueError('Unsafe video URI')
            # Annotation and video are colocated in released archives; do not guess another session.
            video=(ann.parent/uri.name).resolve()
            if not video.is_relative_to(root) or not video.is_file(): raise ValueError('Referenced video missing')
            drivers=[o['name'] for o in doc.get('objects',{}).values() if o.get('type')=='driver']
            if len(drivers)!=1: raise ValueError('Need one driver ID in annotation')
            subject=int(drivers[0]); split=split_for(subject)
            delay=camera_delay(doc,camera)
            if kind=='drowsiness' and not any(h=='eyes' for h,l in relevant):
                raise ValueError('Eye-state annotation missing; cannot establish valid negative-yawn frames')
            for head,label in relevant: vocabulary.setdefault(head,set()).add(label)
            records.append(dict(annotation=str(ann), video=str(video), subject=subject, split=split,
                camera=camera, delay=delay, annotation_sha256=hashlib.sha256(ann.read_bytes()).hexdigest()))
        except (ValueError,KeyError,TypeError) as e:
            errors.append(dict(annotation=str(ann),reason=str(e)))
    if kind=='gaze': vocabulary={'gaze':set(GAZE)}
    if kind=='drowsiness' and records:
        # Sparse yawn annotations are negative only within an annotated eye-state interval.
        vocabulary.setdefault('yawn',set()).add('no_yawn')
    if not records: errors.append({'reason':'No supported annotations found for this part'})
    videos=[r['video'] for r in records]
    if len(set(videos))!=len(videos): errors.append({'reason':'Duplicate annotations for a video; select one annotation revision'})
    return dict(kind=kind,camera=camera,records=records,classes={h:sorted(v) for h,v in vocabulary.items()},
                split_subjects=SPLIT,errors=errors)


def prepare(root, kind, output, sample_fps=2., size=224, max_frames_per_video=None,exclude_actions=(),image_transform=None,preprocessing=None):
    import cv2
    out=Path(output); out.mkdir(parents=True,exist_ok=False)
    audit=inventory(root,kind)
    if exclude_actions:
        if kind!='distraction':raise ValueError('Action exclusion is only for distraction')
        unknown=set(exclude_actions)-set(audit['classes'].get('action',[]))
        if unknown:raise ValueError(f'Unknown exclusions: {unknown}')
        audit['excluded_actions']=list(exclude_actions)
        audit['classes']['action']=[c for c in audit['classes']['action'] if c not in exclude_actions]
    if not max_frames_per_video:
        required=set(sum(SPLIT.values(),[])) - ({28} if kind=='drowsiness' else set())
        missing=required-{r['subject'] for r in audit['records']}
        if missing: audit['errors'].append({'reason':f'Expected released subjects missing: {sorted(missing)}; finish download/extraction first'})
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    if audit['errors']: raise ValueError(f'Audit failed; inspect {out / "audit.json"}')
    if sample_fps <= 0 or size < 32: raise ValueError('Invalid sampling settings')
    heads=audit['classes']; rows=[]; stats=[]
    for n,r in enumerate(audit['records'],1):
        doc=read_annotation(r['annotation'])
        cap=cv2.VideoCapture(r['video']); fps=cap.get(cv2.CAP_PROP_FPS)
        expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps < sample_fps: raise ValueError('Invalid source FPS')
        # Released cameras should already be resampled to ~29.76; reject unaligned original body streams.
        if abs(fps-29.76) > .1: raise ValueError(f'Unexpected FPS {fps}; review sync: {r["video"]}')
        frame=0; next_sample=0.; saved=0
        session=safe_component(Path(r['video']).stem)
        folder=out/'images'/str(r['subject'])/session; folder.mkdir(parents=True)
        print(f'Prepare {n}/{len(audit["records"])}: {session}',flush=True)
        try:
            while cap.grab():
                if frame+1e-6 >= next_sample:
                    next_sample += fps/sample_fps
                    annotation_frame=frame+r['delay']
                    labels=labels_at(doc,kind,annotation_frame,r['camera'])
                    if labels.get('action') in exclude_actions:labels={}
                    if kind=='drowsiness' and 'eyes' in labels:
                        labels.setdefault('yawn','no_yawn')
                    if labels:
                        ok,image=cap.retrieve()
                        if not ok: raise ValueError(f'Decode failed at frame {frame}')
                        if image_transform is not None:image=image_transform(image)
                        # Letterbox the full field of view; never flip left/right.
                        h,w=image.shape[:2]; scale=size/max(h,w)
                        resized=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))))
                        canvas=np.zeros((size,size,3),dtype=np.uint8)
                        yy=(size-resized.shape[0])//2; xx=(size-resized.shape[1])//2
                        canvas[yy:yy+resized.shape[0],xx:xx+resized.shape[1]]=resized
                        path=folder/f'{frame:08d}.jpg'
                        if not cv2.imwrite(str(path),canvas,[cv2.IMWRITE_JPEG_QUALITY,90]): raise OSError('Image write failed')
                        rows.append(dict(image=path.relative_to(out).as_posix(),subject=r['subject'],split=r['split'],
                            session=session,source_frame=frame,annotation_frame=annotation_frame,time_s=frame/fps,
                            **{head:heads[head].index(labels[head]) if head in labels else -1 for head in heads}))
                        saved+=1
                frame+=1
                if max_frames_per_video and frame>=max_frames_per_video: break
        finally: cap.release()
        if not max_frames_per_video and frame < expected-2:
            raise ValueError(f'Decode ended early {frame}/{expected}; review video before training')
        stats.append(dict(session=session,source_session=Path(r['video']).stem,decoded=frame,samples=saved,fps=fps))
    if not rows: raise ValueError('No labeled frames extracted')
    with (out/'samples.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    counts={s:{h:[sum(r['split']==s and r[h]==i for r in rows) for i in range(len(c))]
               for h,c in heads.items()} for s in SPLIT}
    metadata=dict(format='dmd-rgb-v1',kind=kind,classes=heads,size=size,sample_fps=sample_fps,
        preprocessing=preprocessing or 'RGB letterbox black padding; no horizontal flip',split_subjects=SPLIT,
        samples_sha256=hashlib.sha256((out/'samples.csv').read_bytes()).hexdigest(),counts=counts,
        videos=stats,smoke_only=bool(max_frames_per_video),
        excluded_actions=list(exclude_actions),
        limitation='Drowsiness predicts acted eye/yawn events, not physiological sleepiness; all parts are image baselines.')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    (out/'READY').write_text('Prepared successfully\n')
    print('PREPARED:',out,flush=True)
    return metadata


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--part',choices=['gaze','drowsiness','distraction'],required=True)
    p.add_argument('--output',required=True);p.add_argument('--audit-only',action='store_true');p.add_argument('--fps',type=float,default=2.)
    a=p.parse_args()
    if a.audit_only:
        report=inventory(a.root,a.part);Path(a.output).write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(f'Videos: {len(report["records"])}; errors: {len(report["errors"])}')
    else: prepare(a.root,a.part,a.output,a.fps)


if __name__=='__main__': main()
