"""Validation-only video audit; fixed policy evaluation, never model training."""
import csv,hashlib,json,time
from pathlib import Path
import cv2,numpy as np
from driver_system.runtime import DriverSystem
from driver_system.policy import TemporalPolicy,signals_from_predictions
from training.dmd_data import read_annotation,labels_at,camera_delay

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def checked_path(root,name):
 p=(root/name).resolve()
 if not p.is_relative_to(root.resolve()) or not p.is_file():raise ValueError('Missing or unsafe file: '+name)
 return p

def audit(root):
 root=Path(root);m=json.loads((root/'validation_manifest.json').read_text());seen=set()
 if m['version']!='dmd-video-validation-v1' or m['subjects']!=[5,13,29]:raise ValueError('Wrong validation manifest')
 for r in m['records']:
  if r['subject'] not in [5,13,29]:raise ValueError('Train/test subject rejected')
  if r['kind'] not in ['gaze','drowsiness','distraction']:raise ValueError('Unknown kind')
  camera='body' if r['kind']=='distraction' else 'face'
  if r['camera']!=camera:raise ValueError('Wrong camera')
  for key in ['video','annotation']:
   p=checked_path(root,r[key])
   if digest(p)!=r[key+'_sha256']:raise ValueError('File hash mismatch: '+str(p))
  if r['video'] in seen:raise ValueError('Duplicate video')
  seen.add(r['video']);doc=read_annotation(root/r['annotation'])
  drivers=[int(o['name']) for o in doc['objects'].values() if o.get('type')=='driver']
  if drivers!=[r['subject']] or camera_delay(doc,camera)!=r['delay']:raise ValueError('Annotation identity/sync mismatch')
 for kind in ['gaze','drowsiness','distraction']:
  if {r['subject'] for r in m['records'] if r['kind']==kind}!={5,13,29}:raise ValueError('Incomplete validation parts')
 return m

def event_summary(rows,signal):
 # Reference events apply the SAME fixed duration to annotated behavior, not human-labeled danger.
 truth=[];current=None;hits=0;delays=[];negative_seconds=0.;false_starts=0
 for i,r in enumerate(rows):
  gt=r['reference_signals'][signal];active=signal in r['reference_alerts']['active']
  predicted=signal in r['alerts']['active']
  dt=0 if i==0 else min(r['timestamp_s']-rows[i-1]['timestamp_s'],.6)
  if i and gt is False and rows[i-1]['reference_signals'][signal] is False:negative_seconds+=dt
  if signal in r['alerts']['started'] and gt is False:false_starts+=1
  if active:
   if current is None:current={'start':r['timestamp_s'],'detected':False}
   if predicted and not current['detected']:
    current['detected']=True;hits+=1;delays.append(r['timestamp_s']-current['start'])
  elif current is not None:truth.append(current);current=None
 if current is not None:truth.append(current)
 return {'reference_events':len(truth),'detected_reference_events':hits,'event_recall':hits/len(truth) if truth else None,
 'detection_delays_s':delays,'negative_annotated_seconds':negative_seconds,'false_starts_on_negative_frames':false_starts,
 'false_starts_per_negative_hour':false_starts/(negative_seconds/3600) if negative_seconds else None,
 'meaning':'Behavior-derived proxy events, not real-world safety/physiological drowsiness ground truth.'}

def run(root,bundle,out,sample_fps=10,device='cuda'):
 root,bundle,out=Path(root),Path(bundle),Path(out)
 if not 2<=sample_fps<=10:raise ValueError('Sampling rate must be 2..10 FPS')
 out.mkdir(parents=True,exist_ok=False);m=audit(root)
 (out/'audit.json').write_text(json.dumps(m,indent=2))
 system=DriverSystem(bundle,device=device);summaries=[]
 try:
  for number,r in enumerate(m['records']):
   print(f'Validation {number+1}/{len(m["records"])}: {r["kind"]} person {r["subject"]}',flush=True)
   system.body_visible=r['kind']=='distraction';system.policy=TemporalPolicy(system.manifest['policy']);reference=TemporalPolicy(system.manifest['policy'])
   doc=read_annotation(root/r['annotation']);cap=cv2.VideoCapture(str(root/r['video']));fps=cap.get(cv2.CAP_PROP_FPS);expected=cap.get(cv2.CAP_PROP_FRAME_COUNT)
   if not cap.isOpened() or not np.isfinite(fps) or abs(fps-29.76)>.1:raise ValueError('Video FPS/sync invalid')
   n=0;next_frame=0;rows=[];matrices={};latency=[];last_t=None
   try:
    while cap.grab():
     if n+1e-6>=next_frame:
      next_frame+=fps/sample_fps;ok,bgr=cap.retrieve()
      if not ok:raise ValueError('Decode failed')
      t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
      if not np.isfinite(t) or (last_t is not None and t<=last_t):raise ValueError('Non-increasing timestamps')
      if abs(t-n/fps)>.1:raise ValueError('Timestamp/frame alignment mismatch')
      last_t=t;labels=labels_at(doc,r['kind'],n+r['delay'],r['camera'])
      if r['kind']=='drowsiness' and 'eyes' in labels:labels.setdefault('yawn','no_yawn')
      start=time.perf_counter()
      result=system.process(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),t,branches={'distraction':['action'],'gaze':['gaze'],'drowsiness':['eyes','yawn']}[r['kind']])
      latency.append(time.perf_counter()-start)
      valid_labels={h:v for h,v in labels.items() if any(v in ent['classes'].get(h,[]) for ent in system.manifest['models'].values())}
      refs={h:{'label':v,'score':1.} for h,v in valid_labels.items()}
      signals=signals_from_predictions(refs,0.7)
      result.update(source_frame=n,annotation_frame=n+r['delay'],labels=labels,reference_signals=signals,reference_alerts=reference.update(t,signals))
      rows.append(result)
      for h,true in valid_labels.items():
       classes=next(ent['classes'][h] for ent in system.manifest['models'].values() if h in ent['classes'])
       cm=matrices.setdefault(h,np.zeros((len(classes),len(classes)+1),int))
       pred=result['predictions'].get(h);idx=classes.index(pred['label']) if pred else len(classes)
       cm[classes.index(true),idx]+=1
     n+=1
   finally:cap.release()
   if not rows or (expected>0 and n<expected-2):raise ValueError('Incomplete decode')
   signal={'gaze':'gaze_away','drowsiness':'eyes_closed','distraction':'distracted_action'}[r['kind']]
   name=f'{number:03d}_{r["kind"]}_{r["subject"]}'
   with (out/(name+'.jsonl')).open('w') as f:
    for row in rows:f.write(json.dumps(row)+'\n')
   summary={'id':name,'subject':r['subject'],'kind':r['kind'],'sample_count':len(rows),'frames_decoded':n,'latency_ms_median':float(np.median(latency)*1000),
    'frame_metrics':{},'events':event_summary(rows,signal)}
   for h,cm in matrices.items():
    tp=np.diag(cm[:,:-1]);support=cm.sum(1);predicted=cm[:,:-1].sum(0)
    summary['frame_metrics'][h]={'confusion_last_column_abstain':cm.tolist(),'accuracy_counting_missing_as_error':float(tp.sum()/cm.sum()),'macro_f1':float((2*tp/np.maximum(support+predicted,1)).mean()),'prediction_coverage':float(cm[:,:-1].sum()/cm.sum())}
   summaries.append(summary);(out/'progress.json').write_text(json.dumps(summaries,indent=2))
  report={'validation_only':True,'subjects':[5,13,29],'policy':system.manifest['policy'],'policy_selected':False,'models':system.manifest['models'],'sessions':summaries,
   'limitations':['Fixed experimental policy, no automated threshold selection.','Separate camera/part evaluation, not synchronized whole-system safety evaluation.','Annotation-derived events are proxy labels.','Unknown/transition intervals excluded from reference events.','Yawn negatives assumed only within annotated eye-state intervals.']}
  (out/'report.json').write_text(json.dumps(report,indent=2));(out/'COMPLETE.json').write_text(json.dumps({'report_sha256':digest(out/'report.json')}))
  return report
 finally:system.close()
