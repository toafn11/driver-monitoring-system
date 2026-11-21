"""Locked temporal test video audit; fixed policy evaluation, never model training."""
import csv,hashlib,json,time
from pathlib import Path
import cv2,numpy as np
from driver_system.runtime import DriverSystem
from driver_system.policy import TemporalPolicy,signals_from_predictions
from driver_system.window_policy import WindowPolicy
from driver_system.action_policy import ActionHysteresis
from training.policy_metrics import measure
from training.dmd_data import read_annotation,labels_at,camera_delay

LOCK={'version': 'dmd-temporal-final-lock-v1', 'locked_at_utc': '2026-10-07T10:41:32.966627+00:00', 'subjects': [7, 23, 36], 'sample_fps': 10, 'policy_sha256': '1de4f428f9dede0db579b8c491dd5ef63146fd13f73fc4cfdc95b2088320da13', 'policy': {'version': 'hybrid-policy-v3', 'status': 'development_validation_candidate_not_final', 'max_gap_s': 0.6, 'branches': {'gaze_away': {'threshold': 0.9, 'window_s': 0.8, 'fraction': 0.6}, 'eyes_closed': {'threshold': 0.4, 'window_s': 0.8, 'fraction': 0.6}, 'distracted_action': {'threshold': 0.9, 'window_s': 1.2, 'fraction': 1.0}}, 'source_report_sha256': '27683e8bbd596f101eff23a58c0a3f736076abb92420e70dfce522385e0276ad', 'models': {'gaze': {'file': 'gaze.pt', 'sha256': '9c6e90e7a50ad7dd5bafe2c7021b75bf4c3cc1be5ec27087b86b1568a9505717', 'classes': {'gaze': ['center_mirror', 'front', 'front_right', 'infotainment', 'left', 'left_mirror', 'right', 'right_mirror', 'steering_wheel']}, 'seed': 43, 'epoch': 7, 'preprocessing': 'PNG 448x224: unchanged decoded crop-v1 face at left; original-video eye band letterboxed at right; black eye tile if missing; no flip', 'frame_test_completed': True}, 'drowsiness': {'file': 'drowsiness.pt', 'sha256': '01eb9e1288444b74bc9957fa9d4a40d13402ffddd4e0bf11fd0887471ca0b83f', 'classes': {'eyes': ['close', 'open'], 'yawn': ['no_yawn', 'yawning_with_hand', 'yawning_without_hand']}, 'seed': 43, 'epoch': 6, 'preprocessing': 'RGB MediaPipe face square 1.4x max side; full-frame fallback; letterbox224; JPEG90; no flip', 'frame_test_completed': True}, 'distraction': {'file': 'distraction.pt', 'sha256': 'bab541c67d87b904fc15cb04e5042fe389e1d976a37d0f622b26ad4c264ec3fc', 'classes': {'action': ['drinking', 'hair_and_makeup', 'phonecall_left', 'phonecall_right', 'radio', 'reach_backseat', 'reach_side', 'safe_drive', 'talking_to_passenger', 'texting_left', 'texting_right']}, 'seed': 43, 'epoch': 8, 'preprocessing': 'RGB letterbox black padding; no horizontal flip', 'frame_test_completed': True}}, 'selection_rule': 'Action groups chosen with <=1% negative occupancy per fitting person and pooled <=8 false starts per negative hour, then recall; gaze/eyes unchanged from v2 candidate.', 'action_hysteresis': {'thresholds': {'phone': 0.6, 'other': 0.5, 'talk': 0.9}, 'group_hold_s': {'talk': 3.0}, 'hold_s': 1.2, 'release_s': 0.0, 'off_margin': 0.1, 'cooldown_s': 1.0, 'bridge_s': 0.2, 'max_gap_s': 0.6}}, 'reference_policy': {'status': 'fixed_v1_behavior_reference', 'max_gap_s': 0.6, 'min_score': 0.7, 'hold_s': {'eyes_closed': 1.5, 'gaze_away': 2.0, 'distracted_action': 2.0}}, 'prior_exposure': 'These subjects were already evaluated for frame classifiers. Additional temporal-policy evaluation, not a completely untouched dataset.', 'test_used_to_select_policy': False}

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
 root=Path(root);m=json.loads((root/'temporal_test_manifest.json').read_text());seen=set()
 if m['version']!='dmd-video-temporal_test-v1' or m['subjects']!=[7,23,36]:raise ValueError('Wrong validation manifest')
 for r in m['records']:
  if r['subject'] not in [7,23,36]:raise ValueError('Train/validation subject rejected')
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
  if {r['subject'] for r in m['records'] if r['kind']==kind}!={7,23,36}:raise ValueError('Incomplete validation parts')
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
 if sample_fps!=LOCK['sample_fps']:raise ValueError('Final sampling rate is locked to 10 FPS')
 out.mkdir(parents=True,exist_ok=False);m=audit(root)
 (out/'audit.json').write_text(json.dumps(m,indent=2))
 if json.loads((bundle/'manifest.json').read_text())['models']!=LOCK['policy']['models']:raise ValueError('Locked model manifest mismatch')
 system=DriverSystem(bundle,device=device,policy_config=LOCK['policy']);summaries=[]
 (out/'temporal_final_lock.json').write_text(json.dumps(LOCK,indent=2))
 try:
  for number,r in enumerate(m['records']):
   print(f'Locked temporal test {number+1}/{len(m["records"])}: {r["kind"]} person {r["subject"]}',flush=True)
   system.body_visible=r['kind']=='distraction';system.policy=WindowPolicy(LOCK['policy']);system.action_temporal=ActionHysteresis(LOCK['policy']['action_hysteresis']);reference=TemporalPolicy(LOCK['reference_policy'])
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
    'frame_metrics':{},'events':event_summary(rows,signal),'extended_events':measure(rows,signal,[signal in x['alerts']['active'] for x in rows])}
   for h,cm in matrices.items():
    tp=np.diag(cm[:,:-1]);support=cm.sum(1);predicted=cm[:,:-1].sum(0)
    summary['frame_metrics'][h]={'confusion_last_column_abstain':cm.tolist(),'accuracy_counting_missing_as_error':float(tp.sum()/cm.sum()),'macro_f1':float((2*tp/np.maximum(support+predicted,1)).mean()),'prediction_coverage':float(cm[:,:-1].sum()/cm.sum())}
   summaries.append(summary);(out/'progress.json').write_text(json.dumps(summaries,indent=2))
  report={'validation_only':False,'temporal_final_evaluation':True,'prior_exposure':LOCK['prior_exposure'],'subjects':[7,23,36],'policy':system.manifest['policy'],'policy_selected':True,'policy_tuned_in_this_run':False,'models':system.manifest['models'],'sessions':summaries,
   'limitations':['Fixed experimental policy, no automated threshold selection.','Separate camera/part evaluation, not synchronized whole-system safety evaluation.','Annotation-derived events are proxy labels.','Unknown/transition intervals excluded from reference events.','Yawn negatives assumed only within annotated eye-state intervals.']}
  (out/'report.json').write_text(json.dumps(report,indent=2));(out/'COMPLETE.json').write_text(json.dumps({'report_sha256':digest(out/'report.json')}))
  return report
 finally:system.close()
