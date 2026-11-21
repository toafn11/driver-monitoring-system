"""Read-only post-evaluation diagnostics; never changes weights or thresholds."""
import csv,json,zipfile,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/final_analysis_20261008';OUT.mkdir(exist_ok=True)
source=Path(r'D:\download\results (10).zip');events=[];alarms=[];tables=[]
with zipfile.ZipFile(source) as z:
 prefix=next(n.rsplit('/',1)[0] for n in z.namelist() if n.endswith('/report.json'))
 raw=z.read(prefix+'/report.json');report=json.loads(raw)
 assert hashlib.sha256(raw).hexdigest()==json.loads(z.read(prefix+'/COMPLETE.json'))['report_sha256']
 lock=json.loads(z.read(prefix+'/temporal_final_lock.json'));assert lock==json.loads((ROOT/'reports/temporal_final_lock.json').read_text())
 for s in report['sessions']:
  rows=[json.loads(x) for x in z.read(prefix+'/'+s['id']+'.jsonl').splitlines()]
  signal,head={'gaze':('gaze_away','gaze'),'drowsiness':('eyes_closed','eyes'),'distraction':('distracted_action','action')}[s['kind']]
  i=0;event_index=0
  while i<len(rows):
   if signal not in rows[i]['reference_alerts']['active']:i+=1;continue
   start=i;end=i
   while end+1<len(rows) and signal in rows[end+1]['reference_alerts']['active']:end+=1
   onset=start
   while onset>0 and rows[onset-1]['reference_signals'][signal] is True and rows[onset]['timestamp_s']-rows[onset-1]['timestamp_s']<=.6:onset-=1
   hit=next((j for j in range(start,end+1) if signal in rows[j]['alerts']['active']),None)
   first_active=next((j for j in range(onset,end+1) if signal in rows[j]['alerts']['active']),None)
   span=rows[start:end+1];labels=Counter(r['labels'].get(head,'unlabeled') for r in span)
   predicted=Counter(r['predictions'].get(head,{}).get('label','missing') for r in span)
   event_index+=1
   events.append({'session':s['id'],'subject':s['subject'],'kind':s['kind'],'event_index':event_index,'behavior_onset_s':rows[onset]['timestamp_s'],'reference_start_s':rows[start]['timestamp_s'],'reference_end_s':rows[end]['timestamp_s'],'first_overlap_s':rows[hit]['timestamp_s'] if hit is not None else None,'delay_after_reference_s':rows[hit]['timestamp_s']-rows[start]['timestamp_s'] if hit is not None else None,'delay_after_behavior_onset_s':rows[hit]['timestamp_s']-rows[onset]['timestamp_s'] if hit is not None else None,'first_active_after_behavior_onset_s':rows[first_active]['timestamp_s'] if first_active is not None else None,'delay_first_active_after_behavior_onset_s':rows[first_active]['timestamp_s']-rows[onset]['timestamp_s'] if first_active is not None else None,'already_active_at_behavior_onset':signal in rows[onset]['alerts']['active'],'hit':hit is not None,'source_frame_start':rows[start]['source_frame'],'source_frame_end':rows[end]['source_frame'],'reference_labels':dict(labels),'predicted_labels':dict(predicted),'missing_predictions':sum(head not in r['predictions'] for r in span)})
   i=end+1
  for i,r in enumerate(rows):
   if signal not in r['alerts']['started']:continue
   gt=r['reference_signals'][signal]
   if gt is True:continue
   end=i
   while end+1<len(rows) and signal in rows[end+1]['alerts']['active']:end+=1
   alarms.append({'session':s['id'],'subject':s['subject'],'kind':s['kind'],'start_s':r['timestamp_s'],'end_s':rows[end]['timestamp_s'],'source_frame':r['source_frame'],'reference_status':'negative' if gt is False else 'unknown','true_label':r['labels'].get(head),'predicted_label':r['predictions'].get(head,{}).get('label'),'score':r['predictions'].get(head,{}).get('score')})
 for kind in ['gaze','drowsiness','distraction']:
  ev=[e for e in events if e['kind']==kind];ss=[s for s in report['sessions'] if s['kind']==kind]
  count=sum(s['extended_events']['events'] for s in ss);hits=sum(s['extended_events']['hits'] for s in ss)
  assert len(ev)==count and sum(e['hit'] for e in ev)==hits
  negative=sum(s['extended_events']['negative_s'] for s in ss);false=sum(s['extended_events']['false_starts'] for s in ss);unknown=sum(s['extended_events']['unknown_starts'] for s in ss)
  assert sum(a['kind']==kind and a['reference_status']=='negative' for a in alarms)==false
  assert sum(a['kind']==kind and a['reference_status']=='unknown' for a in alarms)==unknown
  delays=[e['delay_after_reference_s'] for e in ev if e['hit']]
  onset_delays=[e['delay_first_active_after_behavior_onset_s'] for e in ev if e['hit']]
  tables.append({'kind':kind,'videos':len(ss),'events':count,'hits':hits,'missed':count-hits,'event_recall':hits/count,'false_starts':false,'negative_seconds':negative,'false_active_seconds':sum(s['extended_events']['false_active_s'] for s in ss),'unknown_starts':unknown,'delay_reference_median_s':float(np.median(delays)),'delay_reference_p95_s':float(np.percentile(delays,95)),'delay_reference_max_s':max(delays),'delay_behavior_onset_median_s':float(np.median(onset_delays)),'delay_behavior_onset_max_s':max(onset_delays),'detected_within_2s_after_reference':sum(e['hit'] and e['delay_after_reference_s']<=2 for e in ev),'note':'2-second count is post-hoc descriptive only, not an acceptance criterion or a tuning target.'})
 def save_csv(name,data):
  with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader()
   for r in data:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,dict) else v for k,v in r.items()})
 save_csv('all_events.csv',events);save_csv('review_missed_or_late.csv',[e for e in events if not e['hit'] or e['delay_after_reference_s']>2]);save_csv('negative_and_unknown_alerts.csv',alarms);save_csv('summary.csv',tables)
 result={'source_report_sha256':hashlib.sha256(raw).hexdigest(),'policy_sha256':lock['policy_sha256'],'policy_or_weights_modified':False,'definitions':'Detection = any overlap with fixed reference episode. Delay after reference starts once behavior has met reference hold. Onset delay uses first observed active sample within the contiguous labeled positive segment (can precede reference; zero may mean already active); episodes can include multiple action labels.','summary':tables,'sessions':len(report['sessions']),'subjects':[7,23,36]}
 (OUT/'analysis.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(tables,indent=2))
 print('REVIEW',[(e['session'],e['event_index'],e['delay_after_reference_s'],e['reference_labels'],e['predicted_labels']) for e in events if not e['hit'] or e['delay_after_reference_s']>2])
