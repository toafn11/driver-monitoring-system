"""Replay action errors and fit conservative group policies only on validation logs."""
import json,zipfile,hashlib,itertools,csv
from pathlib import Path
import numpy as np
from driver_system.action_policy import ActionHysteresis,GROUPS
from driver_system.window_policy import WindowPolicy,binary_signals
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/action_policy_v3_final';OUT.mkdir(exist_ok=False)
from training.policy_metrics import measure,aggregate,rank
with zipfile.ZipFile(r'D:\download\results (9).zip') as z:
 prefix=next(n.rsplit('/',1)[0] for n in z.namelist() if n.endswith('/report.json'))
 raw=z.read(prefix+'/report.json');report=json.loads(raw)
 assert hashlib.sha256(raw).hexdigest()==json.loads(z.read(prefix+'/COMPLETE.json'))['report_sha256']
 assert report['validation_only'] and report['subjects']==[5,13,29]
 sessions=[(s,[json.loads(x) for x in z.read(prefix+'/'+s['id']+'.jsonl').splitlines()]) for s in report['sessions'] if s['kind']=='distraction']
previous=json.loads((ROOT/'reports/policy_validation_v2_extended/comparison.json').read_text())['branches']['distracted_action']
baseconfig=json.loads((ROOT/'reports/policy_validation_v2_extended/candidate_policy.json').read_text())
errors=[]
for s,rows in sessions:
 spec=next(f['config'] for f in previous['leave_one_subject_out'] if f['held_subject']==s['subject'])
 cfg={**baseconfig,'branches':{**baseconfig['branches'],'distracted_action':spec}};policy=WindowPolicy(cfg);a=[]
 for r in rows:a.append('distracted_action' in policy.update(r['timestamp_s'],binary_signals(r['predictions'],cfg))['active'])
 for i,r in enumerate(rows):
  if a[i] and (i==0 or not a[i-1]) and r['reference_signals']['distracted_action'] is False:
   end=i
   while end+1<len(rows) and a[end+1]:end+=1
   p=r['predictions']['action'];errors.append({'session':s['id'],'subject':s['subject'],'start_s':r['timestamp_s'],'end_s':rows[end]['timestamp_s'],'duration_s':rows[end]['timestamp_s']-r['timestamp_s'],'source_frame':r['source_frame'],'true_label':r['labels'].get('action'),'predicted_label':p['label'],'class_score':p['score'],'safe_probability':p['probabilities']['safe_drive']})
assert len(errors)==previous['held_pooled']['false_starts']
with (OUT/'previous_32_false_starts.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(errors[0]));w.writeheader();w.writerows(errors)
from collections import Counter
print('FALSE STARTS',dict(Counter((e['subject'],e['predicted_label']) for e in errors)),flush=True)

def robust_rank(per):
 pooled=aggregate(list(per.values()));r=rank(pooled)
 worst=max((v['false_active_s']/v['negative_s'] if v['negative_s'] else 1) for v in per.values())
 # Require <=1% negative occupancy for EACH fitting person, not just pooled.
 feasible=r[0] and worst<=.01
 if feasible:return (True,pooled['recall'] or 0,-worst,-pooled['false_starts'])
 return (False,-worst,-pooled['false_starts'],pooled['recall'] or 0)

candidates=[]
for phone,other,hold,release,talk in itertools.product([.4,.6,.8],[.5,.7,.9],[.6,1.2],[0.,.3],[.9,.99]):
 c={'thresholds':{'phone':phone,'other':other,'talk':talk},'group_hold_s':{'talk':3.0},'hold_s':hold,'release_s':release,'off_margin':.1,'cooldown_s':1.,'bridge_s':.2,'max_gap_s':.6}
 per={}
 for subject in [5,13,29]:
  stats=[]
  for s,rows in sessions:
   if s['subject']!=subject:continue
   p=ActionHysteresis(c);active=[p.update(r['timestamp_s'],r['predictions'].get('action'))['active'] for r in rows]
   stats.append(measure(rows,'distracted_action',active))
  per[str(subject)]=aggregate(stats)
 candidates.append({'config':c,'per_subject':per,'all':aggregate(list(per.values()))})
# Include the original strict policy as an explicit fallback for each fold.
per={}
for subject in [5,13,29]:per[str(subject)]=aggregate([measure(rows,'distracted_action',['distracted_action' in r['alerts']['active'] for r in rows]) for s,rows in sessions if s['subject']==subject])
candidates.append({'config':{'type':'original_strict_v1'},'per_subject':per,'all':aggregate(list(per.values()))})
best=max(candidates,key=lambda c:robust_rank(c['per_subject']));folds=[]
for subject in [5,13,29]:
 pick=max(candidates,key=lambda c:robust_rank({s:v for s,v in c['per_subject'].items() if s!=str(subject)}))
 folds.append({'held_subject':subject,'config':pick['config'],'held_metrics':pick['per_subject'][str(subject)]})
result={'models':report['models'],'source_report_sha256':hashlib.sha256(raw).hexdigest(),'reference_events_unchanged':True,'selected':best,'fitting_constraints_passed':bool(robust_rank(best['per_subject'])[0]),'folds':folds,'held_pooled':aggregate([f['held_metrics'] for f in folds]),'previous_v2_held':previous['held_pooled'],'diagnosis':[{'subject':sub,'predicted_label':label,'count':count} for (sub,label),count in Counter((e['subject'],e['predicted_label']) for e in errors).items()],'status':'exploratory_validation_only','limits':'Same three validation people reused; LOSO examines policy only, not independently validated model selection. No webcam or test used.'}
(OUT/'grid.json').write_text(json.dumps(candidates,indent=2));(OUT/'comparison.json').write_text(json.dumps(result,indent=2))
print('SELECTED',best['config'],{k:v for k,v in best['all'].items() if k!='delays'},flush=True)
print('HELD',{k:v for k,v in result['held_pooled'].items() if k!='delays'},flush=True)
