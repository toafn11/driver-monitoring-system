"""Validation-only policy sweep with fixed reference events and leave-one-person-out selection."""
import itertools,json,zipfile,hashlib
from pathlib import Path
import numpy as np
from driver_system.window_policy import WindowPolicy,HEADS,binary_signals

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path(r'D:\download\results (9).zip')
OUT=ROOT/'reports/policy_validation_v2_extended';OUT.mkdir(exist_ok=False)
with zipfile.ZipFile(SOURCE) as z:
 prefix=next(n.rsplit('/',1)[0] for n in z.namelist() if n.endswith('/report.json'))
 raw=z.read(prefix+'/report.json');r=json.loads(raw)
 assert hashlib.sha256(raw).hexdigest()==json.loads(z.read(prefix+'/COMPLETE.json'))['report_sha256']
 assert r['validation_only'] and r['subjects']==[5,13,29]
 sessions=[(s,[json.loads(l) for l in z.read(prefix+'/'+s['id']+'.jsonl').splitlines()]) for s in r['sessions']]
assert {s['subject'] for s,_ in sessions}=={5,13,29}

def measure(rows,signal,active):
 ref=[signal in row['reference_alerts']['active'] for row in rows];gt=[row['reference_signals'][signal] for row in rows]
 events=hits=0;delays=[];inside=False;hit=False;start=0.;neg=bad=0.;fp=unknown_starts=0
 for i,row in enumerate(rows):
  t=row['timestamp_s'];started=bool(active[i] and (i==0 or not active[i-1]))
  if started and gt[i] is False:fp+=1
  if started and gt[i] is None:unknown_starts+=1
  if i and gt[i] is False and gt[i-1] is False:
   dt=t-rows[i-1]['timestamp_s']
   if dt<=.6:
    neg+=dt
    if active[i] or active[i-1]:bad+=dt
  if ref[i]:
   if not inside:events+=1;inside=True;hit=False;start=t
   if active[i] and not hit:hits+=1;hit=True;delays.append(t-start)
  else:inside=False
 return dict(events=events,hits=hits,false_starts=fp,negative_s=neg,false_active_s=bad,unknown_starts=unknown_starts,delays=delays)

def aggregate(items):
 d={k:sum(i[k] for i in items) for k in ['events','hits','false_starts','negative_s','false_active_s','unknown_starts']}
 d['delays']=sum([i['delays'] for i in items],[])
 d['recall']=d['hits']/d['events'] if d['events'] else None
 d['false_active_fraction']=d['false_active_s']/d['negative_s'] if d['negative_s'] else None
 return d

def rank(d):
 # Declared engineering search rule, not a clinical/safety target: <=1% negative occupancy,
 # <=8 false starts per negative hour. Small negative exposure is reported, not hidden.
 eligible=d['negative_s']>0 and d['false_active_fraction']<=.01 and d['false_starts']/(d['negative_s']/3600)<=8
 return (eligible,d['recall'] if d['recall'] is not None else -1,-d['false_active_fraction'] if d['false_active_fraction'] is not None else -1,-d['false_starts'],-(np.median(d['delays']) if d['delays'] else 1e6))

chosen={};reports={};defaults={h:{'threshold':.5,'window_s':1.5,'fraction':.8} for h in HEADS}
for kind,signal in [('gaze','gaze_away'),('drowsiness','eyes_closed'),('distraction','distracted_action')]:
 data=[(s,rows) for s,rows in sessions if s['kind']==kind]
 candidates=[]
 for threshold,window,fraction in itertools.product([.4,.5,.6,.7,.8,.9,.95,.99],[.8,1.2,1.5,2.0,3.0,4.0],[.6,.8,1.]):
  spec={'threshold':threshold,'window_s':window,'fraction':fraction};config={'max_gap_s':.6,'branches':{**defaults,signal:spec}}
  per={}
  for subject in [5,13,29]:
   measurements=[]
   for s,rows in data:
    if s['subject']!=subject:continue
    policy=WindowPolicy(config);active=[]
    for row in rows:
     sig=binary_signals(row['predictions'],config)
     active.append(signal in policy.update(row['timestamp_s'],sig)['active'])
    measurements.append(measure(rows,signal,active))
   per[str(subject)]=aggregate(measurements)
  candidates.append({'config':spec,'per_subject':per,'all':aggregate(list(per.values()))})
 best=max(candidates,key=lambda c:rank(c['all']));chosen[signal]=best['config']
 loso=[]
 for held in [5,13,29]:
  pick=max(candidates,key=lambda c:rank(aggregate([v for s,v in c['per_subject'].items() if s!=str(held)])))
  loso.append({'held_subject':held,'config':pick['config'],'held_metrics':pick['per_subject'][str(held)]})
 baseline=aggregate([measure(rows,signal,[signal in row['alerts']['active'] for row in rows]) for s,rows in data])
 reports[signal]={'baseline':baseline,'selected':best,'meets_search_constraints':bool(rank(best['all'])[0]),'leave_one_subject_out':loso,'held_pooled':aggregate([x['held_metrics'] for x in loso])}
 (OUT/(signal+'_grid.json')).write_text(json.dumps(candidates,indent=2))
 print(signal,'baseline',baseline['hits'],baseline['events'],'candidate',best['config'],best['all'],flush=True)
config={'version':'window-policy-v2','status':'validation_selected_candidate_not_independently_validated','max_gap_s':.6,'branches':chosen,'source_report_sha256':hashlib.sha256(raw).hexdigest(),'models':r['models'],'selection_rule':'Prefer <=1% negative alert occupancy and <=8 false starts per negative hour, then maximum event recall, then lower occupancy/false starts/delay. If infeasible, candidate is not approved.'}
(OUT/'candidate_policy.json').write_text(json.dumps(config,indent=2))
(OUT/'comparison.json').write_text(json.dumps({'reference':'Unchanged reference_alerts from results (9); per-event detection is any overlap, delay measured after reference duration threshold.','limits':'Validation fit is optimistic; only three people; separate cameras; proxy behavioral events. Unknown intervals do not establish false-alarm correctness.','branches':reports},indent=2))
