"""Fixed-reference replay metrics shared by validation experiments."""
import numpy as np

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
