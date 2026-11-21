"""Audit reviewed development/validation sessions without opening test annotations."""
import argparse
import json
from pathlib import Path
from training.distraction_eval import load_manifest, load_session


def audit(root, manifest=None):
    root=Path(root)
    result=dict(sessions=[],blockers=[],test_annotations_read=False)
    entries=load_manifest(manifest) if manifest else []
    allowed={Path(e['directory']).resolve():e for e in entries if e['split']!='test'}
    tests={Path(e['directory']).resolve() for e in entries if e['split']=='test'}
    for path in sorted(root.rglob('session.json')):
        folder=path.parent.resolve()
        if folder in tests:
            result['sessions'].append(dict(directory=str(folder),split='test',status='held_out_not_inspected'));continue
        try:
            meta=json.loads(path.read_text(encoding='utf-8'))
            entry=allowed.get(folder)
            row=dict(directory=str(folder),subject_id=meta['subject_id'],session_id=meta['session_id'],
                     reviewed=meta.get('reviewed',False),completed=meta.get('completed',False),
                     split=entry['split'] if entry else 'unassigned')
            if entry and row['reviewed'] and row['completed']:
                poses,times,events=load_session(entry)
                row.update(duration_s=float(times[-1]-times[0]),positive_events=sum(e['label']=='AWAY' for e in events),
                    negative_s=sum(e['end']-e['start'] for e in events if e['label'] in ('FORWARD','GLANCE')))
            if not row['reviewed'] or not row['completed'] or entry is None:
                result['blockers'].append(str(folder)+': needs split assignment/completion/human review')
            result['sessions'].append(row)
        except (ValueError,KeyError,OSError) as exc:result['blockers'].append(str(folder)+': '+str(exc))
    if not result['sessions']:result['blockers'].append('No collected sessions found')
    if not entries:result['blockers'].append('No subject-disjoint manifest supplied; no evaluation can be released')
    for entry in entries:
        if not Path(entry['directory']).is_dir():result['blockers'].append('Missing session directory: '+entry['directory'])
    validation=[r for r in result['sessions'] if r.get('split')=='val' and 'positive_events' in r]
    result['validation_summary']=dict(subjects=len({r['subject_id'] for r in validation}),
        positive_events=sum(r['positive_events'] for r in validation),negative_minutes=sum(r['negative_s'] for r in validation)/60)
    if not validation:result['blockers'].append('No reviewed validation sessions')
    result['ready_for_selection']=not result['blockers'] and result['validation_summary']['positive_events']>0 and result['validation_summary']['negative_minutes']>0
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='data/distraction');p.add_argument('--manifest')
    p.add_argument('--output',required=True);a=p.parse_args()
    result=audit(a.root,a.manifest);out=Path(a.output)
    if out.exists():raise ValueError('Use a new report path')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
