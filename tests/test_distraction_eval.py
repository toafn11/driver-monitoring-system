import csv
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from core.distraction_monitor import DistractionConfig
from training.distraction_eval import replay, summarize, run, load_manifest, load_session


def fixture():
    times=np.round(np.arange(0,18.01,.1),6)
    rows=[dict(yaw='50' if 8<=t<12 else '0',pitch='0') for t in times]
    events=[dict(start=0.,end=6.,label='CALIBRATION'),dict(start=6.,end=8.,label='FORWARD'),
            dict(start=8.,end=12.,label='AWAY'),dict(start=12.,end=18.,label='FORWARD')]
    return rows,times,events


def save_session(path, subject, session):
    path.mkdir()
    (path/'session.json').write_text(json.dumps(dict(subject_id=subject,session_id=session,reviewed=True,completed=True,pose_convention='camera-v2')))
    rows,times,events=fixture()
    with (path/'poses.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['timestamp_s','yaw','pitch'])
        for t,r in zip(times,rows):w.writerow([t,r['yaw'],r['pitch']])
    with (path/'annotations.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['start_s','end_s','label'])
        for e in events:w.writerow([e['start'],e['end'],e['label']])


class EvaluationTests(unittest.TestCase):
    def test_event_matching_and_seconds(self):
        r=replay(fixture(),DistractionConfig())
        self.assertEqual((r['tp'],r['fp'],r['fn']),(1,0,0))
        self.assertAlmostEqual(r['delays_s'][0],2.)
        self.assertAlmostEqual(r['negative_s'],8.)

    def test_missing_face_is_missed_event(self):
        rows,times,events=fixture()
        for t,r in zip(times,rows):
            if 8<=t<12:r.update(yaw='',pitch='')
        result=replay((rows,times,events),DistractionConfig())
        self.assertEqual(result['fn'],1)
        self.assertGreater(result['unknown_s'],3.9)

    def test_false_alarm_rate(self):
        rows,times,events=fixture();events[2]['label']='FORWARD'
        r=summarize([replay((rows,times,events),DistractionConfig())])
        self.assertEqual(r['fp'],1)
        self.assertAlmostEqual(r['false_alerts_per_negative_hour'],300.)

    def test_split_leakage(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'manifest.json'
            p.write_text(json.dumps(dict(sessions=[dict(subject_id='a',session_id=str(i),split=s,directory='x') for i,s in enumerate(['val','test'])])))
            with self.assertRaisesRegex(ValueError,'leakage'):load_manifest(p)

    def test_select_never_opens_test_and_locked_test(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);save_session(p/'val','v','v1')
            manifest=p/'manifest.json'
            manifest.write_text(json.dumps(dict(sessions=[dict(subject_id=s,session_id=s+'1',split=split,directory=split) for s,split in [('v','val'),('t','test')]])))
            run(manifest,p/'selection','select')  # test directory deliberately absent
            save_session(p/'test','t','t1')
            run(manifest,p/'evaluation','test',p/'selection/distraction_lock.json')
            r=json.loads((p/'evaluation/report.json').read_text())
            self.assertEqual(r['metrics']['event_f1'],1.)
            with (p/'val/annotations.csv').open('a') as f:f.write('\n')
            with self.assertRaisesRegex(ValueError,'Validation data changed'):
                run(manifest,p/'changed','test',p/'selection/distraction_lock.json')

    def test_unreviewed_blocked(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'session';save_session(p,'s','s1')
            meta=json.loads((p/'session.json').read_text());meta['reviewed']=False
            (p/'session.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'review'):
                load_session(dict(directory=str(p),subject_id='s',session_id='s1'))
