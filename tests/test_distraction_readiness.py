import json
import tempfile
import unittest
from pathlib import Path
from training.distraction_readiness import audit
from tests.test_distraction_eval import save_session


class ReadinessTests(unittest.TestCase):
    def test_empty_data_blocks_release(self):
        with tempfile.TemporaryDirectory() as t:
            result=audit(t)
            self.assertFalse(result['ready_for_selection'])
            self.assertTrue(result['blockers'])

    def test_test_annotations_remain_unopened(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);save_session(p/'val','v','v1')
            (p/'test').mkdir();(p/'test/session.json').write_text('NOT JSON; must not be opened')
            manifest=p/'manifest.json'
            manifest.write_text(json.dumps(dict(sessions=[dict(subject_id=s,session_id=s+'1',split=split,directory=split) for s,split in [('v','val'),('t','test')]])))
            result=audit(p,manifest)
            self.assertTrue(result['ready_for_selection'])
            self.assertFalse(result['test_annotations_read'])
            self.assertEqual(result['validation_summary']['positive_events'],1)
