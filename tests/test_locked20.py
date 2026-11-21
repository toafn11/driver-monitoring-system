import unittest
import numpy as np
from training.locked20 import report, verify


class LockedTests(unittest.TestCase):
    def test_threshold_equality_and_class_order(self):
        probs = np.array([[.55,.45],[.56,.44],[.1,.9]])
        r = report(np.array([1,0,1]), probs, np.array(['a','a','b']), .45, ['ALERT','DROWSY'])
        self.assertEqual(r['confusion_matrix'], [[1,0],[0,2]])
        self.assertEqual(r['false_positive_rate'], 0)

    def test_wrong_checkpoint_is_rejected_before_load(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'model.pt'; p.write_bytes(b'not a checkpoint')
            with self.assertRaisesRegex(ValueError, 'Checkpoint hash mismatch'):
                verify(p, {'checkpoint_sha256':'wrong'})
