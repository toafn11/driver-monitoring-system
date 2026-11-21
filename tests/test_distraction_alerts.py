import json
import tempfile
import threading
import unittest
from pathlib import Path
from core.distraction_alerts import DistractionAlerts


class AlertsTests(unittest.TestCase):
    def test_success_and_error_are_logged(self):
        for fail in (False,True):
            with self.subTest(fail=fail),tempfile.TemporaryDirectory() as t:
                called=threading.Event()
                def beep():
                    called.set()
                    if fail: raise RuntimeError('test device unavailable')
                p=Path(t)/'events.jsonl';a=DistractionAlerts(p,beep=beep)
                a.update(dict(changed=True,alert=True,ended_event=False,event_id=1))
                self.assertTrue(called.wait(2));a.close()
                kinds=[json.loads(line)['kind'] for line in p.read_text().splitlines()]
                self.assertIn('state',kinds)
                self.assertIn('sound_api_start',kinds)
                self.assertIn('sound_api_error' if fail else 'sound_api_completed',kinds)

    def test_silent_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'events.jsonl';a=DistractionAlerts(p,sound=False)
            a.update(dict(changed=True,alert=True,ended_event=False,event_id=1));a.close();a.close()
            self.assertEqual(len(p.read_text().splitlines()),1)
            with self.assertRaises(FileExistsError):DistractionAlerts(p)
