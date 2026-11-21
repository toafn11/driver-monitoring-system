import unittest
from core.distraction_monitor import DistractionMonitor, DistractionConfig


class DistractionTests(unittest.TestCase):
    def setUp(self):
        self.m = DistractionMonitor(DistractionConfig(calibration_s=.5, calibration_min_samples=5,
            warning_after_s=.5, recovery_s=.3, cooldown_s=2.))
        self.t = 0.
        for _ in range(8): self.step(10, -5)

    def step(self, yaw=10, pitch=-5):
        self.t = round(self.t+.1, 6)
        return self.m.update(self.t, yaw, pitch)

    def test_calibrates_relative_pose(self):
        self.assertEqual(self.step()['state'], 'NORMAL')
        self.assertAlmostEqual(self.step()['yaw_delta'], 0)

    def test_short_glance_no_alert(self):
        for _ in range(4): self.assertFalse(self.step(55)['alert'])
        self.assertEqual(self.step()['state'], 'NORMAL')

    def test_sustained_away_one_alert(self):
        rows = [self.step(55) for _ in range(30)]
        self.assertEqual(sum(r['alert'] for r in rows), 1)
        self.assertEqual(rows[-1]['state'], 'WARNING')

    def test_pitch_alone_can_warn(self):
        rows = [self.step(10, 30) for _ in range(8)]
        self.assertTrue(any(r['alert'] for r in rows))

    def test_missing_face_does_not_bridge(self):
        for _ in range(4): self.step(55)
        self.assertEqual(self.step(None, None)['state'], 'UNKNOWN')
        for _ in range(4): self.assertFalse(self.step(55)['alert'])

    def test_gap_does_not_count_as_away(self):
        self.step(55); self.t += 5
        self.assertEqual(self.step(55)['state'], 'UNKNOWN')
        self.assertEqual(self.step(55)['away_s'], 0)

    def test_recovery_requires_inner_band(self):
        for _ in range(7): self.step(55)
        self.assertEqual(self.step(35)['state'], 'WARNING')  # delta25: hysteresis band
        self.assertEqual(self.step()['state'], 'RECOVERY')
        self.assertEqual(self.step(55)['state'], 'WARNING')
        for _ in range(5): r = self.step()
        self.assertEqual(r['state'], 'NORMAL')

    def test_timestamp_and_nan(self):
        with self.assertRaises(ValueError): self.m.update(self.t, 0, 0)
        self.assertEqual(self.step(float('nan'))['state'], 'UNKNOWN')

    def test_reset_requires_recalibration(self):
        self.m.reset()
        self.assertEqual(self.step()['state'], 'CALIBRATING')

    def test_unstable_calibration_rejected(self):
        self.m.reset()
        for i in range(20): r = self.step(50 if i % 2 else -50)
        self.assertIsNone(self.m.baseline)
        self.assertEqual(r['reason'], 'CALIBRATION_UNSTABLE')

    def test_cooldown_new_event_deferred(self):
        for _ in range(7): self.step(55)
        for _ in range(5): self.step()
        rows = [self.step(55) for _ in range(8)]
        self.assertFalse(any(r['alert'] for r in rows))
        rows = [self.step(55) for _ in range(20)]
        self.assertEqual(sum(r['alert'] for r in rows), 1)

    def test_invalid_config(self):
        with self.assertRaises(ValueError): DistractionConfig(warning_after_s=-1)


if __name__ == '__main__': unittest.main()
