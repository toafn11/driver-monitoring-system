"""Timestamp-based head-away baseline. Thresholds are experimental, not safety limits."""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class DistractionConfig:
    calibration_s: float = 5.0
    calibration_min_samples: int = 20
    calibration_spread_deg: float = 8.0
    yaw_enter_deg: float = 30.0
    pitch_enter_deg: float = 20.0
    exit_ratio: float = 0.7
    warning_after_s: float = 2.0
    recovery_s: float = 0.5
    max_gap_s: float = 0.25
    cooldown_s: float = 5.0

    def __post_init__(self):
        for name in ('calibration_s', 'calibration_spread_deg', 'yaw_enter_deg',
                     'pitch_enter_deg', 'warning_after_s', 'recovery_s', 'max_gap_s', 'cooldown_s'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not 0 < self.exit_ratio < 1 or self.calibration_min_samples < 2:
            raise ValueError('Invalid hysteresis/calibration settings')


class DistractionMonitor:
    def __init__(self, config=None):
        self.config = config or DistractionConfig()
        self.baseline = None
        self.calibration = deque()
        self.last_time = None
        self.last_alert = -math.inf
        self.event_id = 0
        self.state = 'CALIBRATING'
        self.away_since = self.recovery_since = None
        self.warned = self.sounded = False

    def reset(self):
        """Explicit recalibration after camera/seat movement; preserve unique event IDs."""
        self.baseline = None
        self.calibration.clear()
        self.last_time = None
        self._clear()
        self.state = 'CALIBRATING'

    def _clear(self):
        self.away_since = self.recovery_since = None
        self.warned = self.sounded = False

    def update(self, timestamp, yaw=None, pitch=None):
        c = self.config
        if not math.isfinite(timestamp) or (self.last_time is not None and timestamp <= self.last_time):
            raise ValueError('Timestamps must increase strictly')
        previous = self.state
        gap = self.last_time is not None and timestamp-self.last_time > c.max_gap_s
        self.last_time = timestamp
        valid = (yaw is not None and pitch is not None and
                 math.isfinite(yaw) and math.isfinite(pitch) and abs(yaw) <= 180 and abs(pitch) <= 180)
        result = dict(timestamp_s=timestamp, state=None, reason='', alert=False,
                      event_id=self.event_id, away_s=0., yaw_delta=None, pitch_delta=None,
                      calibration_progress=0., ended_event=False)
        if gap or not valid:
            result['ended_event'] = self.warned
            self._clear(); self.calibration.clear(); self.state = 'UNKNOWN'
            result['reason'] = 'FRAME_GAP' if gap else 'NO_VALID_POSE'
        elif self.baseline is None:
            self.calibration.append((timestamp, yaw, pitch))
            while len(self.calibration) > 1 and timestamp-self.calibration[1][0] >= c.calibration_s:
                self.calibration.popleft()
            duration = timestamp-self.calibration[0][0]
            result['calibration_progress'] = min(duration/c.calibration_s, 1.)
            self.state = 'CALIBRATING'; result['reason'] = 'LOOK_FORWARD_AND_HOLD_STILL'
            if duration >= c.calibration_s and len(self.calibration) >= c.calibration_min_samples:
                values = np.array([(r[1], r[2]) for r in self.calibration])
                spread = np.percentile(values, 90, axis=0)-np.percentile(values, 10, axis=0)
                if np.max(spread) <= c.calibration_spread_deg:
                    self.baseline = np.median(values, axis=0)
                    self.calibration.clear(); self.state = 'NORMAL'; result['reason'] = 'CALIBRATED'
                else:
                    result['reason'] = 'CALIBRATION_UNSTABLE'
        else:
            dy, dp = (np.array([yaw, pitch])-self.baseline+180) % 360-180
            result.update(yaw_delta=float(dy), pitch_delta=float(dp), calibration_progress=1.)
            outside = abs(dy) >= c.yaw_enter_deg or abs(dp) >= c.pitch_enter_deg
            inside = abs(dy) <= c.yaw_enter_deg*c.exit_ratio and abs(dp) <= c.pitch_enter_deg*c.exit_ratio
            result['reason'] = 'HEAD_AWAY' if outside else 'RETURNING' if not inside else 'FORWARD'
            if not self.warned:
                if outside:
                    if self.away_since is None: self.away_since = timestamp
                    self.state = 'PENDING'
                    if timestamp-self.away_since+1e-9 >= c.warning_after_s:
                        self.warned = True; self.event_id += 1; self.state = 'WARNING'
                else:
                    self._clear(); self.state = 'NORMAL'
            else:
                if inside:
                    if self.recovery_since is None: self.recovery_since = timestamp
                    self.state = 'RECOVERY'
                    if timestamp-self.recovery_since+1e-9 >= c.recovery_s:
                        result['ended_event'] = True
                        self._clear(); self.state = 'NORMAL'
                else:
                    self.recovery_since = None; self.state = 'WARNING'
            if self.state == 'WARNING' and not self.sounded and timestamp-self.last_alert >= c.cooldown_s:
                result['alert'] = True; self.last_alert = timestamp; self.sounded = True
            if self.away_since is not None: result['away_s'] = timestamp-self.away_since
        result.update(state=self.state, event_id=self.event_id, changed=self.state != previous)
        return result
