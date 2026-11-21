"""Webcam research preview using the locked checkpoint and threshold."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from core.face_analyzer import FaceAnalyzer
from core.features20 import FeatureWindow
from training.locked20 import verify
from core.distraction_monitor import DistractionMonitor, DistractionConfig
from core.distraction_alerts import DistractionAlerts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='models/selected20/best.pt')
    p.add_argument('--lock', default='models/selected20/threshold_lock.json')
    p.add_argument('--face-model', default='models/face_landmarker.task')
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--seconds', type=float, default=0, help='0 keeps preview open until Q')
    p.add_argument('--report', help='Save aggregate timing/quality only; no images')
    p.add_argument('--distraction-only', action='store_true', help='Run head-away module without GRU/checkpoint')
    p.add_argument('--no-sound', action='store_true')
    p.add_argument('--away-seconds', type=float, default=2.)
    p.add_argument('--yaw-deg', type=float, default=30.)
    p.add_argument('--pitch-deg', type=float, default=20.)
    p.add_argument('--event-log', help='New JSONL path; existing logs are never overwritten')
    p.add_argument('--distraction-lock', help='Load the config selected by distraction_eval')
    a = p.parse_args()
    lock = dict(threshold=None); model = None
    if not a.distraction_only:
        lock = json.loads(Path(a.lock).read_text())
        model, saved = verify(a.checkpoint, lock)
        pre = saved['preprocessing']
        if pre['sample_fps'] != 10 or pre['seq_len'] != 40:
            raise ValueError('This live preview requires 10 FPS / 40 frames')
    config = DistractionConfig(warning_after_s=a.away_seconds,
                yaw_enter_deg=a.yaw_deg, pitch_enter_deg=a.pitch_deg)
    if a.distraction_lock:
        import hashlib
        from core import distraction_monitor
        selected = json.loads(Path(a.distraction_lock).read_text())
        if hashlib.sha256(Path(distraction_monitor.__file__).read_bytes()).hexdigest() != selected['monitor_sha256']:
            raise ValueError('Distraction code differs from locked config')
        config = DistractionConfig(**selected['config'])
    monitor = DistractionMonitor(config)
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        cap.release(); raise RuntimeError('Cannot open webcam; close other camera apps/check permission')
    analyzer = None
    alerts = None
    samples = faces = predictions = resets = 0
    elapsed = 0.; processing_ms = []; inference_ms = []
    try:
        log_path = Path(a.event_log or f'reports/live_events_{time.time_ns()}.jsonl')
        log_path.parent.mkdir(parents=True, exist_ok=True)
        alerts = DistractionAlerts(log_path, sound=not a.no_sound)
        print('Event log:', log_path, flush=True)
        analyzer = FaceAnalyzer(model_path=a.face_model, use_image_mode=True, pose_convention='camera-v2')
        window = FeatureWindow(seq_len=40)
        origin = time.monotonic(); next_sample = 0.; previous = None
        next_prediction = 0.; status = 'WARMUP / INSUFFICIENT DATA'; probability = None
        next_log = 10.
        distraction = dict(state='CALIBRATING', away_s=0., yaw_delta=None, pitch_delta=None,
                           reason='LOOK_FORWARD_AND_HOLD_STILL')
        while True:
            ok, frame = cap.read()
            if not ok: raise RuntimeError('Camera read failed')
            now = time.monotonic() - origin
            elapsed = now
            if a.seconds > 0 and now >= a.seconds: break
            if now >= next_sample:
                processing_start = time.perf_counter()
                next_sample = (np.floor(now * 10) + 1) / 10
                if previous is not None and now - previous > .25:
                    resets += 1
                    window.reset(); status = 'INSUFFICIENT DATA'; probability = None
                previous = now
                h, w = frame.shape[:2]
                resized = cv2.resize(frame, (640, round(h*640/w))) if w > 640 else frame
                face = analyzer.analyze(resized)
                distraction = monitor.update(now, None if face is None else face.yaw,
                                              None if face is None else face.pitch)
                alerts.update(distraction)
                samples += 1; faces += int(face is not None)
                features = window.push(None if face is None else analyzer.to_feature_vector(face)[:9], now)
                span = window.frames[-1][1] - window.frames[0][1]
                if model is None:
                    status = 'DROWSINESS OFF'; probability = None
                elif features is None or face is None or not 3.5 <= span <= 4.3:
                    status = 'INSUFFICIENT DATA'; probability = None
                elif now >= next_prediction:
                    inference_start = time.perf_counter()
                    with torch.inference_mode():
                        logits, _ = model(torch.from_numpy(features[None]))
                        probability = float(logits.softmax(-1)[0, 1])
                    inference_ms.append((time.perf_counter()-inference_start)*1000)
                    predictions += 1
                    status = 'DROWSY' if probability >= lock['threshold'] else 'ALERT'
                    next_prediction = now + 1.
                processing_ms.append((time.perf_counter()-processing_start)*1000)
            if now >= next_log:
                print(f'Live: {now:.1f}s samples={samples} detected={faces} predictions={predictions} resets={resets} status={status} head={distraction["state"]}', flush=True)
                next_log = now + 10.
            cv2.putText(frame, 'RESEARCH PREVIEW - '+status, (12,30), cv2.FONT_HERSHEY_SIMPLEX,.65,(0,200,255),2)
            if probability is not None:
                cv2.putText(frame, f"P(drowsy)={probability:.3f}; threshold={lock['threshold']:.2f}", (12,60),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,200,255),2)
            cv2.putText(frame, f"HEAD: {distraction['state']} away={distraction['away_s']:.1f}s", (12,90),
                        cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255) if distraction['state']=='WARNING' else (0,220,220),2)
            cv2.putText(frame, distraction['reason']+' | R: recalibrate | Q: quit', (12,120),
                        cv2.FONT_HERSHEY_SIMPLEX,.45,(0,220,220),1)
            if distraction['yaw_delta'] is not None:
                cv2.putText(frame, f"Relative yaw={distraction['yaw_delta']:.1f} pitch={distraction['pitch_delta']:.1f}",
                            (12,145),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,220),1)
            cv2.imshow('Locked GRU12 - Q to exit', frame)
            key = cv2.waitKey(1) & 0xff
            if key == ord('q'): break
            if key == ord('r'):
                alerts.update(dict(distraction, changed=True, alert=False, ended_event=monitor.warned,
                                   timestamp_s=now, state='CALIBRATING', reason='MANUAL_RESET'))
                monitor.reset(); window.reset(); probability = None
    finally:
        cap.release(); cv2.destroyAllWindows()
        if analyzer is not None: analyzer.close()
        if alerts is not None: alerts.close()
        summary = dict(duration_s=elapsed, samples=samples, detected_faces=faces,
            sampled_fps=samples/max(elapsed,1e-6), face_valid_fraction=faces/max(samples,1),
            predictions=predictions, gap_resets=resets, threshold=lock['threshold'],
            processing_ms_median=float(np.median(processing_ms)) if processing_ms else None,
            inference_ms_median=float(np.median(inference_ms)) if inference_ms else None,
            note='Unlabelled live smoke test; no accuracy or alarm-rate claims')
        print(json.dumps(summary), flush=True)
        if a.report:
            destination = Path(a.report)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
