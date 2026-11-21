"""Nonblocking sound plus metadata-only event log; no images/audio are recorded."""
import json
import queue
import threading
import time
from pathlib import Path


class DistractionAlerts:
    def __init__(self, path, sound=True, beep=None):
        self.file = Path(path).open('x', encoding='utf-8')
        self.write_lock = threading.Lock()
        self.closed = False
        self.sound = sound
        self.beep = beep
        self.jobs = queue.Queue(maxsize=1)
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        while True:
            job = self.jobs.get()
            if job is None: return
            try:
                start = time.monotonic()
                self._log(dict(kind='sound_api_start', event_id=job['event_id'],
                               queue_delay_ms=(start-job['requested_s'])*1000))
                if self.beep is not None: self.beep()
                else:
                    import winsound
                    winsound.Beep(1100, 200)
                self._log(dict(kind='sound_api_completed', event_id=job['event_id']))
            except Exception as exc:
                self._log(dict(kind='sound_api_error', event_id=job['event_id'], error=str(exc)))
                print(f'Sound unavailable: {exc}', flush=True)

    def _log(self, item):
        with self.write_lock:
            if not self.closed:
                self.file.write(json.dumps(dict(item, logged_monotonic_s=time.monotonic()))+'\n')
                self.file.flush()

    def update(self, status):
        if status['changed'] or status['alert'] or status['ended_event']:
            self._log(dict(status,kind='state'))
        if status['alert'] and self.sound:
            try: self.jobs.put_nowait(dict(event_id=status['event_id'],requested_s=time.monotonic()))
            except queue.Full: self._log(dict(kind='sound_queue_full',event_id=status['event_id']))

    def close(self):
        if self.closed: return
        try: self.jobs.put_nowait(None)
        except queue.Full:
            try:
                canceled=self.jobs.get_nowait()
                if canceled is not None: self._log(dict(kind='sound_canceled_on_close',event_id=canceled['event_id']))
            except queue.Empty: pass
            self.jobs.put_nowait(None)
        self.thread.join(timeout=1.)
        with self.write_lock:
            self.closed=True; self.file.close()
