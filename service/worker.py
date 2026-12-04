"""One background thread that owns the GPU model and runs queued jobs one at a time."""
import threading
import time
import traceback


class Worker(threading.Thread):
    def __init__(self, store, segmenter_factory, keep_days=14, poll=1.0):
        super().__init__(daemon=True, name="segkit-worker")
        self.store = store
        self.factory = segmenter_factory
        self.keep_days = keep_days
        self.poll = poll
        self.segmenter = None
        self.state = "starting"  # starting -> loading model -> ready / failed
        self.error = None
        self.current = None
        self._stop = threading.Event()
        self._wake = threading.Event()

    def wake(self):
        self._wake.set()

    def stop(self):
        self._stop.set()
        self._wake.set()

    def run(self):
        self.state = "loading model"
        try:
            self.segmenter = self.factory()
            self.state = "ready"
        except Exception:  # noqa: BLE001
            self.state, self.error = "failed", traceback.format_exc(limit=3)
            return
        last_purge = 0.0
        while not self._stop.is_set():
            if time.time() - last_purge > 86400:
                self.store.purge_older_than(self.keep_days)
                last_purge = time.time()
            job_id = self.store.next_queued()
            if job_id is None:
                self._wake.wait(self.poll)
                self._wake.clear()
                continue
            self._run_job(job_id)

    def _run_job(self, job_id):
        store = self.store
        self.current = job_id
        store.update(job_id, status="running", stage="starting", progress=0.0, started=time.time(), error=None)

        def progress(stage, frac):
            store.update(job_id, stage=stage, progress=round(float(frac), 3))

        try:
            row = store.get(job_id)
            summary = self.segmenter.segment_file(store.input_path(job_id), store.result_dir(job_id),
                                                  progress=progress, kind=row["kind"],
                                                  ground=row["ground"] or "keep")
            files = sorted(p.name for p in store.result_dir(job_id).iterdir() if p.is_file())
            store.update(job_id, status="done", stage="done", progress=1.0, finished=time.time(),
                         result={**summary, "files": files})
        except Exception as e:  # noqa: BLE001
            store.update(job_id, status="failed", stage="failed", finished=time.time(),
                         error=f"{type(e).__name__}: {e}\n" + traceback.format_exc(limit=4))
        finally:
            self.current = None
