"""Job store: one SQLite table plus one folder per job (input file and result/)."""
import json
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path

STATES = ("queued", "running", "done", "failed")


class JobStore:
    def __init__(self, root):
        self.root = Path(root)
        (self.root / "jobs").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.root / "jobs.db", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("""create table if not exists jobs (
            id text primary key, created real, filename text, kind text, size integer,
            status text, stage text, progress real, error text, result text, started real, finished real)""")
        cols = {r["name"] for r in self._db.execute("pragma table_info(jobs)")}
        if "input" not in cols:  # databases from before zip uploads
            self._db.execute("alter table jobs add column input text")
        if "ground" not in cols:  # databases from before the ground option
            self._db.execute("alter table jobs add column ground text")
            self._db.execute("update jobs set ground = 'keep' where ground is null")
        self._db.commit()

    # -- folders
    def job_dir(self, job_id):
        return self.root / "jobs" / job_id

    def input_path(self, job_id):
        """The file to segment: the upload itself, or the model found inside an uploaded .zip."""
        row = self.get(job_id)
        if row.get("input"):
            return self.job_dir(job_id) / row["input"]
        return self.job_dir(job_id) / ("input" + Path(row["filename"]).suffix.lower())

    def result_dir(self, job_id):
        return self.job_dir(job_id) / "result"

    # -- rows
    def new_id(self):
        return uuid.uuid4().hex[:12]

    def create(self, job_id, filename, kind, size, input=None, ground="keep"):
        with self._lock:
            self._db.execute("insert into jobs (id, created, filename, kind, size, input, ground, status, stage, "
                             "progress) values (?, ?, ?, ?, ?, ?, ?, 'queued', 'queued', 0)",
                             (job_id, time.time(), filename, kind, size, input, ground))
            self._db.commit()

    def update(self, job_id, **fields):
        if "result" in fields and not isinstance(fields["result"], (str, type(None))):
            fields["result"] = json.dumps(fields["result"])
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._lock:
            self._db.execute(f"update jobs set {cols} where id = ?", (*fields.values(), job_id))
            self._db.commit()

    def get(self, job_id):
        with self._lock:
            row = self._db.execute("select * from jobs where id = ?", (job_id,)).fetchone()
        return self._public(row) if row else None

    def list(self, limit=100):
        with self._lock:
            rows = self._db.execute("select * from jobs order by created desc limit ?", (limit,)).fetchall()
        return [self._public(r) for r in rows]

    def next_queued(self):
        with self._lock:
            row = self._db.execute("select id from jobs where status = 'queued' order by created limit 1").fetchone()
        return row["id"] if row else None

    def requeue_running(self):
        """After a restart, jobs that were running start again from the beginning."""
        with self._lock:
            n = self._db.execute("update jobs set status = 'queued', stage = 'queued', progress = 0 "
                                 "where status = 'running'").rowcount
            self._db.commit()
        return n

    def delete(self, job_id):
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)
        with self._lock:
            self._db.execute("delete from jobs where id = ?", (job_id,))
            self._db.commit()

    def purge_older_than(self, days):
        cutoff = time.time() - days * 86400
        with self._lock:
            ids = [r["id"] for r in self._db.execute(
                "select id from jobs where created < ? and status in ('done', 'failed')", (cutoff,))]
        for i in ids:
            self.delete(i)
        return len(ids)

    @staticmethod
    def _public(row):
        d = dict(row)
        d["result"] = json.loads(d["result"]) if d.get("result") else None
        return d
