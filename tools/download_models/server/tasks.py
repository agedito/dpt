from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


class Status(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE    = "done"
    FAILED  = "failed"


@dataclass
class Job:
    id: str
    converter_id: str
    params: dict
    status: Status              = Status.PENDING
    logs: list[str]             = field(default_factory=list)
    output_files: list[str]     = field(default_factory=list)
    error: str | None           = None

    def log(self, line: str) -> None:
        self.logs.append(line)


_store: dict[str, Job] = {}
_lock  = threading.Lock()


def create(converter_id: str, params: dict) -> Job:
    job = Job(id=str(uuid.uuid4())[:8], converter_id=converter_id, params=params)
    with _lock:
        _store[job.id] = job
    return job


def get(job_id: str) -> Job | None:
    return _store.get(job_id)


def all_jobs() -> list[Job]:
    with _lock:
        return list(reversed(list(_store.values())))


def run(job: Job, convert_fn: Callable[[dict, Callable], list[str]]) -> None:
    """Execute convert_fn in a background thread."""
    def _worker():
        job.status = Status.RUNNING
        try:
            outputs = convert_fn(job.params, job.log)
            job.output_files = outputs or []
            job.status = Status.DONE
        except Exception as exc:
            job.error  = str(exc)
            job.log(f"ERROR  {exc}")
            job.status = Status.FAILED

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
