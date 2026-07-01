"""
Job store: holds all batch analysis jobs in memory (suitable for a single-process
HF Space; for multi-worker deployments, replace with Redis or a DB).

JobRunner: accepts a job + video paths, runs the BatchAnalyzer in a daemon
thread so the POST /api/analyze endpoint returns immediately with a job_id
and the client polls /api/jobs/{job_id} for progress and results.
"""
from __future__ import annotations

import threading
from pathlib import Path

from app.core.batch_analyzer import BatchAnalyzer
from app.core.config import settings
from app.core.job_models import Job, JobStatus
from app.core.logging_config import get_logger

logger = get_logger(__name__)

OUTPUT_DIR = "outputs"


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def add(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_all(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())


job_store = JobStore()


def run_job(job: Job, video_paths: dict[str, str]) -> None:
    """Run a batch analysis job in a background thread."""
    output_dir = str(Path(OUTPUT_DIR) / job.job_id)
    analyzer = BatchAnalyzer(job=job, video_paths=video_paths, output_dir=output_dir)
    try:
        analyzer.run()
    except Exception as e:
        logger.exception("Job %s failed at top level", job.job_id)
        job.status = JobStatus.ERROR
        job.error_message = str(e)


def submit_job(job: Job, video_paths: dict[str, str]) -> None:
    """Add job to the store and launch it in a daemon thread."""
    job_store.add(job)
    t = threading.Thread(target=run_job, args=(job, video_paths), daemon=True, name=f"job-{job.job_id[:8]}")
    t.start()
    logger.info("Submitted job %s", job.job_id)
