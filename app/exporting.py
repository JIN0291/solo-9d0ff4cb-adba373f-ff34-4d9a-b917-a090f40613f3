"""Asynchronous, versioned, atomic NPZ export pipeline.

The export feature is split into a small job manager plus a filesystem
publisher so that the web layer stays thin and the concurrency guarantees
are testable directly.

Guarantees delivered here
--------------------------
* **Snapshot at submission.**  ``ExportManager.start`` captures the
  committed ``(step, embed, bias)`` of the session when the export is
  requested.  The worker generates the NPZ from that snapshot and never
  writes model fields back into the session state, so training that finishes
  while the file is being generated cannot roll the model back to the
  export's step.
* **Record matches the file.**  The committed metadata ``step`` is the
  snapshot step and the metadata ``bytes`` / per-array sizes are measured
  from the actual published file (which is additionally read back and
  checked against the snapshot weights before the record is committed).
* **Atomic publication with immutable versions.**  Bytes are written to a
  temp file in the same directory, fsynced, validated and renamed with
  ``os.replace`` to a unique ``<fmt>-seq<N>-<job>.npz`` artifact.  A
  failure at any point leaves the previous successful artifact and its
  record untouched; temp files are cleaned up.
* **In-flight downloads keep the old version.**  Every published artifact
  has a unique name and is never overwritten or deleted by a newer export.
  A download that resolved the old record keeps streaming that exact inode.
* **Failures are reported and the last good record survives.**  A failed
  job carries a user-readable reason; the failure is also recorded on the
  session (epoch-checked) while ``state["exported"][fmt]`` keeps pointing
  at the last successful meta/file.
* **Reset invalidates pending work.**  A reset bumps the session epoch and
  cancels every active job.  The commit path refuses jobs whose epoch no
  longer matches, and any artifact they published is removed.  Jobs that
  were already complete remain as immutable history.
* **Monotonic records.**  For a given session/format only the highest
  submission sequence commits as the current record, so a late-finishing
  older job cannot supersede a newer successful export.

The demo runs a single gunicorn worker with several threads; all shared
structures are guarded by locks and the state store serializes its
read-modify-write critical sections.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from . import model

# Indirections so fault-injection tests can break only the artifact publish
# syscalls without touching the state store's own atomic writes.
_os_replace = os.replace
_os_fsync = os.fsync


# Job lifecycle states.  ``cancelled`` is terminal and wins over a late
# worker transition (a reset happened).
STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"
TERMINAL_STATUSES = {STATUS_SUCCEEDED, STATUS_FAILED, STATUS_CANCELLED}
ACTIVE_STATUSES = {STATUS_QUEUED, STATUS_RUNNING}

_STATUS_LABELS = {
    STATUS_QUEUED: "排队中",
    STATUS_RUNNING: "生成中",
    STATUS_SUCCEEDED: "已完成",
    STATUS_FAILED: "失败",
    STATUS_CANCELLED: "已作废",
}


class ExportError(RuntimeError):
    """An export failed for a reason that can be shown to the user."""


class ExportSnapshot(NamedTuple):
    epoch: int
    seq: int
    step: int
    embed: np.ndarray
    bias: np.ndarray


def status_label(status: str) -> str:
    return _STATUS_LABELS.get(status, status)


def explain_error(exc: BaseException) -> str:
    """Turn an export exception into a concise Chinese user-facing reason."""
    if isinstance(exc, ExportError):
        return str(exc)
    if isinstance(exc, OSError):
        return (
            f"写入 NPZ 文件失败（{type(exc).__name__}: {exc}）。"
            "上次成功导出的记录与文件已保留，可重试。"
        )
    if isinstance(exc, (ValueError, KeyError, zipfile.BadZipFile)):
        return f"生成或校验 NPZ 失败（{type(exc).__name__}）：{exc}"
    return f"导出失败（{type(exc).__name__}）：{exc}；上次成功的记录与文件已保留。"


def atomic_publish(
    session_dir: Path,
    job: "ExportJob",
    raw: bytes,
) -> tuple[Path, int, dict[str, int], str]:
    """Write ``raw`` to a temp file, validate it and atomically publish it.

    Returns ``(final_path, actual_size, array_sizes, sha256)``.  On any
    failure the temporary file is removed and no final path is created at
    the unique target name.
    """
    session_dir.mkdir(parents=True, exist_ok=True)

    # Reject bytes that are not even a readable ZIP/NPZ before touching disk.
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            bad = zf.testzip()
            if bad is not None:
                raise ExportError(f"NPZ 压缩条目损坏：{bad}")
    except zipfile.BadZipFile as exc:
        raise ExportError(f"生成的 NPZ 不是有效的压缩文件：{exc}") from exc

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{job.fmt}-{job.id[:8]}-",
        suffix=".tmp.npz",
        dir=session_dir,
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            _os_fsync(fh.fileno())

        # Measure the arrays from the bytes that were actually written.
        array_sizes = model.npz_sizes(tmp.read_bytes())

        final = session_dir / f"{job.fmt}-seq{job.seq:04d}-{job.id[:8]}.npz"
        # Unique target name: os.replace never overwrites a previous version
        # because every job has its own seq/id.
        _os_replace(tmp, final)

        actual_size = final.stat().st_size
        digest = hashlib.sha256(final.read_bytes()).hexdigest()
        return final, actual_size, array_sizes, digest
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


@dataclass
class ExportJob:
    id: str
    sid: str
    fmt: str
    seq: int
    epoch: int
    step: int
    embed: np.ndarray
    bias: np.ndarray
    created_at: float

    status: str = STATUS_QUEUED
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    file: str | None = None
    bytes: int | None = None
    arrays: dict[str, int] | None = None
    sha256: str | None = None
    version: int | None = None
    superseded: bool = False
    meta: dict[str, Any] | None = None
    done: threading.Event = None  # type: ignore[assignment]
    worker_done: threading.Event = None  # type: ignore[assignment]
    cancelled: bool = False

    def __post_init__(self) -> None:
        if self.done is None:
            self.done = threading.Event()
        if self.worker_done is None:
            self.worker_done = threading.Event()
        self._lock = threading.Lock()

    @property
    def terminal(self) -> bool:
        with self._lock:
            return self.status in TERMINAL_STATUSES

    def transition(self, status: str, **changes: Any) -> None:
        """Move to ``status``; a prior cancellation always wins."""
        with self._lock:
            if self.status == STATUS_CANCELLED and status != STATUS_CANCELLED:
                # Reset won the race; keep the terminal cancelled state and
                # only make sure waiters are released.
                self.done.set()
                return
            self.status = status
            for key, value in changes.items():
                setattr(self, key, value)
            if status in TERMINAL_STATUSES:
                if self.finished_at is None:
                    self.finished_at = time.time()
                self.done.set()

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "job_id": self.id,
                "sid": self.sid,
                "fmt": self.fmt,
                "seq": self.seq,
                "epoch": self.epoch,
                "status": self.status,
                "status_label": status_label(self.status),
                "step": self.step,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "error": self.error,
                "file": self.file,
                "bytes": self.bytes,
                "arrays": self.arrays,
                "sha256": self.sha256,
                "version": self.version,
                "superseded": self.superseded,
            }


class ExportManager:
    """Owns the in-process job registry and runs export workers."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self._jobs: dict[str, ExportJob] = {}
        self._registry_lock = threading.RLock()
        self._workers: set[threading.Thread] = set()

    # -- job creation / lookup -------------------------------------------

    def _new_job(self, sid: str, fmt: str) -> ExportJob:
        snap = self.store.begin_export(sid)
        return ExportJob(
            id=uuid.uuid4().hex,
            sid=sid,
            fmt=fmt,
            seq=snap.seq,
            epoch=snap.epoch,
            step=snap.step,
            embed=snap.embed,
            bias=snap.bias,
            created_at=time.time(),
        )

    def start(self, sid: str, fmt: str) -> ExportJob:
        """Submit an export and run it on a daemon worker thread."""
        job = self._new_job(sid, fmt)
        with self._registry_lock:
            self._jobs[job.id] = job
        worker = threading.Thread(
            target=self._run_worker,
            args=(job,),
            name=f"npz-export-{fmt}-{job.id[:8]}",
            daemon=True,
        )
        with self._registry_lock:
            self._workers.add(worker)
        worker.start()
        return job

    def run_now(self, sid: str, fmt: str) -> ExportJob:
        """Run the export pipeline in the calling thread (verify fallback)."""
        job = self._new_job(sid, fmt)
        with self._registry_lock:
            self._jobs[job.id] = job
        self._execute(job)
        return job

    def get(self, sid: str, job_id: str) -> ExportJob | None:
        with self._registry_lock:
            job = self._jobs.get(job_id)
        if job is None or job.sid != sid:
            return None
        return job

    def jobs_for(self, sid: str) -> list[ExportJob]:
        with self._registry_lock:
            return [job for job in self._jobs.values() if job.sid == sid]

    def latest_for_fmt(self, sid: str, fmt: str) -> ExportJob | None:
        jobs = [job for job in self.jobs_for(sid) if job.fmt == fmt]
        return max(jobs, key=lambda job: job.created_at, default=None)

    def latest_active(self, sid: str, fmt: str) -> ExportJob | None:
        jobs = [
            job
            for job in self.jobs_for(sid)
            if job.fmt == fmt and not job.terminal
        ]
        return max(jobs, key=lambda job: job.created_at, default=None)

    @staticmethod
    def wait(job: ExportJob, timeout: float = 30.0) -> ExportJob:
        job.done.wait(timeout=timeout)
        return job

    @staticmethod
    def wait_worker(job: ExportJob, timeout: float = 30.0) -> ExportJob:
        """Wait until the worker thread has fully exited (even after cancel)."""
        job.worker_done.wait(timeout=timeout)
        return job

    def cancel_session(self, sid: str, reason: str | None = None) -> None:
        """Mark every unfinished job of a session as cancelled.

        The worker threads are not forcibly killed (they may be inside a
        NumPy call or a blocked injected hook), but the epoch/commit checks
        guarantee their results are never published after the reset.
        """
        message = reason or "会话已重置，重置前尚未完成的导出已作废。"
        for job in self.jobs_for(sid):
            if not job.terminal:
                job.cancelled = True
                job.transition(STATUS_CANCELLED, error=message)

    # -- execution --------------------------------------------------------

    def _run_worker(self, job: ExportJob) -> None:
        try:
            self._execute(job)
        except Exception as exc:  # defensive: _execute handles everything
            job.transition(STATUS_FAILED, error=explain_error(exc))
        finally:
            job.worker_done.set()
            with self._registry_lock:
                self._workers.discard(threading.current_thread())

    def _execute(self, job: ExportJob) -> None:
        job.transition(STATUS_RUNNING, started_at=time.time())

        # Fast boundary check for a reset that already happened.
        if job.cancelled or self.store.epoch_of(job.sid) != job.epoch:
            job.transition(
                STATUS_CANCELLED,
                error="会话已重置，该导出在完成前已作废。",
            )
            return

        try:
            # Build the model strictly from the submission snapshot.  head is
            # always derived from the single shared tensor.
            params = model.Params(
                job.embed,
                job.embed.T.copy(),
                job.bias,
            )
            # Attribute lookup on the model module keeps monkeypatching
            # (e.g. fault injection in tests) effective.
            if job.fmt == model.FORMAT_TIED:
                raw = model.export_tied_npz(params)
            elif job.fmt == model.FORMAT_FULL:
                raw = model.export_full_npz(params)
            else:
                raise ExportError(f"未知导出格式：{job.fmt}")
            if not isinstance(raw, (bytes, bytearray)):
                raise ExportError("导出函数没有返回 NPZ 字节数据")
            raw = bytes(raw)

            session_dir = self.store.exports_root / job.sid
            final, actual_size, array_sizes, digest = atomic_publish(
                session_dir, job, raw
            )

            # Read the published file back and prove its weights are exactly
            # the submitted snapshot before anything is recorded as current.
            self._validate_published(final, params)

            meta: dict[str, Any] = {
                "format": job.fmt,
                "job_id": job.id,
                "version": job.seq,
                "seq": job.seq,
                "step": job.step,
                "bytes": actual_size,
                "arrays": array_sizes,
                "sha256": digest,
                "exported_at": time.time(),
                "file": final.name,
            }

            outcome = self.store.commit_export(
                sid=job.sid,
                fmt=job.fmt,
                meta=meta,
                expected_epoch=job.epoch,
            )
            if outcome == "void":
                # Reset landed while the job was publishing: drop the
                # orphaned artifact and report the job as voided.
                self._unlink_quiet(final)
                job.transition(
                    STATUS_CANCELLED,
                    error="导出写入期间会话被重置，该导出已作废。",
                    file=final.name,
                    bytes=actual_size,
                )
                return
            if outcome == "stale":
                # A newer export of the same format already committed.  Keep
                # this immutable artifact (it is reachable via its job id) but
                # do not make its record the current one.
                job.meta = meta
                job.file = final.name
                job.bytes = actual_size
                job.arrays = array_sizes
                job.sha256 = digest
                job.version = job.seq
                job.superseded = True
                job.transition(STATUS_SUCCEEDED)
                return

            # outcome == "committed"
            job.meta = meta
            job.file = final.name
            job.bytes = actual_size
            job.arrays = array_sizes
            job.sha256 = digest
            job.version = job.seq
            job.transition(STATUS_SUCCEEDED)
        except Exception as exc:
            reason = explain_error(exc)
            # Only persist the failure banner when this is still the newest
            # attempt for the format and the session has not been reset.
            newest = self.latest_for_fmt(job.sid, job.fmt)
            if newest is job and not job.cancelled:
                try:
                    self.store.record_export_error(
                        sid=job.sid,
                        fmt=job.fmt,
                        job_id=job.id,
                        seq=job.seq,
                        reason=reason,
                        expected_epoch=job.epoch,
                    )
                except Exception:
                    # Recording the banner must never mask the job failure.
                    pass
            job.transition(STATUS_FAILED, error=reason)

    @staticmethod
    def _validate_published(final: Path, params: model.Params) -> None:
        raw = final.read_bytes()
        loaded, report = model.load_npz(raw, params)
        if loaded is None:
            raise ExportError(
                f"导出文件回读校验失败，未发布记录：{report.get('reason')}"
            )
        diff = model.max_abs_diff(loaded, params)
        if max(diff.values()) != 0.0:
            raise ExportError(
                "导出文件中的权重与提交时快照不一致"
                f"（最大差 {max(diff.values()):.6g}），未发布记录。"
            )

    @staticmethod
    def _unlink_quiet(path: Path) -> None:
        try:
            path.unlink()
        except OSError:
            pass
