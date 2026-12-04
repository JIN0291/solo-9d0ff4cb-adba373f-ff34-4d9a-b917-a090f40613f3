"""Flask UI for the shared-weight checkpoint verification demo."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
    has_request_context,
)

from . import model
from .exporting import ExportManager, ExportJob, ExportSnapshot, status_label
from .model import (
    STEPS,
    V,
    D,
    FORMAT_FULL,
    FORMAT_TIED,
    Params,
    checkpoint_info,
    load_npz,
    max_abs_diff,
    max_diff_value,
    train_step,
    train_steps,
    merged_embed_gradient,
    batch_gradients,
)

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
EXPORT_FORMATS = (FORMAT_FULL, FORMAT_TIED)

_DOWNLOAD_NAMES = {
    FORMAT_FULL: "checkpoint-full.npz",
    FORMAT_TIED: "checkpoint-tied.npz",
}
_FORMAT_LABELS = {
    FORMAT_FULL: "全量 NPZ（旧脚本可逐数组读取）",
    FORMAT_TIED: "共享权重 NPZ（仅一份共享数组 + 绑定关系）",
}


class StateStore:
    """Tiny per-session JSON store with atomic writes.

    The demo is intentionally single-container / single-process; a process
    lock plus atomic ``os.replace`` keeps concurrent requests consistent.
    Every read-modify-write helper takes the lock for the whole critical
    section so a background export commit can never clobber a concurrent
    training update (the lost-update that used to roll the model back).
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.exports_root = root / "exports"
        # ``exports`` is the historical attribute name; keep it as an alias.
        self.exports = self.exports_root
        self.exports_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, sid: str) -> Path:
        return self.root / f"{sid}.json"

    def _read_locked(self, sid: str) -> dict[str, Any]:
        path = self._path(sid)
        if not path.exists():
            state = self._fresh()
            self._write_locked(sid, state)
            return state
        with path.open("r", encoding="utf-8") as fh:
            state = json.load(fh)
        # Migrate state written by the pre-export-versioning build (e.g. a
        # persisted Docker volume) so epoch/seq-driven UI and checks work.
        if "export_epoch" not in state or "export_seq" not in state:
            state.setdefault("export_epoch", 0)
            state.setdefault("export_seq", 0)
            state.setdefault("last_export_error", None)
            self._write_locked(sid, state)
        return state

    def _write_locked(self, sid: str, state: dict[str, Any]) -> None:
        path = self._path(sid)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)

    def read(self, sid: str) -> dict[str, Any]:
        with self._lock:
            return self._read_locked(sid)

    def write(self, sid: str, state: dict[str, Any]) -> None:
        with self._lock:
            self._write_locked(sid, state)

    def update(
        self, sid: str, mutate: Callable[[dict[str, Any]], Any]
    ) -> tuple[dict[str, Any], Any]:
        """Read-modify-write ``state`` atomically; return ``(state, result)``."""
        with self._lock:
            state = self._read_locked(sid)
            result = mutate(state)
            self._write_locked(sid, state)
            return state, result

    def _fresh(self, epoch: int = 0) -> dict[str, Any]:
        p = model.initial_params()
        return {
            "step": 0,
            "embed": p.embed.tolist(),
            "bias": p.bias.tolist(),
            "exported": {},
            "export_seq": 0,
            "export_epoch": epoch,
            "last_export_error": None,
            "last_verify": None,
            "last_load": None,
            "created_at": time.time(),
        }

    def reset(self, sid: str) -> dict[str, Any]:
        """Wipe session state and artifacts, bumping the export epoch."""
        with self._lock:
            old_epoch = 0
            path = self._path(sid)
            if path.exists():
                try:
                    with path.open("r", encoding="utf-8") as fh:
                        old = json.load(fh)
                    old_epoch = int(old.get("export_epoch", 0))
                except (OSError, json.JSONDecodeError):
                    old_epoch = 0

            # Versioned per-session artifact directory (new layout).
            shutil.rmtree(self.exports / sid, ignore_errors=True)
            # Flat files from the pre-versioning layout, if any linger.
            for stale in self.exports.glob(f"{sid}-*.npz"):
                try:
                    stale.unlink()
                except FileNotFoundError:
                    pass

            state = self._fresh(epoch=old_epoch + 1)
            self._write_locked(sid, state)
            return state

    def session_dir(self, sid: str) -> Path:
        return self.exports / sid

    def export_path(self, sid: str, fmt: str) -> Path:
        """Legacy helper: the old flat checkpoint path (kept for compatibility)."""
        return self.exports / f"{sid}-{fmt}.npz"

    def epoch_of(self, sid: str) -> int:
        with self._lock:
            path = self._path(sid)
            if not path.exists():
                return 0
            try:
                with path.open("r", encoding="utf-8") as fh:
                    return int(json.load(fh).get("export_epoch", 0))
            except (OSError, json.JSONDecodeError):
                return 0

    def begin_export(self, sid: str) -> ExportSnapshot:
        """Atomically assign the next export sequence and snapshot weights."""
        with self._lock:
            state = self._read_locked(sid)
            epoch = int(state.get("export_epoch", 0))
            seq = int(state.get("export_seq", 0)) + 1
            state["export_seq"] = seq
            self._write_locked(sid, state)
            embed = np.asarray(state["embed"], dtype=np.float64).copy()
            bias = np.asarray(state["bias"], dtype=np.float64).copy()
            return ExportSnapshot(
                epoch=epoch,
                seq=seq,
                step=int(state.get("step", 0)),
                embed=embed,
                bias=bias,
            )

    def commit_export(
        self,
        sid: str,
        fmt: str,
        meta: dict[str, Any],
        expected_epoch: int,
    ) -> str:
        """Publish export metadata surgically.

        Returns ``"committed"``, ``"stale"`` (a newer seq already current for
        this format) or ``"void"`` (the session was reset).  Model fields in
        the state are never touched here, so training updates are preserved.
        """
        with self._lock:
            state = self._read_locked(sid)
            if int(state.get("export_epoch", 0)) != expected_epoch:
                return "void"
            current = state.setdefault("exported", {}).get(fmt)
            if isinstance(current, dict) and int(current.get("version", 0)) > int(
                meta.get("version", 0)
            ):
                return "stale"
            state.setdefault("exported", {})[fmt] = meta
            state["last_export_error"] = None
            self._write_locked(sid, state)
            return "committed"

    def record_export_error(
        self,
        sid: str,
        fmt: str,
        job_id: str,
        seq: int,
        reason: str,
        expected_epoch: int,
    ) -> bool:
        with self._lock:
            state = self._read_locked(sid)
            if int(state.get("export_epoch", 0)) != expected_epoch:
                return False
            state["last_export_error"] = {
                "fmt": fmt,
                "job_id": job_id,
                "seq": seq,
                "reason": reason,
                "at": time.time(),
            }
            self._write_locked(sid, state)
            return True


# Re-exported for convenience / compatibility with older call sites.
__all__ = ["create_app", "app", "StateStore", "ExportManager", "ExportJob"]


def params_from_state(state: dict[str, Any]) -> Params:
    embed = np.asarray(state["embed"], dtype=np.float64)
    bias = np.asarray(state["bias"], dtype=np.float64)
    if embed.shape != (V, D) or bias.shape != (V, D):
        raise ValueError("会话状态损坏：参数形状不符")
    return Params(embed, embed.T.copy(), bias)


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    return f"{n / 1024:.1f} KiB"


def _fmt_ts(ts: float | None) -> str:
    if not ts:
        return ""
    return time.strftime("%H:%M:%S", time.localtime(float(ts)))


def create_app(data_dir: str | None = None, secret_key: str | None = None) -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = (
        secret_key
        or os.environ.get("FLASK_SECRET_KEY")
        or "dev-only-change-me"
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 512 * 1024
    app.jinja_env.filters["bytes_fmt"] = _fmt_bytes
    app.jinja_env.filters["ts_fmt"] = _fmt_ts

    root = Path(data_dir or os.environ.get("DATA_DIR", "/tmp/shared-weight-demo"))
    store = StateStore(root)
    manager = ExportManager(store)
    app.extensions["demo_store"] = store
    app.extensions["export_manager"] = manager

    def sid() -> str:
        if "sid" not in session:
            session["sid"] = uuid.uuid4().hex
        return session["sid"]

    def get_state() -> dict[str, Any]:
        return store.read(sid())

    @app.context_processor
    def inject_helpers() -> dict[str, Any]:
        # Error pages render too, outside a session-bearing request; don't
        # create state for them.
        if not has_request_context() or "sid" not in session:
            return {"fmt_bytes": _fmt_bytes}
        return {
            "fmt_bytes": _fmt_bytes,
            "state": get_state(),
        }

    @app.get("/")
    def index() -> str:
        state = get_state()
        p = params_from_state(state)
        jobs = sorted(manager.jobs_for(sid()), key=lambda j: j.created_at)
        return render_template(
            "index.html",
            params=p,
            step=state["step"],
            info=checkpoint_info(p),
            tied_deviation=float(np.max(np.abs(p.head - p.embed.T))),
            last_verify=state.get("last_verify"),
            last_load=state.get("last_load"),
            exported=state.get("exported", {}),
            export_jobs=jobs,
            job_status_label=status_label,
        )

    @app.get("/healthz")
    def healthz() -> tuple[str, int]:
        return "ok", 200

    @app.post("/reset")
    def reset() -> Any:
        current_sid = sid()
        # Cancel in-memory jobs first; the epoch bump + directory wipe in
        # store.reset then make any late publication impossible.
        manager.cancel_session(current_sid)
        store.reset(current_sid)
        flash("已恢复到初始参数；重置前未完成的导出已作废，历史导出文件已清理。", "ok")
        return redirect(url_for("index"))

    @app.post("/train")
    def train() -> Any:
        def mutate(state: dict[str, Any]) -> int:
            p = params_from_state(state)
            p = train_step(p)
            state["step"] = int(state.get("step", 0)) + 1
            state["embed"] = p.embed.tolist()
            state["bias"] = p.bias.tolist()
            return int(state["step"])

        _state, step = store.update(sid(), mutate)
        flash(f"已训练 1 步，当前第 {step} 步。", "ok")
        return redirect(url_for("index"))

    @app.post("/export")
    def export() -> Any:
        fmt = request.form.get("fmt", FORMAT_FULL)
        if fmt not in EXPORT_FORMATS:
            flash("未知导出格式。", "err")
            return redirect(url_for("index"))
        job = manager.start(sid(), fmt)
        flash(
            f"已开始后台导出{_FORMAT_LABELS[fmt]}（任务 #{job.seq}，快照第 "
            f"{job.step} 步）。生成期间可继续训练或下载上一份检查点；"
            "完成后页面记录的步数与文件内权重一致，大小以实际 NPZ 为准。",
            "ok",
        )
        return redirect(url_for("index") + "#exports")

    @app.get("/export/job/<job_id>")
    def export_job_status(job_id: str) -> Any:
        job = manager.get(sid(), job_id)
        if job is None:
            return jsonify({"error": "导出任务不存在或不属于当前会话"}), 404
        return jsonify(job.to_dict())

    @app.get("/export/jobs")
    def export_jobs() -> Any:
        jobs = sorted(manager.jobs_for(sid()), key=lambda j: j.created_at)
        return jsonify({"jobs": [job.to_dict() for job in jobs]})

    def _resolved_download(job_id: str | None, fmt: str) -> tuple[Path, str, ExportJob | None]:
        """Resolve the exact artifact a download must stream.

        A ``job`` id pins a specific immutable version (used by the job
        list and by tests); ``fmt`` resolves the session's current committed
        record.  The returned path is never mutated or replaced by later
        exports, so an already-started transfer keeps the old bytes.
        """
        current_sid = sid()
        if job_id:
            job = manager.get(current_sid, job_id)
            if job is None or job.status != "succeeded" or not job.file:
                raise _DownloadUnavailable("指定的导出版本不存在或未成功完成。")
            path = store.session_dir(current_sid) / job.file
            return path, job.fmt, job

        if fmt not in EXPORT_FORMATS:
            raise _DownloadUnavailable("未知导出格式。")

        state = get_state()
        meta = state.get("exported", {}).get(fmt)
        if meta is None:
            # Simple first-export flow (e.g. the classic button sequence):
            # the job may still be finishing; wait for it briefly instead of
            # sending a spurious "please export".  When a previous record
            # exists we never wait, so a slow new export cannot delay the
            # download of the last good checkpoint.
            job = manager.latest_active(current_sid, fmt) or manager.latest_for_fmt(
                current_sid, fmt
            )
            if job is not None and not job.done.is_set():
                manager.wait(job, timeout=20.0)
                state = get_state()
                meta = state.get("exported", {}).get(fmt)
            if meta is None and job is not None and job.status == "failed":
                raise _DownloadUnavailable(f"最近一次导出失败：{job.error or '未知原因'}")
        if meta is None:
            raise _DownloadUnavailable("请先导出检查点。")
        path = store.session_dir(current_sid) / str(meta["file"])
        return path, fmt, None

    @app.get("/download")
    def download() -> Any:
        fmt = request.args.get("fmt", FORMAT_FULL)
        job_id = request.args.get("job")
        try:
            path, resolved_fmt, _job = _resolved_download(job_id, fmt)
        except _DownloadUnavailable as exc:
            flash(str(exc), "err")
            return redirect(url_for("index"))
        if not path.is_file():
            flash("检查点文件缺失或已被清理，请重新导出。", "err")
            return redirect(url_for("index"))
        return send_file(
            path,
            as_attachment=True,
            download_name=_DOWNLOAD_NAMES.get(resolved_fmt, "checkpoint.npz"),
            mimetype="application/octet-stream",
        )

    def _wait_for_committed_export(
        current_sid: str, fmt: str, timeout: float = 30.0
    ) -> dict[str, Any] | None:
        """Return the current committed meta for ``fmt``, waiting for a job."""
        state = store.read(current_sid)
        meta = state.get("exported", {}).get(fmt)
        if meta is not None:
            return meta
        job = manager.latest_active(current_sid, fmt)
        if job is not None:
            manager.wait(job, timeout=timeout)
            state = store.read(current_sid)
            meta = state.get("exported", {}).get(fmt)
        return meta

    def _verify(fmt: str) -> dict[str, Any]:
        """Load the exported checkpoint, then compare the next two SGD steps.

        Branch A starts from the checkpoint as re-loaded from disk.  Branch B
        (continuous training) starts from the current in-memory model.  Both
        use the same fixed samples and LR.  When the checkpoint was exported
        at the current step (the intended demo flow) the branches start equal
        and should stay bit-identical; if training happened after the export,
        the differences show how far the file has drifted.
        """
        current_sid = sid()
        state = store.read(current_sid)
        current_params = params_from_state(state)

        meta = _wait_for_committed_export(current_sid, fmt)
        if meta is None:
            # No export record at all: run one synchronously from the current
            # model so the verify button keeps its one-click behaviour.
            job = manager.run_now(current_sid, fmt)
            if job.status != "succeeded" or job.meta is None:
                result: dict[str, Any] = {
                    "fmt": fmt,
                    "created_at": time.time(),
                    "ok": False,
                    "reason": job.error or "导出失败",
                    "current_kept": True,
                }
                store.update(
                    current_sid,
                    lambda st: st.__setitem__("last_verify", _jsonable(result)),
                )
                return _jsonable(result)
            meta = job.meta
            state = store.read(current_sid)

        path = store.session_dir(current_sid) / str(meta["file"])
        if not path.is_file():
            # Artifact vanished (external cleanup): re-export once.
            job = manager.run_now(current_sid, fmt)
            if job.status != "succeeded" or job.meta is None:
                result = {
                    "fmt": fmt,
                    "created_at": time.time(),
                    "ok": False,
                    "reason": job.error or "检查点文件缺失且重新导出失败",
                    "current_kept": True,
                }
                store.update(
                    current_sid,
                    lambda st: st.__setitem__("last_verify", _jsonable(result)),
                )
                return _jsonable(result)
            meta = job.meta
            path = store.session_dir(current_sid) / str(meta["file"])
        raw = path.read_bytes()

        loaded, load_report = load_npz(raw, current_params)
        result = {
            "fmt": fmt,
            "created_at": time.time(),
            "checkpoint_bytes": int(meta.get("bytes", len(raw))),
            # Prove the round-trip starts from this exact exported file and
            # that the recorded step is the step of the weights inside it.
            "checkpoint_step": int(meta["step"]),
            "checkpoint_file": meta.get("file"),
            "checkpoint_job_id": meta.get("job_id"),
            "checkpoint_sha256": meta.get("sha256"),
            "arrays": meta.get("arrays") or model.npz_sizes(raw),
            "load_report": load_report,
            "steps": STEPS,
        }
        if loaded is None:
            result["ok"] = False
            result["reason"] = load_report.get("reason") or "加载失败"
            result["current_kept"] = True
            store.update(
                current_sid,
                lambda st: st.__setitem__("last_verify", _jsonable(result)),
            )
            return _jsonable(result)

        # The loaded model must equal the checkpointed model before training.
        initial_diff = max_abs_diff(loaded, current_params)
        loaded_after = train_steps(loaded, STEPS)
        continuous_after = train_steps(current_params, STEPS)

        diff = max_abs_diff(loaded_after, continuous_after)
        tie_dev_loaded = float(np.max(np.abs(loaded_after.head - loaded_after.embed.T)))
        tie_dev_cont = float(
            np.max(np.abs(continuous_after.head - continuous_after.embed.T))
        )
        independent_delta = float(
            np.max(np.abs(loaded_after.bias - loaded_after.embed))
        )
        movement = max_abs_diff(current_params, continuous_after)
        grads = batch_gradients(current_params)
        merged = merged_embed_gradient(grads)

        result.update(
            {
                "ok": True,
                "loaded": load_report,
                "max_roundtrip_diff": max_diff_value(initial_diff),
                "initial_roundtrip_diff": initial_diff,
                "after_two_steps_diff": diff,
                "max_after_two_steps_diff": max_diff_value(diff),
                "exact_match_after_two_steps": max_diff_value(diff) == 0.0,
                "tied_recheck": {
                    "loaded_max_deviation": tie_dev_loaded,
                    "continuous_max_deviation": tie_dev_cont,
                },
                "independent_divergence_after_two_steps": independent_delta,
                "training_movement": movement,
                "gradient_summary": {
                    "embed_norm": float(np.linalg.norm(grads["embed"])),
                    "head_norm": float(np.linalg.norm(grads["head"])),
                    "merged_norm": float(np.linalg.norm(merged)),
                },
            }
        )
        store.update(
            current_sid,
            lambda st: st.__setitem__("last_verify", _jsonable(result)),
        )
        return _jsonable(result)

    @app.post("/verify")
    def verify() -> Any:
        fmt = request.form.get("fmt", FORMAT_FULL)
        if fmt not in EXPORT_FORMATS:
            flash("未知格式。", "err")
            return redirect(url_for("index"))
        result = _verify(fmt)
        if result.get("ok") and result.get("exact_match_after_two_steps"):
            flash(
                "加载后续训 2 步与连续训练 2 步权重完全一致（差异 0）。",
                "ok",
            )
        elif result.get("ok"):
            flash(
                "加载成功，但检查点与当前模型不同步：两步后最大差异 "
                f"{result['max_after_two_steps_diff']:.3g}（导出时在第 "
                f"{result['checkpoint_step']} 步）。",
                "err",
            )
        else:
            flash(f"检查点被拒绝：{result.get('reason')}", "err")
        return redirect(url_for("index"))

    @app.post("/load")
    def load_upload() -> Any:
        current_sid = sid()
        state = store.read(current_sid)
        current_params = params_from_state(state)
        upload = request.files.get("checkpoint")
        result: dict[str, Any] = {"created_at": time.time()}
        if not upload or upload.filename == "":
            flash("请选择要加载的 NPZ 文件。", "err")
            return redirect(url_for("index"))
        raw = upload.read()
        # Only the size and the original name are surfaced; the filename is
        # never used to build a path on disk.
        result["filename"] = Path(upload.filename).name[:120]
        result["bytes"] = len(raw)
        if len(raw) > MAX_UPLOAD_BYTES:
            result.update({"loaded": False, "reason": "文件超过 2 MiB 上限"})
            store.update(
                current_sid,
                lambda st: st.__setitem__("last_load", _jsonable(result)),
            )
            flash(result["reason"], "err")
            return redirect(url_for("index"))

        loaded, report = load_npz(raw, current_params)
        result["report"] = report
        if loaded is None:
            result["loaded"] = False
            result["reason"] = report.get("reason") or "加载失败"
            result["current_kept"] = True
            store.update(
                current_sid,
                lambda st: st.__setitem__("last_load", _jsonable(result)),
            )
            flash(
                "加载被拒绝，已保留当前模型。" + (report.get("reason") or ""),
                "err",
            )
            return redirect(url_for("index"))

        changed = max_abs_diff(current_params, loaded)
        result.update({"loaded": True, "changed": changed})

        def apply_loaded(st: dict[str, Any]) -> None:
            st["embed"] = loaded.embed.tolist()
            st["bias"] = loaded.bias.tolist()
            st["last_load"] = _jsonable(result)

        store.update(current_sid, apply_loaded)
        if report.get("format") == FORMAT_TIED:
            flash(
                "已加载共享权重检查点：embed 与 head 由同一数组派生的绑定关系恢复。",
                "ok",
            )
        else:
            flash("已加载全量检查点：embed/head 转置关系已验证一致。", "ok")
        return redirect(url_for("index"))

    @app.errorhandler(413)
    def too_large(_err: Any) -> Any:
        flash("上传文件过大（上限 2 MiB）。", "err")
        return redirect(url_for("index"))

    return app


class _DownloadUnavailable(Exception):
    """Raised internally when a download cannot be resolved."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
