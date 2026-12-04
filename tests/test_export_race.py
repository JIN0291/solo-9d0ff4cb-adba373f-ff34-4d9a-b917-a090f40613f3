"""Interleaving, versioning and write-failure tests for the async export fix.

These tests exercise the scenarios from the task specification:

* a slow export whose snapshot predates later training must not roll the
  session model back and its record step must match the file weights;
* a download already holding the old artifact keeps serving it after a new
  version is committed;
* generation / write failures explain the cause and preserve the last good
  record and file;
* a reset voids exports that have not finished and a later export works;
* threaded trains/downloads interleaved with a blocked export never corrupt
  state or artifacts;
* the job status API is session-scoped.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from app import model
from app import exporting
from app.app import create_app
from app.exporting import ExportManager


@pytest.fixture()
def app(tmp_path):
    return create_app(data_dir=str(tmp_path), secret_key="test-key")


@pytest.fixture()
def client(app):
    return app.test_client()


def sid_of(client) -> str:
    with client.session_transaction() as sess:
        if "sid" not in sess:
            sess["sid"] = uuid.uuid4().hex
        return sess["sid"]


def seeded_client(app, sid: str):
    """A new test client that shares ``sid`` with another client."""
    c = app.test_client()
    with c.session_transaction() as sess:
        sess["sid"] = sid
    return c


def wait_terminal(job, timeout: float = 20.0):
    assert job is not None, "job missing"
    job.done.wait(timeout=timeout)
    assert job.terminal, f"job {job.id[:8]} did not finish: {job.status}"
    return job


def wait_latest(app, sid: str, fmt: str, timeout: float = 20.0):
    mgr = app.extensions["export_manager"]
    deadline = time.time() + timeout
    job = None
    while time.time() < deadline:
        job = mgr.latest_for_fmt(sid, fmt)
        if job is not None and job.terminal:
            return job
        time.sleep(0.01)
    return wait_terminal(job, timeout=5)


@contextmanager
def gated_exporter(monkeypatch, fmt: str):
    """Replace the format exporter with a gate that blocks until released."""
    name = (
        "export_full_npz"
        if fmt == model.FORMAT_FULL
        else "export_tied_npz"
    )
    original = getattr(model, name)
    entered = threading.Event()
    release = threading.Event()

    def wrapper(params):
        entered.set()
        # Long enough to make a deadlocked test fail instead of hanging CI.
        release.wait(timeout=20)
        return original(params)

    monkeypatch.setattr(model, name, wrapper)
    try:
        yield SimpleNamespace(entered=entered, release=release)
    finally:
        release.set()


def npz_bytes(path) -> bytes:
    return path.read_bytes()


def test_async_export_record_step_matches_file_and_size_is_actual(app, client):
    client.post("/train")  # current step 1

    resp = client.post("/export", data={"fmt": model.FORMAT_FULL})
    assert resp.status_code == 302

    sid = sid_of(client)
    store = app.extensions["demo_store"]
    job = wait_latest(app, sid, model.FORMAT_FULL)
    assert job.status == "succeeded", job.error

    state = store.read(sid)
    meta = state["exported"][model.FORMAT_FULL]
    assert meta["step"] == 1
    assert meta["job_id"] == job.id
    artifact = store.session_dir(sid) / meta["file"]
    assert artifact.is_file()
    # The recorded size is the real on-disk size, not a guess.
    assert meta["bytes"] == artifact.stat().st_size
    assert meta["arrays"] == model.npz_sizes(artifact.read_bytes())

    # The weights inside the file are exactly the step-1 model.
    expected = model.train_step(model.initial_params())
    loaded, report = model.load_npz(artifact.read_bytes(), expected)
    assert report["loaded"] is True
    assert model.max_abs_diff(loaded, expected) == {
        "embed": 0.0,
        "head": 0.0,
        "bias": 0.0,
    }

    # The page records the same step and the actual byte count.
    body = client.get("/").get_data(as_text=True)
    assert "第 <strong>1</strong> 步权重" in body
    assert f"({meta['bytes']} B)" in body
    assert "后台导出" in body or "导出任务" in body
    # Job status badges must render their Chinese label (not an empty span).
    assert 'badge badge-succeeded">已完成</span>' in body
    assert f'data-job-id="{job.id}"' in body


def test_slow_export_snapshot_survives_later_training(app, client, monkeypatch):
    """Export started at step 1 but finishes after step 3 training.

    The old stale-full-state write could roll the model back; here the export
    only publishes its own snapshot record and never touches model state.
    """
    client.post("/train")  # step 1

    sid = sid_of(client)
    mgr = app.extensions["export_manager"]
    store = app.extensions["demo_store"]

    with gated_exporter(monkeypatch, model.FORMAT_FULL) as gate:
        job = mgr.start(sid, model.FORMAT_FULL)  # snapshot = step 1
        assert gate.entered.wait(5), "worker never entered the exporter"
        assert job.status in ("queued", "running")

        # Training advances twice while the export file is still generating.
        r1 = client.post("/train")
        r2 = client.post("/train")
        assert r1.status_code == r2.status_code == 302
        state_now = store.read(sid)
        assert state_now["step"] == 3

        gate.release.set()
        wait_terminal(job)
        ExportManager.wait_worker(job, timeout=10)

    assert job.status == "succeeded", job.error
    state = store.read(sid)
    # Current model was NOT rolled back.
    assert state["step"] == 3
    current = params_from_state_like(state)
    expected_current = model.train_steps(model.initial_params(), 3)
    assert model.max_abs_diff(current, expected_current) == {
        "embed": 0.0,
        "head": 0.0,
        "bias": 0.0,
    }

    # The committed export record points at the step-1 snapshot weights.
    meta = state["exported"][model.FORMAT_FULL]
    assert meta["step"] == 1
    artifact = store.session_dir(sid) / meta["file"]
    loaded, _ = model.load_npz(artifact.read_bytes(), model.initial_params())
    expected_snapshot = model.train_step(model.initial_params())
    assert model.max_abs_diff(loaded, expected_snapshot) == {
        "embed": 0.0,
        "head": 0.0,
        "bias": 0.0,
    }
    assert meta["bytes"] == artifact.stat().st_size

    body = client.get("/").get_data(as_text=True)
    assert "第 3 步" in body  # current model pill
    assert "第 <strong>1</strong> 步权重" in body  # export record


def test_held_download_keeps_old_version_after_new_export(app, client):
    sid = sid_of(client)
    mgr = app.extensions["export_manager"]
    store = app.extensions["demo_store"]

    job_v1 = mgr.run_now(sid, model.FORMAT_FULL)
    assert job_v1.status == "succeeded", job_v1.error
    meta_v1 = store.read(sid)["exported"][model.FORMAT_FULL]
    path_v1 = store.session_dir(sid) / meta_v1["file"]
    bytes_v1 = path_v1.read_bytes()

    # Open a download response and leave its body unconsumed (the view has
    # opened the immutable v1 artifact).
    held = client.get("/download?fmt=full_npz")
    assert held.status_code == 200
    assert held.headers["Content-Length"] == str(len(bytes_v1))

    # A new version is trained and exported while the first download is in
    # progress.
    client.post("/train")  # step 1
    job_v2 = mgr.run_now(sid, model.FORMAT_FULL)
    assert job_v2.status == "succeeded", job_v2.error
    meta_v2 = store.read(sid)["exported"][model.FORMAT_FULL]
    path_v2 = store.session_dir(sid) / meta_v2["file"]
    bytes_v2 = path_v2.read_bytes()
    assert bytes_v1 != bytes_v2  # weights changed after one SGD step

    # The held transfer must still deliver the original v1 bytes completely.
    assert held.get_data() == bytes_v1

    # A fresh fmt download now resolves to v2.
    fresh = client.get("/download?fmt=full_npz")
    assert fresh.status_code == 200
    assert fresh.data == bytes_v2

    # The v1 artifact remains reachable by its job id.
    pinned = client.get(f"/download?job={job_v1.id}")
    assert pinned.status_code == 200
    assert pinned.data == bytes_v1


def test_failed_generation_preserves_last_record_file_and_reason(
    app, client, monkeypatch
):
    sid = sid_of(client)
    mgr = app.extensions["export_manager"]
    store = app.extensions["demo_store"]

    good = mgr.run_now(sid, model.FORMAT_TIED)
    assert good.status == "succeeded", good.error
    meta_before = store.read(sid)["exported"][model.FORMAT_TIED]
    path_before = store.session_dir(sid) / meta_before["file"]
    sha_before = hashlib.sha256(path_before.read_bytes()).hexdigest()

    def boom(_params):
        raise RuntimeError("注入的导出失败：编码阶段炸了")

    monkeypatch.setattr(model, "export_tied_npz", boom)
    resp = client.post("/export", data={"fmt": model.FORMAT_TIED})
    assert resp.status_code == 302

    failed = wait_latest(app, sid, model.FORMAT_TIED)
    assert failed.status == "failed"
    assert "注入的导出失败" in (failed.error or "")

    # Restore the real exporter before rendering the page (index computes
    # preview sizes) and before the retry.
    monkeypatch.undo()

    state = store.read(sid)
    # Last successful record and file are untouched.
    assert state["exported"][model.FORMAT_TIED] == meta_before
    assert hashlib.sha256(path_before.read_bytes()).hexdigest() == sha_before
    assert state["last_export_error"] is not None
    assert "注入的导出失败" in state["last_export_error"]["reason"]

    # Download of the previous checkpoint still works.
    dl = client.get("/download?fmt=tied_npz")
    assert dl.status_code == 200
    assert dl.data == path_before.read_bytes()

    # The page explains the failure.
    body = client.get("/").get_data(as_text=True)
    assert "注入的导出失败" in body
    assert "上次成功导出的记录与 NPZ 文件保持不变" in body
    assert 'badge badge-failed">失败</span>' in body

    # No temp artifacts left behind.
    leftovers = [
        p.name
        for p in store.session_dir(sid).iterdir()
        if p.name.startswith(".") or p.name.endswith(".tmp.npz")
    ]
    assert leftovers == []

    # A retry with the healthy exporter succeeds and publishes a new record
    # while the old artifact stays available by job id.
    ok = client.post("/export", data={"fmt": model.FORMAT_TIED})
    assert ok.status_code == 302
    new_job = wait_latest(app, sid, model.FORMAT_TIED)
    assert new_job.status == "succeeded", new_job.error
    state2 = store.read(sid)
    assert state2["exported"][model.FORMAT_TIED]["job_id"] == new_job.id
    assert state2["last_export_error"] is None
    old_pinned = client.get(f"/download?job={good.id}")
    assert old_pinned.status_code == 200
    assert old_pinned.data == path_before.read_bytes()


def test_rename_write_failure_keeps_last_checkpoint(app, client, monkeypatch):
    sid = sid_of(client)
    mgr = app.extensions["export_manager"]
    store = app.extensions["demo_store"]

    good = mgr.run_now(sid, model.FORMAT_FULL)
    assert good.status == "succeeded", good.error
    meta_before = store.read(sid)["exported"][model.FORMAT_FULL]
    dir_path = store.session_dir(sid)
    path_before = dir_path / meta_before["file"]
    bytes_before = path_before.read_bytes()

    def failing_replace(src, dst, *args, **kwargs):
        raise OSError("simulated rename failure (ENOSPC-like)")

    # Patch only the artifact-publish rename indirection; the state store's
    # own atomic JSON writes keep using the real os.replace.
    monkeypatch.setattr(exporting, "_os_replace", failing_replace)
    client.post("/export", data={"fmt": model.FORMAT_FULL})
    job = wait_latest(app, sid, model.FORMAT_FULL)
    assert job.status == "failed"
    assert "simulated rename failure" in (job.error or "")

    monkeypatch.undo()
    ExportManager.wait_worker(job, timeout=10)

    state = store.read(sid)
    assert state["exported"][model.FORMAT_FULL] == meta_before
    assert path_before.read_bytes() == bytes_before

    dl = client.get("/download?fmt=full_npz")
    assert dl.status_code == 200
    assert dl.data == bytes_before

    # Only the previous good artifact remains in the session directory; the
    # failed temp file was cleaned up and no partial final file exists.
    names = sorted(p.name for p in dir_path.iterdir())
    assert names == [meta_before["file"]]


def test_fsync_write_failure_cleans_temp_and_keeps_record(app, client, monkeypatch):
    sid = sid_of(client)
    mgr = app.extensions["export_manager"]
    store = app.extensions["demo_store"]

    good = mgr.run_now(sid, model.FORMAT_FULL)
    assert good.status == "succeeded", good.error
    meta_before = store.read(sid)["exported"][model.FORMAT_FULL]
    dir_path = store.session_dir(sid)
    path_before = dir_path / meta_before["file"]
    sha_before = hashlib.sha256(path_before.read_bytes()).hexdigest()

    def failing_fsync(_fd):
        raise OSError("simulated fsync failure")

    monkeypatch.setattr(exporting, "_os_fsync", failing_fsync)
    client.post("/export", data={"fmt": model.FORMAT_FULL})
    job = wait_latest(app, sid, model.FORMAT_FULL)
    assert job.status == "failed"
    assert "simulated fsync failure" in (job.error or "")
    monkeypatch.undo()
    ExportManager.wait_worker(job, timeout=10)

    assert (dir_path / meta_before["file"]).read_bytes() == path_before.read_bytes()
    assert hashlib.sha256(path_before.read_bytes()).hexdigest() == sha_before
    assert store.read(sid)["exported"][model.FORMAT_FULL] == meta_before
    temps = list(dir_path.glob("*.tmp.npz")) + list(dir_path.glob(".*"))
    assert temps == []


def test_reset_voids_pending_export_and_later_export_works(app, client, monkeypatch):
    sid = sid_of(client)
    mgr = app.extensions["export_manager"]
    store = app.extensions["demo_store"]

    client.post("/train")  # step 1, so the pending snapshot is non-trivial

    with gated_exporter(monkeypatch, model.FORMAT_FULL) as gate:
        pending = mgr.start(sid, model.FORMAT_FULL)
        assert gate.entered.wait(5)

        # Reset while the export is still generating.
        resp = client.post("/reset")
        assert resp.status_code == 302

        # Cancellation is observed immediately at the job level.
        assert pending.done.wait(5)
        assert pending.status == "cancelled"
        gate.release.set()
        ExportManager.wait_worker(pending, timeout=10)

    state = store.read(sid)
    assert state["step"] == 0
    assert state["exported"] == {}
    assert state["export_epoch"] == 1
    # The reset wiped the artifact directory; the late worker must not have
    # republished anything.
    artifacts = list(store.session_dir(sid).glob("*.npz")) if store.session_dir(sid).exists() else []
    assert artifacts == []

    # The page is back to the fresh state and marks the old job voided.
    body = client.get("/").get_data(as_text=True)
    assert "第 0 步" in body
    assert "尚未导出" in body
    assert "已作废" in body

    # A brand-new export after reset commits against the new epoch.
    fresh = mgr.run_now(sid, model.FORMAT_FULL)
    assert fresh.status == "succeeded", fresh.error
    state2 = store.read(sid)
    assert state2["export_epoch"] == 1
    meta = state2["exported"][model.FORMAT_FULL]
    assert meta["step"] == 0
    assert (store.session_dir(sid) / meta["file"]).is_file()
    dl = client.get("/download?fmt=full_npz")
    assert dl.status_code == 200


def test_job_status_endpoint_is_session_scoped(app, client):
    sid = sid_of(client)
    client.post("/export", data={"fmt": model.FORMAT_TIED})
    listing = client.get("/export/jobs").get_json()
    assert listing is not None and listing["jobs"]
    job_id = listing["jobs"][-1]["job_id"]
    wait_latest(app, sid, model.FORMAT_TIED)

    resp = client.get(f"/export/job/{job_id}")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["job_id"] == job_id
    assert payload["fmt"] == model.FORMAT_TIED
    assert payload["status"] in ("succeeded", "failed", "cancelled")
    assert "status_label" in payload

    # Unknown id -> 404.
    assert client.get("/export/job/nope").status_code == 404

    # A different session must not see this job.
    other = app.test_client()
    other.get("/")
    assert other.get(f"/export/job/{job_id}").status_code == 404


def test_threaded_training_and_downloads_overlap_blocked_export(
    app, client, monkeypatch
):
    """Real threads sharing one sid via separate clients.

    The export is blocked inside generation while three trainer threads and a
    downloader thread run.  Afterwards the state must count every step and
    the export record must still describe its own snapshot.
    """
    sid = sid_of(client)
    mgr = app.extensions["export_manager"]
    store = app.extensions["demo_store"]

    v1 = mgr.run_now(sid, model.FORMAT_FULL)
    assert v1.status == "succeeded", v1.error
    for _ in range(2):
        client.post("/train")  # main session advances to step 2

    errors: list[BaseException] = []

    with gated_exporter(monkeypatch, model.FORMAT_FULL) as gate:
        job = mgr.start(sid, model.FORMAT_FULL)  # snapshot step 2
        assert gate.entered.wait(5)

        def trainer() -> None:
            try:
                c = seeded_client(app, sid)
                for _ in range(2):
                    r = c.post("/train")
                    assert r.status_code == 302
                    time.sleep(0.02)
            except BaseException as exc:  # collected and re-asserted
                errors.append(exc)

        def downloader() -> None:
            try:
                c = seeded_client(app, sid)
                for _ in range(8):
                    r = c.get("/download?fmt=full_npz")
                    assert r.status_code == 200
                    data = r.data
                    with np.load(io.BytesIO(data), allow_pickle=False) as z:
                        assert set(["embed", "head", "bias"]).issubset(set(z.files))
                        assert np.allclose(z["embed"].T, z["head"], atol=1e-7)
                    time.sleep(0.015)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=trainer) for _ in range(3)]
        threads.append(threading.Thread(target=downloader))
        for t in threads:
            t.start()
        time.sleep(0.35)  # overlap window while the exporter is gated
        gate.release.set()

        wait_terminal(job)
        ExportManager.wait_worker(job, timeout=10)
        for t in threads:
            t.join(timeout=15)

    assert errors == [], [repr(e) for e in errors]
    assert job.status == "succeeded", job.error

    state = store.read(sid)
    # 2 main steps + 3 trainers * 2 steps.
    assert state["step"] == 8

    meta = state["exported"][model.FORMAT_FULL]
    assert meta["job_id"] == job.id
    assert meta["step"] == 2  # the blocked export's snapshot, not step 8

    artifact = store.session_dir(sid) / meta["file"]
    loaded, _ = model.load_npz(artifact.read_bytes(), model.initial_params())
    expected_snapshot = model.train_steps(model.initial_params(), 2)
    assert model.max_abs_diff(loaded, expected_snapshot)["embed"] == 0.0

    current = params_from_state_like(state)
    expected_current = model.train_steps(model.initial_params(), 8)
    assert model.max_abs_diff(current, expected_current) == {
        "embed": 0.0,
        "head": 0.0,
        "bias": 0.0,
    }

    # Every artifact on disk is a readable NPZ with a consistent tie.
    for npz_path in store.session_dir(sid).glob("*.npz"):
        with np.load(npz_path, allow_pickle=False) as z:
            if "tied_weights" in z.files:
                assert z["tied_weights"].shape == (model.V, model.D)
            else:
                assert np.allclose(z["embed"].T, z["head"], atol=1e-7)


def params_from_state_like(state: dict):
    from app.app import params_from_state

    return params_from_state(state)


def test_legacy_state_without_epoch_is_migrated(app, client):
    sid = sid_of(client)
    store = app.extensions["demo_store"]
    # Simulate a state JSON written by the pre-fix build (no epoch/seq).
    p = model.initial_params()
    legacy = {
        "step": 0,
        "embed": p.embed.tolist(),
        "bias": p.bias.tolist(),
        "exported": {},
        "last_verify": None,
        "last_load": None,
        "created_at": 1.0,
    }
    (store.root / f"{sid}.json").write_text(
        json.dumps(legacy, ensure_ascii=False), encoding="utf-8"
    )

    body = client.get("/").get_data(as_text=True)
    assert "共享权重检查点验证" in body
    migrated = store.read(sid)
    assert migrated["export_epoch"] == 0
    assert migrated["export_seq"] == 0

    job = app.extensions["export_manager"].run_now(sid, model.FORMAT_FULL)
    assert job.status == "succeeded", job.error
    state = store.read(sid)
    assert state["export_epoch"] == 0
    assert state["exported"][model.FORMAT_FULL]["step"] == 0


def test_both_formats_async_export_then_verify_exact(app, client):
    sid = sid_of(client)
    for fmt in (model.FORMAT_FULL, model.FORMAT_TIED):
        client.post("/export", data={"fmt": fmt})
        job = wait_latest(app, sid, fmt)
        assert job.status == "succeeded", job.error
        r = client.post("/verify", data={"fmt": fmt})
        assert r.status_code == 302
        state = app.extensions["demo_store"].read(sid)
        result = state["last_verify"]
        assert result["ok"] is True, result.get("reason")
        assert result["exact_match_after_two_steps"] is True
        assert result["checkpoint_step"] == state["exported"][fmt]["step"]
