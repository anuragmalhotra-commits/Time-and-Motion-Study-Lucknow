"""Tests for overlapping chunk stitching, cancellation, batch partial-skipping, and validation CSV."""
import threading

import pandas as pd
import pytest

import cv_library
from tmbench import config, learning, pipeline
from tmbench.synth import make_video
from tmbench.video import Clip


def test_overlapping_chunks_preserve_boundary_cycles(tmp_path):
    vpath = tmp_path / "long_synth.mp4"
    # 130s @ 0.8 Hz -> > 90s threshold so pipeline runs overlapping 60s chunks
    true_cnt = make_video(vpath, hz=0.8, dur=130.0, pause=None, fps=15)
    chunks = pipeline._build_chunks(0.0, 130.0)
    assert len(chunks) >= 2
    assert chunks[1][0] < chunks[0][1]  # overlapping window

    clip = Clip(str(vpath), 0.0, 130.0)
    outs = pipeline.run_engines(clip, ["optical_flow"])
    o = outs[0]
    assert o["ok"]
    got = o["summary"]["movement_cycles"]
    assert abs(got - true_cnt) / true_cnt < 0.06


def test_run_engines_cancellation(tmp_path):
    vpath = tmp_path / "cancel_test.mp4"
    make_video(vpath, hz=1.0, dur=12.0, pause=None, fps=15)
    ev = threading.Event()
    ev.set()
    with pytest.raises(InterruptedError):
        pipeline.run_engines(Clip(str(vpath), 0.0, 12.0), ["optical_flow"], cancel_event=ev)


def test_batch_does_not_skip_partial_and_skips_full_duplicate(tmp_path, monkeypatch):
    res_dir = tmp_path / "results"
    vid_dir = tmp_path / "videos"
    vid_dir.mkdir(parents=True)
    monkeypatch.setattr(config, "RESULTS_DIR", res_dir)
    monkeypatch.setattr(config, "MASTER_CSV", res_dir / "master_results.csv")
    monkeypatch.setattr(config, "VALIDATION_DIR", res_dir / "validation")
    monkeypatch.setattr(config, "STUDY_SETTINGS_FILE", res_dir / "study_settings.json")
    monkeypatch.setattr(config, "VIDEO_DIR", vid_dir)

    vp = vid_dir / "LKO01_V1_G_A.mp4"
    make_video(vp, hz=1.0, dur=15.0, pause=(6.0, 8.0), fps=15)

    # First run only 0..8s (partial segment)
    cv_library.analyze_clip(vp, 0.0, 8.0, engine_ids=["optical_flow"], save_results=True)

    # Scan should report "Partly analysed" and batch must NOT skip it
    scan = cv_library.scan_batch_folder(vid_dir, engine_ids=["optical_flow"])
    assert scan[0]["status"] == "Partly analysed"

    b1 = cv_library.batch_analyze_folder(vid_dir, engine_ids=["optical_flow"], skip_existing=True)
    assert b1["processed"] == 1
    assert b1["skipped"] == 0

    # Second batch run with full segment + same settings MUST skip
    b2 = cv_library.batch_analyze_folder(vid_dir, engine_ids=["optical_flow"], skip_existing=True)
    assert b2["processed"] == 0
    assert b2["skipped"] == 1


def test_validate_manual_csv_runs_and_excludes_training_clips(tmp_path, monkeypatch):
    res_dir = tmp_path / "results"
    vid_dir = tmp_path / "videos"
    vid_dir.mkdir(parents=True)
    monkeypatch.setattr(config, "RESULTS_DIR", res_dir)
    monkeypatch.setattr(config, "MASTER_CSV", res_dir / "master_results.csv")
    monkeypatch.setattr(config, "VALIDATION_DIR", res_dir / "validation")
    monkeypatch.setattr(config, "STUDY_SETTINGS_FILE", res_dir / "study_settings.json")
    monkeypatch.setattr(config, "VIDEO_DIR", vid_dir)
    monkeypatch.setattr(learning, "LEARNING_DIR", res_dir / "learning")
    monkeypatch.setattr(learning, "REGISTRY_FILE", res_dir / "learning" / "ground_truth_registry.json")
    monkeypatch.setattr(learning, "REGISTRY_BACKUP", res_dir / "learning" / "ground_truth_registry.json.bak")
    (res_dir / "learning").mkdir(parents=True, exist_ok=True)
    learning.learner.write_registry([])

    vp = vid_dir / "LKO02_V1_G_A.mp4"
    make_video(vp, hz=1.0, dur=12.0, pause=(5.0, 7.0), fps=15)
    csv_path = tmp_path / "manual.csv"
    pd.DataFrame([{
        "clip_label": "Clip-1",
        "video_file": vp.name,
        "start_sec": 0,
        "end_sec": 12,
        "coder1_count": 10,
        "coder2_count": 10,
        "artisan_id": "LKO02",
        "condition": "With glasses",
    }]).to_csv(csv_path, index=False)

    out = cv_library.validate_manual_csv(csv_path, engine_ids=["optical_flow"])
    assert len(out["summary"]) == 1
    assert out["summary"][0]["EngineID"] == "optical_flow"
    assert out["summary"][0]["Clips"] == 1
    assert len(learning.learner.read_registry()) == 1
