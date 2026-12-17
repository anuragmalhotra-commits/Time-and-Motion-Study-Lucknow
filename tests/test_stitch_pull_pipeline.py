"""End-to-end tests for intake, hoop tracking, stitch_pull, quality, review, eventmatch, and manifests."""
from pathlib import Path

import pandas as pd
import pytest

import cv_library
from tmbench import config, eventmatch, intake, manifest, quality, report, review, validation
from tmbench.engines.stitch_pull import StitchPullEngine, detect_stitches_from_tracking
from tmbench.synth import make_stitch_pull_video
from tmbench.tracking import track_session
from tmbench.video import Clip


def test_stitch_pull_on_synthetic_with_loose_cloth(tmp_path):
    vp = tmp_path / "hoop_loose.mp4"
    true_times = [2.5, 5.2, 8.0, 10.7, 13.5, 16.2]
    make_stitch_pull_video(vp, stitch_times=true_times, dur=19.0, loose_cloth=True)

    df = track_session(vp, use_hands=False)
    assert df["ring_found"].mean() > 0.85

    # Re-running detection from tracking DataFrame works without video decoding
    det = detect_stitches_from_tracking(df, fps=10.0)
    pred_times = [e["time_s"] for e in det["events"]]
    m = eventmatch.match_events(pred_times, true_times, tol_sec=0.5)
    assert m["recall"] >= 0.99
    assert m["precision"] >= 0.99
    assert m["median_abs_err_s"] <= 0.3

    # Full Engine.run path with cached tracking_df
    eng = StitchPullEngine()
    res = eng.run(Clip(str(vp), 0.0, 19.0), {"tracking_df": df, "use_hands": False})
    assert len(res.event_times) == len(true_times)


def test_intake_validation_and_working_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PRIVATE_KEYS_DIR", tmp_path / "keys")
    monkeypatch.setattr(config, "WORKING_COPIES_DIR", tmp_path / "working")

    vp = tmp_path / "raw_video.mp4"
    make_stitch_pull_video(vp, stitch_times=[6.0, 9.0, 12.0, 15.0], dur=22.0)

    # Refuses when required log-sheet fields are missing
    with pytest.raises(ValueError):
        intake.create_intake_record(
            vp, "Test Artisan", "Visit 1", "", "A", 0.0, 22.0, "ENUM1", build_copy=False
        )

    rec = intake.create_intake_record(
        vp, "Test Artisan", "Visit 1", "With glasses", "A",
        first_needle_s=0.0, final_knot_s=22.0, enumerator_code="E1", trim_sec=3.0, build_copy=True,
    )
    assert rec["code"] == "A01"
    assert Path(rec["working_copy_path"]).exists()
    assert rec["width"] == 480
    assert rec["raw_sha256"] == intake.sha256_file(vp)
    assert rec["task_start_s"] == 3.0 and rec["task_end_s"] == 19.0


def test_quality_review_manifest_and_report_verification(tmp_path, monkeypatch):
    res_dir = tmp_path / "results"
    monkeypatch.setattr(config, "RESULTS_DIR", res_dir)
    monkeypatch.setattr(config, "MASTER_CSV", res_dir / "master_results.csv")
    monkeypatch.setattr(config, "VALIDATION_DIR", res_dir / "validation")
    monkeypatch.setattr(config, "STUDY_SETTINGS_FILE", res_dir / "study_settings.json")
    monkeypatch.setattr(config, "PRIVATE_KEYS_DIR", tmp_path / "keys")
    monkeypatch.setattr(config, "WORKING_COPIES_DIR", tmp_path / "working")

    vp = tmp_path / "session_raw.mp4"
    true_times = [3.0, 6.0, 9.0, 12.0, 15.0]
    make_stitch_pull_video(vp, stitch_times=true_times, dur=18.0)

    out = cv_library.run_intake_and_stitch(
        vp, "Artisan One", "Visit 1", "Without glasses", "A",
        first_needle_s=0.0, final_knot_s=18.0, enumerator_code="E1",
        trim_sec=0.0, build_copy=True, engine_ids=["stitch_pull"],
    )
    rdir = Path(out["run_dir"])
    assert (rdir / "stitch_events.csv").exists()
    assert (rdir / "minutes.csv").exists()
    assert (rdir / "pauses.csv").exists()
    assert (rdir / "tracking.csv").exists()
    assert (rdir / "run_manifest.json").exists()

    # Manifest verification succeeds cleanly
    ok, errs = manifest.verify_manifest(rdir / "run_manifest.json")
    assert ok and errs == []

    # Blinded review session strips `condition`
    sess = review.load_review_session(rdir)
    assert sess["code"] == "A01"
    for ev in sess["events"]:
        assert "condition" not in ev

    # Reviewer adds a stitch event -> review_log.csv written, count increments, manifest updates cleanly
    before_n = len(sess["events"])
    edit_res = review.apply_review_edit(rdir, "add_event", minute=1, time_s=16.8, reviewer_code="REV1")
    assert edit_res["n_events"] == before_n + 1
    assert (rdir / "review_log.csv").exists()

    # Report verifies hashes cleanly after legitimate review
    rep = report.build_study_report(res_dir, res_dir / "report")
    assert Path(rep["chart_path"]).exists()

    # Tampering with stitch_events.csv outside review must fail loudly
    (rdir / "stitch_events.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        report.build_study_report(res_dir, res_dir / "report")


def test_eventmatch_and_validate_stitch_study():
    m = eventmatch.match_events([2.1, 5.0, 9.9], [2.0, 5.2, 8.0], tol_sec=0.5)
    assert m["found"] == 2
    assert m["missed"] == 1
    assert m["extra"] == 1

    tool_df = pd.DataFrame([
        {"code": "A01", "condition": "Without glasses", "active_pace": 18.0},
        {"code": "A01", "condition": "With glasses", "active_pace": 21.0},
    ])
    human_df = pd.DataFrame([
        {"code": "A01", "condition": "Without glasses", "active_pace": 18.5},
        {"code": "A01", "condition": "With glasses", "active_pace": 21.2},
    ])
    delta = eventmatch.per_artisan_change_check(tool_df, human_df)
    assert len(delta) == 1
    assert delta["error_in_change"].iloc[0] == pytest.approx(0.3, abs=0.05)

    res = validation.validate_stitch_study([
        {"code": "A01", "condition": "With glasses", "tool_times": [2.0, 5.0], "human_times": [2.1, 5.1], "flagged": False},
    ])
    assert res["stitch_recall"] == 1.0
    assert res["stitch_precision"] == 1.0


def test_quality_flags_missing_ring():
    df = pd.DataFrame({
        "time_s": [i * 0.1 for i in range(600)],
        "ring_found": [False] * 600,
        "needle_hand_found": [False] * 600,
        "whole_frame_motion_pct": [0.0] * 600,
    })
    mdf = quality.score_minutes(df, [], duration_sec=60.0, code="A01")
    assert len(mdf) == 1
    assert bool(mdf["flagged"].iloc[0]) is True
    assert "ring found" in mdf["flag_reason"].iloc[0]
