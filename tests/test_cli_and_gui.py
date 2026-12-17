"""Tests for headless CLI and scripted Tkinter desktop window behavior."""
import os
import subprocess
import sys
from pathlib import Path

import pure_engine_app
from tmbench import config
from tmbench.synth import make_stitch_pull_video


def test_parse_time_input():
    assert pure_engine_app.parse_time_input("90") == 90.0
    assert pure_engine_app.parse_time_input("1:30") == 90.0
    assert pure_engine_app.parse_time_input("1:02:03") == 3723.0
    assert pure_engine_app.format_time_mmss(90) == "1:30"


def test_cli_clip_and_batch_synthetic(tmp_path):
    vdir = tmp_path / "videos"
    rdir = tmp_path / "results"
    vdir.mkdir()
    vp = vdir / "A01_V1_NG_A.mp4"
    make_stitch_pull_video(vp, stitch_times=[2.5, 5.5, 8.5], dur=11.0)

    env = dict(os.environ)
    env["INSIGHT_VIDEO_DIR"] = str(vdir)
    env["INSIGHT_RESULTS_DIR"] = str(rdir)
    env["INSIGHT_KEYS_DIR"] = str(tmp_path / "keys")
    env["INSIGHT_WORKING_DIR"] = str(tmp_path / "working")

    p_clip = subprocess.run(
        [sys.executable, "pure_engine_app.py", "--clip", str(vp), "--engines", "stitch_pull"],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env, capture_output=True, text=True, timeout=60,
    )
    assert p_clip.returncode == 0, p_clip.stderr
    assert "Saved run to:" in p_clip.stdout

    p_batch = subprocess.run(
        [sys.executable, "pure_engine_app.py", "--batch", str(vdir), "--engines", "stitch_pull"],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env, capture_output=True, text=True, timeout=60,
    )
    assert p_batch.returncode == 0, p_batch.stderr
    assert "Skipped: 1" in p_batch.stdout


def test_gui_window_scripted_validation_and_session_guard(tmp_path, monkeypatch):
    vdir = tmp_path / "videos"
    rdir = tmp_path / "results"
    vdir.mkdir()
    vp = vdir / "unlabelled_clip.mp4"
    make_stitch_pull_video(vp, stitch_times=[2.5, 5.5, 8.5], dur=11.0)

    monkeypatch.setattr(config, "VIDEO_DIR", vdir)
    monkeypatch.setattr(config, "RESULTS_DIR", rdir)
    monkeypatch.setattr(config, "MASTER_CSV", rdir / "master_results.csv")
    monkeypatch.setattr(config, "STUDY_SETTINGS_FILE", rdir / "study_settings.json")
    monkeypatch.setattr(config, "PRIVATE_KEYS_DIR", tmp_path / "keys")
    monkeypatch.setattr(config, "WORKING_COPIES_DIR", tmp_path / "working")

    app = pure_engine_app.InSightEngineApp()
    try:
        app.update()
        assert "NOT VALIDATED" in app.title()
        assert str(app.run_btn.cget("state")) == "disabled"
        assert app.cond_var.get() == ""
        assert app.motif_var.get() == "Flower Motif"
        assert app.visit_var.get() == ""

        app.cond_var.set("Without glasses")
        app.visit_var.set("Visit 1")
        app.update()
        assert str(app.run_btn.cget("state")) == "normal"

        monkeypatch.setattr(pure_engine_app.messagebox, "showwarning", lambda *a, **k: None)
        app.start_var.set("5:00")
        app.end_var.set("1:00")
        app._start_clip_analysis()
        assert app._busy is False
        assert str(app.run_btn.cget("state")) == "normal"
    finally:
        app.destroy()
