"""Tests for headless CLI and scripted Tkinter desktop window behavior."""
import subprocess
import sys
from pathlib import Path

import pure_engine_app
from tmbench import config
from tmbench.synth import make_video


def test_parse_time_input():
    assert pure_engine_app.parse_time_input("90") == 90.0
    assert pure_engine_app.parse_time_input("1:30") == 90.0
    assert pure_engine_app.parse_time_input("1:02:03") == 3723.0
    assert pure_engine_app.format_time_mmss(90) == "1:30"


def test_cli_clip_and_batch_synthetic(tmp_path):
    vdir = tmp_path / "videos"
    rdir = tmp_path / "results"
    vdir.mkdir()
    vp = vdir / "LKO05_V1_NG_A.mp4"
    make_video(vp, hz=1.0, dur=10.0, pause=(4.0, 6.0), fps=15)

    env = dict(**__import__("os").environ)
    env["INSIGHT_VIDEO_DIR"] = str(vdir)
    env["INSIGHT_RESULTS_DIR"] = str(rdir)

    p_clip = subprocess.run(
        [sys.executable, "pure_engine_app.py", "--clip", str(vp), "--engines", "optical_flow"],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env, capture_output=True, text=True, timeout=60,
    )
    assert p_clip.returncode == 0, p_clip.stderr
    assert "Saved run to:" in p_clip.stdout

    p_batch = subprocess.run(
        [sys.executable, "pure_engine_app.py", "--batch", str(vdir), "--engines", "optical_flow"],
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
    make_video(vp, hz=1.0, dur=10.0, pause=(4.0, 6.0), fps=15)

    monkeypatch.setattr(config, "VIDEO_DIR", vdir)
    monkeypatch.setattr(config, "RESULTS_DIR", rdir)
    monkeypatch.setattr(config, "MASTER_CSV", rdir / "master_results.csv")
    monkeypatch.setattr(config, "STUDY_SETTINGS_FILE", rdir / "study_settings.json")

    app = pure_engine_app.InSightEngineApp()
    try:
        app.update()
        # Session details not present in unlabelled_clip.mp4 -> Run button must stay disabled
        assert str(app.run_btn.cget("state")) == "disabled"
        assert app.cond_var.get() == ""
        assert app.motif_var.get() == ""
        assert app.visit_var.get() == ""

        # Confirm session details -> Run enables; invalid segment must NOT stick _busy=True
        app.cond_var.set("Without glasses")
        app.motif_var.set("A")
        app.visit_var.set("Visit 1")
        app.update()
        assert str(app.run_btn.cget("state")) == "normal"

        # Invalid segment range (Start > End) handled cleanly without locking _busy
        monkeypatch.setattr(pure_engine_app.messagebox, "showwarning", lambda *a, **k: None)
        app.start_var.set("5:00")
        app.end_var.set("1:00")
        app._start_clip_analysis()
        assert app._busy is False
        assert str(app.run_btn.cget("state")) == "normal"

        # Supervisor mode fields must start blank (no pre-filled 27 or 120)
        assert app.man_start_var.get() == ""
        assert app.man_end_var.get() == ""
        assert app.man_count_var.get() == ""
    finally:
        app.destroy()
