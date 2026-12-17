"""Blinded human review persistence and edit audit trail (A3/A4/A8).

Reviewers see only the artisan code and flagged minutes—never the glasses condition.
Every add/delete/unusable edit is logged to `review_log.csv` and updates
`stitch_events.csv`, `minutes.csv`, `pauses.csv`, and `master_results.csv`.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from . import config, metrics, storage

REVIEW_LOG_COLS = ["code", "minute", "action", "time_s", "reviewer_code", "timestamp", "previous_value"]
STITCH_EVENT_COLS = ["code", "visit", "condition", "motif", "event_no", "time_s", "confidence", "tilt_dip", "hand_away", "source", "reviewed"]


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def load_review_session(run_dir: str | Path) -> Dict[str, Any]:
    """Loads events, minutes, and review log for a run while stripping `condition` for blinding."""
    rdir = Path(run_dir)
    ev_path = rdir / "stitch_events.csv"
    min_path = rdir / "minutes.csv"
    log_path = rdir / "review_log.csv"
    man_path = rdir / "run_manifest.json"

    if not ev_path.exists() or not min_path.exists():
        raise FileNotFoundError(f"Missing stitch_events.csv or minutes.csv in {rdir}")

    ev_df = pd.read_csv(ev_path, encoding="utf-8-sig")
    min_df = pd.read_csv(min_path, encoding="utf-8-sig")
    log_df = pd.read_csv(log_path, encoding="utf-8-sig") if log_path.exists() else pd.DataFrame(columns=REVIEW_LOG_COLS)

    code = ""
    video_path = ""
    if man_path.exists():
        try:
            import json
            man = json.loads(man_path.read_text(encoding="utf-8"))
            video_path = man.get("working_copy_path") or man.get("raw_path") or ""
            code = str(man.get("code") or "")
        except Exception:
            pass
    if not code and len(min_df) and "code" in min_df and pd.notna(min_df["code"].iloc[0]):
        code = str(min_df["code"].iloc[0])
    if not code and len(ev_df) and "code" in ev_df and pd.notna(ev_df["code"].iloc[0]):
        code = str(ev_df["code"].iloc[0])

    # Strip `condition` from blinded event view
    blind_events = ev_df.drop(columns=["condition"], errors="ignore").to_dict("records")
    minutes = min_df.to_dict("records")
    return {
        "run_dir": str(rdir),
        "code": code,
        "video_path": video_path,
        "events": blind_events,
        "minutes": minutes,
        "review_log": log_df.to_dict("records"),
    }


def apply_review_edit(
    run_dir: str | Path,
    action: str,
    minute: int,
    time_s: Optional[float] = None,
    reviewer_code: str = "REV1",
    previous_value: str = "",
) -> Dict[str, Any]:
    """Applies one reviewer action, logs it, and recomputes minutes, pauses, and master summary."""
    rdir = Path(run_dir)
    ev_path = rdir / "stitch_events.csv"
    min_path = rdir / "minutes.csv"
    log_path = rdir / "review_log.csv"
    pauses_path = rdir / "pauses.csv"

    ev_df = pd.read_csv(ev_path, encoding="utf-8-sig")
    min_df = pd.read_csv(min_path, encoding="utf-8-sig")
    log_df = pd.read_csv(log_path, encoding="utf-8-sig") if log_path.exists() else pd.DataFrame(columns=REVIEW_LOG_COLS)

    def _first_str(df: pd.DataFrame, col: str) -> str:
        if len(df) and col in df and pd.notna(df[col].iloc[0]):
            return str(df[col].iloc[0])
        return ""

    code = _first_str(ev_df, "code") or _first_str(min_df, "code")
    visit = _first_str(ev_df, "visit")
    cond = _first_str(ev_df, "condition")
    motif = _first_str(ev_df, "motif")

    if action == "add_event":
        if time_s is None:
            raise ValueError("time_s is required to add a stitch event.")
        new_row = {
            "code": code,
            "visit": visit,
            "condition": cond,
            "motif": motif,
            "event_no": len(ev_df) + 1,
            "time_s": round(float(time_s), 3),
            "confidence": 1.0,
            "tilt_dip": 0.0,
            "hand_away": True,
            "source": "reviewer",
            "reviewed": True,
        }
        ev_df = pd.concat([ev_df, pd.DataFrame([new_row])], ignore_index=True)
    elif action == "delete_event":
        if time_s is None:
            raise ValueError("time_s is required to delete a stitch event.")
        if len(ev_df):
            diffs = (ev_df["time_s"].astype(float) - float(time_s)).abs()
            nearest = int(diffs.idxmin())
            if float(diffs.loc[nearest]) <= 1.5:
                previous_value = previous_value or str(round(float(ev_df.loc[nearest, "time_s"]), 3))
                ev_df = ev_df.drop(index=nearest).reset_index(drop=True)
            else:
                raise ValueError(f"No stitch event found within 1.5s of {time_s:.2f}s.")
    elif action in ("mark_unusable", "mark_reviewed"):
        pass
    else:
        raise ValueError(f"Unknown review action: {action}")

    # Re-sort events and update reviewed flags for the minute
    if len(ev_df):
        ev_df = ev_df.sort_values("time_s").reset_index(drop=True)
        ev_df["event_no"] = range(1, len(ev_df) + 1)
        m0, m1 = (int(minute) - 1) * 60.0, int(minute) * 60.0
        in_min = (ev_df["time_s"].astype(float) >= m0) & (ev_df["time_s"].astype(float) < m1)
        ev_df.loc[in_min, "reviewed"] = True

    # Update minutes.csv counts & flags
    m_mask = min_df["minute"].astype(int) == int(minute)
    if m_mask.any():
        m0, m1 = (int(minute) - 1) * 60.0, int(minute) * 60.0
        cnt_m = int(((ev_df["time_s"].astype(float) >= m0) & (ev_df["time_s"].astype(float) < m1)).sum()) if len(ev_df) else 0
        min_df.loc[m_mask, "stitches"] = cnt_m
        min_df.loc[m_mask, "reviewed"] = True
        if action == "mark_unusable":
            min_df.loc[m_mask, "flagged"] = True
            min_df.loc[m_mask, "flag_reason"] = "unusable (marked by reviewer)"
        else:
            min_df.loc[m_mask, "flagged"] = False

    # Log immutable audit row
    log_row = {
        "code": code,
        "minute": int(minute),
        "action": action,
        "time_s": "" if time_s is None else round(float(time_s), 3),
        "reviewer_code": reviewer_code,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "previous_value": str(previous_value),
    }
    log_df = pd.concat([log_df, pd.DataFrame([log_row])], ignore_index=True)

    # Recompute pauses and summary metrics
    dur_est = float(len(min_df) * 60.0)
    ev_times = ev_df["time_s"].astype(float).tolist() if len(ev_df) else []
    summary, pauses_df, _ = metrics.compute_stitch_metrics(
        ev_times, dur_est, pause_median_mult=config.PAUSE_MEDIAN_MULT, min_pause_floor_sec=config.MIN_PAUSE_FLOOR_SEC, code=code
    )

    _atomic_csv(ev_df[STITCH_EVENT_COLS] if all(c in ev_df.columns for c in STITCH_EVENT_COLS) else ev_df, ev_path)
    _atomic_csv(min_df, min_path)
    _atomic_csv(log_df[REVIEW_LOG_COLS], log_path)
    _atomic_csv(pauses_df, pauses_path)

    man_path = rdir / "run_manifest.json"
    if man_path.exists():
        from .manifest import update_manifest_post_review
        update_manifest_post_review(man_path)

    # Update master_results.csv row matching this run_dir
    master = storage.read_master()
    if len(master) and "results_folder" in master.columns:
        hit = master["results_folder"].astype(str) == str(rdir)
        if hit.any():
            master.loc[hit, "stitches"] = summary["stitches"]
            master.loc[hit, "movement_cycles"] = summary["movement_cycles"]
            master.loc[hit, "active_pace"] = summary["active_pace_per_min"]
            master.loc[hit, "active_pace_per_min"] = summary["active_pace_per_min"]
            master.loc[hit, "overall_pace"] = summary["overall_pace_per_min"]
            master.loc[hit, "overall_pace_per_min"] = summary["overall_pace_per_min"]
            master.loc[hit, "active_pct"] = summary["active_pct"]
            master.loc[hit, "n_pauses"] = summary["n_pauses"]
            master.loc[hit, "pause_time_sec"] = summary["pause_time_sec"]
            master.loc[hit, "interval_median_s"] = summary["median_cycle_sec"]
            master.loc[hit, "interval_cv"] = summary["cycle_cv_pct"]
            tmp_m = config.MASTER_CSV.with_suffix(".tmp")
            master.to_csv(tmp_m, index=False, encoding="utf-8-sig")
            os.replace(tmp_m, config.MASTER_CSV)

    return {"summary": summary, "n_events": len(ev_df), "log_entry": log_row}
