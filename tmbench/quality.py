"""Per-minute quality scoring and flagging for stitch-pull review."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import config


def score_minutes(
    tracking_df: pd.DataFrame,
    stitch_events: List[dict],
    duration_sec: float,
    code: str = "",
    cutoffs: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Scores each 1-minute segment and flags doubtful minutes with explicit reasons."""
    th = {**config.QUALITY_FLAG_CUTOFFS, **(cutoffs or {})}
    dur = max(0.1, float(duration_sec))
    n_mins = max(1, int(np.ceil(dur / 60.0)))

    t_arr = tracking_df["time_s"].to_numpy(dtype=float) if len(tracking_df) else np.zeros(0, dtype=float)
    ring_arr = tracking_df["ring_found"].to_numpy(dtype=bool) if "ring_found" in tracking_df else np.zeros(len(t_arr), bool)
    hand_arr = tracking_df["needle_hand_found"].to_numpy(dtype=bool) if "needle_hand_found" in tracking_df else np.zeros(len(t_arr), bool)
    shake_arr = (tracking_df["whole_frame_motion_pct"].to_numpy(dtype=float) > 55.0) if "whole_frame_motion_pct" in tracking_df else np.zeros(len(t_arr), bool)

    session_hands_active = bool(len(hand_arr) and (hand_arr.mean() * 100.0) > 5.0)
    ev_times = sorted(float(e["time_s"]) for e in stitch_events)
    all_gaps = np.diff(ev_times) if len(ev_times) > 1 else np.array([], dtype=float)
    med_gap = float(np.median(all_gaps)) if len(all_gaps) else 2.5

    rows = []
    for m in range(1, n_mins + 1):
        m0 = (m - 1) * 60.0
        m1 = min(dur, m * 60.0)
        span = max(0.1, m1 - m0)

        f_mask = (t_arr >= m0) & (t_arr < m1 if m < n_mins else t_arr <= m1)
        ring_pct = float(ring_arr[f_mask].mean() * 100.0) if f_mask.any() else 0.0
        hand_pct = float(hand_arr[f_mask].mean() * 100.0) if (f_mask.any() and session_hands_active) else (100.0 if not session_hands_active else 0.0)
        shake_pct = float(shake_arr[f_mask].mean() * 100.0) if f_mask.any() else 0.0

        m_events = [e for e in stitch_events if m0 <= float(e["time_s"]) < (m1 if m < n_mins else m1 + 1e-6)]
        n_st = len(m_events)
        mean_conf = float(np.mean([float(e.get("confidence", 0.5)) for e in m_events])) if n_st else 0.0

        m_times = sorted(float(e["time_s"]) for e in m_events)
        m_gaps = np.diff(m_times) if len(m_times) > 1 else np.array([], dtype=float)
        burst_cnt = int(np.sum(m_gaps < (0.40 * med_gap))) if len(m_gaps) else 0
        pause_time_m = float(np.sum(m_gaps[m_gaps > max(config.MIN_PAUSE_FLOOR_SEC, config.PAUSE_MEDIAN_MULT * med_gap)])) if len(m_gaps) else 0.0
        active_s = max(0.0, span - pause_time_m)

        reasons = []
        if ring_pct < float(th["ring_found_min_pct"]):
            reasons.append(f"ring found {ring_pct:.0f}%")
        if session_hands_active and hand_pct < float(th["hand_found_min_pct"]):
            reasons.append(f"hand visible {hand_pct:.0f}%")
        if n_st > 0 and mean_conf < float(th["mean_conf_min"]):
            reasons.append(f"low confidence {mean_conf:.2f}")
        if burst_cnt > int(th["burst_max_count"]):
            reasons.append(f"{burst_cnt} rapid burst gaps")
        if shake_pct > 15.0:
            reasons.append(f"camera motion {shake_pct:.0f}%")

        # Composite 0-100 score
        conf_term = mean_conf * 100.0 if n_st > 0 else 50.0
        q_score = max(0.0, min(100.0, 0.45 * ring_pct + 0.25 * hand_pct + 0.30 * conf_term - 5.0 * burst_cnt))

        rows.append({
            "code": code,
            "minute": m,
            "stitches": n_st,
            "active_s": round(active_s, 1),
            "ring_found_pct": round(ring_pct, 1),
            "hand_found_pct": round(hand_pct, 1) if session_hands_active else np.nan,
            "quality_score": round(q_score, 1),
            "flagged": bool(len(reasons) > 0),
            "flag_reason": "; ".join(reasons),
            "reviewed": False,
        })

    return pd.DataFrame(rows, columns=[
        "code", "minute", "stitches", "active_s", "ring_found_pct",
        "hand_found_pct", "quality_score", "flagged", "flag_reason", "reviewed",
    ])
