"""Stitch-by-stitch event matching (Hungarian 1-to-1) and per-artisan condition-delta checks."""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def match_events(
    tool_times: Sequence[float],
    human_times: Sequence[float],
    tol_sec: float = 0.5,
) -> Dict[str, Any]:
    """Pairs tool stitch events with human reference marks one-to-one within `±tol_sec`.

    Uses optimal bipartite assignment (`linear_sum_assignment`) over absolute time
    differences, discarding any pair further apart than `tol_sec`.
    """
    t = np.sort(np.asarray(tool_times or [], dtype=float))
    h = np.sort(np.asarray(human_times or [], dtype=float))
    nt, nh = len(t), len(h)

    if nt == 0 or nh == 0:
        return {
            "found": 0,
            "missed": nh,
            "extra": nt,
            "precision": 1.0 if nt == 0 and nh == 0 else 0.0,
            "recall": 1.0 if nt == 0 and nh == 0 else 0.0,
            "timing_errors_s": [],
            "median_abs_err_s": np.nan,
            "mean_abs_err_s": np.nan,
            "matched_pairs": [],
        }

    BIG = 1e6
    cost = np.abs(t[:, None] - h[None, :])
    masked = np.where(cost <= float(tol_sec), cost, BIG)
    ri, ci = linear_sum_assignment(masked)

    matched_pairs = []
    signed_errs = []
    for r, c in zip(ri, ci, strict=True):
        if masked[r, c] < BIG * 0.5:
            matched_pairs.append((float(t[r]), float(h[c])))
            signed_errs.append(float(t[r] - h[c]))

    found = len(matched_pairs)
    missed = nh - found
    extra = nt - found
    abs_errs = np.abs(signed_errs) if signed_errs else np.array([], dtype=float)

    return {
        "found": found,
        "missed": missed,
        "extra": extra,
        "precision": round(found / nt, 4) if nt else 0.0,
        "recall": round(found / nh, 4) if nh else 0.0,
        "timing_errors_s": [round(e, 3) for e in signed_errs],
        "median_abs_err_s": round(float(np.median(abs_errs)), 3) if len(abs_errs) else np.nan,
        "mean_abs_err_s": round(float(np.mean(abs_errs)), 3) if len(abs_errs) else np.nan,
        "matched_pairs": matched_pairs,
    }


def per_artisan_change_check(tool_df: pd.DataFrame, human_df: pd.DataFrame) -> pd.DataFrame:
    """Compares tool vs human `With glasses minus Without glasses` active pace change per artisan.

    Both DataFrames require columns: `code`, `condition`, `active_pace`.
    """
    rows = []
    codes = sorted(set(tool_df["code"].astype(str)) & set(human_df["code"].astype(str)))
    for code in codes:
        t_sub = tool_df[tool_df["code"].astype(str) == code]
        h_sub = human_df[human_df["code"].astype(str) == code]

        def _delta(df: pd.DataFrame) -> float:
            wg = df[df["condition"].astype(str).str.lower().str.contains("with") & ~df["condition"].astype(str).str.lower().str.contains("without")]["active_pace"].mean()
            ng = df[df["condition"].astype(str).str.lower().str.contains("without")]["active_pace"].mean()
            return float(wg - ng) if (pd.notna(wg) and pd.notna(ng)) else np.nan

        td = _delta(t_sub)
        hd = _delta(h_sub)
        if pd.notna(td) and pd.notna(hd):
            rows.append({
                "code": code,
                "tool_with_minus_without": round(td, 2),
                "human_with_minus_without": round(hd, 2),
                "error_in_change": round(td - hd, 2),
            })
    return pd.DataFrame(rows)
