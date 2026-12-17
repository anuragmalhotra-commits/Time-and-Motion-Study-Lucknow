"""Stitch-Pull Detection Engine (Hoop Ring Tilt + Needle Hand Confirmation).

Detects each embroidery stitch once at its thread pull (sharp dip in hoop tilt ratio
`minor / major` paired with the needle hand moving away from the ring and returning),
falling back to needle-hand path cycles when the hoop is clamped to an `adda` frame.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .. import config
from ..metrics import compute_stitch_metrics
from ..tracking import track_session
from .base import Engine, EngineResult, Setting, report


def _robust_z_signal(arr: np.ndarray, valid_mask: np.ndarray, sigma: float) -> np.ndarray:
    """Smooths a 1D signal and returns clipped robust z-scores centered on its median."""
    smoothed = gaussian_filter1d(arr, sigma=sigma)
    ref = smoothed[valid_mask] if valid_mask.any() else smoothed
    med = float(np.median(ref))
    scale = 1.4826 * float(np.median(np.abs(ref - med))) + 1e-6
    return np.clip((smoothed - med) / scale, -2.0, 4.0)


def detect_stitches_from_tracking(
    df: pd.DataFrame,
    fps: float = config.STITCH_FPS,
    min_gap_sec: float = 1.5,
    tilt_prominence: float = 0.08,
    smooth_sec: float = 0.20,
    hand_away_thresh: float = 0.85,
    require_hand_confirm: bool = True,
    fallback_mode: str = "auto",
    pull_prominence: float = 0.85,
) -> Dict[str, Any]:
    """Detects thread-pull stitch events from an already-computed tracking DataFrame."""
    T = len(df)
    if T < 5:
        return {
            "events": [],
            "cum_counts": np.zeros(T, dtype=float),
            "confidence_series": np.zeros(T, dtype=float),
            "tip_signal": np.zeros(T, dtype=float),
            "method_used": "Stitch Pull (too few frames)",
            "warnings": ["Video segment too short for stitch detection."],
        }

    times = df["time_s"].to_numpy(dtype=float)
    ring_found = df["ring_found"].to_numpy(dtype=bool)
    ring_pct = float(ring_found.mean() * 100.0)
    hand_found = df["needle_hand_found"].to_numpy(dtype=bool) if "needle_hand_found" in df else np.zeros(T, bool)
    hand_pct = float(hand_found.mean() * 100.0)

    # 1. Build tilt dip signal interpolated over brief losses
    tilt_s = df["tilt"].interpolate(limit=max(2, int(round(1.0 * fps))), limit_area="inside")
    valid_tilt = tilt_s.notna().to_numpy()
    tilt_med = float(tilt_s.median()) if valid_tilt.any() else 1.0
    tilt_vals = tilt_s.fillna(tilt_med).to_numpy(dtype=float)
    tip_raw = 1.0 - tilt_vals
    sigma = max(0.5, float(smooth_sec) * float(fps))
    tip_smooth = gaussian_filter1d(tip_raw, sigma=sigma)

    tilt_std = float(np.nanstd(tilt_vals[valid_tilt])) if valid_tilt.sum() > 10 else 0.0
    hand_dist_s = (
        df["needle_hand_dist_norm"].interpolate(limit=max(2, int(round(0.8 * fps))), limit_area="inside")
        if "needle_hand_dist_norm" in df
        else pd.Series(np.nan, index=df.index)
    )
    hand_dist = df["needle_hand_dist_norm"].to_numpy(dtype=float) if "needle_hand_dist_norm" in df else np.full(T, np.nan)
    ring_qual = df["ring_fit_quality"].fillna(0.0).to_numpy(dtype=float)

    # Prepare sign-aligned needle-hand 1D path when hands are present
    has_hp = "needle_hand_path" in df and df["needle_hand_path"].notna().sum() >= 10
    hp_sign = 1.0
    if has_hp and "needle_hand_dist_norm" in df:
        both = df["needle_hand_path"].notna() & df["needle_hand_dist_norm"].notna()
        if both.sum() >= 6:
            c_val = float(np.corrcoef(df.loc[both, "needle_hand_path"], df.loc[both, "needle_hand_dist_norm"])[0, 1])
            if np.isfinite(c_val) and c_val < 0:
                hp_sign = -1.0

    use_hand_fallback = (
        fallback_mode == "hand_path"
        or (
            fallback_mode == "auto"
            and has_hp
            and hand_pct >= 45.0
            and ((ring_pct >= 50.0 and tilt_std < 0.025) or ring_pct < 30.0)
        )
    )
    use_fused = (
        not use_hand_fallback
        and ring_pct >= 30.0
        and hand_pct >= 35.0
        and hand_dist_s.notna().sum() >= 10
        and has_hp
    )

    events: List[Dict[str, Any]] = []
    warnings: List[str] = []
    min_dist = max(1, int(round(float(min_gap_sec) * float(fps))))
    win = max(2, int(round(0.5 * float(fps))))
    out_signal = tip_smooth

    if use_hand_fallback:
        hp = (hp_sign * df["needle_hand_path"]).interpolate(limit=max(2, int(round(0.8 * fps))), limit_area="inside")
        valid_hp = hp.notna().to_numpy()
        hp_med = float(hp.median()) if valid_hp.any() else 0.0
        z_hp = _robust_z_signal(hp.fillna(hp_med).to_numpy(dtype=float), valid_hp, sigma)
        out_signal = z_hp
        peaks, props = find_peaks(z_hp, distance=min_dist, prominence=max(0.75, float(pull_prominence)))
        for p_idx, prom in zip(peaks, props.get("prominences", np.ones(len(peaks))), strict=True):
            if not valid_hp[p_idx]:
                continue
            conf = float(np.clip(prom / 2.2, 0.25, 0.95))
            events.append({
                "frame_idx": int(p_idx),
                "time_s": float(times[p_idx]),
                "confidence": round(conf, 3),
                "tilt_dip": 0.0,
                "hand_away": True,
                "source": "tool",
                "reviewed": False,
            })
        method_used = "Stitch Pull (clamped-hoop hand-path fallback)"
        warnings.append("Hoop tilt stayed flat or ring lost; used needle-hand path fallback.")
    elif use_fused:
        z_tilt = _robust_z_signal(tip_raw, valid_tilt, sigma)
        valid_hd = hand_dist_s.notna().to_numpy()
        hd_med = float(hand_dist_s.median()) if valid_hd.any() else 0.0
        z_hd = _robust_z_signal(hand_dist_s.fillna(hd_med).to_numpy(dtype=float), valid_hd, sigma)

        hp = (hp_sign * df["needle_hand_path"]).interpolate(limit=max(2, int(round(0.8 * fps))), limit_area="inside")
        valid_hp = hp.notna().to_numpy()
        hp_med = float(hp.median()) if valid_hp.any() else 0.0
        z_hp = _robust_z_signal(hp.fillna(hp_med).to_numpy(dtype=float), valid_hp, sigma)

        fused = (0.60 * z_tilt + 0.80 * z_hd + 0.60 * z_hp) / 2.0
        out_signal = fused
        peaks, props = find_peaks(fused, distance=min_dist, prominence=float(pull_prominence))
        proms = props.get("prominences", np.zeros(len(peaks)))

        for p_idx, prom in zip(peaks, proms, strict=True):
            lo, hi = max(0, p_idx - win), min(T, p_idx + win + 1)
            if not (ring_found[lo:hi].any() or hand_found[lo:hi].any()):
                continue
            hd_win = hand_dist[lo:hi]
            hd_valid = hd_win[~np.isnan(hd_win)]
            max_hd = float(np.max(hd_valid)) if len(hd_valid) > 0 else 0.0
            hand_away = bool(max_hd >= float(hand_away_thresh))
            tilt_win = tip_smooth[lo:hi]
            local_dip = float(np.max(tilt_win) - np.min(tilt_win)) if len(tilt_win) else 0.0

            pull_score = min(1.0, float(prom) / max(float(pull_prominence) * 2.0, 1e-6))
            fit_score = float(np.mean(ring_qual[lo:hi]))
            hand_bonus = 0.20 if hand_away else (0.05 if len(hd_valid) == 0 else -0.08)
            conf = float(np.clip(0.55 * pull_score + 0.30 * fit_score + hand_bonus, 0.15, 0.99))

            events.append({
                "frame_idx": int(p_idx),
                "time_s": float(times[p_idx]),
                "confidence": round(conf, 3),
                "tilt_dip": round(local_dip, 4),
                "hand_away": hand_away,
                "source": "tool",
                "reviewed": False,
            })
        method_used = "Stitch Pull (fused hoop tilt + radial & path hand pulls)"
    else:
        peaks, props = find_peaks(tip_smooth, distance=min_dist, prominence=float(tilt_prominence))
        proms = props.get("prominences", np.zeros(len(peaks)))

        for p_idx, prom in zip(peaks, proms, strict=True):
            lo, hi = max(0, p_idx - win), min(T, p_idx + win + 1)
            if not ring_found[lo:hi].any():
                continue

            hd_win = hand_dist[lo:hi]
            hd_valid = hd_win[~np.isnan(hd_win)]
            if len(hd_valid) > 0:
                max_hd = float(np.max(hd_valid))
                hand_away = bool(max_hd >= float(hand_away_thresh))
                hand_seen_local = True
            else:
                max_hd = 0.0
                hand_away = False
                hand_seen_local = False

            if require_hand_confirm and hand_pct >= 50.0 and hand_seen_local and not hand_away and prom < (1.6 * float(tilt_prominence)):
                continue

            dip_score = min(1.0, float(prom) / max(float(tilt_prominence) * 2.5, 1e-6))
            fit_score = float(np.mean(ring_qual[lo:hi]))
            hand_bonus = 0.20 if hand_away else (0.05 if not hand_seen_local else -0.15)
            conf = float(np.clip(0.55 * dip_score + 0.30 * fit_score + hand_bonus, 0.05, 0.99))

            events.append({
                "frame_idx": int(p_idx),
                "time_s": float(times[p_idx]),
                "confidence": round(conf, 3),
                "tilt_dip": round(float(prom), 4),
                "hand_away": hand_away,
                "source": "tool",
                "reviewed": False,
            })
        method_used = "Stitch Pull (hoop ring ellipse tilt)"

    if ring_pct < 65.0:
        warnings.append(f"Hoop ring tracked in only {ring_pct:.0f}% of frames.")
    if "whole_frame_motion_pct" in df:
        shake_pct = float((df["whole_frame_motion_pct"] > 55.0).mean() * 100.0)
        if shake_pct > 5.0:
            warnings.append(f"Whole-frame camera motion detected in {shake_pct:.0f}% of frames.")

    cum = np.zeros(T, dtype=float)
    conf_series = np.zeros(T, dtype=float)
    for ev in events:
        idx = int(ev["frame_idx"])
        if 0 <= idx < T:
            cum[idx:] += 1.0
            conf_series[idx] = ev["confidence"]

    return {
        "events": events,
        "cum_counts": cum,
        "confidence_series": conf_series,
        "tip_signal": np.round(out_signal, 4),
        "method_used": method_used,
        "warnings": warnings,
        "ring_found_pct": round(ring_pct, 1),
        "hand_found_pct": round(hand_pct, 1),
    }


class StitchPullEngine(Engine):
    id = "stitch_pull"
    label = "Stitch Pull (Hoop Ring + Hands)"
    kind = "hoop-ring + hand-pull detector"
    supports_chunking = False
    short = "Counts each stitch once at its thread pull by tracking hoop-ring tilt and needle-hand distance."
    about = (
        "Continuously tracks the embroidery hoop ring ellipse at 10 fps / 480 px and optional MediaPipe hand "
        "landmarks. Counts each stitch once at its thread pull, assigns per-event confidence, derives pauses "
        "using the > 3x median stitch-interval rule, and flags doubtful minutes for one-click review."
    )
    frame_size = config.STITCH_FRAME_WIDTH
    target_fps = config.STITCH_FPS
    settings = [
        Setting("min_gap_sec", "Minimum gap between stitches (s)", "float", 1.5, "Prevents double-counting one stitch.", 0.4, 3.0, 0.1),
        Setting("pull_prominence", "Fused pull prominence (z-score)", "float", 0.85, "Minimum combined ring+hand pull prominence.", 0.3, 2.5, 0.05),
        Setting("tilt_prominence", "Hoop tilt dip prominence (no-hand fallback)", "float", 0.08, "Minimum hoop minor/major drop per pull.", 0.01, 0.30, 0.01),
        Setting("smooth_sec", "Signal smoothing (s)", "float", 0.20, "Gaussian smoothing on hoop & hand curves.", 0.05, 0.60, 0.05),
        Setting("hand_away_thresh", "Hand-away threshold (ring radii)", "float", 0.85, "Normalised fingertip distance confirming pull.", 0.4, 2.5, 0.05),
        Setting("require_hand_confirm", "Confirm weak dips with hand distance", "bool", True, "Reject weak dips when needle hand stays near hoop."),
        Setting("use_hands", "Track MediaPipe hand landmarks", "bool", True, "Confirm pulls and support clamped hoops."),
        Setting("pause_median_mult", "Pause rule (x median interval)", "float", config.PAUSE_MEDIAN_MULT, "Gaps longer than this multiple count as pauses.", 2.0, 6.0, 0.5),
    ]

    def check(self):
        return True, f"Ready (480 px @ {int(self.target_fps)} fps continuous pass)"

    def run(self, clip, settings, progress=None) -> EngineResult:
        s = {**self.default_settings(), **(settings or {})}

        tracking_df = s.get("tracking_df")
        if tracking_df is None and s.get("tracking_csv"):
            tracking_df = pd.read_csv(s["tracking_csv"])

        if tracking_df is None:
            tracking_df = track_session(
                clip.path,
                start_sec=float(clip.start_sec),
                end_sec=float(clip.end_sec),
                use_hands=bool(s.get("use_hands", True)),
                target_fps=self.target_fps,
                frame_width=self.frame_size,
                progress=progress,
                cancel_event=s.get("cancel_event"),
            )

        report(progress, 0.96, "Detecting thread-pull stitch events...")
        det_res = detect_stitches_from_tracking(
            tracking_df,
            fps=self.target_fps,
            min_gap_sec=float(s["min_gap_sec"]),
            tilt_prominence=float(s["tilt_prominence"]),
            smooth_sec=float(s["smooth_sec"]),
            hand_away_thresh=float(s["hand_away_thresh"]),
            require_hand_confirm=bool(s["require_hand_confirm"]),
            pull_prominence=float(s.get("pull_prominence", 0.85)),
        )

        event_times = [ev["time_s"] for ev in det_res["events"]]
        dur = max(0.1, float(clip.duration))
        summary, pauses_df, fifths_df = compute_stitch_metrics(
            event_times,
            dur,
            pause_median_mult=float(s["pause_median_mult"]),
            min_pause_floor_sec=config.MIN_PAUSE_FLOOR_SEC,
        )

        # Build per-frame active mask from derived stitch pauses
        T = len(tracking_df)
        times = tracking_df["time_s"].to_numpy(dtype=float)
        active = np.ones(T, dtype=bool)
        for _, prow in pauses_df.iterrows():
            active &= ~((times >= float(prow["start_s"])) & (times <= float(prow["end_s"])))

        from ..quality import score_minutes
        minutes_df = score_minutes(tracking_df, det_res["events"], dur)

        flagged_cnt = int(minutes_df["flagged"].sum()) if len(minutes_df) else 0
        if flagged_cnt > 0:
            det_res["warnings"].append(f"{flagged_cnt} of {len(minutes_df)} minute(s) flagged for review.")

        report(progress, 1.0, "Stitch-pull detection complete")
        return EngineResult(
            engine_id=self.id,
            fps=float(self.target_fps),
            cum_counts=det_res["cum_counts"],
            active=active,
            score=det_res["confidence_series"],
            event_times=event_times,
            method_used=det_res["method_used"],
            details={
                "ring_found_pct": det_res["ring_found_pct"],
                "hand_found_pct": det_res["hand_found_pct"],
                "flagged_minutes": flagged_cnt,
                "total_minutes": int(len(minutes_df)),
                "stitch_events": det_res["events"],
                "tracking_df": tracking_df,
                "minutes_df": minutes_df,
                "custom_metrics": {"summary": summary, "pauses": pauses_df, "fifths": fifths_df},
            },
            warnings=det_res["warnings"],
            extra_series={
                "tilt": tracking_df["tilt"].to_numpy(dtype=float),
                "tip_signal": det_res["tip_signal"],
                "ring_found": tracking_df["ring_found"].to_numpy(dtype=int),
            },
        )
