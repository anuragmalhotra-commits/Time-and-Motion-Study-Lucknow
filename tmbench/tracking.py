"""Continuous 10 fps, 480 px tracking of hoop-ring ellipse tilt and MediaPipe hand positions.

Streams frames directly from `cv2.VideoCapture` in one continuous pass (low memory,
no 60 s chunk restarts) and produces a per-frame tracking table (`tracking.csv`) so
stitch detection can be re-run without re-decoding the video.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from . import config

logger = logging.getLogger(__name__)


def _report(progress, frac: float, text: str) -> None:
    if progress is not None:
        try:
            progress(float(min(max(frac, 0.0), 1.0)), text)
        except Exception:
            pass

INDEX_TIP = 8
WRIST = 0


def _sample_ellipse_support(
    cx: float,
    cy: float,
    d1: float,
    d2: float,
    angle_deg: float,
    edge_dil: np.ndarray,
    white_f: np.ndarray,
    warm_f: np.ndarray,
    l_norm: np.ndarray,
) -> Optional[Tuple[float, float, float, float]]:
    """Scores an ellipse candidate (edge support, interior whiteness, warm leakage, rim contrast)."""
    h, w = edge_dil.shape
    a = d1 * 0.5
    b = d2 * 0.5
    rad = np.deg2rad(angle_deg)
    ca, sa = np.cos(rad), np.sin(rad)

    th = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    px = np.rint(cx + (a * 1.03 * ct) * ca - (b * 1.03 * st) * sa).astype(int)
    py = np.rint(cy + (a * 1.03 * ct) * sa + (b * 1.03 * st) * ca).astype(int)

    in_bounds = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if in_bounds.mean() < 0.72:
        return None

    edge_sup = float(edge_dil[py[in_bounds], px[in_bounds]].mean())
    if edge_sup < 0.22:
        return None

    # Interior grid (0.28 and 0.62 radius) must look like bright neutral/cool white cotton
    r_in = np.array([[0.28], [0.62]])
    ix = a * r_in * ct[None, ::2]
    iy = b * r_in * st[None, ::2]
    qx = np.clip(np.rint(cx + ix * ca - iy * sa).astype(int).ravel(), 0, w - 1)
    qy = np.clip(np.rint(cy + ix * sa + iy * ca).astype(int).ravel(), 0, h - 1)
    int_white = float(white_f[qy, qx].mean())
    int_warm = float(warm_f[qy, qx].mean())
    int_lum = float(l_norm[qy, qx].mean())
    if int_white < 0.50 or int_warm > 0.25:
        return None

    # Exterior collar (1.14 and 1.26 radius) should be darker/less white than the stretched drum
    r_out = np.array([[1.14], [1.26]])
    ox = a * r_out * ct[None, ::2]
    oy = b * r_out * st[None, ::2]
    rx = np.clip(np.rint(cx + ox * ca - oy * sa).astype(int).ravel(), 0, w - 1)
    ry = np.clip(np.rint(cy + ox * sa + oy * ca).astype(int).ravel(), 0, h - 1)
    ext_white = float(white_f[ry, rx].mean())
    ext_lum = float(l_norm[ry, rx].mean())
    contrast = max(0.0, 0.60 * (int_white - ext_white) + 1.50 * max(0.0, int_lum - ext_lum))

    return edge_sup, int_white, int_warm, contrast


def detect_hoop_ring(
    bgr_frame: np.ndarray,
    prev_ring: Optional[Tuple[float, float, float, float, float]] = None,
    tip_points: Optional[list[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """Finds the embroidery hoop drum/rim and fits an ellipse.

    Uses bright neutral + cool-daylight LAB/HSV white cotton detection cut along strong rim edges
    so overhanging white cloth tails do not merge with the stretched drum, and optionally couples
    scoring to active fingertip locations when hands are visible.
    """
    h, w = bgr_frame.shape[:2]
    hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
    l_chan = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)[:, :, 0]
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

    # Neutral white or outdoor cool-tinted daylight white (excludes warm wood, skin, yellow yarn)
    not_warm = (hsv[:, :, 1] < 38) | (
        (hsv[:, :, 0] >= 65) & (hsv[:, :, 0] <= 140) & (hsv[:, :, 1] < 115)
    )
    white_hi = ((l_chan > 192) & not_warm).astype(np.uint8)
    white_md = ((l_chan > 170) & not_warm).astype(np.uint8)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 32, 95)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    strong_edge = (grad > 38.0) | (edges > 0)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edge_dil = cv2.dilate(strong_edge.astype(np.uint8), k5) > 0

    cands = []
    max_bbox = int(0.58 * max(h, w))
    for base in (white_hi, white_md):
        opened = cv2.morphologyEx(base, cv2.MORPH_OPEN, k5)
        cut = cv2.morphologyEx((base & (~strong_edge)).astype(np.uint8), cv2.MORPH_OPEN, k3)
        for src in (cut, opened):
            cnts, _ = cv2.findContours(src * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                if len(c) < 12:
                    continue
                _, _, bw, bh = cv2.boundingRect(c)
                if max(bw, bh) < 42 or max(bw, bh) > max_bbox:
                    continue
                cands.append(c)

    best_score = 0.0
    best_ring: Optional[Tuple[float, float, float, float, float]] = None
    seen = set()
    white_f = white_md > 0
    l_norm = l_chan.astype(np.float32) / 255.0
    warm_f = (hsv[:, :, 0] < 50) & (hsv[:, :, 1] > 42)
    max_major = min(220.0, 0.85 * max(h, w))

    for cnt in cands:
        area = cv2.contourArea(cnt)
        if area < 450 or area > (0.35 * h * w):
            continue
        hull = cv2.convexHull(cnt)
        solidity = area / max(cv2.contourArea(hull), 1.0)
        if solidity < 0.56:
            continue

        for fit_c in (cnt, hull):
            try:
                (cx, cy), (d1, d2), angle = cv2.fitEllipse(fit_c)
            except cv2.error:
                continue

            major = max(d1, d2)
            minor = min(d1, d2)
            if major < 54.0 or major > max_major or minor < 20.0:
                continue
            tilt = minor / major
            if tilt < 0.20 or tilt > 1.0:
                continue
            fill = area / max(np.pi * 0.25 * major * minor, 1.0)
            if fill < 0.50 or fill > 1.24:
                continue

            key = (int(cx // 4), int(cy // 4), int(major // 4), int(minor // 4))
            if key in seen:
                continue
            seen.add(key)

            sup = _sample_ellipse_support(
                cx, cy, d1, d2, angle, edge_dil, white_f, warm_f, l_norm
            )
            if sup is None:
                continue
            edge_sup, int_white, int_warm, contrast = sup

            score = (
                0.32 * int_white
                + 0.26 * min(1.0, contrast)
                + 0.22 * edge_sup
                + 0.12 * min(1.0, fill)
                + 0.08 * (1.0 - int_warm)
            )
            if major > 195.0:
                score *= 0.85

            if tip_points:
                d_tip = min(np.hypot(cx - tx, cy - ty) for tx, ty in tip_points)
                norm_d = d_tip / max(major * 0.5, 25.0)
                if norm_d <= 1.25:
                    score *= 1.35
                elif norm_d > 1.85:
                    score *= 0.35

            if prev_ring is not None:
                dist_c = np.hypot(cx - prev_ring[0], cy - prev_ring[1])
                size_diff = abs(major - prev_ring[2]) / max(prev_ring[2], 1.0)
                if dist_c > 85.0 or size_diff > 0.35:
                    score *= 0.45
                else:
                    score += 0.15 * float(np.exp(-dist_c / 35.0))

            if score > best_score:
                best_score = score
                best_ring = (float(cx), float(cy), float(major), float(minor), float(angle))

    if best_ring is None or best_score < 0.46:
        return {
            "ring_found": False,
            "ring_cx": np.nan,
            "ring_cy": np.nan,
            "ring_major": np.nan,
            "ring_minor": np.nan,
            "ring_angle": np.nan,
            "tilt": np.nan,
            "ring_fit_quality": round(float(best_score), 3),
        }

    cx, cy, major, minor, angle = best_ring
    return {
        "ring_found": True,
        "ring_cx": round(cx, 2),
        "ring_cy": round(cy, 2),
        "ring_major": round(major, 2),
        "ring_minor": round(minor, 2),
        "ring_angle": round(angle, 2),
        "tilt": round(minor / major, 4),
        "ring_fit_quality": round(min(1.0, float(best_score)), 3),
    }


def _create_hand_detector():
    model_p = config.first_existing(config.HAND_MODEL_CANDIDATES)
    if model_p is None:
        return None
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_p)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
            min_tracking_confidence=0.25,
        )
        return mp, vision.HandLandmarker.create_from_options(opts)
    except Exception as exc:
        logger.info("MediaPipe hand tracking disabled: %s", exc)
        return None


def track_session(
    video_path: str | Path,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    use_hands: bool = True,
    target_fps: float = config.STITCH_FPS,
    frame_width: int = config.STITCH_FRAME_WIDTH,
    progress=None,
    cancel_event=None,
) -> pd.DataFrame:
    """Streams frames in one continuous pass at ~10 fps / 480 px and returns per-frame tracking DataFrame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video {Path(video_path).name}.")

    fps_hdr = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames_hdr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    est_dur = n_frames_hdr / fps_hdr if n_frames_hdr > 0 else 0.0
    s0 = max(0.0, float(start_sec))
    s1 = float(end_sec) if end_sec is not None else est_dur

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or frame_width)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or int(frame_width * 9 / 16))
    out_w = int(frame_width)
    out_h = max(2, int(round(src_h * out_w / max(src_w, 1))))

    mp_pack = _create_hand_detector() if use_hands else None
    mp_mod, hand_det = mp_pack if mp_pack else (None, None)

    rows = []
    prev_ring: Optional[Tuple[float, float, float, float, float]] = None
    prev_tiny_gray: Optional[np.ndarray] = None
    step = 1.0 / max(float(target_fps), 1e-6)
    next_t = s0
    last_ts_ms = -1
    frame_idx = 0
    span = max(s1 - s0, 1.0)

    try:
        if s0 > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, s0 * 1000.0)
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Tracking cancelled by user.")
            if not cap.grab():
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if s1 > 0 and t > s1:
                break
            if t + 1e-6 < next_t:
                continue
            ok, raw_frame = cap.retrieve()
            if not ok or raw_frame is None:
                continue

            bgr = cv2.resize(raw_frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            # Whole-frame motion (camera shake indicator on tiny 120px gray)
            tiny_gray = cv2.cvtColor(cv2.resize(bgr, (120, max(2, int(round(120 * out_h / out_w))))), cv2.COLOR_BGR2GRAY)
            whole_motion = 0.0
            if prev_tiny_gray is not None:
                diff = cv2.absdiff(tiny_gray, prev_tiny_gray)
                whole_motion = float((diff > 18).mean() * 100.0)
            prev_tiny_gray = tiny_gray

            left_x = left_y = right_x = right_y = np.nan
            left_sc = right_sc = 0.0
            tip_points = []
            if hand_det is not None and mp_mod is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ts_ms = max(last_ts_ms + 1, int(round((t - s0) * 1000.0)))
                last_ts_ms = ts_ms
                try:
                    hres = hand_det.detect_for_video(
                        mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
                        ts_ms,
                    )
                    if hres and hres.hand_landmarks:
                        for k, lms in enumerate(hres.hand_landmarks):
                            cat = hres.handedness[k][0]
                            lab, sc = cat.category_name, float(cat.score)
                            tx, ty = float(lms[INDEX_TIP].x * out_w), float(lms[INDEX_TIP].y * out_h)
                            tip_points.append((tx, ty))
                            if lab == "Left" and sc > left_sc:
                                left_x, left_y, left_sc = tx, ty, sc
                            elif lab == "Right" and sc > right_sc:
                                right_x, right_y, right_sc = tx, ty, sc
                except Exception:
                    pass

            ring_info = detect_hoop_ring(bgr, prev_ring=prev_ring, tip_points=tip_points or None)
            if ring_info["ring_found"]:
                prev_ring = (
                    ring_info["ring_cx"],
                    ring_info["ring_cy"],
                    ring_info["ring_major"],
                    ring_info["ring_minor"],
                    ring_info["ring_angle"],
                )

            rows.append({
                "frame_idx": frame_idx,
                "time_s": round(float(t - s0), 3),
                "whole_frame_motion_pct": round(whole_motion, 2),
                "left_x": left_x,
                "left_y": left_y,
                "right_x": right_x,
                "right_y": right_y,
                **ring_info,
            })
            frame_idx += 1
            if progress and frame_idx % 20 == 0:
                _report(progress, min(0.95, (t - s0) / span), f"Tracking hoop & hands ({frame_idx} frames)...")

            next_t += step
            while next_t <= t:
                next_t += step
    finally:
        cap.release()
        if hand_det is not None:
            try:
                hand_det.close()
            except Exception:
                pass

    if not rows:
        raise ValueError("No frames could be tracked from this segment.")

    df = pd.DataFrame(rows)
    # Resolve ring centre & major axis (interpolated only for distance normalization; ring_found stays truthful!)
    rcx = df["ring_cx"].interpolate(limit_direction="both").fillna(out_w * 0.5)
    rcy = df["ring_cy"].interpolate(limit_direction="both").fillna(out_h * 0.5)
    rmaj = df["ring_major"].interpolate(limit_direction="both").fillna(out_w * 0.35).clip(lower=40.0)

    d_left = np.hypot(df["left_x"] - rcx, df["left_y"] - rcy) / (rmaj * 0.5)
    d_right = np.hypot(df["right_x"] - rcx, df["right_y"] - rcy) / (rmaj * 0.5)

    # Pick consistent needle hand across the whole session (seen most * largest radial pull variance)
    l_score = float(d_left.notna().sum()) * (float(d_left.std()) if d_left.notna().sum() > 5 else 0.0)
    r_score = float(d_right.notna().sum()) * (float(d_right.std()) if d_right.notna().sum() > 5 else 0.0)
    needle_is_right = r_score >= l_score

    if needle_is_right:
        df["needle_hand_found"] = df["right_x"].notna()
        df["hoop_hand_found"] = df["left_x"].notna()
        d_active = d_right
        df["needle_hand_dist_norm"] = d_right.round(4)
        nx, ny = df["right_x"], df["right_y"]
    else:
        df["needle_hand_found"] = df["left_x"].notna()
        df["hoop_hand_found"] = df["right_x"].notna()
        d_active = d_left
        df["needle_hand_dist_norm"] = d_left.round(4)
        nx, ny = df["left_x"], df["left_y"]

    # 1D hand-path projection oriented so positive direction aligns with pulling away from hoop
    valid_xy = nx.notna() & ny.notna()
    path_1d = np.full(len(df), np.nan)
    if valid_xy.sum() >= 6:
        pts = np.column_stack([nx[valid_xy].values, ny[valid_xy].values])
        pts = pts - pts.mean(axis=0)
        try:
            _, _, vt = np.linalg.svd(pts, full_matrices=False)
            path_1d[valid_xy.values] = pts @ vt[0]
        except np.linalg.LinAlgError:
            path_1d[valid_xy.values] = pts[:, 0]
        both = valid_xy & d_active.notna()
        if both.sum() >= 6:
            c_val = float(np.corrcoef(path_1d[both.values], d_active[both].to_numpy(dtype=float))[0, 1])
            if np.isfinite(c_val) and c_val < 0:
                path_1d = -path_1d
    df["needle_hand_path"] = np.round(path_1d, 3)

    return df.drop(columns=["left_x", "left_y", "right_x", "right_y"])
