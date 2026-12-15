"""YOLOv11-Pose Embroidery Cycle Engine (Ultralytics YOLO11).

Tracks the artisan's upper-body skeleton keypoints (wrists, elbows, shoulders) per frame,
automatically selects the active embroidery wrist, projects wrist velocity onto the dominant
axis of motion, applies Savitzky-Golay smoothing, and counts completed out-and-back stitch
movement cycles while rejecting background clutter and camera noise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, medfilt, savgol_filter

from .. import config
from .base import Engine, EngineResult, Setting, report

# COCO keypoint indices in YOLO11-pose
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10


class YOLO11PoseEngine(Engine):
    id = "yolo11_pose"
    label = "YOLOv11 Pose & Wrist Kinematics"
    kind = "trained model (Ultralytics YOLOv11-Pose)"
    short = "Tracks artisan wrist and arm pose with YOLOv11; robust on wide, cluttered field videos."
    about = (
        "Uses Ultralytics YOLOv11-Pose (yolo11n-pose) to lock onto the artisan's wrist and elbow "
        "keypoints in every frame. Unlike raw pixel flow, YOLOv11 ignores background passersby "
        "and fabric flutter, automatically identifies the primary working hand, interpolates "
        "short occlusions, and counts out-and-back cycles along the dominant wrist motion axis."
    )
    frame_size = 256
    target_fps = 12
    fit = "pad"
    settings = [
        Setting("hand", "Wrist to track", "choice", "auto", "auto = wrist with stronger sustained movement.", options=["auto", "Left", "Right"]),
        Setting("min_cycle_sec", "Shortest cycle to count (s)", "float", 0.45, "Minimum duration between stitch cycle peaks.", 0.1, 2.0, 0.05),
        Setting("prominence", "Peak prominence (robust z)", "float", 0.70, "Higher values filter smaller micro-jitters.", 0.1, 3.0, 0.05),
        Setting("conf_thresh", "YOLO keypoint confidence", "float", 0.25, "Minimum wrist keypoint detection confidence.", 0.05, 0.9, 0.05),
        Setting("max_gap_sec", "Bridge occlusion gaps up to (s)", "float", 0.8, "Interpolate brief moments when hoop hides wrist.", 0.0, 3.0, 0.2),
        Setting("activity_rel", "Pause velocity threshold", "float", 0.12, "Frames moving slower than this fraction of 85th percentile speed count as pauses.", 0.02, 0.5, 0.02),
    ]

    def __init__(self):
        self._model = None
        self._model_path_loaded = None

    def model_path(self) -> str | None:
        p = config.first_existing(getattr(config, "YOLO11_POSE_WEIGHTS_CANDIDATES", [config.MODELS_DIR / "yolo11n-pose.pt"]))
        return str(p) if p else None

    def check(self):
        try:
            import torch  # noqa: F401
            import ultralytics  # noqa: F401
        except Exception as exc:
            return False, f"PyTorch / ultralytics cannot load: {exc}"
        mp = self.model_path()
        if not mp:
            return False, f"yolo11n-pose.pt not found in {config.MODELS_DIR}."
        return True, f"Ready (YOLOv11-Pose: {Path(mp).name})"

    def run(self, clip, settings, progress=None) -> EngineResult:
        from ultralytics import YOLO

        s = {**self.default_settings(), **(settings or {})}
        ok, msg = self.check()
        if not ok:
            raise RuntimeError(msg)

        report(progress, 0.05, f"Decoding frames at {self.frame_size}px for YOLOv11-Pose...")
        frames, fps, _ = clip.frames(self.target_fps, self.frame_size, self.fit)
        T = len(frames)
        if T < 3:
            return EngineResult(
                engine_id=self.id, fps=fps, cum_counts=np.zeros(T),
                active=np.zeros(T, bool), method_used="YOLOv11-Pose (too few frames)",
            )

        mp_file = self.model_path()
        if self._model is None or self._model_path_loaded != mp_file:
            self._model = YOLO(mp_file)
            self._model_path_loaded = mp_file
        model = self._model

        # Track left and right wrist coordinates + confidence
        tracks = {
            "Left": {"x": np.full(T, np.nan), "y": np.full(T, np.nan), "conf": np.zeros(T)},
            "Right": {"x": np.full(T, np.nan), "y": np.full(T, np.nan), "conf": np.zeros(T)},
        }

        batch_size = 16
        for start in range(0, T, batch_size):
            end = min(T, start + batch_size)
            batch_imgs = [frames[i][:, :, ::-1] for i in range(start, end)]  # RGB -> BGR for YOLO
            results = model.predict(
                batch_imgs, imgsz=self.frame_size, conf=0.20, max_det=1, verbose=False
            )
            for offset, res in enumerate(results):
                idx = start + offset
                if res.keypoints is None or len(res.keypoints.xy) == 0:
                    continue
                kpts_xy = res.keypoints.xy[0].cpu().numpy()
                kpts_cf = (
                    res.keypoints.conf[0].cpu().numpy()
                    if res.keypoints.conf is not None
                    else np.ones(len(kpts_xy))
                )
                if len(kpts_xy) > RIGHT_WRIST:
                    if kpts_cf[LEFT_WRIST] >= s["conf_thresh"]:
                        tracks["Left"]["x"][idx] = float(kpts_xy[LEFT_WRIST, 0])
                        tracks["Left"]["y"][idx] = float(kpts_xy[LEFT_WRIST, 1])
                    tracks["Left"]["conf"][idx] = float(kpts_cf[LEFT_WRIST])

                    if kpts_cf[RIGHT_WRIST] >= s["conf_thresh"]:
                        tracks["Right"]["x"][idx] = float(kpts_xy[RIGHT_WRIST, 0])
                        tracks["Right"]["y"][idx] = float(kpts_xy[RIGHT_WRIST, 1])
                    tracks["Right"]["conf"][idx] = float(kpts_cf[RIGHT_WRIST])

            report(progress, 0.1 + 0.72 * end / T, f"YOLOv11 Pose tracking {end}/{T} frames")

        # Choose dominant wrist (or user-selected)
        chosen_hand = s["hand"]
        if chosen_hand == "auto":
            best_score = -1.0
            chosen_hand = "Right"
            for side in ("Left", "Right"):
                xs = pd.Series(tracks[side]["x"]).interpolate(limit=max(1, int(s["max_gap_sec"] * fps)))
                ys = pd.Series(tracks[side]["y"]).interpolate(limit=max(1, int(s["max_gap_sec"] * fps)))
                valid = xs.notna().mean()
                if valid < 0.05:
                    continue
                speed = np.hypot(xs.diff().fillna(0), ys.diff().fillna(0)).sum()
                score = float(speed * (0.4 + 0.6 * valid))
                if score > best_score:
                    best_score = score
                    chosen_hand = side

        gap_frames = max(1, int(round(s["max_gap_sec"] * fps)))
        xs = pd.Series(tracks[chosen_hand]["x"]).interpolate(limit=gap_frames).ffill().bfill().values
        ys = pd.Series(tracks[chosen_hand]["y"]).interpolate(limit=gap_frames).ffill().bfill().values
        seen_ratio = float((~np.isnan(tracks[chosen_hand]["x"])).mean())

        warnings = []
        if seen_ratio < 0.15:
            warnings.append(
                f"YOLOv11 saw the artisan's {chosen_hand.lower()} wrist in only {seen_ratio * 100:.0f}% of frames. "
                "Check lighting or framing."
            )

        if np.isnan(xs).all():
            return EngineResult(
                engine_id=self.id, fps=fps, cum_counts=np.zeros(T),
                active=np.zeros(T, bool),
                method_used=f"YOLOv11n-Pose ({chosen_hand} wrist - none detected)",
                warnings=warnings or ["No artisan pose detected in clip."],
            )

        # Pre-smooth raw wrist pixel trajectories before differentiation to suppress 2-4px keypoint jitter
        pos_win = max(5, int(round(0.50 * fps)) | 1)
        if T >= pos_win:
            xs_s = savgol_filter(xs, window_length=pos_win, polyorder=2)
            ys_s = savgol_filter(ys, window_length=pos_win, polyorder=2)
        else:
            xs_s = gaussian_filter1d(xs, sigma=1.0)
            ys_s = gaussian_filter1d(ys, sigma=1.0)

        # Velocities + sliding principal-axis projection (removes slow postural drift)
        vx = np.gradient(xs_s) * fps
        vy = np.gradient(ys_s) * fps

        w = max(3, int(round(3.0 * fps)))
        df = pd.DataFrame({"xx": vx * vx, "yy": vy * vy, "xy": vx * vy})
        r = df.rolling(w, center=True, min_periods=1).mean()
        theta = np.unwrap(np.arctan2(2 * r["xy"].values, r["xx"].values - r["yy"].values)) / 2.0
        proj = vx * np.cos(theta) + vy * np.sin(theta)

        win_sg = max(5, int(round(0.45 * fps)) | 1)
        if T >= win_sg:
            proj = savgol_filter(proj, window_length=win_sg, polyorder=2)
        else:
            proj = gaussian_filter1d(proj, sigma=1.0)

        # Active vs Pause segmentation (2s rolling window + 85th-percentile avoids single-reposition false pauses)
        strength = pd.Series(np.abs(proj)).rolling(max(3, int(round(2.0 * fps))), center=True, min_periods=1).mean().values
        ref = float(np.percentile(strength, 85)) if T > 0 else 0.0
        active = strength > (s["activity_rel"] * ref) if ref > 0 else np.zeros(T, bool)
        if T >= 5:
            active = medfilt(active.astype(float), 5).astype(bool)

        # Count directional stitch cycles
        act_vals = proj[active]
        scale = 1.4826 * np.median(np.abs(act_vals - np.median(act_vals))) if act_vals.size else 0.0
        if not scale or scale <= 0:
            scale = float(np.std(proj)) + 1e-9
        z = proj / scale
        dist = max(1, int(round(s["min_cycle_sec"] * fps)))
        pos, _ = find_peaks(z, distance=dist, prominence=s["prominence"])
        pos = pos[active[pos]] if len(pos) else pos

        flags = np.zeros(T)
        flags[pos] = 1.0
        cum = np.cumsum(flags)

        report(progress, 1.0, "YOLOv11-Pose analysis complete")
        return EngineResult(
            engine_id=self.id,
            fps=fps,
            cum_counts=cum,
            active=active,
            score=np.clip(tracks[chosen_hand]["conf"], 0.0, 1.0),
            event_times=(pos / fps).tolist(),
            method_used=f"Ultralytics YOLOv11-Pose ({chosen_hand} wrist tracked, Savitzky-Golay axis)",
            details={
                "tracked_wrist": chosen_hand,
                "wrist_visibility_pct": round(seen_ratio * 100.0, 1),
                "cycles_detected": int(len(pos)),
                "frame_size": self.frame_size,
            },
            warnings=warnings,
            extra_series={"yolo11_wrist_velocity_z": z},
        )
