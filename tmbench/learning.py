"""Continuous Self-Improving PyTorch Learning Framework with RL Calibration & Movement Discovery.

Implements a 3-stage hybrid vision learning architecture for Chikankari Time & Motion Study:
1. Self-Supervised Movement Discovery: Extracts 1D directional/autocorrelation periodicity
   directly from raw motion trajectories alongside Optical Flow, YOLOv11-Pose, and MediaPipe.
2. Reinforcement Learning (REINFORCE Policy Gradient) Calibration: Discovers optimal fusion
   weights across CV engines and initial stitch multiplier alpha from manual reference rewards.
3. Backpropagation Neural Refinement (ChikankariCycleNet): Trains an attention-gated neural
   network end-to-end via AdamW + Cosine Annealing + Huber Loss to output one unified count.
"""
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import config

logger = logging.getLogger(__name__)

LEARNING_DIR = config.RESULTS_DIR / "learning"
REGISTRY_FILE = LEARNING_DIR / "ground_truth_registry.json"
REGISTRY_BACKUP = LEARNING_DIR / "ground_truth_registry.json.bak"
CHECKPOINT_PATH = config.MODELS_DIR / "adaptive_pytorch_calibrator.pt"
HISTORY_FILE = LEARNING_DIR / "learning_history.json"


@dataclass
class ClipFeatures:
    duration_sec: float
    fps: float
    # Optical flow dynamics
    of_raw_count: float
    of_pace_per_min: float
    of_active_ratio: float
    of_energy_mean: float
    of_energy_std: float
    of_energy_95p: float
    of_fft_peak_hz: float
    of_fft_power_ratio: float
    of_symmetry_ratio: float
    # Hand landmark signals
    hl_raw_count: float
    hl_detection_rate: float
    hl_wrist_disp_mean: float
    hl_finger_speed_mean: float
    # Motion energy / RepNet
    me_raw_count: float
    repnet_raw_count: float
    repnet_confidence: float
    # Movement rhythmicity & pauses
    cycle_cv_pct: float
    n_pauses: int
    pause_time_sec: float
    # Context
    is_with_glasses: float
    is_motif_a: float
    is_motif_b: float
    # YOLOv11-Pose & Self-Discovered Movement Signals (with defaults for older records)
    yolo_raw_count: float = 0.0
    yolo_visibility: float = 0.0
    auto_discovered_cycles: float = 0.0
    periodicity_hz: float = 0.0

    def to_array(self) -> np.ndarray:
        return np.array([
            self.duration_sec, self.fps,
            self.of_raw_count, self.of_pace_per_min, self.of_active_ratio,
            self.of_energy_mean, self.of_energy_std, self.of_energy_95p,
            self.of_fft_peak_hz, self.of_fft_power_ratio, self.of_symmetry_ratio,
            self.hl_raw_count, self.hl_detection_rate, self.hl_wrist_disp_mean, self.hl_finger_speed_mean,
            self.me_raw_count, self.repnet_raw_count, self.repnet_confidence,
            self.cycle_cv_pct, float(self.n_pauses), self.pause_time_sec,
            self.is_with_glasses, self.is_motif_a, self.is_motif_b,
            self.yolo_raw_count, self.yolo_visibility,
            self.auto_discovered_cycles, self.periodicity_hz,
        ], dtype=np.float32)

    @classmethod
    def feature_names(cls) -> List[str]:
        return [
            "duration_sec", "fps",
            "of_raw_count", "of_pace_per_min", "of_active_ratio",
            "of_energy_mean", "of_energy_std", "of_energy_95p",
            "of_fft_peak_hz", "of_fft_power_ratio", "of_symmetry_ratio",
            "hl_raw_count", "hl_detection_rate", "hl_wrist_disp_mean", "hl_finger_speed_mean",
            "me_raw_count", "repnet_raw_count", "repnet_confidence",
            "cycle_cv_pct", "n_pauses", "pause_time_sec",
            "is_with_glasses", "is_motif_a", "is_motif_b",
            "yolo_raw_count", "yolo_visibility",
            "auto_discovered_cycles", "periodicity_hz",
        ]


def _discover_autonomous_movements(proj: np.ndarray, energy: np.ndarray, active: np.ndarray, fps: float) -> tuple[float, float]:
    """Self-supervised periodicity & movement-envelope discovery directly from raw kinematic signals."""
    T = len(proj)
    if T < int(fps * 2):
        return 0.0, 0.8

    act_sec = max(0.5, float(np.sum(active)) / max(fps, 1e-6))
    sig = proj - np.mean(proj)
    if np.std(sig) < 1e-8:
        return 0.0, 0.8

    # Normalized autocorrelation over stitch cycle lags [0.35s, 3.0s]
    ac = np.correlate(sig, sig, mode="full")[T - 1:]
    if ac[0] > 0:
        ac = ac / ac[0]
    min_lag = max(2, int(round(0.35 * fps)))
    max_lag = min(T // 2, int(round(3.0 * fps)))

    period_hz = 0.8
    ac_cycles = 0.0
    if max_lag > min_lag + 2:
        segment = ac[min_lag:max_lag]
        peaks, _ = find_peaks(segment, prominence=0.05)
        if len(peaks):
            best_lag = min_lag + int(peaks[np.argmax(segment[peaks])])
        else:
            best_lag = min_lag + int(np.argmax(segment))
        period_sec = best_lag / max(fps, 1e-6)
        period_hz = float(1.0 / max(period_sec, 0.25))
        ac_cycles = float(act_sec / max(period_sec, 0.25))

    # Adaptive energy envelope peak count (captures distinct needle-pull bursts)
    e_smooth = gaussian_filter1d(energy, sigma=max(0.5, 0.12 * fps))
    e_std = float(np.std(e_smooth)) + 1e-9
    e_peaks, _ = find_peaks(e_smooth / e_std, distance=max(2, int(round(0.40 * fps))), prominence=0.45)
    env_cycles = float(len(e_peaks[active[e_peaks]])) if len(e_peaks) else ac_cycles

    discovered = 0.55 * env_cycles + 0.45 * ac_cycles if ac_cycles > 0 else env_cycles
    return round(float(max(0.0, discovered)), 2), round(period_hz, 3)


def extract_clip_features(clip, meta: Optional[dict] = None, base_outcomes: Optional[list] = None,
                          progress=None) -> ClipFeatures:
    """Extracts compact 28-D motion, pose, and frequency features; reuses OpticalFlow if cached."""
    meta = meta or {}
    duration = max(0.5, float(clip.duration))

    # Context flags
    cond_str = str(meta.get("condition", "")).lower()
    is_glasses = 1.0 if "with" in cond_str and "without" not in cond_str else (
        -1.0 if "without" in cond_str else 0.0)
    motif_str = str(meta.get("motif", "")).upper()
    is_motif_a = 1.0 if motif_str == "A" else 0.0
    is_motif_b = 1.0 if motif_str == "B" else 0.0

    outcomes_dict = {}
    if base_outcomes:
        for o in base_outcomes:
            if o.get("ok"):
                outcomes_dict[o["engine_id"]] = o

    # Check if OpticalFlowEngine already ran in this chunk and attached _cached_signals
    cached_flow = None
    if "optical_flow" in outcomes_dict and outcomes_dict["optical_flow"].get("result") is not None:
        cached_flow = getattr(outcomes_dict["optical_flow"]["result"], "_cached_signals", None)

    if cached_flow is not None:
        fps = float(cached_flow["fps"])
        energy = np.asarray(cached_flow["energy"], dtype=float)
        proj_smooth = np.asarray(cached_flow["proj"], dtype=float)
        n_pos = int(cached_flow["n_pos"])
        n_neg = int(cached_flow["n_neg"])
        T = len(energy)
    else:
        if progress:
            progress(0.1, "Extracting kinematic features...")
        frames, fps, _ = clip.frames(15, 140, fit="pad")
        T = len(frames)
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]

        vx, vy, energy = np.zeros(T), np.zeros(T), np.zeros(T)
        for i in range(1, T):
            flow = cv2.calcOpticalFlowFarneback(gray[i - 1], gray[i], None, 0.5, 3, 12, 3, 5, 1.2, 0)
            mag = np.linalg.norm(flow, axis=2)
            energy[i] = float(mag.mean())
            moving = mag > 0.25
            if moving.sum() > 0.002 * mag.size:
                vx[i] = float(flow[..., 0][moving].mean())
                vy[i] = float(flow[..., 1][moving].mean())

        w = max(3, int(round(3.0 * fps)))
        df_dir = pd.DataFrame({"xx": vx * vx, "yy": vy * vy, "xy": vx * vy})
        r = df_dir.rolling(w, center=True, min_periods=1).mean()
        two_theta = np.unwrap(np.arctan2(2 * r["xy"].values, r["xx"].values - r["yy"].values))
        theta = two_theta / 2.0
        proj = vx * np.cos(theta) + vy * np.sin(theta)
        proj_smooth = gaussian_filter1d(proj, sigma=max(0.5, 0.1 * fps))
        n_pos = n_neg = None

    # Frequency analysis via FFT
    sig = proj_smooth - np.mean(proj_smooth)
    fft_vals = np.abs(np.fft.rfft(sig))
    fft_freqs = np.fft.rfftfreq(len(sig), d=1.0 / fps) if len(sig) else np.array([0.8])
    valid_freq = (fft_freqs >= 0.2) & (fft_freqs <= 3.5)
    if valid_freq.any():
        peak_idx = int(np.argmax(fft_vals[valid_freq]))
        fft_peak_hz = float(fft_freqs[valid_freq][peak_idx])
        tot_power = float(np.sum(fft_vals[valid_freq] ** 2)) + 1e-9
        peak_power = float(fft_vals[valid_freq][peak_idx] ** 2)
        fft_power_ratio = float(peak_power / tot_power)
    else:
        fft_peak_hz = 0.8
        fft_power_ratio = 0.0

    # Peaks & symmetry
    scale = 1.4826 * np.median(np.abs(proj_smooth - np.median(proj_smooth))) + 1e-6
    z = proj_smooth / scale
    dist = max(1, int(round(0.3 * fps)))
    pos_peaks, _ = find_peaks(z, distance=dist, prominence=0.5)
    neg_peaks, _ = find_peaks(-z, distance=dist, prominence=0.5)
    if n_pos is None:
        n_pos, n_neg = len(pos_peaks), len(neg_peaks)
    symmetry = float(min(n_pos, n_neg) / max(max(n_pos, n_neg), 1))

    # Activity & pauses
    strength = pd.Series(np.abs(proj_smooth)).rolling(max(3, int(fps)), center=True, min_periods=1).mean().values
    ref_str = np.percentile(strength, 95) if T > 0 else 1.0
    act = strength > (0.15 * ref_str) if ref_str > 0 else np.zeros(T, bool)
    act_ratio = float(np.mean(act)) if T > 0 else 0.0

    # Self-supervised movement discovery
    auto_cycles, period_hz = _discover_autonomous_movements(proj_smooth, energy, act, fps)

    pause_runs = []
    in_pause, p_len = False, 0
    for a in act:
        if not a:
            p_len += 1
            in_pause = True
        else:
            if in_pause and p_len >= int(2.0 * fps):
                pause_runs.append(p_len / fps)
            in_pause, p_len = False, 0
    if in_pause and p_len >= int(2.0 * fps):
        pause_runs.append(p_len / fps)

    n_pauses = len(pause_runs)
    pause_time = float(sum(pause_runs))

    if len(pos_peaks) >= 3:
        diffs = np.diff(pos_peaks) / fps
        cycle_cv = float(np.std(diffs) / max(np.mean(diffs), 1e-6) * 100.0)
    else:
        cycle_cv = 20.0

    # Engine outputs
    of_cnt = float(outcomes_dict.get("optical_flow", {}).get("summary", {}).get("movement_cycles", n_pos))
    hl_cnt = float(outcomes_dict.get("hand_landmarks", {}).get("summary", {}).get("movement_cycles", 0.0))
    me_cnt = float(outcomes_dict.get("motion_energy", {}).get("summary", {}).get("movement_cycles", 0.0))
    rep_cnt = float(outcomes_dict.get("repnet_torch", {}).get("summary", {}).get(
        "movement_cycles", outcomes_dict.get("repnet_tf_legacy", {}).get("summary", {}).get("movement_cycles", 0.0)))
    rep_conf = float(outcomes_dict.get("repnet_torch", {}).get("result", {}).score.mean() if (
        "repnet_torch" in outcomes_dict and outcomes_dict["repnet_torch"].get("result") and
        outcomes_dict["repnet_torch"]["result"].score is not None) else 0.5)

    yolo_cnt = float(outcomes_dict.get("yolo11_pose", {}).get("summary", {}).get("movement_cycles", 0.0))
    yolo_vis = float(
        outcomes_dict.get("yolo11_pose", {}).get("result", {}).details.get("wrist_visibility_pct", 0.0) / 100.0
        if "yolo11_pose" in outcomes_dict and outcomes_dict["yolo11_pose"].get("result") else 0.0
    )

    hl_detect_rate = float(
        outcomes_dict.get("hand_landmarks", {}).get("result", {}).active.mean()
        if "hand_landmarks" in outcomes_dict and outcomes_dict["hand_landmarks"].get("result")
        else 0.0
    )

    return ClipFeatures(
        duration_sec=round(duration, 2),
        fps=round(float(fps), 1),
        of_raw_count=round(of_cnt, 2),
        of_pace_per_min=round(of_cnt / (duration / 60.0), 2) if duration > 0 else 0.0,
        of_active_ratio=round(act_ratio, 3),
        of_energy_mean=round(float(np.mean(energy)), 3) if T else 0.0,
        of_energy_std=round(float(np.std(energy)), 3) if T else 0.0,
        of_energy_95p=round(float(np.percentile(energy, 95)), 3) if T else 0.0,
        of_fft_peak_hz=round(fft_peak_hz, 3),
        of_fft_power_ratio=round(fft_power_ratio, 3),
        of_symmetry_ratio=round(symmetry, 3),
        hl_raw_count=round(hl_cnt, 2),
        hl_detection_rate=round(hl_detect_rate, 3),
        hl_wrist_disp_mean=0.0,
        hl_finger_speed_mean=0.0,
        me_raw_count=round(me_cnt, 2),
        repnet_raw_count=round(rep_cnt, 2),
        repnet_confidence=round(rep_conf, 3),
        cycle_cv_pct=round(cycle_cv, 1),
        n_pauses=n_pauses,
        pause_time_sec=round(pause_time, 2),
        is_with_glasses=is_glasses,
        is_motif_a=is_motif_a,
        is_motif_b=is_motif_b,
        yolo_raw_count=round(yolo_cnt, 2),
        yolo_visibility=round(yolo_vis, 3),
        auto_discovered_cycles=auto_cycles,
        periodicity_hz=period_hz,
    )


def _get_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def _rl_policy_calibrate(C_np: np.ndarray, Y_np: np.ndarray, episodes: int = 80) -> tuple[np.ndarray, float, float]:
    """Reinforcement Learning (REINFORCE policy-gradient bandit) over CV signal weights & scale ratio.

    Searches for the optimal engine weighting policy (Optical Flow, YOLOv11-Pose, Hand/RepNet,
    Self-Discovered Rhythm) and stitch multiplier alpha that maximizes negative relative count error.
    """
    rng = np.random.default_rng(42)
    n_signals = C_np.shape[1]
    logits = np.zeros(n_signals, dtype=np.float64)

    # Empirical initial scale guess from raw mean to reference count
    base_mean = np.maximum(np.mean(C_np, axis=1), 1e-3)
    init_alpha = float(np.clip(np.median(Y_np / base_mean), 0.12, 1.5))
    mu_alpha = init_alpha
    sigma_alpha = 0.08
    baseline_r = -0.5

    best_reward = -1e9
    best_weights = np.ones(n_signals) / n_signals
    best_alpha = init_alpha

    for _ep in range(episodes):
        # Softmax exploration policy over CV engine weights
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)

        # Sample stochastic Dirichlet-like action around policy + Gaussian scale action
        noise_w = rng.normal(0.0, 0.25, size=n_signals)
        action_logits = logits + noise_w
        ew = np.exp(action_logits - np.max(action_logits))
        w = ew / np.sum(ew)

        alpha = float(np.clip(rng.normal(mu_alpha, sigma_alpha), 0.10, 1.60))

        preds = (C_np @ w) * alpha
        rel_err = np.abs(preds - Y_np) / np.maximum(Y_np, 1.0)
        reward = -float(np.mean(rel_err))

        if reward > best_reward:
            best_reward = reward
            best_weights = w.copy()
            best_alpha = alpha

        # Advantage Policy Gradient update
        adv = reward - baseline_r
        baseline_r = 0.85 * baseline_r + 0.15 * reward
        logits += 0.25 * adv * (w - probs)
        mu_alpha = float(np.clip(mu_alpha + 0.15 * adv * ((alpha - mu_alpha) / max(sigma_alpha ** 2, 1e-4)) * 0.01, 0.10, 1.60))
        sigma_alpha = max(0.02, sigma_alpha * 0.985)

    return best_weights.astype(np.float32), float(best_alpha), float(best_reward)


class ChikankariCycleNet:
    """Adaptive PyTorch Neural Network with 4-Engine Attention Gating and Ratio Calibration."""
    @staticmethod
    def create_model(in_features: int = 28, hidden_dim: int = 64, n_candidates: int = 4):
        torch, nn, F = _get_torch()

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.BatchNorm1d(in_features)
                self.backbone = nn.Sequential(
                    nn.Linear(in_features, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(0.10),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(0.06),
                )
                # Attention gating over: [Optical Flow, YOLOv11-Pose, Hand/RepNet, Self-Discovered Signal]
                self.gate = nn.Sequential(
                    nn.Linear(hidden_dim, n_candidates),
                    nn.Softmax(dim=-1)
                )
                self.scale_head = nn.Sequential(
                    nn.Linear(hidden_dim, 32),
                    nn.GELU(),
                    nn.Linear(32, 1)
                )
                self.residual = nn.Sequential(
                    nn.Linear(hidden_dim, 32),
                    nn.GELU(),
                    nn.Linear(32, 1)
                )
                self.uncertainty = nn.Sequential(
                    nn.Linear(hidden_dim, 1),
                    nn.Softplus()
                )

            def forward(self, x, base_candidates):
                x_norm = self.norm(x) if (not self.training or x.shape[0] > 1) else x
                feat = self.backbone(x_norm)
                gates = self.gate(feat)  # [B, 4]
                base_blend = (gates * base_candidates).sum(dim=-1, keepdim=True)

                scale = F.softplus(self.scale_head(feat) + 0.54)
                scale = torch.clamp(scale, min=0.05, max=4.0)

                res = self.residual(feat)
                cycle_pred = torch.clamp(base_blend * scale + res, min=0.0)
                ratio_pred = torch.clamp(1.0 / torch.clamp(scale, min=0.1, max=5.0), min=0.5, max=6.0)
                unc = self.uncertainty(feat) + 0.1
                return cycle_pred, ratio_pred, unc, gates

        return _Model()


class ContinuousLearner:
    """Manages ground-truth registry, RL policy calibration, backpropagation training, and inference."""

    def __init__(self):
        LEARNING_DIR.mkdir(parents=True, exist_ok=True)
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.rl_weights = [0.35, 0.35, 0.10, 0.20]
        self._load_or_init()

    def _load_or_init(self):
        try:
            torch, _, _ = _get_torch()
            self.model = ChikankariCycleNet.create_model()
            if CHECKPOINT_PATH.exists():
                ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
                # Only load checkpoint if feature dimensions match (or safely skip mismatched older shape)
                w0 = ckpt.get("state_dict", {}).get("backbone.0.weight")
                if w0 is not None and w0.shape[1] == 28:
                    self.model.load_state_dict(ckpt["state_dict"], strict=False)
                    self.model.eval()
                    if "rl_weights" in ckpt:
                        self.rl_weights = ckpt["rl_weights"]
                    logger.info("Loaded trained 28-D RL+Backprop PyTorch calibrator.")
        except Exception as e:
            logger.warning(f"Could not initialize PyTorch model: {e}")
            self.model = None

    @staticmethod
    def _filter_records(records: list) -> List[dict]:
        if not isinstance(records, list):
            raise ValueError("Registry JSON root must be a list.")
        clean = []
        for r in records:
            feat = r.get("features", {})
            dur = float(feat.get("duration_sec", 0.0) or 0.0)
            ref = float(r.get("reference_count", 0.0) or 0.0)
            pace = ref / (dur / 60.0) if dur > 0 else 0
            if dur >= 5.0 and ref > 0 and 2.0 <= pace <= 120.0 and not np.isnan(dur) and not np.isnan(ref):
                clean.append(r)
        return clean

    def read_registry(self) -> List[dict]:
        if not REGISTRY_FILE.exists():
            if REGISTRY_BACKUP.exists():
                with open(REGISTRY_BACKUP, "r", encoding="utf-8") as bf:
                    return self._filter_records(json.load(bf))
            return []
        try:
            with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
                return self._filter_records(json.load(f))
        except Exception as exc:
            # Preserve the damaged file and attempt recovery from the backup rather than returning []
            corrupt_copy = REGISTRY_FILE.with_name(f"{REGISTRY_FILE.name}.corrupt_{time.strftime('%Y%m%d_%H%M%S')}")
            try:
                shutil.copy2(REGISTRY_FILE, corrupt_copy)
            except OSError:
                pass
            logger.error("Damaged registry at %s preserved to %s: %s", REGISTRY_FILE, corrupt_copy, exc)
            if REGISTRY_BACKUP.exists():
                try:
                    with open(REGISTRY_BACKUP, "r", encoding="utf-8") as bf:
                        recovered = self._filter_records(json.load(bf))
                    shutil.copy2(REGISTRY_BACKUP, REGISTRY_FILE)
                    return recovered
                except Exception:
                    pass
            raise RuntimeError(
                f"Knowledge base file {REGISTRY_FILE.name} is damaged (backup saved to {corrupt_copy.name}) "
                f"and could not be recovered automatically: {exc}"
            ) from exc

    def write_registry(self, records: List[dict]):
        LEARNING_DIR.mkdir(parents=True, exist_ok=True)
        if REGISTRY_FILE.exists():
            try:
                with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
                    self._filter_records(json.load(f))
                shutil.copy2(REGISTRY_FILE, REGISTRY_BACKUP)
            except Exception:
                pass
        tmp = REGISTRY_FILE.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, REGISTRY_FILE)
        try:
            shutil.copy2(REGISTRY_FILE, REGISTRY_BACKUP)
        except OSError:
            pass

    def remove_ground_truth_indices(self, indices: List[int]) -> List[dict]:
        """Removes one or more verified records by 0-based index and updates disk/checkpoint state."""
        records = self.read_registry()
        idx_set = {i for i in indices if 0 <= i < len(records)}
        if not idx_set:
            return []
        removed = [records[i] for i in sorted(idx_set)]
        remaining = [r for i, r in enumerate(records) if i not in idx_set]
        self.write_registry(remaining)
        if not remaining:
            self.model = None
            if CHECKPOINT_PATH.exists():
                CHECKPOINT_PATH.unlink()
        return removed

    def add_ground_truth(self, clip_label: str, video_file: str, start_sec: float, end_sec: float,
                         reference_count: float, features: ClipFeatures, meta: Optional[dict] = None) -> int:
        records = self.read_registry()
        found = False
        new_rec = {
            "clip_label": str(clip_label),
            "video_file": str(video_file),
            "start_sec": float(start_sec),
            "end_sec": float(end_sec),
            "reference_count": float(reference_count),
            "features": asdict(features),
            "meta": meta or {},
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        for i, r in enumerate(records):
            if (r.get("video_file") == video_file and
                    abs(float(r.get("start_sec", 0)) - float(start_sec)) < 0.2 and
                    abs(float(r.get("end_sec", 0)) - float(end_sec)) < 0.2):
                records[i] = new_rec
                found = True
                break
        if not found:
            records.append(new_rec)
        self.write_registry(records)
        return len(records)

    @staticmethod
    def _candidate_vector(f: ClipFeatures) -> list[float]:
        c_of = f.of_raw_count
        c_yolo = f.yolo_raw_count if f.yolo_raw_count > 0 else c_of
        c_hl_rep = f.hl_raw_count if f.hl_raw_count > 0 else (
            f.repnet_raw_count if f.repnet_raw_count > 0 else c_of
        )
        c_auto = f.auto_discovered_cycles if f.auto_discovered_cycles > 0 else c_of
        return [c_of, c_yolo, c_hl_rep, c_auto]

    def train(self, epochs: int = 150, lr: float = 0.003, progress_callback=None) -> dict:
        """Stage 1: RL policy-gradient initial calibration -> Stage 2: PyTorch Backpropagation."""
        torch, nn, _ = _get_torch()
        records = self.read_registry()
        if len(records) == 0:
            return {"ok": False, "error": "No valid clips in knowledge base. Please enter manual counts first."}

        X, Y, C = [], [], []
        for r in records:
            feat_dict = dict(r["features"])
            # Backfill newly added ClipFeatures fields cleanly for older records
            f = ClipFeatures(**{k: feat_dict[k] for k in ClipFeatures.__dataclass_fields__ if k in feat_dict})
            X.append(f.to_array())
            Y.append(float(r["reference_count"]))
            C.append(self._candidate_vector(f))

        X_np = np.array(X, dtype=np.float32)
        Y_np = np.array(Y, dtype=np.float32)
        C_np = np.array(C, dtype=np.float32)

        # Stage 1: Initial Reinforcement Learning calibration
        if progress_callback:
            progress_callback(0.10, "Running initial RL Policy Gradient calibration...")
        rl_weights, rl_scale, rl_reward = _rl_policy_calibrate(C_np, Y_np, episodes=80)
        self.rl_weights = [round(float(x), 3) for x in rl_weights]

        X_t = torch.tensor(X_np, dtype=torch.float32)
        Y_t = torch.tensor(Y_np, dtype=torch.float32).unsqueeze(1)
        C_t = torch.tensor(C_np, dtype=torch.float32)

        model = ChikankariCycleNet.create_model()
        # Seed gate & scale bias from the RL policy solution
        with torch.no_grad():
            model.gate[0].bias.copy_(torch.log(torch.tensor(np.clip(rl_weights, 1e-3, 1.0))))
            init_bias = float(np.log(np.expm1(max(rl_scale, 0.1)))) - 0.54
            model.scale_head[-1].bias.fill_(init_bias)

        model.train()
        opt_lr = 0.008 if len(records) < 3 else lr
        optimizer = torch.optim.AdamW(model.parameters(), lr=opt_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        loss_fn = nn.HuberLoss(delta=1.5)

        history_losses = []
        for ep in range(epochs):
            optimizer.zero_grad()
            preds, _, unc, _ = model(X_t, C_t)
            loss = loss_fn(preds, Y_t) + 0.05 * torch.mean(unc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            history_losses.append(float(loss.item()))
            if progress_callback and (ep + 1) % 15 == 0:
                progress_callback(0.15 + 0.85 * (ep + 1) / epochs,
                                  f"Backpropagation epoch {ep + 1}/{epochs} (Loss: {loss.item():.3f})")

        model.eval()
        with torch.no_grad():
            final_preds, final_ratios, _, final_gates = model(X_t, C_t)
            preds_np = final_preds.squeeze().cpu().numpy()
            if np.ndim(preds_np) == 0:
                preds_np = np.array([float(preds_np)])
            learned_ratio_val = float(final_ratios.mean().item())
            mean_gates = final_gates.mean(dim=0).cpu().numpy().tolist()

        diff = preds_np - Y_np
        pct_err = np.abs(diff) / np.maximum(Y_np, 1e-6) * 100.0
        mae = float(np.mean(np.abs(diff)))
        nmae = float(np.mean(pct_err))

        state = {
            "state_dict": model.state_dict(),
            "records_count": len(records),
            "mae": mae,
            "nmae": nmae,
            "learned_ratio": learned_ratio_val,
            "rl_weights": self.rl_weights,
            "rl_scale": round(rl_scale, 3),
            "fusion_gates": [round(g, 3) for g in mean_gates],
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        torch.save(state, CHECKPOINT_PATH)
        self.model = model

        hist = self.get_history()
        hist.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_samples": len(records),
            "mae": round(mae, 2),
            "nmae_pct": round(nmae, 1),
            "learned_ratio": round(learned_ratio_val, 2),
            "rl_scale": round(rl_scale, 3),
            "loss_curve": history_losses[::max(1, len(history_losses) // 30)]
        })
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(hist, f, indent=2)

        return {
            "ok": True,
            "n_samples": len(records),
            "mae": round(mae, 2),
            "nmae_pct": round(nmae, 1),
            "learned_ratio": round(learned_ratio_val, 2),
            "rl_scale": round(rl_scale, 3),
            "rl_weights": self.rl_weights,
            "loss": history_losses[-1],
            "checkpoint": str(CHECKPOINT_PATH)
        }

    def predict(self, features: ClipFeatures) -> dict:
        """Runs unified RL+Backprop ensemble inference across all candidate vision engines."""
        cand = self._candidate_vector(features)

        if self.model is not None and CHECKPOINT_PATH.exists():
            try:
                torch, _, _ = _get_torch()
                self.model.eval()
                with torch.no_grad():
                    x_t = torch.tensor(features.to_array(), dtype=torch.float32).unsqueeze(0)
                    c_t = torch.tensor([cand], dtype=torch.float32)
                    pred, ratio, unc, gates = self.model(x_t, c_t)
                    count_val = float(pred.item())
                    ratio_val = float(ratio.item())
                    unc_val = float(unc.item())
                    g = gates.squeeze().cpu().numpy().tolist()
                return {
                    "method": "Unified RL + Backprop Ensemble (YOLOv11 + Flow + Self-Discovered)",
                    "predicted_cycles": round(count_val, 2),
                    "confidence_std": round(unc_val, 2),
                    "est_movements_per_stitch": round(ratio_val, 2),
                    "est_stitches": round(count_val, 1),
                    "gate_weights": {
                        "optical_flow": round(g[0], 2),
                        "yolo11_pose": round(g[1], 2),
                        "hand_repnet": round(g[2], 2),
                        "auto_discovered": round(g[3], 2),
                    },
                    "is_calibrated": True
                }
            except Exception as e:
                logger.warning(f"Inference error in learned model: {e}")

        # Pre-calibration RL heuristic blend
        w = np.asarray(self.rl_weights if len(self.rl_weights) == 4 else [0.35, 0.35, 0.10, 0.20])
        blend = float(np.dot(np.asarray(cand), w) / max(w.sum(), 1e-6))
        return {
            "method": "RL-Weighted Ensemble (Pre-backprop baseline)",
            "predicted_cycles": round(blend, 2),
            "confidence_std": round(0.12 * blend, 2),
            "est_movements_per_stitch": 1.0,
            "est_stitches": round(blend, 1),
            "gate_weights": {
                "optical_flow": round(float(w[0]), 2),
                "yolo11_pose": round(float(w[1]), 2),
                "hand_repnet": round(float(w[2]), 2),
                "auto_discovered": round(float(w[3]), 2),
            },
            "is_calibrated": False
        }

    def get_history(self) -> List[dict]:
        if not HISTORY_FILE.exists():
            return []
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []


learner = ContinuousLearner()
