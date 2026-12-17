# InSight Time & Motion Bench — Project Evolution, Architecture & Model Chronicle

**The/Nudge Institute · InSight × SIDBI Chikankari Productivity Study (Lucknow)**  
*Current Version: `3.0-stitch` · Single Study Motif: `Flower Motif`*  
*Repository: [github.com/anuragmalhotra-commits/Time-and-Motion-Study-Lucknow](https://github.com/anuragmalhotra-commits/Time-and-Motion-Study-Lucknow)*

---

## 1. Timeline: From Colab Scripts to Native Event-Based Desktop App

```mermaid
flowchart LR
    S1["1. Colab GPU & Legacy Scripts\n(batch_repnet TF + Motion Energy)"] --> S2["2. Modular Package & Streamlit\n(tmbench/ + app.py v2.0)"]
    S2 --> S3["3. Streamlit Cloud Test\n(packages.txt, headless config)"]
    S2 --> S4["4. Local Browser + Adaptive AI\n(YOLOv11-Pose, PyTorch Learner,\n60s Streaming Chunks, ID Masking)"]
    S4 --> S5["5. Pure Native Desktop App\n(pure_engine_app.py + cv_library.py\n-> InSight_Engine.exe)"]
    S5 --> S6["6. Research-Grade Stitch-Pull v3.0\n(stitch_pull + tracking, Intake,\nBlinded Review, Manifests, Flower Motif)"]
```

| Phase | Milestone / Commits | Interface & Deployment | Primary Models / Engines Added | Problem Solved |
|---|---|---|---|---|
| **1. Initial Prototype** | Pre-repo / `TimeMotion_Bench_Colab_GPU.ipynb` | Google Colab GPU notebook + standalone TensorFlow script (`batch_repnet.py`) | Motion-energy pixel autocorrelation, TensorFlow RepNet (`repnet_ckpt`) | Proved automated repetition counting on video clips, but gave only single heuristic numbers and struggled with camera shake and variable cadence. |
| **2. Unified Bench & Local Browser UI** | `c8b987c` (Nov 2026) | Local Streamlit dashboard (`app.py`, `Launch_App.bat`, `localhost:8501`) + CLI (`batch.py`, `run_clips.py`, `self_test.py`) | Unified `tmbench/engines/` (`optical_flow`, `hand_landmarks`, `repnet_torch`, `transrac_official`, `motion_energy`, `repnet_tf_legacy`) | Standardized metrics (`tmbench/metrics.py`), added direction-aware Farneback optical flow + MediaPipe Hands + PyTorch RepNet + CVPR 2022 TransRAC (Video Swin backbone without `mmcv`/`mmaction`), plus validation statistics (`tmbench/validation.py`). |
| **3. Cloud Deploy Trial** | `aa54999`, `fe7098d`, `0be0461` | Streamlit Cloud (`packages.txt`, `.streamlit/config.toml`) | CPU PyTorch + headless OpenCV | Tested zero-install browser hosting; retired for production fieldwork because sensitive artisan videos must stay offline on study laptops and cloud CPUs timeout on 30–40 min videos. |
| **4. Adaptive Ensemble & Long-Video Resilience** | `3e7bcce`, `e4c7731`, `f7d5c97`, `c7dc54a`, `44b8097` | Local Streamlit + Colab GPU merge | `adaptive_learner` (`tmbench/learning.py`, `models/adaptive_pytorch_calibrator.pt`), `yolo11_pose` (`models/yolo11n-pose.pt`), FFT self-discovered pattern features | Added 60 s overlapping streaming chunks (`tmbench/pipeline.py`) to prevent `MemoryError` on 16 GB laptops, Savitzky-Golay YOLOv11 wrist tracking, backprop/RL calibration from manual counts, and automatic personal ID masking (`****1424` in `tmbench/naming.py`). |
| **5. Pure Native Desktop EXE (Zero Browser)** | `e1435c2`, `07ff5b5` (Dec 2026) | Native Windows Tkinter + Matplotlib GUI (`pure_engine_app.py`, `InSight_Engine.exe`) via `cv_library.py` | Same local CV stack without Streamlit web server | Eliminated browser crashes, localhost port conflicts, and Streamlit overhead; added embedded preview ROI cropping, live progress/ETA, cancel support, native error dialogs, and automated `pytest` tests (`tests/`). |
| **6. Stitch-Pull Event Pipeline (`v3.0-stitch`)** | Current release | Standalone EXE (`build_exe.py --standalone`, `InSight_Engine.exe` + `_runtime/`) with 7 responsive tabs | **`stitch_pull`** (`tmbench/engines/stitch_pull.py` + `tmbench/tracking.py`) promoted as primary engine; legacy engines moved to `LEGACY_ENGINES` | Replaced generic movement-cycle counting with domain-specific thread-pull timestamps, derived pauses (`> max(4.0, 3x median gap)`), quality flagging, blinded minute review, SHA-256 run manifests, hash-verified reports, and single study motif consolidation (**`Flower Motif`**). |

---

## 2. How Detection Evolved: From Movement Cycles to Stitch-Pull Events

### Why Earlier Generic Engines Overcounted (~3x)
Generic repetition detectors (`optical_flow`, `yolo11_pose`, `hand_landmarks`, `repnet_torch`, `transrac`) treat every visible back-and-forth motion as one cycle. During a single chikankari stitch (~3–4 s), the artisan makes multiple sub-movements (piercing, looping thread, pulling upward, adjusting cloth), so raw movement cycles ran **+161% to +297%** higher than true human stitch counts (`90–133` cycles vs. `29–40` actual stitches per 2-minute clip). Meanwhile, `adaptive_learner` fitted a black-box scalar ratio over aggregated chunk features, producing **no per-stitch timestamps** for visual verification or inter-stitch pause calculation.

### How `stitch_pull` (`v3.0`) Works (`tmbench/tracking.py` + `tmbench/engines/stitch_pull.py`)
1. **Continuous `10 fps` / `480 px` Tracking Pass (`supports_chunking = False`)**:
   - Decodes the entire trimmed session in one streaming pass (`cv2.VideoCapture` + `resize(480)`), preventing boundary artifacts between chunks and keeping RAM low.
2. **Cool-Daylight Hoop Drum & Fingertip-Coupled Ring Fitting (`detect_hoop_ring`)**:
   - Detects both neutral white indoor cotton and cool daylight outdoor chikankari cotton (`LAB L` + non-warm `HSV`, excluding beige plywood tables, skin tones, and colored yarn).
   - Cuts white cotton cores along strong rim gradients (`Sobel` + `Canny`) so hanging white cloth below the hoop never merges with the taut circular drum.
   - Couples candidate scoring to active MediaPipe fingertip coordinates (`tip_points`), rim contrast (`interior - exterior whiteness/luminance`), and frame-to-frame temporal continuity.
3. **Fused Multi-Signal Pull Detection (`detect_stitches_from_tracking`)**:
   - Orients 1D PCA `needle_hand_path` polarity to match outward radial excursion (`corr(path_1d, needle_hand_dist_norm) >= 0`).
   - Fuses clipped robust z-scores of **hoop tilt dip** (`1 - minor/major`), **radial needle-hand pull distance** (`needle_hand_dist_norm`), and **hand pull path** (`min_gap_sec = 1.5s`, `pull_prominence = 0.85`).
   - Falls back cleanly to pure hoop-tilt detection when hands are occluded/disabled (`use_hands=False` or synthetic checks) or to hand-path detection on clamped frames (`adda`).
4. **Measured Head-to-Head Improvement on 5 Field Clips with Human Reference Counts**:
   - Total stitches (`10 min` combined): Manual = `166` | Old `optical_flow` = `530` | Old `yolo11_pose` = `543` | Initial `stitch_pull` = `212` (**MAE 10.4**, `+27.7%`) | **Fixed `stitch_pull` = `163`** (**MAE 1.80**, `-1.8%` overall bias, `0/14` flagged minutes, **93.6%–98.5%** hoop lock, ~`82.5–88.7s` runtime per 2-min clip).

---

## 3. Research Protocol & Quality Safeguards Built into `tmbench/`

- **Video Intake & Code Management (`tmbench/intake.py`)**:
  - Validates required fields (`visit`, `condition`, `motif = "Flower Motif"`, `first_needle_s`, `final_knot_s`, `enumerator_code`).
  - Maps artisan labels to study codes (`A01`, `A02`, …) in gitignored `private_keys/artisan_key.json` outside `results/`.
  - Computes raw video SHA-256 without touching original files and writes a `480 px` CFR no-audio working copy (`_working_copies/`) trimmed by `5.0 s` on each end, reusing valid matching copies and safely recovering from Windows preview file locks.
- **Automated Minute Quality Scoring (`tmbench/quality.py`)**:
  - Flags questionable 60-second windows in `minutes.csv` (`ring_found_pct < 65%`, `hand_found_pct < 40%`, low mean pull confidence, camera shake `> 55%`, or >2 rapid burst intervals `< 0.4 × median`).
- **Blinded Minute Review (`tmbench/review.py` + `Review Minutes` tab)**:
  - Loads only `code` (hiding `With glasses` / `Without glasses`). Every `A` (add stitch), `D` (delete nearest), `U` (mark unusable), or `N` (mark reviewed) updates `stitch_events.csv`, `minutes.csv`, `pauses.csv`, `master_results.csv`, `review_log.csv`, and `run_manifest.json`.
- **Event Validation & Reproducible Reporting (`tmbench/eventmatch.py`, `tmbench/validation.py`, `tmbench/manifest.py`, `tmbench/report.py`)**:
  - 1-to-1 Hungarian event matching (`±0.5 s`), A7 validation gates, SHA-256 input/output manifests, and CLI hash verification (`python -m tmbench.report`).

---

## 4. Repository Structure After Cleanup

- **Desktop App & Packaging**:
  - `pure_engine_app.py` — Native Tkinter + Matplotlib 7-tab desktop GUI + CLI (`--test-cv`, `--clip`, `--batch`)
  - `cv_library.py` — Local bridge connecting GUI/CLI to `tmbench/` and `study_settings.json`
  - `build_exe.py` / `Build_EXE.bat` / `Run_Pure_Engine.bat` — Standalone PyInstaller EXE builder & launcher (`InSight_Engine.exe` + `_runtime/`)
- **Core Analysis & Study Package (`tmbench/`)**:
  - `config.py`, `intake.py`, `tracking.py`, `metrics.py`, `quality.py`, `review.py`, `eventmatch.py`, `validation.py`, `manifest.py`, `report.py`, `pipeline.py`, `storage.py`, `naming.py`, `video.py`, `learning.py`, `synth.py`
  - `engines/stitch_pull.py` (primary) + legacy/GPU comparators (`optical_flow.py`, `hand_landmarks.py`, `yolo11_pose.py`, `adaptive_learner.py`, `repnet_torch.py`, `transrac_official.py`, `motion_energy.py`, `repnet_tf_legacy.py`)
- **Colab GPU & Automated Tests**:
  - `TimeMotion_Bench_Colab_GPU.ipynb` + helper CLIs (`setup_models.py`, `batch.py`, `run_clips.py`, `self_test.py`)
  - `tests/` — Automated unit, naming, pipeline, GUI, and stitch-pull verification suite (`pytest`)
- **Retired Initial-Build Files Removed from Active Repo** *(still preserved in Git history)*:
  - `InSight_TimeMotion.exe` (superseded Streamlit wrapper EXE), `app.py`, `Launch_App.bat`, `.streamlit/`, `packages.txt`, `Run_Batch.bat`, `Run_Self_Test.bat`, `_uploads/`, and legacy pre-v3 output files moved to local `results_legacy_archive/`.
