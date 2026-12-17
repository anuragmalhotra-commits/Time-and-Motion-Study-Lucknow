# InSight Time & Motion Bench

**The/Nudge Institute · InSight × SIDBI Chikankari Productivity Study · `v3.0-stitch`**

Zero-upload Windows desktop application and local computer-vision pipeline for counting hand-embroidery (**`Flower Motif`**) stitch pulls, deriving active work vs. pauses, flagging low-confidence minutes for blinded human review, and producing hash-verified paired comparison outputs (`With glasses` vs. `Without glasses`).

> For the full chronological history of how this tool evolved from Colab GPU scripts and Streamlit into the native `stitch_pull` desktop executable—including model choices, accuracy benchmarks, and architecture—see **[docs/PROJECT_EVOLUTION_AND_ARCHITECTURE.md](docs/PROJECT_EVOLUTION_AND_ARCHITECTURE.md)**.

---

## 1. Quick Start (Desktop App & CLI)

- **Launch Desktop App**: Double-click **`Run_Pure_Engine.bat`** (or **`InSight_Engine.exe`** directly).
- **Build Standalone EXE** *(bundles OpenCV, SciPy, NumPy, Pandas, MediaPipe, Matplotlib into `_runtime/`)*:
  ```bat
  .venv\Scripts\python.exe build_exe.py --standalone
  ```
- **Run Self-Test / Headless CLI**:
  ```bat
  .venv\Scripts\python.exe pure_engine_app.py --test-cv
  .venv\Scripts\python.exe pure_engine_app.py --clip "Videos/..." --engines stitch_pull
  .venv\Scripts\python.exe pure_engine_app.py --batch "Videos" --engines stitch_pull
  ```
- **Verify Manifest Hashes & Rebuild Aggregate Reports**:
  ```bat
  .venv\Scripts\python.exe -m tmbench.report
  ```

---

## 2. Desktop App Tabs (`pure_engine_app.py`)

| Tab | Purpose |
|---|---|
| **Intake & Run** | Select video, adjust start/end timestamps (`M:SS`) or crop ROI, confirm log-sheet fields (`Condition`, `Visit`, single study motif **`Flower Motif`**), tune `stitch_pull` sliders/spinboxes, and run with live cumulative stitch chart & quality traffic light. |
| **Review Minutes** | Blinded minute-by-minute verification (`code` only, condition hidden) with video scrubber, event timeline, and `A` (add), `D` (delete), `U` (unusable), `N` (next flagged) keyboard shortcuts logged to `review_log.csv`. |
| **Batch** | Scan a field folder, review/edit inferred session metadata (`Artisan ID` masked to last 4 digits), and run folder-wide analysis with identical-setting skip detection. |
| **Results** | Search/filter `results/master_results.csv`, inspect saved run folders, or export a safe copy to Excel. |
| **Validation** | Generate validation templates, draw 64 stratified 1-minute segments, run event/count agreement checks against A7 targets (`[NOT VALIDATED]` badge remains until locked validation passes), and rebuild hash-verified study reports. |
| **Settings** | Pin study engine (`stitch_pull`), pause floor (`4.0 s` paired with `> 3× median` rule), end-trim (`5.0 s`), and persistent `stitch_pull` defaults (`results/study_settings.json`). |
| **Setup Check** | Inspect available engines/dependencies and run the synthetic `--test-cv` smoke test. |

---

## 3. Primary Engine & Outputs

- **Primary Study Engine (`stitch_pull`)**: Continuous `10 fps / 480 px` tracker ([tmbench/tracking.py](tmbench/tracking.py)) + multi-signal pull detector ([tmbench/engines/stitch_pull.py](tmbench/engines/stitch_pull.py)) fusing hoop tilt dip, fingertip radial distance, and sign-aligned 1D hand motion path, with clamped-hoop (`adda`) and no-hand fallbacks.
- **Optional / Legacy Comparators** *(under Advanced toggle)*: `optical_flow`, `hand_landmarks`, `yolo11_pose`, `adaptive_learner`, `repnet_torch`, `transrac`, `motion_energy`, `repnet_tf_legacy`.
- **Per-Run Artifacts (`results/runs/<run>/`)**: `stitch_events.csv`, `minutes.csv`, `pauses.csv`, `tracking.csv`, `review_log.csv`, `run_manifest.json` (SHA-256 hashes of inputs, settings, and outputs), plus aggregate rows in `results/master_results.csv`.

---

## 4. Colab GPU Runs (Optional Heavy Models)

`TimeMotion_Bench_Colab_GPU.ipynb` runs `transrac` and `repnet_torch` on a Colab T4 GPU using Google Drive (`setup_models.py`, `batch.py`, `run_clips.py`, `self_test.py`) and produces `master_results.csv` files compatible with local merges.

---

## 5. Development & Verification

```bat
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\ruff.exe check tmbench tests cv_library.py pure_engine_app.py build_exe.py
```

*Note: Raw field videos (`Videos/`), local working copies (`_working_copies/`), artisan code mappings (`private_keys/`), heavy pretrained weights, and legacy archives (`results_legacy_archive/`) are excluded via `.gitignore`.*
