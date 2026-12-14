"""InSight Time & Motion Engine — Pure Native Windows Desktop Application & CLI.

Zero Streamlit / Zero Web Server architecture.
Connects directly to the local Computer Vision library (`cv_library.py`) beside the EXE
to run Ultralytics YOLOv11-Pose, PyTorch Adaptive Learner, MediaPipe Hand Landmarks,
Dense Optical Flow, and RepNet locally on the machine.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional


def _app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


APP_ROOT = _app_root()
os.chdir(str(APP_ROOT))
os.environ["INSIGHT_APP_DIR"] = str(APP_ROOT)
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import cv_library  # noqa: E402  -- local CV connector library right beside EXE


# ----------------------------------------------------------------------------
# Headless CLI Runner (--test-cv, --clip, --batch)
# ----------------------------------------------------------------------------
def _run_cli(args: argparse.Namespace) -> int:
    info = cv_library.connect(APP_ROOT, verify_imports=True)
    print("=" * 68)
    print("  InSight Time & Motion Engine (Pure Local EXE + cv_library.py)")
    print("=" * 68)
    print(f"CV Library : {info['cv_library_file']}")
    print(f"CV Stack   : {info.get('versions', {})}")
    print(f"Ready      : {len(info.get('engines_ready', []))} engines -> {info.get('engines_ready', [])}")
    if info.get("import_errors"):
        print(f"Warnings   : {info['import_errors']}")

    if args.test_cv:
        import tempfile
        from tmbench.synth import make_video
        if info.get("import_errors"):
            print(f"[FAIL] CV library import errors: {info['import_errors']}")
            return 2
        with tempfile.TemporaryDirectory(prefix="insight_cv_") as td:
            vpath = Path(td) / "cv_probe.mp4"
            true_cnt = make_video(vpath, hz=1.0)
            res = cv_library.analyze_clip(
                vpath,
                0.0,
                None,
                engine_ids=["optical_flow", "adaptive_learner"],
                save_results=False,
            )
            print(f"\n[CV Smoke Test] Synthetic true cycles = {true_cnt:.1f}")
            for o in res["outcomes"]:
                if o.get("ok"):
                    print(f"  OK   {o['label']}: {o['summary']['movement_cycles']} cycles ({o['seconds']:.2f}s)")
                else:
                    print(f"  FAIL {o['label']}: {o.get('error')}")
                    return 3
        print("[PASS] Pure Analysis Engine EXE + Local CV Library verified.")
        return 0

    if args.clip:
        vpath = Path(args.clip)
        if not vpath.exists():
            print(f"[ERROR] Video not found: {vpath}")
            return 1
        res = cv_library.analyze_clip(
            vpath,
            start_sec=args.start,
            end_sec=args.end,
            engine_ids=args.engines,
            save_results=True,
            progress=lambda f, t: print(f"  [{int(f*100):3d}%] {t}"),
        )
        print(f"\nSaved run to: {res['run_dir']}")
        for o in res["outcomes"]:
            if o.get("ok"):
                s = o["summary"]
                print(f"  OK   {o['label']}: {s['movement_cycles']} cycles | {s['active_pace_per_min']}/min | Active {s['active_pct']}%")
            else:
                print(f"  ERR  {o['label']}: {o.get('error')}")
        return 0

    if args.batch:
        folder = Path(args.batch)
        if not folder.exists():
            print(f"[ERROR] Folder not found: {folder}")
            return 1
        summary = cv_library.batch_analyze_folder(
            folder,
            engine_ids=args.engines,
            skip_existing=not args.overwrite,
            progress=lambda f, t: print(f"  [{int(f*100):3d}%] {t}"),
        )
        print(f"\nBatch Done -> Processed: {summary['processed']}, Skipped: {summary['skipped']}, Errors: {summary['errors']}")
        return 0

    return 0


# ----------------------------------------------------------------------------
# Pure Native Windows Desktop GUI (Tkinter + Matplotlib + Local CV Library)
# ----------------------------------------------------------------------------
BROWN = "#543329"
CREAM = "#faf7f5"
CARD_BG = "#ffffff"
ACCENT = "#8b4513"
GREEN = "#2e7d32"
BORDER = "#ddd2cc"

ROI_PRESETS = {
    "Full frame": (0.0, 0.0, 1.0, 1.0),
    "Center 60%": (0.20, 0.20, 0.80, 0.80),
    "Lower center": (0.20, 0.35, 0.80, 0.95),
}


class InSightEngineApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("InSight Time & Motion Engine — The/Nudge Institute (Pure Desktop EXE)")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1240, max(980, sw - 60)), min(760, max(600, sh - 80))
        self.geometry(f"{w}x{h}+20+15")
        self.minsize(960, 580)
        self.configure(bg=CREAM)

        self._style_ui()
        self.cv_info = cv_library.configure_local_cv_paths(APP_ROOT)
        self.engines = cv_library.get_engines()
        self.engine_status = {eid: (True, "Connecting...") for eid in self.engines}

        self.current_video: Optional[Path] = None
        self.current_duration: float = 60.0
        self._preview_photo = None
        self._chart_canvas = None
        self._busy = False

        self._build_header()
        self._build_tabs()
        self._load_initial_video()
        threading.Thread(target=self._async_connect_cv, daemon=True).start()

    def _style_ui(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background=CREAM)
        style.configure("Card.TFrame", background=CARD_BG, relief="solid", borderwidth=1)
        style.configure("TLabel", background=CREAM, foreground="#2c1d18", font=("Segoe UI", 10))
        style.configure("Card.TLabel", background=CARD_BG, foreground="#2c1d18", font=("Segoe UI", 10))
        style.configure("Header.TLabel", background=BROWN, foreground="#ffffff", font=("Segoe UI", 13, "bold"))
        style.configure("SubHeader.TLabel", background=BROWN, foreground="#f2eae7", font=("Segoe UI", 9))
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), padding=(12, 6))
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=(14, 7))
        style.configure("Treeview", rowheight=26, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_header(self) -> None:
        hdr = tk.Frame(self, bg=BROWN, padx=16, pady=12)
        hdr.pack(fill="x")

        left = tk.Frame(hdr, bg=BROWN)
        left.pack(side="left", fill="y")
        tk.Label(
            left,
            text="InSight Time & Motion Engine (Pure Local Executable)",
            bg=BROWN, fg="white", font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left,
            text="The/Nudge Institute · SIDBI Chikankari Pilot · Connected directly to local cv_library.py",
            bg=BROWN, fg="#f2eae7", font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        vers = self.cv_info.get("versions", {})
        badge_parts = []
        if "ultralytics" in vers:
            badge_parts.append(f"YOLOv11 {vers['ultralytics']}")
        if "torch" in vers:
            badge_parts.append(f"PyTorch {vers['torch']}")
        if "cv2" in vers:
            badge_parts.append(f"OpenCV {vers['cv2']}")
        if "mediapipe" in vers:
            badge_parts.append(f"MediaPipe {vers['mediapipe']}")
        badge_txt = "  |  ".join(badge_parts) if badge_parts else "CV Ready"

        right = tk.Frame(hdr, bg="#3e241c", padx=10, pady=6)
        right.pack(side="right")
        self.badge_lbl = tk.Label(
            right,
            text="Connecting local CV libraries...",
            bg="#3e241c", fg="#ffe082", font=("Segoe UI", 9, "bold"),
        )
        self.badge_lbl.pack()

    def _build_tabs(self) -> None:
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=12, pady=10)

        self.tab_analyse = ttk.Frame(self.nb)
        self.tab_batch = ttk.Frame(self.nb)
        self.tab_learn = ttk.Frame(self.nb)
        self.tab_diag = ttk.Frame(self.nb)

        self.nb.add(self.tab_analyse, text="  Analyse Video  ")
        self.nb.add(self.tab_batch, text="  Batch Processing  ")
        self.nb.add(self.tab_learn, text="  AI Learning & Validation  ")
        self.nb.add(self.tab_diag, text="  Local CV Library Health  ")

        self._init_tab_analyse()
        self._init_tab_batch()
        self._init_tab_learn()
        self._init_tab_diag()

        # Global bottom progress bar
        bar_frame = tk.Frame(self, bg=CREAM, padx=14, pady=6)
        bar_frame.pack(fill="x")
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(bar_frame, textvariable=self.status_var).pack(side="left")
        self.progress = ttk.Progressbar(bar_frame, mode="determinate", length=320)
        self.progress.pack(side="right")

    # ---- TAB 1: ANALYSE VIDEO ----
    def _init_tab_analyse(self) -> None:
        panes = ttk.PanedWindow(self.tab_analyse, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=6, pady=6)

        left = ttk.Frame(panes, width=440)
        right = ttk.Frame(panes)
        panes.add(left, weight=2)
        panes.add(right, weight=3)

        # Video source frame
        src_lf = ttk.LabelFrame(left, text=" 1. Video Source & Timing ", padding=10)
        src_lf.pack(fill="x", padx=4, pady=4)

        vlist = [Path(p).name for p in cv_library.list_local_videos()]
        self.video_combo_var = tk.StringVar()
        row1 = ttk.Frame(src_lf)
        row1.pack(fill="x", pady=2)
        ttk.Label(row1, text="videos/ Clip:").pack(side="left")
        self.video_combo = ttk.Combobox(row1, textvariable=self.video_combo_var, values=vlist, state="readonly", width=24)
        self.video_combo.pack(side="left", padx=6, fill="x", expand=True)
        self.video_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_select_local_video())
        ttk.Button(row1, text="Browse...", command=self._browse_video).pack(side="right")

        self.video_info_var = tk.StringVar(value="No video loaded.")
        ttk.Label(src_lf, textvariable=self.video_info_var, foreground="#555555").pack(anchor="w", pady=(4, 4))

        row2 = ttk.Frame(src_lf)
        row2.pack(fill="x", pady=3)
        ttk.Label(row2, text="Start (s):").pack(side="left")
        self.start_var = tk.DoubleVar(value=0.0)
        ttk.Entry(row2, textvariable=self.start_var, width=8).pack(side="left", padx=(4, 10))
        ttk.Label(row2, text="End (s):").pack(side="left")
        self.end_var = tk.DoubleVar(value=30.0)
        ttk.Entry(row2, textvariable=self.end_var, width=8).pack(side="left", padx=(4, 10))
        ttk.Label(row2, text="Crop:").pack(side="left")
        self.roi_var = tk.StringVar(value="Full frame")
        ttk.Combobox(row2, textvariable=self.roi_var, values=list(ROI_PRESETS.keys()), state="readonly", width=13).pack(side="left", padx=4)

        # Metadata frame
        meta_lf = ttk.LabelFrame(left, text=" 2. Session Metadata ", padding=10)
        meta_lf.pack(fill="x", padx=4, pady=4)
        self.aid_var = tk.StringVar()
        self.cond_var = tk.StringVar(value="With glasses")
        self.motif_var = tk.StringVar(value="A")
        self.visit_var = tk.StringVar(value="Visit 1")

        mgrid = ttk.Frame(meta_lf)
        mgrid.pack(fill="x")
        ttk.Label(mgrid, text="Artisan ID:").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(mgrid, textvariable=self.aid_var, width=14).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Label(mgrid, text="Condition:").grid(row=0, column=2, sticky="w", padx=(8, 0))
        ttk.Combobox(mgrid, textvariable=self.cond_var, values=["With glasses", "Without glasses", "Not applicable"], state="readonly", width=15).grid(row=0, column=3, padx=4)

        ttk.Label(mgrid, text="Motif:").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Combobox(mgrid, textvariable=self.motif_var, values=["A", "B", "Other"], state="readonly", width=12).grid(row=1, column=1, sticky="ew", padx=4)
        ttk.Label(mgrid, text="Visit:").grid(row=1, column=2, sticky="w", padx=(8, 0))
        ttk.Combobox(mgrid, textvariable=self.visit_var, values=["Visit 1", "Visit 2", "3-month check-in", "Bench test / practice"], state="readonly", width=15).grid(row=1, column=3, padx=4)

        # Action bar pinned at bottom FIRST so Run Analysis is ALWAYS visible on any screen
        action_box = tk.Frame(left, bg=CREAM)
        action_box.pack(side="bottom", fill="x", padx=4, pady=(4, 6))

        prev_row = ttk.Frame(action_box)
        prev_row.pack(fill="x", pady=(0, 5))
        self.yolo_overlay_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(prev_row, text="YOLOv11 Skeleton Overlay", variable=self.yolo_overlay_var).pack(side="left")
        ttk.Button(prev_row, text="Preview Frame", command=self._update_preview).pack(side="right")

        self.run_btn = tk.Button(
            action_box,
            text="▶  RUN ANALYSIS",
            bg=GREEN,
            fg="white",
            activebackground="#1b5e20",
            activeforeground="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            cursor="hand2",
            pady=8,
            command=self._start_clip_analysis,
        )
        self.run_btn.pack(fill="x")

        # Engine selector frame (compact 2-column grid)
        eng_lf = ttk.LabelFrame(left, text=" 3. Computer Vision Engines (via cv_library.py) ", padding=8)
        eng_lf.pack(fill="both", expand=True, padx=4, pady=3)
        eng_lf.columnconfigure(0, weight=1)
        eng_lf.columnconfigure(1, weight=1)

        self.engine_vars: Dict[str, tk.BooleanVar] = {}
        self.engine_checks: Dict[str, ttk.Checkbutton] = {}
        default_checked = {"yolo11_pose", "optical_flow", "adaptive_learner"}
        for idx, (eid, eng) in enumerate(self.engines.items()):
            var = tk.BooleanVar(value=(eid in default_checked))
            self.engine_vars[eid] = var
            cb = ttk.Checkbutton(
                eng_lf,
                text=eng.label,
                variable=var,
            )
            cb.grid(row=idx // 2, column=idx % 2, sticky="w", padx=4, pady=3)
            self.engine_checks[eid] = cb

        # Right panel: Compact Preview + Unified Best Stitch Summary + Results Table + Trajectory Chart
        right_top = ttk.Frame(right)
        right_top.pack(fill="x", padx=4, pady=3)
        right_top.columnconfigure(0, weight=1)
        right_top.columnconfigure(1, weight=1)

        prev_lf = ttk.LabelFrame(right_top, text=" Video Frame & YOLOv11 Pose Preview ", padding=4)
        prev_lf.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.preview_lbl = ttk.Label(prev_lf, text="Select a video and click 'Preview Frame'", anchor="center")
        self.preview_lbl.pack(fill="both", expand=True)

        uni_lf = ttk.LabelFrame(right_top, text=" Unified Best Result (RL + Backprop Ensemble) ", padding=8)
        uni_lf.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.unified_count_var = tk.StringVar(value="-- stitches")
        self.unified_sub_var = tk.StringVar(value="Run analysis to fuse YOLOv11, Optical Flow & Self-Discovered signals.")
        self.unified_gates_var = tk.StringVar(value="")
        ttk.Label(uni_lf, textvariable=self.unified_count_var, font=("Segoe UI", 18, "bold"), foreground=GREEN).pack(anchor="w", pady=(6, 4))
        ttk.Label(uni_lf, textvariable=self.unified_sub_var, font=("Segoe UI", 9), wraplength=300).pack(anchor="w", pady=(0, 6))
        ttk.Label(uni_lf, textvariable=self.unified_gates_var, font=("Consolas", 8), foreground="#555555", wraplength=300).pack(anchor="w")

        res_lf = ttk.LabelFrame(right, text=" Engine Results (Saved automatically to results/master_results.csv) ", padding=4)
        res_lf.pack(fill="x", padx=4, pady=3)
        cols = ("Engine", "Status", "Cycles", "Pace /min", "Active %", "Median Cycle", "Pauses", "Time (s)")
        self.res_tree = ttk.Treeview(res_lf, columns=cols, show="headings", height=3)
        widths = [210, 60, 65, 78, 70, 90, 60, 65]
        for c, w in zip(cols, widths):
            self.res_tree.heading(c, text=c)
            self.res_tree.column(c, width=w, anchor="w" if c == "Engine" else "center")
        self.res_tree.pack(fill="x")

        self.chart_lf = ttk.LabelFrame(right, text=" Cycle Trajectory Chart ", padding=4)
        self.chart_lf.pack(fill="both", expand=True, padx=4, pady=3)

    # ---- TAB 2: BATCH PROCESSING ----
    def _init_tab_batch(self) -> None:
        top = ttk.LabelFrame(self.tab_batch, text=" Batch Field Folder Analysis ", padding=10)
        top.pack(fill="x", padx=10, pady=8)

        self.batch_dir_var = tk.StringVar(value=str(APP_ROOT / "videos"))
        r1 = ttk.Frame(top)
        r1.pack(fill="x", pady=4)
        ttk.Label(r1, text="Folder:").pack(side="left")
        ttk.Entry(r1, textvariable=self.batch_dir_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(r1, text="Browse...", command=self._browse_batch_dir).pack(side="left", padx=4)

        self.batch_skip_var = tk.BooleanVar(value=True)
        r2 = ttk.Frame(top)
        r2.pack(fill="x", pady=4)
        ttk.Checkbutton(r2, text="Skip already-analysed videos", variable=self.batch_skip_var).pack(side="left")
        ttk.Button(r2, text="▶ Start Batch Run", style="Accent.TButton", command=self._start_batch).pack(side="right")

        log_lf = ttk.LabelFrame(self.tab_batch, text=" Batch Output ", padding=8)
        log_lf.pack(fill="both", expand=True, padx=10, pady=6)
        cols = ("Video", "Status", "Counts")
        self.batch_tree = ttk.Treeview(log_lf, columns=cols, show="headings")
        for c, w in zip(cols, [280, 160, 550]):
            self.batch_tree.heading(c, text=c)
            self.batch_tree.column(c, width=w, anchor="w")
        self.batch_tree.pack(fill="both", expand=True)

    # ---- TAB 3: AI LEARNING & VALIDATION ----
    def _init_tab_learn(self) -> None:
        top = ttk.LabelFrame(self.tab_learn, text=" PyTorch Adaptive Self-Learning Calibrator ", padding=12)
        top.pack(fill="x", padx=10, pady=8)

        self.learn_stats_var = tk.StringVar(value="Loading knowledge base...")
        ttk.Label(top, textvariable=self.learn_stats_var, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 8))

        ctrl = ttk.Frame(top)
        ctrl.pack(fill="x")
        ttk.Label(ctrl, text="Epochs:").pack(side="left")
        self.epochs_var = tk.IntVar(value=150)
        ttk.Spinbox(ctrl, from_=40, to=400, increment=20, textvariable=self.epochs_var, width=8).pack(side="left", padx=6)
        ttk.Button(ctrl, text="🔥 RL Calibrate + Backprop Train", style="Accent.TButton", command=self._start_training).pack(side="left", padx=8)
        ttk.Button(ctrl, text="📂 Validate Manual Counts CSV...", command=self._start_validation_csv).pack(side="right")

        # Quick 1-clip manual count entry directly inside GUI
        add_lf = ttk.LabelFrame(self.tab_learn, text=" Add Single Manual Count & Re-Calibrate (No CSV Needed) ", padding=8)
        add_lf.pack(fill="x", padx=10, pady=4)
        self.man_video_var = tk.StringVar(value=self.video_combo_var.get())
        self.man_start_var = tk.DoubleVar(value=0.0)
        self.man_end_var = tk.DoubleVar(value=120.0)
        self.man_count_var = tk.DoubleVar(value=27.0)

        ar = ttk.Frame(add_lf)
        ar.pack(fill="x")
        ttk.Label(ar, text="Video:").pack(side="left")
        self.man_video_combo = ttk.Combobox(ar, textvariable=self.man_video_var, values=list(self.video_combo["values"]), state="readonly", width=28)
        self.man_video_combo.pack(side="left", padx=4)
        ttk.Label(ar, text="Start (s):").pack(side="left", padx=(6, 0))
        ttk.Entry(ar, textvariable=self.man_start_var, width=6).pack(side="left", padx=3)
        ttk.Label(ar, text="End (s):").pack(side="left", padx=(6, 0))
        ttk.Entry(ar, textvariable=self.man_end_var, width=6).pack(side="left", padx=3)
        ttk.Label(ar, text="Complete Stitches:").pack(side="left", padx=(6, 0))
        ttk.Entry(ar, textvariable=self.man_count_var, width=7).pack(side="left", padx=3)
        ttk.Button(ar, text="➕ Save Manual Count & Train", command=self._add_manual_clip).pack(side="right", padx=4)

        val_lf = ttk.LabelFrame(self.tab_learn, text=" Verified Knowledge Base & Validation Summary ", padding=8)
        val_lf.pack(fill="both", expand=True, padx=10, pady=6)
        cols = ("Item / Engine", "Samples / Clips", "Result / MAE", "Error %", "Details")
        self.learn_tree = ttk.Treeview(val_lf, columns=cols, show="headings")
        for c, w in zip(cols, [240, 110, 120, 100, 420]):
            self.learn_tree.heading(c, text=c)
            self.learn_tree.column(c, width=w, anchor="w" if c in ("Item / Engine", "Details") else "center")
        self.learn_tree.pack(fill="both", expand=True)

    # ---- TAB 4: LOCAL CV LIBRARY HEALTH ----
    def _init_tab_diag(self) -> None:
        box = ttk.LabelFrame(self.tab_diag, text=" External Computer Vision Library Status (cv_library.py) ", padding=12)
        box.pack(fill="both", expand=True, padx=10, pady=8)

        self.diag_text = tk.Text(box, height=24, font=("Consolas", 10), bg="#fbfaf9", fg="#2b1e1a", relief="solid", borderwidth=1)
        self.diag_text.pack(fill="both", expand=True, pady=(0, 8))

        btn_row = ttk.Frame(box)
        btn_row.pack(fill="x")
        ttk.Button(btn_row, text="🔄 Re-check Local CV Library", command=self._refresh_diagnostics).pack(side="left")
        ttk.Button(btn_row, text="🧪 Run CV Engine Self-Test", style="Accent.TButton", command=self._run_self_test).pack(side="right")

    # ---- EVENT HANDLERS ----
    def _async_connect_cv(self) -> None:
        info = cv_library.connect(APP_ROOT, verify_imports=True)
        status = cv_library.get_engine_status()

        def apply_connected():
            self.cv_info = info
            self.engine_status = status
            vers = info.get("versions", {})
            parts = []
            if "ultralytics" in vers:
                parts.append(f"YOLOv11 {vers['ultralytics']}")
            if "torch" in vers:
                parts.append(f"PyTorch {vers['torch']}")
            if "cv2" in vers:
                parts.append(f"OpenCV {vers['cv2']}")
            if "mediapipe" in vers:
                parts.append(f"MediaPipe {vers['mediapipe']}")
            self.badge_lbl.configure(
                text="  |  ".join(parts) if parts else "CV Ready",
                fg="#a5d6a7",
            )
            for eid, cb in self.engine_checks.items():
                ok, _ = status.get(eid, (False, "Unavailable"))
                lbl = self.engines[eid].label
                if ok:
                    cb.configure(text=lbl, state="normal")
                else:
                    self.engine_vars[eid].set(False)
                    cb.configure(text=f"{lbl}  [Unavailable]", state="disabled")
            self._refresh_diagnostics()
            self._refresh_learning_panel()

        self.after(0, apply_connected)

    def _set_status(self, frac: float, msg: str) -> None:
        self.after(0, lambda: (self.progress.configure(value=frac * 100.0), self.status_var.set(msg)))

    def _load_initial_video(self) -> None:
        vlist = list(self.video_combo["values"])
        if vlist:
            self.video_combo.current(0)
            self._on_select_local_video()
            if hasattr(self, "man_video_combo"):
                self.man_video_combo.current(0)

    def _on_select_local_video(self) -> None:
        name = self.video_combo_var.get()
        if not name:
            return
        for p in cv_library.list_local_videos():
            if Path(p).name == name:
                self._load_video_file(Path(p))
                break

    def _browse_video(self) -> None:
        p = filedialog.askopenfilename(
            title="Select Video Clip",
            initialdir=str(APP_ROOT / "videos"),
            filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.m4v"), ("All files", "*.*")],
        )
        if p:
            self._load_video_file(Path(p))

    def _load_video_file(self, path: Path) -> None:
        self.current_video = path
        try:
            info = cv_library.probe_video(path)
            self.current_duration = float(info.duration_sec)
            self.start_var.set(0.0)
            self.end_var.set(round(min(30.0, self.current_duration), 1))
            meta = cv_library.parse_video_metadata(path)
            if meta.get("artisan_id"):
                self.aid_var.set(meta["artisan_id"])
            if meta.get("condition"):
                self.cond_var.set(meta["condition"])
            if meta.get("motif"):
                self.motif_var.set(meta["motif"])
            if meta.get("visit"):
                self.visit_var.set(meta["visit"])
            vfr = " [VFR]" if info.variable_frame_rate else ""
            self.video_info_var.set(
                f"{path.name}  |  {info.duration_sec:.1f}s  |  {info.width}x{info.height} @ {info.fps:.1f} fps{vfr}"
            )
            self._update_preview()
        except Exception as exc:
            self.video_info_var.set(f"Error probing video: {exc}")

    def _update_preview(self) -> None:
        if not self.current_video:
            return
        at_sec = float(self.start_var.get() or 0.0)
        roi = ROI_PRESETS.get(self.roi_var.get(), (0.0, 0.0, 1.0, 1.0))
        use_yolo = bool(self.yolo_overlay_var.get())

        def worker():
            try:
                from PIL import Image, ImageTk
                rgb = cv_library.render_preview(
                    self.current_video, at_sec=at_sec, roi_bounds=roi, use_yolo_overlay=use_yolo, max_width=560
                )
                if rgb is not None:
                    img = Image.fromarray(rgb)
                    img.thumbnail((320, 155))

                    def apply():
                        self._preview_photo = ImageTk.PhotoImage(img)
                        self.preview_lbl.configure(image=self._preview_photo, text="")
                    self.after(0, apply)
            except Exception as exc:
                self.after(0, lambda: self.preview_lbl.configure(text=f"Preview error: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _selected_engines(self) -> List[str]:
        return [eid for eid, var in self.engine_vars.items() if var.get()]

    def _start_clip_analysis(self) -> None:
        if self._busy:
            return
        if not self.current_video:
            messagebox.showwarning("No Video", "Please select a video file first.")
            return
        selected = self._selected_engines()
        if not selected:
            messagebox.showwarning("No Engines", "Please tick at least one CV engine.")
            return

        self._busy = True
        self.run_btn.configure(state="disabled")
        st_s = float(self.start_var.get() or 0.0)
        en_s = float(self.end_var.get() or self.current_duration)
        roi = ROI_PRESETS.get(self.roi_var.get(), (0.0, 0.0, 1.0, 1.0))
        meta = {
            "artisan_id": self.aid_var.get().strip(),
            "condition": self.cond_var.get(),
            "motif": self.motif_var.get(),
            "visit": self.visit_var.get(),
            "observer": "",
            "observer_minutes": "",
            "notes": "",
        }

        def worker():
            try:
                res = cv_library.analyze_clip(
                    self.current_video,
                    start_sec=st_s,
                    end_sec=en_s,
                    roi_bounds=roi,
                    engine_ids=selected,
                    save_results=True,
                    meta=meta,
                    progress=self._set_status,
                )
                self.after(0, lambda: self._display_clip_outcomes(res))
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Analysis Error", str(exc)))
            finally:
                self._busy = False
                self.after(0, lambda: self.run_btn.configure(state="normal"))

        threading.Thread(target=worker, daemon=True).start()

    def _display_clip_outcomes(self, res: dict) -> None:
        for row in self.res_tree.get_children():
            self.res_tree.delete(row)

        best_out = None
        for o in res["outcomes"]:
            if o.get("ok"):
                s = o["summary"]
                self.res_tree.insert("", "end", values=(
                    o["label"], "OK", s["movement_cycles"], s["active_pace_per_min"],
                    f"{s['active_pct']}%", s["median_cycle_sec"], s["n_pauses"], round(o["seconds"], 1),
                ))
                if o["engine_id"] == "adaptive_learner" or best_out is None:
                    best_out = o
            else:
                self.res_tree.insert("", "end", values=(
                    o["label"], "ERROR", "-", "-", "-", "-", "-", round(o["seconds"], 1),
                ))

        if best_out and best_out.get("ok"):
            bs = best_out["summary"]
            det = best_out["result"].details
            self.unified_count_var.set(f"{bs['movement_cycles']} complete stitches")
            self.unified_sub_var.set(
                f"Active Pace: {bs['active_pace_per_min']} /min  |  Active: {bs['active_pct']}%  |  Pauses: {bs['n_pauses']}"
            )
            gates = det.get("gate_weights", {})
            if gates:
                gtxt = "Fusion Weights: " + " | ".join(f"{k}: {int(round(v*100))}%" for k, v in gates.items())
                if "est_movements_per_stitch" in det:
                    gtxt += f"  (Ratio: {det['est_movements_per_stitch']}x)"
                self.unified_gates_var.set(gtxt)
            else:
                self.unified_gates_var.set(f"Source: {best_out['label']}")

        self._render_chart(res["outcomes"])
        self._set_status(1.0, f"Analysis complete -> Saved to {res.get('run_dir')}")

    def _render_chart(self, outcomes: list) -> None:
        if self._chart_canvas is not None:
            self._chart_canvas.get_tk_widget().destroy()
            self._chart_canvas = None

        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        import numpy as np

        fig = Figure(figsize=(6.2, 2.2), dpi=92)
        ax = fig.add_subplot(111)
        plotted = False
        for o in outcomes:
            if not o.get("ok"):
                continue
            r = o["result"]
            t = np.arange(len(r.cum_counts)) / max(r.fps, 1e-6)
            ax.plot(t, r.cum_counts, linewidth=1.9, label=o["label"])
            plotted = True

        ax.set_xlabel("Time (seconds)", fontsize=9)
        ax.set_ylabel("Cumulative Cycles", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        if plotted:
            ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()

        self._chart_canvas = FigureCanvasTkAgg(fig, master=self.chart_lf)
        self._chart_canvas.draw()
        self._chart_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _browse_batch_dir(self) -> None:
        d = filedialog.askdirectory(initialdir=self.batch_dir_var.get())
        if d:
            self.batch_dir_var.set(d)

    def _start_batch(self) -> None:
        if self._busy:
            return
        selected = self._selected_engines()
        if not selected:
            messagebox.showwarning("No Engines", "Select at least one engine on the Analyse tab.")
            return
        folder = self.batch_dir_var.get()
        skip = self.batch_skip_var.get()
        for r in self.batch_tree.get_children():
            self.batch_tree.delete(r)

        self._busy = True

        def worker():
            try:
                out = cv_library.batch_analyze_folder(folder, engine_ids=selected, skip_existing=skip, progress=self._set_status)
                def update_ui():
                    for d in out["details"]:
                        self.batch_tree.insert("", "end", values=(d["video"], d["status"], d["cycles"]))
                    messagebox.showinfo("Batch Complete", f"Processed: {out['processed']} | Skipped: {out['skipped']} | Errors: {out['errors']}")
                self.after(0, update_ui)
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Batch Error", str(exc)))
            finally:
                self._busy = False

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_learning_panel(self) -> None:
        st = cv_library.get_learner_status()
        status_lbl = "Fine-Tuned" if st["checkpoint_exists"] else "Baseline"
        mae = st["latest_mae"] if st["latest_mae"] is not None else "N/A"
        nmae = f"{st['latest_nmae_pct']}%" if st["latest_nmae_pct"] is not None else "N/A"
        self.learn_stats_var.set(
            f"Verified Clips: {st['n_clips']}   |   Status: {status_lbl}   |   Latest MAE: {mae}   |   Norm. Error: {nmae}"
        )
        for r in self.learn_tree.get_children():
            self.learn_tree.delete(r)
        for rec in st["registry"]:
            f = rec.get("features", {})
            dur = float(f.get("duration_sec", 0.0))
            ref = float(rec.get("reference_count", 0.0))
            pace = ref / (dur / 60.0) if dur > 0 else 0.0
            self.learn_tree.insert("", "end", values=(
                f"{rec.get('video_file')} [{rec.get('clip_label')}]",
                f"{dur:.1f}s",
                f"Manual: {ref}",
                f"{pace:.1f}/min",
                f"Raw Optical Flow: {f.get('of_raw_count', 0):.0f}",
            ))

    def _start_training(self) -> None:
        if self._busy:
            return
        epochs = int(self.epochs_var.get() or 150)
        self._busy = True

        def worker():
            try:
                res = cv_library.train_adaptive_model(epochs=epochs, progress_callback=self._set_status)
                def done():
                    self._refresh_learning_panel()
                    if res.get("ok"):
                        messagebox.showinfo(
                            "RL + Backpropagation Complete",
                            f"MAE: {res['mae']} | Norm. Error: {res['nmae_pct']}% across {res['n_samples']} clips.\n"
                            f"RL Scale: {res.get('rl_scale')} | RL Weights: {res.get('rl_weights')}",
                        )
                    else:
                        messagebox.showwarning("Training Notice", str(res.get("error")))
                self.after(0, done)
            finally:
                self._busy = False

        threading.Thread(target=worker, daemon=True).start()

    def _add_manual_clip(self) -> None:
        if self._busy:
            return
        vname = self.man_video_var.get()
        vpath = next((Path(p) for p in cv_library.list_local_videos() if Path(p).name == vname), self.current_video)
        if not vpath or not Path(vpath).exists():
            messagebox.showwarning("No Video", "Please select a valid video file.")
            return
        st_s = float(self.man_start_var.get() or 0.0)
        en_s = float(self.man_end_var.get() or 120.0)
        cnt = float(self.man_count_var.get() or 0.0)
        if cnt <= 0:
            messagebox.showwarning("Invalid Count", "Complete stitches must be greater than 0.")
            return

        epochs = int(self.epochs_var.get() or 150)
        self._busy = True

        def worker():
            try:
                res = cv_library.add_manual_clip_and_train(
                    vpath, st_s, en_s, cnt, epochs=epochs, progress=self._set_status
                )
                def done():
                    self._refresh_learning_panel()
                    messagebox.showinfo(
                        "Added & Re-Calibrated (RL + Backprop)",
                        f"Saved {Path(vpath).name} ({st_s:.0f}s-{en_s:.0f}s) = {cnt} stitches.\n"
                        f"New Model MAE: {res.get('mae')} | Error: {res.get('nmae_pct')}%\n"
                        f"Extracted -> Flow: {res['features_added']['of_raw']} | YOLOv11: {res['features_added']['yolo_raw']} | Self-Discovered: {res['features_added']['auto']}",
                    )
                self.after(0, done)
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Calibration Error", str(exc)))
            finally:
                self._busy = False

        threading.Thread(target=worker, daemon=True).start()

    def _start_validation_csv(self) -> None:
        p = filedialog.askopenfilename(title="Select Manual Counts CSV", filetypes=[("CSV files", "*.csv")])
        if not p or self._busy:
            return
        self._busy = True
        selected = self._selected_engines() or ["adaptive_learner", "yolo11_pose", "optical_flow", "hand_landmarks"]

        def worker():
            try:
                res = cv_library.validate_manual_csv(p, engine_ids=selected, progress=self._set_status)
                def done():
                    self._refresh_learning_panel()
                    if res["summary"]:
                        for row in self.learn_tree.get_children():
                            self.learn_tree.delete(row)
                        for s in res["summary"]:
                            self.learn_tree.insert("", "end", values=(
                                s.get("Engine", ""), s.get("Clips", 0), s.get("Verdict", ""),
                                s.get("Normalized Error %", ""), f"ICC: {s.get('ICC(2,1) Agreement', '')} | Bias: {s.get('Bias', '')}",
                            ))
                    messagebox.showinfo("Validation Done", f"Validated {len(res['rows'])} engine-clip evaluations.")
                self.after(0, done)
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Validation Error", str(exc)))
            finally:
                self._busy = False

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_diagnostics(self) -> None:
        info = cv_library.connect(APP_ROOT, verify_imports=True)
        status = cv_library.get_engine_status()
        lines = [
            f"Executable Root    : {info['app_dir']}",
            f"Local CV Library   : {info['cv_library_file']}",
            f"CV Package Sources : {', '.join(info['package_dirs'])}",
            f"Loaded Frameworks  : {info['versions']}",
            f"Import Errors      : {info['import_errors'] or 'None'}",
            "",
            "Registered Computer Vision Engines:",
            "-" * 72,
        ]
        for eid, (ok, msg) in status.items():
            mark = "READY" if ok else "OFF  "
            label = self.engines[eid].label if eid in self.engines else eid
            lines.append(f"[{mark}] {label:<38} -> {msg}")

        self.diag_text.delete("1.0", "end")
        self.diag_text.insert("1.0", "\n".join(lines))

    def _run_self_test(self) -> None:
        if self._busy:
            return
        self._busy = True

        def worker():
            try:
                import tempfile
                from tmbench.synth import make_video
                self._set_status(0.2, "Generating synthetic calibration clip...")
                with tempfile.TemporaryDirectory() as td:
                    vp = Path(td) / "selftest.mp4"
                    true_cnt = make_video(vp, hz=1.0)
                    res = cv_library.analyze_clip(
                        vp, 0.0, None,
                        engine_ids=["optical_flow", "adaptive_learner"],
                        save_results=False,
                        progress=self._set_status,
                    )
                    lines = [f"Self-Test True Cycles: {true_cnt:.1f}"]
                    for o in res["outcomes"]:
                        if o.get("ok"):
                            lines.append(f"  OK  {o['label']}: {o['summary']['movement_cycles']} cycles")
                        else:
                            lines.append(f"  ERR {o['label']}: {o.get('error')}")
                self.after(0, lambda: messagebox.showinfo("CV Self-Test Complete", "\n".join(lines)))
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Self-Test Error", str(exc)))
            finally:
                self._busy = False
                self._set_status(1.0, "Ready.")

        threading.Thread(target=worker, daemon=True).start()


def main() -> int:
    parser = argparse.ArgumentParser(description="InSight Time & Motion Engine (Pure Desktop EXE)")
    parser.add_argument("--test-cv", action="store_true", help="Verify local CV library + run smoke test.")
    parser.add_argument("--clip", type=str, help="Run headless analysis on a single video clip.")
    parser.add_argument("--start", type=float, default=0.0, help="Clip start time (seconds).")
    parser.add_argument("--end", type=float, default=None, help="Clip end time (seconds).")
    parser.add_argument("--batch", type=str, help="Run headless batch analysis on a folder.")
    parser.add_argument("--overwrite", action="store_true", help="Re-analyse already processed videos in batch.")
    parser.add_argument("--engines", nargs="+", default=["yolo11_pose", "optical_flow", "adaptive_learner"], help="Engine IDs.")
    args = parser.parse_args()

    if args.test_cv or args.clip or args.batch:
        return _run_cli(args)

    app = InSightEngineApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
