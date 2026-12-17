"""Builds `InSight_Engine.exe` — a Pure Native Windows Analysis Engine EXE (NO Streamlit).

Bundles only the lightweight Python 3.12 runtime, standard library, Tkinter GUI,
Pandas, NumPy, Matplotlib, and Pillow into `InSight_Engine.exe` + `_runtime/`.

All Computer Vision & Deep Learning libraries (Ultralytics YOLOv11, PyTorch, OpenCV,
MediaPipe, SciPy, RepNet, TransRAC) and `cv_library.py` / `tmbench/` stay external
on disk so the EXE loads and invokes the local CV library dynamically.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SKIP_STDLIB = {
    "antigravity", "this", "test", "idlelib", "turtle", "turtledemo",
    "curses", "_curses", "_curses_panel", "crypt", "_crypt", "fcntl", "grp", "nis",
    "ossaudiodev", "posix", "pty", "pwd", "readline", "resource", "spwd", "syslog",
    "termios", "_posixshmem", "_posixsubprocess", "_aix_support", "_osx_support",
    "ensurepip", "msilib", "dbm", "_dbm", "_gdbm",
}


def _stdlib_hidden_imports() -> list[str]:
    mods: list[str] = []
    for name in sorted(sys.stdlib_module_names):
        if name in SKIP_STDLIB:
            continue
        if name.startswith("_") and name not in ("_ctypes", "_ssl", "_sqlite3", "_socket", "_json", "_csv", "_tkinter"):
            continue
        mods.append(name)
    mods.extend([
        "ctypes.wintypes",
        "concurrent.futures",
        "urllib.request",
        "urllib.parse",
        "urllib.error",
        "xml.etree.ElementTree",
        "xml.dom.minidom",
        "html.parser",
        "http.client",
        "http.server",
        "importlib.metadata",
        "importlib.resources",
        "multiprocessing.pool",
        "tkinter",
        "tkinter.ttk",
        "tkinter.filedialog",
        "tkinter.messagebox",
        "unittest",
        "unittest.mock",
        "email.mime.text",
        "email.mime.multipart",
        "logging.handlers",
        "logging.config",
    ])
    return sorted(set(mods))


def main() -> int:
    ap = argparse.ArgumentParser(description="Build slim windowed InSight_Engine.exe")
    ap.add_argument("--standalone", action="store_true", help="Bundle OpenCV and SciPy into _runtime/ so no .venv is needed on a clean laptop.")
    args, _ = ap.parse_known_args()

    venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_py if venv_py.exists() else sys.executable)

    env = os.environ.copy()

    dist_dir = ROOT / "_exe_dist"
    work_dir = ROOT / "_exe_build"
    spec_dir = ROOT

    for d in (dist_dir, work_dir):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    cmd = [
        py_exe, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--contents-directory", "_runtime",
        "--windowed",
        "--name", "InSight_Engine",
        "--distpath", str(dist_dir),
        "--workpath", str(work_dir),
        "--specpath", str(spec_dir),
        "--collect-data", "tzdata",
        "--collect-submodules", "PIL",
        "--collect-submodules", "unittest",
        "--collect-submodules", "concurrent",
        "--collect-submodules", "ctypes",
        "--collect-submodules", "xml",
        "--collect-submodules", "http",
        "--collect-submodules", "urllib",
        "--collect-submodules", "email",
        "--collect-submodules", "importlib",
        "--collect-submodules", "html",
        "--collect-submodules", "logging",
        "--collect-submodules", "multiprocessing",
        "--hidden-import", "PIL._tkinter_finder",
        "--hidden-import", "matplotlib.backends.backend_tkagg",
    ]

    for m in _stdlib_hidden_imports():
        cmd.extend(["--hidden-import", m])

    # Keep Web/Streamlit frameworks and heavy optional DL packages OUTSIDE the EXE
    excludes = [
        "cv_library", "tmbench",
        "streamlit", "altair", "pyarrow", "uvicorn", "starlette", "tornado",
        "ultralytics", "ultralytics_thop",
        "torch", "torchvision", "torchaudio",
        "tensorflow", "tensorboard", "keras", "tf_keras",
        "timm", "einops",
        "huggingface_hub", "safetensors", "hf_xet",
        "h5py", "grpc", "yt_dlp",
    ]
    if not args.standalone:
        excludes.extend(["mediapipe", "cv2", "scipy"])
    else:
        cmd.extend(["--hidden-import", "cv2", "--hidden-import", "scipy.signal", "--hidden-import", "scipy.ndimage", "--hidden-import", "scipy.optimize"])
        excludes.append("mediapipe")

    for ex in excludes:
        cmd.extend(["--exclude-module", ex])

    cmd.append(str(ROOT / "pure_engine_app.py"))

    print("Building pure native InSight_Engine.exe + _runtime/ (Zero Streamlit) ...")
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if proc.returncode != 0:
        print(f"PyInstaller failed with exit code {proc.returncode}")
        return proc.returncode

    built_dir = dist_dir / "InSight_Engine"
    built_exe = built_dir / "InSight_Engine.exe"
    built_rt = built_dir / "_runtime"

    target_exe = ROOT / "InSight_Engine.exe"
    target_rt = ROOT / "_runtime"

    if target_exe.exists():
        target_exe.unlink()
    shutil.copy2(built_exe, target_exe)

    if target_rt.exists():
        # Copy/update runtime files cleanly; avoid failing on transient Windows Defender locks on unchanged .pyd files
        def _copy_if_needed(src, dst):
            if Path(dst).exists():
                try:
                    if Path(src).stat().st_size == Path(dst).stat().st_size:
                        return dst
                except OSError:
                    pass
            try:
                return shutil.copy2(src, dst)
            except PermissionError:
                return dst
        shutil.copytree(built_rt, target_rt, dirs_exist_ok=True, copy_function=_copy_if_needed)
    else:
        shutil.copytree(built_rt, target_rt)

    size_mb = target_exe.stat().st_size / (1024 * 1024)
    print(f"\n[SUCCESS] Built {target_exe} ({size_mb:.1f} MB) + _runtime/")

    for d in (dist_dir, work_dir):
        shutil.rmtree(d, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
