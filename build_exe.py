"""
Build script for Vehicle Tracking Visualizer EXE
=================================================
Creates a standalone .exe that:
  - Opens maximised (fullscreen)
  - Bundles ONLY required packages (no CUDA, no torch, no ultralytics)
  - Includes count_analysis.py + traffic_analysis_suite.py for report generation

Usage:
    python build_exe.py

Output:
    dist/VehicleTrackingVisualizer/VehicleTrackingVisualizer.exe
"""

import subprocess
import sys
import os

# ── Paths ──
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)  # e:\car_let\deep-oc

# External .py modules that count_analysis lazily imports
COUNT_ANALYSIS = os.path.join(PROJECT_ROOT, "count_analysis.py")
TRAFFIC_SUITE = os.path.join(PROJECT_ROOT, "traffic_analysis_suite.py")
INTERACTIVE_STITCH = os.path.join(PROJECT_ROOT, "interactive_stitching_lib.py")

# Verify critical files exist
for f in [COUNT_ANALYSIS, TRAFFIC_SUITE]:
    if not os.path.isfile(f):
        print(f"WARNING: {f} not found — report generation may not work in EXE")

# ── PyInstaller command ──
cmd = [
    sys.executable, "-m", "PyInstaller",
    "--name", "VehicleTrackingVisualizer",
    "--windowed",                        # No console window
    "--noconfirm",                        # Overwrite previous build
    "--clean",                            # Clean cache

    # ── Collect-all: grabs every submodule, data file & binary ──
    "--collect-all", "customtkinter",     # CTk themes/assets
    "--collect-all", "scipy",             # many internal Cython modules
    "--collect-all", "sklearn",           # many internal Cython + externals
    "--collect-all", "openpyxl",          # templates & sub-packages
    "--collect-all", "seaborn",           # data files
    "--collect-all", "matplotlib",        # backends, style files, fonts
    "--collect-all", "jaraco.text",       # pkg utilities
    "--collect-all", "jaraco.functools",
    "--collect-all", "jaraco.context",

    # ── Hidden imports (lazy imports PyInstaller still might miss) ──
    "--hidden-import", "PIL._tkinter_finder",

    # ── Bundle sibling .py modules as data (for lazy import at runtime) ──
    "--add-data", f"{COUNT_ANALYSIS};.",
    "--add-data", f"{TRAFFIC_SUITE};.",
]

# Only add interactive_stitching_lib if it exists
if os.path.isfile(INTERACTIVE_STITCH):
    cmd += ["--add-data", f"{INTERACTIVE_STITCH};."]

# ── EXCLUDE heavy packages we do NOT need ──
EXCLUDES = [
    "torch", "torchvision", "torchaudio",
    "ultralytics",
    "tensorflow", "keras",
    "onnxruntime", "onnx",
    "tensorrt",
    "cupy",
    "transformers", "huggingface_hub",
    "fastai",
    "xgboost", "lightgbm", "catboost",
    "dask",
    "IPython", "notebook", "jupyter",
    "pytest",
    "sphinx",
    "pip", "wheel",
    "boto3", "botocore",
    "fastreid",
    "boxmot", "boxmot1",
    "sam3",
    "segment_anything",
    "tqdm",  # not needed at runtime
    # Qt bindings — app uses tkinter, not Qt
    "PyQt5", "PyQt6", "PySide2", "PySide6",
    # Heavy optional deps pulled transitively
    "numba", "llvmlite",
    "zmq", "pyzmq",
    "sqlalchemy",
    "nacl",
    "win32com", "pythoncom", "pywintypes",
]
for pkg in EXCLUDES:
    cmd += ["--exclude-module", pkg]

# Entry point
cmd.append("main.py")

print("=" * 60)
print("  Building VehicleTrackingVisualizer.exe")
print("=" * 60)
print(f"\nCommand:\n  {' '.join(cmd)}\n")

os.chdir(HERE)
result = subprocess.run(cmd)
sys.exit(result.returncode)
