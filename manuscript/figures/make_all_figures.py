"""Regenerate every manuscript figure (PNG 600 dpi + editable SVG).

    python manuscript/figures/make_all_figures.py
"""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in sorted(HERE.glob("fig*_*.py")):
    print(f"--- {script.name}")
    runpy.run_path(str(script), run_name="__main__")
