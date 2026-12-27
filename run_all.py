"""Rebuild every number, figure and the web page. About one minute."""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
for s in ("build_data", "01_choose", "02_test", "03_checks", "04_tool_data", "05_figures"):
    print(f"\n== {s}", flush=True)
    subprocess.run([sys.executable, str(here / "src" / f"{s}.py")], check=True)
