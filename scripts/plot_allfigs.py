"""Generate all figures at once."""

import subprocess
from pathlib import Path

figs = Path(__file__).parent

for fig in figs.glob("*.py"):
    if not fig.name.startswith("plot_"):
        continue
    if fig.name == "plot_allfigs.py":
        continue
    print(f"Running {fig.name}")
    subprocess.run(["python", fig], check=True)