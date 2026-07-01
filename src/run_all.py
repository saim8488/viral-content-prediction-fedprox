"""End-to-end orchestrator: EDA -> experiments -> visualisation -> report.

Usage (from project/ directory):
    python -m src.run_all

This is what you would run on a fresh machine after `pip install -r requirements.txt`
and placing the four CSVs + three JSONs into project/data/.
"""
from __future__ import annotations
import time

from . import eda
from . import experiments
from . import visualize
from . import report


def main():
    t0 = time.time()
    print("[1/4] EDA ...")
    eda.run_eda()
    print(f"     done in {time.time() - t0:.1f}s")

    t1 = time.time()
    print("[2/4] Experiments ...")
    experiments.main()
    print(f"     done in {time.time() - t1:.1f}s")

    t2 = time.time()
    print("[3/4] Dashboard + figures ...")
    visualize.make_all()
    print(f"     done in {time.time() - t2:.1f}s")

    t3 = time.time()
    print("[4/4] IEEE report (.docx) ...")
    report.build_report()
    print(f"     done in {time.time() - t3:.1f}s")

    print(f"\nALL DONE in {time.time() - t0:.1f}s total")


if __name__ == "__main__":
    main()
