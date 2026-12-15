"""make_diagnostics.py — pre-estimation diagnostics (psmbench.diagnostics) for every dataset.

    python make_diagnostics.py [--out results/final/tables]

Writes T6_diagnostics.csv / .md: one column per dataset (IHDP: replications share X and T, so the
diagnostics are identical across replications; replication 1 is reported).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from psmbench import load_dataset  # noqa: E402
from psmbench.diagnostics import DIAGNOSTICS, diagnose  # noqa: E402

DATASETS = [("lalonde_dw_psid", None), ("lalonde_dw_cps", None), ("lalonde_nsw_exp", None), ("ihdp", 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final/tables")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cols = {}
    for name, rep in DATASETS:
        df, spec = load_dataset(name, rep=rep)
        cols[name] = diagnose(df, spec)
    tab = pd.DataFrame(cols).loc[[k for k, _ in DIAGNOSTICS]]
    tab.insert(0, "description", [d for _, d in DIAGNOSTICS])
    tab.index.name = "diagnostic"
    tab.to_csv(out / "T6_diagnostics.csv", float_format="%.4f")
    with open(out / "T6_diagnostics.md", "w") as f:
        f.write(tab.to_markdown(floatfmt=".3f"))
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
