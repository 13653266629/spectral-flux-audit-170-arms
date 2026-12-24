# -*- coding: utf-8 -*-
"""Rebuild headline statistics from data/arms_summary_L40.csv.

Requires: Python 3.10+, numpy, scipy.
Usage: python code/rebuild_statistics.py
"""
from pathlib import Path
import csv
import json
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "arms_summary_L40.csv"
OUT = ROOT / "data" / "reproduced_statistics.json"


def f(row, key):
    return float(row[key])


def main():
    rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
    disc = [
        r for r in rows
        if not r["arm"].startswith(("g3_", "g3c_", "sanity_", "bsp_R1_cnn_mu1_"))
        and r["arm"] not in {"bsp_R2_cnn_mu1_s3", "bsp_R2_cnn_mu1_s4"}
    ]
    dev_e = np.array([f(r, "dev_E") for r in disc])
    dev_pi = np.array([f(r, "dev_Pi") for r in disc])
    err_a = np.array([f(r, "abs_1_minus_A_Pi") for r in disc])
    sp = stats.spearmanr(dev_e, dev_pi)
    sp_a = stats.spearmanr(dev_e, err_a)
    lin = stats.linregress(err_a, dev_pi)
    low = sorted(disc, key=lambda r: f(r, "dev_E"))[:12]
    out = {
        "n_rows_csv": len(rows),
        "n_discovery": len(disc),
        "spearman_devE_devPi": {"rho": float(sp.statistic), "p": float(sp.pvalue), "n": len(disc)},
        "spearman_devE_abs1mA": {"rho": float(sp_a.statistic), "p": float(sp_a.pvalue), "n": len(disc)},
        "linear_devPi_vs_abs1mA": {
            "slope": float(lin.slope), "intercept": float(lin.intercept),
            "pearson_r": float(lin.rvalue), "r2": float(lin.rvalue ** 2), "n": len(disc),
        },
        "low_devE_12": [
            {"arm": r["arm"], "dataset": r["dataset"], "unroll": r["unroll"],
             "dev_E": f(r, "dev_E"), "dev_Pi": f(r, "dev_Pi")}
            for r in low
        ],
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in out if k != "low_devE_12"}, indent=2))


if __name__ == "__main__":
    main()
