"""Pre-estimation diagnostics of overlap and balance.

All quantities are computed from the covariates and the treatment indicator only (never from the outcome),
with a single logistic propensity model, so they are available before any effect is estimated and cannot be
tuned towards a desired estimate.

    d = diagnose(df, spec)           # dict of scalar diagnostics
    DIAGNOSTICS                      # ordered list of (key, description)

Groups:
  overlap   — share of treated units outside the common support of the controls (logit scale);
              overlap coefficient and Bhattacharyya distance between the logit-propensity densities of the arms;
              share of controls with e(X) below 0.01 ("irrelevant" controls that kernel/IPW must down-weight);
              share of treated with e(X) above 0.99 (units that IPW trimming would remove).
  weights   — effective sample size of the controls after normalised logistic IPW (untrimmed), absolute and
              relative to N0; maximum normalised control weight.
  balance   — mean and maximum |SMD| before any adjustment.
  size      — N1, N0, N1/N0.
  fit       — AUC of the logistic model (included for contrast: the hypothesis is that it does NOT predict accuracy).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .balance import balance_summary, effective_sample_size, smd_table
from .propensity import fit_propensity

DIAGNOSTICS: List[Tuple[str, str]] = [
    ("n_treated", "N1"),
    ("n_control", "N0"),
    ("ratio_n1_n0", "N1 / N0"),
    ("mean_abs_smd_before", "mean |SMD| before adjustment"),
    ("max_abs_smd_before", "max |SMD| before adjustment"),
    ("frac_treated_outside_support", "share of treated outside the control support (logit e)"),
    ("frac_control_e_lt_001", "share of controls with e(X) < 0.01"),
    ("frac_treated_e_gt_099", "share of treated with e(X) > 0.99"),
    ("overlap_coef", "overlap coefficient of logit-e densities (1 = identical)"),
    ("bhattacharyya", "Bhattacharyya distance of logit-e densities (0 = identical)"),
    ("ess_control_ipw", "ESS of controls after normalised logistic IPW (untrimmed)"),
    ("ess_control_ipw_rel", "ESS of controls / N0"),
    ("ess_control_per_treated", "ESS of controls / N1 (< 1: fewer usable controls than treated units)"),
    ("max_control_weight_share", "largest control weight / sum of control weights"),
    ("auc_lr", "AUC of the logistic propensity model"),
]


def _hist_overlap(a: np.ndarray, b: np.ndarray, bins: int = 60) -> Tuple[float, float]:
    """Overlap coefficient and Bhattacharyya distance of two samples via a shared histogram."""
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    edges = np.linspace(lo, hi, bins + 1)
    pa, _ = np.histogram(a, bins=edges, density=True)
    pb, _ = np.histogram(b, bins=edges, density=True)
    width = edges[1] - edges[0]
    pa, pb = pa * width, pb * width          # probability mass per bin
    ovl = float(np.minimum(pa, pb).sum())
    bc = float(np.sqrt(pa * pb).sum())
    bd = float(-np.log(max(bc, 1e-12)))
    return ovl, bd


def diagnose(df: pd.DataFrame, spec, seed: int = 0) -> Dict[str, float]:
    T = df[spec.treatment].astype(int).values
    tr, co = T == 1, T == 0
    ps = fit_propensity(df, spec, "lr", seed=seed)
    e, lg = ps.e, ps.logit

    # overlap on the logit scale
    lo, hi = lg[co].min(), lg[co].max()
    outside = float(np.mean((lg[tr] < lo) | (lg[tr] > hi)))
    ovl, bd = _hist_overlap(lg[tr], lg[co])

    # normalised IPW weights of controls (untrimmed)
    w_co = e[co] / (1 - e[co])
    w_co = w_co / w_co.sum()
    ess = effective_sample_size(w_co)

    # balance before adjustment
    bal = balance_summary(smd_table(df, T, np.ones(len(T)), spec.covariates, spec.continuous))

    n1, n0 = int(tr.sum()), int(co.sum())
    return {
        "n_treated": n1, "n_control": n0, "ratio_n1_n0": n1 / n0,
        "mean_abs_smd_before": bal["mean_abs_smd_before"], "max_abs_smd_before": bal["max_abs_smd_before"],
        "frac_treated_outside_support": outside,
        "frac_control_e_lt_001": float(np.mean(e[co] < 0.01)),
        "frac_treated_e_gt_099": float(np.mean(e[tr] > 0.99)),
        "overlap_coef": ovl, "bhattacharyya": bd,
        "ess_control_ipw": ess, "ess_control_ipw_rel": ess / n0, "ess_control_per_treated": ess / n1,
        "max_control_weight_share": float(w_co.max()),
        "auc_lr": ps.metrics["auc"],
    }
