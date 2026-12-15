"""Loading of the datasets in a single form: DataFrame + DatasetSpec."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

LALONDE_COVARIATES = ["age", "educ", "black", "hispan", "married", "nodegree", "re74", "re75"]
# Dehejia & Wahba (1999) specification of the propensity model (LR+):
LALONDE_DW_EXTRA = ["u74", "u75"]  # zero-earnings indicators; squared terms are added in propensity.py
IHDP_COVARIATES = [f"x{i}" for i in range(1, 26)]


@dataclass
class DatasetSpec:
    name: str
    treatment: str
    outcome: str
    covariates: List[str]
    continuous: List[str]              # for the second moments in entropy balancing and the SMD denominator
    true_att: Optional[float] = None   # known reference value (IHDP: from mu0/mu1; NSW experiment: 1794.34)
    rep: Optional[int] = None
    extra_ps_covariates: List[str] = field(default_factory=list)  # for LR+ (DW specification)
    squared_terms: List[str] = field(default_factory=list)        # for LR+


_LALONDE_FILES = {
    "lalonde_dw_psid": "lalonde_dw_psid.csv",
    "lalonde_dw_cps": "lalonde_dw_cps.csv",
    "lalonde_nsw_exp": "lalonde_nsw_exp.csv",
}


def list_datasets() -> List[str]:
    return list(_LALONDE_FILES) + ["ihdp", "acic2016"]


def load_dataset(name: str, rep: Optional[int] = None, data_dir: Path = DATA_DIR,
                 setting: Optional[int] = None):
    """Return (df, spec). For ihdp the replication number 1..100 is required;
    for acic2016 both the setting (1..77) and the replication (1..100) are required
    (files produced by data/acic2016/export_acic2016.R)."""
    if name == "acic2016":
        if rep is None or setting is None:
            raise ValueError("for acic2016 pass setting=1..77 and rep=1..100")
        return _load_acic2016(setting, rep, data_dir)
    if name in _LALONDE_FILES:
        df = pd.read_csv(data_dir / "lalonde" / _LALONDE_FILES[name])
        spec = DatasetSpec(
            name=name, treatment="treat", outcome="re78",
            covariates=LALONDE_COVARIATES,
            continuous=["age", "educ", "re74", "re75"],
            true_att=1794.34,   # experimental benchmark of DW 1999 (NSW treated − NSW control)
            extra_ps_covariates=LALONDE_DW_EXTRA,
            squared_terms=["age", "educ", "re74", "re75"],
        )
        return df.reset_index(drop=True), spec

    if name == "ihdp":
        if rep is None:
            raise ValueError("for ihdp pass rep=1..100")
        all_ = _load_ihdp_all(data_dir)
        df = all_[all_["rep"] == rep].sort_values("idx").reset_index(drop=True)
        if df.empty:
            raise ValueError(f"replication {rep} is missing")
        true_att = float((df["mu1"] - df["mu0"])[df["treat"] == 1].mean())
        spec = DatasetSpec(
            name="ihdp", treatment="treat", outcome="y_factual",
            covariates=IHDP_COVARIATES,
            continuous=[f"x{i}" for i in range(1, 7)],
            true_att=true_att, rep=rep,
        )
        return df, spec

    raise ValueError(f"unknown dataset: {name}; available: {list_datasets()}")


_ACIC_CACHE = {}


def _load_acic2016(setting: int, rep: int, data_dir: Path):
    """ACIC 2016 (Dorie et al. 2019): shared covariates + one simulation file per (setting, rep).

    Covariates: the numeric design from export_acic2016.R (one-hot coded categoricals); columns with more than
    ten distinct values are treated as continuous (second moments in entropy balancing, SMD denominator).
    True ATT of the replication = mean(mu1 - mu0 | z = 1).
    """
    acic_dir = data_dir / "acic2016"
    key = str(acic_dir)
    if key not in _ACIC_CACHE:
        X = pd.read_csv(acic_dir / "covariates.csv.gz")
        cont = [c for c in X.columns if X[c].nunique() > 10]
        _ACIC_CACHE[key] = (X, cont)
    X, cont = _ACIC_CACHE[key]
    sim_path = acic_dir / "sims" / f"s{setting:02d}_r{rep:03d}.csv.gz"
    if not sim_path.exists():
        raise FileNotFoundError(f"{sim_path} is missing: run Rscript data/acic2016/export_acic2016.R "
                                f"--settings {setting} --reps {rep}")
    sim = pd.read_csv(sim_path)
    df = pd.concat([sim.rename(columns={"z": "treat"}), X], axis=1)
    true_att = float((df["mu1"] - df["mu0"])[df["treat"] == 1].mean())
    spec = DatasetSpec(
        name=f"acic2016_s{setting:02d}", treatment="treat", outcome="y",
        covariates=list(X.columns), continuous=cont, true_att=true_att, rep=rep,
    )
    return df, spec


_IHDP_CACHE = {}


def _load_ihdp_all(data_dir: Path) -> pd.DataFrame:
    key = str(data_dir)
    if key not in _IHDP_CACHE:
        _IHDP_CACHE[key] = pd.read_csv(data_dir / "ihdp" / "ihdp_npci_1-100.csv.gz")
    return _IHDP_CACHE[key]
