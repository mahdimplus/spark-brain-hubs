# ps_metrics.py
from typing import Any, Dict

import numpy as np
import pandas as pd
import nibabel as nib


def active_mask(data: np.ndarray, thr: float) -> np.ndarray:
    return (data > thr) if thr > 0 else (data != 0)


def overlap_metrics(
    atom_img: nib.Nifti1Image,
    unit_mask: nib.Nifti1Image,
    cfg: Any,
) -> Dict:
    """
    Compute overlap / intensity metrics for a single atom vs unit mask.
    """
    a = atom_img.get_fdata()
    p = unit_mask.get_fdata() > 0
    if cfg.use_abs_metrics:
        a = np.abs(a)

    A = active_mask(a, cfg.active_thresh)
    I = A & p

    n_inter = int(I.sum())
    n_parcel = int(p.sum())
    n_atom = int(A.sum())
    dice = (2.0 * n_inter) / (n_parcel + n_atom) if (n_parcel + n_atom) > 0 else 0.0
    uni = (A | p).sum()
    jacc = n_inter / uni if uni > 0 else 0.0
    cov_parcel = n_inter / n_parcel if n_parcel > 0 else 0.0
    cov_atom = n_inter / n_atom if n_atom > 0 else 0.0

    if n_inter > 0:
        vals = a[I]
        mean_abs = float(vals.mean())
        peak_abs = float(vals.max())
    else:
        mean_abs = 0.0
        peak_abs = 0.0

    return dict(
        dice=dice,
        jaccard=jacc,
        cov_parcel=cov_parcel,
        cov_atom=cov_atom,
        n_inter=n_inter,
        n_parcel=n_parcel,
        n_atom=n_atom,
        mean_abs=mean_abs,
        peak_abs=peak_abs,
    )


def compute_score(df_f: pd.DataFrame, cfg: Any) -> pd.Series:
    """
    Simpler score:
        Score = 0.7 * Dice
              + 0.3 * ( Mean|Z| / max_subject(Mean|Z|) )

    - Mean|Z| is df_f["mean_abs"] (mean absolute value inside parcel)
    - max_subject(Mean|Z|) is taken per subject to normalize 0..1
    """
    # per-subject max Mean|Z|
    mx = (
        df_f.groupby("subject")["mean_abs"]
        .transform("max")
        .replace(0, np.nan)
    )

    norm_int = (df_f["mean_abs"] / mx).fillna(0.0)  # ∈ [0, 1]

    score = 0.7 * df_f["dice"] + 0.3 * norm_int
    return score

