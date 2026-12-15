# ps_groupmaps.py
import os
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import pandas as pd
import nibabel as nib

from ps_io import load_atlas_and_labels, union_mask


def _subject_probability_map(
    df_sel: pd.DataFrame,
    atlas_img: nib.Nifti1Image,
    unit_mask_img: nib.Nifti1Image,
    cfg: Any,
) -> Optional[nib.Nifti1Image]:
    """
    Build WHOLE-BRAIN subject-based probability map from selected atoms:

        probSubj(x) = (#subjects with ANY active voxel at x) / (N_subjects)

    Notes
    -----
    - "active voxel" is defined as |atom(x)| > cfg.active_thresh (if abs enabled)
      or atom(x) > cfg.active_thresh (if abs disabled).
    - If cfg.group_within_parcel_only is True, we zero voxels outside the unit.
    - Output range: [0, 1]
    """
    if df_sel is None or df_sel.empty:
        return None

    unit_mask = unit_mask_img.get_fdata() > 0

    use_abs = bool(getattr(cfg, "group_use_abs", True))
    thr = float(getattr(cfg, "active_thresh", 0.0))
    within_only = bool(getattr(cfg, "group_within_parcel_only", False))

    subjects = sorted(df_sel["subject"].astype(str).unique().tolist())
    n_subj = len(subjects)
    if n_subj == 0:
        return None

    # determine reference shape/affine from atlas
    shape = atlas_img.shape
    subj_count = np.zeros(shape, dtype=np.float32)

    for subj in subjects:
        df_s = df_sel[df_sel["subject"].astype(str) == subj]
        if df_s.empty:
            continue

        # union mask over atoms for this subject
        subj_union = np.zeros(shape, dtype=bool)
        for _, r in df_s.iterrows():
            img = nib.load(r["path"])
            dat = img.get_fdata()
            if use_abs:
                dat = np.abs(dat)

            if thr > 0:
                active = dat > thr
            else:
                active = dat != 0

            if within_only:
                active = active & unit_mask

            subj_union |= active

        subj_count += subj_union.astype(np.float32)

    prob = subj_count / float(n_subj) if n_subj > 0 else np.zeros(shape, dtype=np.float32)

    # if within_only is False, we still may want to keep full-brain probability;
    # leaving as-is by design.

    return nib.Nifti1Image(prob.astype(np.float32), atlas_img.affine, atlas_img.header)


def run_groupmaps(cfg: Any, per_unit_selected: Dict[str, pd.DataFrame]):
    """
    Group maps step (simplified):
      - For each unit, save ONLY the subject-based probability map:
            group_probSubj.nii.gz

    Removed outputs (by request):
      - group_mean.nii.gz
      - group_count.nii.gz
      - all PNGs
    """
    atlas_img, labels_df = load_atlas_and_labels(cfg)

    if not per_unit_selected:
        print("• Group maps step: no selected atoms provided; skipping.")
        return

    for gid, df_sel in per_unit_selected.items():
        if df_sel is None or df_sel.empty:
            continue

        unit_ids = sorted(
            set(
                int(x)
                for s in df_sel["unit_ids"].unique()
                for x in str(s).split(",")
                if str(x).strip() != ""
            )
        )
        unit_label = df_sel["unit_label"].iloc[0]
        unit_dir = os.path.join(cfg.run_dir, gid)
        os.makedirs(unit_dir, exist_ok=True)

        unit_mask_img = union_mask(atlas_img, unit_ids)

        prob_img = _subject_probability_map(df_sel, atlas_img, unit_mask_img, cfg)
        if prob_img is None:
            continue

        out_nii = os.path.join(unit_dir, "group_probSubj.nii.gz")
        nib.save(prob_img, out_nii)

    print("• Group maps step finished (saved: group_probSubj only).")
