# ps_selection.py
"""
Selection step for parcel sweep:
- compute overlap metrics for all atoms vs each analysis unit (parcel or merged unit)
- compute scores
- perform adaptive selection (subject-wise or global)
- save TSVs + diagnostic plots
"""

import os
from typing import Dict, Any

import numpy as np
import pandas as pd
import nibabel as nib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ps_io import (
    list_subject_atoms,
    load_atlas_and_labels,
    union_mask,
    make_units,
    pretty_units_log,
    assert_same_grid,
)
from ps_metrics import overlap_metrics, compute_score


# ---------------------------------------------------------------------
# Helpers for adaptive cutoffs and plotting
# ---------------------------------------------------------------------

def _compute_subject_cutoffs(df_unit: pd.DataFrame, cfg: Any) -> pd.Series:
    """
    For each subject, compute adaptive cutoff:

        cutoff_s = max(adaptive_score_min_abs,
                       adaptive_ratio * max_score_subject)

    Returns a Series indexed by subject.
    """
    r = cfg.adaptive_ratio
    score_min = cfg.adaptive_score_min_abs

    sub_max = df_unit.groupby("subject")["score"].max()
    cutoffs = (r * sub_max).clip(lower=score_min)
    return cutoffs  # index = subject


def _plot_subject_curves(
    df_unit: pd.DataFrame,
    subj_cutoffs: pd.Series,
    unit_label: str,
    unit_dir: str,
) -> None:
    """
    For each subject: score vs atom_id, subject-specific cutoff line,
    selected atoms circled (our "test style" figure).
    """
    plots_dir = os.path.join(unit_dir, "adaptive_plots_subject")
    os.makedirs(plots_dir, exist_ok=True)

    for subj, df_sub in df_unit.groupby("subject"):
        df_sub = df_sub.sort_values("atom_id").reset_index(drop=True)
        cutoff_s = float(subj_cutoffs.loc[subj])

        mask_sel = df_sub["score"] >= cutoff_s

        x = df_sub["atom_id"].values
        y = df_sub["score"].values

        plt.figure(figsize=(6, 4))

        # all atoms
        plt.scatter(x, y, s=25, alpha=0.5, label="all atoms")

        # selected atoms
        df_keep = df_sub[mask_sel]
        if not df_keep.empty:
            plt.scatter(
                df_keep["atom_id"].values,
                df_keep["score"].values,
                s=60,
                facecolors="none",
                edgecolors="red",
                linewidths=1.2,
                label="selected",
            )

        plt.axhline(cutoff_s, color="red", linestyle="--", linewidth=1)
        plt.text(
            0.01,
            cutoff_s + 0.01,
            f"cutoff ≈ {cutoff_s:.2f}",
            color="red",
            fontsize=8,
            transform=plt.gca().get_yaxis_transform(),
        )

        plt.xlabel("Atom ID")
        plt.ylabel("Score")
        plt.title(f"{unit_label} • Subject {subj}")
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8)

        out_png = os.path.join(plots_dir, f"scores_parcel_subject_{subj}.png")
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()


def _plot_global_scatter(
    df_unit: pd.DataFrame,
    global_cutoff: float,
    unit_label: str,
    unit_dir: str,
) -> None:
    """
    Pooled scatter: all atoms across subjects, color = score,
    one global cutoff line (median of subject cutoffs).
    """
    plots_dir = os.path.join(unit_dir, "adaptive_plots_global")
    os.makedirs(plots_dir, exist_ok=True)

    df_plot = df_unit.copy()

    subjects = sorted(df_plot["subject"].unique())
    n_subj = len(subjects)
    subj_to_idx = {s: i for i, s in enumerate(subjects)}

    df_plot["subj_idx"] = df_plot["subject"].map(subj_to_idx)
    jitter_scale = 0.12
    df_plot["x_jittered"] = (
        df_plot["atom_id"].astype(float)
        + jitter_scale * (df_plot["subj_idx"] - (n_subj - 1) / 2.0)
    )

    width, height = 7, 4.5
    max_score = df_plot["score"].max()
    y_max = max(0.3, max_score * 1.1)

    plt.figure(figsize=(width, height), dpi=200)
    sc = plt.scatter(
        df_plot["x_jittered"],
        df_plot["score"],
        c=df_plot["score"],
        cmap="magma",
        vmin=0,
        vmax=max_score if max_score > 0 else 1,
        s=30,
        alpha=0.8,
        linewidths=0,
    )

    ax = plt.gca()
    ax.axhline(global_cutoff, color="red", linestyle="--", linewidth=1.3)
    ax.text(
        0.01,
        global_cutoff + 0.01,
        f"cutoff ≈ {global_cutoff:.2f}",
        color="red",
        fontsize=9,
        transform=ax.get_yaxis_transform(),
    )

    ax.set_xlabel("Atom pool (jittered by subject)", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(f"{unit_label} — global selection view", fontsize=12, weight="bold")
    ax.set_xticks([])
    ax.set_ylim(0, y_max)
    ax.tick_params(axis="both", labelsize=9)
    ax.grid(True, alpha=0.25, linewidth=0.4)

    cbar = plt.colorbar(sc)
    cbar.set_label("Score", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    fig_path = os.path.join(plots_dir, "global_scatter_scores.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()


# ---------------------------------------------------------------------
# Main selection function
# ---------------------------------------------------------------------

def run_selection(cfg: Any) -> Dict[str, pd.DataFrame]:
    """
    Step 1: compute metrics and adaptive selection.

    selection_mode:
      - "subject": subject-wise adaptive selection (one cutoff per subject)
      - "global" : pooled adaptive selection (one cutoff per unit)

    For each analysis unit (parcel or merged unit) we:
      - compute overlap metrics for ALL atoms
      - compute scores
      - compute subject cutoffs and a global cutoff
      - save:
          metrics_all.tsv
          selected_atoms.tsv
          adaptive_plots_subject/*.png
          adaptive_plots_global/global_scatter_scores.png
    """
    os.makedirs(cfg.run_dir, exist_ok=True)

    # discover atoms
    df_atoms = list_subject_atoms(cfg)
    if df_atoms.empty:
        raise SystemExit(f"No atoms found under {cfg.root}")

    print(
        f"• Discovered {len(df_atoms)} atoms across "
        f"{df_atoms['subject'].nunique()} subjects"
    )

    # atlas & labels
    atlas_img, labels_df = load_atlas_and_labels(cfg)
    # grid sanity
    first_atom_img = nib.load(df_atoms.iloc[0]["path"])
    assert_same_grid(first_atom_img, atlas_img)

    # units
    units_df = make_units(labels_df, cfg)
    print("\n• Analysis units constructed.")
    pretty_units_log(units_df, labels_df)

    # ---- ATOM CACHE: load each atom at most once in this step ----
    atom_cache: Dict[str, nib.Nifti1Image] = {}

    def get_atom_img(path: str) -> nib.Nifti1Image:
        img = atom_cache.get(path)
        if img is None:
            img = nib.load(path)
            atom_cache[path] = img
        return img

    per_unit_selected: Dict[str, pd.DataFrame] = {}

    # Loop over units (parcels / merged parcels)
    for _, u in units_df.iterrows():
        gid = u["gid"]
        ids = [int(x) for x in u["ids"].split(",")]
        unit_label = u["label"]
        unit_src = str(u["source"])  # kept for logging, not used in logic

        unit_dir = os.path.join(cfg.run_dir, gid)
        os.makedirs(unit_dir, exist_ok=True)

        tsv_all = os.path.join(unit_dir, "metrics_all.tsv")
        tsv_sel = os.path.join(unit_dir, "selected_atoms.tsv")

        # mask for this unit (Nifti image, passed to overlap_metrics)
        unit_mask = union_mask(atlas_img, ids)

        # metrics for all atoms (NO guards; everything goes into scoring)
        rows = []
        n_atoms = len(df_atoms)
        print(
            f"\n  • Unit {gid} ({unit_label}): "
            f"computing metrics for {n_atoms} atoms..."
        )

        for i, (_, ar) in enumerate(df_atoms.iterrows()):
            img = get_atom_img(ar["path"])
            m = overlap_metrics(img, unit_mask, cfg)
            rows.append(
                dict(
                    subject=ar["subject"],
                    atom_id=int(ar["atom_id"]),
                    variant=ar.get("variant", "orig"),
                    path=ar["path"],
                    **m,
                )
            )

            # simple progress every 50 atoms
            if i % 50 == 0:
                print(f"    processed {i}/{n_atoms} atoms", flush=True)

        print(f"    processed {n_atoms}/{n_atoms} atoms", flush=True)

        if not rows:
            # save empty placeholders if something went very wrong
            pd.DataFrame(columns=["subject", "atom_id", "variant", "path"]).to_csv(
                tsv_all, sep="\t", index=False
            )
            pd.DataFrame(columns=["subject", "atom_id", "variant", "path"]).to_csv(
                tsv_sel, sep="\t", index=False
            )
            continue

        df_unit = pd.DataFrame(rows)

        # SCORE
        df_unit["score"] = compute_score(df_unit, cfg)
        df_unit.to_csv(tsv_all, sep="\t", index=False)

        # ADAPTIVE CUTOFFS
        subj_cutoffs = _compute_subject_cutoffs(df_unit, cfg)
        global_cutoff = float(subj_cutoffs.median())

        # PLOTS: always make both subject curves and global scatter
        _plot_subject_curves(df_unit, subj_cutoffs, unit_label, unit_dir)
        _plot_global_scatter(df_unit, global_cutoff, unit_label, unit_dir)

        # SELECTION: follow cfg.selection_mode
        mode = getattr(cfg, "selection_mode", "subject").lower()

        if mode == "global":
            # keep all atoms above the global cutoff
            df_sel = df_unit[df_unit["score"] >= global_cutoff].copy()
        else:
            # subject-wise: each subject uses its own cutoff,
            # and we enforce at least adaptive_min_atoms per subject
            selected_rows = []
            for subj, df_sub in df_unit.groupby("subject"):
                cutoff_s = float(subj_cutoffs.loc[subj])
                df_sub = df_sub.sort_values("score", ascending=False).reset_index(
                    drop=True
                )
                mask = df_sub["score"] >= cutoff_s

                # ensure at least adaptive_min_atoms if possible
                if mask.sum() < cfg.adaptive_min_atoms:
                    mask.iloc[: min(cfg.adaptive_min_atoms, len(df_sub))] = True

                df_keep = df_sub[mask].copy()
                df_keep["cutoff_subject"] = cutoff_s
                selected_rows.append(df_keep)

            df_sel = (
                pd.concat(selected_rows, ignore_index=True)
                if selected_rows
                else pd.DataFrame(columns=df_unit.columns)
            )

        # add unit metadata and save
        df_sel = df_sel.assign(
            unit_gid=gid,
            unit_label=unit_label,
            unit_ids=",".join(map(str, ids)),
        )
        df_sel.to_csv(tsv_sel, sep="\t", index=False)
        per_unit_selected[gid] = df_sel

    total_kept = sum(len(v) for v in per_unit_selected.values())
    print(
        f"\n• Selection done in mode='{cfg.selection_mode}': "
        f"{total_kept} atoms kept across {len(per_unit_selected)} units."
    )
    return per_unit_selected
