# ps_clustering_v2.py
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import nibabel as nib
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

from ps_io import load_atlas_and_labels, union_mask

# SciPy required for dendrogram + distance cut
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster


# ============================================================
# Utilities
# ============================================================

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _load_selected_volumes(df_sel: pd.DataFrame) -> List[np.ndarray]:
    vols: List[np.ndarray] = []
    for _, r in df_sel.iterrows():
        img = nib.load(str(r["path"]))
        vols.append(img.get_fdata().astype(np.float32))
    return vols


def _build_X_from_vols(
    vols: List[np.ndarray],
    unit_mask: np.ndarray,
    use_abs: bool = True,
    zscore: bool = True,
) -> np.ndarray:
    m = unit_mask.astype(bool)
    X = np.vstack([(np.abs(v) if use_abs else v)[m] for v in vols])

    if zscore and X.shape[0] > 1:
        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True)
        sd[sd == 0] = 1.0
        X = (X - mu) / sd
    return X


def _plot_pca_all_selected(X: np.ndarray, labels: np.ndarray, out_png: str, title: str):
    if X.shape[0] < 2:
        return
    pca = PCA(n_components=2, random_state=0)
    X2 = pca.fit_transform(X)

    plt.figure(figsize=(7.0, 6.0), dpi=170)
    for c in sorted(set(labels.tolist())):
        idx = labels == c
        plt.scatter(X2[idx, 0], X2[idx, 1], s=38, alpha=0.85, label=f"c{c}")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def _plot_dendrogram_full(Z: np.ndarray, out_png: str, title: str, cut_y: Optional[float] = None):
    plt.figure(figsize=(16, 6), dpi=160)
    dendrogram(Z, no_labels=True)
    if cut_y is not None:
        plt.axhline(float(cut_y), linestyle="--", linewidth=1.8)
    plt.title(title)
    plt.xlabel("Selected atoms (leaf order)")
    plt.ylabel("Ward distance")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def _save_maps_mean_probsubj(
    vols: List[np.ndarray],
    labels: np.ndarray,
    df_sel: pd.DataFrame,
    atlas_img: nib.Nifti1Image,
    unit_mask: np.ndarray,
    unit_label: str,
    out_dir: str,
    cfg: Any,
    prefix: str,
):
    """
    For each cluster:
      - {prefix}_k{K}_cXX_mean.nii.gz (+ png)
      - {prefix}_k{K}_cXX_probSubj.nii.gz (+ png)
    """
    try:
        from nilearn import plotting
        have_plot = True
    except Exception:
        have_plot = False

    use_abs = bool(getattr(cfg, "cluster_use_abs", True))
    do_prob_subj = bool(getattr(cfg, "cluster_prob_subject", True))
    dpi = int(getattr(cfg, "png_dpi", 130))

    vols_arr = np.stack(vols, axis=0)
    mask_img = nib.Nifti1Image(unit_mask.astype(np.int16), atlas_img.affine, atlas_img.header)

    clusters = sorted(set(labels.tolist()))
    K = len(clusters)

    for c in clusters:
        idx = np.where(labels == c)[0]
        if idx.size == 0:
            continue

        base = f"{prefix}_k{K}_c{int(c):02d}"
        cluster_vols = vols_arr[idx]
        cluster_meta = df_sel.iloc[idx]

        # mean
        mean_vol = (np.abs(cluster_vols).mean(axis=0) if use_abs else cluster_vols.mean(axis=0)).astype(np.float32)
        mean_img = nib.Nifti1Image(mean_vol, atlas_img.affine, atlas_img.header)
        mean_nii = os.path.join(out_dir, f"{base}_mean.nii.gz")
        nib.save(mean_img, mean_nii)

        # probSubj
        prob_img = None
        if do_prob_subj:
            subjects = sorted(cluster_meta["subject"].astype(str).unique())
            n_subj = len(subjects)
            if n_subj > 0:
                subj_hits = np.zeros((n_subj,) + mean_vol.shape, dtype=np.float32)
                for si, s in enumerate(subjects):
                    rows = cluster_meta["subject"].astype(str) == s
                    dat = cluster_vols[rows.values]
                    dat = np.abs(dat) if use_abs else dat
                    subj_hits[si] = (dat > 0).any(axis=0).astype(np.float32)
                prob_vol = (subj_hits.sum(axis=0) / float(n_subj)).astype(np.float32)
                prob_img = nib.Nifti1Image(prob_vol, atlas_img.affine, atlas_img.header)
                prob_nii = os.path.join(out_dir, f"{base}_probSubj.nii.gz")
                nib.save(prob_img, prob_nii)

        # PNGs
        if have_plot:
            from nilearn import plotting

            disp = plotting.plot_stat_map(
                mean_img,
                title=f"{unit_label} – {base} mean",
                display_mode="ortho",
                colorbar=True,
            )
            disp.add_contours(mask_img, levels=[0.5], colors="cyan", linewidths=1.5)
            disp.savefig(os.path.join(out_dir, f"{base}_mean.png"), dpi=dpi)
            disp.close()

            if prob_img is not None:
                disp = plotting.plot_stat_map(
                    prob_img,
                    title=f"{unit_label} – {base} probSubj",
                    display_mode="ortho",
                    colorbar=True,
                )
                disp.add_contours(mask_img, levels=[0.5], colors="cyan", linewidths=1.5)
                disp.savefig(os.path.join(out_dir, f"{base}_probSubj.png"), dpi=dpi)
                disp.close()


# ============================================================
# D2: Ward K-search + silhouette plot
# ============================================================

def _ward_silhouette_ksearch(X: np.ndarray, K_min: int, K_max: int) -> Tuple[int, pd.DataFrame]:
    rows = []
    bestK = None
    bestS = -np.inf

    for K in range(int(K_min), int(K_max) + 1):
        if K >= X.shape[0]:
            break
        model = AgglomerativeClustering(n_clusters=K, linkage="ward")
        labels = model.fit_predict(X)
        if len(set(labels.tolist())) < 2:
            s = np.nan
        else:
            s = float(silhouette_score(X, labels))
        rows.append(dict(K=int(K), silhouette=s))
        if np.isfinite(s) and s > bestS:
            bestS, bestK = s, int(K)

    if bestK is None:
        bestK = 1
    return bestK, pd.DataFrame(rows)


def _plot_silhouette_vs_K(df_sil: pd.DataFrame, out_png: str, title: str):
    if df_sil is None or df_sil.empty:
        return
    plt.figure(figsize=(6.5, 4.5), dpi=160)
    plt.plot(df_sil["K"].values, df_sil["silhouette"].values, marker="o")
    plt.xlabel("K (Ward)")
    plt.ylabel("Silhouette")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


# ============================================================
# Distance-cut: max jump in merge heights + jump curve plot
# ============================================================

def _maxjump_threshold(Z: np.ndarray) -> Tuple[float, int]:
    h = Z[:, 2].astype(float)
    if h.size < 2:
        t = float(h.max()) if h.size else 0.0
        return t, 0
    dh = np.diff(h)
    j = int(np.argmax(dh))
    t = float(0.5 * (h[j] + h[j + 1]))
    return t, j


def _plot_merge_jump_curve(Z: np.ndarray, jump_idx: int, out_png: str, title: str):
    h = Z[:, 2].astype(float)
    if h.size < 2:
        return
    dh = np.diff(h)

    plt.figure(figsize=(7.0, 4.5), dpi=160)
    plt.plot(np.arange(dh.size), dh, marker="o")
    plt.axvline(jump_idx, linestyle="--", linewidth=1.8)
    plt.xlabel("Merge index")
    plt.ylabel("Δ(merge height)")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def _threshold_for_K_from_linkage(Z: np.ndarray, K: int) -> float:
    """
    For dendrogram line that corresponds to a flat K solution.
    """
    h = Z[:, 2].astype(float)
    n = h.size + 1
    if K <= 1:
        return float(h.max()) + 1e-6
    if K >= n:
        return 0.0
    m = n - K
    if m <= 0:
        return 0.0
    if m >= h.size:
        return float(h.max()) + 1e-6
    lo = h[m - 1] if (m - 1) >= 0 else 0.0
    hi = h[m]
    return float(0.5 * (lo + hi))


# ============================================================
# D1: Adaptive selection diagnostics (subject + global)
# Requires df_all containing score per atom instance.
# ============================================================

def _check_score_column(df_all: pd.DataFrame) -> str:
    """
    We look for common column names. You can adapt if your selection output uses another name.
    """
    candidates = ["score", "final_score", "adaptive_score", "metric_score"]
    for c in candidates:
        if c in df_all.columns:
            return c
    raise ValueError(
        "D1 plots require a score column in df_all. "
        "Expected one of: score/final_score/adaptive_score/metric_score. "
        f"Available columns: {list(df_all.columns)}"
    )


def _plot_adaptive_subject(df_all: pd.DataFrame, out_png: str, cfg: Any, title: str):
    score_col = _check_score_column(df_all)
    ratio = float(getattr(cfg, "adaptive_ratio", 0.85))
    min_abs = float(getattr(cfg, "adaptive_score_min_abs", 0.10))
    min_atoms = int(getattr(cfg, "adaptive_min_atoms", 3))

    subjects = sorted(df_all["subject"].astype(str).unique())
    if len(subjects) == 0:
        return

    plt.figure(figsize=(10.5, 6.0), dpi=160)

    for s in subjects:
        d = df_all[df_all["subject"].astype(str) == s].copy()
        if d.empty:
            continue
        d = d.sort_values(score_col, ascending=False)
        scores = d[score_col].astype(float).values
        scores = np.maximum(scores, 0.0)

        if scores.size == 0:
            continue

        cum = np.cumsum(scores)
        total = float(cum[-1]) if cum[-1] > 0 else 0.0

        # cutoff rule (approximation consistent with "adaptive ratio" idea)
        if total > 0:
            k_ratio = int(np.searchsorted(cum, ratio * total) + 1)
        else:
            k_ratio = min_atoms

        # enforce min_abs: keep atoms until score drops below min_abs
        k_abs = int(np.sum(scores >= min_abs))
        k = max(min_atoms, min(k_ratio, scores.size))
        if k_abs > 0:
            k = max(k, min(k_abs, scores.size))

        x = np.arange(1, scores.size + 1)
        plt.plot(x, cum / (total if total > 0 else 1.0), alpha=0.45)
        plt.axvline(k, linestyle="--", linewidth=1.2, alpha=0.35)

    plt.xlabel("# atoms (sorted by score desc)")
    plt.ylabel("Cumulative score fraction")
    plt.title(title + f" (ratio={ratio}, min_abs={min_abs}, min_atoms={min_atoms})")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def _plot_adaptive_global(df_all: pd.DataFrame, out_png: str, cfg: Any, title: str):
    score_col = _check_score_column(df_all)
    ratio = float(getattr(cfg, "adaptive_ratio", 0.85))
    min_abs = float(getattr(cfg, "adaptive_score_min_abs", 0.10))
    min_atoms = int(getattr(cfg, "adaptive_min_atoms", 3))

    d = df_all.copy()
    if d.empty:
        return

    d = d.sort_values(score_col, ascending=False)
    scores = d[score_col].astype(float).values
    scores = np.maximum(scores, 0.0)

    cum = np.cumsum(scores)
    total = float(cum[-1]) if cum.size and cum[-1] > 0 else 0.0

    if total > 0:
        k_ratio = int(np.searchsorted(cum, ratio * total) + 1)
    else:
        k_ratio = min_atoms

    k_abs = int(np.sum(scores >= min_abs))
    k = max(min_atoms, min(k_ratio, scores.size))
    if k_abs > 0:
        k = max(k, min(k_abs, scores.size))

    x = np.arange(1, scores.size + 1)

    plt.figure(figsize=(7.5, 5.0), dpi=160)
    plt.plot(x, cum / (total if total > 0 else 1.0), marker="o", markersize=3)
    plt.axvline(k, linestyle="--", linewidth=1.8)
    plt.xlabel("# atoms (sorted by score desc)")
    plt.ylabel("Cumulative score fraction")
    plt.title(title + f" (ratio={ratio}, min_abs={min_abs}, min_atoms={min_atoms})")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


# ============================================================
# Main pipeline
# ============================================================

def run_clustering_v2(
    cfg: Any,
    per_unit_selected: Dict[str, pd.DataFrame],
    per_unit_all: Optional[Dict[str, pd.DataFrame]] = None,
):
    """
    New clustering pipeline:
      - uses SELECTED atoms for clustering + PCA + dendrogram (full figure of all selected atoms)
      - produces two outputs per unit:
          1) clustering_ward_ksearch/
          2) clustering_ward_distancecut/
      - produces D1+D2 diagnostics.

    per_unit_all is required for D1 plots (adaptive plots). If not provided, D1 plots are skipped.
    """
    atlas_img, _ = load_atlas_and_labels(cfg)

    K_min = int(getattr(cfg, "ward_k_min", 2))
    K_max = int(getattr(cfg, "ward_k_max", 8))

    use_abs = bool(getattr(cfg, "cluster_use_abs", True))
    zscore = bool(getattr(cfg, "cluster_zscore", True))

    for gid, df_sel in tqdm(per_unit_selected.items(), desc="Clustering v2"):
        if df_sel is None or df_sel.empty:
            continue

        unit_label = df_sel.iloc[0].get("unit_label", gid)
        unit_ids = [int(x) for x in str(df_sel.iloc[0].get("unit_ids", "")).split(",") if x]

        unit_dir = os.path.join(cfg.run_dir, gid)
        _ensure_dir(unit_dir)

        # unit mask
        unit_mask = (
            union_mask(atlas_img, unit_ids).get_fdata().astype(bool)
            if unit_ids else
            (atlas_img.get_fdata() != 0)
        )

        vols = _load_selected_volumes(df_sel)
        if len(vols) < 2:
            # still write placeholders to avoid silent missing folders
            _ensure_dir(os.path.join(unit_dir, "clustering_ward_ksearch"))
            _ensure_dir(os.path.join(unit_dir, "clustering_ward_distancecut"))
            continue

        X = _build_X_from_vols(vols, unit_mask, use_abs=use_abs, zscore=zscore)
        Z = linkage(X, method="ward")  # common dendrogram basis for both methods

        # ====================================================
        # D1: Adaptive selection plots (needs df_all)
        # ====================================================
        if per_unit_all is not None and gid in per_unit_all:
            df_all = per_unit_all[gid]
            if df_all is not None and not df_all.empty:
                d1_dir = os.path.join(unit_dir, "diagnostics_selection_adaptive")
                _ensure_dir(d1_dir)
                _plot_adaptive_subject(
                    df_all,
                    out_png=os.path.join(d1_dir, "adaptive_subject.png"),
                    cfg=cfg,
                    title=f"{unit_label} – Adaptive selection (subject-level)",
                )
                _plot_adaptive_global(
                    df_all,
                    out_png=os.path.join(d1_dir, "adaptive_global.png"),
                    cfg=cfg,
                    title=f"{unit_label} – Adaptive selection (global)",
                )

        # ====================================================
        # Method 1: Ward K-search (silhouette over K_min..K_max)
        # ====================================================
        out1 = os.path.join(unit_dir, "clustering_ward_ksearch")
        _ensure_dir(out1)

        bestK, df_sil = _ward_silhouette_ksearch(X, K_min, K_max)
        labels1 = (
            np.zeros(X.shape[0], dtype=int)
            if bestK <= 1 else
            AgglomerativeClustering(n_clusters=bestK, linkage="ward").fit_predict(X)
        )

        # membership
        mem1 = df_sel.copy()
        mem1["cluster"] = labels1.astype(int)
        mem1.to_csv(os.path.join(out1, "membership.csv"), index=False)

        # D2 plot: silhouette vs K
        _plot_silhouette_vs_K(df_sil, os.path.join(out1, "silhouette_vs_K.png"),
                              title=f"{unit_label} – Ward silhouette scan (K={K_min}..{K_max})")

        # dendrogram with cut line corresponding to bestK
        cut_y1 = _threshold_for_K_from_linkage(Z, int(len(set(labels1.tolist()))))
        _plot_dendrogram_full(
            Z,
            out_png=os.path.join(out1, "dendrogram.png"),
            title=f"{unit_label} – Ward dendrogram (K-search chose K={len(set(labels1.tolist()))})",
            cut_y=cut_y1,
        )

        # PCA (ALL selected atoms)
        _plot_pca_all_selected(
            X, labels1.astype(int),
            out_png=os.path.join(out1, "pca.png"),
            title=f"{unit_label} – PCA (Ward K-search; K={len(set(labels1.tolist()))})",
        )

        # maps + PNGs
        _save_maps_mean_probsubj(
            vols, labels1.astype(int), df_sel,
            atlas_img, unit_mask, unit_label,
            out_dir=out1, cfg=cfg,
            prefix="ward_ksearch",
        )

        # store small txt summary
        with open(os.path.join(out1, "summary.txt"), "w") as f:
            f.write(f"bestK={bestK}\n")
            if df_sil is not None and not df_sil.empty:
                f.write(df_sil.to_string(index=False))
                f.write("\n")

        # ====================================================
        # Method 2: Ward distance-cut (maxjump horizontal line)
        # ====================================================
        out2 = os.path.join(unit_dir, "clustering_ward_distancecut")
        _ensure_dir(out2)

        t, jump_idx = _maxjump_threshold(Z)
        labels2 = fcluster(Z, t=t, criterion="distance").astype(int) - 1

        mem2 = df_sel.copy()
        mem2["cluster"] = labels2.astype(int)
        mem2["ward_cut_t"] = float(t)
        mem2.to_csv(os.path.join(out2, "membership.csv"), index=False)

        # D2 plot: jump curve (and mark chosen jump index)
        _plot_merge_jump_curve(
            Z, jump_idx,
            out_png=os.path.join(out2, "merge_jump_curve.png"),
            title=f"{unit_label} – Ward merge-height jumps (maxjump index={jump_idx})",
        )

        # dendrogram with horizontal line t
        _plot_dendrogram_full(
            Z,
            out_png=os.path.join(out2, "dendrogram.png"),
            title=f"{unit_label} – Ward dendrogram (distance-cut; t={t:.3f}; K={len(set(labels2.tolist()))})",
            cut_y=t,
        )

        # PCA (ALL selected atoms)
        _plot_pca_all_selected(
            X, labels2.astype(int),
            out_png=os.path.join(out2, "pca.png"),
            title=f"{unit_label} – PCA (Ward distance-cut; K={len(set(labels2.tolist()))})",
        )

        # maps + PNGs
        _save_maps_mean_probsubj(
            vols, labels2.astype(int), df_sel,
            atlas_img, unit_mask, unit_label,
            out_dir=out2, cfg=cfg,
            prefix="ward_distancecut",
        )

        with open(os.path.join(out2, "summary.txt"), "w") as f:
            f.write(f"t={t}\n")
            f.write(f"jump_idx={jump_idx}\n")
            f.write(f"K={len(set(labels2.tolist()))}\n")

    print("• Clustering v2 finished (Ward K-search + Ward distance-cut; D1+D2 diagnostics).")
