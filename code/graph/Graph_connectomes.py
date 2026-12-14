#!/usr/bin/env python3
"""
Graph_connectomes.py

Reads configuration from environment variables and builds parcel-wise
connectomes for all subjects. Each parcel in the atlas is treated as a
separate node (no merging). Also computes a group-average connectome
(using Fisher-z averaging across subjects).
"""
import os
import glob
import numpy as np
import nibabel as nib
from pathlib import Path
from scipy.io import loadmat
from tqdm import tqdm

from ps_io import load_atlas_and_labels


# ======================================================================
# LOAD CONFIG FROM ENVIRONMENT VARIABLES
# ======================================================================

def getenv(name, default=None):
    v = os.environ.get(name, default)
    if v is None:
        raise ValueError(f"Missing required environment variable: {name}")
    return v


class CFG:
    tseries_glob    = getenv("TseriesGlob")
    composite_atlas = getenv("CompositeAtlas")
    labels_tsv      = getenv("LabelsTSV")
    mask_path       = getenv("MaskPath")
    out_dir         = getenv("OutDir")
    fisher_z        = getenv("FisherZ", "False") == "True"
    min_vox         = int(getenv("MinVox", "5"))
    overwrite       = getenv("Overwrite", "False") == "True"


os.makedirs(CFG.out_dir, exist_ok=True)
print("[INFO] Output directory:", CFG.out_dir)


# ======================================================================
# GLOBALS (SET LATER)
# ======================================================================
atlas_data = None
atlas_flat = None
shape      = None
stride_i   = None
stride_j   = None
stride_k   = None

gids       = None       # list of node IDs (parcel IDs)
units_ids  = None       # list of [parcel_id] per node


# ======================================================================
# HELPER FUNCTIONS
# ======================================================================

def map_voxels_to_parcels(coords):
    """
    Map voxel coordinates (V x 3, 0-based) to parcel IDs using the
    flattened atlas and precomputed strides.
    """
    global atlas_flat, stride_i, stride_j, stride_k

    coords = coords.astype(np.int64)
    ravel_idx = (
        coords[:, 0] * stride_i +
        coords[:, 1] * stride_j +
        coords[:, 2] * stride_k
    )
    return atlas_flat[ravel_idx]


def build_node_timeseries(ts_full, parcel_ids, units_ids, min_vox=5):
    """
    Aggregate voxel time series into node-wise time series.

    Parameters
    ----------
    ts_full : (T, V) time series
    parcel_ids : (V,) parcel id per voxel
    units_ids : list of lists; here each node is [parcel_id]
    min_vox : minimum number of voxels required per node

    Returns
    -------
    node_idx : list of node indices (indices in units_ids that survived)
    X : (Nnode, T) node-wise time series
    """
    from collections import defaultdict

    T, V = ts_full.shape
    parcel_ids = parcel_ids.astype(np.int32)

    # parcel_id -> list of voxel indices
    parcel_to_vox = defaultdict(list)
    for v, pid in enumerate(parcel_ids):
        parcel_to_vox[int(pid)].append(v)

    node_ts = []
    node_idx = []

    for idx, plist in enumerate(units_ids):
        vox = []
        for pid in plist:
            vox.extend(parcel_to_vox.get(int(pid), []))
        if len(vox) < min_vox:
            continue

        vox = np.asarray(vox, dtype=np.int64)
        ts = ts_full[:, vox].mean(axis=1)   # mean across voxels
        node_ts.append(ts)
        node_idx.append(idx)

    if len(node_ts) == 0:
        raise ValueError("No nodes passed the min_vox threshold.")

    X = np.vstack(node_ts)
    return node_idx, X


def corr_matrix(X, fisher_z=True):
    """
    Compute correlation matrix from node-wise time series.

    Parameters
    ----------
    X : (Nnode, T)
    fisher_z : if True, return Fisher-z-transformed correlations

    Returns
    -------
    W : (Nnode, Nnode) correlation matrix (in r or z, depending on flag)
    """
    X = X.astype(np.float32)
    X = X - X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd[sd == 0] = 1
    X = X / sd

    W = np.corrcoef(X)
    np.fill_diagonal(W, 1)

    if fisher_z:
        W = np.clip(W, -0.999999, 0.999999)
        W = np.arctanh(W)
    return W


def process_subject_connectome(subj, tpath):
    """
    Build (or load) per-subject connectome, save it, and return (gids_sub, W).

    Returns
    -------
    gids_sub : list of node IDs for this subject
    W        : (Nnode, Nnode) matrix (r or z depending on CFG.fisher_z)
    """
    out_path = Path(CFG.out_dir) / f"connectome_{subj}.npz"

    # If file exists and we don't overwrite, load it so it is still included in the group
    if out_path.exists() and not CFG.overwrite:
        print(f"[SKIP] {subj} (already exists, loading for group)")
        data = np.load(out_path, allow_pickle=True)
        W = data["W"].astype(np.float32)
        gids_sub = list(data["gids"])
        return gids_sub, W

    print(f"[SUBJECT] {subj}")
    m = loadmat(tpath)

    if "tseries_full" not in m or "coords" not in m:
        raise KeyError("tseries.mat must contain 'tseries_full' and 'coords'.")

    ts_full = m["tseries_full"].astype(np.float32)   # (T, V)
    coords  = m["coords"].astype(np.int64)           # (V, 3) expected

    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"'coords' must be (V,3). Got {coords.shape}.")

    parcel_ids = map_voxels_to_parcels(coords)
    node_idx, X = build_node_timeseries(ts_full, parcel_ids, units_ids, min_vox=CFG.min_vox)
    gids_sub = [gids[i] for i in node_idx]

    print(f"  nodes kept: {len(gids_sub)}")

    W = corr_matrix(X, fisher_z=CFG.fisher_z)

    np.savez_compressed(
        out_path,
        subject=subj,
        gids=np.array(gids_sub, dtype=object),
        W=W.astype(np.float32),
        fisher_z=CFG.fisher_z,
        min_vox=CFG.min_vox,
    )

    print(f"  saved: {out_path}")
    return gids_sub, W


# ======================================================================
# MAIN
# ======================================================================

def main():

    global atlas_data, atlas_flat, shape, stride_i, stride_j, stride_k
    global gids, units_ids

    print("[INFO] Loading atlas + labels...")

    # Small config-like object for ps_io
    class _A:
        composite_atlas = CFG.composite_atlas
        labels_tsv      = CFG.labels_tsv
        # Below fields are kept for compatibility with ps_io, but we do NOT
        # use any merging logic; each parcel is one node.
        unit_merge_mode = "all"
        merge_thalamus  = True
        parcel_include  = None
        parcel_exclude  = []
        max_parcels     = None

    atlas_img, labels_df = load_atlas_and_labels(_A)

    # --- EACH PARCEL IS A NODE ---
    # We assume `labels_df` has an "id" column matching parcel values in the atlas.
    if "id" not in labels_df.columns:
        raise ValueError("labels TSV must contain an 'id' column with parcel IDs matching the atlas.")

    gids = labels_df["id"].astype(int).tolist()
    units_ids = [[pid] for pid in gids]   # each node = single parcel ID

    print("[INFO] Number of parcels/nodes:", len(gids))

    # Optional: load mask (not used in computations here, but kept for compatibility)
    if CFG.mask_path and os.path.exists(CFG.mask_path):
        print("[INFO] Loading mask:", CFG.mask_path)
        _ = nib.load(CFG.mask_path)
    else:
        print("[INFO] Mask not found or not set; continuing without mask.")

    atlas_data = atlas_img.get_fdata().astype(np.int32)
    shape = atlas_data.shape
    atlas_flat = atlas_data.ravel()

    stride_i = shape[1] * shape[2]
    stride_j = shape[2]
    stride_k = 1

    print("[INFO] Atlas shape:", shape)

    # ---- group-level accumulators ----
    group_Ws_z = []        # list of per-subject z matrices
    group_gids_ref = None  # reference gids ordering
    group_subjects = []    # list of subject IDs

    # ---- discover subjects ----
    print("[INFO] Discovering subjects...")
    tseries_paths = sorted(glob.glob(CFG.tseries_glob))
    subjects = {os.path.basename(os.path.dirname(p)): p for p in tseries_paths}

    print(f"[INFO] Total subjects: {len(subjects)}")

    for subj, tpath in tqdm(sorted(subjects.items()), desc="Building connectomes"):
        gids_sub, W = process_subject_connectome(subj, tpath)

        # Ensure consistent node IDs and ordering across subjects
        if group_gids_ref is None:
            group_gids_ref = list(gids_sub)
        else:
            if list(gids_sub) != group_gids_ref:
                raise ValueError(
                    f"Node (gids) mismatch in subject {subj}. "
                    "Group-level averaging requires identical nodes/order."
                )

        # Convert each subject matrix to Fisher-z for group averaging
        if CFG.fisher_z:
            Z_subj = W.astype(np.float64)  # already z
        else:
            W_clip = np.clip(W.astype(np.float64), -0.999999, 0.999999)
            Z_subj = np.arctanh(W_clip)

        group_Ws_z.append(Z_subj)
        group_subjects.append(subj)

    # ---- group-average connectome ----
    print("\n[INFO] Building group-average connectome...")

    if len(group_Ws_z) == 0:
        print("[WARN] No subjects accumulated; group connectome not created.")
    else:
        group_Ws_z = np.stack(group_Ws_z, axis=0)  # (Nsubj, Nnode, Nnode)
        Z_mean = group_Ws_z.mean(axis=0)
        W_group = np.tanh(Z_mean)

        out_group = os.path.join(CFG.out_dir, "group_connectome.npz")
        np.savez_compressed(
            out_group,
            W_group=W_group.astype(np.float32),
            gids=np.array(group_gids_ref, dtype=object),
            n_subjects=len(group_subjects),
            subjects=np.array(group_subjects, dtype=object),
            fisher_z_used=True,       # group averaging was done in z-space
            min_vox=CFG.min_vox,
        )
        print(f"[INFO] Saved group connectome: {out_group}")

    print("\n[INFO] Done.")
    print("[INFO] Results in:", CFG.out_dir)


if __name__ == "__main__":
    main()
