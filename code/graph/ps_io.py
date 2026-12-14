# ============================================================
# ps_io.py  (FULL FILE - REPLACE YOUR ENTIRE ps_io.py WITH THIS)
# - Select atlas+TSV based on cfg.use_bilateral_atlas
# - In original mode uses original TSV + identity IDs
# - In bilateral mode uses bilateral TSV + optional merged_from_ids mapping
# ============================================================

import os
import re
import glob
from typing import List, Tuple, Any, Dict

import numpy as np
import pandas as pd
import nibabel as nib


# ------------------------------------------------------------
# Patterns to parse subject + atom_id from file paths
# ------------------------------------------------------------
DEFAULT_PATTERNS = [
    r"/(?P<subject>[^/]+)/KMAP_[^/]+/atom_(?P<atom>\d+)_(?P=subject)\.nii(\.gz)?$",
    r"/(?P<subject>[^/]+)/atom_(?P<atom>\d+)_(?P=subject)\.nii(\.gz)?$",
    r"/(?P<subject>[^/]+)/KMAP_[^/]+/atom_(?P<atom>\d+)_.*\.nii(\.gz)?$",
    r"/(?P<subject>[^/]+)/atom_(?P<atom>\d+)_.*\.nii(\.gz)?$",
]


# ------------------------------------------------------------
# Generic helpers
# ------------------------------------------------------------
def need(path: str, overwrite: bool) -> bool:
    """Return True if we should (re)compute a file."""
    return overwrite or (not os.path.isfile(path))


def assert_same_grid(img: nib.Nifti1Image, ref: nib.Nifti1Image, atol: float = 1e-3):
    """Raise if img and ref are not on exactly the same grid (shape+affine)."""
    if not (img.shape == ref.shape and np.allclose(img.affine, ref.affine, atol=atol)):
        raise ValueError(
            f"Grid mismatch:\n  {img.get_filename()}\nvs\n  {ref.get_filename()}"
        )


# ------------------------------------------------------------
# Atom discovery
# ------------------------------------------------------------
def _parse_subject_atom_from_path(path: str) -> Tuple[str, int]:
    """
    Try to extract (subject, atom_id) from a full path using DEFAULT_PATTERNS.
    Returns (subject, atom_id) or (None, None) if it fails.
    """
    for pat in DEFAULT_PATTERNS:
        m = re.search(pat, path)
        if m:
            subj = m.groupdict().get("subject")
            atom = m.groupdict().get("atom")
            if subj is not None and atom is not None:
                try:
                    return subj, int(atom)
                except ValueError:
                    pass
    # fallback: try filename pattern atom_<ATOM>_<SUBJECT>.nii.gz
    bname = os.path.basename(path)
    m2 = re.match(r"atom_(\d+)_([^.]+)\.nii(\.gz)?$", bname)
    if m2:
        return m2.group(2), int(m2.group(1))
    return None, None


def list_subject_atoms(cfg: Any) -> pd.DataFrame:
    """
    Discover atom_* NIfTIs under cfg.root, including from_noICA_masked.

    Uses:
      - cfg.root
      - cfg.glob_pattern
      - cfg.subject_include (optional)
      - cfg.max_subjects   (optional)

    Returns DataFrame with columns:
      subject, atom_id, variant, path
    """
    paths = glob.glob(os.path.join(cfg.root, cfg.glob_pattern), recursive=True)

    extra_glob = os.path.join(cfg.root, "*", "from_noICA_masked", "atom_*_*.nii.gz")
    paths += glob.glob(extra_glob)

    paths = sorted(set(paths))

    rows = []
    for p in paths:
        subj, atom_id = _parse_subject_atom_from_path(p)
        if subj is None or atom_id is None:
            continue

        variant = "from_noICA" if "from_noICA_masked" in p else "orig"
        rows.append((subj, atom_id, variant, p))

    if not rows:
        return pd.DataFrame(columns=["subject", "atom_id", "variant", "path"])

    df = (
        pd.DataFrame(rows, columns=["subject", "atom_id", "variant", "path"])
        .drop_duplicates()
        .reset_index(drop=True)
    )

    if getattr(cfg, "subject_include", None) is not None:
        keep = set(map(str, cfg.subject_include))
        df = df[df["subject"].astype(str).isin(keep)]

    if getattr(cfg, "max_subjects", None) is not None and not df.empty:
        subs = df["subject"].unique().tolist()[: int(cfg.max_subjects)]
        df = df[df["subject"].isin(subs)]

    return df


# ------------------------------------------------------------
# Atlas + labels
# ------------------------------------------------------------
def _pick_atlas_and_tsv(cfg: Any) -> Tuple[str, str]:
    """
    Choose atlas+TSV based on cfg.use_bilateral_atlas.

    Required cfg fields (new):
      - use_bilateral_atlas (bool)
      - composite_atlas_bilateral (str)
      - composite_atlas_original  (str)
      - labels_tsv_bilateral (str)
      - labels_tsv_original  (str)

    Backward compatibility:
      - If the above are missing, fall back to cfg.composite_atlas + cfg.labels_tsv
    """
    use_bilat = bool(getattr(cfg, "use_bilateral_atlas", False))

    if use_bilat:
        atlas_path = getattr(cfg, "composite_atlas_bilateral", None)
        tsv_path = getattr(cfg, "labels_tsv_bilateral", None)
    else:
        atlas_path = getattr(cfg, "composite_atlas_original", None)
        tsv_path = getattr(cfg, "labels_tsv_original", None)

    # fallback to old-style single paths
    if atlas_path is None:
        atlas_path = getattr(cfg, "composite_atlas", None)
    if tsv_path is None:
        tsv_path = getattr(cfg, "labels_tsv", None)

    if atlas_path is None or tsv_path is None:
        raise ValueError(
            "No atlas/tsv path found in cfg. Provide either:\n"
            "  (new) composite_atlas_bilateral, composite_atlas_original, labels_tsv_bilateral, labels_tsv_original\n"
            "  or (old) composite_atlas, labels_tsv"
        )

    return atlas_path, tsv_path


def load_atlas_and_labels(cfg: Any) -> Tuple[nib.Nifti1Image, pd.DataFrame]:
    """
    Load the composite atlas and the correct labels TSV for the chosen mode.
    """
    atlas_path, tsv_path = _pick_atlas_and_tsv(cfg)

    if not os.path.isfile(atlas_path):
        raise FileNotFoundError(f"Composite atlas not found: {atlas_path}")
    if not os.path.isfile(tsv_path):
        raise FileNotFoundError(f"Labels TSV not found: {tsv_path}")

    atlas_img = nib.load(atlas_path)
    labels_df = pd.read_csv(tsv_path, sep="\t")

    labels_df = labels_df[~labels_df["id"].astype(str).str.startswith("#")].copy()
    labels_df["id"] = labels_df["id"].astype(int)

    use_bilat = bool(getattr(cfg, "use_bilateral_atlas", False))
    use_merge = bool(getattr(cfg, "use_merged_from_ids", True))

    print("\n[ps_io] ==================================================")
    print("[ps_io] Atlas mode   :", "BILATERAL (merged atlas)" if use_bilat else "ORIGINAL (unmerged atlas)")
    print("[ps_io] Atlas path   :", atlas_path)
    print("[ps_io] Labels TSV   :", tsv_path)
    print("[ps_io] ID behavior  :", "USE merged_from_ids mapping" if use_merge else "NO mapping (id direct)")
    print("[ps_io] ==================================================\n")

    return atlas_img, labels_df


def union_mask(atlas_img: nib.Nifti1Image, id_list: List[int]) -> nib.Nifti1Image:
    """
    Build a binary mask NIfTI containing all voxels whose atlas ID is in id_list.
    """
    dat = atlas_img.get_fdata().astype(np.int32)
    m = np.isin(dat, np.array(id_list, dtype=np.int32)).astype(np.uint8)
    return nib.Nifti1Image(m, atlas_img.affine, atlas_img.header)


# ------------------------------------------------------------
# Helper: original ID → final ID using merged_from_ids
# ------------------------------------------------------------
def _build_original_to_final_map(labels_df: pd.DataFrame) -> Dict[int, int]:
    """
    Build mapping original_id -> final_id using merged_from_ids if present.
    If merged_from_ids does not exist: identity mapping.
    """
    if "merged_from_ids" not in labels_df.columns:
        return {int(i): int(i) for i in labels_df["id"].astype(int)}

    mapping: Dict[int, int] = {}
    for _, row in labels_df.iterrows():
        final_id = int(row["id"])
        merged_str = row.get("merged_from_ids", "")

        mapping.setdefault(final_id, final_id)

        if pd.isna(merged_str) or str(merged_str).strip() == "":
            continue

        for tok in str(merged_str).split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                orig = int(tok)
            except ValueError:
                continue
            mapping.setdefault(orig, final_id)

    return mapping


def _map_id_list_to_final(id_list: List[int], orig_to_final: Dict[int, int]) -> List[int]:
    """
    Map a list of IDs (original or final) into final ID space using orig_to_final.
    """
    out = []
    for pid in id_list:
        try:
            pid_int = int(pid)
        except Exception:
            continue
        out.append(orig_to_final.get(pid_int, pid_int))
    return sorted(set(out))


# ------------------------------------------------------------
# Units (parcels)
# ------------------------------------------------------------
def make_units(labels_df: pd.DataFrame, cfg: Any) -> pd.DataFrame:
    """
    Build analysis units table.

    Behavior:
      - Always create ONE unit per selected atlas ID in labels_df["id"].

    Selection interpretation:
      - If cfg.use_merged_from_ids = True:
           parcel_include/exclude are interpreted in ORIGINAL space and mapped to final IDs.
      - If cfg.use_merged_from_ids = False:
           parcel_include/exclude are treated as atlas IDs directly (identity mapping).
    """
    use_merge = bool(getattr(cfg, "use_merged_from_ids", True))

    if use_merge:
        orig_to_final = _build_original_to_final_map(labels_df)
    else:
        # identity mapping (original mode with its own TSV)
        ids = labels_df["id"].astype(int).unique().tolist()
        orig_to_final = {int(i): int(i) for i in ids}

    parcel_include = getattr(cfg, "parcel_include", None)
    if parcel_include is None:
        base_final_ids = sorted(labels_df["id"].astype(int).unique().tolist())
        include_log = None
    else:
        base_final_ids = _map_id_list_to_final(parcel_include, orig_to_final)
        include_log = [(int(x), int(orig_to_final.get(int(x), int(x)))) for x in parcel_include]

    parcel_exclude = getattr(cfg, "parcel_exclude", [])
    if parcel_exclude:
        exclude_final_ids = _map_id_list_to_final(parcel_exclude, orig_to_final)
        exclude_log = [(int(x), int(orig_to_final.get(int(x), int(x)))) for x in parcel_exclude]
    else:
        exclude_final_ids = []
        exclude_log = None

    base_final_ids = [pid for pid in base_final_ids if pid not in exclude_final_ids]

    max_parcels = getattr(cfg, "max_parcels", None)
    if max_parcels is not None:
        base_final_ids = base_final_ids[: int(max_parcels)]

    # Useful guard: warn if user asked for IDs that don't exist in this TSV
    if parcel_include is not None and not use_merge:
        available = set(labels_df["id"].astype(int).unique().tolist())
        missing = sorted(set(int(x) for x in parcel_include) - available)
        if missing:
            print("[ps_io][WARN] In direct-ID mode, some parcel_include IDs are not in labels TSV:", missing)

    print("[ps_io] make_units ------------------------------------------------")
    print("[ps_io] use_merged_from_ids :", use_merge)
    if include_log is not None:
        print("[ps_io] parcel_include (input -> used):", include_log)
    if exclude_log is not None:
        print("[ps_io] parcel_exclude (input -> used):", exclude_log)
    print("[ps_io] #units (final IDs) :", len(base_final_ids))
    print("[ps_io] -----------------------------------------------------------\n")

    df_sel = labels_df[labels_df["id"].isin(base_final_ids)].copy()
    df_sel["id"] = df_sel["id"].astype(int)
    df_sel = df_sel.sort_values("id").reset_index(drop=True)

    units = []
    for _, r in df_sel.iterrows():
        pid = int(r["id"])
        units.append(
            dict(
                gid=f"parcel_{pid:04d}",
                source=str(r.get("source", "")),
                n_ids=1,
                ids=str(pid),
                label=str(r.get("name", f"parcel_{pid}")),
            )
        )

    units_df = pd.DataFrame(units, columns=["gid", "source", "n_ids", "ids", "label"])
    return units_df


# ------------------------------------------------------------
# Logging helper
# ------------------------------------------------------------
def pretty_units_log(units_df: pd.DataFrame, labels_df: pd.DataFrame):
    """
    Print a small summary of analysis units vs available parcels.
    """
    print("\n==================== UNIT SUMMARY ====================")
    print(f"Total analysis units: {len(units_df)}")

    if "source" in units_df.columns and "n_ids" in units_df.columns:
        print("\nBy source & unit size:")
        print(
            units_df.groupby(["source", "n_ids"])
            .size()
            .unstack(fill_value=0)
            .sort_index()
        )

    all_ids = []
    for ids_str in units_df["ids"]:
        all_ids.extend([int(x) for x in str(ids_str).split(",") if x != ""])
    unique_ids = set(all_ids)
    base_all = set(labels_df["id"].astype(int).tolist())

    print("\nCoverage check:")
    print(f" • Parcels represented in units: {len(unique_ids)}")
    print(f" • Parcels in labels (after filters): {len(base_all)}")

    missing = sorted(list(base_all - unique_ids))
    dupes = len(all_ids) - len(unique_ids)

    print(
        f" • Missing parcel IDs: {len(missing)} "
        f"{'(OK: 0 means full coverage)' if len(missing)==0 else missing[:10]}"
    )
    print(
        f" • Duplicate parcel uses: {dupes} "
        f"{'(OK: 0 means disjoint units)' if dupes==0 else ''}"
    )
    print("======================================================\n")
