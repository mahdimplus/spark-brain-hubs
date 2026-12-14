#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Composite atlas builder for SPARK:

  - Schaefer (100/200 parcels)
  - Tian Subcortex-Only (S1/S2/S3/S4)
  - Cerebellum from Atlas_ROIs.2.nii.gz

Merging is controlled by:
  - merge_mode: "all", "network", "bilateral"
  - merge_thalamus: collapse Tian thalamus labels into "Thalamus"

Tracking:
  - For merge_mode in {"network", "bilateral"}, the labels TSV includes
    a column 'merged_from_ids' listing all original IDs merged into each
    final parcel.
  - For merge_mode == "all", no merging is done and 'merged_from_ids'
    is NOT added.

Typical usage (e.g. from a Jupyter notebook):

    from composite_atlas import AtlasConfig, build_composite_atlas
    cfg = AtlasConfig(
        workdir="/lustre06/project/6002437/mahdi199/SPARK_python/parcel",
        sch_scale=100,
        tian_scale="S1",
        merge_mode="bilateral",   # "all", "network", or "bilateral"
        merge_thalamus=True,
    )
    atlas_path, labels_path = build_composite_atlas(cfg)
"""

import os
import re
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
import nibabel as nib


# ------------------------------------------------------------------
# Tian expected label counts (for sanity check)
# ------------------------------------------------------------------
TIAN_EXPECTED = {"S1": 16, "S2": 34, "S3": 54, "S4": 62}


# ------------------------------------------------------------------
# CONFIG DATACLASS
# ------------------------------------------------------------------

@dataclass
class AtlasConfig:
    # ===============================
    # PATHS / IO
    # ===============================
    # Root directory containing Schaefer, Tian, cerebellum, and outputs.
    workdir: str = "."

    # ---- Schaefer ----
    sch_scale: int = 200        # 100 or 200
    sch_nii: Optional[str] = None
    sch_txt: Optional[str] = None

    # ---- Tian (subcortex-only) ----
    tian_scale: str = "S1"      # "S1", "S2", "S3", or "S4"
    tian_dir: Optional[str] = None
    tian_nii: Optional[str] = None
    tian_txt: Optional[str] = None
    off_tian: int = 1000

    # ---- Cerebellum ----
    cereb_nii: Optional[str] = None
    cereb_left_label: int = 8
    cereb_right_label: int = 47
    off_cereb: int = 2000

    # ---- Output ----
    out_atlas: Optional[str] = None
    out_tsv: Optional[str] = None

    # ===============================
    # MERGING OPTIONS
    # ===============================
    # merge_mode:
    #   "all"       → keep every parcel as-is (no merging)
    #   "network"   → merge parcels with same (source, major_norm)
    #   "bilateral" → merge LH/RH parcels using auto pairing + bilateral_extra
    merge_mode: str = "all"     # "all", "network", "bilateral"

    # If True: for Tian, all thalamic major labels collapse to "Thalamus"
    merge_thalamus: bool = True

    # Manual LH/RH (or other) pairs for bilateral mode.
    # Each tuple (a, b) means "force parcel a and b into the same merged unit".
    bilateral_extra: List[Tuple[int, int]] = field(
        default_factory=lambda: [
            # --- Original manual pairs ---
            (41, 83),
            (42, 99),
            (43, 89),
            (48, 85),
            (3,  54),
            (84, 31),
            (75, 17),

            # --- New manual groups (from merged_from_ids inspection) ---

            # 19 group: 19 ↔ 18, 69
            (19, 18),
            (19, 69),

            # 23 group: 23 ↔ 22, 72
            (23, 22),
            (23, 72),

            # 30 group: 30 ↔ 29, 79
            (30, 29),
            (30, 79),

            # 36 group: 36 ↔ 35, 88
            (36, 35),
            (36, 88),

            # 45 group: 45 ↔ 44, 93
            (45, 44),
            (45, 93),

            # 59 group: 59 ↔ 60
            (59, 60),

            # 100 group: 100 ↔ 50, 98
            (100, 50),
            (100, 98),
        ]
    )

    def __post_init__(self):
        # Schaefer paths
        if self.sch_nii is None:
            self.sch_nii = os.path.join(
                self.workdir,
                f"Schaefer2018_{self.sch_scale}Parcels_17Networks_order_FSLMNI152_2mm.nii.gz",
            )
        if self.sch_txt is None:
            self.sch_txt = os.path.join(
                self.workdir,
                f"Schaefer2018_{self.sch_scale}Parcels_17Networks_order.txt",
            )

        # Tian directory
        if self.tian_dir is None:
            self.tian_dir = os.path.join(self.workdir, "Subcortex-Only")

        # Cerebellum
        if self.cereb_nii is None:
            self.cereb_nii = os.path.join(self.workdir, "Atlas_ROIs.2.nii.gz")

        # ---------- adaptive output names ----------
        base = f"Composite_Schaefer{self.sch_scale}_Tian{self.tian_scale}_MNI152_2mm"

        mode = self.merge_mode.lower().strip()
        if mode == "all":
            mode_tag = ""
        else:
            mode_tag = f"_{mode}"          # _network or _bilateral

        thal_tag = "_ThalMerged" if self.merge_thalamus else "_ThalSeparate"

        if self.out_atlas is None:
            self.out_atlas = os.path.join(
                self.workdir,
                f"{base}{mode_tag}{thal_tag}.nii.gz",
            )
        if self.out_tsv is None:
            self.out_tsv = os.path.join(
                self.workdir,
                f"{base}{mode_tag}{thal_tag}_labels_with_networks.tsv",
            )


# ------------------------------------------------------------------
# BASIC HELPERS
# ------------------------------------------------------------------

def assert_same_grid(img: nib.Nifti1Image, ref: nib.Nifti1Image, atol: float = 1e-3):
    """Raise if img and ref are not on exactly the same grid (shape+affine)."""
    if not (img.shape == ref.shape and np.allclose(img.affine, ref.affine, atol=atol)):
        raise ValueError(
            f"Grid mismatch:\n  {img.get_filename()}\nvs\n  {ref.get_filename()}"
        )


def parse_schaefer_order_txt(txt_path: str, expected_n: int) -> List[Dict]:
    """
    Robust to 1-col or multi-col order files. For multi-col (index label R G B ...),
    we take the 2nd column if it starts with '17Networks_'.
    Returns rows with hemisphere, network_raw, network_major.
    """
    labels = []
    with open(txt_path, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            cols = re.split(r"\s+", s)
            lab = cols[1] if (len(cols) >= 2 and cols[1].startswith("17Networks_")) else cols[0]
            labels.append(lab)
    if len(labels) != expected_n:
        raise RuntimeError(
            f"{os.path.basename(txt_path)} has {len(labels)} labels; expected {expected_n}."
        )

    rows = []
    for i, lab in enumerate(labels, 1):
        core = re.sub(r"^\d+Networks_", "", lab)
        parts = core.split("_")
        hemi = parts[0] if parts and parts[0] in ("LH", "RH") else ""
        if parts and parts[-1].isdigit():
            net_raw = "_".join(parts[1:-1]) if len(parts) > 2 else (parts[1] if len(parts) > 1 else "")
        else:
            net_raw = "_".join(parts[1:]) if len(parts) > 1 else ""
        net_major = (
            "Default"     if re.match(r"(?i)^Default",   net_raw) else
            "SomMot"      if re.search(r"(?i)SomMot|Somato", net_raw) else
            "Vis"         if re.match(r"(?i)^Vis",       net_raw) else
            "DorsAttn"    if re.search(r"(?i)DorsAttn|Dorsal", net_raw) else
            "VentAttn"    if re.search(r"(?i)VentAttn|Ventral", net_raw) else
            "Cont"        if re.search(r"(?i)Cont|Control", net_raw) else
            "Limbic"      if re.match(r"(?i)^Limbic",    net_raw) else
            "SalVentAttn" if re.match(r"(?i)^Sal|^SalVent", net_raw) else
            net_raw
        )
        rows.append(dict(
            id=i,
            source="Schaefer",
            hemisphere=hemi,
            network_raw=net_raw,     # cortical: fine network tag
            network_major=net_major, # cortical: collapsed family
            name=f"Schaefer_{lab}",
        ))
    return rows


def pick_best_tian_file(folder: str, scale: str) -> str:
    """
    Pick a Subcortex-Only Tian NIfTI for chosen scale from local folder.
    Preference: plain 'Tian_Subcortex_S<scale>_3T.nii.gz',
                then '..._2009cAsym.nii.gz',
                then '..._1mm.nii.gz',
                then any matching file.
    """
    base = f"Tian_Subcortex_{scale}_3T"
    candidates = [
        f"{base}.nii.gz",
        f"{base}_2009cAsym.nii.gz",
        f"{base}_1mm.nii.gz",
        f"{base}_2009cAsym_1mm.nii.gz",
    ]
    for name in candidates:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    for fname in sorted(os.listdir(folder)):
        if re.search(fr"Tian_Subcortex_{scale}_3T.*\.nii(\.gz)?$", fname):
            return os.path.join(folder, fname)
    raise FileNotFoundError(f"No Tian NIfTI found for scale {scale} in {folder}")


def pick_tian_label_txt(folder: str, scale: str) -> str:
    """Pick the per-scale label text shipped with the atlas (S1/S2/S3/S4)."""
    base = f"Tian_Subcortex_{scale}_3T"
    for name in (f"{base}_label.txt", f"{base}_name.txt"):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    for fname in sorted(os.listdir(folder)):
        if re.search(fr"Tian_Subcortex_{scale}_3T_.*\.txt$", fname):
            return os.path.join(folder, fname)
    return ""


def parse_tian_labels(txt_path: str) -> Dict[int, Tuple[str, str]]:
    """
    Accepts lines like 'HIP-rh' or '1 HIP-rh' etc.
    Returns dict: id -> (region_code_nohemi, hemi 'LH'/'RH' or '')
    """
    out: Dict[int, Tuple[str, str]] = {}
    if not (txt_path and os.path.isfile(txt_path)):
        return out
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for idx, ln in enumerate(f, 1):
            s = ln.strip()
            if not s:
                continue
            m = re.match(r"^\s*(\d+)\s+(.+?)\s*$", s)
            if m:
                lid, name = int(m.group(1)), m.group(2)
            else:
                lid, name = idx, s
            hemi_m = re.search(r"[-_](lh|rh)\b", name, re.I)
            hemi = hemi_m.group(1).upper() if hemi_m else ""
            region = re.sub(r"[-_](lh|rh)\b", "", name, flags=re.I)
            out[lid] = (region, "LH" if hemi=="LH" else "RH" if hemi=="RH" else "")
    return out


def infer_hemi_from_centroid(mask_img: nib.Nifti1Image) -> str:
    """Infer hemisphere from MNI x: x<0 → LH, x>0 → RH."""
    data = mask_img.get_fdata()
    ijk = np.array(np.where(data > 0)).T
    if ijk.size == 0:
        return ""
    xyz = nib.affines.apply_affine(mask_img.affine, ijk).mean(axis=0)
    return "LH" if xyz[0] < 0 else "RH" if xyz[0] > 0 else ""


def tian_region_to_major(region_code: str) -> str:
    """
    Map Tian region codes → human-readable major structure.
    Special cases:
      aHIP → Anterior hippocampus
      pHIP → Posterior hippocampus
      aTHA → Anterior thalamus
      pTHA → Posterior thalamus
    """
    rc = (region_code or "").strip()
    rc_u = rc.upper()

    # --- hippocampus (specific first) ---
    if rc_u.startswith(("AHIP", "A-HIP", "A_HIP")):
        return "Anterior hippocampus"
    if rc_u.startswith(("PHIP", "P-HIP", "P_HIP")):
        return "Posterior hippocampus"
    if rc_u.startswith(("HIP-", "HIP")):
        return "Hippocampus"

    # --- thalamus (specific first) ---
    if rc_u.startswith(("ATHA", "A-THA", "A_THA")):
        return "Anterior thalamus"
    if rc_u.startswith(("PTHA", "P-THA", "P_THA")):
        return "Posterior thalamus"
    if rc_u.startswith(("THA-", "THA")):
        return "Thalamus"

    # --- amygdala ---
    if rc_u.startswith(("LAMY", "MAMY", "AMY")):
        return "Amygdala"

    # --- nucleus accumbens ---
    if rc_u.startswith(("NAC",)):
        return "Nucleus accumbens"

    # --- putamen ---
    if rc_u.startswith(("APUT", "PPUT", "PUT-", "PUT")):
        return "Putamen"

    # --- globus pallidus ---
    if rc_u.startswith(("AGP", "PGP", "GP-", "GP")):
        return "Globus pallidus"

    # --- caudate nucleus ---
    if rc_u.startswith(("ACAU", "PCAU", "CAU-", "CAU")):
        return "Caudate nucleus"

    # fallback
    return region_code


# ------------------------------------------------------------------
# MERGING HELPERS
# ------------------------------------------------------------------

def normalized_major(source: str, major: str, cfg: AtlasConfig) -> str:
    """
    If merge_thalamus and source is Tian and major contains "thalamus",
    collapse to exactly "Thalamus". Otherwise, return major unchanged.
    """
    s = str(source).strip()
    m = str(major).strip()
    if cfg.merge_thalamus and s.lower() == "tian":
        if re.search(r"(?i)thalamus", m):
            return "Thalamus"
    return major


def compute_pair_key(row: pd.Series) -> str:
    """
    Key used for automatic LH/RH bilateral pairing.
    Tries to give same key to left/right homologues.
    """
    hemi = (row.get("hemisphere") or "").upper()
    if hemi not in ("LH", "RH"):
        return ""

    src = str(row["source"])
    name = str(row["name"])
    net_raw = str(row["network_raw"])

    if src == "Schaefer":
        # e.g. 'Schaefer_17Networks_LH_DefaultA_pCunPCC_1'
        core = name.replace("Schaefer_17Networks_", "")
        core = re.sub(r"^(LH|RH)_", "", core)
        return f"Schaefer_{core}"

    if src == "Tian":
        return f"Tian_{net_raw}"

    if src == "Atlas_ROIs":
        return f"CEREB_{net_raw}"

    return f"{src}_{net_raw}"


def apply_merging(
    comp: np.ndarray, labels_rows: List[Dict], cfg: AtlasConfig
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Apply cfg.merge_mode + cfg.merge_thalamus + cfg.bilateral_extra
    to both:
      - the 3D atlas (comp)
      - the labels table (labels_rows)

    Tracking:
      - For merge_mode in {"network", "bilateral"} we add a column
        'merged_from_ids' listing all original IDs merged into each
        final parcel.
      - For merge_mode == "all" (no merging) we do NOT create that column.
    """
    df = pd.DataFrame(labels_rows).copy()
    if df.empty:
        return comp, df

    mode = cfg.merge_mode.lower().strip()
    if mode not in {"all", "network", "bilateral"}:
        raise ValueError(
            f"Unknown merge_mode={cfg.merge_mode!r} (expected 'all', 'network', 'bilateral')"
        )

    # normalized major labels (for thalamus collapsing)
    df["major_norm"] = df.apply(
        lambda r: normalized_major(r["source"], r["network_major"], cfg), axis=1
    )

    # automatic LH/RH pairing key
    df["pair_key"] = df.apply(compute_pair_key, axis=1)

    # id_map: old_id -> new_id (start as identity)
    id_map: Dict[int, int] = {int(r.id): int(r.id) for _, r in df.iterrows()}

    # ---------- MERGE_MODE: "network" ----------
    if mode == "network":
        for (src, maj), g in df.groupby(["source", "major_norm"]):
            ids = sorted(int(x) for x in g["id"])
            if len(ids) <= 1:
                continue
            anchor = ids[0]
            for oid in ids[1:]:
                id_map[oid] = anchor

    # ---------- MERGE_MODE: "bilateral" ----------
    elif mode == "bilateral":
        all_ids = df["id"].astype(int).tolist()
        parent = {pid: pid for pid in all_ids}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int):
            if a not in parent or b not in parent:
                return
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        # (a) automatic LH/RH links via pair_key
        for key, g in df.groupby("pair_key"):
            hemi_series = (
                g["hemisphere"]
                .fillna("")
                .astype(str)
                .str.upper()
            )
            hemis = set(hemi_series)

            # need at least one LH or RH present
            if not ({"LH", "RH"} & hemis):
                continue

            ids = sorted(int(x) for x in g["id"])
            if len(ids) <= 1:
                continue
            base = ids[0]
            for pid in ids[1:]:
                union(base, pid)

        # (b) manual pairs
        for a, b in cfg.bilateral_extra:
            a, b = int(a), int(b)
            if a in parent and b in parent:
                union(a, b)

        # build id_map from union–find
        for pid in all_ids:
            root = find(pid)
            id_map[pid] = root

    # ---------- MERGE_MODE: "all" ----------
    else:
        # nothing to do; id_map stays identity
        pass

    # ---- apply mapping to volume ----
    comp_flat = comp.reshape(-1)
    max_id = int(comp_flat.max()) if comp_flat.size else 0
    lut = np.arange(max_id + 1, dtype=np.int32)
    for old, new in id_map.items():
        if old <= max_id:
            lut[old] = new
    new_flat = lut[comp_flat]
    comp_merged = new_flat.reshape(comp.shape)

    # ---- rebuild label table based on final IDs actually used ----
    used_ids = set(int(x) for x in np.unique(comp_merged) if int(x) != 0)
    df["final_id"] = df["id"].map(id_map)

    out_rows = []
    for fid, g in df.groupby("final_id"):
        fid = int(fid)
        if fid == 0 or fid not in used_ids:
            continue
        sub = g.copy()
        first = sub.iloc[0]

        # hemisphere handling
        hemi_series = sub["hemisphere"].fillna("").astype(str)
        hemi_vals = [h for h in hemi_series.unique() if h != ""]
        hemi_set = set(hemi_vals)

        if len(hemi_set) == 0:
            hemi = ""
        elif len(hemi_set) == 1:
            hemi = list(hemi_set)[0]
        else:
            hemi = "LR"

        # list of original IDs that flowed into this final ID
        merged_ids = sorted(set(sub["id"].astype(int).tolist()))
        merged_from_ids = ",".join(str(x) for x in merged_ids)

        if len(sub) == 1:
            name = first["name"]
        else:
            src = first["source"]
            maj = first["major_norm"]
            name = f"Merged_{src}_{maj}"
            if hemi == "LR":
                name += "_LR"

        # base fields (always present)
        row_dict = dict(
            id=fid,
            source=first["source"],
            hemisphere=hemi,
            network_raw=first["network_raw"],
            network_major=first["major_norm"],
            name=name,
        )

        # only add tracking column if we actually merged
        if mode != "all":
            row_dict["merged_from_ids"] = merged_from_ids

        out_rows.append(row_dict)

    df_out = pd.DataFrame(out_rows).sort_values("id").reset_index(drop=True)
    return comp_merged, df_out


# ------------------------------------------------------------------
# MAIN BUILD FUNCTION
# ------------------------------------------------------------------

def build_composite_atlas(cfg: AtlasConfig) -> Tuple[str, str]:
    """
    Build the composite atlas according to cfg and save:
      - cfg.out_atlas (NIfTI)
      - cfg.out_tsv   (labels TSV)

    Returns:
        (cfg.out_atlas, cfg.out_tsv)
    """

    # ---------- 1) Load Schaefer ----------
    if not os.path.isfile(cfg.sch_nii):
        raise SystemExit(f"Missing Schaefer NIfTI: {cfg.sch_nii}")
    if not os.path.isfile(cfg.sch_txt):
        raise SystemExit(f"Missing Schaefer order.txt: {cfg.sch_txt}")

    ref_img  = nib.load(cfg.sch_nii)
    ref_data = ref_img.get_fdata().astype(np.int32)
    if int(ref_data.max()) != cfg.sch_scale:
        raise SystemExit(
            f"Schaefer NIfTI max label = {int(ref_data.max())},"
            f" expected {cfg.sch_scale}."
        )

    labels_rows: List[Dict] = parse_schaefer_order_txt(cfg.sch_txt, cfg.sch_scale)

    # ---------- 2) Load Tian ----------
    if not os.path.isdir(cfg.tian_dir):
        raise SystemExit(f"Tian directory not found: {cfg.tian_dir}")

    if cfg.tian_nii is None:
        cfg.tian_nii = pick_best_tian_file(cfg.tian_dir, cfg.tian_scale)
    if cfg.tian_txt is None:
        cfg.tian_txt = pick_tian_label_txt(cfg.tian_dir, cfg.tian_scale)

    id2 = parse_tian_labels(cfg.tian_txt)

    print(f"Using Tian NIfTI : {os.path.basename(cfg.tian_nii)}")
    print(f"Using label text: {os.path.basename(cfg.tian_txt) if cfg.tian_txt else 'None'}")

    timg = nib.load(cfg.tian_nii)
    assert_same_grid(timg, ref_img)
    tdat = timg.get_fdata().astype(np.int32)

    t_ids = np.unique(tdat)
    t_ids = t_ids[t_ids != 0]
    n_tian = int(t_ids.size)
    exp = TIAN_EXPECTED.get(cfg.tian_scale)
    if exp is not None and n_tian != exp:
        print(f"⚠️ Note: selected {cfg.tian_scale} file has {n_tian} labels (canonical {exp}).")

    # ---------- 3) Build composite cortex + Tian ----------
    comp = ref_data.copy()
    added_tian = 0
    for lab in t_ids:
        mask = (tdat == lab) & (comp == 0)
        if not np.any(mask):
            continue
        new_id = cfg.off_tian + int(lab)
        comp[mask] = new_id

        if int(lab) in id2:
            region_code, hemi_lbl = id2[int(lab)]
        else:
            tmp = np.zeros_like(tdat, dtype=np.uint8)
            tmp[tdat == lab] = 1
            hemi_lbl = infer_hemi_from_centroid(nib.Nifti1Image(tmp, timg.affine))
            region_code = f"{cfg.tian_scale}_ID{int(lab)}"

        labels_rows.append(dict(
            id=new_id,
            source="Tian",
            hemisphere=hemi_lbl or "",
            network_raw=re.sub(r"\s+", "", region_code),
            network_major=tian_region_to_major(region_code),
            name=f"Tian_{cfg.tian_scale}_{int(lab):03d}",
        ))
        added_tian += 1

    # ---------- 3b) Add cerebellum ----------
    if not os.path.isfile(cfg.cereb_nii):
        print(f"⚠️ Cerebellum atlas not found, skipping: {cfg.cereb_nii}")
    else:
        print(f"Using cerebellum atlas: {os.path.basename(cfg.cereb_nii)}")
        cimg = nib.load(cfg.cereb_nii)
        assert_same_grid(cimg, ref_img)
        cdat = cimg.get_fdata().astype(np.int32)

        cereb_defs = [
            (cfg.cereb_left_label,  "LH", "Cerebellum_L"),
            (cfg.cereb_right_label, "RH", "Cerebellum_R"),
        ]

        added_cer = 0
        for lab, hemi, name_suffix in cereb_defs:
            mask = (cdat == lab) & (comp == 0)
            if not np.any(mask):
                print(f"  - Cerebellum label {lab} ({hemi}) has no free voxels → skipped")
                continue

            new_id = cfg.off_cereb + int(lab)
            comp[mask] = new_id

            labels_rows.append(dict(
                id=new_id,
                source="Atlas_ROIs",
                hemisphere=hemi,
                network_raw="Cerebellum",
                network_major="Cerebellum",
                name=f"AtlasROIs_{name_suffix}",
            ))
            added_cer += 1

        print(f"✔ Added {added_cer} cerebellar parcels from Atlas_ROIs.2.nii.gz")

    # ---------- 4) Apply merging (if any) ----------
    print(f"\nMerging mode: {cfg.merge_mode}, merge_thalamus={cfg.merge_thalamus}")
    comp_merged, df_labels = apply_merging(comp, labels_rows, cfg)
    print(f"Output parcels (nonzero IDs): {df_labels.shape[0]}")

    # ---------- 5) Save ----------
    nib.save(
        nib.Nifti1Image(comp_merged.astype(np.int32), ref_img.affine, ref_img.header),
        cfg.out_atlas,
    )
    df_labels.to_csv(cfg.out_tsv, sep="\t", index=False)

    print("\n✔ Saved atlas :", cfg.out_atlas)
    print("✔ Saved labels:", cfg.out_tsv)
    print(
        f"Summary → Schaefer:{cfg.sch_scale} + Tian {cfg.tian_scale} "
        f"(added {added_tian} subcortical parcels)."
    )
    print("\nOpen in FSLeyes, e.g.:")
    print(f"fsleyes $FSLDIR/data/standard/MNI152_T1_2mm.nii.gz {cfg.out_atlas} -ot label")

    return cfg.out_atlas, cfg.out_tsv


# ------------------------------------------------------------------
# Optional: run as standalone script with default config
# ------------------------------------------------------------------

if __name__ == "__main__":
    cfg_default = AtlasConfig()
    build_composite_atlas(cfg_default)
