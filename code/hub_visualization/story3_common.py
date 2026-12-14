import os
import re
import glob
import gc
import math
import tempfile
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd

from nilearn import datasets, surface, plotting
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize, ListedColormap
import matplotlib.patches as mpatches

from PIL import Image, ImageDraw

from nibabel.affines import apply_affine
from scipy.ndimage import center_of_mass


# ============================================================
# Helpers copied from original Story 3 code
# ============================================================

def _clean(s):
    s = '' if s is None else str(s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def build_title_and_legend_from_network_raw(net_raw: str, NET_FAMILY: dict, TOKEN_FULL: dict):
    s = _clean(net_raw)
    if s == '' or s.lower() == 'nan':
        return 'NA', []

    if s in NET_FAMILY and '_' not in s:
        return NET_FAMILY[s], []

    parts = s.split('_')
    head = parts[0]
    tail_tokens = parts[1:] if len(parts) > 1 else []

    head_rx = re.compile(r'^([A-Za-z]+)([A-C])?$')
    m = head_rx.match(head)
    if m:
        base = m.group(1)
        letter = m.group(2)
        fam = NET_FAMILY.get(base, base)
        head_txt = f'{fam} {letter}' if letter else fam
    else:
        head_txt = NET_FAMILY.get(head, head)

    title = head_txt if not tail_tokens else f"{head_txt} — " + ' • '.join(tail_tokens)

    legend_lines = []
    used = []
    for tok in tail_tokens:
        if tok in TOKEN_FULL and tok not in used:
            used.append(tok)
            legend_lines.append(f'{tok} = {TOKEN_FULL[tok]}')

    return title, legend_lines


def parse_pid_from_parcel_folder_name(name: str):
    m = re.match(r'parcel_(\d+)$', str(name))
    return int(m.group(1)) if m else None


def discover_parcel_dirs(run_root: str) -> dict[int, str]:
    run_root = os.path.abspath(run_root)
    candidates = []
    for p in glob.glob(os.path.join(run_root, '**', 'parcel_*'), recursive=True):
        if os.path.isdir(p):
            pid = parse_pid_from_parcel_folder_name(os.path.basename(p))
            if pid is not None:
                candidates.append((pid, p))
    idx = {}
    for pid, p in candidates:
        if pid not in idx or len(p) < len(idx[pid]):
            idx[pid] = p
    return idx


def discover_ward_distancecut_cluster_maps(cluster_dir: str, map_kind: str = 'probSubj'):
    pat = os.path.join(cluster_dir, f'ward_distancecut_k*_c??_{map_kind}.nii*')
    paths = sorted(glob.glob(pat))
    if not paths:
        raise FileNotFoundError(f'No cluster maps found:\n  {pat}')

    rows = []
    for p in paths:
        b = os.path.basename(p)
        m = re.match(r'ward_distancecut_k(\d+)_c(\d+)_', b)
        if not m:
            continue
        K = int(m.group(1))
        c = int(m.group(2))
        rows.append((c, K, p))

    if not rows:
        raise RuntimeError(f'Could not parse K/c in: {cluster_dir}')

    Ks = [r[1] for r in rows]
    unique_Ks = sorted(set(Ks))
    if len(unique_Ks) != 1:
        from collections import Counter
        K = Counter(Ks).most_common(1)[0][0]
    else:
        K = unique_Ks[0]

    rows = [r for r in rows if r[1] == K]
    rows = sorted(rows, key=lambda x: x[0])
    return [r[2] for r in rows], [f'c{r[0]:02d}' for r in rows], K


def ensure_labels_xyz(labels_tsv_path: str, atlas_path: str, out_labels_xyz_path: str):
    labels_df = pd.read_csv(labels_tsv_path, sep='\t')
    labels_df['id'] = labels_df['id'].astype(int)

    if all(c in labels_df.columns for c in ['x', 'y', 'z']):
        return labels_df

    if os.path.isfile(out_labels_xyz_path):
        df2 = pd.read_csv(out_labels_xyz_path, sep='\t')
        if 'id' in df2.columns and all(c in df2.columns for c in ['x', 'y', 'z']):
            df2['id'] = df2['id'].astype(int)
            return df2

    atlas_img_local = nib.load(atlas_path)
    atlas_data_local = atlas_img_local.get_fdata()
    aff = atlas_img_local.affine

    coords = []
    for pid in labels_df['id'].to_numpy().astype(int):
        mask = atlas_data_local == pid
        if not np.any(mask):
            coords.append([np.nan, np.nan, np.nan])
            continue
        com_vox = center_of_mass(mask)
        xyz = apply_affine(aff, com_vox)
        coords.append(xyz)

    coords = np.array(coords)
    labels_df['x'] = coords[:, 0]
    labels_df['y'] = coords[:, 1]
    labels_df['z'] = coords[:, 2]
    os.makedirs(os.path.dirname(out_labels_xyz_path), exist_ok=True)
    labels_df.to_csv(out_labels_xyz_path, sep='\t', index=False)
    return labels_df


def build_voxel_mni_x(atlas_img: nib.Nifti1Image):
    shp = atlas_img.shape
    ijk = np.indices(shp).reshape(3, -1).T
    xyz = apply_affine(atlas_img.affine, ijk)
    return xyz[:, 0].reshape(shp)


def infer_hemi_from_centroid_x(pid: int, labels_xyz_df: pd.DataFrame):
    row = labels_xyz_df[labels_xyz_df['id'] == int(pid)]
    if row.empty:
        return 'auto'
    x = row['x'].iloc[0]
    if not np.isfinite(x):
        return 'auto'
    return 'L' if x < 0 else 'R'


def opposite_hemi(h: str) -> str:
    return 'R' if h == 'L' else 'L'


def roi_center_mni(roi_u8: np.ndarray, affine: np.ndarray):
    m = roi_u8 > 0
    if not np.any(m):
        return None
    com_vox = center_of_mass(m)
    xyz = apply_affine(affine, com_vox)
    return (float(xyz[0]), float(xyz[1]), float(xyz[2]))


def detect_cerebellum_ids(labels_df: pd.DataFrame):
    ids = []
    for _, row in labels_df.iterrows():
        txt = ' | '.join([
            str(row.get('name', '')),
            str(row.get('source', '')),
            str(row.get('network_raw', '')),
            str(row.get('network_major', '')),
        ]).lower()
        if 'cerebell' in txt or 'cereb' in txt or 'atlasrois_cerebellum' in txt:
            ids.append(int(row['id']))
    return sorted(set(ids))


def best_cerebellum_cut_coords_xyz(img_data: np.ndarray, cereb_mask_data: np.ndarray, affine: np.ndarray):
    masked_abs = np.where(cereb_mask_data > 0, np.abs(img_data), 0.0)
    if np.sum(masked_abs) > 0:
        idx = np.unravel_index(np.argmax(masked_abs), masked_abs.shape)
        ijk = np.array([[idx[0], idx[1], idx[2]]], dtype=float)
    else:
        coords = np.argwhere(cereb_mask_data > 0)
        if coords.size == 0:
            return (0.0, -60.0, -35.0)
        ijk = np.array([coords.mean(axis=0)], dtype=float)
    xyz = apply_affine(affine, ijk)[0]
    return (float(xyz[0]), float(xyz[1]), float(xyz[2]))


def detect_tian_ids(labels_df: pd.DataFrame) -> set[int]:
    tian_ids = set()
    for _, row in labels_df.iterrows():
        if any(isinstance(v, str) and 'tian' in v.lower() for v in row.values):
            tian_ids.add(int(row['id']))
    return tian_ids


def build_radar_bins_from_atlas(atlas_data: np.ndarray, labels_df: pd.DataFrame,
                                radar_network_col: str = 'network_major',
                                merge_tian_to_subcortical: bool = True,
                                radar_major_order=None):
    if radar_network_col not in labels_df.columns:
        raise ValueError(f'labels_df missing column: {radar_network_col}')

    id2radar_net = labels_df.set_index('id')[radar_network_col].to_dict()
    tian_ids = detect_tian_ids(labels_df) if merge_tian_to_subcortical else set()

    radar_nets = (
        labels_df.loc[~labels_df['id'].isin(tian_ids), radar_network_col]
        .dropna().astype(str).replace('', np.nan).dropna().unique()
    )
    radar_nets = sorted(radar_nets)

    if merge_tian_to_subcortical and len(tian_ids) > 0 and 'Subcortical' not in radar_nets:
        radar_nets.append('Subcortical')

    radar_major_order = radar_major_order or []
    radar_nets = [x for x in radar_major_order if x in radar_nets] + [x for x in radar_nets if x not in radar_major_order]

    radar_net2idx = {net: i for i, net in enumerate(radar_nets)}
    radar_idx_vol = np.full(atlas_data.shape, fill_value=-1, dtype=int)

    for pid in np.unique(atlas_data):
        if pid <= 0:
            continue
        if merge_tian_to_subcortical and int(pid) in tian_ids:
            label = 'Subcortical'
        else:
            label = id2radar_net.get(int(pid), None)
        if label is None:
            continue
        label = str(label).strip()
        if label.lower() in ['', 'nan']:
            continue
        if label not in radar_net2idx:
            continue
        radar_idx_vol[atlas_data == pid] = radar_net2idx[label]

    return {
        'radar_nets': radar_nets,
        'radar_idx_flat': radar_idx_vol.reshape(-1),
    }


def find_cluster_maps_for_parcel(cluster_df: pd.DataFrame, parcel_id: int, hub_type: str, cluster_method: str):
    g = cluster_df[(cluster_df['parcel_id'].astype(int) == int(parcel_id)) & (cluster_df['hub_type'].astype(str) == str(hub_type))].copy()
    if g.empty:
        raise ValueError(f'No cluster entries for parcel={parcel_id}, hub_type={hub_type}')
    out = []
    for _, r in g.iterrows():
        unit_dir = str(r['unit_dir'])
        base = str(r['cluster_file'])
        if cluster_method == 'distance':
            p = os.path.join(unit_dir, 'clustering_ward_distancecut', base)
        elif cluster_method == 'ksearch':
            p = os.path.join(unit_dir, 'clustering_ward_ksearch', base)
        elif cluster_method == 'ward':
            p = os.path.join(unit_dir, base)
        else:
            raise ValueError(f'Unknown cluster_method: {cluster_method}')
        out.append((p, float(r['mean_prob_in_parcel'])))
    return out


def compute_radar_profile_from_cluster_maps(cluster_df: pd.DataFrame, parcel_df: pd.DataFrame,
                                            parcel_id: int, hub_type: str, cluster_method: str,
                                            radar_nets: list[str], radar_idx_flat: np.ndarray):
    row = parcel_df[parcel_df['parcel_id'].astype(int) == int(parcel_id)]
    if row.empty:
        raise ValueError(f'parcel_id={parcel_id} not found in parcel_df')
    row = row.iloc[0]
    parcel_name = str(row.get('parcel_name', f'parcel_{parcel_id}'))
    parcel_network = str(row.get('parcel_network', 'NA'))

    maps_and_strengths = find_cluster_maps_for_parcel(cluster_df, parcel_id, hub_type, cluster_method)
    strengths = np.array([s for _, s in maps_and_strengths], dtype=float)
    tot = float(strengths.sum())
    if tot <= 0:
        strengths = np.ones_like(strengths)
        tot = float(strengths.sum())
    w_clusters = strengths / tot

    valid = radar_idx_flat >= 0
    ridx = radar_idx_flat[valid]
    n_radar = len(radar_nets)
    prof = np.zeros(n_radar, dtype=float)

    for (nii_path, _), wk in zip(maps_and_strengths, w_clusters):
        img = nib.load(nii_path)
        data = img.get_fdata().astype(np.float32).reshape(-1)
        vals = data[valid]
        total_strength = float(np.sum(vals))
        if total_strength <= 0:
            continue
        sums = np.bincount(ridx, weights=vals, minlength=n_radar).astype(float)
        cluster_netw = sums / total_strength
        prof += wk * cluster_netw

    if np.sum(prof) > 0:
        prof = prof / np.sum(prof)
    return radar_nets, prof, parcel_name, parcel_network


def extract_id(x):
    m = re.search(r'(\d{6})', str(x))
    return m.group(1) if m else ''


def load_demo_sex(path):
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    subj = [c for c in df.columns if 'subject' in c or 'id' in c][0]
    sex = [c for c in df.columns if 'sex' in c or 'gender' in c][0]
    out = df[[subj, sex]].copy()
    out.columns = ['subject_id', 'sex']
    out['subject_id'] = out['subject_id'].astype(str).str.extract(r'(\d{6})')
    out['sex'] = out['sex'].astype(str).str.upper()
    return out.dropna().drop_duplicates()


def compute_sex_distribution_from_membership(membership_csv, demographics_csv):
    df = pd.read_csv(membership_csv)
    demo = load_demo_sex(demographics_csv)
    out = df[['subject', 'cluster']].drop_duplicates().copy()
    out['subject_id'] = out['subject'].map(extract_id)
    out = out.merge(demo, on='subject_id', how='left').dropna(subset=['sex'])
    base = out.drop_duplicates(subset=['subject'])
    baseline_m = float((base['sex'] == 'M').mean()) if len(base) > 0 else 0.5
    rows = []
    for mode, d_mode in out.groupby('cluster'):
        n = len(d_mode)
        m = int((d_mode['sex'] == 'M').sum())
        if n == 0:
            continue
        p = m / n
        se = np.sqrt(p * (1 - p) / n) if n > 0 else 0.0
        ci = 1.96 * se
        rows.append({'mode': int(mode), 'p': float(p), 'low': float(max(0, p - ci)), 'high': float(min(1, p + ci)), 'N': int(n)})
    return pd.DataFrame(rows).sort_values('mode'), baseline_m


def crop_nonwhite(img_pil: Image.Image, tol: int = 245, pad: int = 8) -> Image.Image:
    arr = np.asarray(img_pil.convert('RGB'))
    mask = np.any(arr < tol, axis=2)
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return img_pil
    x0 = max(xs.min() - pad, 0)
    x1 = min(xs.max() + pad + 1, arr.shape[1])
    y0 = max(ys.min() - pad, 0)
    y1 = min(ys.max() + pad + 1, arr.shape[0])
    return img_pil.crop((x0, y0, x1, y1))


def resize_img(img_pil: Image.Image, scale: float) -> Image.Image:
    if abs(scale - 1.0) < 1e-8:
        return img_pil
    w, h = img_pil.size
    return img_pil.resize((int(round(w * scale)), int(round(h * scale))), Image.LANCZOS)


def make_placeholder_image(text: str, w: int = 420, h: int = 170) -> Image.Image:
    im = Image.new('RGB', (w, h), color=(255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, w - 1, h - 1], outline=(180, 180, 180), width=1)
    dr.text((w // 2 - 25, h // 2 - 8), text, fill=(100, 100, 100))
    return im
