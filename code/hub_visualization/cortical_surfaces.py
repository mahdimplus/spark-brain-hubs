import base64
import gc
import io
import math
import os
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize
from nilearn import datasets, plotting, surface
from PIL import Image, ImageDraw
from nibabel.affines import apply_affine

from story3_export import normalized_formats
import xml.etree.ElementTree as ET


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
    dr.text((w // 2 - 40, h // 2 - 8), text, fill=(100, 100, 100))
    return im


def best_mask_cut_coords_xyz(img_data: np.ndarray, mask_data: np.ndarray, affine: np.ndarray):
    masked_abs = np.where(mask_data > 0, np.abs(img_data), 0.0)
    if np.sum(masked_abs) > 0:
        idx = np.unravel_index(np.argmax(masked_abs), masked_abs.shape)
        ijk = np.array([[idx[0], idx[1], idx[2]]], dtype=float)
    else:
        coords = np.argwhere(mask_data > 0)
        if coords.size == 0:
            return (0.0, 0.0, 0.0)
        ijk = np.array([coords.mean(axis=0)], dtype=float)
    xyz = apply_affine(affine, ijk)[0]
    return (float(xyz[0]), float(xyz[1]), float(xyz[2]))


def render_cortical_view_png(out_png, surf_mesh, stat_map, hemi, view, bg_map, bsurf, vmin, vmax, cfg):
    fig = plt.figure(figsize=cfg.VIEW_FIGSIZE, dpi=cfg.SAFE['dpi_render'])
    ax = fig.add_subplot(111, projection='3d')
    plotting.plot_surf_stat_map(
        surf_mesh=surf_mesh,
        stat_map=stat_map,
        hemi=hemi,
        view=view,
        bg_map=bg_map,
        bg_on_data=True,
        darkness=0.4,
        threshold=cfg.CONFIG['threshold'],
        cmap=cfg.CONFIG['cmap_name'],
        vmin=vmin,
        vmax=vmax,
        colorbar=False,
        axes=ax,
        figure=fig,
        engine='matplotlib',
    )
    if np.any(bsurf > 0.5):
        roi = (bsurf > 0.5).astype(int)
        try:
            plotting.plot_surf_contours(
                surf_mesh=surf_mesh,
                roi_map=roi,
                levels=[1],
                colors=[cfg.CONFIG['unit_boundary_color']],
                linewidths=cfg.CONFIG['boundary_lw'],
                axes=ax,
                figure=fig,
                engine='matplotlib',
            )
        except Exception:
            pass
    ax.axis('off')
    ax.dist = cfg.CONFIG['camera_dist']
    fig.savefig(out_png, dpi=cfg.SAFE['dpi_render'], bbox_inches='tight', pad_inches=0.0, facecolor='white')
    plt.close(fig)


def render_masked_volume_png(out_png, masked_img, mask_data, atlas_img, img_data, vmin, vmax, cfg, placeholder='no activity'):
    mask_abs_sum = float(np.sum(np.abs(masked_img.get_fdata())))
    if mask_abs_sum <= 0:
        make_placeholder_image(placeholder).save(out_png)
        return
    cut_xyz = best_mask_cut_coords_xyz(img_data, mask_data, atlas_img.affine)
    fig = plt.figure(figsize=(5.2, 1.9), dpi=cfg.SAFE['dpi_render'])
    ax = fig.add_subplot(111)
    try:
        plotting.plot_stat_map(
            masked_img,
            display_mode='ortho',
            cut_coords=cut_xyz,
            threshold=cfg.CONFIG['threshold'],
            cmap=cfg.CONFIG['cmap_name'],
            vmin=vmin,
            vmax=vmax,
            colorbar=False,
            axes=ax,
            annotate=False,
            draw_cross=False,
            black_bg=False,
        )
        fig.savefig(out_png, dpi=cfg.SAFE['dpi_render'], bbox_inches='tight', pad_inches=0.0, facecolor='white')
        plt.close(fig)
    except Exception:
        plt.close(fig)
        make_placeholder_image('plot failed').save(out_png)


def _compute_mode_scale(img_path: str, atlas_img, pial_l, pial_r, cfg):
    img = nib.load(img_path)
    tex_l = surface.vol_to_surf(
        img, pial_l,
        radius=cfg.SAFE['vol_to_surf_radius'],
        n_samples=cfg.SAFE['vol_to_surf_n_samples'],
        interpolation='linear'
    )
    tex_r = surface.vol_to_surf(
        img, pial_r,
        radius=cfg.SAFE['vol_to_surf_radius'],
        n_samples=cfg.SAFE['vol_to_surf_n_samples'],
        interpolation='linear'
    )
    vals = np.concatenate([tex_l, tex_r])
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    if np.min(vals) < 0:
        abs_max = np.percentile(np.abs(vals), 99.5)
        return -float(abs_max), float(abs_max)
    return 0.0, float(np.percentile(vals, 99.5))


def _compute_global_probsubj_scale():
    return 0.0, 1.0


def _compute_shared_mean_minmax(cluster_paths, atlas_img, pial_l, pial_r, cfg):
    vmaxs = []
    for img_path in cluster_paths:
        _, vmax = _compute_mode_scale(img_path, atlas_img, pial_l, pial_r, cfg)
        if np.isfinite(vmax):
            vmaxs.append(float(vmax))
    vmax_global = max(vmaxs) if vmaxs else 1.0
    return 0.0, float(vmax_global)



def _pil_to_data_uri(image: Image.Image) -> str:
    """Encode a PIL image directly into the SVG; no sidecar image is retained."""
    buf = io.BytesIO()
    image.save(buf, format='PNG', optimize=True)
    payload = base64.b64encode(buf.getvalue()).decode('ascii')
    return f'data:image/png;base64,{payload}'


def _sanitize_svg_id(text: str) -> str:
    out = ''.join(ch if ch.isalnum() or ch in '_-' else '_' for ch in str(text))
    return out.strip('_') or 'item'


def make_mode_block_image(img_path, mode_label, atlas_img, cereb_mask_data, subcort_mask_data,
                          pial_l, pial_r, curv_l, curv_r, bsurf_l, bsurf_r,
                          ipsi, contra, tmpdir, cfg, vmin, vmax, draw_local_colorbar=True):
    """
    Render the graphical body of one mode.

    Text is intentionally NOT rasterized here. The function returns the body image
    plus text anchor coordinates so the final SVG can place Mode/Contra/Ipsi as
    editable vector text in a nested SVG group.
    """
    img = nib.load(img_path)
    img_data = img.get_fdata()

    tex_l = surface.vol_to_surf(
        img, pial_l,
        radius=cfg.SAFE['vol_to_surf_radius'],
        n_samples=cfg.SAFE['vol_to_surf_n_samples'],
        interpolation='linear'
    )
    tex_r = surface.vol_to_surf(
        img, pial_r,
        radius=cfg.SAFE['vol_to_surf_radius'],
        n_samples=cfg.SAFE['vol_to_surf_n_samples'],
        interpolation='linear'
    )

    if ipsi == 'L':
        hemi_ipsi, mesh_ipsi, curv_ipsi, bsurf_ipsi, tex_ipsi = 'left', pial_l, curv_l, bsurf_l, tex_l
        hemi_con, mesh_con, curv_con, bsurf_con, tex_con = 'right', pial_r, curv_r, bsurf_r, tex_r
    else:
        hemi_ipsi, mesh_ipsi, curv_ipsi, bsurf_ipsi, tex_ipsi = 'right', pial_r, curv_r, bsurf_r, tex_r
        hemi_con, mesh_con, curv_con, bsurf_con, tex_con = 'left', pial_l, curv_l, bsurf_l, tex_l

    view_specs = [
        ('top_left', mesh_con, tex_con, hemi_con, 'lateral', curv_con, bsurf_con),
        ('top_right', mesh_ipsi, tex_ipsi, hemi_ipsi, 'lateral', curv_ipsi, bsurf_ipsi),
        ('bottom_left', mesh_con, tex_con, hemi_con, 'medial', curv_con, bsurf_con),
        ('bottom_right', mesh_ipsi, tex_ipsi, hemi_ipsi, 'medial', curv_ipsi, bsurf_ipsi),
    ]

    cropped = {}
    stem = Path(img_path).stem.replace('.nii', '')
    for key, surf_mesh, stat_map, hemi, view, bg_map, bsurf in view_specs:
        out_view = os.path.join(tmpdir, f'{stem}_{key}.png')
        render_cortical_view_png(out_view, surf_mesh, stat_map, hemi, view, bg_map, bsurf, vmin, vmax, cfg)
        im = Image.open(out_view).convert('RGB')
        im = crop_nonwhite(im, tol=245, pad=8)
        im = resize_img(im, cfg.BRAIN_SCALE)
        cropped[key] = im

    cereb_data = img_data * cereb_mask_data
    cereb_img = nib.Nifti1Image(cereb_data, atlas_img.affine, header=atlas_img.header)
    cereb_png = os.path.join(tmpdir, f'{stem}_cerebellum.png')
    render_masked_volume_png(
        cereb_png, cereb_img, cereb_mask_data, atlas_img, img_data, vmin, vmax, cfg,
        placeholder='no cerebellum'
    )
    cereb_im = crop_nonwhite(Image.open(cereb_png).convert('RGB'), tol=245, pad=4)

    subcort_data = img_data * subcort_mask_data
    subcort_img = nib.Nifti1Image(subcort_data, atlas_img.affine, header=atlas_img.header)
    subcort_png = os.path.join(tmpdir, f'{stem}_subcortical.png')
    render_masked_volume_png(
        subcort_png, subcort_img, subcort_mask_data, atlas_img, img_data, vmin, vmax, cfg,
        placeholder='no subcortical'
    )
    subcort_im = crop_nonwhite(Image.open(subcort_png).convert('RGB'), tol=245, pad=4)

    left_col_w = max(cropped['top_left'].size[0], cropped['bottom_left'].size[0])
    right_col_w = max(cropped['top_right'].size[0], cropped['bottom_right'].size[0])
    top_row_h = max(cropped['top_left'].size[1], cropped['top_right'].size[1])
    bot_row_h = max(cropped['bottom_left'].size[1], cropped['bottom_right'].size[1])

    volume_w = max(cereb_im.size[0], subcort_im.size[0])
    cortex_w = left_col_w + cfg.BLOCK_GAP_X + right_col_w
    content_w = max(cortex_w, volume_w)
    vol_gap = 8
    cbar_extra = (cfg.BLOCK_CBAR_PAD_TOP + cfg.BLOCK_CBAR_HEIGHT) if draw_local_colorbar else 0

    # Reserve vector-text space in the body canvas, but do not draw text into it.
    title_h = int(getattr(cfg, 'SVG_MODE_TITLE_HEIGHT', cfg.BLOCK_TITLE_PAD + 10))
    header_h = int(getattr(cfg, 'SVG_MODE_HEADER_HEIGHT', 24))

    canvas_w = cfg.BLOCK_OUTER_PAD + content_w + cfg.BLOCK_OUTER_PAD
    canvas_h = (
        cfg.BLOCK_OUTER_PAD + title_h + header_h + top_row_h + cfg.BLOCK_GAP_Y + bot_row_h + 10 +
        cereb_im.size[1] + vol_gap + subcort_im.size[1] + cbar_extra + cfg.BLOCK_OUTER_PAD
    )
    canvas = Image.new('RGB', (canvas_w, canvas_h), color=(255, 255, 255))

    x_cortex0 = cfg.BLOCK_OUTER_PAD + (content_w - cortex_w) // 2
    x_left = x_cortex0
    x_right = x_left + left_col_w + cfg.BLOCK_GAP_X
    y_top = cfg.BLOCK_OUTER_PAD + title_h + header_h
    y_bottom = y_top + top_row_h + cfg.BLOCK_GAP_Y

    def paste_center(canvas_img, subimg, x, y, cell_w, cell_h):
        xx = x + (cell_w - subimg.size[0]) // 2
        yy = y + (cell_h - subimg.size[1]) // 2
        canvas_img.paste(subimg, (xx, yy))

    paste_center(canvas, cropped['top_left'], x_left, y_top, left_col_w, top_row_h)
    paste_center(canvas, cropped['top_right'], x_right, y_top, right_col_w, top_row_h)
    paste_center(canvas, cropped['bottom_left'], x_left, y_bottom, left_col_w, bot_row_h)
    paste_center(canvas, cropped['bottom_right'], x_right, y_bottom, right_col_w, bot_row_h)

    x_vol1 = cfg.BLOCK_OUTER_PAD + (content_w - cereb_im.size[0]) // 2
    y_vol1 = y_bottom + bot_row_h + 10
    canvas.paste(cereb_im, (x_vol1, y_vol1))

    x_vol2 = cfg.BLOCK_OUTER_PAD + (content_w - subcort_im.size[0]) // 2
    y_vol2 = y_vol1 + cereb_im.size[1] + vol_gap
    canvas.paste(subcort_im, (x_vol2, y_vol2))

    # Local colorbar is only needed for per-mode mean scaling. It remains inside
    # the graphical body; probSubj uses a separate shared vector colorbar.
    if draw_local_colorbar:
        fig = plt.figure(figsize=(canvas_w / 150, canvas_h / 150), dpi=150, facecolor='white')
        ax_img = fig.add_axes([0, 0, 1, 1])
        ax_img.imshow(canvas)
        ax_img.axis('off')
        cb_x = cfg.BLOCK_OUTER_PAD / canvas_w
        cb_y = cfg.BLOCK_OUTER_PAD / canvas_h
        cb_w = (canvas_w - 2 * cfg.BLOCK_OUTER_PAD) / canvas_w
        cb_h = cfg.BLOCK_CBAR_HEIGHT / canvas_h
        cax = fig.add_axes([cb_x, cb_y, cb_w, cb_h])
        sm = cm.ScalarMappable(cmap=plt.get_cmap(cfg.CONFIG['cmap_name']), norm=Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
        cb.ax.xaxis.set_ticks_position('top')
        cb.ax.tick_params(labelsize=cfg.CBAR_TICK_FONTSIZE, length=2, pad=1, bottom=False)
        cb.outline.set_linewidth(0.6)
        ticks = [vmin, 0.5 * (vmin + vmax), vmax]
        cb.set_ticks(ticks)
        cb.set_ticklabels([f'{t:.2f}' for t in ticks])
        block_png = os.path.join(tmpdir, f'{stem}_body_with_cbar.png')
        fig.savefig(block_png, dpi=150, bbox_inches=None, pad_inches=0.0, facecolor='white')
        plt.close(fig)
        canvas = Image.open(block_png).convert('RGB').resize((canvas_w, canvas_h), Image.LANCZOS)

    return {
        'image': canvas,
        'mode_label': str(mode_label),
        'width': canvas_w,
        'height': canvas_h,
        'title_x': canvas_w / 2.0,
        'title_y': cfg.BLOCK_OUTER_PAD + max(4, title_h * 0.55),
        'contra_x': x_left + left_col_w / 2.0,
        'ipsi_x': x_right + right_col_w / 2.0,
        'header_y': cfg.BLOCK_OUTER_PAD + title_h + max(2, header_h * 0.55),
    }


def _compute_mode_layout(mode_blocks, cfg, shared_cbar=None):
    n_modes = len(mode_blocks)
    n_cols = int(getattr(cfg, 'BLOCKS_PER_ROW', 3))
    n_rows = int(math.ceil(n_modes / n_cols))
    grid_gap_x = int(getattr(cfg, 'GRID_GAP_X', 28))
    grid_gap_y = int(getattr(cfg, 'GRID_GAP_Y', 34))
    outer_pad = int(getattr(cfg, 'FIG_OUTER_PAD', 26))

    row_heights = []
    col_widths = [0] * n_cols
    for r in range(n_rows):
        row = mode_blocks[r * n_cols:(r + 1) * n_cols]
        row_heights.append(max(block['height'] for block in row))
        for c, block in enumerate(row):
            col_widths[c] = max(col_widths[c], block['width'])

    top_w = sum(col_widths) + grid_gap_x * max(0, n_cols - 1)
    top_h = sum(row_heights) + grid_gap_y * max(0, n_rows - 1)
    cbar_strip_w = int(getattr(cfg, 'SVG_SHARED_CBAR_STRIP_WIDTH', 110)) if shared_cbar is not None else 0
    cbar_gap = int(getattr(cfg, 'SVG_SHARED_CBAR_GAP', 28)) if cbar_strip_w else 0
    total_w = outer_pad + top_w + cbar_gap + cbar_strip_w + outer_pad
    total_h = outer_pad + top_h + outer_pad

    placements = []
    y_cursor = outer_pad
    idx = 0
    for r in range(n_rows):
        x_cursor = outer_pad
        for c in range(n_cols):
            if idx >= n_modes:
                break
            block = mode_blocks[idx]
            cell_w = col_widths[c]
            xx = x_cursor + (cell_w - block['width']) / 2.0
            yy = y_cursor
            placements.append((xx, yy))
            x_cursor += cell_w + grid_gap_x
            idx += 1
        y_cursor += row_heights[r] + grid_gap_y

    return {
        'placements': placements,
        'total_w': total_w,
        'total_h': total_h,
        'top_w': top_w,
        'outer_pad': outer_pad,
        'cbar_gap': cbar_gap,
        'cbar_strip_w': cbar_strip_w,
    }


def assemble_cortical_png(mode_blocks, out_png, cfg, shared_cbar=None):
    """Maintain the familiar PNG output while keeping SVG construction separate."""
    layout = _compute_mode_layout(mode_blocks, cfg, shared_cbar)
    total_w, total_h = layout['total_w'], layout['total_h']
    dpi = cfg.SAFE.get('dpi_final', 180)
    fig = plt.figure(figsize=(total_w / dpi, total_h / dpi), dpi=dpi, facecolor='white')

    for block, (xx, yy) in zip(mode_blocks, layout['placements']):
        ax = fig.add_axes([
            xx / total_w,
            1.0 - (yy + block['height']) / total_h,
            block['width'] / total_w,
            block['height'] / total_h,
        ])
        ax.imshow(block['image'])
        ax.axis('off')
        ax.text(block['title_x'], block['title_y'], block['mode_label'],
                ha='center', va='center', fontsize=cfg.MODE_LABEL_FONTSIZE,
                color='0.15', transform=ax.transData)
        ax.text(block['contra_x'], block['header_y'], 'Contra',
                ha='center', va='center', fontsize=cfg.HEADER_LABEL_FONTSIZE,
                color='0.25', transform=ax.transData)
        ax.text(block['ipsi_x'], block['header_y'], 'Ipsi',
                ha='center', va='center', fontsize=cfg.HEADER_LABEL_FONTSIZE,
                color='0.25', transform=ax.transData)

    if shared_cbar is not None:
        vmin, vmax = shared_cbar
        x0 = layout['outer_pad'] + layout['top_w'] + layout['cbar_gap']
        cax = fig.add_axes([x0 / total_w, 0.10, 0.025, 0.80])
        sm = cm.ScalarMappable(cmap=plt.get_cmap(cfg.CONFIG['cmap_name']), norm=Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation='vertical')
        cb.ax.tick_params(labelsize=cfg.CBAR_TICK_FONTSIZE)
        cb.outline.set_linewidth(0.6)
        ticks = [0.0, 0.5, 1.0] if cfg.MAP_KIND == 'probSubj' else [vmin, 0.5 * (vmin + vmax), vmax]
        cb.set_ticks(ticks)
        cb.set_ticklabels([f'{t:.2f}' for t in ticks])

    fig.savefig(out_png, dpi=dpi, bbox_inches='tight', pad_inches=0.03, facecolor='white')
    plt.close(fig)


def assemble_cortical_svg(mode_blocks, out_svg, cfg, shared_cbar=None):
    """
    Build one self-contained SVG without third-party SVG packages.

    SVG organization:
      Cortical_Modes                         [layer]
        Mode_01                             [layer/group]
          Mode_01_Body                      [group]
            Mode_01_Body_Image              [embedded raster image]
          Mode_01_Text                      [group]
            Mode_01_Title                   [editable vector text]
            Mode_01_Contra                  [editable vector text]
            Mode_01_Ipsi                    [editable vector text]
        Mode_02 ...
      Shared_Colorbar                       [layer]
        Shared_Colorbar_Gradient            [group]
        Shared_Colorbar_Ticks               [group]
        Shared_Colorbar_Title               [group]

    The mode bodies are embedded as base64 PNG data inside the single SVG.
    No per-mode image files are retained.
    """
    layout = _compute_mode_layout(mode_blocks, cfg, shared_cbar)
    total_w = float(layout['total_w'])
    total_h = float(layout['total_h'])

    SVG_NS = 'http://www.w3.org/2000/svg'
    XLINK_NS = 'http://www.w3.org/1999/xlink'
    INKSCAPE_NS = 'http://www.inkscape.org/namespaces/inkscape'

    ET.register_namespace('', SVG_NS)
    ET.register_namespace('xlink', XLINK_NS)
    ET.register_namespace('inkscape', INKSCAPE_NS)

    def svg_tag(name):
        return f'{{{SVG_NS}}}{name}'

    def add_group(parent, group_id, label=None, as_layer=False, transform=None):
        attrs = {'id': group_id}
        if transform:
            attrs['transform'] = transform
        if as_layer:
            attrs[f'{{{INKSCAPE_NS}}}groupmode'] = 'layer'
            attrs[f'{{{INKSCAPE_NS}}}label'] = label or group_id
        return ET.SubElement(parent, svg_tag('g'), attrs)

    def add_text(parent, text, x, y, element_id, font_size,
                 fill='#333333', anchor='middle', weight='normal',
                 baseline='middle', rotate=None):
        attrs = {
            'id': element_id,
            'x': f'{float(x):.3f}',
            'y': f'{float(y):.3f}',
            'text-anchor': anchor,
            'dominant-baseline': baseline,
            'font-family': str(getattr(cfg, 'SVG_FONT_FAMILY', 'Arial, Helvetica, sans-serif')),
            'font-size': f'{float(font_size):.3f}px',
            'font-weight': str(weight),
            'fill': fill,
        }
        if rotate is not None:
            attrs['transform'] = f'rotate({float(rotate):.3f} {float(x):.3f} {float(y):.3f})'
        node = ET.SubElement(parent, svg_tag('text'), attrs)
        node.text = str(text)
        return node

    root = ET.Element(svg_tag('svg'), {
        'id': 'parcel_probSubj_layered_svg',
        'version': '1.1',
        'width': f'{total_w:.0f}px',
        'height': f'{total_h:.0f}px',
        'viewBox': f'0 0 {total_w:.3f} {total_h:.3f}',
    })

    # Metadata clarifies the intended editing hierarchy.
    metadata = ET.SubElement(root, svg_tag('metadata'))
    metadata.text = (
        'Layered Story 3 cortical probSubj figure. '
        'Each mode is an independent layer/group; mode labels are editable SVG text.'
    )

    # White background is a separate layer and may be hidden or deleted.
    bg_layer = add_group(root, 'Background_Layer', 'Background', as_layer=True)
    ET.SubElement(bg_layer, svg_tag('rect'), {
        'id': 'Background',
        'x': '0', 'y': '0',
        'width': f'{total_w:.3f}',
        'height': f'{total_h:.3f}',
        'fill': '#ffffff',
    })

    modes_layer = add_group(root, 'Cortical_Modes', 'Cortical Modes', as_layer=True)
    title_size = float(getattr(cfg, 'MODE_LABEL_FONTSIZE', 20))
    header_size = float(getattr(cfg, 'HEADER_LABEL_FONTSIZE', 18))

    for idx, (block, (xx, yy)) in enumerate(zip(mode_blocks, layout['placements']), start=1):
        mode_id = f'Mode_{idx:02d}'
        mode_group = add_group(
            modes_layer,
            mode_id,
            label=f'Mode {idx:02d}',
            as_layer=True,
            transform=f'translate({float(xx):.3f},{float(yy):.3f})',
        )

        body_group = add_group(mode_group, f'{mode_id}_Body', f'{mode_id} Body')
        image_attrs = {
            'id': f'{mode_id}_Body_Image',
            'x': '0',
            'y': '0',
            'width': f"{float(block['width']):.3f}",
            'height': f"{float(block['height']):.3f}",
            'preserveAspectRatio': 'none',
            f'{{{XLINK_NS}}}href': _pil_to_data_uri(block['image']),
        }
        # SVG 2 href plus SVG 1.1 xlink:href maximizes editor compatibility.
        image_attrs['href'] = _pil_to_data_uri(block['image'])
        ET.SubElement(body_group, svg_tag('image'), image_attrs)

        text_group = add_group(mode_group, f'{mode_id}_Text', f'{mode_id} Text')
        add_text(
            text_group, block['mode_label'],
            block['title_x'], block['title_y'],
            f'{mode_id}_Title', title_size,
            fill='#262626', anchor='middle', baseline='middle',
        )
        add_text(
            text_group, 'Contra',
            block['contra_x'], block['header_y'],
            f'{mode_id}_Contra', header_size,
            fill='#404040', anchor='middle', baseline='middle',
        )
        add_text(
            text_group, 'Ipsi',
            block['ipsi_x'], block['header_y'],
            f'{mode_id}_Ipsi', header_size,
            fill='#404040', anchor='middle', baseline='middle',
        )

    if shared_cbar is not None:
        vmin, vmax = map(float, shared_cbar)
        x0 = float(layout['outer_pad'] + layout['top_w'] + layout['cbar_gap'])
        bar_w = float(getattr(cfg, 'SVG_SHARED_CBAR_WIDTH', 22))
        bar_h = total_h * float(getattr(cfg, 'SVG_SHARED_CBAR_HEIGHT_FRAC', 0.78))
        bar_y = (total_h - bar_h) / 2.0

        cbar_layer = add_group(root, 'Shared_Colorbar', 'Shared Colorbar', as_layer=True)

        defs = ET.SubElement(root, svg_tag('defs'))
        gradient = ET.SubElement(defs, svg_tag('linearGradient'), {
            'id': 'Shared_Colorbar_Gradient_Def',
            'x1': '0%', 'y1': '100%',
            'x2': '0%', 'y2': '0%',
        })
        cmap = plt.get_cmap(cfg.CONFIG['cmap_name'])
        for t in np.linspace(0.0, 1.0, 33):
            rgba = cmap(float(t))
            rgb = '#%02x%02x%02x' % tuple(int(round(255 * c)) for c in rgba[:3])
            ET.SubElement(gradient, svg_tag('stop'), {
                'offset': f'{100.0 * float(t):.3f}%',
                'stop-color': rgb,
                'stop-opacity': '1',
            })

        gradient_group = add_group(cbar_layer, 'Shared_Colorbar_Gradient', 'Colorbar Gradient')
        ET.SubElement(gradient_group, svg_tag('rect'), {
            'id': 'Shared_Colorbar_Gradient_Rect',
            'x': f'{x0:.3f}',
            'y': f'{bar_y:.3f}',
            'width': f'{bar_w:.3f}',
            'height': f'{bar_h:.3f}',
            'fill': 'url(#Shared_Colorbar_Gradient_Def)',
            'stroke': '#555555',
            'stroke-width': '0.8',
        })

        ticks_group = add_group(cbar_layer, 'Shared_Colorbar_Ticks', 'Colorbar Ticks')
        ticks = [0.0, 0.5, 1.0] if cfg.MAP_KIND == 'probSubj' else [vmin, 0.5 * (vmin + vmax), vmax]
        tick_size = float(getattr(cfg, 'CBAR_TICK_FONTSIZE', 16))
        for tick_idx, tick in enumerate(ticks):
            frac = 0.0 if vmax == vmin else (float(tick) - vmin) / (vmax - vmin)
            y = bar_y + bar_h * (1.0 - frac)
            ET.SubElement(ticks_group, svg_tag('line'), {
                'id': f'Shared_Colorbar_Tick_Line_{tick_idx + 1:02d}',
                'x1': f'{x0 + bar_w:.3f}',
                'y1': f'{y:.3f}',
                'x2': f'{x0 + bar_w + 6.0:.3f}',
                'y2': f'{y:.3f}',
                'stroke': '#333333',
                'stroke-width': '1.0',
            })
            add_text(
                ticks_group, f'{float(tick):.2f}',
                x0 + bar_w + 10.0, y,
                f'Shared_Colorbar_Tick_Label_{tick_idx + 1:02d}',
                tick_size, fill='#333333', anchor='start', baseline='middle',
            )

        title = getattr(
            cfg, 'SVG_COLORBAR_TITLE',
            'Subject probability' if cfg.MAP_KIND == 'probSubj' else 'Mean intensity'
        )
        title_group = add_group(cbar_layer, 'Shared_Colorbar_Title', 'Colorbar Title')
        add_text(
            title_group, title,
            x0 + bar_w / 2.0, bar_y - 14.0,
            'Shared_Colorbar_Title_Text',
            float(getattr(cfg, 'SVG_COLORBAR_TITLE_FONTSIZE', 15)),
            fill='#333333', anchor='middle', baseline='auto',
        )

    out_svg = Path(out_svg)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    try:
        ET.indent(tree, space='  ')
    except AttributeError:
        pass
    tree.write(out_svg, encoding='utf-8', xml_declaration=True)

def save_cortical_surfaces(parcel_ctx, out_png, cfg):
    atlas_img = parcel_ctx['atlas_img']
    atlas_data = parcel_ctx.get('atlas_data', atlas_img.get_fdata().astype(np.int32))
    cereb_mask_data = parcel_ctx['cereb_mask_data']
    subcort_mask_data = ((atlas_data > 1000) & (atlas_data < 2000)).astype(np.uint8)

    pial_l = parcel_ctx['fsavg_cache']['pial_l']
    pial_r = parcel_ctx['fsavg_cache']['pial_r']
    curv_l = parcel_ctx['fsavg_cache']['curv_l']
    curv_r = parcel_ctx['fsavg_cache']['curv_r']
    bsurf_l = parcel_ctx['bsurf_l']
    bsurf_r = parcel_ctx['bsurf_r']
    ipsi = parcel_ctx['ipsi']
    contra = parcel_ctx['contra']
    cluster_paths = parcel_ctx['cluster_paths']
    cluster_labels = parcel_ctx['cluster_labels']

    mean_scale_mode = getattr(cfg, 'MEAN_SCALE_MODE', 'per_mode')
    tmpdir = tempfile.mkdtemp(prefix=f"cortical_pc{parcel_ctx['pc_id']:04d}_")
    mode_blocks = []

    try:
        shared_cbar = None
        if cfg.MAP_KIND == 'probSubj':
            vmin_global, vmax_global = _compute_global_probsubj_scale()
            shared_cbar = (vmin_global, vmax_global)
        elif cfg.MAP_KIND == 'mean' and mean_scale_mode == 'shared_minmax':
            vmin_global, vmax_global = _compute_shared_mean_minmax(
                cluster_paths, atlas_img, pial_l, pial_r, cfg
            )
            shared_cbar = (vmin_global, vmax_global)

        for img_path, mode_label in zip(cluster_paths, cluster_labels):
            if cfg.MAP_KIND == 'probSubj':
                vmin, vmax = vmin_global, vmax_global
                draw_local = False
            elif cfg.MAP_KIND == 'mean' and mean_scale_mode == 'shared_minmax':
                vmin, vmax = vmin_global, vmax_global
                draw_local = False
            else:
                vmin, vmax = _compute_mode_scale(img_path, atlas_img, pial_l, pial_r, cfg)
                draw_local = True

            mode_blocks.append(make_mode_block_image(
                img_path, mode_label, atlas_img, cereb_mask_data, subcort_mask_data,
                pial_l, pial_r, curv_l, curv_r, bsurf_l, bsurf_r,
                ipsi, contra, tmpdir, cfg, vmin, vmax,
                draw_local_colorbar=draw_local,
            ))
            gc.collect()

        formats = normalized_formats(getattr(cfg, 'EXPORT_FORMATS', ('png', 'svg')))
        png_path = Path(out_png).with_suffix('.png')
        svg_path = Path(out_png).with_suffix('.svg')

        if 'png' in formats:
            assemble_cortical_png(mode_blocks, str(png_path), cfg, shared_cbar=shared_cbar)
        if 'svg' in formats:
            assemble_cortical_svg(mode_blocks, str(svg_path), cfg, shared_cbar=shared_cbar)
    finally:
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass

def build_fsaverage_cache(mesh_name='fsaverage5'):
    fsavg = datasets.fetch_surf_fsaverage(mesh=mesh_name)
    return dict(
        pial_l=fsavg.pial_left,
        pial_r=fsavg.pial_right,
        curv_l=fsavg.curv_left,
        curv_r=fsavg.curv_right,
    )