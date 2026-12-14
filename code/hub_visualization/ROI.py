from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
from nilearn import plotting

from story3_common import roi_center_mni
from story3_export import save_matplotlib_figure


def _get_roi_color(cfg):
    """
    Return the ROI color from cfg.RUN_HUB_TYPE.

    Connector  -> red
    Provincial -> blue
    """
    hub_type = str(getattr(cfg, "RUN_HUB_TYPE", "")).strip().lower()

    connector_color = getattr(
        cfg,
        "ROI_CONNECTOR_COLOR",
        (0.80, 0.10, 0.10),
    )
    provincial_color = getattr(
        cfg,
        "ROI_PROVINCIAL_COLOR",
        (0.10, 0.30, 0.85),
    )

    if hub_type == "connector":
        return connector_color

    if hub_type == "provincial":
        return provincial_color

    raise ValueError(
        f"Unknown RUN_HUB_TYPE={hub_type!r}. "
        "Expected 'connector' or 'provincial'."
    )


def save_roi_plot(out_png, roi_img, roi_title, legend_lines, cfg):
    fig = plt.figure(figsize=(9.0, 4.8), dpi=180, facecolor="white")

    # ---------------------------------------------------------
    # Resolve hub-class color
    # ---------------------------------------------------------
    roi_color = _get_roi_color(cfg)
    hub_type = str(cfg.RUN_HUB_TYPE).strip().lower()

    print(
        f"[ROI] hub_type={hub_type!r}, "
        f"roi_color={tuple(float(x) for x in roi_color)}"
    )

    # ---------------------------------------------------------
    # Title
    # ---------------------------------------------------------
    fig.text(
        0.5,
        0.94,
        roi_title,
        ha="center",
        va="top",
        fontsize=cfg.ROI_TITLE_FONTSIZE,
        color="0.10",
        weight="bold",
    )

    # ---------------------------------------------------------
    # ROI plot
    # ---------------------------------------------------------
    roi_ax = fig.add_axes([0.12, 0.32, 0.76, 0.50])

    roi_u8 = (roi_img.get_fdata() > 0).astype("uint8")
    cut = roi_center_mni(roi_u8, roi_img.affine)

    if cut is not None:
        # The ROI image is binary/masked. A single display color is sufficient
        # once the correct class-specific RGB value has been selected.
        roi_cmap = ListedColormap([roi_color])

        display = plotting.plot_roi(
            roi_img,
            title=None,
            display_mode="ortho",
            cut_coords=cut,
            draw_cross=True,
            black_bg=cfg.ROI_BLACK_BG,
            cmap=roi_cmap,
            alpha=cfg.ROI_ALPHA,
            colorbar=False,
            vmin=0,
            vmax=1,
            axes=roi_ax,
            figure=fig,
        )

        # Light zoom
        for ax_obj in display.axes.values():
            try:
                xlim = ax_obj.ax.get_xlim()
                ylim = ax_obj.ax.get_ylim()

                xc = 0.5 * (xlim[0] + xlim[1])
                yc = 0.5 * (ylim[0] + ylim[1])

                xhalf = 0.45 * abs(xlim[1] - xlim[0])
                yhalf = 0.45 * abs(ylim[1] - ylim[0])

                ax_obj.ax.set_xlim(xc - xhalf, xc + xhalf)
                ax_obj.ax.set_ylim(yc - yhalf, yc + yhalf)

                for line in ax_obj.ax.lines:
                    line.set_linewidth(1.8)
                    line.set_color("black")

            except Exception:
                pass

    # ---------------------------------------------------------
    # Legend
    # ---------------------------------------------------------
    legend_text = "\n".join(legend_lines) if legend_lines else ""

    if legend_text.strip():
        fig.text(
            0.5,
            0.25,
            legend_text,
            ha="center",
            va="center",
            fontsize=cfg.ROI_TEXT_FONTSIZE,
            linespacing=cfg.ROI_TEXT_LINESPACING,
            color="0.18",
            bbox=dict(
                boxstyle="round,pad=0.30",
                facecolor="white",
                edgecolor="0.40",
                linewidth=1.0,
                alpha=0.95,
            ),
        )

    save_matplotlib_figure(
        fig,
        out_png,
        formats=getattr(cfg, "EXPORT_FORMATS", ("png", "svg")),
        dpi=getattr(cfg, "PLOT_DPI", 300),
        bbox_inches="tight",
        pad_inches=0.1,
        facecolor="white",
    )

    plt.close(fig)