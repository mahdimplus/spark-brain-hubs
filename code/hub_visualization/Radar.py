import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from story3_export import save_matplotlib_figure


# ============================================================
# Canonical network names and colors
# ============================================================

NETWORK_ALIASES = {
    # Visual
    "Vis": "Visual",
    "Visual": "Visual",
    "VisCent": "Visual",
    "VisPeri": "Visual",

    # Somatomotor
    "SomMot": "Somatomotor",
    "Somatomotor": "Somatomotor",
    "SomatoMotor": "Somatomotor",

    # Dorsal attention
    "DorsAttn": "Dorsal Attention",
    "Dorsal Attention": "Dorsal Attention",

    # Salience / ventral attention
    "VentAttn": "Salience / Ventral Attention",
    "SalVentAttn": "Salience / Ventral Attention",
    "Ventral Attention": "Salience / Ventral Attention",
    "Salience / Ventral Attention": "Salience / Ventral Attention",

    # Control
    "Cont": "Control",
    "Control": "Control",

    # Default
    "Default": "Default Mode",
    "Default Mode": "Default Mode",

    # Temporo-parietal
    "TempPar": "Temporo-Parietal",
    "Temporo-Parietal": "Temporo-Parietal",

    # Limbic
    "Limbic": "Limbic",

    # Subcortical
    "Subcortical": "Subcortical",

    # Cerebellum
    "Cerebellum": "Cerebellum",
}


DEFAULT_NETWORK_COLORS = {
    "Visual": "#7B3294",
    "Somatomotor": "#2C7BE5",
    "Dorsal Attention": "#2CA02C",
    "Salience / Ventral Attention": "#F28E2B",
    "Control": "#E5AE00",
    "Default Mode": "#D62728",
    "Temporo-Parietal": "#E75480",
    "Limbic": "#B8861B",
    "Subcortical": "#8A8A8A",
    "Cerebellum": "#009E9A",
}


def _canonical_network_name(label):
    label = str(label).strip()
    return NETWORK_ALIASES.get(label, label)


def _network_color(label, cfg):
    canonical = _canonical_network_name(label)

    custom = getattr(cfg, "RADAR_NETWORK_COLORS", {})
    if canonical in custom:
        return custom[canonical]
    if label in custom:
        return custom[label]

    return DEFAULT_NETWORK_COLORS.get(canonical, "#707070")


def _display_network_name(label):
    return _canonical_network_name(label)


def _add_colored_ring(ax, angles, colors, radial_limit, cfg):
    """
    Draw one colored arc per network around the outer radar boundary.
    """
    n = len(angles)
    if n == 0:
        return

    step = 2.0 * np.pi / n

    ring_inner_fraction = getattr(cfg, "RADAR_RING_INNER_FRAC", 0.90)
    ring_height_fraction = getattr(cfg, "RADAR_RING_HEIGHT_FRAC", 0.085)
    gap_fraction = getattr(cfg, "RADAR_RING_GAP_FRACTION", 0.08)

    ring_bottom = radial_limit * ring_inner_fraction
    ring_height = radial_limit * ring_height_fraction

    ax.bar(
        angles,
        np.full(n, ring_height),
        width=step * (1.0 - gap_fraction),
        bottom=ring_bottom,
        align="center",
        color=colors,
        edgecolor="white",
        linewidth=getattr(cfg, "RADAR_RING_EDGE_LW", 1.2),
        zorder=8,
    )


def save_radar_plot(out_png, radar_labels, radar_profile, cfg):
    prof = np.asarray(radar_profile, dtype=float).copy()
    labels_raw = list(radar_labels)

    threshold = float(getattr(cfg, "RADAR_THRESHOLD", 0.0))
    top_n = getattr(cfg, "RADAR_TOPN", None)

    # ---------------------------------------------------------
    # Optional filtering
    # ---------------------------------------------------------
    if top_n is not None:
        idx = np.argsort(prof)[::-1][: int(top_n)]
        prof = prof[idx]
        labels_raw = [labels_raw[i] for i in idx]
    else:
        keep = prof >= threshold

        if prof.size > 0 and not keep.any():
            keep[np.argmax(prof)] = True

        prof = prof[keep]
        labels_raw = [
            label for label, retained in zip(labels_raw, keep)
            if retained
        ]

    if prof.size == 0:
        prof = np.array([1.0], dtype=float)
        labels_raw = ["NA"]

    labels_display = [_display_network_name(x) for x in labels_raw]
    colors = [_network_color(x, cfg) for x in labels_raw]

    n_networks = len(prof)

    angles = np.linspace(
        0.0,
        2.0 * np.pi,
        n_networks,
        endpoint=False,
    )
    angles_closed = np.concatenate([angles, angles[:1]])
    values_closed = np.concatenate([prof, prof[:1]])

    # ---------------------------------------------------------
    # Figure layout:
    # radar left, legend right
    # ---------------------------------------------------------
    fig = plt.figure(
        figsize=getattr(cfg, "RADAR_FIGSIZE", (12.0, 7.0)),
        dpi=getattr(cfg, "RADAR_DPI", 300),
        facecolor="white",
    )

    ax = fig.add_axes(
        getattr(cfg, "RADAR_AX_RECT", [0.06, 0.10, 0.56, 0.82]),
        polar=True,
    )

    legend_ax = fig.add_axes(
        getattr(cfg, "RADAR_LEGEND_RECT", [0.68, 0.12, 0.29, 0.76])
    )
    legend_ax.axis("off")

    # First network at top; clockwise direction
    ax.set_theta_offset(np.pi / 2.0)
    ax.set_theta_direction(-1)

    # ---------------------------------------------------------
    # Radar profile
    # ---------------------------------------------------------
    polygon_color = getattr(cfg, "RADAR_POLYGON_COLOR", "#303030")

    ax.plot(
        angles_closed,
        values_closed,
        color=polygon_color,
        linewidth=getattr(cfg, "RADAR_LINEWIDTH", 3.0),
        zorder=5,
    )

    ax.fill(
        angles_closed,
        values_closed,
        color=polygon_color,
        alpha=getattr(cfg, "RADAR_FILL_ALPHA", 0.18),
        zorder=3,
    )

    # Colored vertices
    ax.scatter(
        angles,
        prof,
        c=colors,
        s=getattr(cfg, "RADAR_VERTEX_SIZE", 75),
        edgecolors="white",
        linewidths=getattr(cfg, "RADAR_VERTEX_EDGE_LW", 1.2),
        zorder=7,
    )

    # ---------------------------------------------------------
    # Radial scale and ring-value labels
    # ---------------------------------------------------------
    rmax = max(float(np.nanmax(prof)), 1e-6)
    radial_headroom = getattr(cfg, "RADAR_RADIAL_HEADROOM", 1.20)
    radial_limit = rmax * radial_headroom

    ax.set_ylim(0.0, radial_limit)

    # Preserve informative ring values, but keep them away from the polygon.
    # We omit the zero label because it crowds the center and adds little value.
    n_rings = int(getattr(cfg, "RADAR_N_RINGS", 4))
    n_rings = max(3, n_rings)

    radial_ticks_all = np.linspace(0.0, rmax, n_rings)
    radial_ticks = radial_ticks_all[1:]

    ax.set_yticks(radial_ticks)
    ax.set_yticklabels(
        [f"{x:.2f}" for x in radial_ticks],
        fontsize=getattr(cfg, "RADAR_FONTSIZE_RTICKS", 14),
        color="0.25",
        ha="center",
        va="center",
    )

    # Put the radial labels in a relatively open sector instead of across
    # the right-hand horizontal spoke.
    ax.set_rlabel_position(
        getattr(cfg, "RADAR_RLABEL_POSITION", 22.5)
    )

    # White background behind each value improves legibility against
    # gridlines and the filled polygon.
    for label in ax.get_yticklabels():
        label.set_bbox(
            dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.90,
                pad=getattr(cfg, "RADAR_RTICK_BBOX_PAD", 1.2),
            )
        )

    # Keep axis spokes, but remove numeric network indices
    ax.set_xticks(angles)
    ax.set_xticklabels([""] * n_networks)

    ax.grid(
        True,
        color=getattr(cfg, "RADAR_GRID_COLOR", "0.78"),
        linewidth=getattr(cfg, "RADAR_GRID_LINEWIDTH", 0.8),
        alpha=getattr(cfg, "RADAR_GRID_ALPHA", 0.70),
    )

    ax.spines["polar"].set_color(
        getattr(cfg, "RADAR_SPINE_COLOR", "0.45")
    )
    ax.spines["polar"].set_linewidth(
        getattr(cfg, "RADAR_SPINE_LINEWIDTH", 1.2)
    )

    # ---------------------------------------------------------
    # Outer segmented color ring
    # ---------------------------------------------------------
    _add_colored_ring(
        ax,
        angles,
        colors,
        radial_limit,
        cfg,
    )

    # ---------------------------------------------------------
    # Optional value labels at each vertex
    # ---------------------------------------------------------
    if getattr(cfg, "RADAR_SHOW_VERTEX_VALUES", False):
        value_offset = radial_limit * 0.035

        for angle, value in zip(angles, prof):
            ax.text(
                angle,
                value + value_offset,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=getattr(cfg, "RADAR_VERTEX_VALUE_FONTSIZE", 11),
                color="0.15",
                zorder=9,
            )

    # ---------------------------------------------------------
    # Dedicated legend panel
    # ---------------------------------------------------------
    legend_ax.text(
        0.0,
        1.02,
        "Network",
        ha="left",
        va="bottom",
        fontsize=getattr(cfg, "RADAR_LEGEND_TITLE_FONTSIZE", 19),
        weight="bold",
        color="0.12",
        transform=legend_ax.transAxes,
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=getattr(cfg, "RADAR_LEGEND_MARKER_SIZE", 11),
        )
        for color in colors
    ]

    legend_ax.legend(
        legend_handles,
        labels_display,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.98),
        frameon=False,
        fontsize=getattr(cfg, "RADAR_LEGEND_FONTSIZE", 17),
        handletextpad=0.75,
        labelspacing=getattr(cfg, "RADAR_LEGEND_LINESPACING", 1.05),
        borderaxespad=0.0,
    )

    # ---------------------------------------------------------
    # Optional title
    # ---------------------------------------------------------
    title = getattr(cfg, "RADAR_TITLE", "")
    if title:
        fig.suptitle(
            title,
            fontsize=getattr(cfg, "RADAR_TITLE_FONTSIZE", 20),
            weight="bold",
            y=0.97,
        )

    save_matplotlib_figure(
        fig,
        out_png,
        formats=getattr(cfg, "EXPORT_FORMATS", ("png", "svg")),
        dpi=getattr(cfg, "PLOT_DPI", 300),
        bbox_inches="tight",
        pad_inches=getattr(cfg, "RADAR_PAD_INCHES", 0.08),
        facecolor="white",
    )

    plt.close(fig)