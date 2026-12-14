import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from story3_export import save_matplotlib_figure


def save_sex_distribution(out_png, df_plot, baseline_m, cfg):
    fig = plt.figure(figsize=(7.4, 5.2), dpi=180, facecolor='white')
    fig.text(0.5, 0.96, 'Sex distribution', ha='center', va='top', fontsize=cfg.SEX_TITLE_FONTSIZE, color='0.12', weight='bold')
    ax = fig.add_axes([0.14, 0.4, 0.62, 0.48])

    if df_plot is None or df_plot.empty:
        ax.text(0.5, 0.5, 'No sex data', ha='center', va='center', fontsize=cfg.SEX_LABEL_FONTSIZE)
        ax.set_axis_off()
    else:
        y = np.arange(len(df_plot))
        ax.errorbar(df_plot['p'], y,
                    xerr=[df_plot['p'] - df_plot['low'], df_plot['high'] - df_plot['p']],
                    fmt='o', capsize=3, markersize=cfg.SEX_MARKER_SIZE, linewidth=1.2)
        ax.axvline(baseline_m, linestyle='--', linewidth=cfg.SEX_BASELINE_LW)
        ax.set_yticks(y)
        ax.set_yticklabels([f'Mode {m}' for m in df_plot['mode']], fontsize=cfg.SEX_LABEL_FONTSIZE)
        ax.set_xlim(0, 1)
        ax.set_xlabel('Male fraction', fontsize=cfg.SEX_LABEL_FONTSIZE, labelpad=8)
        ax.tick_params(axis='x', labelsize=cfg.SEX_TICK_FONTSIZE)
        for i, n in enumerate(df_plot['N']):
            ax.text(1.02, i, f'N={n}', va='center', fontsize=cfg.SEX_N_FONTSIZE)
        ax.grid(True, axis='x', alpha=0.3)

    legend_ax = fig.add_axes([0.08, 0.15, 0.84, 0.12])
    legend_ax.axis('off')
    proxy_baseline = Line2D([0], [0], linestyle='--', linewidth=cfg.SEX_BASELINE_LW, color='C0')
    proxy_ci = Line2D([0], [0], marker='o', linestyle='-', linewidth=1.2, markersize=cfg.SEX_MARKER_SIZE, color='C0')
    legend_ax.legend(handles=[proxy_baseline, proxy_ci],
                     labels=['overall male fraction', 'mode estimate ± 95% CI'],
                     loc='center left', fontsize=max(10, cfg.SEX_LABEL_FONTSIZE - 3), frameon=False,
                     handlelength=2.6, borderaxespad=0.0, ncol=1)
    legend_ax.text(0.98, 0.50, 'N: subjects per mode', ha='right', va='center',
                   fontsize=max(10, cfg.SEX_LABEL_FONTSIZE - 3), color='0.30', transform=legend_ax.transAxes)
    save_matplotlib_figure(
        fig, out_png,
        formats=getattr(cfg, 'EXPORT_FORMATS', ('png', 'svg')),
        dpi=getattr(cfg, 'PLOT_DPI', 300),
        bbox_inches='tight', pad_inches=0.03, facecolor='white'
    )
    plt.close(fig)
