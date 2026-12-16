"""Render sex-distribution panels for the saved SPARK modes."""

import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from story3_export import save_matplotlib_figure


HCP_RUN = re.compile(
    r"(?<!\d)(\d{6})[-_/]+(?:RFMRI_)?REST([1-4])[-_/]?(LR|RL)(?![A-Z0-9])",
    re.IGNORECASE,
)
HCP_ID = re.compile(r"^(?:sub[-_])?(\d{6})(?:\.0+)?$", re.IGNORECASE)
ID_FIELDS = ("subject", "subject_id", "participant", "participant_id")
RUN_FIELDS = (
    "run_id", "run", "subject_run", "run_label", *ID_FIELDS,
    "path", "atom_path", "path_atom", "file_path", "filepath", "file", "atom_file",
)
MIN_VALID_FRACTION = 0.95


def _read_sex_csv(path):
    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    table.columns = table.columns.str.strip().str.lower()
    if table.empty:
        raise ValueError(f"{path}: no data rows.")
    return table


def _read_membership(path):
    """Read unique HCP run–mode memberships from the atom table."""
    table = _read_sex_csv(path)
    fields = [field for field in RUN_FIELDS if field in table]
    if not fields or "cluster" not in table:
        raise ValueError(f"{path}: expected run information and a cluster column.")

    rows = []
    for line, row in enumerate(table[fields].itertuples(index=False, name=None), start=2):
        values = dict(zip(fields, row))
        matches = {
            (participant, rest, direction.upper())
            for value in values.values()
            for participant, rest, direction in HCP_RUN.findall(value)
        }
        if len(matches) != 1:
            raise ValueError(
                f"{path}:{line}: expected one HCP run such as 100307_REST1_LR; "
                f"found {sorted(matches)}."
            )
        participant, rest, direction = matches.pop()
        for field in ID_FIELDS:
            explicit_id = HCP_ID.fullmatch(values.get(field, "").strip())
            if explicit_id and explicit_id[1] != participant:
                raise ValueError(f"{path}:{line}: {field} disagrees with the HCP run ID.")
        rows.append((participant, f"{participant}_REST{rest}_{direction}"))

    result = pd.DataFrame(rows, columns=["participant_id", "run_id"])
    mode_ids = pd.to_numeric(table["cluster"], errors="raise")
    if not (np.isfinite(mode_ids) & mode_ids.ge(0) & mode_ids.mod(1).eq(0)).all():
        raise ValueError(f"{path}: expected nonnegative integer cluster IDs.")
    result["mode_id"] = mode_ids.astype(int)
    return result.drop_duplicates(ignore_index=True)


def _read_demographics(path):
    table = _read_sex_csv(path)
    id_column = next((c for c in (*ID_FIELDS, "id", "subject id", "participant id") if c in table), None)
    sex_column = next((c for c in ("sex", "gender") if c in table), None)
    if id_column is None or sex_column is None:
        raise ValueError(f"{path}: expected an HCP subject ID and a sex or gender column.")
    demographics = pd.DataFrame({
        "participant_id": table[id_column].str.strip().str.extract(
            HCP_ID, expand=False
        ),
        "sex": table[sex_column].str.strip().str.upper().map(
            {"M": "M", "MALE": "M", "F": "F", "FEMALE": "F"}
        ),
    })
    demographics = demographics.dropna().drop_duplicates()
    if demographics["participant_id"].duplicated().any():
        raise ValueError(f"{path}: conflicting M/F entries for the same participant.")
    return demographics.set_index("participant_id")["sex"]


def _run_ratio(numerator, denominator):
    return np.divide(
        numerator, denominator,
        out=np.full(np.shape(denominator), np.nan, dtype=float),
        where=denominator > 0,
    )


def _summarize_modes(membership, roster, baseline, is_male, weights):
    """Compute observed run fractions and paired-participant percentile intervals."""
    participants = is_male.index
    male = is_male.to_numpy(dtype=int)
    per_mode = (
        membership.groupby(["participant_id", "mode_id"]).size()
        .unstack(fill_value=0).reindex(participants, fill_value=0).sort_index(axis=1)
    )
    mode_runs = per_mode.to_numpy(dtype=int)
    male_mode_runs = mode_runs * male[:, None]
    baseline_runs = (
        baseline.groupby("participant_id").size().reindex(participants, fill_value=0)
        .to_numpy(dtype=int)
    )
    male_baseline_runs = baseline_runs * male
    baseline_fraction = male_baseline_runs.sum() / baseline_runs.sum()
    bootstrap_baseline = _run_ratio(weights @ male_baseline_runs, weights @ baseline_runs)
    bootstrap_mode = _run_ratio(weights @ male_mode_runs, weights @ mode_runs)
    bootstrap_delta = bootstrap_mode - bootstrap_baseline[:, None]
    cohort_runs_by_participant = roster.groupby("participant_id")["run_id"].nunique()

    rows = []
    for i, mode in enumerate(per_mode.columns):
        runs = int(mode_runs[:, i].sum())
        male_runs = int(male_mode_runs[:, i].sum())
        fraction = male_runs / runs
        valid = np.isfinite(bootstrap_mode[:, i])
        valid_delta = np.isfinite(bootstrap_delta[:, i])
        status = "ok"
        limits, delta_limits = (np.nan, np.nan), (np.nan, np.nan)
        if male_runs in (0, runs):
            # A resampling interval would collapse to 0 or 1 at this boundary.
            status = "one_sex_observed"
        elif valid.mean() < MIN_VALID_FRACTION:
            status = "too_many_empty_bootstrap_samples"
        else:
            limits = np.percentile(bootstrap_mode[valid, i], [2.5, 97.5])
            if valid_delta.mean() >= MIN_VALID_FRACTION:
                delta_limits = np.percentile(bootstrap_delta[valid_delta, i], [2.5, 97.5])

        rows.append({
            "mode_id": int(mode),
            "mode_number": int(mode) + 1,
            "mode_label": f"Mode {int(mode) + 1}",
            "n_runs": runs,
            "n_male_runs": male_runs,
            "n_female_runs": runs - male_runs,
            "n_participants_in_mode": int(np.count_nonzero(mode_runs[:, i])),
            "male_run_fraction": fraction,
            "ci95_lower": limits[0],
            "ci95_upper": limits[1],
            "baseline_n_runs": int(baseline_runs.sum()),
            "baseline_n_male_runs": int(male_baseline_runs.sum()),
            "baseline_male_run_fraction": baseline_fraction,
            "difference_from_baseline_pp": 100 * (fraction - baseline_fraction),
            "difference_ci95_lower_pp": 100 * delta_limits[0],
            "difference_ci95_upper_pp": 100 * delta_limits[1],
            "baseline_difference_ci_status": (
                status if status != "ok"
                else "ok" if valid_delta.mean() >= MIN_VALID_FRACTION
                else "too_many_empty_bootstrap_samples"
            ),
            "bootstrap_n_participants": len(participants),
            "bootstrap_roster_n_runs": len(roster),
            "bootstrap_n_participants_with_two_runs": int(cohort_runs_by_participant.eq(2).sum()),
            "bootstrap_replicates": len(weights),
            "bootstrap_valid_mode_replicates": int(valid.sum()),
            "bootstrap_valid_difference_replicates": int(valid_delta.sum()),
            "ci_status": status,
        })
    return pd.DataFrame(rows)


def prepare_sex_distribution(cfg, parcel_ids):
    """Calculate each requested parcel's run fractions and paired-run intervals."""
    hub_inputs = {
        'connector': (Path(cfg.RUN_ROOT_CONN), cfg.PC_CONNECTOR_IDS_RAW),
        'provincial': (Path(cfg.RUN_ROOT_PROV), cfg.PC_PROVINCIAL_IDS_RAW),
    }
    if cfg.RUN_HUB_TYPE not in hub_inputs:
        raise ValueError("RUN_HUB_TYPE must be 'connector' or 'provincial'.")
    target_root, target_parcels = hub_inputs[cfg.RUN_HUB_TYPE]
    selected_ids = list(dict.fromkeys(map(int, parcel_ids)))
    if not selected_ids:
        raise ValueError('No parcels are selected for sex-distribution plotting.')
    unknown = set(selected_ids).difference(map(int, target_parcels))
    if unknown:
        raise ValueError(f'Parcel IDs {sorted(unknown)} do not belong to the selected hub list.')
    if cfg.SEX_BOOTSTRAP_DRAWS < 1000 or cfg.SEX_BOOTSTRAP_SEED < 0:
        raise ValueError('Use at least 1,000 draws and a nonnegative bootstrap seed.')

    def membership_path(root, parcel_id):
        return (
            root / cfg.SEX_RUN_VARIANT / f'parcel_{parcel_id:04d}'
            / cfg.CLUSTER_SUBDIR / 'membership.csv'
        )

    selected_paths = {
        parcel_id: membership_path(target_root, parcel_id)
        for parcel_id in selected_ids
    }
    missing = [str(path) for path in selected_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing membership files for selected parcels:\n' + '\n'.join(missing))

    # The complete hub lists in the control panel define the roster.
    # Plotting a subset does not change those lists or the participant draws.
    roster_paths = {
        path
        for root, configured_ids in hub_inputs.values()
        for parcel_id in configured_ids
        if (path := membership_path(root, int(parcel_id))).is_file()
    }
    memberships = {path: _read_membership(path) for path in sorted(roster_paths)}
    roster = pd.concat(
        [table[['participant_id', 'run_id']] for table in memberships.values()],
        ignore_index=True,
    ).drop_duplicates(ignore_index=True)
    counts = roster.groupby('participant_id')['run_id'].nunique()
    if len(counts) < 2:
        raise ValueError('At least two participants are required for the sex-distribution analysis.')
    if counts.gt(2).any():
        raise ValueError('A participant has more than two runs in the roster. Check the membership files.')

    demographics_path = Path(cfg.DEMOGRAPHICS_CSV)
    if not demographics_path.is_file():
        raise FileNotFoundError(f'Missing demographics file: {demographics_path}')
    sex = _read_demographics(demographics_path)
    missing_sex = counts.index.difference(sex.index)
    if len(missing_sex):
        raise ValueError(f'The demographics CSV has no M/F entry for {len(missing_sex)} roster participants.')
    is_male = sex.reindex(counts.index).eq('M')
    n_participants = len(is_male)
    weights = np.random.default_rng(cfg.SEX_BOOTSTRAP_SEED).multinomial(
        n_participants,
        np.full(n_participants, 1.0 / n_participants),
        size=cfg.SEX_BOOTSTRAP_DRAWS,
    ).astype(np.int32)

    # Complete the input checks and calculations before replacing any plots.
    results = {}
    for parcel_id, path in selected_paths.items():
        membership = memberships[path]
        baseline = membership.drop_duplicates('run_id')
        table = _summarize_modes(membership, roster, baseline, is_male, weights)
        table.insert(0, 'parcel_id', parcel_id)
        table.insert(0, 'hub_class', cfg.RUN_HUB_TYPE)
        results[parcel_id] = table

    print(f'Bootstrap roster: {n_participants} participants, {len(roster)} unique runs.')
    n_unpaired = int(counts.eq(1).sum())
    if n_unpaired:
        print(f'Roster note: {n_unpaired} participant(s) have one available run.')
    return results


def save_parcel_sex_distribution(output_root, parcel_id, table, cfg):
    """Write a parcel's sex plots under the existing control-panel filenames."""
    pid_tag = f'parcel_{int(parcel_id):04d}'
    output_png = Path(output_root) / pid_tag / f'{pid_tag}_sex_distribution.png'
    baseline_m = float(table['baseline_male_run_fraction'].iat[0])
    with plt.rc_context({'svg.fonttype': 'none'}):
        return save_sex_distribution(str(output_png), table, baseline_m, cfg)


def run_sex_distribution_only(cfg, parcel_ids, output_root):
    """Prepare all selected sex panels before writing any, then save only those panels."""
    results = prepare_sex_distribution(cfg, parcel_ids)
    for parcel_id, table in results.items():
        saved = save_parcel_sex_distribution(output_root, parcel_id, table, cfg)
        for path in saved:
            print(f'[OK] Updated {path}')
    return pd.concat(results.values(), ignore_index=True)


def load_sex_distribution_summary(summary_csv, parcel_id):
    """Read the updated sex-distribution rows and baseline for one parcel."""
    summary = pd.read_csv(summary_csv)
    required = {
        "parcel_id", "mode_id", "n_runs", "male_run_fraction",
        "ci95_lower", "ci95_upper", "baseline_male_run_fraction",
    }
    missing = required.difference(summary.columns)
    if missing:
        raise ValueError(f"{summary_csv}: missing columns {sorted(missing)}.")

    rows = summary.loc[summary["parcel_id"].eq(int(parcel_id))].copy()
    if rows.empty:
        raise ValueError(f"{summary_csv}: no sex-distribution results for parcel {parcel_id}.")
    if rows["mode_id"].duplicated().any():
        raise ValueError(f"{summary_csv}: duplicate mode IDs for parcel {parcel_id}.")

    baselines = rows["baseline_male_run_fraction"].unique()
    if len(baselines) != 1 or not np.isfinite(baselines[0]) or not 0 <= baselines[0] <= 1:
        raise ValueError(f"{summary_csv}: expected one valid overall male fraction for parcel {parcel_id}.")
    return rows.sort_values("mode_id"), float(baselines[0])


def _resolve_control_panel_summary(out_png, df_plot, baseline_m, cfg):
    """Use the saved interval table with the original control-panel call."""
    if df_plot is None or "male_run_fraction" in df_plot:
        return df_plot, baseline_m

    output_path = Path(out_png)
    parcel_match = re.fullmatch(r"parcel_(\d+)_sex_distribution", output_path.stem)
    if parcel_match is None:
        parcel_match = re.fullmatch(r"parcel_(\d+)", output_path.parent.name)

    summary_csv = getattr(cfg, "SEX_SUMMARY_CSV", None)
    base_dir = getattr(cfg, "BASE_DIR", None)
    if summary_csv is None and base_dir:
        summary_csv = (
            Path(base_dir) / "sex_distribution_participant_bootstrap"
            / "sex_distribution_bootstrap_summary.csv"
        )

    if parcel_match is None:
        reason = f"Could not identify a parcel from {output_path}."
    elif summary_csv is None:
        reason = "Config has neither BASE_DIR nor SEX_SUMMARY_CSV."
    else:
        try:
            return load_sex_distribution_summary(summary_csv, int(parcel_match[1]))
        except (FileNotFoundError, ValueError) as exc:
            reason = str(exc)

    if not df_plot.empty:
        warnings.warn(
            f"Legacy sex-distribution input: plotting estimates without error bars. {reason}",
            stacklevel=3,
        )
    return df_plot, baseline_m


def save_sex_distribution(out_png, df_plot, baseline_m, cfg):
    """Plot run-level estimates and load the updated intervals when available."""
    df_plot, baseline_m = _resolve_control_panel_summary(out_png, df_plot, baseline_m, cfg)
    fig = plt.figure(figsize=(7.4, 5.2), dpi=180, facecolor="white")
    try:
        _draw_sex_distribution(fig, df_plot, baseline_m, cfg)
        return save_matplotlib_figure(
            fig, out_png,
            formats=getattr(cfg, "EXPORT_FORMATS", ("png", "svg")),
            dpi=getattr(cfg, "PLOT_DPI", 300),
            bbox_inches="tight", pad_inches=0.03, facecolor="white",
        )
    finally:
        plt.close(fig)


def _draw_sex_distribution(fig, df_plot, baseline_m, cfg):
    fig.text(
        0.5, 0.96, "Sex distribution", ha="center", va="top",
        fontsize=cfg.SEX_TITLE_FONTSIZE, color="0.12", weight="bold",
    )
    ax = fig.add_axes([0.14, 0.40, 0.62, 0.45])
    if df_plot is None or df_plot.empty:
        ax.text(
            0.5, 0.5, "No sex data", ha="center", va="center",
            fontsize=cfg.SEX_LABEL_FONTSIZE,
        )
        ax.set_axis_off()
        return

    if "male_run_fraction" in df_plot:
        rows = df_plot.sort_values("mode_id")
        mode_numbers = rows["mode_number"] if "mode_number" in rows else rows["mode_id"] + 1
        fractions = rows["male_run_fraction"].to_numpy(dtype=float)
        run_counts = rows["n_runs"].to_numpy(dtype=int)
        low = rows["ci95_lower"].to_numpy(dtype=float)
        high = rows["ci95_upper"].to_numpy(dtype=float)
    else:
        # Keep older callers usable, but omit their independent-run intervals.
        rows = df_plot.sort_values("mode")
        mode_numbers = rows["mode"] + 1
        fractions = rows["p"].to_numpy(dtype=float)
        run_counts = rows["N"].to_numpy(dtype=int)
        low = high = np.full(len(rows), np.nan)

    y = np.arange(len(rows))
    has_ci = np.isfinite(low) & np.isfinite(high)
    color = getattr(cfg, "SEX_COLOR", "C0")
    baseline_color = "0.35"

    ax.axvline(
        baseline_m, color=baseline_color, linestyle="--",
        linewidth=cfg.SEX_BASELINE_LW, zorder=1,
    )
    if has_ci.any():
        ax.hlines(y[has_ci], low[has_ci], high[has_ci], color=color, linewidth=1.2)
        ax.vlines(low[has_ci], y[has_ci] - 0.08, y[has_ci] + 0.08, color=color, linewidth=1.0)
        ax.vlines(high[has_ci], y[has_ci] - 0.08, y[has_ci] + 0.08, color=color, linewidth=1.0)
    ax.plot(
        fractions, y, "o", color=color, markersize=cfg.SEX_MARKER_SIZE,
        zorder=3, clip_on=False,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([f"Mode {int(number)}" for number in mode_numbers],
                       fontsize=cfg.SEX_LABEL_FONTSIZE)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Male fraction", fontsize=cfg.SEX_LABEL_FONTSIZE, labelpad=8)
    ax.tick_params(axis="x", labelsize=cfg.SEX_TICK_FONTSIZE)
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", alpha=0.3)

    ax.text(
        1.21, 1.025, "Resting-state\nruns per mode", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=cfg.SEX_N_FONTSIZE,
        color="0.30", clip_on=False,
    )
    for position, count in zip(y, run_counts):
        ax.text(
            1.21, position, str(count), transform=ax.get_yaxis_transform(),
            ha="center", va="center", fontsize=cfg.SEX_N_FONTSIZE, clip_on=False,
        )

    legend_ax = fig.add_axes([0.08, 0.15, 0.84, 0.12])
    legend_ax.set_axis_off()
    legend_ax.legend(
        handles=[
            Line2D([], [], color=baseline_color, linestyle="--",
                   linewidth=cfg.SEX_BASELINE_LW, label="Overall male fraction"),
            Line2D([], [], color=color, marker="o", markersize=cfg.SEX_MARKER_SIZE,
                   linestyle="-" if has_ci.any() else "none", linewidth=1.2,
                   label="Mode estimate (95% CI)" if has_ci.any() else "Mode estimate"),
        ],
        loc="center left", fontsize=max(10, cfg.SEX_LABEL_FONTSIZE - 3),
        frameon=False, handlelength=2.6, borderaxespad=0.0,
    )
