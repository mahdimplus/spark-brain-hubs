# File naming and organization

## Hub identifiers

- Connector hubs: C1 through C18.
- Provincial hubs: P1 through P17.
- Match the exact identifiers in the manuscript and Supplementary Table S1. Do not renumber hubs or infer labels from a numerical atlas ID.
- Maintain one folder per hub: `results/hubs/connector/C1/` or `results/hubs/provincial/P1/`, for example.

## Hub-level outputs

Use the pattern `<hub_id>_<description>.<extension>`. For mode-specific outputs use `<hub_id>_mode-<two-digit mode index>_<description>.<extension>`. The mode index must preserve the validated numbering of the final clustering, starting at the index used in the paper (normally 01). Do not imply mode indices correspond across hubs.

Example names (illustrative only; not claims about C1's results):

| Path relative to hub directory | Intended content |
| --- | --- |
| `figures/C1_functional_modes.svg` | Multi-mode overview |
| `figures/C1_functional_modes.png` | Preview of the same figure |
| `figures/C1_mode-01_surface.svg` | Mode-specific surface visualization |
| `figures/C1_mode-01_roi.svg` | Mode-specific anatomical visualization |
| `figures/C1_radar.svg` | Hub-level radar plot |
| `probability_maps/C1_mode-01_probsubj.nii.gz` | Mode-specific subject-level group probability map |
| `probability_maps/C1_mode-01_probsubj.json` | Map metadata paired with the same basename |
| `tables/C1_hub_metrics.tsv` | Hub-level quantitative metrics |
| `tables/C1_mode_metrics.tsv` | Mode-level quantitative metrics |
| `tables/C1_network_weights.tsv` | Canonical network composition |

Use lower-case descriptive words separated by underscores; retain the upper-case hub identifiers. Use SVG + PNG for figures where appropriate, compressed NIfTI for volumetric probability maps, and CSV or TSV for tabular data (consistent within an output family). Do not append informal version suffixes such as final2 or new.

Probability-map sidecars should identify the hub/atlas parcel, mode index, spatial template, voxel dimensions, probability definition and units, denominator, thresholding status (including visualization-only thresholds), and source analysis variant. Preserve quantitative unthresholded values where approved; do not conflate display thresholds with underlying map values.

## Group and supplementary outputs

Group summaries go under `results/group/<analysis>/`; use descriptive filenames, such as `connector_vs_provincial_khubness.svg`.

Supplementary files should use verified manuscript numbering, e.g. `figure_S3_hierarchical_clustering.svg` and `table_S1_hub_registry.tsv`. Only use these filenames once the contents match the final supplementary material.

## Source code

Use descriptive snake_case Python/notebook names. Preserve existing function/module names required by imports. Use configurable input/output paths and provide execution instructions, dependency versions and appropriate environment information. Keep raw subject data, credentials, logs containing personal information, and unreviewed intermediate outputs out of the release.

## Large maps

Measure the total file sizes before upload. Decide whether approved maps fit regular Git storage or require external archival storage/LFS; record stable download links and checksums if files are hosted separately. Do not silently omit maps or place pointers in lieu of metadata.
