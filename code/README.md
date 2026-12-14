# Analysis code

These directories organize the workflows used to produce the manuscript results. Original source files have not yet been imported. Preserve module filenames and import relationships when migrating the validated pipeline; remove local/HPC-specific paths and review notebook outputs before release.

| Directory | Intended workflow |
| --- | --- |
| [preprocessing/](preprocessing/) | HCP postprocessing and input preparation |
| [parcellation/](parcellation/) | Composite atlas construction |
| [spark/](spark/) | SPARK steps 1–6 and probability-map generation |
| [graph/](graph/) | Functional connectomes, graph metrics and hub classification |
| [functional_modes/](functional_modes/) | Atom scoring, selection, clustering and group probability maps |
| [analysis/](analysis/) | k-hubness, local mode diversity and network composition statistics |
| [visualization/](visualization/) | Manuscript, supplementary and hub-level visualization |
