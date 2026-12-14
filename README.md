# Multiscale Functional Architecture of Brain Hubs Revealed by Graph Theory and Sparse Dictionary Learning

Companion repository for the Paper1 manuscript. This study combines graph-theoretical identification of brain hubs with SPARK (Sparsity-based Analysis of Reliable k-hubness), a sparse dictionary learning framework for characterizing overlapping functional organization.

**Status:** Under preparation; not yet a release. The directory structure currently reserves entries for all 18 connector hubs (C1–C18) and 17 provincial hubs (P1–P17). Results, code and citation metadata will be added and verified before public release.

## Repository guide

| Directory | Contents |
| --- | --- |
| [code/](code/) | Analysis pipeline and figure-generation workflows |
| [results/hubs/connector/](results/hubs/connector/) | Hub-level results for C1–C18 |
| [results/hubs/provincial/](results/hubs/provincial/) | Hub-level results for P1–P17 |
| [results/group/](results/group/) | Group-level hub identification, k-hubness, functional mode diversity and network composition |
| [supplementary/](supplementary/) | Supplementary figures and tables |
| [metadata/](metadata/) | Hub registry and release metadata |
| [docs/](docs/) | Data conventions, organization and release checks |

The hub labels match Figure 2 of the manuscript. The authoritative correspondence between hub labels and atlas parcels must be verified against Supplementary Table S1 before importing results.

## Data and code availability

This repository is being prepared for release. Raw HCP imaging data are not included; acquisition and access information will be documented separately. Only approved derived results and reproducible analysis code will be released.

## Citation and licensing

Citation, author information, and licensing will be finalized with the manuscript before publication.

See [file naming and organization](docs/file_naming.md) and the [release checklist](docs/release_checklist.md).
