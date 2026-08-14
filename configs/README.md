# Paper Configurations

This directory contains only the six configurations used for the paper-scale
baseline and FReP-Flow runs. The `image_path`, `data_index_path`, and
`embedding_path` entries are portable placeholders; update them to the local
data layout before training or evaluation.

| Dataset | Baseline | FReP-Flow |
| --- | --- | --- |
| BBBC021 | `bbbc021_paper_baseline_200epoch.yaml` | `bbbc021_paper_final_200epoch.yaml` |
| RxRx1 | `rxrx1_paper_baseline_100epoch.yaml` | `rxrx1_paper_final_100epoch.yaml` |
| JUMP/CPG0000 | `cpg0000_paper_baseline_100epoch.yaml` | `cpg0000_paper_final_100epoch.yaml` |

The final configurations start a fresh run (`resume: ''`). The reported BBBC021
and CPG0000 runs used intermediate resumes during the original training, but a
resume path is machine-specific and does not change the final objective.
