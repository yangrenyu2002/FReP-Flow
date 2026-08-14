# Data Preparation

The BBBC021, RxRx1, and JUMP/CPG0000 images, metadata, and perturbation
embeddings are not redistributed here. Obtain them from their original sources
and follow the upstream CellFlux preprocessing layout.

For each selected configuration, set these three entries to accessible local
files:

```yaml
image_path: /path/to/images
data_index_path: /path/to/metadata.csv
embedding_path: /path/to/perturbation_embeddings.csv
```

The metadata schema and data-loading logic are defined in
`training/dataloader.py`. Keep the train/test split and condition naming
consistent with the fixed class lists in `results/paper_20260810/main/` when
reproducing the paper metrics.

The official CellFlux repository documents the upstream data acquisition and
preprocessing procedure: https://github.com/yuhui-zh15/CellFlux
