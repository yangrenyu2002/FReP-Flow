# Checkpoints

Model checkpoints are not stored in this source repository. They must be
published as GitHub Release assets, not committed to Git history.

For a paper-complete release, attach the exact EMA checkpoints used for:

- `bbbc021_paper_final_epoch174`
- `rxrx1_paper_final_epoch99`
- `cpg0000_paper_final_epoch99`
- the matched CellFlux reference checkpoints used for evaluation, where their
  redistribution is permitted by the upstream license and checkpoint terms.

Each asset should be accompanied by a SHA256 checksum, its dataset, epoch,
configuration filename, and the command used for sampling. Do not upload raw
microscopy images or dataset metadata that cannot be redistributed.
