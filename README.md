# FReP-Flow

Official PyTorch implementation of **FReP-Flow** (**F**requency-**R**esidual
**P**henotype **Flow**) for conditional generation of microscopy images under
chemical and genetic perturbations.

FReP-Flow extends the CellFlux conditional flow-matching backbone with three
task-specific components. It preserves the control-to-treated, distributional
formulation of CellFlux while strengthening the learning objective,
representation constraint, and sampling trajectory for cellular morphology
generation.

> **Release status.** This source release contains the final method code,
> paper configurations and matched evaluation records. Raw
> datasets and checkpoint files are intentionally excluded. See
> [`checkpoints/README.md`](checkpoints/README.md) for the assets required for
> a checkpoint-complete release.

## Method

**1. Frequency-Residual Flow Learning (FRL).** The target velocity is separated
into a locally averaged component and a residual component using a reflect-padded
9 x 9 averaging operator. The final objective adds this residual-aware term to
the original flow-matching loss with weight `0.5`; its low- and high-frequency
weights are `0.25` and `1.0`, respectively.

**2. Multi-Timestep Representation Alignment (MTA-REPA).** A bottleneck
projector predicts a non-learned summary of the real treated image: adaptive
8 x 8 pooled features together with per-channel means and standard deviations.
Cosine alignment is applied at the sampled time and at `t = 0.5`, with total
weight `0.002`. The target is a differentiable image-derived descriptor, not a
pretrained biological encoder.

**3. Frequency-Aware Sampling Guidance.** During EMA sampling, the guided
velocity is modified after classifier-free guidance and before the Heun update.
For `t >= 0.5`, a 9 x 9 local residual is added with scale `0.1`. Paper runs
use the EDM time schedule with 50 function evaluations.

## Results

All main comparisons use matched local protocols. Lower values are better; KID
is reported as KID x 100.

| Dataset | Conditions | Method | FIDo | FIDc | KIDo x 100 | KIDc x 100 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| BBBC021 | 26 / 7,119 images | CellFlux official checkpoint, local evaluation | 26.2633 | 70.2488 | 2.6472 | 3.7141 |
| BBBC021 | 26 / 7,119 images | FReP-Flow | **14.0645** | **54.3148** | **0.9866** | **1.6245** |
| RxRx1 | fixed 100 | CellFlux reproduction | 102.8688 | 192.9540 | 11.7950 | 12.6031 |
| RxRx1 | fixed 100 | FReP-Flow | **82.2764** | **179.1929** | **9.0888** | **9.8660** |
| JUMP/CPG0000 | fixed 100 | CellFlux official checkpoint, local evaluation | 9.0252 | 84.8067 | 0.6581 | 1.3500 |
| JUMP/CPG0000 | fixed 100 | FReP-Flow | **7.6104** | **81.2061** | **0.4643** | **0.8979** |

The corresponding JSON records, fixed condition lists, and paired bootstrap
outputs are in [`results/paper_20260810/`](results/paper_20260810/). The
short, single-seed module ablations are documented there separately and should
not be interpreted as multi-seed significance tests.

## Installation

The released environment targets Python 3.10, PyTorch 2.5.1, and CUDA 12.4.

```bash
conda env create -f environment.yml
conda activate fref-flow
```

## Data Setup

Obtain BBBC021, RxRx1, and JUMP/CPG0000 from their respective sources. Then
edit `image_path`, `data_index_path`, and `embedding_path` in the relevant
YAML file. The included paths are portable placeholders, not valid data paths.
See [`docs/DATA_PREPARATION.md`](docs/DATA_PREPARATION.md) and
[`configs/README.md`](configs/README.md).

## Training

The configuration argument is the filename without the `.yaml` suffix.

```bash
# Train FReP-Flow on BBBC021
python train.py --config bbbc021_paper_final_200epoch

# Train the matched CellFlux baseline on BBBC021
python train.py --config bbbc021_paper_baseline_200epoch
```

Paper-scale configurations are available for BBBC021, RxRx1, and
JUMP/CPG0000. Their dataset paths and output locations should be adapted for
the local compute environment before launching a run.

## Evaluation

First sample images using a checkpoint. Generated images must follow the
class-directory and filename convention expected by `eval_fid.py`. Then run the
same fixed-condition protocol for both methods.

```bash
bash scripts/evaluate_fixed_protocol.sh \
  fref-flow \
  bbbc021_paper_final_200epoch \
  /path/to/generated_images \
  results/paper_20260810/main/bbbc021_common_26_classes.txt \
  bbbc021_frep_flow_fixed26
```

For statistical summaries based on paired condition scores:

```bash
python scripts/paired_class_bootstrap.py --help
```

## Repository Layout

```text
configs/                  Paper baseline and FReP-Flow configurations
models/                   Conditional U-Net and EMA implementation
training/                 Flow objective, representation alignment, sampling
scripts/                  Fixed-protocol evaluation and bootstrap utilities
results/paper_20260810/   Released metric records and condition lists
checkpoints/              Checkpoint release manifest (weights excluded)
```

## Citation

```bibtex
@software{fref_flow_2026,
  title  = {FReP-Flow: Frequency-Residual Phenotype Flow},
  author = {Lv, Zongnan and Yang, Renyu and Shao, Chunxue and Yu, Qi and Wei, Meiqi and Yang, Guang and Wang, Ziheng},
  year   = {2026}
}
```

FReP-Flow is built on [CellFlux](https://github.com/yuhui-zh15/CellFlux).
Please also cite its ICML 2025 paper when using this repository:

```bibtex
@inproceedings{zhang2025cellflux,
  title     = {CellFlux: Simulating Cellular Morphology Changes via Flow Matching},
  author    = {Zhang, Yuhui and Su, Yuchang and Wang, Chenyu and Li, Tianhong and Wefers, Zoe and Nirschl, Jeffrey and Burgess, James and Ding, Daisy and Lozano, Alejandro and Lundberg, Emma and Yeung-Levy, Serena},
  booktitle = {International Conference on Machine Learning},
  year      = {2025}
}
```

## License and Acknowledgements

This repository retains the MIT license supplied with the official CellFlux
implementation. See [`NOTICE`](NOTICE) for the upstream attribution and source
notices retained in the code.
