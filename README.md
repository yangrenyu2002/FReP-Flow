# FReP-Flow

Official PyTorch implementation of **FReP-Flow** (**F**requency-**R**esidual
**P**henotype **Flow**) for conditional generation of microscopy images under
chemical and genetic perturbations.

## Paper

**Frequency-residual conditional flow matching for cellular perturbation image generation**

Renyu Yang*, Qi Yu*, Chunxue Shao, Zongnan Lyu, Cuijin Bai†, Ziheng Wang†

Division of Computational Biology, Chinese Center of Exercise Epidemiology,
Northeast Normal University, Changchun, China.

\* These authors contributed equally to this work.

† Corresponding authors: Cuijin Bai (baicj100@nenu.edu.cn) and
Ziheng Wang (wangzh654@nenu.edu.cn).

## Overview

Predicting cellular morphological responses to chemical and genetic
perturbations is an important task in image-based phenotypic profiling
and high-content microscopy.

FReP-Flow formulates cellular perturbation image generation as a
conditional distributional transport problem. It builds on the CellFlux
conditional flow-matching backbone and incorporates spatially structured
velocity supervision, treated-image representation alignment, and
late-stage residual guidance into a unified transport process.

The framework captures broad morphological changes and localized
structural variation while incorporating the experimental context
provided by untreated control images.

> **Release status.** This repository provides the source code,
> experimental configurations, and matched evaluation records used
> in the study. Raw microscopy datasets are available from their
> original providers. Trained model checkpoints are not included
> in this release. See
> [`checkpoints/README.md`](checkpoints/README.md)
> for additional information.

## Method

FReP-Flow coordinates three complementary stages of conditional
transport: velocity supervision, intermediate representation learning,
and numerical trajectory refinement.

### 1. Frequency-Residual Flow Learning (FRL)

FRL introduces a local-average/residual decomposition into the
conditional flow-matching objective. Predicted and target velocities
are separated into locally averaged and residual components using
a reflection-padded 9 x 9 averaging operator.

The frequency-residual loss is incorporated into the original
flow-matching objective with weight `0.5`. The locally averaged
and residual components receive weights of `0.25` and `1.0`,
respectively.

This formulation explicitly emphasizes locally varying velocity
errors while maintaining supervision of broad morphological
structure.

### 2. Multi-Timestep-Averaged Representation Alignment (MTA-REPA)

MTA-REPA regularizes intermediate bottleneck representations
using a non-learned descriptor computed directly from real
treated images.

The descriptor combines adaptive 8 x 8 average-pooled spatial
features with per-channel means and standard deviations.

Bottleneck projections are obtained at the randomly sampled
flow time and at the fixed intermediate time `t = 0.5`.
Their arithmetic mean is aligned with the treated-image
descriptor using cosine distance, with a loss weight of `0.002`.

This mechanism incorporates treated-image information into
intermediate representation learning across two flow times.

### 3. Frequency-Aware Sampling Guidance

Frequency-Aware Sampling Guidance refines the numerical transport
trajectory during inference.

The guided velocity is modified after classifier-free guidance
and before the Heun update. For `t >= 0.5`, a scaled local residual
computed using the same 9 x 9 averaging operator is added to the
velocity field with scale `0.1`.

The early portion of the transport trajectory remains unchanged,
while the later portion receives residual reinforcement.

Paper experiments use the Heun second-order solver with an EDM
time schedule parameterized by `nfe = 50`.

## Results

FReP-Flow is evaluated on three high-content fluorescence microscopy
datasets covering chemical, genetic, and combined perturbation
settings.

All main comparisons use matched local evaluation protocols.
Lower values indicate better image-distribution agreement.
KID values are reported as KID x 100.

| Dataset | Conditions | Method | FIDo | FIDc | KIDo x 100 | KIDc x 100 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| BBBC021 | 26 / 7,119 images | CellFlux official checkpoint, local evaluation | 26.2633 | 70.2488 | 2.6472 | 3.7141 |
| BBBC021 | 26 / 7,119 images | FReP-Flow | **14.0645** | **54.3148** | **0.9866** | **1.6245** |
| RxRx1 | fixed 100 | CellFlux reproduction | 102.8688 | 192.9540 | 11.7950 | 12.6031 |
| RxRx1 | fixed 100 | FReP-Flow | **82.2764** | **179.1929** | **9.0888** | **9.8660** |
| JUMP/CPG0000 | fixed 100 | CellFlux official checkpoint, local evaluation | 9.0252 | 84.8067 | 0.6581 | 1.3500 |
| JUMP/CPG0000 | fixed 100 | FReP-Flow | **7.6104** | **81.2061** | **0.4643** | **0.8979** |

FReP-Flow achieves lower overall and condition-wise FID and KID
point estimates than the matched CellFlux comparator across all
three datasets.

On BBBC021, overall FID and condition-wise KID decrease by
46.45% and 56.26%, respectively. Complementary handcrafted
morphology-feature analyses further support improved
distributional agreement across most evaluated perturbations.

The corresponding JSON records, fixed condition lists, and
paired bootstrap outputs are available in
[`results/paper_20260810/`](results/paper_20260810/).

The complete factorial module analysis uses a fixed
17-condition, single-seed, five-epoch protocol.
The corresponding results are documented separately
in the same directory.

## Installation

The released environment targets:

- Python 3.10
- PyTorch 2.5.1
- CUDA 12.4

Clone the repository and create the Conda environment:

```bash
git clone https://github.com/yangrenyu2002/FReP-Flow.git
cd FReP-Flow

conda env create -f environment.yml
conda activate fref-flow
```

## Data Setup

The microscopy datasets used in this study are publicly available
from their original providers:

| Dataset | Perturbation setting | Data source |
| --- | --- | --- |
| BBBC021 | Chemical perturbations | [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/BBBC021) |
| RxRx1 | Genetic perturbations | [Recursion](https://www.rxrx.ai/rxrx1) |
| JUMP/CPG0000 | Combined chemical and genetic perturbations | [Cell Painting Gallery](https://registry.opendata.aws/cellpainting-gallery/) |

After obtaining the datasets, edit the following entries in the
relevant YAML configuration file:

- `image_path`
- `data_index_path`
- `embedding_path`

The included configurations use portable path placeholders.
These paths should be adapted to the local computing environment.

For detailed instructions, see:

- [`docs/DATA_PREPARATION.md`](docs/DATA_PREPARATION.md)
- [`configs/README.md`](configs/README.md)

## Training

The configuration argument is the filename without the `.yaml`
suffix.

```bash
# Train FReP-Flow on BBBC021
python train.py --config bbbc021_paper_final_200epoch

# Train the matched CellFlux baseline on BBBC021
python train.py --config bbbc021_paper_baseline_200epoch
```

Paper-scale configurations are available for BBBC021, RxRx1,
and JUMP/CPG0000.

Dataset paths and output locations should be configured for
the local computing environment before launching training.

## Evaluation

First, generate microscopy images using a trained checkpoint.
Generated images must follow the class-directory and filename
convention expected by `eval_fid.py`.

The same fixed-condition evaluation protocol is then applied
to both FReP-Flow and the matched CellFlux comparator.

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

## Code and Data Availability

The source code, experimental configurations, and evaluation
records of FReP-Flow are publicly available in this repository.

The microscopy datasets used in this study are publicly
available from their original repositories:

- BBBC021: https://bbbc.broadinstitute.org/BBBC021
- RxRx1: https://www.rxrx.ai/rxrx1
- JUMP/CPG0000: https://registry.opendata.aws/cellpainting-gallery/

Trained model checkpoints are not included in the code repository.

## Citation

If you use FReP-Flow in your research, please cite this repository:

```bibtex
@software{fref_flow_2026,
  title  = {FReP-Flow: Frequency-Residual Phenotype Flow},
  author = {Yang, Renyu and Yu, Qi and Shao, Chunxue and Lyu, Zongnan and Bai, Cuijin and Wang, Ziheng},
  year   = {2026},
  url    = {https://github.com/yangrenyu2002/FReP-Flow}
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

This repository retains the MIT license supplied with the
official CellFlux implementation.

We acknowledge the original CellFlux authors for providing
the conditional flow-matching framework and implementation.

We also acknowledge the providers of BBBC021, RxRx1, and
JUMP Cell Painting datasets for making their microscopy
resources publicly available.

See [`NOTICE`](NOTICE) for the upstream attribution and
source notices retained in the code.

## Contact

For questions regarding FReP-Flow, please contact:

- Cuijin Bai: baicj100@nenu.edu.cn
- Ziheng Wang: wangzh654@nenu.edu.cn
