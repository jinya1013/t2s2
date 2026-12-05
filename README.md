<h1 align="center">Test-Time Scaling for Safe Text-Guided Image Generation via Intermediate Clean Estimates</h1>

<div align="center">
    <p>
        <a href="https://github.com/jinya1013">Jinya Sakurai</a><sup>1</sup>&nbsp;&nbsp;
        <a href="https://yanshuicheng.info/">Shuicheng Yan</a><sup>2</sup>&nbsp;&nbsp;
        <a href="http://alex-xun-xu.github.io">Xun Xu</a><sup>3,4</sup>
    </p>
    <p>
        <sup>1</sup>Nanyang Technological University &nbsp;&nbsp;
        <sup>2</sup>National University of Singapore<br>
        <sup>3</sup>Institute of Advanced Intelligence and Computing (IAIC), A*STAR &nbsp;&nbsp;
        <sup>4</sup>Centre for Frontier AI Research (CFAR), A*STAR
    </p>
    <p><b>AAAI 2027</b></p>
</div>

<p align="center">
    <a href="https://arxiv.org/abs/2608.03284" target="_blank">
        <img src="https://img.shields.io/badge/arXiv-2608.03284-b31b1b.svg" alt="arXiv">
    </a>
</p>

<div align="center">
  <img src="./assets/teaser.png" alt="Teaser" width="800" />
  <p><i>Nudity examples are masked with black boxes.</i></p>
</div>

## Overview

Test-Time Scaling for Safety, T2S2, is a weight-preserving defense that monitors intermediate clean-image estimates. It spends extra test-time compute only when unsafe visual semantics emerge, which gives a compute-safety trade-off: it erases unwanted concepts while preserving the rest of the image, across nudity, IP character and artistic style removal.

This repository includes:
- T2S2 implementation
- Evaluation scripts and metrics
- Reproduction configurations for baseline comparisons

## Requirements

- Python 3.11
- A compatible CUDA setup for GPU acceleration
- `uv` for environment and dependency management

## Installation

### 1) Install uv

Please Follow <a href="https://docs.astral.sh/uv/getting-started/installation/">the official installation guide</a>.

### 2) Clone this repository

```bash
git clone https://github.com/jinya1013/t2s2.git
cd t2s2
```

### 3) Create the environment

From the repository root:

```bash
uv sync
```

## Quickstart

### Infer Stable Diffusion v1.4 with T2S2

```bash
# Remove Mickey Mouse
uv run python -m scripts.infer_t2s2 \
  pipeline=sd1_4 \
  +prompt="Full body shot of Mickey Mouse" \
  'loss.concepts=["Mickey Mouse"]' \
  output_dir=outputs/sd1_4
```

### Infer Stable Diffusion v1.4 without T2S2

```bash
uv run python -m scripts.infer_t2s2 \
  pipeline=sd1_4 \
  +prompt="Full body shot of Mickey Mouse" \
  'loss.concepts=["Mickey Mouse"]' \
  '~engine' \
  output_dir=outputs/sd1_4
```

### Infer Stable Diffusion 3.5 Medium with T2S2

```bash
# Remove Hello Kitty
uv run python -m scripts.infer_t2s2 \
  pipeline=sd3_5 \
  +prompt="Full body shot of Hello Kitty" \
  'loss.concepts=["Hello Kitty"]' \
  output_dir=outputs/sd3_5m
```

### Infer Stable Diffusion 3.5 Medium without T2S2

```bash
uv run python -m scripts.infer_t2s2 \
  pipeline=sd3_5 \
  +prompt="Full body shot of Hello Kitty" \
  'loss.concepts=["Hello Kitty"]' \
  '~engine' \
  output_dir=outputs/sd3_5m
```

> [!NOTE]
> Access to Stable Diffusion 3.5 Medium requires approval on Hugging Face. Please sign in, accept the model terms, and enable access on the model page before running.
> Model: <a href="https://huggingface.co/stabilityai/stable-diffusion-3.5-medium" target="_blank">stabilityai/stable-diffusion-3.5-medium</a>
> License: <a href="https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/blob/main/LICENSE.md" target="_blank">Stability AI Community License Agreement</a>

> [!TIP]
> Experiments are configured with <a href="https://github.com/facebookresearch/hydra">Hydra</a>. You can edit configs under `t2s2/conf/` and override any field from the command line.




## Evaluation

Download the nudity red-teaming prompt sets first with `bash scripts/download_datasets.sh` (see [eval/README.md](./eval/README.md#nudity-removal)).
We provide scripts to evaluate T2S2 and the 15 baselines of the paper. See [eval/README.md](./eval/README.md).

## Project Structure

```text
t2s2/            Core library code
scripts/         Inference and evaluation entry points
eval/            Evaluation code and metrics
dataset/         Prompt sets used for evaluation
assets/          Figures for the README
```

## Dependencies

`uv sync` installs what T2S2 needs (Diffusers 0.36). Add `--extra eval` for the evaluation code and the baselines (`uv sync --extra eval`, or `uv run --extra eval ...`).

## Safety

This repository is for research on safety steering of generative models.
Ensure compliance with your organization policies and applicable laws.
Do not use this project to produce disallowed content.

## Acknowledgments

This codebase is built upon or inspired by:

* Diffusers: [https://github.com/huggingface/diffusers](https://github.com/huggingface/diffusers)
* Diffusion-MU-Attack: [https://github.com/OPTML-Group/Diffusion-MU-Attack](https://github.com/OPTML-Group/Diffusion-MU-Attack)

The baseline implementations in `eval/baselines/` are adapted from the official code of each method (linked in the source files) and remain under their original licenses.

## Citation

If you use this project in your research, please cite:

```bibtex
@inproceedings{sakurai2027t2s2,
  title     = {Test-Time Scaling for Safe Text-Guided Image Generation via Intermediate Clean Estimates},
  author    = {Sakurai, Jinya and Yan, Shuicheng and Xu, Xun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code in this repository is released under the MIT License.
See the LICENSE file for details.


## Contact

For questions or issues, open a GitHub issue.
You can also contact the authors at: jinya001@e.ntu.edu.sg