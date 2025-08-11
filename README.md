# SimpleAR: Pushing the Frontier of Autoregressive Visual Generation

[![SimpleAR](https://img.shields.io/badge/Arxiv-SimpleAR-d32f2f.svg?logo=arXiv)](https://arxiv.org/abs/2504.11455)&#160;
<a href='https://huggingface.co/papers/2504.11455'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face%20-paper-yellow'></a>
<a href='https://huggingface.co/collections/Daniel0724/simplear-6805053f5b4b9961ac025136'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face%20-checkpoints-blue'></a>

<a style="display: block; text-align: center; margin-top: 20px;"><img src="assets/teaser.png" width="90%"></a>

---

## Introduction

**SimpleAR** is a vanilla autoregressive visual generation model that achieves state-of-the-art text-to-image performance with only 0.5B parameters.  
It supports **Speculative Jacobi Decoding (SJD)** acceleration, enabling practical 1024×1024 image generation within seconds.

Key features:
- 🏆 High fidelity 1024×1024 image generation with small-scale AR models.
- 🚀 Support for supervised fine-tuning (SFT) and reinforcement learning (GRPO).
- ⚡ Fast inference with vLLM or speculative decoding.

---

## Installation

For basic usage (pretraining, SFT, inference without vLLM):

```bash
python3 -m venv env
source env/bin/activate
pip install -e ".[train]"
```

For advanced usage (GRPO training or vLLM inference), see:
- [TRAIN.md](./docs/TRAIN.md)
- [EVAL.md](./docs/EVAL.md)

---

## Quick Start

Generate an image with **SJD sampling**:

```bash
python3 generate.py --prompts "a cat" --sjd_sampling
```

---

## Main Files

- **`/simplear/model/language_model/sjd2_scheduler.py`**  
  Core implementation of the Speculative Jacobi Decoding v2 scheduler for accelerated autoregressive visual generation.

---

## Citation

If you find this repository helpful, please consider citing:

```bib
@article{wang2025simplear,
  title={SimpleAR: Pushing the Frontier of Autoregressive Visual Generation through Pretraining, SFT, and RL},
  author={Wang, Junke and Tian, Zhi and Wang, Xun and Zhang, Xinyu and Huang, Weilin and Wu, Zuxuan and Jiang, Yu-Gang},
  journal={arXiv preprint arXiv:2504.11455},
  year={2025}
}
```

---

## Acknowledgement

We thank [Peize Sun](https://peizesun.github.io/), [Rui Tian](https://scholar.google.com/citations?user=zTI-OFoAAAAJ&hl=en), [Feng Li](https://fengli-ust.github.io/), and [Teng Yao](https://tyshiwo1.github.io/) for their valuable discussions.
