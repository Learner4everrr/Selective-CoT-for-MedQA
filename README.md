# To Reason or Not to: Selective Chain-of-Thought in Medical Question Answering

Code for the paper **"To Reason or Not to: Selective Chain-of-Thought in Medical Question Answering"**.

An arXiv version is available at: `https://arxiv.org/abs/2602.20130`.

Accepted to **AMIA Symposium 2026**.

## Overview

Selective Chain-of-Thought (Selective CoT) is an inference-time prompting strategy for medical question answering. Instead of always generating a rationale, the model first decides whether detailed reasoning is needed. If reasoning is useful, it produces a rationale and final answer; otherwise, it answers directly.

This repository contains the core experiment code for running baseline prompting, standard CoT, fixed-length CoT, detailed CoT, and Selective CoT on medical QA benchmarks.

## Repository Structure

```text
.
├── main.py                    # Main experiment entry point
├── dataset_manager/           # Dataset loading and evaluation
├── model_manager/             # Hugging Face model wrappers
├── prompt_manager/            # Prompting methods and output parsing
├── job.sh                     # Example SLURM job
├── submit_all.sh              # Helper for submitting generated SLURM jobs
├── script_generation_main.py  # Helper for generating SLURM scripts
└── requirements.txt
```

The following are intentionally not included in git: `data/`, `logs/`, `results/`, model checkpoints, SLURM outputs, generated SLURM script folders, and plotting outputs.

## Environment

The experiments were run in a conda environment named `medqa`.

```bash
conda create -n medqa python=3.11 -y
conda activate medqa
pip install -r requirements.txt
```

Some Hugging Face models used in the paper are gated. If needed, authenticate before running:

```bash
huggingface-cli login
```

## Data

Datasets are not included. Place processed files under `data/` using the paths expected by `dataset_manager/QA.py`:

```text
data/[QA]MedQA/datasets/full_set/train.tsv
data/[QA]MedQA/datasets/full_set/dev.tsv
data/[QA]MedQA/datasets/full_set/test.tsv

data/[QA]PubMedQA/datasets/full_set/train.tsv
data/[QA]PubMedQA/datasets/full_set/dev.tsv
data/[QA]PubMedQA/datasets/full_set/test.tsv

data/[QA]HeadQA/train.json
data/[QA]HeadQA/dev.json
data/[QA]HeadQA/test.json

data/[QA]MedMCQA/train.json
data/[QA]MedMCQA/dev.json
data/[QA]MedMCQA/test.json
```

Expected dataset names are `medqa`, `pubmedqa`, `headqa`, and `medmcqa`.

## Run Experiments

Run Selective CoT on a small slice:

```bash
python main.py \
  --dataset medqa \
  --model Qwen2.5-7B \
  --prompt_method selective_cot \
  --gen \
  --start_idx 0 \
  --end_idx 10 \
  --max_new_tokens 1024
```

Run standard CoT:

```bash
python main.py \
  --dataset medqa \
  --model Qwen2.5-7B \
  --prompt_method cot \
  --gen \
  --start_idx 0 \
  --max_new_tokens 1024
```

Available prompt methods:

```text
baseline
cot
detailed_cot
w100_cot
w200_cot
w300_cot
w400_cot
w500_cot
w600_cot
selective_cot
```

Generated raw outputs are written to `logs/`, and aggregate metrics are written to `results/`. Both directories are ignored by git.

## SLURM

`job.sh` is a minimal example for cluster execution. To generate batches of SLURM scripts:

```bash
python script_generation_main.py
```

Optionally set an email address for generated SLURM notifications:

```bash
export SLURM_MAIL_USER="your.email@example.com"
python script_generation_main.py
```

Generated `slurm_scripts_*` directories are ignored by git.

## Citation

```bibtex
@article{zhan2026reason,
  title={To Reason or Not to: Selective Chain-of-Thought in Medical Question Answering},
  author={Zhan, Zaifu and Zeng, Min and Zhou, Shuang and Song, Yiran and Chen, Xiaoyi and Hou, Yu and Wu, Yifan and Ruan, Yang and Zhang, Rui},
  journal={arXiv preprint arXiv:2602.20130},
  year={2026}
}
```
