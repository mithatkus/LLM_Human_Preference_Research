# LLM Human Preference Research

This project is an econometric analysis of human judge behavior in LLM evaluation benchmarks. Using the LMSYS Chatbot Arena and Alpaca Human Preference datasets, we estimate judge-level fixed effects, feature-based preference weights derived from 23 response quality features (arxiv:2310.13548), and a Fox-Kim-Ryan-Bajari (FKRB) random coefficients logit model to capture heterogeneity in judge preferences across evaluators.

## Pipeline Overview

1. **Exploratory Analysis** (`01_exploratory_analysis.ipynb`) — Loads the Chatbot Arena dataset, builds judge-model preference matrices, and runs topic modeling to characterize the evaluation landscape.

2. **MLE with Judge Fixed Effects** (`02_mle_with_judge_fixed_effects.ipynb`) — Estimates judge-level utility parameters via MLE, modeling the top 50 judges individually and pooling the rest into a single group.

3. **MLE without Judge Fixed Effects** (`03_mle_without_judge_fixed_effects.ipynb`) — Estimates preference weights for 23 response quality features (from arxiv:2310.13548) across the full 33K-row dataset, without judge-level fixed effects.

4. **FKRB Validation** (`04_fkrb_validation.ipynb`) — Validates the Python FKRB implementation by running it alongside the Julia reference and confirming the two produce matching weights within a 1e-6 tolerance.

5. **FKRB on Chatbot Arena** (`05_fkrb_chatbot_arena.ipynb`) — Applies the FKRB random coefficients logit estimator to the Chatbot Arena dataset using a PyTorch location-scale model with entropy regularization and cross-validated hyperparameters.

6. **FKRB on Alpaca** (`06_fkrb_alpaca.ipynb`) — Applies the same FKRB estimator to the Alpaca Human Preference dataset to estimate response quality preferences across judge types.

## Datasets

- **LMSYS Chatbot Arena**: https://huggingface.co/datasets/lmsys/chatbot_arena_conversations
- **Alpaca Human Preference**: https://huggingface.co/datasets/tatsu-lab/alpaca_farm

## Key References

- Response quality features paper: https://arxiv.org/pdf/2310.13548
- FKRB random coefficients estimator: https://www.nber.org/system/files/working_papers/w15210/w15210.pdf
- FKRB Julia reference implementation: https://gist.github.com/jamesbrandecon/b72b29f184daa1ec2493588607180160

## Setup

### Python dependencies

```bash
pip install -r requirements.txt
```

> **Note on `datasets` version:** `06_fkrb_alpaca.ipynb` requires `datasets<2.14` due to a breaking API change in later versions. If you are only running the Chatbot Arena notebooks you can install the latest `datasets` version.

### Julia dependency

`scripts/FKRB.jl` requires Julia (tested with Julia 1.x). To install required Julia packages, run from the repository root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The script is invoked automatically by `scripts/compare_julia_python.py` via `subprocess`, so Julia must be available on your `PATH` before running that script.
