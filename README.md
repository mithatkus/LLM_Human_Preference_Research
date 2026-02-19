# LLM Human Preference Research

This project is an econometric analysis of human judge behavior in LLM evaluation benchmarks. Using the LMSYS Chatbot Arena and Alpaca Human Preference datasets, we estimate judge-level fixed effects, feature-based preference weights derived from 23 response quality features (arxiv:2310.13548), and a Fox-Kim-Ryan-Bajari (FKRB) random coefficients logit model to capture heterogeneity in judge preferences across evaluators.

## Repository Structure

```
LLM_Human_Preference_Research/
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb            # Exploratory analysis: preference matrices, topic modeling
│   ├── 02_mle_with_judge_fixed_effects.ipynb    # MLE estimation with judge fixed effects
│   ├── 03_mle_without_judge_fixed_effects.ipynb # MLE estimation using 23 response quality features
│   ├── 04_fkrb_validation.ipynb                 # Validates Python FKRB against Julia reference implementation
│   ├── 05_fkrb_chatbot_arena.ipynb              # FKRB random coefficients on Chatbot Arena
│   └── 06_fkrb_alpaca.ipynb                     # FKRB random coefficients on Alpaca dataset
├── scripts/
│   ├── FKRB.jl                                  # Julia reference implementation of the FKRB estimator
│   ├── FKRB_feature_estimation.py               # Python FKRB estimation on 33K×23 feature dataset
│   └── compare_julia_python.py                  # Runs both implementations and compares outputs
├── data/
│   └── outputs/
│       ├── feature_labels.csv                   # 23 response quality feature labels (Chatbot Arena)
│       ├── alpaca_feature_labels.csv            # Feature labels for the Alpaca dataset
│       ├── feature_weights.csv                  # MLE feature weight estimates (with intercepts)
│       ├── feature_weights_global_only.csv      # MLE feature weights (global terms only)
│       ├── feature_weights_global_only_final.csv# Final MLE feature weights after refinement
│       ├── judge_utilities.csv                  # Estimated utility parameters per judge
│       ├── judge_fe_results_final.csv           # Full MLE results with judge fixed effects
│       ├── chatbotarena_estimation_results.csv  # FKRB estimation results for Chatbot Arena
│       ├── chatbotarena_share_df.csv            # Predicted shares from FKRB (Chatbot Arena)
│       ├── alpaca_estimation_results.csv        # FKRB estimation results for Alpaca
│       └── alpaca_share_df.csv                  # Predicted shares from FKRB (Alpaca)
├── requirements.txt                             # Python dependencies
└── README.md
```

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
