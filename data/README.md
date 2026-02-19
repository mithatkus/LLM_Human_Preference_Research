# Data

This project uses two human preference datasets. Neither dataset is included in
this repository due to size. Below are instructions for obtaining each one.

## LMSYS Chatbot Arena

Loaded programmatically in the notebooks using the HuggingFace datasets library:

```python
from datasets import load_dataset
ds = load_dataset("lmsys/chatbot_arena_conversations")
```

HuggingFace page: https://huggingface.co/datasets/lmsys/chatbot_arena_conversations

## Alpaca Human Preference

Loaded programmatically in the notebooks using:

```python
import pandas as pd
url = (
    "https://huggingface.co/datasets/tatsu-lab/alpaca_farm/"
    "resolve/main/alpaca_human_preference.json"
)
df = pd.read_json(url)
```

HuggingFace page: https://huggingface.co/datasets/tatsu-lab/alpaca_farm

## Feature Annotation

Before running the MLE or FKRB notebooks, each dataset must have its 23 response
quality features labeled using the OpenAI API. This is done by running:

```bash
python scripts/annotating_chatbotarena.py   # produces data/outputs/feature_labels.csv
python scripts/annotating_alpaca.py          # produces data/outputs/alpaca_feature_labels.csv
```

These scripts require a valid OPENAI_API_KEY set in a .env file. See .env.example.
The 23 features are drawn from: https://arxiv.org/pdf/2310.13548

## outputs/

The data/outputs/ folder contains all CSV results produced by the notebooks and
annotation scripts. These are checked into the repo for reproducibility.
