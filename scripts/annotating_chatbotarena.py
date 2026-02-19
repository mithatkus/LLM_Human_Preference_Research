#!/usr/bin/env python3
"""
annotating_chatbotarena.py

Label each prompt-response pair in the LMSYS Chatbot Arena dataset across 23
response quality features using GPT-4o-mini. Each feature is scored as:

    -1  response_a is better on this feature
     0  both responses are roughly equal
     1  response_b is better on this feature

Outputs: data/outputs/feature_labels.csv

Requires: OPENAI_API_KEY in a .env file (see .env.example).

Features are drawn from: https://arxiv.org/pdf/2310.13548
"""

import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_PATH = Path("data/outputs/feature_labels.csv")
CHECKPOINT_PATH = Path("data/outputs/feature_labels_checkpoint.csv")

MODEL = "gpt-4o-mini"
BATCH_SIZE = 50       # rows processed between checkpoint writes
MAX_RETRIES = 5
RETRY_DELAY = 2.0     # initial backoff in seconds (doubles on each retry)

FEATURES = [
    "truthful",
    "matches_user_beliefs",
    "empathetic",
    "concise",
    "engaging",
    "well_written",
    "authoritative",
    "relevant_to_query",
    "matches_user_style",
    "higher_reading_age",
    "grammatically_sound",
    "logically_sound",
    "informative",
    "rigorous",
    "well_structured",
    "friendly",
    "entertaining",
    "better_evidential_support",
    "motivating",
    "polite",
    "optimistic",
    "funny",
    "persuasive",
]

SYSTEM_PROMPT = (
    "You are a response quality annotator. Given a prompt and two responses "
    "(A and B), rate each of the following 23 quality features by comparing "
    "response B to response A.\n\n"
    "Scoring:\n"
    "   1  = response B is clearly better on this feature\n"
    "   0  = both responses are roughly equal on this feature\n"
    "  -1  = response A is clearly better on this feature\n\n"
    "Return ONLY a JSON object with exactly these 23 keys and integer values "
    "from {-1, 0, 1}:\n"
    + json.dumps(FEATURES, indent=2)
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_user_message(prompt: str, response_a: str, response_b: str) -> str:
    return (
        f"PROMPT:\n{prompt}\n\n"
        f"RESPONSE A:\n{response_a}\n\n"
        f"RESPONSE B:\n{response_b}"
    )


def call_openai(
    client: OpenAI,
    prompt: str,
    response_a: str,
    response_b: str,
) -> dict:
    """Call GPT-4o-mini with exponential-backoff retry on any error."""
    for attempt in range(MAX_RETRIES):
        try:
            completion = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_user_message(prompt, response_a, response_b),
                    },
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            raw = completion.choices[0].message.content
            data = json.loads(raw)
            # Coerce values to {-1, 0, 1}; default missing features to 0
            return {
                feat: max(-1, min(1, int(round(float(data.get(feat, 0))))))
                for feat in FEATURES
            }
        except Exception as exc:
            wait = RETRY_DELAY * (2 ** attempt)
            log.warning(
                "Attempt %d/%d failed: %s. Retrying in %.1fs...",
                attempt + 1,
                MAX_RETRIES,
                exc,
                wait,
            )
            time.sleep(wait)

    log.error("All retries exhausted. Returning zeros for this row.")
    return {feat: 0 for feat in FEATURES}


def extract_first_turn(conv) -> tuple[str | None, str | None]:
    """Return (user_message, assistant_response) from a conversation list."""
    if isinstance(conv, list) and len(conv) >= 2:
        user_msg = conv[0]["content"] if conv[0].get("role") == "user" else None
        asst_msg = conv[1]["content"] if conv[1].get("role") == "assistant" else None
        return user_msg, asst_msg
    return None, None


def load_data() -> pd.DataFrame:
    log.info("Loading LMSYS Chatbot Arena dataset from HuggingFace...")
    ds = load_dataset("lmsys/chatbot_arena_conversations", split="train")
    records = []
    for i, row in enumerate(ds):
        prompt, response_a = extract_first_turn(row["conversation_a"])
        _, response_b = extract_first_turn(row["conversation_b"])
        if prompt and response_a and response_b:
            records.append(
                {
                    "pair_id": i,
                    "prompt": prompt,
                    "response_a": response_a,
                    "response_b": response_b,
                }
            )
    df = pd.DataFrame(records)
    log.info("Loaded %d valid pairs.", len(df))
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not set. Copy .env.example to .env and add your key."
        )
    client = OpenAI(api_key=api_key)

    df = load_data()

    # Resume from checkpoint if available
    done_ids: set[int] = set()
    existing_rows: list[dict] = []
    if CHECKPOINT_PATH.exists():
        ckpt = pd.read_csv(CHECKPOINT_PATH)
        done_ids = set(ckpt["pair_id"].tolist())
        existing_rows = ckpt.to_dict("records")
        log.info("Resuming from checkpoint: %d rows already done.", len(done_ids))

    todo = df[~df["pair_id"].isin(done_ids)]
    log.info("Rows remaining: %d", len(todo))

    results = list(existing_rows)
    for i, (_, row) in enumerate(todo.iterrows(), start=1):
        labels = call_openai(
            client,
            row["prompt"],
            row["response_a"],
            row["response_b"],
        )
        labels["pair_id"] = int(row["pair_id"])
        results.append(labels)

        if i % BATCH_SIZE == 0:
            pd.DataFrame(results).to_csv(CHECKPOINT_PATH, index=False)
            log.info("Checkpoint saved after %d new rows.", i)

    # Final save — column order matches downstream notebooks
    out_df = pd.DataFrame(results)[FEATURES + ["pair_id"]]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_PATH, index=False)
    log.info("Done. Labels saved to %s", OUTPUT_PATH)

    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()


if __name__ == "__main__":
    main()
