"""
Extract a Markdown table from a user message into JSON using Gemini 3.5 Flash.

Usage:
    python gemini_markdown_table_to_json.py
"""

import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError, ServerError
from pydantic import BaseModel

load_dotenv()

MODEL = "gemini-3.5-flash"
# Tried in order if MODEL is unavailable (e.g. 503 UNAVAILABLE).
FALLBACK_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSIONS = 768


class MarkdownTable(BaseModel):
    headers: list[str]
    rows: list[list[str]]


def extract_table_as_json(user_message: str) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to a .env file in the project root."
        )

    client = genai.Client(api_key=api_key)

    prompt = (
        "Extract the Markdown table from the following message. "
        "Return the column headers and each row's cell values, in order.\n\n"
        f"{user_message}"
    )
    config = {
        "response_mime_type": "application/json",
        "response_schema": MarkdownTable,
    }

    last_error: Exception | None = None
    for model_name in [MODEL, *FALLBACK_MODELS]:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            if model_name != MODEL:
                print(f"[info] Fell back to model '{model_name}' (primary '{MODEL}' unavailable).")
            break
        except ServerError as e:
            # 503 UNAVAILABLE / other server-side errors: try the next model.
            print(f"[warn] Model '{model_name}' failed ({e}). Trying next fallback...")
            last_error = e
            continue
        except ClientError as e:
            # 429 RESOURCE_EXHAUSTED (rate limit / quota) is worth falling back on,
            # since a different model likely has its own separate quota.
            # Other 4xx errors (e.g. 400 bad request) indicate a real problem with
            # the request itself, so re-raise instead of masking it via fallback.
            if getattr(e, "code", None) == 429:
                print(f"[warn] Model '{model_name}' rate-limited ({e}). Trying next fallback...")
                last_error = e
                continue
            raise
    else:
        raise RuntimeError(
            f"All models failed (primary + fallbacks: {[MODEL, *FALLBACK_MODELS]})."
        ) from last_error

    table: MarkdownTable = response.parsed
    return [dict(zip(table.headers, row)) for row in table.rows]


def embed_column(records: list[dict], column_name: str = "signal") -> list[dict]:
    """Add a Gemini embedding for `column_name` to each record (case-insensitive header match)."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to a .env file in the project root."
        )

    if not records:
        return records

    actual_key = next(
        (key for key in records[0] if key.lower() == column_name.lower()), None
    )
    if actual_key is None:
        raise KeyError(f"Column '{column_name}' not found in table headers.")

    client = genai.Client(api_key=api_key)
    values = [record[actual_key] for record in records]

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=values,
        config={"output_dimensionality": EMBEDDING_DIMENSIONS},
    )

    for record, embedding in zip(records, response.embeddings):
        record[f"{actual_key}_embedding"] = embedding.values

    return records


if __name__ == "__main__":

    sample_message_akamai = """
    | SID  | Signal                                                                 | Rolled-up confidence | Corroborated by                                                                               | Contradicted / limited by                                                    | Best analog | Open questions   | Refresh trigger                      |
| ---- | ---------------------------------------------------------------------- | -------------------: | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- | ----------- | ---------------- | ------------------------------------ |
| CS-1 | Revenue mix shifting from delivery toward security and cloud           |                    3 | FY 2025 and Q1 2026 reported revenue by solution.                                             | No segment-level profitability split for CIS/security vs delivery.           | AN-4        | OQ-2, OQ-3, OQ-4 | Q2 2026 results                      |
| CS-2 | AI infrastructure demand is now contracted                             |                    3 | $1.8B seven-year CIS commitment; AWS/Google AI cloud demand backdrop.                         | Customer concentration, margin, and repeatability unknown.                   | AN-3        | OQ-1, OQ-2       | Q4 2026 revenue contribution         |
| CS-3 | Akamai is building an edge inference platform                          |                    2 | Inference Cloud product architecture and NVIDIA stack.                                        | Product claims are mostly company-sourced; adoption data limited.            | AN-3        | OQ-1, OQ-2       | New CIS customer disclosures         |
| CS-4 | Security mix moving into API, segmentation, browser, and AI controls   |                    3 | Guardicore/API revenue growth; Workforce Protector/LayerX product scope; regulatory backdrop. | Product-level revenue for LayerX/Workforce Protector not yet visible.        | AN-1        | OQ-5, OQ-7       | Security product revenue detail      |
| CS-5 | Delivery pressure persists, but AI/bot traffic changes the problem set |                    2 | Akamai delivery decline; AI bot traffic reporting; Fastly AI/security traffic evidence.       | Monetization of bot/agent traffic is not proven.                             | AN-2        | OQ-4, OQ-7       | Delivery and bot/security commentary |
| CS-6 | Growth pivot is capital-intensive                                      |                    3 | Capex guidance at 23%–26% of revenue; $55M restructuring charge.                              | Payback and utilization not disclosed.                                       | AN-3        | OQ-2             | FY 2026 capex and margin updates     |
| CS-7 | APAC/international growth is more important                            |                    2 | International revenue growth; WSJ Asia milestone.                                             | Country-level profitability, regulation, and customer concentration unclear. | AN-3        | OQ-6             | Next regional disclosure             |
"""

    records = extract_table_as_json(sample_message_akamai)
    # records = embed_column(records, column_name="signal")
    print(json.dumps(records, indent=2))