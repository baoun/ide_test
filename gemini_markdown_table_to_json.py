"""
Extract a Markdown table from a user message into JSON using Gemini 3.5 Flash.

Setup:
    pip install -r requirements.txt
    # Put your key in a local .env file (gitignored):
    #   GEMINI_API_KEY=your_key_here

Usage:
    python gemini_markdown_table_to_json.py
"""

import json
import os

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

load_dotenv()

MODEL = "gemini-3.5-flash"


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

    response = client.models.generate_content(
        model=MODEL,
        contents=(
            "Extract the Markdown table from the following message. "
            "Return the column headers and each row's cell values, in order.\n\n"
            f"{user_message}"
        ),
        config={
            "response_mime_type": "application/json",
            "response_schema": MarkdownTable,
        },
    )

    table: MarkdownTable = response.parsed
    return [dict(zip(table.headers, row)) for row in table.rows]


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
    print(json.dumps(records, indent=2))
