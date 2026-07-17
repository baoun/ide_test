
import os
import sys
import argparse
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from google.genai.errors import ClientError, ServerError
from pathlib import Path

load_dotenv()

# Tried in order if --model is unavailable (e.g. 503 UNAVAILABLE).
FALLBACK_MODELS = [
    "gemini-3.1-flash-lite",
]



parser = argparse.ArgumentParser(description="Summarize text using Gemini API")
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--file", type=str, help="Path to input file")
group.add_argument("--text", type=str, help="Text to summarize")
parser.add_argument("--model", type=str, default="gemini-3.5-flash", help="Model to use")
parser.add_argument("--temperature", type=float, default=0.25)
parser.add_argument("--output", type=str, default="summary.txt", help="Path to output file")
parser.add_argument("--verbose", action="store_true")  # boolean flag, no value needed
args = parser.parse_args()

# support reading from piped input
if not sys.stdin.isatty():
    args.text = sys.stdin.read()
elif args.file:
    args.text = Path(args.file).read_text()
else:
    parser.print_help()
    sys.exit(1)


if args.verbose:
    print(f"Using model {args.model}")
    print(f"Using temperature {args.temperature}")

print(f"Summarizing {"text from " + args.file if args.file else args.text}")


api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    # print("GEMINI_API_KEY is not set", file=sys.stderr)
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Add it to a .env file in the project root."
    )
    # sys.exit(1)

client = genai.Client(api_key=api_key)

# prompt = (
#     "Summarize the following text into three lines: \n\n"
#     f"{args.text if args.text else open(args.file).read()}"
# )
# try:
#     response = client.models.generate_content(
#         model=args.model,
#         contents=prompt,
#         config=types.GenerateContentConfig(
#             temperature=args.temperature,
#         ),
#     )
#     print(response.text)
#     Path(args.output).write_text(response.text)
#     print(f"Written to {args.output}")
# except errors.APIError as e:
#     print(f"API returned {e.code}: {e.message}", file=sys.stderr)
#     sys.exit(1)
# except Exception as e:
#     print(f"Unexpected error: {e}", file=sys.stderr)
#     sys.exit(1)


from pydantic import BaseModel
from google import genai
from google.genai import types


class Recipe(BaseModel):
    name: str
    prep_time_minutes: int
    ingredients: list[str]


client = genai.Client()

response = client.models.generate_content(
    model=args.model,
    contents="Give me a recipe for chocolate chip cookies",
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=Recipe,
    ),
)

recipe: Recipe = response.parsed  # a real Recipe instance, already validated
print(recipe.name, recipe.ingredients)

# last_error: Exception | None = None
# for model_name in [args.model, *FALLBACK_MODELS]:
#     try:
#         chat = client.chats.create(model=model_name)

#         response_1 = chat.send_message("My favorite color is blue.")
#         print(response_1.text)

#         response_2 = chat.send_message("What's my favorite color?")
#         print(response_2.text)  # the session keeps history for you

#         if model_name != args.model:
#             print(
#                 f"[info] Fell back to model '{model_name}' "
#                 f"(primary '{args.model}' unavailable)."
#             )
#         break
#     except ServerError as e:
#         # 503 UNAVAILABLE / other server-side errors: try the next model.
#         print(f"[warn] Model '{model_name}' failed ({e}). Trying next fallback...")
#         last_error = e
#         continue
#     except ClientError as e:
#         # 429 RESOURCE_EXHAUSTED (rate limit / quota) is worth falling back on,
#         # since a different model likely has its own separate quota.
#         # Other 4xx errors (e.g. 400 bad request) indicate a real problem with
#         # the request itself, so re-raise instead of masking it via fallback.
#         if getattr(e, "code", None) == 429:
#             print(
#                 f"[warn] Model '{model_name}' rate-limited ({e}). "
#                 "Trying next fallback..."
#             )
#             last_error = e
#             continue
#         raise
# else:
#     raise RuntimeError(
#         f"All models failed (primary + fallbacks: {[args.model, *FALLBACK_MODELS]})."
#     ) from last_error
