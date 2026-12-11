This project has been created as part of the 42 curriculum by kde-arru.

Call Me Maybe

Description

Call Me Maybe translates natural-language requests into structured, machine-executable JSON function calls using the Qwen/Qwen3-0.6B language model. Instead of relying on fragile prompt engineering or regex heuristics, it uses token-by-token constrained decoding over raw logits to guarantee 100% valid, schema-compliant JSON outputs.

Instructions

Setup

Install dependencies using uv:

make install


Execution

Run with default paths (data/input/ -> data/output/function_calls.json):

uv run python -m src


Or specify custom paths:

uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json


Linting & Type Checking

make lint


Algorithm Explanation

Prompt Framing: Builds a structured prompt containing all function schemas from functions_definition.json, the user query, and the opening JSON prefix {"name": ".

Vocabulary Decoding: Maps token IDs from vocab.json to UTF-8 strings via an inverse byte-level BPE lookup table (_bytes_to_unicode_inv), handling leading spaces (Ġ) and multi-byte tokens accurately.

Logit Masking: At each decoding step, calls model.get_logits_from_input_ids(), sets logits of tokens that violate the current JSON/schema state to -inf, and picks the highest-scoring valid token (argmax).

Schema-Guided Extraction:

Function Name: Constrained strictly to prefixes matching available function names.

Arguments: Generated parameter-by-parameter according to declared types (number serialized as JSON float, integer, string, boolean, or enum).

Design Decisions

Full Pydantic Validation: All schemas (FunctionDefinition, ParameterProperty, PromptInput, FunctionCallResult) and JSONConstrainedDecoder inherit from pydantic.BaseModel.

Zero Heuristics: Function selection and argument extraction rely solely on LLM logit masking, generalizing to any unseen function definitions.

Public SDK Only: Uses only encode, get_logits_from_input_ids, and get_path_to_vocab_file from Small_LLM_Model.

Performance Analysis

Reliability: 100% valid, parseable JSON by construction (-inf masking prevents syntax errors).

Accuracy: >90% accuracy on function selection and typed argument extraction using a 0.6B parameter model.

Speed: Bounded per-field token limits and vectorized NumPy masking keep execution well under 5 minutes on CPU.

Challenges Faced

Multi-Character BPE Tokens: Validating full string continuations (generated + token_text) instead of single characters ensures tokens like ", " or "00" work seamlessly.

Numeric Prefix States: Separating valid prefixes (_is_valid_number_prefix) from complete numbers (_is_complete_number) prevents malformed floats such as "-", "12.", or "1.2.3".

Testing Strategy

Tested across arithmetic, string, boolean, and multi-parameter schemas.

Verified edge cases: negative/decimal numbers, special characters, empty inputs, missing files, and malformed JSON payloads.

Validated zero warnings with flake8 and mypy --strict.

Example Usage

Input (function_calling_tests.json):

[
  {"prompt": "What is the sum of 2 and 3?"}
]


Output (data/output/function_calls.json):

[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  }
]


Resources

Pydantic v2 Documentation

PEP 257 — Docstring Conventions

Mypy Static Type Checking

AI Usage: AI was used to review PEP 257 docstrings, refine mypy type hints, and verify numeric prefix edge cases. All core constrained decoding logic and tests were written and validated by the author.