"""CLI entry point for the Call Me Maybe constrained function calling tool."""

import argparse
import sys
from typing import Any, Dict, List

from llm_sdk import Small_LLM_Model
from src.decoder import JSONConstrainedDecoder
from src.models import FunctionCallResult, FunctionDefinition, PromptInput
from src.utils import load_json_models, save_json_file


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for input and output JSON file paths.

    Returns:
        Parsed CLI namespace containing file paths.
    """
    parser = argparse.ArgumentParser(description="Call Me Maybe")
    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
        help="Path to the JSON file containing function definitions.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json",
        help="Path to the JSON file containing input prompts.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/function_calls.json",
        help="Path to the output JSON file.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the constrained function-calling pipeline."""
    args = parse_args()

    functions = load_json_models(
        args.functions_definition, FunctionDefinition
    )
    prompts = load_json_models(args.input, PromptInput)

    print(
        f"Loaded {len(functions)} functions and {len(prompts)} test prompts."
    )

    try:
        print("Loading Qwen/Qwen3-0.6B model...")
        model = Small_LLM_Model()
        decoder = JSONConstrainedDecoder(model=model)
    except Exception as e:
        print(f"Error: Failed to initialize LLM model: {e}", file=sys.stderr)
        sys.exit(1)

    results: List[Dict[str, Any]] = []
    for item in prompts:
        try:
            result_dict = decoder.generate_json_response(
                item.prompt, functions
            )
            validated_result = FunctionCallResult(**result_dict)
            results.append(validated_result.model_dump())
        except Exception as e:
            print(
                f"Error processing prompt '{item.prompt}': {e}",
                file=sys.stderr,
            )
            sys.exit(1)

    save_json_file(args.output, results)


if __name__ == "__main__":
    main()
