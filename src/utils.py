"""Utility functions for loading validated JSON inputs and saving outputs."""

import json
import sys
from pathlib import Path
from typing import Any, List, Type, TypeVar
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


def load_json_models(file_path: str, model_cls: Type[T]) -> List[T]:
    """Load a JSON array from disk and validate each item via Pydantic.

    Args:
        file_path: Path to the input JSON file.
        model_cls: Pydantic model class used to validate each element.

    Returns:
        A list of validated Pydantic model instances.
    """
    path = Path(file_path)
    if not path.exists():
        print(f"Error: File '{file_path}' does not exist.", file=sys.stderr)
        sys.exit(1)

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(
            f"Error: File '{file_path}' contains invalid JSON: {e}",
            file=sys.stderr,
        )
        sys.exit(1)
    except OSError as e:
        print(f"Error: Cannot read '{file_path}': {e}", file=sys.stderr)
        sys.exit(1)

    if not isinstance(data, list):
        print(
            f"Error: Expected a JSON array in '{file_path}'.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        return [model_cls.model_validate(item) for item in data]
    except ValidationError as e:
        print(
            f"Error: Schema validation failed for '{file_path}':\n{e}",
            file=sys.stderr,
        )
        sys.exit(1)


def save_json_file(file_path: str, data: Any) -> None:
    """Serialize data to a formatted JSON file, creating parent folders.

    Args:
        file_path: Destination output JSON path.
        data: JSON-serializable object to write.
    """
    path = Path(file_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Results successfully saved to '{file_path}'")
    except OSError as e:
        print(
            f"Error: Failed to save output file '{file_path}': {e}",
            file=sys.stderr,
        )
        sys.exit(1)
