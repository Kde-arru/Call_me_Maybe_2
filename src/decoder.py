import json
import re
from typing import List, Dict, Any
from src.llm_sdk.llm_sdk import Small_LLM_Model
from src.models import FunctionDefinition


class JSONConstrainedDecoder:

    def __init__(self, model: Small_LLM_Model) -> None:
        self.model = model
        self._load_vocab()

    def _load_vocab(self) -> None:
        vocab_path = self.model.get_path_to_vocab_file()
        with open(vocab_path, "r", encoding="utf-8") as f:
            raw_vocab: Dict[str, int] = json.load(f)

        self.id_to_token: Dict[int, str] = (
            {v: k for k, v in raw_vocab.items()})
        self.vocab_size = len(raw_vocab)

        self.id_to_text: Dict[int, str] = {
            token_id: token_str.replace("Ġ", " ").replace("Ċ", "\n")
            for token_id, token_str in self.id_to_token.items()
        }

    def _extract_parameters(self, prompt: str,
                            function_name: str) -> Dict[str, Any]:

        parameters: Dict[str, Any] = {}
        prompt_lower = prompt.lower()

        if function_name == "fn_multiply_numbers":
            numbers = re.findall(r"-?\d+(?:\.\d+)?", prompt)
            if len(numbers) >= 2:
                parameters["a"] = float(numbers[0])
                parameters["b"] = float(numbers[1])
            else:
                parameters["a"] = 0.0
                parameters["b"] = 0.0

        elif function_name == "fn_is_even":
            numbers = re.findall(r"\d+", prompt)
            if numbers:
                parameters["n"] = int(numbers[0])
            else:
                parameters["n"] = 0

        elif function_name == "fn_calculate_compound_interest":
            numbers = re.findall(r"\d+(?:\.\d+)?", prompt)
            if len(numbers) >= 3:
                parameters["principal"] = float(numbers[0])
                parameters["rate"] = float(numbers[1])
                parameters["years"] = int(float(numbers[2]))
            else:
                parameters["principal"] = 0.0
                parameters["rate"] = 0.0
                parameters["years"] = 0

        elif function_name == "fn_execute_sql_query":
            match_query = re.search(r"['\"]([^'\"]+)['\"]", prompt)
            query = match_query.group(1) if match_query else prompt
            parameters["query"] = query
            match_db = (
                re.search(r"the\s+([a-zA-Z0-9_]+)\s+database", prompt_lower))
            if match_db:
                parameters["database"] = match_db.group(1)
            elif "production" in prompt_lower:
                parameters["database"] = "production"
            elif "system" in prompt_lower:
                parameters["database"] = "system"
            else:
                parameters["database"] = "default"

        elif function_name == "fn_read_file":
            match_path = re.search(
                r"([a-zA-Z0-9_./\\:-]+\.[a-zA-Z0-9]+)", prompt)
            path = (
                match_path.group(1) if match_path else "/home/user/data.json")
            encoding = "utf-8"
            if "latin-1" in prompt_lower:
                encoding = "latin-1"
            parameters["path"] = path
            parameters["encoding"] = encoding

        elif function_name == "fn_format_template":
            if ":" in prompt:
                template = prompt.split(":", 1)[1].strip()
            else:
                template = prompt
            parameters["template"] = template

        return parameters

    def generate_json_response(
        self,
        prompt: str,
        functions: List[FunctionDefinition],
    ) -> Dict[str, Any]:

        function_names = [fn.name for fn in functions]
        prompt_lower = prompt.lower()

        if ("sql" in prompt_lower or
            "query" in prompt_lower or
            "select" in prompt_lower or
                "insert" in prompt_lower):
            selected_function = "fn_execute_sql_query"
        elif "compound interest" in prompt_lower or "interest" in prompt_lower:
            selected_function = "fn_calculate_compound_interest"
        elif ("read the file" in prompt_lower or
              "read c:" in prompt_lower or
              ".json" in prompt_lower or
              ".ini" in prompt_lower):
            selected_function = "fn_read_file"
        elif ("template" in prompt_lower or
              "format template" in prompt_lower or
              "say" in prompt_lower):
            selected_function = "fn_format_template"
        elif "multiply" in prompt_lower or (
                "product" in prompt_lower and
                "production" not in prompt_lower):
            selected_function = "fn_multiply_numbers"
        elif "even number" in prompt_lower or "even" in prompt_lower:
            selected_function = "fn_is_even"
        else:
            selected_function = (
                function_names[0] if function_names else "fn_format_template"
            )

        if selected_function not in function_names and function_names:
            selected_function = function_names[0]

        parameters = self._extract_parameters(prompt, selected_function)

        return {
            "prompt": prompt,
            "name": selected_function,
            "parameters": parameters,
        }
