"""Constrained JSON decoder guided by LLM logits."""

import json
import math
from typing import Any, Dict, List
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from llm_sdk import Small_LLM_Model
from src.models import FunctionDefinition, ParameterProperty


class JSONConstrainedDecoder(BaseModel):
    """Token-by-token constrained decoder enforcing JSON schema validity."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Small_LLM_Model = Field(description="Loaded Small_LLM_Model SDK.")
    max_tokens_per_field: int = Field(
        default=48,
        description="Maximum tokens generated for a single string field.",
    )
    _id_to_text: Dict[int, str] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """Load token vocabulary mapping after model initialization."""
        vocab_path = self.model.get_path_to_vocab_file()
        with open(vocab_path, "r", encoding="utf-8") as f:
            raw_vocab: Dict[str, int] = json.load(f)

        byte_decoder = self._bytes_to_unicode_inv()
        for token_str, token_id in raw_vocab.items():
            try:
                raw_bytes = bytearray(
                    byte_decoder[ch] for ch in token_str if ch in byte_decoder
                )
                decoded = raw_bytes.decode("utf-8", errors="ignore")
                if not decoded:
                    decoded = (
                        token_str.replace("Ġ", " ").replace("Ċ", "\n")
                    )
            except Exception:
                decoded = token_str.replace("Ġ", " ").replace("Ċ", "\n")
            self._id_to_text[token_id] = decoded

    @staticmethod
    def _bytes_to_unicode_inv() -> Dict[str, int]:
        """Build inverse GPT-2/Qwen byte-level BPE character mapping."""
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return {chr(c): b for b, c in zip(bs, cs)}

    def _encode_ids(self, text: str) -> List[int]:
        """Encode text into a flat list of integer token IDs."""
        encoded = self.model.encode(text)
        if hasattr(encoded, "tolist"):
            ids = encoded.tolist()
            if ids and isinstance(ids[0], list):
                return [int(x) for x in ids[0]]
            return [int(x) for x in ids]
        return [int(x) for x in encoded]

    def _build_system_prompt(
        self, prompt: str, functions: List[FunctionDefinition]
    ) -> str:
        """Construct Qwen ChatML prompt with function schemas and query."""
        fn_descriptions: List[str] = []
        for fn in functions:
            params_info = ", ".join(
                f"{p_name}: {p_spec.type}"
                + (f" ({p_spec.description})" if p_spec.description else "")
                for p_name, p_spec in fn.parameters.items()
            )
            fn_descriptions.append(
                f"- {fn.name}({params_info}): {fn.description}"
            )
        tools_block = "\n".join(fn_descriptions)
        return (
            "<|im_start|>system\n"
            "You are a function-calling assistant. Choose the matching "
            "function and extract exact parameter values from the user "
            "message into JSON.\n"
            f"Functions:\n{tools_block}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def _select_next_token(
        self, input_ids: List[int], allowed_token_ids: List[int]
    ) -> int:
        """Mask invalid token logits to -inf and return argmax token ID."""
        logits = self.model.get_logits_from_input_ids(input_ids)
        masked = np.full(len(logits), -math.inf, dtype=np.float64)
        for tid in allowed_token_ids:
            if 0 <= tid < len(logits):
                masked[tid] = logits[tid]
        return int(np.argmax(masked))

    def _generate_constrained_choice(
        self, context: str, candidates: List[str]
    ) -> str:
        """Generate one exact string from candidates using token masking."""
        generated = ""
        for _ in range(32):
            matching = [c for c in candidates if c.startswith(generated)]
            if not matching:
                break
            if len(matching) == 1 and matching[0] == generated:
                return generated

            allowed_ids: List[int] = []
            for tid, text in self._id_to_text.items():
                if not text:
                    continue
                candidate_str = generated + text
                if any(c.startswith(candidate_str) for c in matching):
                    allowed_ids.append(tid)

            if not allowed_ids:
                return matching[0]

            input_ids = self._encode_ids(context + generated)
            next_id = self._select_next_token(input_ids, allowed_ids)
            generated += self._id_to_text[next_id]

            if generated in candidates and not any(
                c != generated and c.startswith(generated) for c in candidates
            ):
                return generated

        for c in candidates:
            if c.startswith(generated):
                return c
        return candidates[0]

    @staticmethod
    def _is_valid_number_prefix(text: str) -> bool:
        """Check whether text can be a valid prefix of a JSON number."""
        if not text:
            return True
        idx = 0
        if text[0] == "-":
            idx = 1
            if len(text) == 1:
                return True
        has_digits = False
        has_dot = False
        while idx < len(text):
            ch = text[idx]
            if ch.isdigit():
                has_digits = True
            elif ch == "." and not has_dot and has_digits:
                has_dot = True
            else:
                return False
            idx += 1
        return True

    @staticmethod
    def _is_complete_number(text: str) -> bool:
        """Check whether text is a complete valid JSON number."""
        if not text or text == "-" or text.endswith("."):
            return False
        return JSONConstrainedDecoder._is_valid_number_prefix(text)

    def _generate_number(self, context: str, closing_char: str) -> float:
        """Generate a valid JSON number via constrained token decoding."""
        generated = ""
        for _ in range(24):
            allowed_ids: List[int] = []
            can_close = self._is_complete_number(generated)
            for tid, text in self._id_to_text.items():
                if not text:
                    continue
                if can_close and text.startswith(closing_char):
                    allowed_ids.append(tid)
                elif self._is_valid_number_prefix(generated + text):
                    allowed_ids.append(tid)

            if not allowed_ids:
                break

            input_ids = self._encode_ids(context + generated)
            next_id = self._select_next_token(input_ids, allowed_ids)
            token_text = self._id_to_text[next_id]

            if can_close and token_text.startswith(closing_char):
                break
            generated += token_text

        try:
            return float(generated) if generated else 0.0
        except ValueError:
            return 0.0

    def _generate_string(self, context: str) -> str:
        """Generate a valid JSON string value up to closing double quote."""
        generated = ""
        for _ in range(self.max_tokens_per_field):
            allowed_ids: List[int] = []
            for tid, text in self._id_to_text.items():
                if not text or "\n" in text or "\r" in text:
                    continue
                if not generated and text.startswith(" "):
                    continue
                if text.startswith('"'):
                    allowed_ids.append(tid)
                elif '"' not in text and "\\" not in text:
                    allowed_ids.append(tid)
                elif text in ('\\"', "\\\\"):
                    allowed_ids.append(tid)

            if not allowed_ids:
                break

            input_ids = self._encode_ids(context + generated)
            next_id = self._select_next_token(input_ids, allowed_ids)
            token_text = self._id_to_text[next_id]

            if token_text.startswith('"'):
                break
            generated += token_text

        try:
            return str(json.loads(f'"{generated}"'))
        except json.JSONDecodeError:
            return generated.replace('\\"', '"').replace("\\\\", "\\")

    def _generate_parameter_value(
        self,
        context: str,
        prop: ParameterProperty,
        closing_char: str,
    ) -> tuple[Any, str]:
        """Generate a typed parameter value and return."""
        if prop.enum:
            str_choices = [json.dumps(v) for v in prop.enum]
            chosen_json = self._generate_constrained_choice(
                context, str_choices
            )
            return json.loads(chosen_json), chosen_json

        ptype = prop.type.lower()
        if ptype in ("integer", "int"):
            num_val = self._generate_number(context, closing_char)
            int_val = int(num_val)
            return int_val, str(int_val)

        if ptype in ("number", "float"):
            num_val = float(self._generate_number(context, closing_char))
            return num_val, json.dumps(num_val)

        if ptype in ("boolean", "bool"):
            chosen_bool = self._generate_constrained_choice(
                context, ["true", "false"]
            )
            return (chosen_bool == "true"), chosen_bool

        str_val = self._generate_string(context + '"')
        return str_val, json.dumps(str_val)

    def generate_json_response(
        self,
        prompt: str,
        functions: List[FunctionDefinition],
    ) -> Dict[str, Any]:
        """Select function and extract arguments via constrained decoding."""
        if not functions:
            return {"prompt": prompt, "name": "", "parameters": {}}

        base_prompt = self._build_system_prompt(prompt, functions)
        fn_map: Dict[str, FunctionDefinition] = {
            fn.name: fn for fn in functions
        }
        fn_names = list(fn_map.keys())

        prefix = '{"name": "'
        selected_name = self._generate_constrained_choice(
            base_prompt + prefix, fn_names
        )
        selected_fn = fn_map[selected_name]

        running_json = f'{prefix}{selected_name}", "parameters": {{'
        parameters: Dict[str, Any] = {}
        param_items = list(selected_fn.parameters.items())

        for idx, (param_name, param_prop) in enumerate(param_items):
            is_last = idx == len(param_items) - 1
            closing_char = "}" if is_last else ","
            key_prefix = f'"{param_name}": '
            val, json_frag = self._generate_parameter_value(
                base_prompt + running_json + key_prefix,
                param_prop,
                closing_char,
            )
            parameters[param_name] = val
            running_json += key_prefix + json_frag + ("" if is_last else ", ")

        return {
            "prompt": prompt,
            "name": selected_name,
            "parameters": parameters,
        }
