import json
import types
from typing import List, Literal, Optional, Type, get_args, get_origin

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel


def build_extraction_prompt(schema: Type[BaseModel]) -> str:
    """
    Dynamically generate an extraction prompt from a Pydantic model.

    Handles:
    - Primitive types (str, int, float, bool)
    - Optional[X]  →  marks field as optional, unwraps inner type
    - Literal[…]   →  lists the allowed values in the prompt
    - list[X]      →  documents as a list type
    - Nested BaseModel subclasses

    Args:
        schema: A Pydantic BaseModel class (not an instance).
    Returns:
        A system-prompt string ready to pass to `with_structured_output()`.
    """
    field_lines: list[str] = []
    example_output: dict = {}

    for idx, (name, field) in enumerate(schema.model_fields.items(), 1):
        annotation = field.annotation
        description = field.description or "No description provided."

        # --- resolve Optional[X] / X | None ---
        is_optional = _is_optional(annotation)
        if is_optional:
            annotation = _unwrap_optional(annotation)

        origin = get_origin(annotation)
        args = get_args(annotation)

        # --- determine type label and example value ---
        if origin is Literal:
            choices = list(args)
            type_label = "one of: " + ", ".join(repr(c) for c in choices)
            example = choices[0]

        elif origin is list:
            inner = args[0] if args else "any"
            inner_name = getattr(inner, "__name__", str(inner))
            type_label = f"List[{inner_name}]"
            example = []

        elif annotation is str:
            type_label = "string"
            example = "extracted_value"

        elif annotation is int:
            type_label = "integer"
            example = 0

        elif annotation is float:
            type_label = "float"
            example = 0.0

        elif annotation is bool:
            type_label = "boolean"
            example = False

        elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
            type_label = f"object ({annotation.__name__})"
            example = {}

        else:
            type_label = str(annotation)
            example = None

        opt_suffix = " (optional — use null if not found)" if is_optional else " (required)"
        field_lines.append(
            f"{idx:2}. {name}  [{type_label}{opt_suffix}]\n"
            f"        → {description}"
        )
        example_output[name] = example

    fields_block = "\n".join(field_lines)
    example_block = json.dumps(example_output, indent=2)

    return f"""\
You are a report compilation agent. Your only job is to extract information \
from the conversation history above and populate the structured output schema.

CRITICAL RULES:
1. Do NOT invent or hallucinate values. Only extract what is explicitly stated.
2. If a required field is not found, use its natural zero/empty value.
3. If an optional field is not found, use null.
4. For Literal fields, you MUST use one of the listed values exactly.

FIELDS TO EXTRACT:
{fields_block}

EXPECTED OUTPUT STRUCTURE (example with placeholder values):
{example_block}

Extract all fields now."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_optional(annotation) -> bool:
    """Return True if annotation is Optional[X] (i.e. Union[X, None])."""
    origin = get_origin(annotation)
    # typing.Union
    if origin is type(None):
        return True
    # Python 3.10+  X | None  → types.UnionType
    if isinstance(annotation, types.UnionType):
        return type(None) in annotation.__args__
    if origin is not None:
        # Union from typing module
        try:
            from typing import Union
            if origin is Union:
                return type(None) in get_args(annotation)
        except ImportError:
            pass
    return False


def _unwrap_optional(annotation):
    """Return the inner type of Optional[X]."""
    # Handle types.UnionType (Python 3.10+)
    if isinstance(annotation, types.UnionType):
        return next(a for a in annotation.__args__ if a is not type(None))
    return next(a for a in get_args(annotation) if a is not type(None))


# ---------------------------------------------------------------------------
# ReportCompiler
# ---------------------------------------------------------------------------

class ReportCompiler:
    """
    Converts a conversation history into a validated Pydantic instance.

    Usage:
        schema = MyReport
        prompt = build_extraction_prompt(schema)
        compiler = ReportCompiler(llm, schema, prompt)
        report: MyReport = await compiler.compile(conversation_messages)

    Args:
        llm:    Any LangChain chat model.
        schema: Pydantic model class to extract into.
        prompt: System prompt — typically generated by `build_extraction_prompt`.
    """

    def __init__(
            self,
            llm: BaseChatModel,
            schema: Type[BaseModel],
            prompt: str,
    ):
        self._llm = llm
        self._schema = schema
        self._prompt = prompt

    async def compile(self, messages: List[BaseMessage]) -> BaseModel:
        """
        Extract structured data from conversation messages.

        Args:
            messages: Full conversation history accumulated by upstream agents.
        Returns:
            A validated instance of `self._schema`.
        """
        structured_llm = self._llm.with_structured_output(self._schema)

        all_messages: list = [
            {"role": "system", "content": self._prompt},
            *messages,
        ]

        return await structured_llm.ainvoke(all_messages)
