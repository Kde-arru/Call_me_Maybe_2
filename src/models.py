"""Pydantic data models for function definitions, prompts, and outputs."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ParameterProperty(BaseModel):
    """Schema specification for a single function parameter."""

    type: str = Field(
        description="Parameter type: 'number', 'string', 'boolean', etc."
    )
    description: Optional[str] = Field(
        default=None,
        description="Optional parameter description.",
    )
    enum: Optional[List[Any]] = Field(
        default=None,
        description="Optional list of allowed values for the parameter.",
    )


class FunctionDefinition(BaseModel):
    """Schema specification for a callable function."""

    name: str = Field(description="Unique function name.")
    description: str = Field(
        description="Description of function behavior."
    )
    parameters: Dict[str, ParameterProperty] = Field(
        default_factory=dict,
        description="Mapping of parameter names to their specification.",
    )
    returns: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Specification of the return type.",
    )


class PromptInput(BaseModel):
    """Input natural language prompt item."""

    prompt: str = Field(
        description="Natural language request or question."
    )


class FunctionCallResult(BaseModel):
    """Structured output representing a resolved function call."""

    prompt: str = Field(description="Original input prompt.")
    name: str = Field(description="Name of the selected function.")
    parameters: Dict[str, Any] = Field(
        description="Extracted function arguments with correct types."
    )
