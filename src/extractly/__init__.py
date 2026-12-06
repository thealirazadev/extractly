"""Structured extraction where every value is checked against a verbatim quote."""

from extractly.client import Completion, Model, ModelError, OpenAICompatible
from extractly.extract import Extraction, FieldResult, extract
from extractly.grounding import check, normalize

__all__ = [
    "Completion",
    "Extraction",
    "FieldResult",
    "Model",
    "ModelError",
    "OpenAICompatible",
    "check",
    "extract",
    "normalize",
]
