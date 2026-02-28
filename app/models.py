from pydantic import BaseModel, Field
from typing import Optional, Any


class ExtractionField(BaseModel):
    """Single extracted field with confidence and HIL flag."""
    value: Any = None
    hil_flag: bool = False
    reason: Optional[str] = None
    confidence: Optional[float] = None


class ProcessResponse(BaseModel):
    """Type-safe OCR extraction response."""
    success: bool = True
    raw_text: Optional[str] = None
    fields: dict[str, ExtractionField] = Field(default_factory=dict)
    pages: Optional[list[dict[str, Any]]] = None
    warnings: list[str] = Field(default_factory=list)
    consensus_reached: Optional[bool] = None  # True when multi-model agreed


class SuggestedField(BaseModel):
    """A field suggested from document analysis."""
    name: str
    type: str = "string"  # string | number


class SuggestFieldsResponse(BaseModel):
    """Response from /v1/suggest-fields: suggested extraction fields from document."""
    success: bool = True
    raw_text_preview: Optional[str] = None
    suggested_fields: list[SuggestedField] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class OptimizeResponse(BaseModel):
    """Response from /v1/optimize: accuracy vs ground truth and suggested schema."""
    success: bool = True
    accuracy_overall: float = 0.0
    accuracy_per_field: dict[str, float] = Field(default_factory=dict)
    extraction_result: dict[str, Any] = Field(default_factory=dict)
    ground_truth: dict[str, Any] = Field(default_factory=dict)
    suggestions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
