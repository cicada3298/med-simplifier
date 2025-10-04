# app/schemas.py
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# Input text model
class RawInputText(BaseModel):
    text: str = Field(..., description="Raw text input containing lab test information.")


# Raw Extraction Output
class RawExtractOutput(BaseModel):
    tests_raw: List[str] = Field(..., description="Extracted test lines from OCR or text.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Average extraction confidence score.")


# Normalized Test Model
class NormalizedTest(BaseModel):
    name: str = Field(..., description="Canonical test name.")
    value: float = Field(..., description="Numeric test result value.")
    unit: Optional[str] = Field(None, description="Unit of measurement, normalized.")
    status: str = Field(..., description="Result status such as 'normal', 'high', 'low', or 'uncertain'.")
    ref_range: Dict[str, float] = Field(..., description="Reference range for the test, with 'low' and 'high' keys.")


# Normalization Output
class NormalizedOutput(BaseModel):
    tests: List[NormalizedTest] = Field(..., description="List of normalized test objects.")
    normalization_confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in normalization accuracy.")


# Summary
class SummaryOutput(BaseModel):
    summary: str = Field(..., description="Natural language summary of test results.")
    explanations: List[str] = Field(default_factory=list, description="List of detailed test explanations or insights.")
    source: Optional[str] = Field(default="rule-based", description="Indicates whether summary came from LLM or fallback rules.")


# Combined Pipeline Output
class FinalOutput(BaseModel):
    tests: List[NormalizedTest] = Field(..., description="List of normalized lab tests.")
    summary: str = Field(..., description="Generated summary text for patient-friendly interpretation.")
    status: str = Field(..., description="Pipeline processing status: ok / unprocessed.")
    reason: Optional[str] = Field(None, description="Reason for failure if status != 'ok'.")
    explanations: Optional[List[str]] = Field(default=None, description="Optional LLM or rule-based explanations.")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Extra metadata or debug info.")
