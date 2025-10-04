from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List, Tuple, Optional, Dict, Any
import re
import io
import json
import os
from PIL import Image

from rapidfuzz import process as rf_process, fuzz as rf_fuzz

from app.schemas import (
    RawInputText,
    RawExtractOutput,
    NormalizedOutput,
    NormalizedTest,
    SummaryOutput,
    FinalOutput,
)
from app.services.ocr import image_to_lines_and_confidence

try:
    from app.services.llm import call_llm_summarizer
except Exception:
    call_llm_summarizer = None

router = APIRouter()

def simple_line_tokenize_text(text: str) -> List[str]:
    """Split raw text into cleaned non-empty lines."""
    return [ln.strip() for ln in text.splitlines() if ln.strip()]

_extract_regex = re.compile(
    r"(?P<name>[A-Za-z0-9\+\^\%\.\s\-]+?)[:\-\s]*(?P<value>\d[\d,]*\.?\d*)\s*(?P<unit>g/dL|/uL|mg/dL|mmol/L|%|IU/L|ng/mL|fL|pg|k/uL|k/u|k|K/uL|10\^6/uL|10e6/uL|10\^6|10e6)?\s*(?:[\(\[\{]?(?P<status>[A-Za-z]+)[\)\]\}]?)?",
    flags=re.I | re.VERBOSE,
)

CATALOG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "tests_catalog.json")
with open(CATALOG_PATH, "r", encoding="utf-8") as f:
    _SAMPLE_CATALOG = json.load(f)

_ALIAS_TO_CANON = {}
for canon, meta in _SAMPLE_CATALOG.items():
    for a in meta.get("aliases", []):
        _ALIAS_TO_CANON[a.lower()] = canon
_ALIAS_CHOICES = list(_ALIAS_TO_CANON.keys())

_DISAMBIGUATION = {
    "hba1c": "HbA1c",
    "ha1c": "HbA1c",
    "a1c": "HbA1c",
    "hbaic": "HbA1c",
    "hb a": "HbA1c",
    "hb a1": "HbA1c",
    "hb a1c": "HbA1c",
}

def sanitize_name_for_match(raw_name: str) -> str:
    """Return a normalized, lowercase token string suitable for fuzzy matching.

    This normalizer applies common OCR typo fixes, removes stray punctuation,
    and collapses excess whitespace while preserving single-letter tokens and
    in-word digits (e.g. A1c) that help disambiguation.
    """
    if not raw_name:
        return ""

    s = raw_name.lower().strip()

    replacements = {
        "hemglobin": "hemoglobin",
        "hemoglogin": "hemoglobin",
        "hemoglonin": "hemoglobin",
        "platlets": "platelets",
        "platlet": "platelet",
        "plt": "platelets",
        "w b c": "wbc",
        "whiteblood": "white blood",
        "h b a1c": "hba1c",
        "hb a1c": "hba1c",
        "h b a 1 c": "hba1c",
        "h b a": "hba",
        "hb a": "hba",
        "hb a1": "hba1",
        "hba 1c": "hba1c",
        "ha 1c": "ha1c",
        "ha1c": "ha1c",
        "hbaic": "hba1c",
    }
    for k, v in replacements.items():
        if k in s:
            s = s.replace(k, v)

    s = re.sub(r'[^a-z0-9\s\+]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()

    return s

def fuzzy_match_name(raw_name: str, score_threshold: float = 80.0) -> Tuple[Optional[str], float]:
    """Map a raw test name to a canonical name using deterministic rules then fuzzy matching.

    The function prefers explicit detectors for high-risk ambiguous names (for example HbA1c),
    falls back to an internal disambiguation map, then exact alias lookup and finally a
    fuzzy scorer across known aliases.
    """
    s = sanitize_name_for_match(raw_name)
    if not s:
        return None, 0.0

    s_tokens = s.split()

    if re.search(r'\bhba1c\b', s) or re.search(r'\ba1c\b', s):
        return "HbA1c", 100.0

    if re.search(r'\bhb\b', s) and (re.search(r'\ba1c?\b', s) or re.search(r'\ba\b', s) or 'hba1' in s or 'hba' in s):
        return "HbA1c", 100.0

    if ('%' in s) and re.search(r'\bhb\b', s):
        return "HbA1c", 100.0

    try:
        for tok, canon in _DISAMBIGUATION.items():
            if re.search(rf'\b{re.escape(tok)}\b', s):
                return canon, 100.0
    except Exception:
        pass

    if s in _ALIAS_TO_CANON:
        return _ALIAS_TO_CANON[s], 100.0

    match = rf_process.extractOne(s, _ALIAS_CHOICES, scorer=rf_fuzz.QRatio)
    if not match:
        return None, 0.0
    candidate_alias, score, _ = match
    if score >= score_threshold:
        return _ALIAS_TO_CANON.get(candidate_alias), float(score)

    return None, float(score)

def readable_display_name(raw_name: str) -> str:
    """Produce a user-friendly display name: prefer canonical names or format acronyms."""
    canon, _ = fuzzy_match_name(raw_name, score_threshold=80.0)
    if canon:
        return canon

    s = raw_name.strip()
    s_clean = re.sub(r'\s+', ' ', s)
    acronyms = {
        "wbc", "rbc", "hb", "hba1c", "hdl", "ldl", "alt", "ast", "alp",
        "bun", "cr", "plt", "mcv", "mch", "mchc", "rdw"
    }
    words = s_clean.split()
    out = []
    for w in words:
        lw = re.sub(r'[^a-z0-9\+]', '', w.lower())
        if lw in acronyms:
            if lw == "hba1c":
                out.append("HbA1c")
            else:
                out.append(w.upper())
        else:
            out.append(w.capitalize())
    return " ".join(out)

def normalize_value_unit(value: float, raw_unit: Optional[str], canon_meta: dict) -> Tuple[float, str]:
    """Normalize common unit shorthands and scale numeric values to canonical units."""
    unit_norm = (raw_unit or "").strip().lower().replace(" ", "")
    canon_unit = canon_meta.get("unit") if canon_meta else None

    try:
        if unit_norm in {"%", "percent", "percentage"}:
            return value, "%"

        if unit_norm.startswith("k") and ("k" == unit_norm or unit_norm.startswith("k/") or unit_norm.startswith("k/u")):
            return value * 1000.0, "/uL"
        if unit_norm in {"k/u", "k/ul", "k"}:
            return value * 1000.0, "/uL"

        if "10^6" in unit_norm or "10e6" in unit_norm or unit_norm in {"10^6", "10e6"}:
            return value * 1_000_000.0, "/uL"

        if unit_norm in {"mg%", "mgpercent", "mgperdl"}:
            return value, "mg/dL"

        if (not unit_norm) and canon_unit:
            return value, canon_unit

        if unit_norm in {"/ul", "ul"}:
            return value, "/uL"
        if unit_norm in {"g/dl"}:
            return value, "g/dL"
        if unit_norm in {"mg/dl"}:
            return value, "mg/dL"
        if unit_norm in {"mmoll", "mmol/l", "mmol"}:
            return value, "mmol/L"

        return value, raw_unit or (canon_unit if canon_unit else "")
    except Exception:
        return value, raw_unit or (canon_unit if canon_unit else "")

def extract_tests_from_lines(lines: List[str]) -> Tuple[List[str], float]:
    """Extract test lines (name, value, unit, optional status) from OCR lines and return average confidence."""
    tests: List[str] = []
    confidences: List[float] = []

    for ln in lines:
        if not ln or not ln.strip():
            continue

        ln_clean = re.sub(r'(?<=\d),(?=\d{3}\b)', '', ln)
        ln_clean = re.sub(r'\s+', ' ', ln_clean).strip()

        m = _extract_regex.search(ln_clean)
        if not m:
            if re.search(r'\d', ln_clean):
                tests.append(ln_clean.strip())
                confidences.append(0.40)
            continue

        name_raw = (m.group("name") or "").strip()
        display_name = readable_display_name(name_raw)

        raw_value = (m.group("value") or "").strip()
        value_digits = re.sub(r'[^\d\.\-]', '', raw_value.replace(",", ""))
        value_display = raw_value
        if value_digits:
            try:
                v = float(value_digits)
                if v.is_integer():
                    value_display = str(int(v))
                else:
                    value_display = str(v).rstrip('0').rstrip('.') if '.' in str(v) else str(v)
            except Exception:
                value_display = raw_value
        else:
            value_display = raw_value

        unit_raw = (m.group("unit") or "").strip()
        status_raw = (m.group("status") or "").strip()
        if status_raw.lower() in {"", "no", "none", "()"}:
            status_raw = ""

        parts = [p for p in [display_name, value_display, unit_raw] if p]
        test_str = " ".join(parts)
        if status_raw:
            test_str = f"{test_str} ({status_raw})"

        tests.append(test_str.strip())
        confidences.append(0.85)

    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return tests, round(avg_conf, 2)

def normalize_demo(tests_raw: List[str]):
    """Normalize raw test strings into structured test objects with units and status."""
    normalized: List[NormalizedTest] = []
    scores: List[float] = []

    for raw in tests_raw:
        if not raw or not str(raw).strip():
            continue

        raw = re.sub(r'(?<=\d),(?=\d{3}\b)', '', str(raw))
        raw = re.sub(r'\s+', ' ', raw).strip()

        m = _extract_regex.search(raw)
        if not m:
            raw_name_guess = raw.split()[0] if raw else "unknown"
            normalized.append(NormalizedTest(
                name=raw_name_guess.title(),
                value=0.0,
                unit=None,
                status="uncertain",
                ref_range={"low": 0.0, "high": 0.0}
            ))
            scores.append(0.2)
            continue

        raw_name = (m.group("name") or "").strip()
        raw_name_for_match = re.sub(r'\b\d+\b', ' ', raw_name).strip()

        raw_value_str = (m.group("value") or "").replace(",", "").strip()
        raw_value_digits = re.sub(r'[^\d\.\-]', '', raw_value_str)
        try:
            value = float(raw_value_digits) if raw_value_digits else 0.0
        except Exception:
            value = 0.0

        unit_raw = (m.group("unit") or "").strip() or None
        parsed_status = (m.group("status") or "").strip().lower() or None

        canon, match_score = fuzzy_match_name(raw_name_for_match, score_threshold=80.0)
        match_score = float(match_score) if match_score else 0.0

        if canon is None:
            normalized.append(NormalizedTest(
                name=raw_name.title(),
                value=value,
                unit=unit_raw or "unknown",
                status="uncertain",
                ref_range={"low": 0.0, "high": 0.0}
            ))
            scores.append(0.3)
            continue

        meta = _SAMPLE_CATALOG.get(canon, {})
        rr = meta.get("ref_range", {"low": None, "high": None})
        scaled_rr = {"low": rr.get("low"), "high": rr.get("high")}

        value, final_unit = normalize_value_unit(value, unit_raw, meta)

        catalog_unit = (meta.get("unit") or "").lower()
        if catalog_unit and ("10^6" in catalog_unit or "10e6" in catalog_unit):
            if final_unit and final_unit.lower().replace(" ", "") in {"/ul", "/ul", "/uL"}:
                try:
                    if scaled_rr.get("low") is not None:
                        scaled_rr["low"] = float(scaled_rr["low"]) * 1_000_000.0
                    if scaled_rr.get("high") is not None:
                        scaled_rr["high"] = float(scaled_rr["high"]) * 1_000_000.0
                except Exception:
                    pass

        if canon == "Platelets" and final_unit and final_unit.lower().replace(" ", "") in {"/ul", "ul", "/uL"} and 0 < value < 1000:
            value = value * 1000.0

        if canon == "WBC" and final_unit and final_unit.lower().replace(" ", "") in {"/ul", "ul", "/uL"} and 0 < value < 100:
            value = value * 1000.0

        computed_status = "normal"
        try:
            low_r = scaled_rr.get("low")
            high_r = scaled_rr.get("high")
            if low_r is not None and value < low_r:
                computed_status = "low"
            elif high_r is not None and value > high_r:
                computed_status = "high"
        except Exception:
            computed_status = "uncertain"

        status_map = {
            "low": "low", "l": "low",
            "high": "high", "h": "high", "hgh": "high",
            "normal": "normal", "n": "normal"
        }
        final_status = status_map.get(parsed_status, computed_status)

        ref_range_to_return = {
            "low": scaled_rr.get("low") if scaled_rr.get("low") is not None else 0.0,
            "high": scaled_rr.get("high") if scaled_rr.get("high") is not None else 0.0
        }

        normalized.append(NormalizedTest(
            name=canon,
            value=round(value, 2) if isinstance(value, float) else value,
            unit=final_unit,
            status=final_status,
            ref_range=ref_range_to_return
        ))

        mapped_conf = (match_score / 100.0) * 0.95 + 0.05
        scores.append(mapped_conf)

    norm_conf = float(sum(scores) / len(scores)) if scores else 0.0
    return normalized, round(norm_conf, 2)

def summarize_demo(normalized_tests: List[NormalizedTest]):
    """Produce a short rule-based summary with explanations from normalized tests."""
    if not normalized_tests:
        return {"summary": "", "explanations": []}

    friendly_map = {
        "Hemoglobin": "hemoglobin",
        "WBC": "white blood cell count",
        "Platelets": "platelet count",
        "Glucose": "blood glucose",
        "Creatinine": "creatinine",
        "ALT": "ALT (liver enzyme)",
        "HbA1c": "HbA1c",
    }
    summary_parts = []
    explanations = []
    for t in normalized_tests:
        friendly = friendly_map.get(t.name, t.name.lower())
        s = t.status.lower()
        if s == "low":
            summary_parts.append(f"low {friendly}")
            explanations.append(f"Low {friendly} may be associated with anemia or other causes. (Informational only.)")
        elif s == "high":
            summary_parts.append(f"high {friendly}")
            explanations.append(f"High {friendly} may be associated with infection, inflammation or other causes. (Informational only.)")
    if not summary_parts:
        summary = "All reported tests are within expected ranges."
    elif len(summary_parts) == 1:
        summary = summary_parts[0].capitalize() + "."
    else:
        summary = ", ".join(summary_parts[:-1]) + " and " + summary_parts[-1] + "."
        summary = summary.capitalize()
    return {"summary": summary, "explanations": explanations}

def validate_summarizer_output(normalized_tests: List[dict], llm_output: Dict[str, Any]) -> bool:
    """Conservative validator to guard against LLM hallucinations in summaries."""
    if not llm_output or not isinstance(llm_output, dict):
        return False

    summary = llm_output.get("summary", "")
    explanations = llm_output.get("explanations", [])
    if not isinstance(summary, str) or not isinstance(explanations, list):
        return False

    present = {t["name"].lower() for t in normalized_tests if "name" in t}

    text = (summary + " " + " ".join(map(str, explanations))).lower()

    for canon in _SAMPLE_CATALOG.keys():
        canon_l = canon.lower()
        if canon_l in text and canon_l not in present:
            return False

    if len(summary.strip()) == 0 or len(summary) > 1000:
        return False

    return True

@router.post("/extract", response_model=RawExtractOutput)
async def extract_from_text(payload: RawInputText):
    """Extract test-like lines from provided text and return raw extracted lines with confidence."""
    lines = simple_line_tokenize_text(payload.text)
    tests_raw, conf = extract_tests_from_lines(lines)
    return RawExtractOutput(tests_raw=tests_raw, confidence=conf)

@router.post("/extract-file", response_model=RawExtractOutput)
async def extract_from_file(file: UploadFile = File(...)):
    """Run OCR on an uploaded image and extract candidate test lines."""
    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded file not recognized as an image")
    if img.mode in ("RGBA", "LA"):
        img = img.convert("RGB")
    lines, ocr_conf = image_to_lines_and_confidence(img)
    candidate_lines = [ln for ln in lines if re.search(r'\d', ln)]
    tests_raw, extract_conf = extract_tests_from_lines(candidate_lines) if candidate_lines else ([], 0.0)
    if not tests_raw and candidate_lines:
        tests_raw = candidate_lines
    return RawExtractOutput(tests_raw=tests_raw, confidence=ocr_conf)

@router.post("/normalize", response_model=NormalizedOutput)
async def normalize(payload: RawExtractOutput):
    """Normalize raw extracted test lines into structured test objects."""
    normalized, norm_conf = normalize_demo(payload.tests_raw)
    return {"tests": normalized, "normalization_confidence": norm_conf}

@router.post("/summarize", response_model=SummaryOutput)
async def summarize(payload: NormalizedOutput):
    """Summarize normalized tests using an LLM when available with a deterministic fallback."""
    normalized_list: List[dict] = []
    for t in payload.tests:
        try:
            normalized_list.append(t.dict())
        except Exception:
            normalized_list.append(t)

    llm_result = None
    if call_llm_summarizer:
        try:
            llm_result = call_llm_summarizer(normalized_list)
        except Exception:
            llm_result = None

    if llm_result and validate_summarizer_output(normalized_list, llm_result):
        summary = llm_result.get("summary", "")
        explanations = llm_result.get("explanations", [])
        return SummaryOutput(summary=summary, explanations=explanations)
    summary_obj = summarize_demo(payload.tests)
    return SummaryOutput(**summary_obj)

@router.post("/process", response_model=FinalOutput)
async def process_full(payload: RawInputText):
    """Full text-based pipeline: extract, normalize, then summarize tests."""
    lines = simple_line_tokenize_text(payload.text)
    tests_raw, conf = extract_tests_from_lines(lines)
    if not tests_raw:
        return FinalOutput(tests=[], summary="", status="unprocessed", reason="no_tests_found")

    normalized, norm_conf = normalize_demo(tests_raw)
    if norm_conf < 0.5:
        return FinalOutput(tests=[], summary="", status="unprocessed", reason="low_normalization_confidence")

    normalized_list: List[dict] = []
    for t in normalized:
        try:
            normalized_list.append(t.dict())
        except Exception:
            normalized_list.append(t)

    llm_result = None
    if call_llm_summarizer:
        try:
            llm_result = call_llm_summarizer(normalized_list)
        except Exception:
            llm_result = None

    explanations: Optional[List[str]] = None
    summary_source = "rule-based"
    llm_model_confidence = None

    if llm_result and validate_summarizer_output(normalized_list, llm_result):
        summary = llm_result.get("summary", "")
        explanations = llm_result.get("explanations", [])
        summary_source = "llm"
        try:
            llm_model_confidence = float(llm_result.get("model_confidence")) if llm_result.get("model_confidence") is not None else None
        except Exception:
            llm_model_confidence = None
    else:
        fallback = summarize_demo(normalized)
        summary = fallback["summary"]
        explanations = fallback["explanations"]
        summary_source = "rule-based"

    metadata = {
        "normalization_confidence": norm_conf,
        "summary_source": summary_source,
    }
    if llm_model_confidence is not None:
        metadata["llm_model_confidence"] = llm_model_confidence

    try:
        return FinalOutput(
            tests=normalized,
            summary=summary,
            status="ok",
            reason=None
        )
    except TypeError:
        return {
            "tests": [t.dict() if hasattr(t, "dict") else t for t in normalized],
            "summary": summary,
            "explanations": explanations,
            "status": "ok",
            "reason": None,
            "metadata": metadata
        }

@router.post("/process-file", response_model=FinalOutput)
async def process_file(file: UploadFile = File(...)):
    """Full image-based pipeline: OCR, extract, normalize, then summarize tests."""
    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded file not recognized as an image")
    if img.mode in ("RGBA", "LA"):
        img = img.convert("RGB")

    try:
        lines, ocr_conf = image_to_lines_and_confidence(img)
    except Exception:
        return FinalOutput(tests=[], summary="", status="unprocessed", reason="ocr_failed")

    candidate_lines = [ln for ln in lines if re.search(r'\d', ln)]
    tests_raw, extract_conf = ([], 0.0)
    if candidate_lines:
        tests_raw, extract_conf = extract_tests_from_lines(candidate_lines)
    if not tests_raw and candidate_lines:
        tests_raw = candidate_lines

    if not tests_raw:
        return FinalOutput(tests=[], summary="", status="unprocessed", reason="no_tests_found")

    normalized, norm_conf = normalize_demo(tests_raw)
    if norm_conf < 0.5:
        return FinalOutput(tests=[], summary="", status="unprocessed", reason="low_normalization_confidence")

    normalized_list: List[dict] = []
    for t in normalized:
        try:
            normalized_list.append(t.dict())
        except Exception:
            normalized_list.append(t)

    llm_result = None
    if call_llm_summarizer:
        try:
            llm_result = call_llm_summarizer(normalized_list)
        except Exception:
            llm_result = None

    explanations: Optional[List[str]] = None
    summary_source = "rule-based"
    llm_model_confidence = None

    if llm_result and validate_summarizer_output(normalized_list, llm_result):
        summary = llm_result.get("summary", "")
        explanations = llm_result.get("explanations", [])
        summary_source = "llm"
        try:
            llm_model_confidence = float(llm_result.get("model_confidence")) if llm_result.get("model_confidence") is not None else None
        except Exception:
            llm_model_confidence = None
    else:
        fallback = summarize_demo(normalized)
        summary = fallback["summary"]
        explanations = fallback.get("explanations", [])
        summary_source = "rule-based"

    metadata = {
        "ocr_confidence": extract_conf,
        "normalization_confidence": norm_conf,
        "summary_source": summary_source,
    }
    if llm_model_confidence is not None:
        metadata["llm_model_confidence"] = llm_model_confidence

    try:
        return FinalOutput(
            tests=normalized,
            summary=summary,
            status="ok",
            reason=None
        )
    except TypeError:
        return {
            "tests": [t.dict() if hasattr(t, "dict") else t for t in normalized],
            "summary": summary,
            "explanations": explanations,
            "status": "ok",
            "reason": None,
            "metadata": metadata,
        }