# app/services/llm.py

from typing import List, Dict, Any, Optional
import os
import json
import re
import time
import logging
import requests

# load .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

logger = logging.getLogger(__name__)

# OpenRouter
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "gpt-4o-mini")
OPENROUTER_URL = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions")

# Optional OpenAI fallback
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_TIMEOUT = int(os.getenv("OPENAI_TIMEOUT", "15"))

# LLM behavior tuning
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
RETRY_BACKOFF = float(os.getenv("LLM_RETRY_BACKOFF", "1.5"))

_openai_available = False
openai = None
if OPENAI_API_KEY:
    try:
        import openai as _openai
        openai = _openai
        openai.api_key = OPENAI_API_KEY
        _openai_available = True
    except Exception as e:
        logger.warning("OpenAI client import failed or incompatible: %s", str(e))
        _openai_available = False


# Deterministic summarizer 
def _deterministic_summarizer(normalized_tests: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not normalized_tests:
        return {"summary": "No test data found.", "explanations": [], "model_confidence": 0.0}

    abnormals = [t for t in normalized_tests if str(t.get("status", "")).lower() in ("low", "high")]
    if not abnormals:
        return {
            "summary": "All reported test results are within the normal range.",
            "explanations": [],
            "model_confidence": 0.95,
        }

    parts = []
    explanations = []
    for t in abnormals:
        name = t.get("name", "test")
        status = str(t.get("status", "normal")).lower()
        value = t.get("value")
        unit = t.get("unit") or ""
        if status == "low":
            parts.append(f"low {name.lower()}")
            explanations.append(
                f"{name} ({value} {unit}) is below the expected range; common causes include anemia."
            )
        else:
            parts.append(f"high {name.lower()}")
            explanations.append(
                f"{name} ({value} {unit}) is above the expected range; possible causes include infection or inflammation."
            )

    summary = " and ".join(parts).capitalize() + "."
    return {"summary": summary, "explanations": explanations, "model_confidence": 0.85}


def _extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = text.strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) > 2:
            inner = "\n".join(lines[1:-1])
            try:
                parsed = json.loads(inner)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass

    m = re.search(r"(\{(?:.|\n)*?\})", text)
    if m:
        candidate = m.group(1)
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            try:
                parsed = json.loads(candidate.replace("'", '"'))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass

    idx = text.find("{")
    if idx >= 0:
        try:
            parsed = json.loads(text[idx:])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    return None


# Validation helpers to avoid hallucination
def _catalog_keys_lower() -> List[str]:
    try:
        here = os.path.dirname(__file__)
        catalog_path = os.path.join(here, "..", "data", "tests_catalog.json")
        with open(catalog_path, "r", encoding="utf-8") as f:
            j = json.load(f)
            return [k.lower() for k in j.keys()]
    except Exception:
        return []


def _validate_llm_parsed(normalized_tests: List[Dict[str, Any]], parsed: Dict[str, Any]) -> bool:
    if not isinstance(parsed, dict):
        return False
    if "summary" not in parsed or "explanations" not in parsed:
        return False
    if not isinstance(parsed["summary"], str):
        return False
    if not isinstance(parsed["explanations"], list):
        return False
    summary = parsed["summary"].strip()
    if not summary or len(summary) > 1200:
        return False

    present = {t.get("name", "").lower() for t in normalized_tests if t.get("name")}
    text = (summary + " " + " ".join(map(str, parsed.get("explanations", [])))).lower()

    # check catalog keys 
    for canon in _catalog_keys_lower():
        if canon in text and canon not in present:
            return False

    return True


# Prompt builder
def _build_prompt(normalized_tests: List[Dict[str, Any]]) -> str:
    lines = []
    for t in normalized_tests:
        name = t.get("name")
        value = t.get("value")
        unit = t.get("unit") or ""
        status = t.get("status") or ""
        lines.append(f"- {name}: {value} {unit} ({status})")
    tests_txt = "\n".join(lines)
    example = (
        '{"summary":"Low hemoglobin and high white blood cell count.","explanations":["Low hemoglobin may be associated with anemia.","High WBC can be seen with infection."]}'
    )
    prompt = (
        "You are a careful medical assistant. You will be given lab results. "
        "Do NOT invent or add tests or values. Do NOT provide a diagnosis. "
        "Return ONLY a JSON object with keys 'summary' (single short sentence) and 'explanations' (array of short lines, one per abnormal test).\n\n"
        "Input tests:\n"
        f"{tests_txt}\n\n"
        "Return JSON only. Example:\n"
        f"{example}\n"
    )
    return prompt


# OpenRouter call
def _call_openrouter(normalized_tests: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not OPENROUTER_API_KEY:
        return None

    prompt = _build_prompt(normalized_tests)
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": "You are a conservative medical assistant that outputs JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": float(LLM_TEMPERATURE),
        "max_tokens": 400,
    }
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    last_exc = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            content = ""
            choices = data.get("choices") or []
            if choices:
                first = choices[0]
                if isinstance(first.get("message"), dict):
                    content = first["message"].get("content", "") or ""
                else:
                    content = first.get("text", "") or ""
            parsed = _extract_json_from_text(content)
            if parsed and _validate_llm_parsed(normalized_tests, parsed):
                summary = str(parsed.get("summary", "")).strip()
                explanations = [str(x).strip() for x in parsed.get("explanations", [])]
                model_conf = float(parsed.get("model_confidence", 0.9)) if parsed.get("model_confidence") is not None else 0.9
                return {"summary": summary, "explanations": explanations, "model_confidence": model_conf}
            logger.warning("OpenRouter returned unparsable or invalid JSON (attempt %s).", attempt + 1)
            last_exc = RuntimeError("Invalid JSON from OpenRouter")
        except Exception as e:
            last_exc = e
            logger.warning("OpenRouter call attempt %s failed: %s", attempt + 1, str(e))
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF * (attempt + 1))
    logger.warning("OpenRouter failed after retries: %s", str(last_exc))
    return None


# Optional OpenAI call (if available)
def _call_openai(normalized_tests: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not _openai_available or openai is None:
        return None

    prompt = _build_prompt(normalized_tests)
    last_exc = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            try:
                resp = openai.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a conservative medical assistant that outputs JSON only."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=float(LLM_TEMPERATURE),
                    max_tokens=400,
                    timeout=OPENAI_TIMEOUT,
                )
                content = ""
                if isinstance(resp, dict):
                    choices = resp.get("choices") or []
                    if choices:
                        first = choices[0]
                        if isinstance(first.get("message"), dict):
                            content = first["message"].get("content", "") or ""
                        else:
                            content = first.get("text", "") or ""
                else:
                    # attempt attribute access
                    try:
                        content = resp.choices[0].message.content
                    except Exception:
                        try:
                            content = resp.choices[0].text
                        except Exception:
                            content = ""
            except AttributeError:
                try:
                    resp = openai.ChatCompletion.create(
                        model=OPENAI_MODEL,
                        messages=[
                            {"role": "system", "content": "You are a conservative medical assistant that outputs JSON only."},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=float(LLM_TEMPERATURE),
                        max_tokens=400,
                        timeout=OPENAI_TIMEOUT,
                    )
                    content = ""
                    if isinstance(resp, dict):
                        choices = resp.get("choices") or []
                        if choices:
                            first = choices[0]
                            content = first.get("message", {}).get("content", "") or first.get("text", "") or ""
                    else:
                        try:
                            content = resp.choices[0].message.content
                        except Exception:
                            content = resp.choices[0].text if hasattr(resp.choices[0], "text") else ""
                except Exception as e:
                    raise e

            if not content:
                raise RuntimeError("Empty OpenAI response content")

            parsed = _extract_json_from_text(content)
            if parsed and _validate_llm_parsed(normalized_tests, parsed):
                summary = str(parsed.get("summary", "")).strip()
                explanations = [str(x).strip() for x in parsed.get("explanations", [])]
                model_conf = float(parsed.get("model_confidence", 0.9)) if parsed.get("model_confidence") is not None else 0.9
                return {"summary": summary, "explanations": explanations, "model_confidence": model_conf}

            logger.warning("OpenAI produced unparsable or invalid output on attempt %s: %s", attempt + 1, (content or "")[:400])
            last_exc = RuntimeError("Invalid/parsing-failed OpenAI output")
        except Exception as e:
            last_exc = e
            logger.warning("OpenAI call attempt %s failed: %s", attempt + 1, str(e))
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF * (attempt + 1))

    logger.warning("OpenAI summarizer failed after retries: %s", str(last_exc))
    return None

# Public wrapper
def call_llm_summarizer(normalized_tests: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    High-level wrapper:
      1) Try OpenRouter (if configured)
      2) Optionally try OpenAI (if configured AND importable)
      3) Deterministic fallback
    """
    if not normalized_tests:
        return {"summary": "No test data found.", "explanations": [], "model_confidence": 0.0}

    try:
        if OPENROUTER_API_KEY:
            result = _call_openrouter(normalized_tests)
            if result:
                return result
    except Exception as e:
        logger.warning("OpenRouter unexpected error: %s", str(e))

    try:
        if OPENAI_API_KEY and _openai_available:
            result = _call_openai(normalized_tests)
            if result:
                return result
    except Exception as e:
        logger.warning("OpenAI unexpected error: %s", str(e))

    return _deterministic_summarizer(normalized_tests)
