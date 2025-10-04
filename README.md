# 🩺 Med-Simplifier — Intelligent Medical Report Summarizer (FastAPI Backend)

> **Med-Simplifier** is a FastAPI-based backend that extracts, normalizes, and summarizes medical test results (from text or image-based lab reports).  
> It uses **OCR**, **regex-based extraction**, **domain-specific normalization**, and optionally, **LLM summarization** via OpenRouter/OpenAI to provide clear, human-readable insights.

---

## 🚀 Features

### 🧠 Intelligent Text Processing
- Extracts medical test names, values, units, and status (e.g., *high*, *low*, *normal*) from raw text.
- Robust fuzzy matching (via **RapidFuzz**) against a canonical test catalog.
- Automatically cleans and standardizes test names, handling OCR typos (e.g., `"platlet"` → `"Platelets"`).

### 📊 Normalization Engine
- Maps extracted results to canonical ranges defined in `data/tests_catalog.json`.
- Handles different units (`k/uL`, `10^6/uL`, `mg/dL`, etc.) with proper scaling.
- Detects abnormal values using reference ranges.

### 💬 Summarization Layer
- Provides short natural-language summaries (e.g., “High glucose level and low hemoglobin”).
- LLM-based summarization supported via **OpenRouter** or **OpenAI**.
- Includes rule-based fallback summarization (offline mode).

### 🧾 OCR Image Support
- Upload image files (`.png`, `.jpg`, `.jpeg`) for automated extraction via `pytesseract`.
- Converts medical lab images into structured, machine-readable data.

### 🔍 Validation Layer
- Prevents LLM hallucination by verifying output consistency with extracted tests.
- Cross-checks canonical test names in summaries.

---

## 🏗️ Project Structure

```
med-simplifier/
├── app/
│ ├── data/
│ │ └── tests_catalog.json # Canonical medical test definitions + reference ranges
│ ├── routes/
│ │ └── process.py # Core logic (extract → normalize → summarize)
│ ├── services/
│ │ ├── llm.py # Handles LLM summarization (OpenRouter/OpenAI)
│ │ └── ocr.py # OCR extraction using pytesseract
│ ├── main.py # FastAPI entrypoint
│ └── schemas.py # Pydantic models for all request/response schemas
│
├── tests/
│ ├── sample_images/
│ │ ├── sample_hemo.png
│ │ └── sample_platelets.png
│ ├── sample_inputs.json # Sample test inputs
│ └── test_api.py # Pytest-based API tests
│
├── .env # Environment variables (keys, config)
├── requirements.txt # Python dependencies
├── README.md
└── .venv/ # Virtual environment
```

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/cicada3298/med-simplifier.git
cd med-simplifier
```

### 2. Create and Activate virtual environment
```bash
python -m venv .venv 
.venv\Scripts\activate  
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. configure environment variables
```ini
OPENAI_API_KEY=your_api_key_here
OPENROUTER_API_KEY=your_openrouter_key
USE_OPENROUTER=True
MODEL=gpt-4o-mini
```

## Run the backend
### 1. Start FastAPI server
```bash
uvicorn app.main:app --reload
```
### 2. Open Swagger Docs
- Visit: http://127.0.0.1:8000/docs

## API Endpoints Overview
1. POST /api/process
> Process raw text inputs containing lab results
```json
{
  "text": "Hemoglobin 10.2 g/dL (Low)\nWBC 11,200 /uL (High)\nPlatelets 180 k/uL"
}
```
>Example Response
```json
{
  "tests": [
    { "name": "Hemoglobin", "value": 10.2, "unit": "g/dL", "status": "low" },
    { "name": "WBC", "value": 11200, "unit": "/uL", "status": "high" },
    { "name": "Platelets", "value": 180000, "unit": "/uL", "status": "normal" }
  ],
  "summary": "Low hemoglobin and high white blood cell count.",
  "status": "ok"
}
```

2. POST /api/process-file
> Process lab report image files (.png, .jpg, .jpeg).
```bash
curl -X POST -F "file=@tests/sample_images/sample_hemo.png" http://127.0.0.1:8000/api/process-file
```
> Example Response
```json
{
  "tests": [
    { "name": "Hemoglobin", "value": 12.8, "unit": "g/dL", "status": "normal" },
    { "name": "WBC", "value": 10400, "unit": "/uL", "status": "high" }
  ],
  "summary": "High white blood cell count."
}
```

## Testing the API
> Run all tests in test_api.py
```powershell
$env:PYTHONPATH = "."; pytest -s tests/test_api.py
```

## Technologies
- FastAPI (Framework)
- Pillow + pytesseract (OCR)
- RapidFuzz (Fuzzy Matching)
- OpenAI / OpenRouter (LLM)
- Pydantic (Validation)
- Pytest (Testing)