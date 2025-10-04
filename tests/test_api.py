# tests/test_api.py
import json
import os
import mimetypes
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_basic_cbc_panel():
    """
    Case 1: Basic CBC test input.
    """
    payload = {
        "text": "Hemoglobin 10.2 g/dL (Low)\nWBC 11,200 /uL (High)\nPlatelets 180 k/uL"
    }
    response = client.post("/api/process", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "tests" in data and "summary" in data
    print("\n\n[TEST 1] CBC Panel =>", json.dumps(data, indent=2))


def test_glucose_lipid_panel():
    """
    Case 2: Glucose and cholesterol panel.
    """
    payload = {
        "text": "Glucose 145 mg/dL (High)\nHDL 38 mg/dL (Low)\nLDL 120 mg/dL"
    }
    response = client.post("/api/process", json=payload)
    assert response.status_code == 200
    data = response.json()
    print("\n\n[TEST 2] Glucose + Lipid =>", json.dumps(data, indent=2))
    assert any("Glucose" in t["name"] for t in data["tests"])


def test_rbc_detailed_panel():
    """
    Case 3: RBC-related indices (no HbA1c).
    """
    payload = {
        "text": "RBC 4.9 10^6/uL\nMCV 88 fL\nMCH 29 pg\nMCHC 33 g/dL\nRDW 13.2 %"
    }
    response = client.post("/api/process", json=payload)
    assert response.status_code == 200
    data = response.json()
    print("\n\n[TEST 3] RBC Panel =>", json.dumps(data, indent=2))
    assert any(t["name"] == "RBC" for t in data["tests"])


def test_kidney_function_panel():
    """
    Case 4: Kidney function and urea.
    """
    payload = {
        "text": "Creatinine 1.5 mg/dL (High)\nBUN 25 mg/dL (High)"
    }
    response = client.post("/api/process", json=payload)
    assert response.status_code == 200
    data = response.json()
    print("\n\n[TEST 4] Kidney Panel =>", json.dumps(data, indent=2))
    assert any("Creatinine" in t["name"] for t in data["tests"])


def test_normal_case():
    """
    Case 5: All normal range values.
    """
    payload = {
        "text": "WBC 7000 /uL\nPlatelets 250 k/uL\nHemoglobin 13.5 g/dL\nGlucose 90 mg/dL"
    }
    response = client.post("/api/process", json=payload)
    assert response.status_code == 200
    data = response.json()
    print("\n\n[TEST 5] Normal Panel =>", json.dumps(data, indent=2))
    assert "normal" in data["summary"].lower() or "expected" in data["summary"].lower()


def test_extract_file():
    """
    Optional image OCR extraction.
    """
    file_path = "tests/sample_images/sample_hemo.png"  
    if not os.path.exists(file_path):
        print("[SKIP] No sample image found at", file_path, "Skipping OCR test.")
        return

    mime_type, _ = mimetypes.guess_type(file_path)
    if not mime_type:
        mime_type = "application/octet-stream"

    try:
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f, mime_type)}
            response = client.post("/api/extract-file", files=files)
    except FileNotFoundError:
        print("[SKIP] Sample image disappeared. Skipping OCR test.")
        return

    assert response.status_code == 200
    data = response.json()
    print("\n\n[TEST 6] OCR Extract =>", json.dumps(data, indent=2))
    assert "tests_raw" in data
