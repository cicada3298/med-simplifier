# app/services/ocr.py
from typing import List, Tuple
from PIL import Image, ImageOps, ImageFilter, ImageEnhance
import pytesseract
from pytesseract import Output
import re
import numpy as np

# path to tesseract.exe
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def preprocess_pil_image(pil_img: Image.Image) -> Image.Image:
    """
    Improved preprocessing for OCR:
    - convert to grayscale
    - upscale small images
    - autocontrast + sharpen
    - detect dark image and invert
    - median filter and adaptive threshold (OpenCV if available)
    """
    img = pil_img.convert("L")

    # Upscale small images to improve OCR
    max_edge = max(img.size)
    if max_edge < 1000:
        scale = 1000 / max_edge
        new_size = (int(img.width * scale), int(img.height * scale))
        img = img.resize(new_size, Image.LANCZOS)

    img = ImageOps.autocontrast(img)
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(1.5)

    # Invert if image is mostly dark (handles white-on-dark screenshots)
    arr = np.array(img)
    mean = arr.mean()
    if mean < 127:
        img = ImageOps.invert(img)

    img = img.filter(ImageFilter.MedianFilter(size=3))

    # Adaptive threshold using OpenCV if available
    try:
        import cv2
        cv_img = np.array(img)
        if len(cv_img.shape) == 3:
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        cv_img = cv2.adaptiveThreshold(cv_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 21, 10)
        img = Image.fromarray(cv_img)
    except Exception:
        img = img.point(lambda p: 255 if p > 140 else 0)

    return img


def image_to_lines_and_confidence(pil_img: Image.Image) -> Tuple[List[str], float]:
    img_proc = preprocess_pil_image(pil_img)

    # OCR with detailed data output
    data = pytesseract.image_to_data(img_proc, output_type=Output.DICT)

    n = len(data.get("text", []))
    if n == 0:
        return [], 0.0

    # Group words into lines
    lines_dict = {}
    confs = []

    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt:
            continue

        block = data.get("block_num", [None] * n)[i]
        par = data.get("par_num", [None] * n)[i]
        line = data.get("line_num", [None] * n)[i]
        key = f"{block}-{par}-{line}"

        lines_dict.setdefault(key, []).append(txt)

        # Collecting Confidence
        conf_str = data.get("conf", [])[i]
        try:
            conf_val = int(conf_str)
            if conf_val >= 0:
                confs.append(conf_val)
        except Exception:
            pass

    keys_sorted = sorted(
        lines_dict.keys(),
        key=lambda x: tuple(int(p) if p.isdigit() else 0 for p in x.split("-"))
    )
    lines = [" ".join(lines_dict[k]) for k in keys_sorted]

    # Average confidence scaled to 0–1
    avg_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0
    return lines, round(avg_conf, 2)


def extract_candidates(pil_img: Image.Image) -> Tuple[List[str], float]:
    lines, conf = image_to_lines_and_confidence(pil_img)

    candidate_lines = [ln for ln in lines if re.search(r'\d', ln)]

    return candidate_lines, conf
