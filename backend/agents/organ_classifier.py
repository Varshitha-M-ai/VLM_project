import os
import logging
import json
from typing import Dict, Optional

import cv2
import numpy as np
from PIL import Image

import google.generativeai as genai

# ----------------------------------------------------
#  Configure Gemini
# ----------------------------------------------------
GEMINI_API_KEY = "put_your_api_key_here"  # <-- PUT YOUR KEY HERE
MODEL_NAME = "gemini-2.0-flash-lite"

genai.configure(api_key=GEMINI_API_KEY)
_gemini_model = genai.GenerativeModel(MODEL_NAME)

CLASS_LABELS = ["uterus", "appendix", "unknown"]


def _estimate_scale_with_aruco(image_path: str, marker_length_cm: float = 2.0) -> Optional[Dict]:
    """
    Rough ArUco-based scale estimation. Assumes there is a DICT_4X4_50 marker
    whose real side-length is `marker_length_cm` centimeters.
    Returns {"cm_per_pixel": float, "max_span_cm": float} or None.
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            logging.warning(f"[ArUco] Cannot read image {image_path}")
            return None

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, _ = detector.detectMarkers(gray)

        if ids is None or len(corners) == 0:
            logging.info("[ArUco] No markers detected.")
            return None

        # Use the first marker
        pts = corners[0][0]  # shape (4, 2)
        side_pixels = float(
            (np.linalg.norm(pts[0] - pts[1]) +
             np.linalg.norm(pts[1] - pts[2]) +
             np.linalg.norm(pts[2] - pts[3]) +
             np.linalg.norm(pts[3] - pts[0])) / 4.0
        )
        if side_pixels <= 0:
            return None

        cm_per_pixel = marker_length_cm / side_pixels
        h, w = gray.shape[:2]
        max_span_cm = max(h, w) * cm_per_pixel

        return {
            "cm_per_pixel": float(cm_per_pixel),
            "max_span_cm": float(max_span_cm),
        }
    except Exception as e:
        logging.warning(f"[ArUco] scale estimation failed: {e}")
        return None


def classify_image(image_path: str) -> Dict:
    """
    Agent 2 entry-point.
    Uses Gemini to classify organ: "uterus", "appendix", or "unknown".
    Also returns optional ArUco-based scale info.
    """
    logging.info(f"[Agent2] Classifying organ for image: {image_path}")

    if not isinstance(image_path, str) or not os.path.exists(image_path):
        logging.error(f"[Agent2] Invalid image path: {image_path}")
        return {"organ": None, "confidence": None, "method": "error"}

    try:
        img = Image.open(image_path)
    except Exception as e:
        logging.error(f"[Agent2] PIL failed to open image: {e}")
        return {"organ": None, "confidence": None, "method": "error"}

    prompt = """
You are a pathology gross specimen assistant.

Task:
1. Decide whether the organ in this image is:
   - "uterus"
   - "appendix"
   - or "unknown" (if truly unclear).
2. Return ONLY a valid JSON object with fields:
   {
     "organ": "uterus" | "appendix" | "unknown",
     "confidence": float between 0 and 1
   }

Do not add explanations or extra text outside the JSON.
"""

    try:
        response = _gemini_model.generate_content([prompt, img], stream=False)
        text = response.text.strip()
        logging.info(f"[Agent2] Raw Gemini output: {text}")
    except Exception as e:
        logging.error(f"[Agent2] Gemini error: {e}")
        return {"organ": None, "confidence": None, "method": "error"}

    organ = "unknown"
    conf = 0.0

    # Try direct JSON parse
    try:
        data = json.loads(text)
        organ_raw = str(data.get("organ", "unknown")).lower()
        if organ_raw not in CLASS_LABELS:
            organ_raw = "unknown"
        organ = organ_raw
        conf = float(data.get("confidence", 0.0))
    except Exception:
        # Very simple fallback parsing
        low = text.lower()
        if "uterus" in low:
            organ = "uterus"
        elif "appendix" in low:
            organ = "appendix"
        else:
            organ = "unknown"
        conf = 0.5

    scale_info = _estimate_scale_with_aruco(image_path)

    result = {
        "organ": organ,
        "confidence": conf,
        "method": "gemini",
    }
    if scale_info:
        result["scale"] = scale_info

    logging.info(f"[Agent2] Final classification: {result}")
    return result


if __name__ == "__main__":
    # quick manual test
    test_img = r"C:\path\to\your\image.png"
    print(classify_image(test_img))


