import cv2
import numpy as np
import easyocr
from PIL import Image
import logging
import os


def check_blur(image_path):
    """Detect blur using Laplacian variance."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        logging.error(f"Cannot load image: {image_path}")
        return None

    var_lap = cv2.Laplacian(img, cv2.CV_64F).var()
    logging.info(f"Laplacian variance (blur metric) for {image_path}: {var_lap}")
    return var_lap


def anonymize_phi(image_path, out_path):
    """Detect and anonymize text regions using EasyOCR (black box over PHI)."""
    image = cv2.imread(image_path)
    if image is None:
        logging.error(f"Cannot load image: {image_path}")
        return False

    reader = easyocr.Reader(['en'], gpu=False)
    results = reader.readtext(image)

    for (bbox, text, conf) in results:
        (top_left, top_right, bottom_right, bottom_left) = bbox
        top_left = tuple(map(int, top_left))
        bottom_right = tuple(map(int, bottom_right))

        cv2.rectangle(image, top_left, bottom_right, (0, 0, 0), -1)
        logging.info(f"Anonymized text: '{text}' at {bbox}")

    cv2.imwrite(out_path, image)
    logging.info(f"Anonymized image saved to {out_path}")
    return True


def standardize_image(image_path, out_path, size=(224, 224)):
    """Resize and convert image to RGB using PIL."""
    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize(size)
        img.save(out_path)
        logging.info(f"Standardized image saved to {out_path}")
        return True
    except Exception as e:
        logging.error(f"Error standardizing image: {e}")
        return False


def preprocess_pipeline(image_path):
    """Run full preprocessing: blur check, anonymize, standardize."""
    logging.info(f"Starting preprocessing pipeline for {image_path}")

    blur_score = check_blur(image_path)
    if blur_score is None:
        logging.error("Aborting pipeline due to image load failure.")
        return {"cleaned_image_path": None, "blur_score": None}

    # Paths
    anonymized_path = os.path.splitext(image_path)[0] + '_anon.png'
    standardized_path = os.path.splitext(image_path)[0] + '_std.png'

    # Step 1: Anonymize
    if not anonymize_phi(image_path, anonymized_path):
        logging.error("Anonymization failed.")
        return {"cleaned_image_path": None, "blur_score": blur_score}

    # Step 2: Standardize
    if not standardize_image(anonymized_path, standardized_path):
        logging.error("Standardization failed.")
        return {"cleaned_image_path": None, "blur_score": blur_score}

    standardized_path = standardized_path.replace("\\", "/")

    logging.info(f"Pipeline complete. Standardized output: {standardized_path}")

    # ✅ Return dict (required for test_pipeline)
    return {
        "cleaned_image_path": standardized_path,
        "blur_score": blur_score
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import argparse
    parser = argparse.ArgumentParser(description="Agent 1: Medical Image Preprocessing Demo")
    parser.add_argument('image_path', help="Path to input image")
    args = parser.parse_args()
    print(preprocess_pipeline(args.image_path))
