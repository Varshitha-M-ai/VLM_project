
import logging
from typing import Dict, List

from PIL import Image
import google.generativeai as genai

from backend.utils.rag import rag  # SimpleRAG instance

# ----------------------------------------------------
#  Configure Gemini
# ----------------------------------------------------
GEMINI_API_KEY = "put_your_api_key_here"  # SAME KEY AS AGENT 2
MODEL_NAME = "gemini-2.0-flash-lite"

genai.configure(api_key=GEMINI_API_KEY)
_model = genai.GenerativeModel(MODEL_NAME)


def _build_prompt(organ: str, rag_snippets: List[str]) -> str:
    """
    Build a strong pathology-style prompt, with optional RAG snippets.
    """

    base = f"""
You are a senior *pathology gross dictation assistant*.

Your job:
Generate a professional, objective **gross description** for a surgical specimen image.
The specimen has already been identified as: **{organ}**.

CRITICAL RULES:
- DO NOT diagnose.
- DO NOT mention disease names.
- Use ONLY objective gross anatomy language (tan-pink, smooth, firm, congested, cystic, etc.).
- All measurements must be in centimeters. If a measurement is not clear, write: "Not measured."
- Base all statements on the visible image as much as possible.

Structure the output under EXACT headings (one to three sentences each):

Specimen Type:
Dimensions:
External Surface:
Cut Section:
Abnormalities:
Impression:
"""


    rag_text = ""
    if rag_snippets:
        rag_text = "\n\nHere are example gross descriptions for reference (do NOT copy them literally, use only for style and terminology):\n"
        for i, t in enumerate(rag_snippets, 1):
            rag_text += f"\n[Example {i}]\n{t}\n"

    return base + rag_text



def _parse_sections(text: str) -> Dict[str, str]:
    """
    Parse Gemini output into structured fields.
    """
    sections = [
        "specimen type",
        "dimensions",
        "external surface",
        "cut section",
        "abnormalities",
        "impression",
    ]

    out = {s.replace(" ", "_"): "" for s in sections}
    current = None

    for line in text.splitlines():
        low = line.lower().strip()
        if not low:
            continue

        matched = False
        for s in sections:
            label = s + ":"
            if low.startswith(label):
                key = s.replace(" ", "_")
                out[key] = line.split(":", 1)[-1].strip()
                current = key
                matched = True
                break

        if not matched and current:
            # continuation of previous section
            out[current] += (" " if out[current] else "") + line.strip()

    return out


def generate_report(image_path: str, organ: str, use_rag: bool = True) -> Dict:
    """
    Agent 3 entry-point.
    Returns:
    {
      "organ": str,
      "report": {
         "specimen_type": ...,
         "dimensions": ...,
         "external_surface": ...,
         "cut_section": ...,
         "abnormalities": ...,
         "impression": ...
      },
      "rag_used": bool
    }
    """
    logging.info(f"[Agent3] Generating report for organ={organ}, image={image_path}")

    # --- RAG retrieval ---
    rag_snippets = []
    rag_used = False
    if use_rag and rag is not None:
        try:
            rag_snippets = rag.retrieve(organ, k=3)
            rag_used = bool(rag_snippets)
        except Exception as e:
            logging.warning(f"[Agent3] RAG failed: {e}")

    prompt = _build_prompt(organ, rag_snippets)

    # --- Call Gemini VLM ---
    try:
        img = Image.open(image_path)
    except Exception as e:
        logging.error(f"[Agent3] Cannot open image: {e}")
        return {
            "organ": organ,
            "report": None,
            "rag_used": rag_used,
            "error": str(e),
        }

    try:
        resp = _model.generate_content([prompt, img], stream=False)
        raw_text = resp.text or ""
        logging.info(f"[Agent3] Raw Gemini text:\n{raw_text}")
    except Exception as e:
        logging.error(f"[Agent3] Gemini error: {e}")
        return {
            "organ": organ,
            "report": None,
            "rag_used": rag_used,
            "error": str(e),
        }

    parsed = _parse_sections(raw_text)

    return {
        "organ": organ,
        "report": parsed,
        "rag_used": rag_used,
    }


if __name__ == "__main__":
    test_img = r"C:\path\to\your\image.png"
    print(generate_report(test_img, "appendix"))
