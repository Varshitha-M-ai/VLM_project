# backend/main.py
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import shutil
import os
import traceback

from backend.agents.image_preprocessing import preprocess_pipeline
from backend.agents.organ_classifier import classify_image
from backend.agents.report_generator import generate_report

app = FastAPI(title="Medical VLM Multi-Agent System")

# Allow Streamlit (localhost:8501) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def save_upload(upload: UploadFile) -> str:
    temp_name = f"temp_{upload.filename}"
    with open(temp_name, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return temp_name.replace("\\", "/")


# -------- Agent 1 ----------
@app.post("/preprocess")
async def preprocess_endpoint(image: UploadFile = File(...)):
    try:
        p = save_upload(image)
        cleaned = preprocess_pipeline(p)
        return {"cleaned_image_path": cleaned}
    except Exception as e:
        return {"error": str(e), "trace": traceback.format_exc()}


# -------- Agent 2 ----------
@app.post("/classify")
async def classify_endpoint(image: UploadFile = File(...)):
    try:
        p = save_upload(image)
        result = classify_image(p)
        return result
    except Exception as e:
        return {"error": str(e), "trace": traceback.format_exc()}


# -------- Agent 3 ----------
@app.post("/report")
async def report_endpoint(image: UploadFile = File(...)):
    try:
        p = save_upload(image)
        organ_info = classify_image(p)
        organ = organ_info.get("organ") or "unknown"
        report = generate_report(p, organ)
        return report
    except Exception as e:
        return {"error": str(e), "trace": traceback.format_exc()}


# -------- Full Pipeline ----------
@app.post("/pipeline")
async def full_pipeline(image: UploadFile = File(...)):
    """
    Agent1 -> Agent2 -> Agent3 in sequence.
    """
    try:
        p = save_upload(image)

        cleaned = preprocess_pipeline(p)

        # cleaned could be just a string path
        if isinstance(cleaned, dict):
            cleaned_path = cleaned.get("cleaned_image_path")
        else:
            cleaned_path = cleaned

        organ_info = classify_image(cleaned_path)
        organ = organ_info.get("organ") or "unknown"

        report = generate_report(cleaned_path, organ)

        return {
            "cleaned_image_path": cleaned_path,
            "classification": organ_info,
            "report": report,
        }
    except Exception as e:
        return {
            "error": "pipeline crashed",
            "message": str(e),
            "trace": traceback.format_exc(),
        }


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)


