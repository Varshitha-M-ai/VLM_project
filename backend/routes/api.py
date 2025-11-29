from fastapi import APIRouter, UploadFile, File, Form
from fastapi.responses import JSONResponse
import shutil
import os
import tempfile
import logging
from backend.agents.image_preprocessing import preprocess_pipeline
from backend.agents.organ_classifier import classify_image
from backend.agents.report_generator import generate_report

router = APIRouter()
logging.basicConfig(level=logging.INFO)

def save_upload_file_tmp(upload_file: UploadFile) -> str:
    suffix = os.path.splitext(upload_file.filename)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir="./tmp") as tmp:
        shutil.copyfileobj(upload_file.file, tmp)
        tmp_path = tmp.name
    return tmp_path

@router.post("/analyze-image")
async def analyze_image(image: UploadFile = File(...)):
    img_path = save_upload_file_tmp(image)
    blur_score = preprocess_pipeline(img_path)
    phi_removed = os.path.exists(img_path.replace('.png', '_anon.png'))
    cleaned_image_path = img_path.replace('.png', '_anon.png') if phi_removed else img_path
    return JSONResponse({
        "cleaned_image_path": cleaned_image_path,
        "blur_score": blur_score,
        "phi_removed": phi_removed
    })

@router.post("/classify-organ")
async def classify_organ(image: UploadFile = File(...)):
    img_path = save_upload_file_tmp(image)
    preprocess_pipeline(img_path)
    cleaned_image = img_path.replace('.png', '_anon.png') if os.path.exists(img_path.replace('.png', '_anon.png')) else img_path
    result = classify_image(cleaned_image)
    return JSONResponse(result)

@router.post("/generate-report")
async def generate_report_ep(image: UploadFile = File(...), organ: str = Form(None)):
    img_path = save_upload_file_tmp(image)
    preprocess_pipeline(img_path)
    cleaned_image = img_path.replace('.png', '_anon.png') if os.path.exists(img_path.replace('.png', '_anon.png')) else img_path
    if not organ:
        result2 = classify_image(cleaned_image)
        organ = result2["organ"]
    result3 = generate_report(cleaned_image, organ)
    return JSONResponse({
        "organ": organ,
        "report": result3["report"],
        "rag_used": result3["rag_used"]
    })

@router.post("/full-pipeline")
async def full_pipeline(image: UploadFile = File(...)):
    img_path = save_upload_file_tmp(image)
    blur_score = preprocess_pipeline(img_path)
    phi_removed = os.path.exists(img_path.replace('.png', '_anon.png'))
    cleaned_image = img_path.replace('.png', '_anon.png') if phi_removed else img_path
    result2 = classify_image(cleaned_image)
    organ = result2["organ"]
    confidence = result2["confidence"]
    result3 = generate_report(cleaned_image, organ)
    return JSONResponse({
        "cleaned_image_path": cleaned_image,
        "organ": organ,
        "confidence": confidence,
        "report": result3["report"],
        "rag_used": result3["rag_used"]
    })
