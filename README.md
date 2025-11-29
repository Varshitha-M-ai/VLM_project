# Development and Validation of a Visual Language Model Based Description of Medical Images

## Overview
- 3-agent pipeline: preprocessing, organ classification, report generation.
- Agent 1: blur check, PHI anonymization, image standardization.
- Agent 2: uterus/appendix/unknown classifier (PyTorch).
- Agent 3: pathology-style report generator using VLM + optional RAG.
- FastAPI backend for exposing all agents.

## Installation
```
pip install -r requirements.txt
```

## Running the backend
```
uvicorn backend.main:app --reload
```
## Running the ui
```
streamlit run ui/app.py
```

##Future work
- Expand the organ classification model to include more specimen types (e.g., gallbladder, ovary, fallopian tube, placenta).
- Add measurement extraction using ArUco markers to generate precise length/diameter values instead of VLM-estimated measurements.
- Introduce segmentation-based feature extraction (surface texture, lumen visibility, boundary irregularity).
- Fine-tune a domain-specific VLM on pathology datasets for more accurate gross descriptions.



