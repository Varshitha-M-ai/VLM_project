# MCP Tool: image_cleaning
name = "image_cleaning"
description = "Run Agent 1 preprocessing steps"

def run_image_cleaning(image_path):
    from backend.agents.image_preprocessing import preprocess_pipeline
    return preprocess_pipeline(image_path)
