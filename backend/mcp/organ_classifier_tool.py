# MCP Tool: organ_classifier
name = "organ_classifier"
description = "Predict organ from a medical image"

def run_organ_classifier(image_path):
    from backend.agents.organ_classifier import classify_image
    return classify_image(image_path)
