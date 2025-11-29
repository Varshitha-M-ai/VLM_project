# MCP Tool: report_generator
name = "report_generator"
description = "Generate pathology-style report"

def run_report(image_path, organ):
    from backend.agents.report_generator import generate_report
    return generate_report(image_path, organ)
