from backend.agents.image_preprocessing import preprocess_pipeline
from backend.agents.organ_classifier import classify_image
from backend.agents.report_generator import generate_report

image_path = r"C:/Users/Lenovo/Desktop/vlm-med-report/data/test/UCAG001 - 1.png"

# -------------------------------
# AGENT 1
# -------------------------------
try:
    res1 = preprocess_pipeline(image_path)
except Exception as e:
    print(f"Agent 1 failed: {e}")
    res1 = None

if res1 is None:
    print("Stopping pipeline because Agent 1 failed.")
    exit()

cleaned_path = res1["cleaned_image_path"]  # FIX

# -------------------------------
# AGENT 2
# -------------------------------
try:
    res2 = classify_image(cleaned_path)
except Exception as e:
    print(f"Agent 2 failed: {e}")
    res2 = None

if res2 is None:
    print("Stopping pipeline because organ could not be classified.")
    exit()

# -------------------------------
# AGENT 3
# -------------------------------
try:
    res3 = generate_report(cleaned_path, res2["organ"])
except Exception as e:
    print(f"Agent 3 failed: {e}")
    res3 = None

print("\n=== Agent 1 Output ===")
print(res1)

print("\n=== Agent 2 Output ===")
print(res2)

print("\n=== Agent 3 Output ===")
print(res3)
