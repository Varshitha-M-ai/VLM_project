import os
import pandas as pd
import numpy as np

EXCEL_PATH =r"C:\Users\Lenovo\Desktop\vlm-med-report\data\EXCEL_MED.xlsx"

KNOWLEDGE_DIR = "knowledge"

os.makedirs(KNOWLEDGE_DIR, exist_ok=True)
df = pd.read_excel(EXCEL_PATH)
count = 0

for _, row in df.iterrows():
    organ = str(row.get("Specimen", "")).lower()
    image_id = str(row.get("Anonymize Number", "")).strip()
    desc = str(row.get("Grossing Details", "")).strip()
    if not desc or desc.lower() == "nan":
        continue
    if "uterus" in organ:
        organ_name = "uterus"
    elif "appendix" in organ:
        organ_name = "appendix"
    else:
        organ_name = "unknown"
    fname = f"{organ_name}_{image_id}.txt"
    fpath = os.path.join(KNOWLEDGE_DIR, fname)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(desc)
    count += 1

print(f"Created {count} knowledge files.")
