# layoutlmv3/prepare_layoutlm_dataset.py
import pandas as pd
import json
import re
from pathlib import Path

def is_valid_text(text: str) -> bool:
    """Filtert OCR-Rauschen: nur sinnvolle Wörter oder Zahlen."""
    if not isinstance(text, str):
        return False
    text = text.strip()
    if len(text) < 2:
        return False
    # Nur erlaubte Zeichen (Buchstaben, Zahlen, €, %, Komma, Punkt, Bindestrich)
    if not re.match(r"^[a-zA-Z0-9äöüÄÖÜß€%.,\- ]+$", text):
        return False
    return True


def csv_to_layoutlm_json(input_csv, output_dir):
    df = pd.read_csv(input_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for page, group in df.groupby("page"):
        records = []
        for _, row in group.iterrows():
            text = str(row["text"]).strip()
            if not is_valid_text(text):
                continue

            x1 = int(row["left"])
            y1 = int(row["top"])
            x2 = int(row["left"] + row["width"])
            y2 = int(row["top"] + row["height"])

            records.append({
                "text": text,
                "bbox": [x1, y1, x2, y2],
                "label": "O"
            })

        out_path = output_dir / f"{page}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"ocr": records}, f, ensure_ascii=False, indent=2)
        print(f"✅ Gespeichert: {out_path} ({len(records)} Tokens)")

if __name__ == "__main__":
    input_csv = Path("LayoutLMv3/data/ocr_boxes.csv")        # <- liegt in layoutlmv3/data/
    output_dir = Path("LayoutLMv3/data/layoutlm_input")
    csv_to_layoutlm_json(input_csv, output_dir)
