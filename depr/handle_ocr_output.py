import os
import re
import json

INPUT_DIR = "ocr/output_raw"        # hier liegen die OCR-Texte
OUTPUT_DIR = "ocr/output"   # hier speichern wir die JSONs
os.makedirs(OUTPUT_DIR, exist_ok=True)

def parse_prospekt(text):
    offers = []
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    
    for i, line in enumerate(lines):
        # Nur Preise mit * oder € nehmen
        match = re.search(r"(\d+[.,]\d{2})(?=\*| ?€)", line)
        if match:
            price = float(match.group(1).replace(",", "."))
            
            # Vorherige Zeilen einsammeln (Produktname)
            product_lines = []
            for back in range(1, 4):
                if i - back >= 0:
                    prev = lines[i - back]
                    # Marken & Produktnamen enthalten meist Großbuchstaben
                    if re.search(r"[A-Z]{2,}", prev):
                        product_lines.insert(0, prev)
                    else:
                        break
            product = " ".join(product_lines) if product_lines else "Unbekannt"

            # Filter raus (kg-Preis, l-Preis, UVP etc.)
            if not re.search(r"(kg-Preis|l-Preis|UVP|PREIS FOLGT)", line, re.IGNORECASE):
                offers.append({
                    "product": product,
                    "price": price,
                    "context": line
                })
    return offers


if __name__ == "__main__":
    txt_files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".txt")]
    print(f"📑 Gefundene OCR-Texte: {len(txt_files)}")

    for file in txt_files:
        input_path = os.path.join(INPUT_DIR, file)
        output_path = os.path.join(OUTPUT_DIR, file.replace(".txt", ".json"))

        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()

        offers = parse_prospekt(text)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(offers, f, indent=2, ensure_ascii=False)

        print(f"✅ {len(offers)} Angebote extrahiert aus {file} → {output_path}")
