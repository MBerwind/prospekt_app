import os
import re
import json
import easyocr
from pdf2image import convert_from_path

PDF_DIR = "data/prospekte/aldi_sued"
OUTPUT_JSON = "data/ocr/easyocr_offers.json"

reader = easyocr.Reader(["de", "en"])

def distance(box1, box2):
    """Euklidische Distanz zwischen zwei Boxen (oben links)"""
    x1, y1 = box1[0]
    x2, y2 = box2[0]
    return ((x1-x2)**2 + (y1-y2)**2)**0.5

def parse_page(img_path):
    results = reader.readtext(img_path)
    prices, products, offers = [], [], []

    # Texte trennen in Preise und Produkte
    for bbox, text, conf in results:
        clean = text.strip().replace("€", "")
        if re.match(r"^\d+[.,]?\d{0,2}$", clean):   # Preis (z.B. 3.49 oder 229)
            prices.append((bbox, clean, conf))
        elif conf > 0.6 and len(text) > 2:  # Produktname-Kandidat
            products.append((bbox, text, conf))

    # Match: Preis + nächster Produktname
    for pb, ptext, pconf in prices:
        nearest = None
        min_dist = 999999
        for qb, qtext, qconf in products:
            d = distance(pb, qb)
            if d < min_dist:
                min_dist = d
                nearest = (qtext, qconf)
        if nearest:
            offers.append({
                "product": nearest[0],
                "product_conf": round(nearest[1], 2),
                "price": ptext,
                "price_conf": round(pconf, 2),
                "distance": round(min_dist, 1)
            })
    return offers

def pdf_to_offers(pdf_path, dpi=200):
    pages = convert_from_path(pdf_path, dpi=dpi)
    offers = []
    for i, page in enumerate(pages):
        img_path = f"{pdf_path}_page{i+1}.png"
        page.save(img_path, "PNG")
        print(f"➡️ OCR Seite {i+1}/{len(pages)}: {img_path}")
        offers.extend(parse_page(img_path))
    return offers

if __name__ == "__main__":
    all_offers = []
    for file in os.listdir(PDF_DIR):
        if file.endswith(".pdf"):
            pdf_path = os.path.join(PDF_DIR, file)
            print(f"\n📄 Verarbeite {pdf_path}")
            offers = pdf_to_offers(pdf_path)
            for o in offers[:5]:
                print("  ", o)  # Preview
            all_offers.extend([{"source": file, **o} for o in offers])

    # Speichern
    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_offers, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Insgesamt {len(all_offers)} Angebote erkannt → {OUTPUT_JSON}")
