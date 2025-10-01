# run_pipeline.py
import os
import json
from pdf_to_images import pdf_to_images
from ocr_utils import preprocess_image, ocr_image
from extraction import extract_products

def process_pdf(pdf_path: str, images_dir: str) -> list[dict[str, object]]:
    """
    Führt die komplette Verarbeitung für ein PDF durch.
    Rückgabe ist eine Liste mit Produkt-Dictionaries für dieses PDF.
    """
    # 1. PDF in Seiten konvertieren
    image_paths = pdf_to_images(pdf_path, images_dir)
    all_products = []
    for img_path in image_paths:
        # 2. Bild vorverarbeiten
        prepared = preprocess_image(img_path)
        # 3. OCR
        words = ocr_image(prepared)
        # 4. Produkte & Preise finden
        products = extract_products(words)
        all_products.extend(products)
    return all_products

def process_folder(pdf_folder: str, images_dir: str, output_json: str) -> None:
    """
    Verarbeitet alle PDFs im angegebenen Ordner und schreibt ein Sammel-JSON.
    """
    result = {}
    for filename in os.listdir(pdf_folder):
        if filename.lower().endswith(".pdf"):
            pdf_path = os.path.join(pdf_folder, filename)
            products = process_pdf(pdf_path, images_dir)
            result[filename] = products
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    pdf_folder = "data/prospekte/aldi_sued"  # Pfad anpassen
    images_dir = "data/images_tmp"
    os.makedirs(images_dir, exist_ok=True)
    output_json = "extracted_products.json"
    process_folder(pdf_folder, images_dir, output_json)
    print(f"Extraktion beendet. Ergebnisse in {output_json}")
