import os
from pdf2image import convert_from_path
import easyocr
import cv2
import matplotlib.pyplot as plt

PDF_DIR = "data/prospekte/aldi_sued"
IMG_DIR = "data/ocr/tmp_images"
os.makedirs(IMG_DIR, exist_ok=True)

# EasyOCR Reader (Deutsch + Englisch)
reader = easyocr.Reader(['de', 'en'])

def pdf_to_images(pdf_path, dpi=200):
    """Konvertiert PDF zu Bildern (PNG)"""
    pages = convert_from_path(pdf_path, dpi=dpi)
    img_paths = []
    for i, page in enumerate(pages):
        img_path = os.path.join(IMG_DIR, f"{os.path.basename(pdf_path)}_page{i+1}.png")
        page.save(img_path, "PNG")
        img_paths.append(img_path)
    return img_paths

def run_easyocr(img_path):
    """OCR auf einem Bild mit EasyOCR"""
    results = reader.readtext(img_path)

    # Ergebnis loggen
    for bbox, text, conf in results:
        print(f"{text} (Conf: {conf:.2f}) -> {bbox}")

    # Bild mit Boxen anzeigen
    img = cv2.imread(img_path)
    for bbox, text, conf in results:
        (top_left, top_right, bottom_right, bottom_left) = bbox
        top_left = tuple(map(int, top_left))
        bottom_right = tuple(map(int, bottom_right))
        cv2.rectangle(img, top_left, bottom_right, (0,255,0), 2)
        cv2.putText(img, text, top_left, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

    plt.figure(figsize=(12,12))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    # Beispiel: Erstes PDF nehmen
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]
    if not pdf_files:
        print("⚠️ Keine PDF-Dateien gefunden")
        exit()

    pdf_path = os.path.join(PDF_DIR, pdf_files[0])
    print(f"📄 Starte mit: {pdf_path}")

    img_paths = pdf_to_images(pdf_path, dpi=200)

    # Nur erste Seite testen
    run_easyocr(img_paths[0])
