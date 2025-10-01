import os
import time
from pdf2image import convert_from_path
import pytesseract
from PIL import ImageEnhance

PDF_DIR = "data/prospekte/aldi_sued"
OUTPUT_DIR = "ocr/output_raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CUSTOM_CONFIG = r"--oem 3 --psm 4"

def preprocess_image(page):
    img = page.convert("L")  # Graustufen
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)  # moderat
    return img

def pdf_to_text(pdf_path, output_txt, dpi=250):
    print(f"\n📄 Starte OCR für: {pdf_path}")
    start_time_pdf = time.time()

    pages = convert_from_path(pdf_path, dpi=dpi)
    print(f"   ✅ PDF hat {len(pages)} Seiten")

    full_text = ""
    for i, page in enumerate(pages):
        print(f"   🔍 Seite {i+1}/{len(pages)}...")
        img = preprocess_image(page)
        text = pytesseract.image_to_string(img, lang="deu+eng", config=CUSTOM_CONFIG)
        full_text += f"\n\n--- Seite {i+1} ---\n{text}"

    with open(output_txt, "w", encoding="utf-8") as f:
        f.write(full_text)

    print(f"✅ Text gespeichert: {output_txt} ({time.time()-start_time_pdf:.2f}s)")

if __name__ == "__main__":
    for file in os.listdir(PDF_DIR):
        if file.endswith(".pdf"):
            pdf_path = os.path.join(PDF_DIR, file)
            txt_path = os.path.join(OUTPUT_DIR, file.replace(".pdf", ".txt"))
            pdf_to_text(pdf_path, txt_path)
