# ocr_utils.py
import cv2
import pytesseract
from pytesseract import Output
from PIL import Image

def preprocess_image(image_path: str) -> Image.Image:
    """
    Lädt das Bild, wandelt es in Graustufen um und steigert den Kontrast (optional Threshold).
    Gibt ein PIL-Image zurück, das für OCR geeignet ist.
    """
    pil_img = Image.open(image_path)
    cv_img = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2GRAY)
    # Optional: adaptiver Schwellenwert, um Hintergründe zu entfernen
    cv_img = cv2.adaptiveThreshold(cv_img, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY, 15, 10)
    pil_processed = Image.fromarray(cv_img)
    return pil_processed

def ocr_image(image: Image.Image) -> list[dict[str, str]]:
    """
    Führt OCR auf dem vorbereiteten Bild durch und liefert eine Liste mit Text-Fragmenten.
    Jedes Fragment enthält 'text' und 'conf' (Konfidenz).
    """
    data = pytesseract.image_to_data(image, lang="deu", output_type=Output.DICT)
    fragments = []
    for text, conf in zip(data['text'], data['conf']):
        if text.strip():
            fragments.append({"text": text.strip(), "conf": conf})
    return fragments
