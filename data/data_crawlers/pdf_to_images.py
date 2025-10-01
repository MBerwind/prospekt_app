# pdf_to_images.py
import argparse
from pdf2image import convert_from_path
from pathlib import Path

def pdf_to_images(pdf_path: str, output_dir: str, dpi: int = 300) -> list[str]:
    """
    Wandelt eine PDF in einzelne PNGs um.
    Gibt die Liste der erzeugten Dateipfade zurück.
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pages = convert_from_path(str(pdf_path), dpi=dpi)
    image_paths = []

    for i, page in enumerate(pages):
        filename = pdf_path.stem + f"_page{i+1}.png"
        out_path = output_dir / filename
        page.save(out_path, format="PNG")
        image_paths.append(str(out_path))

    return image_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PDF to PNG images.")
    parser.add_argument("pdf", help="Pfad zur PDF-Datei")
    parser.add_argument("-o", "--output", default="./tmp_images", help="Ausgabe-Ordner für PNGs (Default: ./tmp_images)")
    parser.add_argument("-d", "--dpi", type=int, default=300, help="DPI Auflösung (Default: 300)")
    args = parser.parse_args()

    imgs = pdf_to_images(args.pdf, args.output, dpi=args.dpi)
    print(f"✅ {len(imgs)} Seiten konvertiert:")
    for img in imgs:
        print("   ", img)

#python pdf_to_images.py data/prospekte/aldi_sued/KW40_25.pdf -o ./ocr/tmp_images