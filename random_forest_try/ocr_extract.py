# ocr_extract.py
import pytesseract
from pytesseract import Output
import cv2
import pandas as pd
from pathlib import Path
import glob
import tqdm
import os
import re
import numpy as np
from sklearn.cluster import DBSCAN

# --- Bildvorverarbeitung ---------------------------------------------------
def preprocess_image(path: str) -> np.ndarray:
    """Verbessert Lesbarkeit für OCR: Graustufen, Thresholding, Glättung"""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Bild konnte nicht geladen werden: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 11
    )
    clean = cv2.medianBlur(bw, 3)
    return clean


# --- Textbereinigung -------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.strip()
    text = text.replace("¢", "€").replace("€€", "€")
    text = re.sub(r"(\d)\.(\d{2})\b", r"\1,\2", text)
    text = re.sub(r"\s+", " ", text)
    return text


# --- OCR pro Seite ---------------------------------------------------------
def extract_text_boxes(image_path: str) -> pd.DataFrame:
    img = preprocess_image(image_path)
    custom_config = r"--oem 3 --psm 6"
    data = pytesseract.image_to_data(
        img, lang="deu", output_type=Output.DATAFRAME, config=custom_config
    )

    # Nur valide Einträge
    data = data[data.text.notnull()]
    data = data[data.conf > 50]
    data["text"] = data["text"].astype(str).apply(clean_text)
    data = data[data["text"].str.strip().astype(bool)]
    data = data[~data["text"].str.match(r"^[\W_]+$")]
    data = data[data["text"].str.len() > 1]

    data["page"] = Path(image_path).stem

    page_width, page_height = img.shape[1], img.shape[0]
    data["x_norm"] = data["left"] / page_width
    data["y_norm"] = data["top"] / page_height

    return data[["page", "left", "top", "width", "height", "conf", "text", "x_norm", "y_norm"]]


# --- Zusatzfunktionen: Cleaning & Gruppierung -------------------------------
def clean_noise(text: str) -> bool:
    if not isinstance(text, str):
        return False
    text = text.strip()
    if len(text) < 2:
        return False
    if re.search(r"[^a-zA-Z0-9äöüÄÖÜß€,%.\-\s]", text):
        return False
    return True


def group_words_to_lines(df: pd.DataFrame, y_tolerance: float = 0.015) -> pd.DataFrame:
    """Fasst Wörter mit ähnlicher y-Position zu Textzeilen zusammen"""
    lines = []
    for page, group in df.groupby("page"):
        group = group.sort_values(["y_norm", "x_norm"])
        current_y = None
        current_line = []
        current_y_values = []
        current_x_values = []
        line_id = 0

        for _, row in group.iterrows():
            if current_y is None or abs(row["y_norm"] - current_y) < y_tolerance:
                current_line.append(row["text"])
                current_y_values.append(row["y_norm"])
                current_x_values.append(row["x_norm"])
            else:
                lines.append({
                    "page": page,
                    "line_id": f"{page}_L{line_id}",
                    "text": " ".join(current_line),
                    "y_mean": np.mean(current_y_values),
                    "x_min": np.min(current_x_values)
                })
                line_id += 1
                current_line = [row["text"]]
                current_y_values = [row["y_norm"]]
                current_x_values = [row["x_norm"]]
            current_y = row["y_norm"]

        # letzte Zeile abschließen
        if current_line:
            lines.append({
                "page": page,
                "line_id": f"{page}_L{line_id}",
                "text": " ".join(current_line),
                "y_mean": np.mean(current_y_values),
                "x_min": np.min(current_x_values)
            })
    return pd.DataFrame(lines)


def cluster_lines(df_lines: pd.DataFrame) -> pd.DataFrame:
    coords = df_lines[["x_min", "y_mean"]].values
    clustering = DBSCAN(eps=0.05, min_samples=1).fit(coords)
    df_lines["block_id"] = clustering.labels_
    return df_lines


def extract_price(text: str) -> str | None:
    match = re.search(r"\d{1,2}[,.]\d{2}", text)
    if match:
        return match.group(0).replace(".", ",")
    return None


# --- OCR-Pipeline mit Nachbearbeitung -------------------------------------
def run_pipeline(input_dir: Path, per_page_dir: Path, output_boxes: Path, output_products: Path):
    per_page_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(glob.glob(str(input_dir / "*W40_25_ebeae15a-90e5-4975-a5cd-ddd640c8c977_page4.png")))
    print(f"🔍 {len(image_paths)} Seiten gefunden im Ordner: {input_dir}")

    all_data = []
    for img_path in tqdm.tqdm(image_paths, desc="🔠 OCR läuft"):
        page_name = Path(img_path).stem
        page_csv = per_page_dir / f"{page_name}.csv"

        if page_csv.exists():
            df = pd.read_csv(page_csv)
        else:
            try:
                df = extract_text_boxes(img_path)
                df.to_csv(page_csv, index=False)
            except Exception as e:
                print(f"❌ Fehler bei {page_name}: {e}")
                continue
        all_data.append(df)

    if not all_data:
        print("⚠️ Keine Daten extrahiert!")
        return

    df_all = pd.concat(all_data, ignore_index=True)
    df_all.to_csv(output_boxes, index=False)
    print(f"\n📁 Gesamtdatei gespeichert unter: {output_boxes}")
    print(f"📊 Gesamt: {len(df_all)} Textboxen über {len(image_paths)} Seiten")

    # --- Nachbearbeitung ---------------------------------------------------
    print("\n🧹 Starte Cleaning & Gruppierung ...")
    df = df_all[df_all["text"].apply(clean_noise)]
    print(f"➡️ {len(df)} gültige Textboxen nach Noise-Filter")

    print("🧩 Fasse Wörter zu Zeilen zusammen ...")
    df_lines = group_words_to_lines(df)
    print(f"➡️ {len(df_lines)} Zeilen erkannt")

    print("📦 Clustere Zeilen zu Produktblöcken ...")
    df_blocks = cluster_lines(df_lines)
    df_blocks["price"] = df_blocks["text"].apply(extract_price)
    df_blocks["text"] = df_blocks["text"].str.replace(r"\s+", " ", regex=True).str.strip()

    grouped = (
        df_blocks.groupby(["page", "block_id"])
        .agg({
            "text": lambda x: " ".join(x),
            "y_mean": "mean",
            "x_min": "min",
            "price": lambda x: next((p for p in x if isinstance(p, str)), None)
        })
        .reset_index()
    )
    grouped.rename(columns={"y_mean": "block_y", "x_min": "block_x"}, inplace=True)
    grouped.to_csv(output_products, index=False)
    print(f"💾 Produkte gespeichert unter: {output_products}")
    print(f"✅ Fertig! {len(grouped)} Produktblöcke erkannt.\n")


# --- Main -----------------------------------------------------------------
if __name__ == "__main__":
    input_dir = Path("data/images_tmp")
    per_page_dir = Path("data/ocr_pages")
    output_boxes = Path("data/ocr_boxes.csv")
    output_products = Path("data/ocr_products.csv")

    run_pipeline(input_dir, per_page_dir, output_boxes, output_products)
