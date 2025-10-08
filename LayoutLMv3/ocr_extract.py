# layoutlmv3/ocr_extract.py
import pytesseract
from pytesseract import Output
import cv2
import pandas as pd
from pathlib import Path
import glob
import tqdm
import re
import numpy as np
from sklearn.cluster import DBSCAN

# --- Bildvorverarbeitung ---------------------------------------------------
def preprocess_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # invertiere ggf., falls heller Text auf dunklem Hintergrund
    if np.mean(bw) > 127:
        bw = cv2.bitwise_not(bw)
    return bw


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
    data = pytesseract.image_to_data(img, lang="deu", output_type=Output.DATAFRAME, config=custom_config)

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


def detect_prices_multimask(image_path: str) -> list[dict]:
    """Findet Preise robust durch mehrere OCR-Passes mit unterschiedlichen Thresholds."""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    variants = []

    # 1️⃣ Original
    variants.append(gray)

    # 2️⃣ Invertiert
    variants.append(cv2.bitwise_not(gray))

    # 3️⃣ Adaptive Threshold (lokal)
    variants.append(cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                          cv2.THRESH_BINARY, 31, 10))

    # 4️⃣ Morphologisch verbessert
    kernel = np.ones((3,3), np.uint8)
    morph = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    variants.append(morph)

    results = []

    for variant in variants:
        config = r"--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789€,. "
        data = pytesseract.image_to_data(variant, lang="deu", output_type=Output.DATAFRAME, config=config)
        data = data[data.text.notnull()]
        data["text"] = data["text"].astype(str).str.strip()
        data = data[data["text"].str.contains(r"\d{1,2}[,.]\d{2}", regex=True)]
        results.append(data)

    if not results:
        return []

    df = pd.concat(results, ignore_index=True)
    df = df[df.conf > 30]
    df["text"] = df["text"].apply(clean_text)
    df = df.drop_duplicates(subset=["text", "left", "top"], keep="first")

    img_h, img_w = gray.shape
    df["page"] = Path(image_path).stem
    df["x_norm"] = df["left"] / img_w
    df["y_norm"] = df["top"] / img_h

    print(f"💶 {len(df)} Preis-Kandidaten in {Path(image_path).name}")
    return df.to_dict("records")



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
    lines = []
    for page, group in df.groupby("page"):
        group = group.sort_values(["y_norm", "x_norm"])
        current_y = None
        current_line, y_vals, x_vals = [], [], []
        line_id = 0
        for _, row in group.iterrows():
            if current_y is None or abs(row["y_norm"] - current_y) < y_tolerance:
                current_line.append(row["text"])
                y_vals.append(row["y_norm"])
                x_vals.append(row["x_norm"])
            else:
                lines.append({
                    "page": page,
                    "line_id": f"{page}_L{line_id}",
                    "text": " ".join(current_line),
                    "y_mean": np.mean(y_vals),
                    "x_min": np.min(x_vals)
                })
                line_id += 1
                current_line = [row["text"]]
                y_vals = [row["y_norm"]]
                x_vals = [row["x_norm"]]
            current_y = row["y_norm"]
        if current_line:
            lines.append({
                "page": page,
                "line_id": f"{page}_L{line_id}",
                "text": " ".join(current_line),
                "y_mean": np.mean(y_vals),
                "x_min": np.min(x_vals)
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


# --- OCR-Pipeline ----------------------------------------------------------
def run_pipeline(input_dir: Path, output_root: Path):
    per_page_dir = output_root / "ocr_pages"
    output_boxes = output_root / "ocr_boxes.csv"
    output_products = output_root / "ocr_products.csv"
    per_page_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(glob.glob(str(input_dir / "*W40_25_ebeae15a-90e5-4975-a5cd-ddd640c8c977_page4.png")))
    print(f"🔍 {len(image_paths)} Seiten gefunden im Ordner: {input_dir}")

    all_data = []
    for img_path in tqdm.tqdm(image_paths, desc="🔠 OCR läuft"):
        page_name = Path(img_path).stem
        page_csv = per_page_dir / f"{page_name}.csv"

        df_main = extract_text_boxes(img_path)
        prices = detect_prices_multimask(img_path)
        if prices:
            df_price = pd.DataFrame(prices)
            df_main = pd.concat([df_main, df_price], ignore_index=True)

        df_main.to_csv(page_csv, index=False)
        all_data.append(df_main)

    df_all = pd.concat(all_data, ignore_index=True)
    df_all.to_csv(output_boxes, index=False)
    print(f"\n📁 Gesamtdatei gespeichert unter: {output_boxes}")
    print(f"📊 Gesamt: {len(df_all)} Textboxen über {len(image_paths)} Seiten")

    df = df_all[df_all["text"].apply(clean_noise)]
    df_lines = group_words_to_lines(df)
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
    input_dir = Path("data/images")
    output_root = Path("LayoutLMv3/data")
    run_pipeline(input_dir, output_root)
