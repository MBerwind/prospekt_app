import os
import re
import requests
from urllib.parse import urlparse

SAVE_DIR = "data/prospekte/aldi_sued"
os.makedirs(SAVE_DIR, exist_ok=True)

def find_prospects(start_kw=30, year=25, weeks=5):
    pdfs = []
    for kw in range(start_kw, start_kw+weeks):
        slug = f"kw{kw}-{year}-vop"
        test_url = f"https://prospekt.aldi-sued.de/{slug}/page/1"
        r = requests.get(test_url, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code == 200:
            print(f"✅ Gefunden: {test_url}")
            match = re.search(r'"downloadPdfUrl":"(https://[^"]+\.pdf[^"]*)"', r.text)
            if match:
                pdf_url = match.group(1).replace("\\u0026", "&")
                pdfs.append((kw, pdf_url))
    return pdfs

def sanitize_filename(url, kw, year):
    """Sauberer Dateiname pro KW"""
    path = urlparse(url).path
    filename = os.path.basename(path).split("?")[0]  # Query abschneiden
    return f"KW{kw}_{year}_{filename}"

def download_pdf(pdf_url, kw, year):
    filename = sanitize_filename(pdf_url, kw, year)
    save_path = os.path.join(SAVE_DIR, filename)

    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(pdf_url, headers=headers)
    response.raise_for_status()

    with open(save_path, "wb") as f:
        f.write(response.content)

    print(f"📂 Gespeichert: {save_path}")

if __name__ == "__main__":
    pdfs = find_prospects(start_kw=40, year=25, weeks=10)  # KW40–KW49 testen
    print("📑 Gefundene PDF-Links:")
    for kw, pdf in pdfs:
        print(f"KW{kw}: {pdf}")
        download_pdf(pdf, kw, 25)
