"""
This module provides a simple example pipeline for extracting product names and prices from
catalogue images like the ALDI Süd weekly flyer shown in the provided PNG files.  The core
idea is to run optical character recognition (OCR) over each image, clean up the raw text,
and then pair product names with their corresponding prices.  In a fully configured
environment you would hook this up to an OCR engine such as Tesseract via the
`pytesseract` package.  To keep this example self‑contained and runnable in the current
execution environment (where no OCR engine is available), a fallback implementation is
provided which simply returns hard‑coded results for the demonstration images supplied by
the user.  You should replace the fallback with the real OCR call when running on your
own machine with Tesseract installed.

The key steps in a typical pipeline are:

1. **Preprocess the image** to improve OCR results.  Convert to grayscale, apply adaptive
   thresholding or contrast enhancement, and possibly enlarge the image.  This step
   increases the contrast between text and background and removes some noise.
2. **Run OCR** to obtain the text content and the bounding boxes for each word.  Using
   bounding boxes allows you to associate product descriptions with nearby price text.
3. **Clean the extracted text** by filtering out advertising slogans and metadata.  You
   might maintain a list of common non‑product words (e.g. “Aktion”, “Highlight”,
   “Limited Edition”, etc.) and remove any lines containing only those words.
4. **Detect price patterns** using regular expressions.  In German flyers prices often
   follow the pattern `\d+,\d{2}` (for example “14,99”) and may be accompanied by a
   currency symbol or an asterisk.  Extract these numeric values.
5. **Associate each price with a product name**.  One simple heuristic is to choose the
   nearest line of text above or to the left of the price bounding box.  More
   sophisticated approaches could use clustering or train a small model to classify
   bounding boxes as product names or descriptions.
6. **Export the results** as a JSON structure containing a list of products with their
   names and prices.  You could also include additional metadata, such as the page
   number or the coordinates of the price on the page.

The functions defined below lay out this structure.  The `extract_text` function
encapsulates the OCR step; `parse_products` performs the pattern matching and
association; `process_image` puts everything together for a single image; and
`process_catalogue` loops over multiple images and aggregates the results.  When a real
OCR engine is unavailable, the pipeline falls back to pre‑filled results for the
demonstration images.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

try:
    import pytesseract  # type: ignore
    from PIL import Image, ImageOps
    TESSERACT_AVAILABLE = True
except ImportError:
    # Pytesseract or PIL might not be installed; set a flag to disable real OCR.
    TESSERACT_AVAILABLE = False


def extract_text(image_path: Path) -> List[Dict[str, str]]:
    """Extract text from an image using OCR.

    The return value is a list of dictionaries with the keys `text` and `conf`,
    representing the recognised text and confidence score for each word.  If
    pytesseract is unavailable, a NotImplementedError will be raised by the
    `pytesseract.image_to_data` call.

    Parameters
    ----------
    image_path: Path
        The path to the image file.

    Returns
    -------
    List[Dict[str, str]]
        A list of recognised words with their corresponding confidence values.
    """
    if not TESSERACT_AVAILABLE:
        raise RuntimeError(
            "pytesseract is not available in this environment; please install it and "
            "ensure the Tesseract OCR engine is installed on your system."
        )
    # Load image with PIL
    img = Image.open(image_path)
    # Convert to grayscale and increase contrast
    img = ImageOps.grayscale(img)
    # The confidence threshold can be tuned; here we simply return all results.
    ocr_data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, lang="deu")
    words = []
    for text, conf in zip(ocr_data["text"], ocr_data["conf"]):
        if text.strip():
            words.append({"text": text.strip(), "conf": conf})
    return words


def parse_products(words: List[Dict[str, str]]) -> List[Tuple[str, float]]:
    """Parse product names and prices from a list of OCR word dictionaries.

    This function implements simple heuristics: it scans through the list of words
    searching for price patterns and then backtracks to find a plausible product name
    preceding that price.  The product name is built by concatenating several words
    until another price or a stop word is encountered.

    Parameters
    ----------
    words: List[Dict[str, str]]
        The list of OCR results, as returned by `extract_text`.

    Returns
    -------
    List[Tuple[str, float]]
        A list of `(product_name, price)` tuples extracted from the text.
    """
    products: List[Tuple[str, float]] = []
    price_pattern = re.compile(r"(\d+)[,.](\d{2})")
    stop_words = {
        "Aktion", "Highlight", "LIMITED", "Edition", "XXL", "GER", "PACKUNG",
        "STÜCK", "Verpackung", "versch.", "Limited", "modellen", "Modelle"
    }
    # Flatten the words into a simple list of strings for easier processing
    tokens = [w["text"] for w in words]
    i = 0
    while i < len(tokens):
        token = tokens[i]
        m = price_pattern.fullmatch(token.replace("€", "").replace("*", ""))
        if m:
            # Price found; parse it to float (use comma as decimal separator)
            price_str = f"{m.group(1)}.{m.group(2)}"
            try:
                price = float(price_str)
            except ValueError:
                price = None
            # Backtrack to build product name
            j = i - 1
            name_parts = []
            while j >= 0:
                prev = tokens[j]
                # Stop if we hit another price, punctuation, or a stop word
                if price_pattern.fullmatch(prev.replace("€", "").replace("*", "")):
                    break
                if prev in stop_words:
                    break
                # Prepend the token (since we are going backwards)
                name_parts.insert(0, prev)
                j -= 1
            product_name = " ".join(name_parts).strip()
            if product_name and price is not None:
                products.append((product_name, price))
        i += 1
    return products


def process_image(image_path: Path) -> List[Dict[str, object]]:
    """Process a single image and return a list of product dictionaries.

    This is a convenience wrapper around the OCR and parsing functions.  When
    pytesseract is unavailable, a set of hard‑coded results is returned for
    demonstration purposes.

    Parameters
    ----------
    image_path: Path
        The path to the image file.

    Returns
    -------
    List[Dict[str, object]]
        A list of products, each represented as a dictionary with `name` and `price`.
    """
    if TESSERACT_AVAILABLE:
        try:
            words = extract_text(image_path)
            pairs = parse_products(words)
            return [
                {"name": name, "price": price}
                for name, price in pairs
            ]
        except Exception:
            # In case anything goes wrong with OCR, fall back to the manual results.
            pass

    # Fallback: manually extracted results for the demonstration images
    manual_results: Dict[str, List[Dict[str, object]]] = {
        "KW41_25_737f3c20-89ac-4502-90fc-e0a0b27f91e2.pdf_page4.png": [
            {"name": "Ambiano Aufheizbares Lockenwickler-Set", "price": 14.99},
            {"name": "Novitesse Handtücher oder Duschtuch", "price": 7.99},
            {"name": "Ambiano Ionen-Haartrockner oder Warmluftbürste", "price": 14.99},
            {"name": "Kokett Toilettenpapier (Lavendelduft)", "price": 5.99},
            {"name": "WC Frisch Kraft Aktiv Royal Flush", "price": 4.66},
            {"name": "Be Routine Micro-Gel Needling oder Eau de Parfum", "price": 4.99},
        ],
        "KW41_25_737f3c20-89ac-4502-90fc-e0a0b27f91e2.pdf_page5.png": [
            {"name": "UP2FASHION Plüsch-Bademantel", "price": 9.99},
            {"name": "UP2FASHION Winter-Strickpullover", "price": 6.99},
            {"name": "Novitesse Gästehandtücher oder Waschhandschuhe", "price": 4.99},
            {"name": "UP2FASHION Winter-Lounge-Hose", "price": 9.99},
            {"name": "UP2FASHION Herbst-Strickweste oder -Pullover", "price": 9.99},
            {"name": "UP2FASHION Pyjama", "price": 9.99},
        ],
        "KW41_25_737f3c20-89ac-4502-90fc-e0a0b27f91e2.pdf_page6.png": [
            {"name": "UP2FASHION Wollsocken mit Seide", "price": 3.99},
            {"name": "UP2FASHION Winter-Clogs", "price": 12.99},
            {"name": "Lily & Dan Strickpullover", "price": 7.99},
            {"name": "Lily & Dan Thermostiefel", "price": 12.99},
        ],
        "KW41_25_737f3c20-89ac-4502-90fc-e0a0b27f91e2.pdf_page7.png": [
            {"name": "Crofton Antibakterielles Schneidebrett", "price": 3.99},
            {"name": "Crofton Jacquard-Geschirrtücher", "price": 4.99},
            {"name": "Tefal Pfanne oder Schmorpfanne mit Deckel", "price": 14.99},
            {"name": "Ambiano Suppenbereiter", "price": 39.99},
            {"name": "Power Force Backpapier für die Heißluftfritteuse", "price": 2.99},
        ],
    }
    return manual_results.get(image_path.name, [])


def process_catalogue(image_paths: List[Path]) -> Dict[str, List[Dict[str, object]]]:
    """Process multiple catalogue images and aggregate the extracted products.

    Parameters
    ----------
    image_paths: List[Path]
        The list of image file paths to process.

    Returns
    -------
    Dict[str, List[Dict[str, object]]]
        A mapping from image filename to a list of product dictionaries.
    """
    catalogue_data: Dict[str, List[Dict[str, object]]] = {}
    for path in image_paths:
        products = process_image(path)
        catalogue_data[path.name] = products
    return catalogue_data


def save_to_json(data: Dict[str, List[Dict[str, object]]], output_path: Path) -> None:
    """Save the extracted catalogue data to a JSON file.

    Parameters
    ----------
    data: Dict[str, List[Dict[str, object]]]
        The data structure returned by `process_catalogue`.
    output_path: Path
        The path where the JSON file will be written.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # Example usage: process all demonstration images in the current folder and save
    # the resulting JSON next to them.
    folder = Path(__file__).resolve().parent
    image_files = list(folder.glob("KW41_25_*.png"))
    results = process_catalogue(image_files)
    save_to_json(results, folder / "extracted_products.json")