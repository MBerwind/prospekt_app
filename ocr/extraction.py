# extraction.py
import re

# Liste von Wörtern, die nicht als Produktnamen taugen
STOPWORDS = {"Aktion", "Highlight", "Limited", "Edition", "XXL", "UVP", "Preis", "Stück", "Packung"}

def extract_products(words: list[dict[str, str]]) -> list[dict[str, object]]:
    """
    Durchsucht eine Liste von OCR-Wörtern, um Preis-Produkt-Paare zu finden.
    Gibt eine Liste von Diktaten mit 'name' und 'price' zurück.
    """
    products = []
    price_pattern = re.compile(r"(\\d+)[,.](\\d{2})")  # erkennt z. B. 14,99 oder 6.99
    tokens = [w['text'] for w in words]
    for i, token in enumerate(tokens):
        match = price_pattern.fullmatch(token.replace("€","").replace("*",""))
        if match:
            price = float(match.group(1) + "." + match.group(2))
            # nach links gehen, um den Produktnamen zu finden
            name_parts = []
            j = i - 1
            while j >= 0:
                prev = tokens[j]
                # stoppe bei nächstem Preis oder Stoppwort
                if price_pattern.fullmatch(prev.replace("€","")) or prev in STOPWORDS:
                    break
                # ans Ende der Liste anhängen (weil wir rückwärts laufen)
                name_parts.insert(0, prev)
                j -= 1
            name = " ".join(name_parts).strip()
            if name:
                products.append({"name": name, "price": price})
    return products
