import re
import logging

logger = logging.getLogger(__name__)

STOPWORDS = {"Aktion", "Highlight", "Limited", "Edition", "XXL", "UVP", "Preis", "Stück", "Packung"}
PRICE_PATTERN = re.compile(r"(\d+)[,.](\d{2})")

def extract_products(words: list[dict[str, str]]) -> list[dict[str, object]]:
    logger.info("Extracting products & prices...")
    products = []
    tokens = [w['text'] for w in words]
    logger.debug(f"Token count: {len(tokens)}")

    for i, token in enumerate(tokens):
        cleaned = token.replace("€", "").replace("*", "")
        match = PRICE_PATTERN.fullmatch(cleaned)
        if match:
            price = float(match.group(1) + "." + match.group(2))
            logger.debug(f"Price detected: {token} -> {price}")
            # collect product name left of price
            name_parts = []
            j = i - 1
            while j >= 0:
                prev = tokens[j]
                if PRICE_PATTERN.fullmatch(prev.replace("€", "")) or prev in STOPWORDS:
                    break
                name_parts.insert(0, prev)
                j -= 1
            name = " ".join(name_parts).strip()
            if name:
                products.append({"name": name, "price": price})
                logger.info(f"Matched product: '{name}' @ {price}")
            else:
                logger.warning(f"Price {price} found but no product name detected")
    logger.info(f"Extracted {len(products)} products")
    return products
