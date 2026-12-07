"""Takie samo czyszczenie tekstu podczas treningu i predykcji."""

import hashlib
import html
import re


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\[/?[a-zA-Z][a-zA-Z0-9]*(?:=[^\]]*)?\]", " ", text)
    return " ".join(text.split())


def text_hash(text: str) -> str:
    return hashlib.sha256(clean_text(text).casefold().encode("utf-8")).hexdigest()
