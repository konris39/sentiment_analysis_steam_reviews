from pathlib import Path

import pytest

from sentiment import load_model
from text_utils import text_hash

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def bundle():
    return load_model()


@pytest.fixture
def reviews():
    texts = [
        "An amazing game with great gameplay and a wonderful story. Highly recommended!",
        "Terrible game. Boring gameplay, constant crashes and bugs. A waste of money.",
        "I love this game, it is so much fun. Great experience and beautiful music.",
    ]
    return [{
        "review_id": str(100 + index),
        "app_id": 1091500,
        "text": text,
        "label": int(index != 1),
        "created_at": "2026-12-01T12:00:00+00:00",
        "fetched_at": "2026-12-05T12:00:00+00:00",
        "source_url": "https://store.steampowered.com/app/1091500/",
        "text_hash": text_hash(text),
    } for index, text in enumerate(texts)]
