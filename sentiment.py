"""Predykcja sentymentu; model dostaje wyłącznie teksty recenzji."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from text_utils import clean_text

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models/sentiment.joblib"
LABELS = {0: "Negatywny", 1: "Pozytywny"}


def load_model(path: Path = MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError("Brak modelu. Wykonaj w terminalu: python train_model.py")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or not {"pipeline", "report", "excluded_hashes"} <= bundle.keys():
        raise ValueError("Niepoprawny plik modelu. Uruchom ponownie: python train_model.py")
    return bundle


def analyze_reviews(bundle: dict, reviews: list[dict]) -> pd.DataFrame:
    if not reviews:
        return pd.DataFrame()
    model = bundle["pipeline"]
    # Żadne inne pole (np. label/voted_up) nie trafia do predict_proba.
    texts = [clean_text(row["text"]) for row in reviews]
    probabilities = model.predict_proba(texts)
    classes = model.named_steps["classifier"].classes_
    positive_column = list(classes).index(1)
    predictions = classes[np.argmax(probabilities, axis=1)]
    result = pd.DataFrame(reviews).copy()
    result["prediction"] = predictions
    result["sentiment"] = result["prediction"].map(LABELS)
    result["positive_probability"] = probabilities[:, positive_column]
    result["steam_sentiment"] = result["label"].map(LABELS)
    result["agreement"] = result["prediction"] == result["label"]
    return result


def display_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    result["Data (UTC)"] = pd.to_datetime(frame["created_at"], utc=True).dt.strftime("%Y-%m-%d %H:%M")
    result["Tekst recenzji"] = frame["text"]
    result["Sentyment modelu"] = frame["sentiment"]
    result["P(pozytywny) [%]"] = (100 * frame["positive_probability"]).round(1)
    result["Ocena autora"] = frame["steam_sentiment"]
    result["Zgodność"] = frame["agreement"].map({True: "Tak", False: "Nie"})
    result["Źródło"] = frame["source_url"]
    return result


def export_csv(frame: pd.DataFrame) -> bytes:
    """CSV zawiera także pochodzenie danych i surowy wynik prawdopodobieństwa."""
    result = display_frame(frame)
    result["ID recenzji"] = frame["review_id"]
    result["App ID"] = frame["app_id"]
    result["Pobrano (UTC)"] = frame["fetched_at"]
    # Nie pozwalamy, by tekst recenzji został odczytany przez arkusz jako formuła.
    for column in result.select_dtypes(include=["object", "str"]).columns:
        result[column] = result[column].map(
            lambda value: "'" + value
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
            else value
        )
    return result.to_csv(index=False, sep=";").encode("utf-8-sig")
