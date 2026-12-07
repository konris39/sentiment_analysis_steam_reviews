"""Trening lekkiego klasyfikatora TF-IDF + regresja logistyczna."""

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from steam_api import API_URL
from text_utils import clean_text, text_hash

ROOT = Path(__file__).resolve().parent


def evaluate(model: Pipeline, frame: pd.DataFrame) -> dict:
    expected = frame["label"].astype(int).to_numpy()
    predicted = model.predict(frame["text"].map(clean_text).tolist())
    return {
        "count": len(frame),
        "accuracy": float(accuracy_score(expected, predicted)),
        "macro_f1": float(f1_score(expected, predicted, average="macro", zero_division=0)),
        "majority_baseline_accuracy": float(frame["label"].value_counts(normalize=True).max()),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            expected, predicted, labels=[0, 1], target_names=["negative", "positive"],
            output_dict=True, zero_division=0,
        ),
    }


def train(data_path: Path, output_dir: Path) -> dict:
    if not data_path.exists():
        raise ValueError("Brak danych. Najpierw wykonaj: python collect_data.py")
    frame = pd.read_csv(data_path, dtype={"review_id": str, "text": str})
    required = {"text", "label", "split", "app_id", "review_id", "game"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Brak kolumn danych: {sorted(required - set(frame.columns))}")
    frame = frame.dropna(subset=["text", "label"]).copy()
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Etykiety muszą być liczbami 0 i 1.")
    if not frame["split"].isin(["development", "holdout"]).all():
        raise ValueError("Kolumna split może zawierać tylko development i holdout.")
    frame["text_hash"] = frame["text"].map(text_hash)
    frame = frame[frame["text"].map(clean_text).str.len() >= 30]
    # Usuwamy sprzeczne etykiety, potem duplikaty PRZED podziałem danych.
    conflicts = frame.groupby("text_hash")["label"].nunique()
    frame = frame[~frame["text_hash"].isin(conflicts[conflicts > 1].index)]
    frame = frame.drop_duplicates("review_id").drop_duplicates("text_hash")
    development = frame[frame["split"] == "development"]
    holdout = frame[frame["split"] == "holdout"]
    if len(development) < 40 or len(holdout) < 10:
        raise ValueError("Za mało danych treningowych lub danych niezależnego testu.")
    if development["label"].nunique() != 2 or holdout["label"].nunique() != 2:
        raise ValueError("Każdy zbiór musi zawierać obie klasy.")
    if set(development["app_id"]) & set(holdout["app_id"]):
        raise ValueError("Gra z niezależnego testu nie może wystąpić w treningu.")
    train_frame, test_frame = train_test_split(
        development, test_size=0.2, random_state=42, stratify=development["label"],
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
            min_df=2, max_features=40000, sublinear_tf=True,
            # Zachowujemy słowa typu "not", bo zmieniają sentyment.
        )),
        ("classifier", LogisticRegression(C=4.0, max_iter=1000, random_state=42)),
    ])
    print(f"Trening: {len(train_frame)} recenzji...", flush=True)
    model.fit(train_frame["text"].map(clean_text).tolist(), train_frame["label"].astype(int))
    vectorizer = model.named_steps["tfidf"]
    weights = model.named_steps["classifier"].coef_[0]
    words = vectorizer.get_feature_names_out()
    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "source": API_URL,
        "language": "english",
        "algorithm": "TF-IDF (słowa i pary słów) + regresja logistyczna",
        "random_state": 42,
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "total_unique_reviews": len(frame),
        "train_count": len(train_frame),
        "train_classes": {str(k): int(v) for k, v in train_frame["label"].value_counts().items()},
        "training_games": sorted(development["game"].unique().tolist()),
        "holdout_games": sorted(holdout["game"].unique().tolist()),
        "vocabulary_size": len(words),
        "test": evaluate(model, test_frame),
        "holdout": evaluate(model, holdout),
        "positive_features": words[weights.argsort()[-12:][::-1]].tolist(),
        "negative_features": words[weights.argsort()[:12]].tolist(),
        "label_definition": "0 = autor nie poleca gry, 1 = autor poleca grę (voted_up ze Steam)",
    }
    bundle = {
        "pipeline": model,
        "report": report,
        "excluded_hashes": set(frame["text_hash"]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_dir / "sentiment.joblib", compress=3)
    (output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Manifest pozwala sprawdzić, które rekordy były w każdym z trzech zbiorów.
    splits = []
    for split_name, part in [("train", train_frame), ("test", test_frame), ("holdout", holdout)]:
        part = part[["review_id", "text_hash", "app_id", "label"]].copy()
        part["split"] = split_name
        splits.append(part)
    pd.concat(splits).to_csv(output_dir / "splits.csv", index=False)
    print(f"Test 20%: accuracy={report['test']['accuracy']:.1%}, macro F1={report['test']['macro_f1']:.3f}")
    print(f"Osobna gra: accuracy={report['holdout']['accuracy']:.1%}, macro F1={report['holdout']['macro_f1']:.3f}")
    print(f"Zapisano model i raport w: {output_dir}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/reviews.csv.gz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    try:
        train(args.data, args.output_dir)
    except ValueError as error:
        parser.exit(1, f"Błąd: {error}\n")
