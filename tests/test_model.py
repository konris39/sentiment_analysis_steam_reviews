import hashlib
import io

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score

from conftest import ROOT
from sentiment import analyze_reviews, export_csv
from text_utils import clean_text


def test_prediction_depends_on_text_and_not_author_recommendation(bundle, reviews):
    original = analyze_reviews(bundle, reviews)
    flipped = analyze_reviews(bundle, [{**row, "label": 1 - row["label"]} for row in reviews])
    np.testing.assert_array_equal(original["prediction"], flipped["prediction"])
    np.testing.assert_array_equal(original["positive_probability"], flipped["positive_probability"])
    assert original["agreement"].tolist() == (~flipped["agreement"]).tolist()
    assert original["prediction"].tolist() == [1, 0, 1]
    assert original["positive_probability"].between(0, 1).all()


def test_saved_split_has_no_shared_texts_or_reviews_and_unseen_game(bundle):
    frame = pd.read_csv(ROOT / "models/splits.csv", dtype={"review_id": str})
    assert frame["review_id"].is_unique
    assert frame["text_hash"].is_unique
    assert set(frame["text_hash"]) == bundle["excluded_hashes"]
    assert not (
        set(frame.loc[frame["split"] == "holdout", "app_id"])
        & set(frame.loc[frame["split"] != "holdout", "app_id"])
    )
    assert set(frame["split"]) == {"train", "test", "holdout"}
    report = bundle["report"]
    assert report["train_count"] == (frame["split"] == "train").sum()
    assert report["total_unique_reviews"] == len(frame)


def test_metrics_describe_actual_saved_model_and_dataset(bundle):
    path = ROOT / "data/reviews.csv.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == bundle["report"]["dataset_sha256"]
    data = pd.read_csv(path, dtype={"review_id": str})
    manifest = pd.read_csv(ROOT / "models/splits.csv", dtype={"review_id": str})
    joined = manifest.merge(data[["review_id", "text"]], on="review_id", validate="one_to_one")
    for split in ["test", "holdout"]:
        part = joined[joined["split"] == split]
        prediction = bundle["pipeline"].predict(part["text"].map(clean_text).tolist())
        metric = bundle["report"][split]
        assert accuracy_score(part["label"], prediction) == pytest.approx(metric["accuracy"])
        assert metric["accuracy"] > metric["majority_baseline_accuracy"]


def test_csv_exports_filtered_rows_provenance_and_safe_text(bundle, reviews):
    reviews[0]["text"] = '=HYPERLINK("https://example.com")'
    frame = analyze_reviews(bundle, reviews).iloc[:1]
    raw = export_csv(frame)
    assert raw.startswith(b"\xef\xbb\xbf")
    exported = pd.read_csv(io.BytesIO(raw), sep=";")
    assert len(exported) == 1
    assert exported.iloc[0]["Tekst recenzji"].startswith("'=")
    assert exported.iloc[0]["App ID"] == 1091500
    assert exported.iloc[0]["Pobrano (UTC)"] == reviews[0]["fetched_at"]
    assert "Sentyment modelu" in exported


def test_cleaning_preserves_negation():
    assert clean_text("[b]Not[/b] fun! <br> &amp; https://example.com") == "Not fun! &"
