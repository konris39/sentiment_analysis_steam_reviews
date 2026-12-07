"""Rzeczywisty test Internet → Steam API → model → wyniki. Wymaga Internetu."""

import argparse
import json
from pathlib import Path

from sentiment import analyze_reviews, export_csv, load_model
from steam_api import API_URL, SteamAPIError, fetch_reviews


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-id", type=int, default=1091500)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--csv", type=Path, help="Opcjonalny zapis wyników do CSV")
    args = parser.parse_args()
    bundle = load_model()
    try:
        reviews = fetch_reviews(args.app_id, args.count, excluded_hashes=bundle["excluded_hashes"])
    except (SteamAPIError, ValueError) as error:
        parser.exit(1, f"Błąd: {error}\n")
    if not reviews:
        parser.exit(1, "Brak nowych recenzji do analizy. Wybierz inną grę.\n")
    result = analyze_reviews(bundle, reviews)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        args.csv.write_bytes(export_csv(result))
    print(json.dumps({
        "status": "OK", "source": API_URL,
        "app_id": args.app_id, "fetched_at": reviews[0]["fetched_at"],
        "reviews": len(result),
        "positive": int((result["prediction"] == 1).sum()),
        "negative": int((result["prediction"] == 0).sum()),
        "agreement_with_steam": float(result["agreement"].mean()),
        "all_reviews_outside_training_and_test_data": all(
            row["text_hash"] not in bundle["excluded_hashes"] for row in reviews
        ),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
