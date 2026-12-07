"""Opcjonalne ponowne zebranie danych treningowych i niezależnego testu."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from steam_api import API_URL, SteamAPIError, create_session, fetch_reviews

ROOT = Path(__file__).resolve().parent
TRAIN_GAMES = {
    292030: "The Witcher 3",
    377160: "Fallout 4",
    275850: "No Man's Sky",
    413150: "Stardew Valley",
    1145360: "Hades",
    105600: "Terraria",
}
HOLDOUT_GAMES = {1086940: "Baldur's Gate 3"}


def collect(per_class: int, output: Path) -> None:
    rows = []
    seen_hashes: set[str] = set()
    with create_session() as session:
        for split, games in [("development", TRAIN_GAMES), ("holdout", HOLDOUT_GAMES)]:
            for app_id, game in games.items():
                for review_type in ["positive", "negative"]:
                    print(f"Pobieranie: {game}, {review_type}, do {per_class} recenzji...", flush=True)
                    batch = fetch_reviews(
                        app_id, per_class, review_type=review_type,
                        min_length=30, excluded_hashes=seen_hashes, session=session,
                    )
                    if len(batch) < per_class:
                        raise SteamAPIError(
                            f"Za mało danych dla {game}/{review_type}: {len(batch)}/{per_class}. "
                            "Spróbuj mniejszego --per-class. Poprzedni plik danych pozostaje bez zmian."
                        )
                    for row in batch:
                        row.update(game=game, split=split)
                        seen_hashes.add(row["text_hash"])
                    rows.extend(batch)
                    print(f"  OK: {len(batch)}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False, compression="infer")
    metadata = {
        "source": API_URL,
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "language": "english",
        "per_class_per_game": per_class,
        "rows": len(frame),
        "training_games": TRAIN_GAMES,
        "holdout_games": HOLDOUT_GAMES,
        "labels": {"0": "Steam: nie polecam", "1": "Steam: polecam"},
        "filters": {"sort": "recent", "purchase_type": "all", "min_characters": 30},
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Zapisano {len(frame)} recenzji do {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=400, help="Liczba recenzji każdej klasy na grę")
    parser.add_argument("--output", type=Path, default=ROOT / "data/reviews.csv.gz")
    args = parser.parse_args()
    if not 20 <= args.per_class <= 2000:
        parser.error("--per-class musi mieścić się w zakresie 20–2000")
    try:
        collect(args.per_class, args.output)
    except (SteamAPIError, ValueError) as error:
        parser.exit(1, f"Błąd: {error}\n")
