"""Pobieranie prawdziwych angielskich recenzji przez publiczne API Steam."""

import json
import re
import time
from datetime import datetime, timezone

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from text_utils import clean_text, text_hash

API_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
REVIEW_TYPES = {"all": 0, "positive": 1, "negative": 2}


class SteamAPIError(RuntimeError):
    """Błąd źródła danych, który można bezpośrednio wyświetlić w GUI."""


def create_session() -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = "OpinionMonitor/1.0 (educational project)"
    retries = Retry(
        total=2,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=False,
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def _read_page(session: requests.Session, params: dict) -> dict:
    try:
        response = session.get(
            API_URL,
            params={"input_json": json.dumps(params)},
            timeout=(5, 25),
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise SteamAPIError(
            "Nie udało się pobrać recenzji ze Steam. Sprawdź Internet i App ID. "
            "Przy limicie zapytań (HTTP 429) odczekaj chwilę i spróbuj ponownie."
        ) from error
    try:
        payload = response.json()
    except ValueError as error:
        raise SteamAPIError("Steam zwrócił niepoprawny JSON. Spróbuj ponownie później.") from error
    page = payload.get("response") if isinstance(payload, dict) else None
    if not isinstance(page, dict) or not isinstance(page.get("reviews"), list):
        raise SteamAPIError("Steam zwrócił nieoczekiwany format danych.")
    return page


def _normalize_review(raw: dict, app_id: int, fetched_at: str) -> dict | None:
    if not isinstance(raw, dict):
        return None
    text = raw.get("review")
    review_id = str(raw.get("recommendationid", ""))
    label = raw.get("voted_up")
    timestamp = raw.get("timestamp_created")
    if (
        not isinstance(text, str)
        or not re.search(r"[a-zA-Z]", clean_text(text))
        or not review_id.isdigit()
        or not isinstance(label, bool)
        or not isinstance(timestamp, int)
        or raw.get("language") != "english"
    ):
        return None
    try:
        created_at = datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
    except (ValueError, OverflowError, OSError):
        return None
    author = raw.get("author")
    steam_id = str(author.get("steamid", "")) if isinstance(author, dict) else ""
    source_url = (
        f"https://steamcommunity.com/profiles/{steam_id}/recommended/{app_id}/"
        if steam_id.isdigit()
        else f"https://store.steampowered.com/app/{app_id}/#app_reviews_hash"
    )
    return {
        "review_id": review_id,
        "app_id": app_id,
        "text": text,
        "label": int(label),
        "created_at": created_at,
        "source_url": source_url,
        "text_hash": text_hash(text),
        "fetched_at": fetched_at,
    }


def fetch_reviews(
    app_id: int,
    count: int = 100,
    *,
    review_type: str = "all",
    excluded_hashes: set[str] | None = None,
    min_length: int = 1,
    session: requests.Session | None = None,
    pause: float = 0.3,
) -> list[dict]:
    """Pobierz do `count` unikalnych recenzji, od najnowszych.

    `review_type` służy wyłącznie do zebrania zbalansowanych danych treningowych.
    Aplikacja używa zawsze `all`, a etykieta Steam nie jest cechą modelu.
    Nie ma zastępowania błędu API lokalnymi tekstami.
    """
    if isinstance(app_id, bool) or not isinstance(app_id, int) or not 1 <= app_id <= 2**32 - 1:
        raise ValueError("App ID musi być dodatnią liczbą całkowitą (maks. 4294967295).")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 2000:
        raise ValueError("Liczba recenzji musi mieścić się w zakresie 1–2000.")
    if review_type not in REVIEW_TYPES:
        raise ValueError("Niepoprawny typ recenzji.")
    owned_session = session is None
    session = session if session is not None else create_session()
    fetched_at = datetime.now(timezone.utc).isoformat()
    collected = []
    seen_ids: set[str] = set()
    seen_hashes = set(excluded_hashes or ())
    cursor = "*"
    seen_cursors = {cursor}
    # Ograniczenie chroni przed niekończącą się paginacją, np. przy samych duplikatach.
    max_pages = (count + 99) // 100 + 15
    try:
        for page_number in range(max_pages):
            if page_number:
                time.sleep(pause)
            page = _read_page(session, {
                "appid": app_id,
                "filter": 1,  # Recent w aktualnym API.
                "languages": ["english"],
                "review_type": REVIEW_TYPES[review_type],
                "purchase_type": 1,  # Wszystkie sposoby zakupu.
                "num_per_page": 100,
                "cursor": cursor,
            })
            raw_reviews = page["reviews"]
            if not raw_reviews:
                break
            for raw in raw_reviews:
                row = _normalize_review(raw, app_id, fetched_at)
                if row is None or len(clean_text(row["text"])) < min_length:
                    continue
                if review_type != "all" and row["label"] != int(review_type == "positive"):
                    continue
                if row["review_id"] in seen_ids or row["text_hash"] in seen_hashes:
                    continue
                seen_ids.add(row["review_id"])
                seen_hashes.add(row["text_hash"])
                collected.append(row)
                if len(collected) == count:
                    return collected
            next_cursor = page.get("cursor")
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                break
            cursor = next_cursor
            seen_cursors.add(cursor)
    finally:
        if owned_session:
            session.close()
    return collected
