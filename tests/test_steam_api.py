import json
from unittest.mock import Mock

import pytest
import requests

from steam_api import API_URL, SteamAPIError, fetch_reviews
from text_utils import text_hash


def raw_review(review_id, text="A very good game with a great story.", **changes):
    return {
        "recommendationid": str(review_id), "review": text, "voted_up": True,
        "timestamp_created": 1796126400, "language": "english", **changes,
    }


def session_with_pages(*pages):
    session = Mock(spec=requests.Session)
    responses = []
    for page in pages:
        response = Mock()
        response.json.return_value = page
        responses.append(response)
    session.get.side_effect = responses
    return session


def test_pagination_deduplication_and_exclusion():
    excluded = "Already used for training, so this must not be predicted."
    first = raw_review(1)
    second = raw_review(2, "A different opinion about the game.")
    session = session_with_pages(
        {"response": {"reviews": [raw_review(9, excluded), first], "cursor": "next+/="}},
        {"response": {"reviews": [first, raw_review(99, first["review"].upper()), second], "cursor": "end"}},
    )
    rows = fetch_reviews(620, 2, session=session, excluded_hashes={text_hash(excluded)}, pause=0)
    assert [row["review_id"] for row in rows] == ["1", "2"]
    assert session.get.call_count == 2
    args, kwargs = session.get.call_args_list[1]
    assert args == (API_URL,)
    params = json.loads(kwargs["params"]["input_json"])
    assert params["cursor"] == "next+/="
    assert params["languages"] == ["english"]
    assert params["review_type"] == 0
    assert "key" not in params
    assert all(row["app_id"] == 620 and row["fetched_at"] for row in rows)


def test_api_can_return_fewer_reviews_and_repeated_cursor_does_not_loop():
    session = session_with_pages({"response": {"reviews": [raw_review(1)], "cursor": "*"}})
    assert len(fetch_reviews(620, 100, session=session, pause=0)) == 1
    assert session.get.call_count == 1


def test_empty_reviews_are_valid_for_nonexistent_game():
    session = session_with_pages({"response": {"reviews": []}})
    assert fetch_reviews(4294967295, session=session) == []


def test_invalid_rows_and_wrong_labels_do_not_enter_training():
    session = session_with_pages({"response": {"reviews": [
        raw_review(1, voted_up=False),
        raw_review(2, "   "),
        raw_review(3, language="polish"),
        raw_review(4, voted_up="false"),
        raw_review(5, timestamp_created="yesterday"),
        raw_review(6, "A real positive English review."),
    ], "cursor": "*"}})
    rows = fetch_reviews(620, 1, review_type="positive", session=session)
    assert [row["review_id"] for row in rows] == ["6"]
    assert rows[0]["label"] == 1


@pytest.mark.parametrize("app_id", [0, -1, "620", True, 2**32])
def test_invalid_app_id_never_makes_request(app_id):
    session = Mock(spec=requests.Session)
    with pytest.raises(ValueError):
        fetch_reviews(app_id, session=session)
    session.get.assert_not_called()


def test_failure_during_pagination_does_not_return_partial_success():
    response = Mock()
    response.json.return_value = {"response": {"reviews": [raw_review(1)], "cursor": "next"}}
    session = Mock(spec=requests.Session)
    session.get.side_effect = [response, requests.Timeout("connection failed")]
    with pytest.raises(SteamAPIError, match="Internet"):
        fetch_reviews(620, 100, session=session, pause=0)


@pytest.mark.parametrize("payload", [{"success": 0}, {"response": {"reviews": "invalid"}}, []])
def test_unexpected_api_schema_is_reported(payload):
    session = session_with_pages(payload)
    with pytest.raises(SteamAPIError, match="format"):
        fetch_reviews(620, session=session)


def test_invalid_json_is_reported():
    session = Mock(spec=requests.Session)
    session.get.return_value.json.side_effect = ValueError("bad JSON")
    with pytest.raises(SteamAPIError, match="JSON"):
        fetch_reviews(620, session=session)
