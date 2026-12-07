from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from conftest import ROOT
from steam_api import SteamAPIError


def start_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()


def test_complete_flow_filters_and_each_click_fetches_again(monkeypatch, reviews, bundle):
    fetch = Mock(return_value=reviews)
    monkeypatch.setattr("steam_api.fetch_reviews", fetch)
    app = start_app()
    assert not app.exception
    fetch.assert_not_called()
    app.button(key="fetch").click().run()
    assert not app.exception
    assert app.metric[0].value == "3"
    assert len(app.dataframe[0].value) == 3
    assert fetch.call_args.kwargs["excluded_hashes"] == bundle["excluded_hashes"]
    app.selectbox(key="sentiment_filter").select("Negatywny").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 1
    assert fetch.call_count == 1
    app.button(key="fetch").click().run()
    assert not app.exception
    assert fetch.call_count == 2


def test_failure_clears_previous_result(monkeypatch, reviews):
    fetch = Mock(side_effect=[reviews, SteamAPIError("Test: brak połączenia")])
    monkeypatch.setattr("steam_api.fetch_reviews", fetch)
    app = start_app()
    app.button(key="fetch").click().run()
    assert not app.exception
    assert "Pobrane opinie" in [metric.label for metric in app.metric]
    app.button(key="fetch").click().run()
    assert not app.exception
    assert "Test: brak połączenia" in app.error[0].value
    assert "Pobrane opinie" not in [metric.label for metric in app.metric]


def test_custom_app_id_validation_and_empty_response(monkeypatch):
    fetch = Mock(return_value=[])
    monkeypatch.setattr("steam_api.fetch_reviews", fetch)
    app = start_app()
    app.selectbox(key="game").select("Własne App ID").run()
    app.text_input(key="app_id").input("to nie jest numer")
    app.button(key="fetch").click().run()
    assert not app.exception
    assert "App ID" in app.error[0].value
    fetch.assert_not_called()
    app.text_input(key="app_id").input("620")
    app.button(key="fetch").click().run()
    assert not app.exception
    assert "Brak nowych" in app.warning[0].value
    assert fetch.call_args.args[0] == 620
