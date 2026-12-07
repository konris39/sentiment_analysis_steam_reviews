"""Uruchom: python -m streamlit run app.py"""

import pandas as pd
import streamlit as st

from sentiment import MODEL_PATH, analyze_reviews, display_frame, export_csv, load_model
from steam_api import SteamAPIError, fetch_reviews

GAMES = {
    "Cyberpunk 2077": 1091500,
    "Baldur's Gate 3": 1086940,
    "Helldivers 2": 553850,
    "Starfield": 1716740,
    "The Witcher 3": 292030,
    "Stardew Valley": 413150,
    "Portal 2": 620,
}
CUSTOM_GAME = "Własne App ID"

st.set_page_config(page_title="Monitor opinii", page_icon=":material/analytics:", layout="wide")


@st.cache_resource
def cached_model(modified_ns: int) -> dict:
    # Zmiana pliku modelu unieważnia cache po ponownym treningu.
    return load_model()


def show_model(report: dict) -> None:
    st.subheader("Od tekstu do sentymentu")
    st.code("Recenzja ze Steam → czyszczenie → TF-IDF → regresja logistyczna → sentyment", language=None)
    st.write(
        "TF-IDF zamienia słowa i pary słów na liczby. Regresja logistyczna uczy się, "
        "które z nich wskazują na pozytywną lub negatywną opinię. "
        "Przy analizie model otrzymuje wyłącznie tekst recenzji."
    )
    st.write(
        "Do treningu użyto angielskich recenzji gier z API Steam. Etykietą treningową "
        "jest rekomendacja autora: polecam (1) lub nie polecam (0). "
        "To przybliżenie sentymentu — ironia i mieszane opinie mogą być trudne."
    )
    columns = st.columns(3)
    columns[0].metric("Recenzje w treningu", f"{report['train_count']:,}".replace(",", " "))
    columns[1].metric("Accuracy • test 20%", f"{report['test']['accuracy']:.1%}")
    columns[2].metric("Accuracy • osobna gra", f"{report['holdout']['accuracy']:.1%}")
    st.caption(
        f"Test 20%: {report['test']['count']} recenzji odłożonych przed treningiem; "
        f"macro F1 = {report['test']['macro_f1']:.3f}. "
        f"Osobna gra: {', '.join(report['holdout_games'])}, "
        f"{report['holdout']['count']} recenzji; macro F1 = {report['holdout']['macro_f1']:.3f}. "
        "Wyniki odnoszą się do zapisanych zbiorów, a nie do każdej przyszłej opinii."
    )
    st.write("**Gry w danych rozwojowych:** " + ", ".join(report["training_games"]))
    st.write(
        "Model dopasowano do 80% danych rozwojowych. Pozostałe 20% i cała osobna gra "
        "służą tylko do testowania. Duplikaty tekstów usunięto przed podziałem. "
        "Przy pobieraniu w GUI pomijamy teksty ze wszystkich tych zbiorów."
    )
    left, right = st.columns(2)
    with left:
        st.markdown("**Przykładowe cechy wskazujące na pozytywną opinię**")
        st.write(", ".join(report["positive_features"]))
    with right:
        st.markdown("**Przykładowe cechy wskazujące na negatywną opinię**")
        st.write(", ".join(report["negative_features"]))
    with st.expander("Macierz pomyłek i dane techniczne"):
        st.caption("Wiersze: ocena autora. Kolumny: przewidywanie modelu. Zbiór testowy 20%.")
        st.dataframe(pd.DataFrame(
            report["test"]["confusion_matrix"],
            index=["Negatywna (autor)", "Pozytywna (autor)"],
            columns=["Negatywna (model)", "Pozytywna (model)"],
        ), width="stretch")
        st.write(f"Trening (UTC): {report['trained_at']}")
        st.write(f"Liczba cech TF-IDF: {report['vocabulary_size']}")
        st.caption("Pełny raport: models/metrics.json. Podział danych: models/splits.csv.")
    st.link_button("Dokumentacja API Steam", "https://partner.steamgames.com/doc/webapi/IUserReviewsService")


def show_results(analysis: dict) -> None:
    frame = analysis["frame"]
    st.subheader(analysis["game"])
    st.caption(
        f"App ID: {analysis['app_id']} · Źródło: API Steam · Język: angielski · "
        f"Pobrano (UTC): {analysis['fetched_at']}"
    )
    if len(frame) < analysis["requested_count"]:
        st.warning(
            f"Znaleziono {len(frame)} z {analysis['requested_count']} żądanych opinii. "
            "Steam może mieć mniej dostępnych angielskich recenzji. Pomijamy duplikaty "
            "i teksty ze zbiorów treningowych oraz testowych; liczba stron zapytań jest ograniczona."
        )
    positives = int((frame["prediction"] == 1).sum())
    negatives = len(frame) - positives
    columns = st.columns(4)
    columns[0].metric("Pobrane opinie", len(frame))
    columns[1].metric("Pozytywne • model", positives)
    columns[2].metric("Negatywne • model", negatives)
    columns[3].metric("Zgodność z oceną autora", f"{frame['agreement'].mean():.1%}")
    chart, description = st.columns([3, 2])
    with chart:
        st.bar_chart(pd.DataFrame({
            "Sentyment": ["Pozytywny", "Negatywny"],
            "Liczba opinii": [positives, negatives],
        }), x="Sentyment", y="Liczba opinii", color="#2563eb", height=240)
    with description:
        st.markdown("**Co pokazują wyniki?**")
        st.write(f"Model uznał **{positives / len(frame):.1%}** pobranych opinii za pozytywne.")
        st.write(
            "Zgodność porównuje wynik analizy tekstu z rekomendacją autora na Steam. "
            "Obliczamy ją dla tej próbki; jej rozkład klas może być nierówny."
        )
        st.caption(
            "P(pozytywny) to oszacowanie modelu. Wynik bliski 50% wskazuje na "
            "niejednoznaczną decyzję. Nie jest to gwarantowana pewność poprawnej odpowiedzi."
        )
    st.divider()
    first, second = st.columns([2, 3])
    with first:
        sentiment_filter = st.selectbox(
            "Filtr sentymentu", ["Wszystkie", "Pozytywny", "Negatywny"], key="sentiment_filter",
        )
    with second:
        only_disagreements = st.checkbox("Pokaż tylko rozbieżności z oceną autora", key="disagreements")
    filtered = frame
    if sentiment_filter != "Wszystkie":
        filtered = filtered[filtered["sentiment"] == sentiment_filter]
    if only_disagreements:
        filtered = filtered[~filtered["agreement"]]
    st.caption(f"Widoczne opinie: {len(filtered)} / {len(frame)}")
    st.dataframe(
        display_frame(filtered), hide_index=True, width="stretch", height=350,
        column_config={
            "Tekst recenzji": st.column_config.TextColumn(width="large"),
            "P(pozytywny) [%]": st.column_config.NumberColumn(format="%.1f %%"),
            "Źródło": st.column_config.LinkColumn(display_text="Otwórz recenzję"),
        },
    )
    st.download_button(
        "Pobierz widoczne wyniki (CSV)", data=export_csv(filtered),
        file_name=f"opinie_{analysis['app_id']}.csv", mime="text/csv", key="csv",
    )
    if not filtered.empty:
        with st.expander("Przeczytaj pełną recenzję", expanded=True):
            chosen = st.selectbox(
                "Wybierz recenzję", options=filtered.index.tolist(), key="review_detail",
                format_func=lambda index: (
                    f"{filtered.loc[index, 'sentiment']} | "
                    + " ".join(filtered.loc[index, "text"].split())[:100]
                ),
            )
            row = filtered.loc[chosen]
            st.text(row["text"])
            st.caption(
                f"Model: {row['sentiment']} · Autor: {row['steam_sentiment']} · "
                f"P(pozytywny): {row['positive_probability']:.1%} · ID recenzji: {row['review_id']}"
            )
            st.link_button("Otwórz oryginał na Steam", row["source_url"])
    else:
        st.info("Brak recenzji pasujących do wybranego filtra.")


def main() -> None:
    st.title("Monitor opinii")
    st.caption("Analiza sentymentu recenzji gier ze Steam")
    try:
        bundle = cached_model(MODEL_PATH.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Nie można wczytać modelu: {error}")
        st.code("python train_model.py", language="bash")
        st.stop()
    report = bundle["report"]
    if (
        "analysis" in st.session_state
        and st.session_state["analysis"]["model_trained_at"] != report["trained_at"]
    ):
        del st.session_state["analysis"]
    with st.sidebar:
        st.header("Pobierz opinie")
        selected_game = st.selectbox("Gra", [*GAMES, CUSTOM_GAME], key="game")
        with st.form("fetch_form"):
            custom_app_id = (
                st.text_input("App ID gry", value="1091500", key="app_id")
                if selected_game == CUSTOM_GAME else None
            )
            count = st.select_slider("Liczba opinii", options=[20, 50, 100, 200, 300, 500], value=100, key="count")
            submitted = st.form_submit_button("Pobierz i analizuj", type="primary", width="stretch", key="fetch")
        st.caption(
            "Pobieramy najnowsze dostępne angielskie recenzje bez wybierania ich oceny. "
            "Każde kliknięcie wykonuje nowe zapytanie do Internetu."
        )
        st.info("GUI jest po polsku. Model analizuje teksty w języku angielskim.")
        with st.expander("Gdzie znaleźć App ID?"):
            st.write("To liczba w adresie gry, np. store.steampowered.com/app/1091500/ → 1091500.")
            st.write("Nie potrzebujesz konta Steam ani klucza API.")

    if submitted:
        st.session_state.pop("analysis", None)
        try:
            if selected_game == CUSTOM_GAME:
                value = (custom_app_id or "").strip()
                if not value.isascii() or not value.isdigit() or len(value) > 10:
                    raise ValueError("Podaj prawidłowe App ID: dodatnią liczbę całkowitą.")
                app_id = int(value)
                game_name = f"Gra Steam · App ID {app_id}"
            else:
                app_id, game_name = GAMES[selected_game], selected_game
            with st.spinner("Pobieranie recenzji i analiza sentymentu…"):
                reviews = fetch_reviews(app_id, count, excluded_hashes=bundle["excluded_hashes"])
                frame = analyze_reviews(bundle, reviews)
            if frame.empty:
                st.warning(
                    "Brak nowych angielskich recenzji do analizy. Sprawdź App ID lub wybierz inną grę. "
                    "Teksty obecne w treningu i testach są pomijane."
                )
            else:
                st.session_state["analysis"] = {
                    "frame": frame, "app_id": app_id, "game": game_name,
                    "requested_count": count, "fetched_at": reviews[0]["fetched_at"],
                    "model_trained_at": report["trained_at"],
                }
        except (SteamAPIError, ValueError) as error:
            st.error(str(error))

    analysis_tab, model_tab = st.tabs(["Analiza opinii", "Jak działa model"])
    with analysis_tab:
        if "analysis" in st.session_state:
            show_results(st.session_state["analysis"])
        else:
            st.subheader("Analiza recenzji")
            st.write("Wybierz grę w panelu po lewej i kliknij **Pobierz i analizuj**.")
            for column, title, description in zip(st.columns(3),
                ["1. Pobranie", "2. Analiza", "3. Wyniki"],
                ["Pobranie recenzji z API Steam.",
                 "Model ocenia tekst: pozytywny lub negatywny.",
                 "Wykres, tabela, podgląd recenzji i eksport CSV."],
            ):
                with column:
                    with st.container(border=True):
                        st.markdown(f"**{title}**")
                        st.write(description)
    with model_tab:
        show_model(report)


if __name__ == "__main__":
    main()
