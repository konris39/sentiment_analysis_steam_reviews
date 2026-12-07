# Monitor opinii

Aplikacja w Pythonie do analizy sentymentu angielskich recenzji gier ze Steam. Pobiera dane przez publiczne API i prezentuje wyniki w interfejsie Streamlit.

Repozytorium zawiera zbiór danych i wytrenowany model. Pobieranie nowych recenzji wymaga połączenia z Internetem; konto Steam i klucz API nie są potrzebne.

## 1. Uruchomienie

Wymagany jest Python 3.12. Polecenia należy wykonywać w katalogu projektu:

```bash
./uruchom.sh
```

Otwórz **http://localhost:8501**. Wybierz grę i kliknij **Pobierz i analizuj**. Zatrzymanie aplikacji: `Ctrl+C` w terminalu.

Skrypt tworzy środowisko `.venv`, jeśli go brakuje, i instaluje wymagane biblioteki. Korzysta z gotowego modelu. Jeśli model został usunięty, odtwarza go z dołączonego zbioru danych.

W środowisku z zainstalowanymi zależnościami można uruchomić aplikację bezpośrednio:

```bash
.venv/bin/python -m streamlit run app.py
```

Jeżeli port 8501 jest zajęty:

```bash
./uruchom.sh --server.port 8502
```

Wtedy otwórz `http://localhost:8502`.

### Instalacja po przeniesieniu projektu

Użyj **Pythona 3.12** — na tej wersji projekt został sprawdzony. Kopiuj kod, katalogi `models`, `data` i `.streamlit`; środowisko `.venv` utwórz na nowym komputerze.

Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Windows, PowerShell w katalogu projektu:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Jeśli Linux zgłasza brak modułu `venv`, zainstaluj pakiet `python3-venv` dla używanej wersji Pythona i ponów tworzenie środowiska.

## 2. Prosty schemat działania

```mermaid
flowchart LR
    A[Wybór gry w GUI] --> B[Zapytanie do API Steam]
    B --> C[Angielskie teksty recenzji]
    C --> D[Czyszczenie tekstu]
    D --> E[TF-IDF: tekst na liczby]
    E --> F[Regresja logistyczna]
    F --> G[Sentyment pozytywny / negatywny]
    G --> H[Wykres + tabela + CSV]
```

Trening wykonuje się osobno:

```text
Recenzje ze Steam + rekomendacje autorów
              ↓
Usunięcie duplikatów i podział danych
              ↓
Uczenie TF-IDF i regresji logistycznej
              ↓
Ocena na odłożonych danych i osobnej grze
              ↓
Zapis modelu → wykorzystanie w GUI
```

**TF-IDF** zamienia słowa i pary słów na liczby opisujące ich znaczenie w zbiorze. **Regresja logistyczna** uczy się związku tych cech z etykietą pozytywną lub negatywną. Trening i predykcja działają lokalnie na procesorze.

## 3. Co można pokazać w aplikacji

- Pobieranie od 20 do 500 najnowszych dostępnych angielskich recenzji wybranej gry.
- Własne App ID, czyli numer z adresu sklepu Steam, np. `/app/1091500/`.
- Liczbę opinii pozytywnych i negatywnych oraz wykres.
- Tabelę: tekst, sentyment modelu, wynik P(pozytywny), ocena autora i link do oryginału.
- Filtrowanie opinii według sentymentu oraz wyświetlenie rozbieżności z oceną autora.
- Podgląd pełnego tekstu recenzji i eksport widocznych wyników do CSV.
- Zakładkę **Jak działa model** z wynikami testów, macierzą pomyłek i przykładowymi cechami.

Każde kliknięcie **Pobierz i analizuj** wysyła nowe zapytanie do API. Wyniki pozostają w pamięci bieżącej sesji do następnego pobrania. Po odświeżeniu strony należy pobrać opinie ponownie. Jest to monitorowanie na żądanie; aplikacja nie uruchamia ciągłego pobierania w tle ani nie przechowuje historii sesji.

## 4. Źródło danych i spełnienie wymagań

Aplikacja korzysta z publicznego endpointu recenzji użytkowników:

```text
GET https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/
```

Parametry trafiają do `input_json`: angielski język, sortowanie od najnowszych, wszystkie sposoby zakupu i paginacja kursorem. Jedna strona API ma maksymalnie 100 recenzji. Kod obsługuje timeouty, ponowienia zapytań i błąd limitu HTTP 429. Dokumentacja: [Steam — IUserReviewsService](https://partner.steamgames.com/doc/webapi/IUserReviewsService).

| Wymaganie zadania | Realizacja |
| --- | --- |
| Teksty z Internetu | Zapytania HTTP do API Steam, odpowiedzi JSON |
| Predykcje na danych z Internetu | Przycisk GUI zawsze pobiera recenzje z API; brak lokalnego trybu zastępczego |
| Pozytywny / negatywny sentyment | Własny model TF-IDF + regresja logistyczna |
| Prosty graficzny interfejs | Streamlit, działający lokalnie w przeglądarce |
| Spójność danych treningowych i predykcyjnych | Angielskie recenzje gier z tego samego API i identyczne czyszczenie tekstu |

**Ocena ze Steam nie jest predykcją aplikacji.** Pole `voted_up` służy do utworzenia etykiet w treningu i do późniejszego porównania. Funkcja `analyze_reviews()` przekazuje do modelu tylko tekst. Zmiana rekomendacji autora przy niezmienionym tekście nie zmienia predykcji — sprawdza to test.

GUI pomija teksty znane ze zbiorów treningowych i testowych, korzystając z ich skrótów SHA-256 po normalizacji. Dzięki temu prezentacja nie analizuje ponownie tych samych tekstów, na których oceniano model. Przy mało popularnej grze, duplikatach lub dużej liczbie wykluczeń może pojawić się mniej wyników niż zamówiono; GUI pokazuje wtedy komunikat. Liczba pobieranych stron jest ograniczona.

## 5. Dane treningowe i wynik modelu

Zebrano **5600 unikalnych recenzji**, po 400 pozytywnych i 400 negatywnych na grę. Etykieta `1` oznacza „autor poleca”, `0` — „autor nie poleca”. Rekomendacja jest praktycznym przybliżeniem sentymentu tekstu.

Gry w danych rozwojowych: The Witcher 3, Fallout 4, No Man's Sky, Stardew Valley, Hades i Terraria. Osobny test: Baldur's Gate 3. Domyślna gra w GUI, Cyberpunk 2077, nie występuje w tych zbiorach.

| Zbiór | Liczba recenzji | Zastosowanie |
| --- | ---: | --- |
| Trening: 80% danych z sześciu gier | 3840 | Dopasowanie TF-IDF i klasyfikatora |
| Test: pozostałe 20% tych samych sześciu gier | 960 | Pomiar jakości, bez uczenia |
| Niezależny test na osobnej grze | 800 | Sprawdzenie przeniesienia na inną grę, bez uczenia |

Podział 80/20 jest stratyfikowany i ma `random_state=42`. Każdy zbiór zawiera po tyle samo opinii obu klas. Duplikaty tekstów są usuwane **przed podziałem**, a słownik TF-IDF jest uczony wyłącznie na treningu. Model nie jest później dopasowywany do żadnego testu.

Wyniki dostarczonego modelu:

| Pomiar | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Test 20% — 960 recenzji | 87,29% | 0,873 |
| Osobna gra — 800 recenzji | 86,25% | 0,862 |
| Przewidywanie zawsze jednej klasy | 50% | — |

**Accuracy** to odsetek poprawnych przewidywań. **Macro F1** łączy precyzję i czułość, nadając obu klasom równą wagę. Szczegóły są w `models/metrics.json`; identyfikatory rekordów i podziały w `models/splits.csv`. Wyniki dotyczą zapisanego zbioru z 5 grudnia 2026 r.; ponowne pobranie danych może dać inne wartości.

To klasyfikacja dwuklasowa: opinie neutralne i mieszane także otrzymają jedną z dwóch etykiet. Ironia, memy, krótkie teksty i rekomendacje sprzeczne z treścią mogą powodować błędy. Wynik P(pozytywny) to oszacowanie modelu, nie gwarancja poprawności. „Zgodność z oceną autora” w GUI dotyczy właśnie pobranej próbki, która może mieć nierówne proporcje klas; nie zastępuje testu na odłożonych danych.

## 6. Przykładowa analiza

1. Wybierz **Cyberpunk 2077**, ustaw **100 opinii** i kliknij **Pobierz i analizuj**.
2. Sprawdź podsumowanie, wykres i tabelę. Filtr **Negatywny** ogranicza widok do negatywnych predykcji, a filtr rozbieżności pokazuje różnice względem rekomendacji autorów.
3. Otwórz pełny tekst recenzji lub wyeksportuj widoczne wyniki do CSV. Zakładka **Jak działa model** zawiera opis treningu i metryki.

## 7. Ponowny trening i testy

**Nie są potrzebne do zwykłego uruchomienia.** Poniższe polecenia wykonuj Pythonem z `.venv` (na Windows użyj `.\.venv\Scripts\python.exe`).

Trening na dołączonym zbiorze, bez pobierania danych z Internetu:

```bash
.venv/bin/python train_model.py
```

Opcjonalnie ponownie pobierz zbiór, a potem wytrenuj model. Te polecenia nadpisują dane i model:

```bash
.venv/bin/python collect_data.py
.venv/bin/python train_model.py
```

Zbieranie danych wymaga kilkudziesięciu zapytań. Jeśli chcesz mniejszy zbiór: `collect_data.py --per-class 100`. Skrypt zbierający zapisuje dane dopiero po uzyskaniu całego zestawu; po błędzie API poprzedni plik danych pozostaje bez zmian. Po zmianie danych wykonaj trening, aby model i raport odnosiły się do nowego zbioru.

Testy automatyczne, niewymagające połączenia z API:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

Sprawdzają paginację, duplikaty, pomijanie danych treningowych, błędy API, rozdzielenie zbiorów, zgodność raportu z modelem, niezależność predykcji od oceny autora, GUI i eksport CSV.

Rzeczywisty test od pobrania z Internetu do predykcji:

```bash
.venv/bin/python smoke_test.py --count 100
```

Opcjonalny zapis wyników tego testu:

```bash
.venv/bin/python smoke_test.py --app-id 1091500 --count 100 --csv wyniki.csv
```
