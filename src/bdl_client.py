"""
Klient API GUS BDL (Bank Danych Lokalnych).

Odpowiada tylko za komunikację z API, cache surowych odpowiedzi
i zamianę odpowiedzi JSON na tabelę. Budowa panelu jest w panel_utils.py.
"""

from __future__ import annotations  # nowoczesne podpowiedzi typów

import json  # zapis i odczyt cache
import logging  # komunikaty zamiast print
import os  # odczyt zmiennej środowiskowej BDL_API_KEY
import time  # przerwy i backoff
from pathlib import Path  # ścieżki niezależne od systemu
from typing import Any, Dict, List, Optional  # podpowiedzi typów

import pandas as pd  # tabele
import requests  # zapytania HTTP

from src.config import BDL_BASE_URL, BDL_LANG, PROJECT_ROOT, RAW_BDL_DIR  # stałe z konfiguracji

logger = logging.getLogger(__name__)  # logger tego modułu (nazwa: src.bdl_client)
session = requests.Session()  # jedna sesja = ponowne użycie połączenia (szybsze zapytania)
RETRY_STATUS = {429, 500, 502, 503, 504}  # kody HTTP, przy których warto ponowić zapytanie


# ============================================================
# FUNKCJE POMOCNICZE
# ============================================================
def setup_logging(level: int = logging.INFO) -> None:
    """Włącza wyświetlanie komunikatów wszystkich modułów pakietu src (wywołaj raz w notebooku)."""
    pkg_logger = logging.getLogger("src")  # logger nadrzędny: obejmuje src.bdl_client, src.geo_utils itd.
    pkg_logger.setLevel(level)  # poziom szczegółowości komunikatów
    if not pkg_logger.handlers:  # nie dodajemy drugiego handlera przy ponownym wywołaniu
        handler = logging.StreamHandler()  # wypisuje komunikaty do wyjścia komórki
        handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))  # format: POZIOM | treść
        pkg_logger.addHandler(handler)  # podpinamy handler
    pkg_logger.propagate = False  # bez duplikowania komunikatów przez logger główny


def _rel(path: Path) -> str:
    """Zwraca ścieżkę względem katalogu projektu (bez katalogów komputera)."""
    return path.relative_to(PROJECT_ROOT).as_posix()  # zapis z ukośnikami, np. data/raw/bdl/x.json


def _headers() -> Dict[str, str]:
    """Buduje nagłówki zapytania; klucz API jest opcjonalny."""
    headers = {"Accept": "application/json"}  # oczekujemy odpowiedzi JSON
    api_key = os.environ.get("BDL_API_KEY")  # klucz czytany przy każdym zapytaniu
    if api_key:  # bez klucza API też działa (z niższymi limitami)
        headers["X-ClientId"] = api_key  # nagłówek identyfikujący klienta w BDL
    return headers


def _request(url: str, params: Dict[str, Any], max_retries: int) -> requests.Response:
    """Wysyła GET z ponawianiem (exponential backoff) dla błędów przejściowych."""
    last_error = "brak odpowiedzi"  # opis ostatniego błędu do komunikatu końcowego
    for attempt in range(max_retries):  # kolejne próby
        try:
            resp = session.get(url, params=params, headers=_headers(), timeout=30)  # właściwe zapytanie
        except (requests.Timeout, requests.ConnectionError) as exc:  # błędy sieci
            last_error = type(exc).__name__  # np. Timeout
        else:
            if resp.status_code not in RETRY_STATUS:  # odpowiedź inna niż błąd przejściowy
                resp.raise_for_status()  # błędy 4xx (np. 404) przerywają od razu
                return resp  # sukces
            last_error = f"HTTP {resp.status_code}"  # np. 429 albo 503
        if attempt < max_retries - 1:  # po ostatniej próbie nie czekamy
            wait = 2 ** attempt  # 1s, 2s, 4s, 8s...
            logger.warning("%s, ponowienie za %ss (próba %s/%s)", last_error, wait, attempt + 1, max_retries)
            time.sleep(wait)  # czekamy przed kolejną próbą
    raise RuntimeError(f"Przekroczono limit prób dla {url} ({last_error}).")  # wszystkie próby nieudane


def _read_cache(path: Path) -> Optional[Dict[str, Any]]:
    """Czyta plik cache; zwraca None, gdy go nie ma albo jest uszkodzony."""
    if not path.is_file():  # brak pliku
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))  # wczytanie JSON
    except (json.JSONDecodeError, OSError):  # uszkodzony plik lub błąd odczytu
        logger.warning("Uszkodzony cache, pobieram ponownie: %s", _rel(path))
        return None


def _write_cache(path: Path, payload: Dict[str, Any]) -> None:
    """Zapisuje odpowiedź do cache atomowo (plik tymczasowy, potem podmiana)."""
    path.parent.mkdir(parents=True, exist_ok=True)  # tworzy data/raw/bdl, jeśli brak
    tmp = path.with_suffix(".tmp")  # plik tymczasowy obok docelowego
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")  # zapis z polskimi znakami
    tmp.replace(path)  # podmiana na plik docelowy


# ============================================================
# KOMUNIKACJA Z API
# ============================================================
def bdl_get(
    path: str,
    params: Optional[Dict[str, Any]] = None,
    max_retries: int = 5,
) -> Dict[str, Any]:
    """GET do BDL API z paginacją i ponawianiem błędów przejściowych."""
    params = dict(params or {})  # kopia, żeby nie zmieniać słownika wywołującego
    params.setdefault("format", "json")  # format odpowiedzi
    params.setdefault("lang", BDL_LANG)  # język etykiet
    params.setdefault("page-size", 100)  # rozmiar strony (maksimum w BDL to 100)

    url = f"{BDL_BASE_URL}/{path.lstrip('/')}"  # pełny adres zapytania
    all_results: List[Dict[str, Any]] = []  # zebrane wyniki ze wszystkich stron
    last_payload: Dict[str, Any] = {}  # ostatnia odpowiedź (źródło metadanych)
    page = 0  # numer strony zaczyna się od 0

    while True:  # pętla po stronach
        params["page"] = page  # bieżąca strona
        payload = _request(url, params, max_retries).json()  # odpowiedź jako słownik
        last_payload = payload  # zapamiętujemy ostatnią odpowiedź
        results = payload.get("results")  # lista wyników (nie ma jej np. w opisie zmiennej)
        if results is None:  # odpowiedź bez paginacji, zwracamy ją w całości
            return payload
        all_results.extend(results)  # dopisujemy wyniki tej strony
        total = payload.get("totalRecords")  # łączna liczba rekordów według API
        if total is None or len(all_results) >= total or not results:  # koniec paginacji
            break
        page += 1  # następna strona

    last_payload["results"] = all_results  # podmieniamy wyniki na komplet ze wszystkich stron
    return last_payload


def search_variables(query: str, page_size: int = 25) -> pd.DataFrame:
    """Szuka zmiennych BDL po fragmencie nazwy (do ręcznego wyboru kodów)."""
    payload = bdl_get("variables/search", {"name": query, "page-size": page_size})  # zapytanie wyszukiwania
    results = payload.get("results", [])  # lista znalezionych zmiennych
    if not results:  # nic nie znaleziono
        return pd.DataFrame()
    rows = [{  # wybieramy kolumny przydatne przy wyborze zmiennej
        "id": r.get("id"),
        "subjectId": r.get("subjectId"),
        "n1": r.get("n1"),
        "n2": r.get("n2"),
        "n3": r.get("n3"),
        "measureUnitName": r.get("measureUnitName"),
        "level": r.get("level"),
    } for r in results]
    return pd.DataFrame(rows)


def get_units(level: int = 2) -> pd.DataFrame:
    """Zwraca jednostki terytorialne na danym poziomie (2 = województwa)."""
    payload = bdl_get("units", {"level": level, "page-size": 100})  # lista jednostek
    results = payload.get("results", [])  # wyniki
    return pd.DataFrame(results, columns=["id", "name", "level"])  # tylko potrzebne kolumny


# ============================================================
# DANE ZMIENNEJ (z cache)
# ============================================================
def fetch_variable_raw(
    var_id: str,
    unit_level: int = 2,
    use_cache: bool = True,
    refresh: bool = False,
    pause_seconds: float = 0.3,
) -> Dict[str, Any]:
    """
    Zwraca surową odpowiedź API dla zmiennej (wszystkie lata, wszystkie jednostki).

    use_cache=True  - jeśli plik cache istnieje, nie pytamy API;
    refresh=True    - ignoruje cache, pobiera od nowa i nadpisuje plik;
    use_cache=False - bez czytania i bez zapisu cache.
    """
    var_id = str(var_id)  # kod zawsze jako tekst
    cache_path = RAW_BDL_DIR / f"data_{var_id}_L{unit_level}.json"  # plik cache tej zmiennej i poziomu

    if use_cache and not refresh:  # próba odczytu z cache
        cached = _read_cache(cache_path)
        if cached is not None and "results" in cached:  # poprawny plik cache
            logger.info("Cache: %s", _rel(cache_path))
            return cached

    logger.info("API: pobieram zmienną %s (poziom %s)", var_id, unit_level)
    payload = bdl_get(f"data/by-variable/{var_id}", {"unit-level": unit_level})  # zapytanie do API
    if not payload.get("results"):  # pusta odpowiedź to prawie na pewno zły kod albo poziom
        raise RuntimeError(f"API nie zwróciło danych dla zmiennej {var_id} (poziom {unit_level}).")

    if use_cache or refresh:  # zapisujemy, chyba że cache jest wyłączony
        _write_cache(cache_path, payload)
        logger.info("Zapisano cache: %s", _rel(cache_path))
    time.sleep(pause_seconds)  # grzeczna przerwa po prawdziwym zapytaniu
    return payload


def parse_variable_payload(payload: Dict[str, Any], var_id: str) -> pd.DataFrame:
    """Zamienia odpowiedź API na długą tabelę: unit_id, unit_name, rok, wartosc, var_id."""
    rows = []  # zebrane wiersze
    for unit in payload.get("results", []):  # jedna pozycja = jedna jednostka terytorialna
        for val in unit.get("values", []):  # wartości w kolejnych latach
            year = val.get("year")  # rok (w API jako tekst)
            if year is None:  # pomijamy rekordy bez roku
                continue
            rows.append({
                "unit_id": unit.get("id"),  # identyfikator jednostki BDL (12 znaków)
                "unit_name": unit.get("name"),  # nazwa jednostki
                "rok": int(year),  # rok jako liczba całkowita
                "wartosc": val.get("val"),  # wartość (może być None)
                "var_id": str(var_id),  # kod zmiennej BDL
            })
    df = pd.DataFrame(rows, columns=["unit_id", "unit_name", "rok", "wartosc", "var_id"])  # tabela
    df["wartosc"] = pd.to_numeric(df["wartosc"])  # wartości na liczby (int i float zlewają się w float)
    return df


def load_variable(
    var_id: str,
    unit_level: int = 2,
    use_cache: bool = True,
    refresh: bool = False,
    pause_seconds: float = 0.3,
) -> pd.DataFrame:
    """Pobiera (lub wczytuje z cache) jedną zmienną i zwraca długą tabelę ze wszystkimi latami."""
    payload = fetch_variable_raw(var_id, unit_level, use_cache, refresh, pause_seconds)  # surowa odpowiedź
    return parse_variable_payload(payload, var_id)  # tabela


# ============================================================
# OPIS ZMIENNEJ (do słownika danych)
# ============================================================
def get_variable_meta(
    var_id: str,
    use_cache: bool = True,
    refresh: bool = False,
    pause_seconds: float = 0.3,
) -> Dict[str, Any]:
    """Zwraca opis zmiennej z API (nazwa, jednostka); zapisuje go w cache."""
    var_id = str(var_id)  # kod jako tekst
    cache_path = RAW_BDL_DIR / f"meta_{var_id}.json"  # plik cache opisu zmiennej

    if use_cache and not refresh:  # próba odczytu z cache
        cached = _read_cache(cache_path)
        if cached is not None:
            logger.info("Cache: %s", _rel(cache_path))
            return cached

    logger.info("API: pobieram opis zmiennej %s", var_id)
    meta = bdl_get(f"variables/{var_id}")  # opis zmiennej (odpowiedź bez listy results)
    if use_cache or refresh:  # zapis do cache
        _write_cache(cache_path, meta)
    time.sleep(pause_seconds)  # grzeczna przerwa
    return meta


def describe_variable(meta: Dict[str, Any]) -> Dict[str, str]:
    """Wyciąga z opisu zmiennej czytelną nazwę i jednostkę."""
    parts = [meta.get(key) for key in ("n1", "n2", "n3")]  # kolejne człony nazwy w BDL
    name = " | ".join(str(p) for p in parts if p)  # sklejamy niepuste człony
    return {"nazwa": name, "jednostka": str(meta.get("measureUnitName") or "")}  # nazwa i jednostka miary


