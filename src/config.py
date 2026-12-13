"""
Konfiguracja projektu "Regionalny rynek pracy w Polsce".

Tutaj są: ścieżki, adresy źródeł i klasa EtlConfig (struktura ustawień).
Wartości analityczne (kody zmiennych, nazwy, lata) wpisujesz w notebooku.
"""

from __future__ import annotations  # pozwala na nowoczesne podpowiedzi typów

from dataclasses import dataclass  # dataclass = lekka klasa na dane z walidacją
from numbers import Integral  # wspólny typ dla int i numpy.int64
from pathlib import Path  # ścieżki niezależne od systemu (jak file.path / here::here)
from typing import Dict, Iterable, Mapping, Tuple, Union  # podpowiedzi typów

# ============================================================
# ŚCIEŻKI (zawsze względem katalogu głównego projektu)
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # src/config.py -> src -> katalog projektu
RAW_DIR = PROJECT_ROOT / "data" / "raw"  # surowe dane i cache odpowiedzi API
RAW_BDL_DIR = RAW_DIR / "bdl"  # cache odpowiedzi BDL (jeden plik JSON na zmienną i poziom)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"  # dane przetworzone (wyniki ETL)

# ============================================================
# ŹRÓDŁA DANYCH (adresy, nie parametry analizy)
# ============================================================
BDL_BASE_URL = "https://bdl.stat.gov.pl/api/v1"  # adres API GUS BDL
BDL_LANG = "pl"  # język etykiet zwracanych przez API

GEOPORTAL_URL = (  # warstwa granic województw z Geoportalu
    "http://mapy.geoportal.gov.pl/wss/service/puburl/guest/G2_PRG_PUB/"
    "MapServer/1/query?where=1=1&outFields=TERYT,WOJEWODZTW&f=geojson"
)
GEO_RAW_PATH = RAW_DIR / "wojewodztwa_geoportal.geojson"  # lokalna kopia pobrana z Geoportalu

# Nazwy kolumn używane w panelu; zmienna użytkownika nie może się tak nazywać
RESERVED_NAMES = {"unit_id", "unit_name", "rok", "zmienna", "wartosc", "var_id"}


# ============================================================
# USTAWIENIA URUCHOMIENIA ETL (tworzone w notebooku)
# ============================================================
def _to_year_tuple(years: Iterable[int]) -> Tuple[int, ...]:
    """Sprawdza listę lat i zwraca posortowaną krotkę bez powtórzeń."""
    years = list(years)  # materializacja (range i generatory zadziałają tak samo)
    if not years:  # pusta lista lat nie ma sensu
        raise ValueError("years: lista lat nie może być pusta.")
    if any(isinstance(y, bool) or not isinstance(y, Integral) for y in years):  # tylko liczby całkowite
        raise TypeError("years: wszystkie lata muszą być liczbami całkowitymi.")
    if any(y < 1900 for y in years):  # zabezpieczenie przed literówką
        raise ValueError("years: rok musi być >= 1900.")
    return tuple(sorted({int(y) for y in years}))  # unikalne, posortowane, zwykłe int


@dataclass
class EtlConfig:
    """Parametry jednego uruchomienia ETL. Wszystko podajesz w notebooku."""

    variables: Mapping[str, Union[str, int]]  # {nazwa kolumny: kod zmiennej BDL}
    years: Iterable[int]  # lata panelu wide, wspólne dla wszystkich zmiennych
    unit_level: int = 2  # poziom terytorialny BDL: 2 = województwa
    use_cache: bool = True  # True = czytaj z data/raw/bdl, jeśli plik istnieje
    refresh: bool = False  # True = pobierz ponownie z API i nadpisz cache
    pause_seconds: float = 0.3  # przerwa między zapytaniami do API

    def __post_init__(self) -> None:
        """Waliduje i normalizuje ustawienia zaraz po utworzeniu obiektu."""
        # --- zmienne ---
        if not self.variables:  # musi być co najmniej jedna zmienna
            raise ValueError("variables: podaj co najmniej jedną zmienną.")
        normalized: Dict[str, str] = {}  # {nazwa: kod jako tekst}
        for name, code in self.variables.items():  # każda pozycja: nazwa -> kod
            if not str(name).isidentifier():  # nazwa stanie się nazwą kolumny w pandas
                raise ValueError(f"Nazwa zmiennej {name!r} nie nadaje się na nazwę kolumny.")
            if name in RESERVED_NAMES:  # kolizja z kolumnami technicznymi panelu
                raise ValueError(f"Nazwa {name!r} jest zarezerwowana. Zarezerwowane: {sorted(RESERVED_NAMES)}")
            code = str(code).strip()  # kod zawsze jako tekst (tak oczekuje API)
            if not code.isdigit():  # kody BDL to same cyfry
                raise ValueError(f"Nieprawidłowy kod {code!r} dla {name!r} (oczekiwano cyfr).")
            normalized[name] = code
        if len(set(normalized.values())) != len(normalized):  # ten sam kod pod dwiema nazwami
            raise ValueError("variables: kody BDL muszą być unikalne.")
        self.variables = normalized  # zapisujemy wersję znormalizowaną

        # --- lata i poziom ---
        self.years = _to_year_tuple(self.years)  # walidacja lat panelu
        if self.unit_level not in range(0, 8):  # poziomy BDL: 0-7
            raise ValueError("unit_level: oczekiwano liczby 0-7 (2 = województwa).")