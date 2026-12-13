"""
Budowa paneli: LONG (wszystkie lata z API) i WIDE (lata wybrane w konfiguracji),
raport kompletności oraz zapis i odczyt plików CSV z właściwymi typami.
"""

from __future__ import annotations  # nowoczesne podpowiedzi typów

import json  # zapis i odczyt cache
import logging  # komunikaty zamiast print
from pathlib import Path  # ścieżki niezależne od systemu
from typing import Iterable, Mapping  # podpowiedzi typów

import pandas as pd  # tabele

from src.bdl_client import describe_variable, get_variable_meta, load_variable  # klient API
from src.config import PROJECT_ROOT, EtlConfig  # ścieżki i klasa ustawień

logger = logging.getLogger(__name__)  # logger tego modułu (nazwa: src.panel_utils)

KEY_LONG = ["unit_id", "rok", "zmienna"]  # klucz jednoznaczny w panelu LONG
LONG_COLUMNS = ["unit_id", "unit_name", "rok", "wartosc", "var_id", "zmienna"]  # kolejność kolumn LONG
TEXT_COLUMNS = ["unit_id", "teryt"]  # kolumny, które zawsze czytamy jako tekst (zera wiodące)


# ============================================================
# PANEL LONG
# ============================================================
def fetch_panel_long(cfg: EtlConfig) -> pd.DataFrame:
    """Pobiera (lub czyta z cache) wszystkie zmienne z cfg i łączy je w panel LONG, bez przycinania lat."""
    frames = []  # tabele poszczególnych zmiennych
    for name, code in cfg.variables.items():  # po jednej zmiennej
        df = load_variable(  # pobranie z cache albo z API
            code,
            unit_level=cfg.unit_level,
            use_cache=cfg.use_cache,
            refresh=cfg.refresh,
            pause_seconds=cfg.pause_seconds,
        )
        df["zmienna"] = name  # etykieta analityczna zmiennej
        frames.append(df)
        logger.info("%s (BDL %s): %s obserwacji, lata %s-%s", name, code, len(df), df["rok"].min(), df["rok"].max())

    panel_long = pd.concat(frames, ignore_index=True)  # jeden zbiór LONG

    dup = panel_long.duplicated(KEY_LONG, keep=False)  # duplikaty klucza jednostka-rok-zmienna
    if dup.any():  # duplikaty uniemożliwiają jednoznaczny panel
        raise ValueError(f"Panel LONG ma {int(dup.sum())} wierszy ze zduplikowanym kluczem {KEY_LONG}.")

    names_per_id = panel_long.groupby("unit_id")["unit_name"].nunique()  # ile nazw przypada na jedno unit_id
    if (names_per_id > 1).any():  # niespójne nazwy popsułyby łączenie
        raise ValueError("Niektóre unit_id mają więcej niż jedną nazwę jednostki.")

    panel_long = panel_long.sort_values(["unit_name", "rok", "zmienna"]).reset_index(drop=True)  # porządek
    return panel_long[LONG_COLUMNS]


# ============================================================
# PANEL WIDE
# ============================================================
def build_panel_wide(
    panel_long: pd.DataFrame,
    years: Iterable[int],
    variables: Iterable[str] | Mapping[str, str],
) -> pd.DataFrame:
    """Buduje panel WIDE na pełnej siatce jednostka x rok; braki danych to NaN (wykryje je walidacja)."""
    years = sorted(int(y) for y in years)  # lata panelu
    names = list(variables)  # kolejność kolumn zmiennych (dla słownika: kolejność kluczy)

    units = panel_long[["unit_id", "unit_name"]].drop_duplicates()  # słownik jednostek
    grid = pd.MultiIndex.from_product(  # pełna siatka jednostka x rok
        [sorted(units["unit_id"]), years], names=["unit_id", "rok"]
    ).to_frame(index=False)

    subset = panel_long[panel_long["rok"].isin(years) & panel_long["zmienna"].isin(names)]  # tylko lata i zmienne panelu
    wide = subset.pivot(index=["unit_id", "rok"], columns="zmienna", values="wartosc")  # jak pivot_wider; błąd przy duplikatach
    wide = wide.reindex(columns=names)  # kolejność kolumn; brakująca zmienna to kolumna NaN
    wide.columns.name = None  # usuwa etykietę osi kolumn
    wide = wide.reset_index()  # unit_id i rok wracają jako zwykłe kolumny

    wide = grid.merge(wide, on=["unit_id", "rok"], how="left")  # siatka + wartości (brak = NaN)
    wide = units.merge(wide, on="unit_id", how="right")  # dodajemy nazwę jednostki
    wide = wide[["unit_id", "unit_name", "rok", *names]]  # kolumny w kontrakcie projektu
    wide = wide.sort_values(["unit_name", "rok"]).reset_index(drop=True)  # porządek

    logger.info("Panel WIDE: %s wierszy, %s kolumn, NaN: %s", len(wide), wide.shape[1], int(wide[names].isna().sum().sum()))
    return wide


# ============================================================
# RAPORTY
# ============================================================
def coverage_by_variable(panel_long: pd.DataFrame) -> pd.DataFrame:
    """Zakres lat z danymi dla każdej zmiennej (sprawdza, co faktycznie zwróciło API)."""
    valid = panel_long.dropna(subset=["wartosc"])  # tylko obserwacje z wartością
    out = valid.groupby("zmienna", sort=False)["rok"].agg(rok_min="min", rok_max="max", n_lat="nunique")  # zakres i liczba lat
    return out.reset_index()


def build_inspection(
    panel_long: pd.DataFrame,
    years: Iterable[int],
    variables: Iterable[str] | Mapping[str, str],
) -> pd.DataFrame:
    """Porównuje dane z oczekiwaną siatką jednostka x rok x zmienna i oznacza status każdej obserwacji."""
    years = sorted(int(y) for y in years)  # lata panelu
    names = list(variables)  # zmienne panelu
    units = panel_long[["unit_id", "unit_name"]].drop_duplicates()  # jednostki

    grid = pd.MultiIndex.from_product(  # oczekiwana siatka obserwacji
        [sorted(units["unit_id"]), years, names], names=KEY_LONG
    ).to_frame(index=False)
    actual = panel_long[KEY_LONG + ["wartosc"]]  # obserwacje faktycznie pobrane
    merged = grid.merge(actual, on=KEY_LONG, how="left", indicator=True)  # dopasowanie siatki do danych

    merged["status"] = "OK"  # domyślnie obserwacja jest poprawna
    merged.loc[merged["_merge"] == "left_only", "status"] = "BRAK_REKORDU"  # API nie zwróciło rekordu
    merged.loc[(merged["_merge"] == "both") & merged["wartosc"].isna(), "status"] = "BRAK_WARTOSCI"  # rekord bez wartości
    merged = merged.drop(columns="_merge").merge(units, on="unit_id", how="left")  # dodajemy nazwę jednostki
    return merged[["unit_id", "unit_name", "rok", "zmienna", "wartosc", "status"]]


def inspection_summary(inspection: pd.DataFrame) -> pd.DataFrame:
    """Zestawienie liczby obserwacji według zmiennej i statusu."""
    return inspection.groupby(["zmienna", "status"]).size().unstack(fill_value=0)  # tabela zmienna x status


def build_variable_table(cfg: EtlConfig, panel_long: pd.DataFrame) -> pd.DataFrame:
    """Tabela opisowa zmiennych (nazwa i jednostka z API, zakres lat z danych) do słownika danych."""
    rows = []  # wiersze tabeli
    for name, code in cfg.variables.items():  # po jednej zmiennej
        meta = get_variable_meta(code, use_cache=cfg.use_cache, refresh=cfg.refresh, pause_seconds=cfg.pause_seconds)  # opis z API
        desc = describe_variable(meta)  # nazwa i jednostka
        rows.append({"zmienna": name, "bdl_id": code, "nazwa_bdl": desc["nazwa"], "jednostka": desc["jednostka"]})
    table = pd.DataFrame(rows)  # opisy
    return table.merge(coverage_by_variable(panel_long), on="zmienna", how="left")  # dodajemy zakres lat


# ============================================================
# ZAPIS I ODCZYT CSV
# ============================================================
def save_csv(df: pd.DataFrame, path: Path) -> None:
    """Zapisuje tabelę do CSV (UTF-8 z BOM, żeby Excel poprawnie czytał polskie znaki)."""
    path.parent.mkdir(parents=True, exist_ok=True)  # tworzy katalog wynikowy, jeśli brak
    df.to_csv(path, index=False, encoding="utf-8-sig")  # zapis bez indeksu
    logger.info("Zapisano: %s", path.relative_to(PROJECT_ROOT).as_posix())


def read_csv_typed(path: Path) -> pd.DataFrame:
    """Czyta CSV z projektu z poprawnymi typami: unit_id i teryt jako tekst (zera wiodące)."""
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns  # same nazwy kolumn
    dtypes = {col: str for col in TEXT_COLUMNS if col in header}  # kolumny kodów jako tekst
    return pd.read_csv(path, dtype=dtypes, encoding="utf-8-sig")  # właściwy odczyt

# ============================================================
# MANIFEST URUCHOMIENIA
# ============================================================
def write_manifest(
    cfg: EtlConfig,
    panel_long: pd.DataFrame,
    panel_wide: pd.DataFrame,
    variable_table: pd.DataFrame,
    inspection: pd.DataFrame,
    path: Path,
) -> None:
    """Zapisuje manifest JSON: parametry uruchomienia, liczności i opis zmiennych (bez znacznika czasu)."""
    manifest = {
        "unit_level": cfg.unit_level,  # poziom terytorialny BDL
        "years": list(cfg.years),  # lata panelu WIDE
        "rows": {"panel_long": int(len(panel_long)), "panel_wide": int(len(panel_wide))},  # liczności
        "units": int(panel_wide["unit_id"].nunique()),  # liczba jednostek
        "inspection_status": {k: int(v) for k, v in inspection["status"].value_counts().items()},  # statusy obserwacji
        "variables": json.loads(variable_table.to_json(orient="records", force_ascii=False)),  # opisy zmiennych (typy liczbowe -> JSON)
    }
    path.parent.mkdir(parents=True, exist_ok=True)  # tworzy katalog wynikowy, jeśli brak
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # zapis czytelnego JSON
    logger.info("Zapisano: %s", path.relative_to(PROJECT_ROOT).as_posix())