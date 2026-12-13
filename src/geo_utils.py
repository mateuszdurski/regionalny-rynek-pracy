"""
Warstwa przestrzenna województw oraz crosswalk BDL <-> TERYT.

Granice pobierane są z Geoportalu raz i zapisywane w data/raw/.
Dopasowanie jednostek BDL do kodów TERYT odbywa się po znormalizowanej nazwie.
"""

from __future__ import annotations  # nowoczesne podpowiedzi typów

import logging  # komunikaty zamiast print
import unicodedata  # rozkład znaków diakrytycznych (NFKD)
from pathlib import Path  # ścieżki niezależne od systemu

import geopandas as gpd  # dane przestrzenne (odpowiednik sf w R)
import pandas as pd  # tabele
import requests  # pobranie pliku z Geoportalu

from src.config import GEO_RAW_PATH, GEOPORTAL_URL, PROJECT_ROOT  # adresy i ścieżki

logger = logging.getLogger(__name__)  # logger tego modułu (nazwa: src.geo_utils)

GEO_REQUIRED_COLUMNS = {"TERYT", "WOJEWODZTW"}  # kolumny oczekiwane w warstwie Geoportalu
CROSSWALK_COLUMNS = ["unit_id", "unit_name", "name_norm", "teryt", "unit_name_geo", "dopasowanie"]  # kolejność kolumn


def _rel(path: Path) -> str:
    """Zwraca ścieżkę względem katalogu projektu (bez katalogów komputera)."""
    return path.relative_to(PROJECT_ROOT).as_posix()  # zapis z ukośnikami


# ============================================================
# NAZWY
# ============================================================
def normalize_name(name: object) -> str:
    """Normalizuje nazwę do porównań: małe litery, bez polskich znaków."""
    text = str(name).strip().lower()  # tekst, bez spacji na brzegach, małe litery
    text = text.replace("ł", "l")  # "ł" nie rozkłada się w NFKD, więc zamieniamy ręcznie
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()  # usunięcie ogonków


# ============================================================
# WARSTWA PRZESTRZENNA
# ============================================================
def download_geo(
    url: str = GEOPORTAL_URL,
    path: Path = GEO_RAW_PATH,
    use_cache: bool = True,
    refresh: bool = False,
) -> Path:
    """Pobiera granice województw do data/raw/ (o ile pliku jeszcze nie ma) i zwraca ścieżkę."""
    if use_cache and not refresh and path.is_file():  # plik już jest, nie pytamy usługi
        logger.info("Cache: %s", _rel(path))
        return path

    logger.info("Geoportal: pobieram granice województw")
    resp = requests.get(url, timeout=60)  # zapytanie do usługi
    resp.raise_for_status()  # błędy HTTP przerywają od razu
    if b'"features"' not in resp.content:  # usługa potrafi zwrócić HTTP 200 z komunikatem błędu
        raise RuntimeError(f"Odpowiedź Geoportalu nie zawiera obiektów. Treść: {resp.text[:200]}")

    path.parent.mkdir(parents=True, exist_ok=True)  # tworzy data/raw, jeśli brak
    tmp = path.with_suffix(".tmp")  # plik tymczasowy obok docelowego
    tmp.write_bytes(resp.content)  # zapis surowej odpowiedzi
    tmp.replace(path)  # podmiana na plik docelowy (zapis atomowy)
    logger.info("Zapisano cache: %s", _rel(path))
    return path


def load_geo(path: Path = GEO_RAW_PATH) -> gpd.GeoDataFrame:
    """Wczytuje plik z Geoportalu i ujednolica kolumny: teryt, unit_name_geo, name_norm, geometry."""
    gdf = gpd.read_file(path)  # wczytanie warstwy
    missing = GEO_REQUIRED_COLUMNS - set(gdf.columns)  # sprawdzenie wymaganych kolumn
    if missing:  # brakujące kolumny = przerywamy z czytelnym komunikatem
        raise KeyError(f"Warstwa Geoportalu nie zawiera kolumn: {sorted(missing)}")

    gdf = gdf.rename(columns={"TERYT": "teryt", "WOJEWODZTW": "unit_name_geo"})  # nazwy zgodne z projektem
    gdf["teryt"] = gdf["teryt"].astype(str).str.strip().str.zfill(2)  # kod jako tekst z zerem wiodącym
    gdf["name_norm"] = gdf["unit_name_geo"].apply(normalize_name)  # klucz do łączenia z BDL
    gdf = gdf[["teryt", "unit_name_geo", "name_norm", "geometry"]].copy()  # tylko potrzebne kolumny

    if gdf["geometry"].isna().any() or gdf.geometry.is_empty.any():  # puste geometrie psują mapy
        raise ValueError("Warstwa zawiera puste geometrie.")
    for col in ("teryt", "name_norm"):  # klucze muszą być unikalne
        if gdf[col].duplicated().any():
            raise ValueError(f"Warstwa zawiera zduplikowane wartości w kolumnie {col}.")

    logger.info("Warstwa: %s obiektów, CRS: %s", len(gdf), gdf.crs)
    return gdf.sort_values("teryt").reset_index(drop=True)


def get_geo_layer(use_cache: bool = True, refresh: bool = False) -> gpd.GeoDataFrame:
    """Skrót: pobranie (lub cache) i wczytanie warstwy województw."""
    path = download_geo(use_cache=use_cache, refresh=refresh)  # plik w data/raw
    return load_geo(path)  # gotowa warstwa


def save_geo(gdf: gpd.GeoDataFrame, path: Path) -> None:
    """Zapisuje warstwę jako GeoJSON."""
    path.parent.mkdir(parents=True, exist_ok=True)  # tworzy katalog wynikowy, jeśli brak
    gdf.to_file(path, driver="GeoJSON")  # zapis (nadpisuje istniejący plik)
    logger.info("Zapisano: %s", _rel(path))


# ============================================================
# CROSSWALK BDL <-> TERYT
# ============================================================
def build_crosswalk(units: pd.DataFrame, gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Łączy jednostki BDL (unit_id, unit_name) z warstwą przestrzenną po name_norm.

    Zwraca tabelę z kolumną 'dopasowanie': both / left_only (tylko BDL) / right_only (tylko Geoportal).
    Pełne dopasowanie to wszystkie wiersze 'both'; sprawdza to validation.py.
    """
    missing = {"unit_id", "unit_name"} - set(units.columns)  # wymagane kolumny jednostek BDL
    if missing:
        raise KeyError(f"units nie zawiera kolumn: {sorted(missing)}")

    bdl = units[["unit_id", "unit_name"]].drop_duplicates().copy()  # unikalne jednostki BDL
    bdl["name_norm"] = bdl["unit_name"].apply(normalize_name)  # klucz do łączenia
    if bdl["name_norm"].duplicated().any():  # dwa wiersze z jednym kluczem zdublowałyby wynik
        raise ValueError("Jednostki BDL mają zduplikowane name_norm.")

    geo = gdf[["teryt", "name_norm", "unit_name_geo"]].drop_duplicates()  # tabela bez geometrii

    crosswalk = bdl.merge(
        geo, on="name_norm", how="outer",  # outer: widać niedopasowania po obu stronach
        indicator="dopasowanie",  # kolumna z wynikiem dopasowania
        validate="one_to_one",  # błąd, jeśli klucz się powtarza (jak relationship= w dplyr)
    )
    crosswalk["dopasowanie"] = crosswalk["dopasowanie"].astype(str)  # kategoria na zwykły tekst
    crosswalk = crosswalk[CROSSWALK_COLUMNS].sort_values("teryt", na_position="last").reset_index(drop=True)

    logger.info("Crosswalk: %s", crosswalk["dopasowanie"].value_counts().to_dict())
    return crosswalk


def save_crosswalk(crosswalk: pd.DataFrame, path: Path) -> None:
    """Zapisuje crosswalk do CSV (bez kolumny technicznej 'dopasowanie')."""
    path.parent.mkdir(parents=True, exist_ok=True)  # tworzy katalog wynikowy, jeśli brak
    crosswalk.drop(columns="dopasowanie").to_csv(path, index=False, encoding="utf-8-sig")  # zapis zgodny z Excelem
    logger.info("Zapisano: %s", _rel(path))