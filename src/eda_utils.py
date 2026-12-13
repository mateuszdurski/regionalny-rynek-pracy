"""
Przygotowanie danych do EDA (notebook 02): wczytanie wyników ETL, łączenie z geometrią
i transformacje do porównań między województwami.

Moduł tylko czyta data/processed/, niczego tam nie zapisuje.
"""

from __future__ import annotations  # nowoczesne podpowiedzi typów

import json  # odczyt manifestu ETL
from dataclasses import dataclass  # lekka klasa na komplet danych
from pathlib import Path  # ścieżki niezależne od systemu

import geopandas as gpd  # dane przestrzenne
import pandas as pd  # tabele

import src.panel_utils as pu  # odczyt CSV z typami
import src.validation as val  # walidacje z etapu 1
from src.config import PROCESSED_DIR, EtlConfig  # ścieżka danych i klasa ustawień


@dataclass
class EdaData:
    """Komplet danych wejściowych dla notebooka 02."""

    panel: pd.DataFrame  # panel WIDE
    crosswalk: pd.DataFrame  # unit_id <-> teryt
    geo: gpd.GeoDataFrame  # granice województw
    variables: list[str]  # nazwy zmiennych w kolejności z ETL
    units: dict[str, str]  # zmienna -> jednostka miary (do opisów wykresów)


# ============================================================
# WCZYTANIE
# ============================================================
def load_eda_data(data_dir: Path = PROCESSED_DIR) -> EdaData:
    """Wczytuje wyniki ETL i sprawdza je tymi samymi walidacjami co etap 1."""
    manifest = json.loads((data_dir / "etl_manifest.json").read_text(encoding="utf-8"))  # parametry ETL
    cfg = EtlConfig(  # odtwarzamy ustawienia z manifestu, bez wpisywania ich drugi raz
        variables={v["zmienna"]: v["bdl_id"] for v in manifest["variables"]},
        years=manifest["years"],
        unit_level=manifest["unit_level"],
    )

    panel = pu.read_csv_typed(data_dir / "panel_wojewodztwa_wide.csv")  # unit_id jako tekst
    crosswalk = pu.read_csv_typed(data_dir / "crosswalk_wojewodztwa.csv")  # unit_id i teryt jako tekst
    geo = gpd.read_file(data_dir / "wojewodztwa.geojson")  # granice

    ids = panel["unit_id"] if "unit_id" in panel else None  # do porównania z crosswalkiem
    problems = val.check_panel_wide(panel, cfg) + val.check_crosswalk(crosswalk, cfg, panel_unit_ids=ids)
    if "teryt" not in geo or "teryt" not in crosswalk:  # bez klucza nie połączymy map
        problems.append("GEOJSON/CROSSWALK: brak kolumny teryt")
    elif sorted(geo["teryt"]) != sorted(crosswalk["teryt"].dropna()):  # te same kody po obu stronach
        problems.append("GEOJSON: kody teryt różnią się od crosswalku")
    val.raise_if_problems(problems, "Walidacja danych EDA")  # jeden błąd z pełną listą

    units = {v["zmienna"]: v["jednostka"] for v in manifest["variables"]}  # jednostki z API
    return EdaData(panel, crosswalk, geo, list(cfg.variables), units)


def build_panel_geo(data: EdaData) -> gpd.GeoDataFrame:
    """Dołącza do panelu teryt, nazwę małymi literami i geometrię (klucz: unit_id, potem teryt)."""
    keys = data.crosswalk[["unit_id", "teryt", "unit_name_geo"]]  # tylko potrzebne kolumny
    merged = data.panel.merge(keys, on="unit_id", how="left", validate="many_to_one")  # jak left_join
    shapes = data.geo[["teryt", "geometry"]]  # geometria po kodzie TERYT
    merged = merged.merge(shapes, on="teryt", how="left", validate="many_to_one")  # bez powielania wierszy
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=data.geo.crs)  # obiekt przestrzenny


# ============================================================
# TRANSFORMACJE
# ============================================================
def add_relative_values(
    panel: pd.DataFrame,
    index_vars: tuple[str, ...] = ("pkb_per_capita", "wynagrodzenia"),
    share_vars: tuple[str, ...] = ("inwestycje",),
) -> pd.DataFrame:
    """
    Dodaje wartości względne liczone osobno w każdym roku.

    <zmienna>_indeks: średnia województw w danym roku = 100 (średnia nieważona),
    <zmienna>_udzial: udział województwa w sumie województw w danym roku (%).
    """
    out = panel.copy()  # nie zmieniamy tabeli wejściowej
    by_year = out.groupby("rok")  # grupowanie po roku
    for col in index_vars:  # indeksy
        out[f"{col}_indeks"] = out[col] / by_year[col].transform("mean") * 100  # jak group_by + mutate
    for col in share_vars:  # udziały
        out[f"{col}_udzial"] = out[col] / by_year[col].transform("sum") * 100
    return out


def correlation_matrices(panel: pd.DataFrame, variables: list[str]) -> dict[str, pd.DataFrame]:
    """
    Trzy macierze korelacji dla panelu zbalansowanego.

    miedzy: średnie z lat dla każdego województwa (różnice między regionami),
    wewnatrz: odchylenia od średniej województwa (zmiany w czasie, z trendem),
    wewnatrz_bez_lat: dodatkowo usunięty efekt roku (wspólny dla wszystkich województw).
    """
    values = panel[variables]  # same zmienne liczbowe
    unit_mean = panel.groupby("unit_id")[variables].transform("mean")  # średnia województwa
    year_mean = panel.groupby("rok")[variables].transform("mean")  # średnia roku
    return {
        "miedzy": panel.groupby("unit_id")[variables].mean().corr(),  # 16 obserwacji
        "wewnatrz": (values - unit_mean).corr(),
        "wewnatrz_bez_lat": (values - unit_mean - year_mean + values.mean()).corr(),  # dwukierunkowe
    }


def outliers_by_year(panel: pd.DataFrame, variables: list[str], k: float = 1.5) -> pd.DataFrame:
    """Obserwacje poza zakresem [Q1 - k*IQR, Q3 + k*IQR] liczonym osobno dla zmiennej i roku."""
    long = panel.melt(  # jak pivot_longer
        id_vars=["unit_id", "unit_name", "rok"], value_vars=variables,
        var_name="zmienna", value_name="wartosc",
    )
    groups = long.groupby(["zmienna", "rok"])["wartosc"]  # 16 wartości w grupie
    q1 = groups.transform("quantile", 0.25)  # dolny kwartyl
    q3 = groups.transform("quantile", 0.75)  # górny kwartyl
    long["granica_dolna"] = q1 - k * (q3 - q1)
    long["granica_gorna"] = q3 + k * (q3 - q1)
    outside = (long["wartosc"] < long["granica_dolna"]) | (long["wartosc"] > long["granica_gorna"])
    return long[outside].sort_values(["zmienna", "unit_name", "rok"]).reset_index(drop=True)
