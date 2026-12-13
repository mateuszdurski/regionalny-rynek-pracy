"""
Walidacja wyników ETL: panel LONG, panel WIDE i crosswalk.

Funkcje check_* zwracają listę problemów (pusta lista = brak problemów).
validate_all zbiera problemy ze wszystkich tabel i zgłasza jeden błąd z pełną listą.
"""

from __future__ import annotations  # nowoczesne podpowiedzi typów

import logging  # komunikaty zamiast print
from typing import Iterable, List, Optional  # podpowiedzi typów

import pandas as pd  # tabele

from src.config import EtlConfig  # ustawienia uruchomienia
from src.panel_utils import KEY_LONG, LONG_COLUMNS  # klucz i kolumny panelu LONG

logger = logging.getLogger(__name__)  # logger tego modułu (nazwa: src.validation)

UNIT_ID_LENGTH = 12  # długość identyfikatora jednostki w BDL
TERYT_LENGTH = 2  # długość kodu TERYT województwa
PROVINCES_COUNT = 16  # liczba województw


class ValidationError(Exception):
    """Błąd walidacji danych ETL; treść zawiera pełną listę problemów."""


def _is_text(series: pd.Series) -> bool:
    """Sprawdza, czy kolumna jest tekstowa (pandas 3: dtype 'str'; starsze: 'object' z tekstami)."""
    return bool(pd.api.types.is_string_dtype(series))  # obsługuje str, string i object z tekstem


def _expected_units(cfg: EtlConfig) -> Optional[int]:
    """Oczekiwana liczba jednostek: 16 dla województw, dla innych poziomów brak wymagania."""
    return PROVINCES_COUNT if cfg.unit_level == 2 else None  # poziom 2 = województwa


# ============================================================
# PANEL LONG
# ============================================================
def check_panel_long(panel_long: pd.DataFrame, cfg: EtlConfig) -> List[str]:
    """Sprawdza strukturę i kompletność panelu LONG względem konfiguracji."""
    missing = set(LONG_COLUMNS) - set(panel_long.columns)  # wymagane kolumny
    if missing:  # bez kolumn dalsze testy nie mają sensu
        return [f"LONG: brak kolumn {sorted(missing)}"]

    problems: List[str] = []  # zebrane problemy
    n_dup = int(panel_long.duplicated(KEY_LONG).sum())  # duplikaty klucza
    if n_dup:
        problems.append(f"LONG: {n_dup} zduplikowanych wierszy w kluczu {KEY_LONG}")
    if set(panel_long["zmienna"]) != set(cfg.variables):  # zbiór zmiennych zgodny z cfg
        problems.append(f"LONG: zmienne {sorted(set(panel_long['zmienna']))} różnią się od cfg {sorted(cfg.variables)}")

    for name, code in cfg.variables.items():  # sprawdzenie każdej zmiennej osobno
        part = panel_long[panel_long["zmienna"] == name]  # dane tej zmiennej
        if set(part["var_id"]) != {code}:  # kod BDL w danych musi zgadzać się z cfg
            problems.append(f"LONG: {name}: var_id {sorted(set(part['var_id']))} różni się od cfg ({code})")
        have = set(part.loc[part["wartosc"].notna(), "rok"])  # lata z wartością
        gaps = sorted(set(cfg.years) - have)  # lata z cfg bez danych
        if gaps:
            problems.append(f"LONG: {name}: brak danych dla lat {gaps}")
    return problems


# ============================================================
# PANEL WIDE
# ============================================================
def check_panel_wide(panel_wide: pd.DataFrame, cfg: EtlConfig) -> List[str]:
    """Sprawdza kontrakt panelu WIDE: kolumny, rozmiar, brak NaN, typy, brak duplikatów."""
    expected_cols = ["unit_id", "unit_name", "rok", *cfg.variables]  # kolumny wymagane przez kolejne notebooki
    missing = set(expected_cols) - set(panel_wide.columns)  # brakujące kolumny
    if missing:  # bez kolumn dalsze testy nie mają sensu
        return [f"WIDE: brak kolumn {sorted(missing)}"]

    problems: List[str] = []  # zebrane problemy
    if list(panel_wide.columns) != expected_cols:  # kolejność też jest częścią kontraktu
        problems.append(f"WIDE: kolejność kolumn {list(panel_wide.columns)} różni się od {expected_cols}")

    n_units = panel_wide["unit_id"].nunique()  # liczba jednostek
    exp_units = _expected_units(cfg)  # oczekiwana liczba jednostek
    if exp_units is not None and n_units != exp_units:
        problems.append(f"WIDE: {n_units} jednostek zamiast {exp_units}")

    exp_rows = n_units * len(cfg.years)  # oczekiwana liczba wierszy: jednostki x lata
    if len(panel_wide) != exp_rows:
        problems.append(f"WIDE: {len(panel_wide)} wierszy zamiast {exp_rows} ({n_units} jedn. x {len(cfg.years)} lat)")
    if set(panel_wide["rok"]) != set(cfg.years):  # zakres lat zgodny z cfg
        problems.append(f"WIDE: lata {sorted(set(panel_wide['rok']))} różnią się od cfg.years")

    n_dup = int(panel_wide.duplicated(["unit_id", "rok"]).sum())  # duplikaty klucza
    if n_dup:
        problems.append(f"WIDE: {n_dup} zduplikowanych wierszy w kluczu [unit_id, rok]")

    nan_counts = panel_wide[expected_cols].isna().sum()  # liczba braków w każdej kolumnie
    for col, n in nan_counts[nan_counts > 0].items():  # tylko kolumny z brakami
        years_bad = sorted(set(panel_wide.loc[panel_wide[col].isna(), "rok"]))  # lata z brakami
        problems.append(f"WIDE: kolumna {col}: {int(n)} braków (lata {years_bad})")

    for col in ("unit_id", "unit_name"):  # kolumny tekstowe
        if not _is_text(panel_wide[col]):
            problems.append(f"WIDE: kolumna {col} nie jest tekstowa (typ {panel_wide[col].dtype})")
    if _is_text(panel_wide["unit_id"]) and not (panel_wide["unit_id"].str.len() == UNIT_ID_LENGTH).all():
        problems.append(f"WIDE: unit_id musi mieć {UNIT_ID_LENGTH} znaków (możliwa utrata zer wiodących)")
    if not pd.api.types.is_integer_dtype(panel_wide["rok"]):  # rok jako liczba całkowita
        problems.append(f"WIDE: kolumna rok nie jest całkowita (typ {panel_wide['rok'].dtype})")
    for col in cfg.variables:  # zmienne analityczne muszą być liczbowe
        if not pd.api.types.is_numeric_dtype(panel_wide[col]):
            problems.append(f"WIDE: kolumna {col} nie jest liczbowa (typ {panel_wide[col].dtype})")

    sizes = panel_wide.groupby("unit_id").size()  # liczba lat na jednostkę
    if (sizes != len(cfg.years)).any():  # panel ma być zbalansowany
        problems.append("WIDE: panel niezbalansowany (nie każda jednostka ma wszystkie lata)")
    return problems


# ============================================================
# CROSSWALK
# ============================================================
def check_crosswalk(
    crosswalk: pd.DataFrame,
    cfg: EtlConfig,
    panel_unit_ids: Optional[Iterable[str]] = None,
) -> List[str]:
    """Sprawdza kompletność crosswalku BDL <-> TERYT (działa przed zapisem i po odczycie z CSV)."""
    missing = {"unit_id", "unit_name", "teryt"} - set(crosswalk.columns)  # wymagane kolumny
    if missing:
        return [f"CROSSWALK: brak kolumn {sorted(missing)}"]

    problems: List[str] = []  # zebrane problemy
    if "dopasowanie" in crosswalk.columns:  # kolumna istnieje tylko przed zapisem do CSV
        bad = crosswalk[crosswalk["dopasowanie"] != "both"]  # niedopasowane wiersze
        if len(bad):
            problems.append(f"CROSSWALK: {len(bad)} niedopasowanych jednostek ({bad['dopasowanie'].value_counts().to_dict()})")

    exp_units = _expected_units(cfg)  # oczekiwana liczba jednostek
    if exp_units is not None and len(crosswalk) != exp_units:
        problems.append(f"CROSSWALK: {len(crosswalk)} wierszy zamiast {exp_units}")

    for col in ("unit_id", "unit_name", "teryt"):  # braki oznaczają niedopasowanie
        n_nan = int(crosswalk[col].isna().sum())
        if n_nan:
            problems.append(f"CROSSWALK: kolumna {col} ma {n_nan} braków")
    for col in ("unit_id", "teryt"):  # klucze muszą być unikalne
        if crosswalk[col].dropna().duplicated().any():
            problems.append(f"CROSSWALK: duplikaty w kolumnie {col}")

    if not _is_text(crosswalk["teryt"]):  # typ kodu TERYT
        problems.append(f"CROSSWALK: teryt nie jest tekstowy (typ {crosswalk['teryt'].dtype})")
    else:  # kod: dokładnie dwie cyfry (zero wiodące zachowane)
        teryt = crosswalk["teryt"].dropna()
        if not (teryt.str.len() == TERYT_LENGTH).all() or not teryt.str.isdigit().all():
            problems.append(f"CROSSWALK: teryt musi składać się z {TERYT_LENGTH} cyfr (możliwa utrata zera wiodącego)")

    if panel_unit_ids is not None:  # zgodność z jednostkami panelu
        in_panel, in_cw = set(panel_unit_ids), set(crosswalk["unit_id"].dropna())
        if in_panel != in_cw:
            problems.append(f"CROSSWALK: unit_id różnią się od panelu (tylko panel: {sorted(in_panel - in_cw)}, tylko crosswalk: {sorted(in_cw - in_panel)})")
    return problems


# ============================================================
# ZBIORCZO
# ============================================================
def raise_if_problems(problems: List[str], label: str = "Walidacja") -> None:
    """Zgłasza ValidationError z pełną listą problemów (jeśli lista nie jest pusta)."""
    if problems:
        details = "\n".join(f" - {p}" for p in problems)  # jeden problem w jednej linii
        raise ValidationError(f"{label}: wykryto {len(problems)} problemów:\n{details}")


def validate_all(
    panel_long: pd.DataFrame,
    panel_wide: pd.DataFrame,
    crosswalk: pd.DataFrame,
    cfg: EtlConfig,
) -> None:
    """Waliduje wszystkie trzy tabele; przy problemach zgłasza jeden błąd z pełną listą."""
    problems = (
        check_panel_long(panel_long, cfg)  # panel LONG
        + check_panel_wide(panel_wide, cfg)  # panel WIDE
        + check_crosswalk(crosswalk, cfg, panel_unit_ids=panel_wide["unit_id"] if "unit_id" in panel_wide else None)  # crosswalk
    )
    raise_if_problems(problems, "Walidacja ETL")  # błąd lub cisza
    logger.info("Walidacja OK: LONG %s wierszy, WIDE %s wierszy, crosswalk %s wierszy",
                len(panel_long), len(panel_wide), len(crosswalk))