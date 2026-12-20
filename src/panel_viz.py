"""
Wykresy modelu panelowego (notebook 03): współczynniki między specyfikacjami i reszty.

Funkcje zwracają obiekt Figure; zapis robi viz.save_figure (outputs/figures/).
"""

from __future__ import annotations  # nowoczesne podpowiedzi typów

import matplotlib.pyplot as plt  # wykresy
import numpy as np  # obliczenia pomocnicze
import pandas as pd  # tabele
from matplotlib.figure import Figure  # typ zwracany przez funkcje
from matplotlib.ticker import MaxNLocator  # całkowite lata na osi

from src.viz import ACCENT_COLOR, EASTERN_POLAND, MAIN_COLOR, SHORT_NAMES  # wspólne kolory i skróty


def plot_coefficients(rob: pd.DataFrame, clip_factor: float = 2.5) -> Figure:
    """
    Współczynniki (elastyczności) w kolejnych specyfikacjach: jeden panel na zmienną.

    Przedziały 95% pochodzą z wild cluster bootstrap-t. Pełny znacznik: p < 0,10.
    Oś jest przycięta do clip_factor połówek przedziału modelu głównego; strzałka oznacza ucięty przedział.
    """
    scen = rob[rob["skala"] == "elastycznosc"]  # tylko współczynniki porównywalne z modelem głównym
    order = list(dict.fromkeys(scen["scenariusz"]))  # kolejność scenariuszy jak w tabeli
    terms = list(dict.fromkeys(scen["zmienna"]))  # zmienne objaśniające
    ypos = np.arange(len(order))[::-1]  # model główny na górze
    fig, axes = plt.subplots(1, len(terms), figsize=(15, 5.2), sharey=True)  # jeden panel na zmienną
    for ax, term in zip(axes, terms, strict=True):  # po zmiennych
        sub = scen[scen["zmienna"] == term].set_index("scenariusz").reindex(order)  # wiersze w stałej kolejności
        main = sub.iloc[0]  # model główny wyznacza zakres osi
        half = (main["ci_high"] - main["ci_low"]) / 2  # połowa przedziału modelu głównego
        lo, hi = main["coef"] - clip_factor * half, main["coef"] + clip_factor * half  # okno osi
        for y, (name, row) in zip(ypos, sub.iterrows(), strict=True):  # po scenariuszach
            if pd.isna(row["coef"]):  # zmienna nieobecna w tym scenariuszu (np. bez ludności)
                continue
            color = ACCENT_COLOR if name == order[0] else MAIN_COLOR  # model główny wyróżniony
            ax.hlines(y, max(row["ci_low"], lo), min(row["ci_high"], hi), color=color, lw=1.8)  # przedział
            fill = color if row["p_boot"] < 0.10 else "white"  # pełny znacznik, gdy p < 0,10
            ax.plot(np.clip(row["coef"], lo, hi), y, "o", color=color, mfc=fill, ms=7)
            if row["ci_low"] < lo:  # ucięty z lewej
                ax.annotate("◄", (lo, y), ha="left", va="center", fontsize=8, color=color)
            if row["ci_high"] > hi:  # ucięty z prawej
                ax.annotate("►", (hi, y), ha="right", va="center", fontsize=8, color=color)
        ax.axvline(0, color="grey", ls="--", lw=1)  # brak efektu
        ax.set_xlim(lo, hi)  # okno osi
        ax.set_title(term)  # nazwa zmiennej
        ax.set_xlabel("współczynnik (elastyczność)")
    axes[0].set_yticks(ypos, order)  # podpisy scenariuszy
    fig.suptitle("Wpływ zmiennych na ln(bezrobocie) w różnych specyfikacjach")
    note = (  # objaśnienie pod wykresem
        "Przedziały 95%: wild cluster bootstrap-t (16 klastrów). "
        "Pełny znacznik: p < 0,10. Strzałka: przedział ucięty."
    )
    fig.text(0.01, -0.02, note, fontsize=9)
    fig.tight_layout()
    return fig


def plot_residuals(
    frame: pd.DataFrame, res, y: str = "ln_bezrobocie", title: str = "Diagnostyka reszt: FE województw i lat"
) -> Figure:
    """Reszty modelu FE z efektami lat: względem dopasowania, wg województw i w czasie."""
    resid = (res.resids if hasattr(res, "resids") else res).sort_index()  # reszty: wynik linearmodels albo Series
    fitted = frame[y].reindex(resid.index) - resid  # wartości dopasowane (z efektami)
    names = frame["unit_name"].reindex(resid.index)  # nazwy województw (WIELKIE LITERY)
    short = names.map(lambda n: SHORT_NAMES.get(n, n.title()))  # skróty do podpisów
    east = names.isin(EASTERN_POLAND)  # Polska Wschodnia
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))  # trzy panele
    ax = axes[0]  # reszty vs dopasowanie
    ax.scatter(fitted[~east], resid[~east], s=14, color=MAIN_COLOR, alpha=0.6, label="pozostałe")
    ax.scatter(fitted[east], resid[east], s=14, color=ACCENT_COLOR, alpha=0.7, label="Polska Wschodnia")
    ax.axhline(0, color="grey", ls="--", lw=1)
    ax.set(title="Reszty a wartości dopasowane", xlabel="dopasowane ln(bezrobocie)", ylabel="reszta")
    ax.legend()
    ax = axes[1]  # rozrzut reszt w województwach
    order = resid.groupby(short).std().sort_values().index  # od najmniejszego do największego odchylenia
    ax.boxplot([resid[short == s] for s in order], tick_labels=list(order), showfliers=True)
    ax.axhline(0, color="grey", ls="--", lw=1)
    ax.set(title="Reszty wg województw (rosnąco wg odchylenia)", ylabel="reszta")
    ax = axes[2]  # reszty w czasie
    for uid, grp in resid.groupby(level="unit_id"):  # jedna linia na województwo
        is_east = bool(east.loc[uid].iloc[0])  # wyróżnienie Polski Wschodniej
        east_style = {"color": ACCENT_COLOR, "lw": 1.1, "alpha": 0.8}  # wyróżnienie Polski Wschodniej
        style = east_style if is_east else {"color": "grey", "lw": 0.7, "alpha": 0.5}
        ax.plot(grp.index.get_level_values("rok"), grp.to_numpy(), **style)  # linia województwa
    ax.axhline(0, color="grey", ls="--", lw=1)
    ax.set(title="Reszty w czasie", xlabel="rok", ylabel="reszta")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # lata bez ułamków
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_between(frame: pd.DataFrame, y: str = "ln_bezrobocie", x: list[str] | None = None) -> Figure:
    """Różnice między województwami: średnie z lat (jeden punkt na województwo), jedna zmienna objaśniająca na panel."""
    x = list(x or ["ln_pkb_per_capita", "ln_wynagrodzenia", "ln_inwestycje_na_mieszkanca", "ln_ludnosc"])
    labels = {  # fragment nazwy kolumny -> podpis panelu
        "pkb": "ln PKB per capita",
        "wynagrodz": "ln wynagrodzenia",
        "inwest": "ln inwestycje na mieszk.",
        "ludnosc": "ln ludność",
    }
    means = frame[[y, *x]].groupby(level="unit_id").mean()  # średnie z lat
    names = frame["unit_name"].groupby(level="unit_id").first()  # nazwy województw (WIELKIE LITERY)
    short = names.map(lambda n: SHORT_NAMES.get(n, n.title()))  # skróty do podpisów
    east = names.isin(EASTERN_POLAND)  # Polska Wschodnia
    fig, axes = plt.subplots(1, len(x), figsize=(15, 4.4), sharey=True)  # jeden panel na zmienną
    for ax, col in zip(axes, x, strict=True):
        ax.scatter(means.loc[~east, col], means.loc[~east, y], s=32, color=MAIN_COLOR, label="pozostałe")
        ax.scatter(means.loc[east, col], means.loc[east, y], s=32, color=ACCENT_COLOR, label="Polska Wschodnia")
        slope, intercept = np.polyfit(means[col], means[y], 1)  # prosta OLS dla jednej zmiennej
        grid = np.linspace(means[col].min(), means[col].max(), 20)
        ax.plot(grid, intercept + slope * grid, color="grey", ls="--", lw=1)
        for uid in means.index:  # podpisy punktów
            point = (means.loc[uid, col], means.loc[uid, y])  # współrzędne punktu
            ax.annotate(short[uid], point, xytext=(3, 3), textcoords="offset points", fontsize=8)
        label = next(v for k, v in labels.items() if k in col)  # czytelna nazwa zmiennej
        ax.set_title(f"{label} (r = {np.corrcoef(means[col], means[y])[0, 1]:.2f})")
        ax.set_xlabel("średnia z lat 2004-2024")
    axes[0].set_ylabel("średnie ln(bezrobocie)")
    axes[0].legend()
    fig.suptitle("Różnice między województwami (średnie z lat, 16 punktów)")
    fig.tight_layout()
    return fig
