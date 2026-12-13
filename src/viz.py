"""
Wykresy dla EDA i raportu: wspólny styl, trendy w siatce 4x4, boxplot, mapy, korelacje i wykresy rozrzutu.

Funkcje przyjmują gotową tabelę i zwracają obiekt Figure; zapis do pliku robi save_figure.
"""

from __future__ import annotations  # nowoczesne podpowiedzi typów

from pathlib import Path  # ścieżki niezależne od systemu

import geopandas as gpd  # dane przestrzenne
import matplotlib.patheffects as pe  # obwódka wokół liczb na mapie
import matplotlib.pyplot as plt  # wykresy
import numpy as np  # prosta dopasowania
import pandas as pd  # tabele
from matplotlib.cm import ScalarMappable  # źródło dla paska kolorów
from matplotlib.colors import Normalize, TwoSlopeNorm  # skale kolorów
from matplotlib.figure import Figure  # typ zwracany przez funkcje
from matplotlib.patches import Patch  # ręczne wpisy w legendzie
from matplotlib.ticker import MaxNLocator  # całkowite lata na osi

from src.config import PROJECT_ROOT  # katalog projektu
from src.geo_utils import normalize_name  # sortowanie z polskimi literami

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"  # katalog na wykresy
MAIN_COLOR = "#4C72B0"  # kolor podstawowy
ACCENT_COLOR = "#C44E52"  # kolor wyróżnienia
EASTERN_POLAND = (  # województwa programu Polska Wschodnia
    "LUBELSKIE", "PODKARPACKIE", "PODLASKIE", "ŚWIĘTOKRZYSKIE", "WARMIŃSKO-MAZURSKIE",
)
MAP_CRS = "EPSG:2180"  # układ PUWG 1992: Polska bez zniekształceń

# Kolory i formaty map według rodzaju zmiennej. Na mapach zmian niebieski = poprawa lub wzrost udziału.
MAP_KINDS = {
    "level": {"cmap": "Reds", "center": None, "change_cmap": "RdBu_r", "fmt": "{:.2f}", "change_unit": "p.p."},
    "index": {"cmap": "RdBu", "center": 100, "change_cmap": "RdBu", "fmt": "{:.2f}", "change_unit": "pkt"},
    "share": {"cmap": "Blues", "center": None, "change_cmap": "RdBu", "fmt": "{:.2f}", "change_unit": "p.p."},
}


def apply_style() -> None:
    """Ustawia wspólny styl wszystkich wykresów (jak theme_set w ggplot2)."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",  # czcionka dostępna razem z matplotlib
        "font.size": 10,
        "axes.titlelocation": "left",  # tytuły paneli od lewej
        "axes.titleweight": "bold",
        "figure.titleweight": "bold",
        "figure.titlesize": 13,
        "axes.spines.top": False,  # bez górnej i prawej ramki
        "axes.spines.right": False,
        "legend.frameon": False,
    })


def save_figure(fig: Figure, name: str, out_dir: Path = FIGURES_DIR) -> None:
    """Zapisuje wykres jako PNG w outputs/figures/ i wypisuje ścieżkę względną."""
    out_dir.mkdir(parents=True, exist_ok=True)  # tworzy katalog, jeśli brak
    path = out_dir / f"{name}.png"  # pełna ścieżka pliku
    fig.savefig(path, dpi=150, bbox_inches="tight")  # bez obcinania podpisów
    print("Zapisano:", path.relative_to(PROJECT_ROOT).as_posix())  # bez katalogów komputera


def _years_label(panel: pd.DataFrame) -> str:
    """Zakres lat do tytułu, liczony z danych (np. 2011-2024)."""
    return f"{panel['rok'].min()}-{panel['rok'].max()}"


def plot_trends(panel: pd.DataFrame, value: str, title: str, ylabel: str) -> Figure:
    """
    Siatka 4x4: jedno województwo w panelu (jak facet_wrap), wspólne osie.

    Szara przerywana linia to nieważona średnia województw w danym roku.
    """
    wide = panel.pivot(index="rok", columns="unit_name", values=value)  # lata x województwa
    reference = wide.mean(axis=1)  # średnia w każdym roku

    fig, axes = plt.subplots(4, 4, figsize=(12, 10), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes.flat, sorted(wide.columns, key=normalize_name)):  # Ł i Ś na swoim miejscu
        ax.plot(wide.index, reference, color="grey", linestyle="--", linewidth=1)  # tło odniesienia
        ax.plot(wide.index, wide[name], color=MAIN_COLOR, linewidth=2)  # dane województwa
        ax.set_title(name.title(), fontsize=10)  # nazwa bez wielkich liter
        ax.grid(alpha=0.3)  # delikatna siatka
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))  # lata bez ułamków

    fig.suptitle(f"{title}, {_years_label(panel)}")
    fig.supylabel(ylabel)  # wspólny opis osi Y
    fig.supxlabel("Rok (linia przerywana: średnia województw)")  # zastępuje legendę
    return fig


def plot_boxplot(
    panel: pd.DataFrame,
    value: str,
    title: str,
    xlabel: str,
    highlight: tuple[str, ...] = EASTERN_POLAND,
    highlight_label: str = "Polska Wschodnia",
) -> Figure:
    """Rozkład wartości w latach dla każdego województwa, posortowany po medianie (wąsy: min i max)."""
    order = panel.groupby("unit_name")[value].median().sort_values().index  # od najniższej mediany
    groups = [panel.loc[panel["unit_name"] == name, value] for name in order]  # dane w tej kolejności
    mean_value = panel[value].mean()  # średnia ze wszystkich obserwacji

    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    boxes = ax.boxplot(groups, orientation="horizontal", whis=(0, 100), patch_artist=True,
                       medianprops={"color": "black"})
    for patch, name in zip(boxes["boxes"], order):  # kolor zależnie od grupy
        patch.set_facecolor(ACCENT_COLOR if name in highlight else MAIN_COLOR)

    line = ax.axvline(mean_value, color="grey", linestyle="--", label=f"średnia: {mean_value:.1f}")
    ax.set_yticks(range(1, len(order) + 1), [name.title() for name in order])  # podpisy województw
    ax.invert_yaxis()  # najniższa mediana na górze
    fig.legend(loc="outside lower center", ncols=3, handles=[  # legenda pod wykresem, nic nie zasłania
        Patch(color=ACCENT_COLOR, label=highlight_label),
        Patch(color=MAIN_COLOR, label="pozostałe"),
        line,
    ])
    ax.set_title(f"{title}, {_years_label(panel)}")
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.3)
    return fig


# ============================================================
# MAPY
# ============================================================
def _draw_map(ax, shapes: gpd.GeoDataFrame, column: str, cmap: str, norm: Normalize, fmt: str) -> None:
    """Rysuje jedną mapę i wpisuje wartość w każde województwo."""
    shapes.plot(column=column, ax=ax, cmap=cmap, norm=norm, edgecolor="grey", linewidth=0.6)
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]  # czytelność na ciemnym tle
    for point, value in zip(shapes.geometry.representative_point(), shapes[column]):  # punkt wewnątrz obszaru
        text = fmt.format(value)
        if float(text) == 0:  # zamiast "-0.0" samo "0.0"
            text = fmt.format(0.0).lstrip("+")
        ax.text(point.x, point.y, text, ha="center", va="center", fontsize=8, path_effects=halo)
    ax.set_axis_off()  # bez osi i ramek


def plot_change_maps(
    panel_geo: gpd.GeoDataFrame,
    value: str,
    title: str,
    unit: str,
    kind: str = "level",
) -> Figure:
    """
    Trzy mapy: pierwszy rok, ostatni rok (wspólna skala) i zmiana między nimi.

    kind: "level" (poziomy), "index" (średnia = 100), "share" (udział w %).
    """
    if kind not in MAP_KINDS:  # czytelny błąd przy literówce
        raise ValueError(f"kind: oczekiwano jednej z wartości {sorted(MAP_KINDS)}")
    style = MAP_KINDS[kind]
    start, end = panel_geo["rok"].min(), panel_geo["rok"].max()  # skrajne lata z danych

    shapes = panel_geo[panel_geo["rok"] == start][["unit_id", "geometry", value]].to_crs(MAP_CRS)
    shapes = shapes.rename(columns={value: "start"})  # wartości z pierwszego roku
    last = panel_geo[panel_geo["rok"] == end].set_index("unit_id")[value]  # wartości z ostatniego roku
    shapes["end"] = shapes["unit_id"].map(last)  # dopasowanie po unit_id
    shapes["change"] = shapes["end"] - shapes["start"]

    both = shapes[["start", "end"]]  # wspólny zakres dla obu lat
    low, high = both.min().min(), both.max().max()
    if style["center"] is None:
        norm = Normalize(vmin=low, vmax=high)
    else:  # skala dwukolorowa: biały w punkcie środkowym
        norm = TwoSlopeNorm(vmin=low, vcenter=style["center"], vmax=high)
    limit = shapes["change"].abs().max() or 1  # symetrycznie wokół zera
    change_norm = Normalize(vmin=-limit, vmax=limit)

    fig, axes = plt.subplots(1, 3, figsize=(15, 6), layout="constrained")
    _draw_map(axes[0], shapes, "start", style["cmap"], norm, style["fmt"])
    _draw_map(axes[1], shapes, "end", style["cmap"], norm, style["fmt"])
    _draw_map(axes[2], shapes, "change", style["change_cmap"], change_norm, "{:+.2f}")
    for ax, label in zip(axes, (str(start), str(end), f"Zmiana {start}-{end}")):
        ax.set_title(label)

    fig.colorbar(ScalarMappable(norm=norm, cmap=style["cmap"]), ax=axes[:2],
                 orientation="horizontal", shrink=0.5, label=unit)  # jedna legenda dla dwóch lat
    fig.colorbar(ScalarMappable(norm=change_norm, cmap=style["change_cmap"]), ax=axes[2],
                 orientation="horizontal", shrink=0.9, label=f"zmiana ({style['change_unit']})")
    fig.suptitle(title)
    return fig


# ============================================================
# KORELACJE
# ============================================================
def plot_correlations(matrices: dict[str, pd.DataFrame], titles: dict[str, str]) -> Figure:
    """Mapy ciepła dla kilku macierzy korelacji obok siebie, wspólna skala od -1 do 1."""
    fig, axes = plt.subplots(1, len(matrices), figsize=(5 * len(matrices), 5), sharey=True, layout="constrained")
    for ax, (key, matrix) in zip(axes, matrices.items()):  # jedna macierz na panel
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(titles[key])
        ax.set_xticks(range(len(matrix)), matrix.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(matrix)), matrix.index)
        for row in range(len(matrix)):  # liczby w komórkach
            for col in range(len(matrix)):
                value = matrix.iloc[row, col]
                color = "white" if abs(value) > 0.6 else "black"  # kontrast na ciemnym tle
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", color=color)
    fig.colorbar(image, ax=axes, shrink=0.7, label="korelacja Pearsona")
    fig.suptitle("Korelacje zmiennych (logarytmy, bezrobocie w %)")
    return fig


# ============================================================
# WYKRESY ROZRZUTU (jeden punkt = jedno województwo)
# ============================================================
SHORT_NAMES = {  # skróty do podpisów punktów
    "DOLNOŚLĄSKIE": "DŚ", "KUJAWSKO-POMORSKIE": "KP", "LUBELSKIE": "LU", "LUBUSKIE": "LB",
    "ŁÓDZKIE": "ŁD", "MAŁOPOLSKIE": "MP", "MAZOWIECKIE": "MZ", "OPOLSKIE": "OP",
    "PODKARPACKIE": "PK", "PODLASKIE": "PD", "POMORSKIE": "PM", "ŚLĄSKIE": "ŚL",
    "ŚWIĘTOKRZYSKIE": "ŚK", "WARMIŃSKO-MAZURSKIE": "WM", "WIELKOPOLSKIE": "WP",
    "ZACHODNIOPOMORSKIE": "ZP",
}


def _scatter_with_fit(ax, x: pd.Series, y: pd.Series) -> None:
    """Punkty z podpisami i prosta najmniejszych kwadratów; indeks serii to nazwy województw."""
    slope, intercept = np.polyfit(x, y, 1)  # jak lm(y ~ x)
    ends = np.array([x.min(), x.max()])  # końce prostej
    ax.plot(ends, intercept + slope * ends, color="grey", linestyle="--", linewidth=1)
    colors = [ACCENT_COLOR if name in EASTERN_POLAND else MAIN_COLOR for name in x.index]
    ax.scatter(x, y, c=colors, s=40)
    for name, x_value, y_value in zip(x.index, x, y):  # skrót obok punktu
        ax.annotate(SHORT_NAMES.get(name, name), (x_value, y_value),
                    xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.grid(alpha=0.3)


def _region_legend(fig: Figure) -> None:
    """Wspólna legenda kolorów pod wykresem."""
    fig.legend(loc="outside lower center", ncols=2, handles=[
        Patch(color=ACCENT_COLOR, label="Polska Wschodnia"),
        Patch(color=MAIN_COLOR, label="pozostałe"),
    ])


def plot_initial_vs_change(panel: pd.DataFrame, value: str, title: str, unit: str) -> Figure:
    """Poziom w pierwszym roku (oś X) a zmiana do ostatniego roku (oś Y)."""
    start, end = panel["rok"].min(), panel["rok"].max()
    wide = panel.pivot(index="unit_name", columns="rok", values=value)  # województwa x lata
    initial = wide[start]
    change = wide[end] - wide[start]

    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    _scatter_with_fit(ax, initial, change)
    ax.set_title(f"{title} (r = {initial.corr(change):.2f})")
    ax.set_xlabel(f"Poziom w {start} r. ({unit})")
    ax.set_ylabel(f"Zmiana {start}-{end} (p.p.)")
    _region_legend(fig)
    return fig


def plot_scatter_between(panel: pd.DataFrame, y: str, x_labels: dict[str, str], ylabel: str) -> Figure:
    """
    Średnie z lat dla każdego województwa: zmienna y względem kilku zmiennych x.

    W tytule korelacja dla wszystkich województw i bez mazowieckiego.
    """
    means = panel.groupby("unit_name")[[y, *x_labels]].mean()  # 16 punktów
    rest = means.drop(index="MAZOWIECKIE", errors="ignore")  # kontrola wpływu jednego regionu

    fig, axes = plt.subplots(1, len(x_labels), figsize=(15, 5.5), sharey=True, layout="constrained")
    for ax, (column, label) in zip(axes, x_labels.items()):  # jeden panel na zmienną x
        _scatter_with_fit(ax, means[column], means[y])
        r_all, r_rest = means[column].corr(means[y]), rest[column].corr(rest[y])
        ax.set_title(f"r = {r_all:.2f} (bez MZ: {r_rest:.2f})", fontsize=10)
        ax.set_xlabel(label)
    axes[0].set_ylabel(ylabel)
    _region_legend(fig)
    fig.suptitle("Średnie z lat dla województw")
    return fig