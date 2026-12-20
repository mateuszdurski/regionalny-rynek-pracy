"""
Modele panelowe dla rynku pracy (notebook 03, pytanie 1: co determinuje bezrobocie).

Zawartość (kolejność jak w pliku):
1. ramka modelowa (MultiIndex, logarytmy, wskaźniki względne) i rozkład zmienności (między, w czasie, reszta),
2. estymatory (Pooled, FE, RE, pierwsze różnice) i tabele współczynników,
3. wybór FE vs RE: test Hausmana (ręcznie) i test Mundlaka,
3b. różnice między województwami: estymator między (opisowo, 16 punktów) i udział skoków w serii ludności,
4. diagnostyka reszt (VIF, Wooldridge, Greene, Pesaran CD),
5. wnioskowanie przy 16 klastrach: wild cluster bootstrap, symulacja placebo,
6. odporność (warianty próby i specyfikacji),
7. trendy województw i efekty lat osobne dla Polski Wschodniej.

Moduł niczego nie zapisuje do data/processed/ ani na dysk w ogóle (zapis robi notebook).
"""

from __future__ import annotations  # nowoczesne podpowiedzi typów

import logging  # komunikaty zamiast print
import time  # pomiar czasu i szacowanie czasu do końca
from concurrent.futures import ProcessPoolExecutor  # równoległe losowania w symulacji placebo
from dataclasses import dataclass  # lekkie kontenery wyników testów

import numpy as np  # logarytmy i algebra liniowa
import pandas as pd  # tabele
from scipy import stats  # rozkłady chi-kwadrat i F
from linearmodels.panel import BetweenOLS, FirstDifferenceOLS, PanelOLS, PooledOLS, RandomEffects  # modele panelowe

import src.eda_utils as eda  # wskaźniki względne z etapu 2
import src.validation as val  # zbiorcze zgłaszanie problemów
from src.viz import EASTERN_POLAND  # lista województw Polski Wschodniej

logger = logging.getLogger(__name__)  # logger tego modułu

INDEX_NAMES = ["unit_id", "rok"]  # kolejność wymagana przez linearmodels: jednostka, czas
MODEL_VARS = (  # zmienne liczbowe wchodzące do modeli
    "bezrobocie",
    "pkb_per_capita",
    "wynagrodzenia",
    "inwestycje_na_mieszkanca",
    "ludnosc",
)


def check_balanced(frame: pd.DataFrame) -> list[str]:
    """Sprawdza ramkę z indeksem (unit_id, rok): duplikaty, komplet lat i braki."""
    if list(frame.index.names) != INDEX_NAMES:  # bez właściwego indeksu dalsze testy nie mają sensu
        return [f"RAMKA: indeks {list(frame.index.names)} zamiast {INDEX_NAMES}"]
    problems: list[str] = []  # zebrane problemy
    if frame.index.duplicated().any():  # klucz musi być unikalny
        problems.append("RAMKA: zduplikowany klucz (unit_id, rok)")
    n_units = frame.index.get_level_values("unit_id").nunique()  # liczba województw
    n_years = frame.index.get_level_values("rok").nunique()  # liczba lat
    if len(frame) != n_units * n_years:  # panel zbalansowany = pełna siatka
        problems.append(f"RAMKA: {len(frame)} wierszy zamiast {n_units} x {n_years}")
    if frame.isna().any().any():  # braki po transformacjach
        problems.append("RAMKA: występują braki danych")
    return problems


def build_model_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Buduje ramkę modelową z panelu WIDE (jak pdata.frame w plm).

    ln_<zmienna>: logarytm naturalny,
    <zmienna>_indeks: średnia województw w danym roku = 100.
    """
    bad = [c for c in MODEL_VARS if (panel[c] <= 0).any()]  # logarytm wymaga wartości dodatnich
    val.raise_if_problems([f"Wartości <= 0 w kolumnie {c}" for c in bad], "Logarytmowanie")
    out = eda.add_relative_values(panel, index_vars=MODEL_VARS, share_vars=())  # indeksy (kopia)
    for col in MODEL_VARS:  # logarytmy
        out[f"ln_{col}"] = np.log(out[col])
    out = out.set_index(INDEX_NAMES).sort_index()  # MultiIndex (unit_id, rok)
    val.raise_if_problems(check_balanced(out), "Ramka modelowa")  # błąd albo cisza
    logger.info("Ramka modelowa: %s wierszy, %s kolumn", *out.shape)
    return out


def two_way_demean(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Usuwa efekty województw i lat (wzór dokładny tylko dla panelu zbalansowanego)."""
    values = frame[cols]  # wybrane zmienne
    unit_mean = values.groupby(level="unit_id").transform("mean")  # średnia województwa
    year_mean = values.groupby(level="rok").transform("mean")  # średnia roku
    return values - unit_mean - year_mean + values.mean()  # x_it - x_i. - x_.t + x..


def remaining_variation(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Jaka część zmienności (w %) zostaje po usunięciu efektów; z niej model FE szacuje współczynniki."""
    values = frame[cols]  # wybrane zmienne
    total = ((values - values.mean()) ** 2).sum()  # całkowita suma kwadratów
    within = values - values.groupby(level="unit_id").transform("mean")  # po efektach województw
    return pd.DataFrame(
        {
            "po_efektach_wojewodztw": (within**2).sum() / total * 100,
            "po_obu_efektach": (two_way_demean(frame, cols) ** 2).sum() / total * 100,
        }
    )


def variation_decomposition(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Rozkład całkowitej sumy kwadratów zmiennych (w %) na trzy części oraz udział stałych różnic w zróżnicowaniu.

    miedzy_wojewodztwami: stałe różnice poziomów (średnie z lat), wspolny_wzorzec_lat: średnia wszystkich
    województw w danym roku (trend, cykl), reszta_fe_z_latami: to, z czego korzysta FE z efektami lat.
    udzial_stalych_w_zroznicowaniu: stałe różnice / (stałe różnice + reszta), czyli jaka część zróżnicowania
    województw w typowym roku wynika z różnic stałych w czasie.
    """
    rem = remaining_variation(frame, cols)  # po efektach województw i po obu efektach
    out = pd.DataFrame(
        {
            "miedzy_wojewodztwami": 100 - rem["po_efektach_wojewodztw"],
            "wspolny_wzorzec_lat": rem["po_efektach_wojewodztw"] - rem["po_obu_efektach"],
            "reszta_fe_z_latami": rem["po_obu_efektach"],
        }
    )
    stale = out["miedzy_wojewodztwami"]  # część stała w czasie
    out["udzial_stalych_w_zroznicowaniu"] = stale / (stale + out["reszta_fe_z_latami"]) * 100
    return out


# ---------------------------------------------------------------------------
# Porcja 2: estymatory i błędy standardowe
# ---------------------------------------------------------------------------

Y_DEFAULT = "ln_bezrobocie"  # zmienna objaśniana modelu głównego
X_DEFAULT = [  # zmienne objaśniające modelu głównego
    "ln_pkb_per_capita",
    "ln_wynagrodzenia",
    "ln_inwestycje_na_mieszkanca",
    "ln_ludnosc",
]
MODEL_LABELS = {  # klucz -> etykieta do tabel i wykresów
    "pooled": "Pooled OLS",
    "fe": "FE (województwa)",
    "fe_time": "FE (województwa + lata)",
    "re": "RE",
    "re_year": "RE + zmienne zero-jedynkowe lat",
    "fd": "Pierwsze różnice",
    "fd_time": "Pierwsze różnice + efekty lat",
}
COV_LABELS = {  # klucz -> opis estymatora wariancji
    "unadjusted": "klasyczny",
    "robust": "odporny na heteroskedastyczność",
    "clustered": "klaster po województwie",
    "kernel": "Driscoll-Kraay",
}


def _cov_kwargs(cov: str, bandwidth: int | None = None) -> dict:
    """Zamienia nazwę estymatora wariancji na argumenty .fit() (odpowiednik vcovHC / vcovSCC w R)."""
    if cov not in COV_LABELS:  # nieznana nazwa = błąd od razu
        raise ValueError(f"cov musi być jednym z {list(COV_LABELS)}, jest: {cov!r}")
    kwargs: dict = {"cov_type": cov, "debiased": True}  # debiased = korekta małej próby
    if cov == "clustered":  # klaster po jednostce
        kwargs["cluster_entity"] = True
    if cov == "kernel" and bandwidth is not None:  # szerokość okna Driscoll-Kraay
        kwargs["bandwidth"] = bandwidth
    return kwargs


def year_dummies(frame: pd.DataFrame) -> pd.DataFrame:
    """Zmienne zero-jedynkowe lat (bez pierwszego roku), z indeksem ramki."""
    years = frame.index.get_level_values("rok")  # rok z indeksu
    return pd.get_dummies(years, prefix="rok", drop_first=True, dtype=float).set_index(frame.index)


def first_difference(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Pierwsze różnice w obrębie województwa; pierwszy rok każdej jednostki znika."""
    return frame[cols].groupby(level="unit_id").diff().dropna()  # x_t - x_{t-1}


def fit_one(
    frame: pd.DataFrame,
    key: str,
    y: str = Y_DEFAULT,
    x: list[str] | None = None,
    cov: str = "clustered",
    bandwidth: int | None = None,
):
    """Estymuje jeden model z MODEL_LABELS i zwraca obiekt wyników linearmodels."""
    x = list(x or X_DEFAULT)  # domyślne zmienne objaśniające
    kwargs = _cov_kwargs(cov, bandwidth)  # argumenty estymatora wariancji
    dep, exog = frame[y], frame[x]  # zmienna objaśniana i macierz X
    exog_const = exog.assign(const=1.0)  # X ze stałą (modele bez efektów jednostek)
    if key == "pooled":  # jeden wspólny wyraz wolny
        return PooledOLS(dep, exog_const).fit(**kwargs)
    if key == "fe":  # efekty województw (within)
        return PanelOLS(dep, exog, entity_effects=True).fit(**kwargs)
    if key == "fe_time":  # efekty województw i lat (twoways w plm)
        return PanelOLS(dep, exog, entity_effects=True, time_effects=True).fit(**kwargs)
    if key == "re":  # efekty losowe województw
        return RandomEffects(dep, exog_const).fit(**kwargs)
    if key == "re_year":  # RE z efektami lat jako zmiennymi zero-jedynkowymi
        return RandomEffects(dep, pd.concat([exog_const, year_dummies(frame)], axis=1)).fit(**kwargs)
    if key == "fd":  # pierwsze różnice bez efektów lat
        return FirstDifferenceOLS(dep, exog).fit(**kwargs)
    if key == "fd_time":  # pierwsze różnice z efektami lat
        diff = first_difference(frame, [y, *x])  # różnice zmiennych
        return PanelOLS(diff[y], diff[x], time_effects=True).fit(**kwargs)
    raise ValueError(f"Nieznany model: {key!r}")


def fit_models(
    frame: pd.DataFrame,
    y: str = Y_DEFAULT,
    x: list[str] | None = None,
    cov: str = "clustered",
    bandwidth: int | None = None,
    keys: list[str] | None = None,
) -> dict:
    """Estymuje wszystkie (lub wybrane) modele z MODEL_LABELS tym samym estymatorem wariancji."""
    fits = {}  # klucz modelu -> wyniki
    for key in keys or list(MODEL_LABELS):  # kolejność jak w MODEL_LABELS
        fits[key] = fit_one(frame, key, y, x, cov, bandwidth)  # jeden model
        logger.info("Model %s: N = %s", key, fits[key].nobs)
    return fits


def coef_table(fits: dict, terms: list[str] | None = None) -> pd.DataFrame:
    """Tabela długa: jeden wiersz = model x zmienna (współczynnik, błąd, t, p, przedział ufności)."""
    terms = list(terms or X_DEFAULT)  # zmienne w tabeli (bez stałej i lat)
    rows = []  # zbierane wiersze
    for key, res in fits.items():  # po modelach
        ci = res.conf_int()  # przedziały 95%
        for term in terms:  # po zmiennych
            rows.append(
                {
                    "model": key,
                    "term": term,
                    "coef": res.params[term],
                    "se": res.std_errors[term],
                    "t": res.tstats[term],
                    "p": res.pvalues[term],
                    "ci_low": ci.loc[term, "lower"],
                    "ci_high": ci.loc[term, "upper"],
                    "nobs": int(res.nobs),
                    "r2": res.rsquared,
                }
            )
    return pd.DataFrame(rows)


def format_wide(table: pd.DataFrame) -> pd.DataFrame:
    """Tabela do czytania: wiersze = zmienne, kolumny = modele, komórka = 'współczynnik (błąd)***'."""
    stars = np.select([table["p"] < 0.01, table["p"] < 0.05, table["p"] < 0.10], ["***", "**", "*"], "")
    text = table["coef"].map("{:.3f}".format) + stars + " (" + table["se"].map("{:.3f}".format) + ")"
    wide = table.assign(text=text).pivot(index="term", columns="model", values="text")  # układ jak w stargazer
    order = [k for k in MODEL_LABELS if k in wide.columns]  # kolejność kolumn
    return wide.loc[[t for t in X_DEFAULT if t in wide.index], order].rename(columns=MODEL_LABELS)


def cov_comparison(
    frame: pd.DataFrame,
    key: str = "fe_time",
    y: str = Y_DEFAULT,
    x: list[str] | None = None,
    bandwidth: int | None = None,
) -> pd.DataFrame:
    """Te same współczynniki, cztery estymatory wariancji: błędy standardowe i wartości p obok siebie."""
    parts = []  # po jednej tabeli na estymator
    for cov in COV_LABELS:  # klasyczny, robust, klaster, Driscoll-Kraay
        res = fit_one(frame, key, y, x, cov, bandwidth)  # ten sam model
        part = coef_table({key: res}, x).set_index("term")[["coef", "se", "p"]]  # kluczowe kolumny
        parts.append(part.rename(columns={"se": f"se_{cov}", "p": f"p_{cov}"}).drop(columns="coef" if parts else []))
    return pd.concat(parts, axis=1)


def _demean_nt(a: np.ndarray, time_effects: bool = True) -> np.ndarray:
    """Usuwa efekty województw (wiersze) i, opcjonalnie, lat (kolumny) z tablicy (..., N, T)."""
    out = a - a.mean(axis=-1, keepdims=True)  # efekty województw
    if time_effects:  # dodatkowo efekty lat: x - x_i. - x_.t + x..
        out = out - a.mean(axis=-2, keepdims=True) + a.mean(axis=(-2, -1), keepdims=True)
    return out


def _cluster_t(xd: np.ndarray, yd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS na danych po usunięciu efektów; zwraca współczynniki i błędy klastrowane po województwie (CR1)."""
    n_units = xd.shape[0]  # liczba klastrów G
    xtx_inv = np.linalg.inv(np.einsum("ntk,ntl->kl", xd, xd))  # (X'X)^-1
    beta = np.einsum("ntk,bnt->bk", xd, yd) @ xtx_inv  # współczynniki dla każdej próby bootstrap
    resid = yd - np.einsum("ntk,bk->bnt", xd, beta)  # reszty
    score = np.einsum("ntk,bnt->bnk", xd, resid)  # sumy X*e w klastrach
    meat = np.einsum("bnk,bnl->bkl", score, score)  # środek kanapki
    var = xtx_inv @ meat @ xtx_inv * n_units / (n_units - 1)  # wariancja z korektą G/(G-1)
    return beta, np.sqrt(np.einsum("bkk->bk", var))  # współczynniki i błędy standardowe


def wild_cluster_bootstrap(
    frame: pd.DataFrame,
    y: str = Y_DEFAULT,
    x: list[str] | None = None,
    reps: int = 9999,
    seed: int = 42,
    time_effects: bool = True,
    ci: bool = True,
    alpha: float = 0.05,
    annihilator: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Wild cluster bootstrap-t z wagami Webba (przy 16 klastrach lepszy niż zwykłe błędy klastrowane).

    Wartość p: hipoteza zerowa nałożona na reszty. Przedział ufności: bootstrap-t bez nakładania H0.
    Model: FE województw (i lat, gdy time_effects = True); panel zbalansowany i posortowany.
    annihilator: macierz (NT x NT) usuwająca dowolną strukturę efektów stałych (patrz effects_annihilator);
    gdy podana, zastępuje time_effects.
    """
    x = list(x or X_DEFAULT)  # zmienne objaśniające
    n_units = frame.index.get_level_values("unit_id").nunique()  # liczba klastrów
    n_years = frame.index.get_level_values("rok").nunique()  # liczba okresów
    yy = frame[y].to_numpy().reshape(n_units, n_years)  # (N, T); ramka jest posortowana
    xx = frame[x].to_numpy().reshape(n_units, n_years, len(x))  # (N, T, k)
    def demean(a: np.ndarray) -> np.ndarray:
        """Usuwa efekty stałe z tablicy (..., N, T)."""
        if annihilator is None:  # standardowo: efekty województw (i lat)
            return _demean_nt(a, time_effects)
        return (a.reshape(*a.shape[:-2], -1) @ annihilator).reshape(a.shape)  # dowolna struktura efektów

    xd = demean(xx.transpose(2, 0, 1)).transpose(1, 2, 0)  # X bez efektów
    yd = demean(yy)  # y bez efektów
    beta0, se0 = _cluster_t(xd, yd[None])  # oszacowanie na oryginalnych danych
    t0 = beta0 / se0  # statystyki t
    rng = np.random.default_rng(seed)  # powtarzalność wyników
    webb = (np.sqrt([1.5, 1.0, 0.5]) * np.array([[-1], [1]])).ravel()  # sześć wag Webba
    p_boot = []  # wartości p per zmienna
    for j in range(len(x)):  # test H0: beta_j = 0
        x_r = np.delete(xd, j, axis=2)  # model z ograniczeniem
        if x_r.shape[2] > 0:  # są inne zmienne
            b_r = np.linalg.lstsq(x_r.reshape(-1, x_r.shape[2]), yd.ravel(), rcond=None)[0]
            fitted = x_r @ b_r  # wartości dopasowane przy H0
        else:  # jedyna zmienna: H0 oznacza zero
            fitted = np.zeros_like(yd)
        w = rng.choice(webb, size=(reps, n_units, 1))  # waga stała w obrębie klastra
        y_star = demean(fitted[None] + (yd - fitted)[None] * w)  # próby bootstrap
        b_star, se_star = _cluster_t(xd, y_star)  # współczynniki i błędy z prób
        p_boot.append(float(np.mean(np.abs(b_star[:, j] / se_star[:, j]) >= abs(t0[0, j]))))
    out = pd.DataFrame(
        {"coef": beta0[0], "se_cluster": se0[0], "t_cluster": t0[0], "p_boot": p_boot}, index=pd.Index(x, name="term")
    )
    if ci:  # przedział ufności: bootstrap-t bez nakładania H0
        fitted_u = xd @ beta0[0]  # dopasowanie z oszacowanych współczynników
        w = rng.choice(webb, size=(reps, n_units, 1))  # nowe wagi
        y_u = demean(fitted_u[None] + (yd - fitted_u)[None] * w)
        b_u, se_u = _cluster_t(xd, y_u)  # próby bootstrap
        q_lo, q_hi = np.quantile((b_u - beta0) / se_u, [alpha / 2, 1 - alpha / 2], axis=0)  # kwantyle t*
        out["ci_low"] = beta0[0] - q_hi * se0[0]  # dolny koniec
        out["ci_high"] = beta0[0] - q_lo * se0[0]  # górny koniec
    return out


# ---------------------------------------------------------------------------
# Porcja 3: wybór FE vs RE (Hausman, Mundlak)
# ---------------------------------------------------------------------------


@dataclass
class HausmanResult:
    """Wynik klasycznego testu Hausmana (odpowiednik phtest w plm)."""

    stat: float  # statystyka H (może być bezsensowna, gdy valid = False)
    df: int  # liczba porównywanych współczynników
    p_value: float  # p z rozkładu chi2; NaN, gdy test jest nieprawidłowy
    eigenvalues: np.ndarray  # wartości własne V_FE - V_RE
    valid: bool  # czy V_FE - V_RE jest dodatnio określona
    table: pd.DataFrame  # współczynniki FE, RE, różnica i błędy standardowe


@dataclass
class MundlakResult:
    """Wynik testu Mundlaka: łączna istotność średnich zmiennych w modelu RE."""

    wald: float  # statystyka Walda
    df: int  # liczba restrykcji
    p_chi2: float  # p z rozkładu chi2 (asymptotyczne)
    p_f: float  # p z wersji F(q, G-1), ostrożniejsze przy małej liczbie klastrów
    table: pd.DataFrame  # współczynniki przy średnich jednostek


def _fe_and_re(frame: pd.DataFrame, y: str, x: list[str], time_effects: bool, **fit_kwargs):
    """Estymuje parę FE i RE tą samą specyfikacją (z efektami lat albo bez)."""
    exog = frame[x]  # zmienne objaśniające
    if time_effects:  # FE z efektami lat vs RE z zmiennymi zero-jedynkowymi lat
        fe = PanelOLS(frame[y], exog, entity_effects=True, time_effects=True).fit(**fit_kwargs)
        re_x = pd.concat([exog.assign(const=1.0), year_dummies(frame)], axis=1)
    else:  # bez efektów lat
        fe = PanelOLS(frame[y], exog, entity_effects=True).fit(**fit_kwargs)
        re_x = exog.assign(const=1.0)
    return fe, RandomEffects(frame[y], re_x).fit(**fit_kwargs)


def hausman_test(
    frame: pd.DataFrame, y: str = Y_DEFAULT, x: list[str] | None = None, time_effects: bool = True
) -> HausmanResult:
    """
    Klasyczny test Hausmana: H = d' (V_FE - V_RE)^-1 d, d = b_FE - b_RE, H ~ chi2(k).

    Wymaga klasycznych błędów standardowych (RE ma być efektywny). Gdy V_FE - V_RE
    nie jest dodatnio określona, wynik jest nieprawidłowy: p = NaN, valid = False.
    """
    x = list(x or X_DEFAULT)  # współczynniki do porównania (bez stałej i lat)
    fe, re = _fe_and_re(frame, y, x, time_effects, cov_type="unadjusted")  # klasyczne wariancje
    diff = (fe.params[x] - re.params[x]).to_numpy()  # d = b_FE - b_RE
    v_diff = (fe.cov.loc[x, x] - re.cov.loc[x, x]).to_numpy()  # V_FE - V_RE
    eig = np.linalg.eigvalsh((v_diff + v_diff.T) / 2)  # wartości własne (macierz symetryczna)
    valid = bool(eig.min() > 0)  # dodatnia określoność
    stat = float(diff @ np.linalg.solve(v_diff, diff))  # H (bez pseudoodwrotności)
    table = pd.DataFrame(
        {
            "b_fe": fe.params[x],
            "b_re": re.params[x],
            "roznica": fe.params[x] - re.params[x],
            "se_fe": fe.std_errors[x],
            "se_re": re.std_errors[x],
        }
    )
    p_value = float(stats.chi2.sf(stat, len(x))) if valid else float("nan")  # p tylko dla poprawnego testu
    return HausmanResult(stat, len(x), p_value, eig, valid, table)


def mundlak_test(
    frame: pd.DataFrame,
    y: str = Y_DEFAULT,
    x: list[str] | None = None,
    time_effects: bool = True,
    cov: str = "clustered",
) -> MundlakResult:
    """
    Test Mundlaka: do RE dodajemy średnie zmiennych w obrębie województwa i testujemy, czy są łącznie zerowe.

    H0: efekty województw nie są skorelowane z X (RE zgodny). Odporny na autokorelację
    i heteroskedastyczność, gdy użyjemy błędów klastrowanych.
    """
    x = list(x or X_DEFAULT)  # zmienne objaśniające
    means = frame[x].groupby(level="unit_id").transform("mean").add_suffix("_srednia")  # x-bar_i
    parts = [frame[x], means, pd.Series(1.0, index=frame.index, name="const")]  # X, średnie, stała
    if time_effects:  # efekty lat jako zmienne zero-jedynkowe
        parts.append(year_dummies(frame))
    res = RandomEffects(frame[y], pd.concat(parts, axis=1)).fit(**_cov_kwargs(cov))  # RE rozszerzony
    cols = list(means.columns)  # testowane współczynniki
    beta = res.params[cols].to_numpy()  # oszacowania przy średnich
    cov_mat = res.cov.loc[cols, cols].to_numpy()  # ich macierz wariancji
    wald = float(beta @ np.linalg.solve(cov_mat, beta))  # statystyka Walda
    n_clusters = frame.index.get_level_values("unit_id").nunique()  # G
    q = len(cols)  # liczba restrykcji
    table = pd.DataFrame({"coef": res.params[cols], "se": res.std_errors[cols], "p": res.pvalues[cols]})
    return MundlakResult(
        wald, q, float(stats.chi2.sf(wald, q)), float(stats.f.sf(wald / q, q, n_clusters - 1)), table
    )


def _test_row(test: str, spec: str, stat: float, df: int, p: float, note: str) -> dict:
    """Jeden wiersz zestawienia testów (stałe nazwy kolumn)."""
    return {"test": test, "specyfikacja": spec, "statystyka": stat, "df": df, "p": p, "uwaga": note}


def fe_vs_re_summary(frame: pd.DataFrame, y: str = Y_DEFAULT, x: list[str] | None = None) -> pd.DataFrame:
    """Zestawienie testów FE vs RE: Hausman i Mundlak, z efektami lat i bez."""
    n_clusters = frame.index.get_level_values("unit_id").nunique()  # liczba klastrów G
    rows = []  # wiersze zestawienia
    for time_effects in (True, False):  # dwie wersje specyfikacji
        label = "z efektami lat" if time_effects else "bez efektów lat"
        h = hausman_test(frame, y, x, time_effects)  # Hausman
        if h.valid:  # prawidłowy test: statystyka i p
            rows.append(_test_row("Hausman (klasyczny)", label, h.stat, h.df, h.p_value, "OK"))
        else:  # nieprawidłowy test: statystyki nie pokazujemy jako wyniku
            note = (
                f"V_FE - V_RE nie jest dodatnio określona (min wart. własna {h.eigenvalues.min():.5f}); "
                f"surowa statystyka {h.stat:.1f} bez interpretacji"
            )
            rows.append(_test_row("Hausman (klasyczny)", label, float("nan"), h.df, h.p_value, note))
        m = mundlak_test(frame, y, x, time_effects)  # Mundlak
        rows.append(_test_row("Mundlak (klaster, chi2)", label, m.wald, m.df, m.p_chi2, "asymptotyczny"))
        rows.append(
            _test_row("Mundlak (klaster, F)", label, m.wald / m.df, m.df, m.p_f, f"F(q, G-1), G-1 = {n_clusters - 1}")
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Porcja 3b: różnice między województwami
# ---------------------------------------------------------------------------


def between_fit(frame: pd.DataFrame, y: str = Y_DEFAULT, x: list[str] | None = None):
    """Estymator między województwami (BetweenOLS): regresja średnich z lat na średnich z lat, 16 punktów."""
    x = list(x or X_DEFAULT)  # zmienne objaśniające
    return BetweenOLS(frame[y], frame[x].assign(const=1.0)).fit(cov_type="unadjusted", debiased=True)


def _ols_hc3(y: np.ndarray, x: np.ndarray) -> dict:
    """OLS z błędami HC3 (zalecanymi przy małej próbie) i klasycznymi; wartości p z rozkładu t(n - k)."""
    n_obs, n_par = x.shape  # liczba punktów i parametrów
    xtx_inv = np.linalg.inv(x.T @ x)  # (X'X)^-1
    beta = xtx_inv @ x.T @ y  # współczynniki
    resid = y - x @ beta  # reszty
    lever = np.einsum("ij,jk,ik->i", x, xtx_inv, x)  # dźwignie h_ii
    meat = x.T @ (x * (resid**2 / (1 - lever) ** 2)[:, None])  # środek kanapki HC3
    se_hc3 = np.sqrt(np.diag(xtx_inv @ meat @ xtx_inv))  # błędy HC3
    se_classic = np.sqrt(np.diag(xtx_inv) * (resid @ resid) / (n_obs - n_par))  # błędy klasyczne
    df_resid = n_obs - n_par  # stopnie swobody
    return {
        "coef": beta,
        "se_hc3": se_hc3,
        "p_hc3": 2 * stats.t.sf(np.abs(beta / se_hc3), df_resid),
        "p_klasyczne": 2 * stats.t.sf(np.abs(beta / se_classic), df_resid),
        "r2": 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean())),
        "n": n_obs,
    }


def between_table(frame: pd.DataFrame, y: str = Y_DEFAULT, x: list[str] | None = None) -> pd.DataFrame:
    """
    Różnice między województwami (opisowo): średnie z lat na średnich z lat, wszystkie zmienne razem i osobno.

    16 punktów i silnie skorelowane zmienne, więc nie ma tu mowy o przyczynowości. Błędy HC3, rozkład t(n - k).
    """
    x = list(x or X_DEFAULT)  # zmienne objaśniające
    means = frame[[y, *x]].groupby(level="unit_id").mean()  # średnie z lat, jedno województwo = jeden punkt
    names = frame["unit_name"].groupby(level="unit_id").first().str.upper()  # nazwy do filtru
    specs = [("wszystkie zmienne", means, x)]  # (nazwa, dane, zmienne)
    specs += [(f"osobno: {_term_label(v)}", means, [v]) for v in x]  # jedna zmienna na raz
    specs.append(("wszystkie zmienne, bez Mazowieckiego", means[names != "MAZOWIECKIE"], x))
    rows = []  # wiersze tabeli
    for name, data, xs in specs:  # po specyfikacjach
        design = np.column_stack([np.ones(len(data)), data[xs].to_numpy()])  # stała + zmienne
        fit = _ols_hc3(data[y].to_numpy(), design)  # współczynniki i błędy
        for j, term in enumerate(xs, start=1):  # bez stałej
            rows.append(
                {
                    "specyfikacja": name,
                    "zmienna": _term_label(term),
                    "coef": fit["coef"][j],
                    "se_hc3": fit["se_hc3"][j],
                    "p_hc3": fit["p_hc3"][j],
                    "p_klasyczne": fit["p_klasyczne"][j],
                    "r2": fit["r2"],
                    "n": fit["n"],
                }
            )
    return pd.DataFrame(rows)


def jump_share(frame: pd.DataFrame, col: str = "ln_ludnosc") -> pd.Series:
    """Udział (w %) każdego roku w sumie kwadratów rocznych zmian zmiennej, po usunięciu wspólnej zmiany roku."""
    change = frame[col].groupby(level="unit_id").diff().dropna()  # zmiana rok do roku w województwie
    change = change - change.groupby(level="rok").transform("mean")  # bez wspólnej zmiany roku
    squares = (change**2).groupby(level="rok").sum()  # suma kwadratów w roku
    return squares / squares.sum() * 100  # udział w %


# ---------------------------------------------------------------------------
# Porcja 4: diagnostyka i wybór błędów standardowych
# ---------------------------------------------------------------------------


def vif_table(frame: pd.DataFrame, x: list[str] | None = None) -> pd.DataFrame:
    """VIF surowy i po usunięciu efektów województw i lat (ten drugi dotyczy modelu FE z latami)."""
    x = list(x or X_DEFAULT)  # zmienne objaśniające

    def _vif(values: pd.DataFrame) -> pd.Series:
        """VIF_j = j-ty element przekątnej odwrotności macierzy korelacji."""
        corr_inv = np.linalg.inv(np.corrcoef(values.to_numpy(), rowvar=False))  # odwrotność korelacji
        return pd.Series(np.diag(corr_inv), index=values.columns)

    return pd.DataFrame({"vif_surowy": _vif(frame[x]), "vif_po_efektach": _vif(two_way_demean(frame, x))})


def _resid_matrix(res, frame: pd.DataFrame) -> np.ndarray:
    """Reszty modelu jako macierz (N województw, T lat); panel zbalansowany i posortowany."""
    n_units = frame.index.get_level_values("unit_id").nunique()  # liczba województw
    return res.resids.sort_index().to_numpy().reshape(n_units, -1)  # (N, T)


def wooldridge_autocorrelation(frame: pd.DataFrame, y: str = Y_DEFAULT, x: list[str] | None = None) -> dict:
    """
    Test Wooldridge'a (Drukker 2003) na autokorelację składnika losowego.

    Reszty z regresji pierwszych różnic (z efektami lat) regresujemy na ich opóźnieniu, bez stałej.
    Przy braku autokorelacji w poziomach współczynnik wynosi -0,5 (H0). Błędy klastrowane po województwie.
    """
    x = list(x or X_DEFAULT)  # zmienne objaśniające
    res = fit_one(frame, "fd_time", y, x, "unadjusted")  # model pierwszych różnic z efektami lat
    e = res.resids.sort_index()  # reszty modelu FD
    lag = e.groupby(level="unit_id").shift(1)  # opóźnienie w obrębie województwa
    ok = lag.notna()  # pierwsze obserwacje nie mają opóźnienia
    e, lag = e[ok], lag[ok]  # próbka do regresji pomocniczej
    rho = float((lag * e).sum() / (lag**2).sum())  # współczynnik regresji bez stałej
    score = (lag * (e - rho * lag)).groupby(level="unit_id").sum()  # sumy w klastrach
    n_clusters = score.size  # G
    var = float((score**2).sum()) / float((lag**2).sum()) ** 2 * n_clusters / (n_clusters - 1)  # wariancja CR1
    t_stat = (rho + 0.5) / np.sqrt(var)  # test H0: rho = -0,5
    return {"rho_fd": rho, "t": float(t_stat), "p": float(2 * stats.t.sf(abs(t_stat), n_clusters - 1))}


def groupwise_heteroskedasticity(res, frame: pd.DataFrame) -> dict:
    """Zmodyfikowany test Walda (Greene) na różne wariancje reszt w województwach; H0: równe wariancje."""
    e = _resid_matrix(res, frame)  # reszty (N, T)
    n_units, n_years = e.shape  # wymiary
    s2 = (e**2).mean(axis=1)  # wariancja reszt w każdym województwie
    v = ((e**2 - s2[:, None]) ** 2).sum(axis=1) / (n_years * (n_years - 1))  # wariancja estymatora s2
    wald = float((((s2 - s2.mean()) ** 2) / v).sum())  # statystyka Walda
    return {"chi2": wald, "df": n_units, "p": float(stats.chi2.sf(wald, n_units))}


def pesaran_cd(res, frame: pd.DataFrame) -> dict:
    """Test Pesarana CD na zależność przekrojową reszt (H0: brak korelacji między województwami)."""
    e = _resid_matrix(res, frame)  # reszty (N, T)
    n_units, n_years = e.shape  # wymiary
    corr = np.corrcoef(e)  # korelacje między województwami w czasie
    upper = corr[np.triu_indices(n_units, k=1)]  # pary i < j
    cd = float(np.sqrt(2 * n_years / (n_units * (n_units - 1))) * upper.sum())  # statystyka CD
    return {"CD": cd, "p": float(2 * stats.norm.sf(abs(cd))), "srednia_korelacja": float(upper.mean())}


def diagnostics_summary(frame: pd.DataFrame, y: str = Y_DEFAULT, x: list[str] | None = None) -> pd.DataFrame:
    """Zestawienie diagnostyki reszt: autokorelacja, heteroskedastyczność, zależność przekrojowa."""
    x = list(x or X_DEFAULT)  # zmienne objaśniające
    fe_time = fit_one(frame, "fe_time", y, x, "unadjusted")  # model główny
    fe_only = fit_one(frame, "fe", y, x, "unadjusted")  # FE bez efektów lat (CD bez maskowania wspólnych szoków)
    w = wooldridge_autocorrelation(frame, y, x)  # autokorelacja
    h = groupwise_heteroskedasticity(fe_time, frame)  # heteroskedastyczność grupowa
    cd1 = pesaran_cd(fe_time, frame)  # CD, FE z latami
    cd0 = pesaran_cd(fe_only, frame)  # CD, FE bez lat
    rows = [  # (test, statystyka, p, opis)
        ("Wooldridge (autokorelacja)", w["t"], w["p"], f"rho w różnicach = {w['rho_fd']:.3f} (H0: -0,5)"),
        ("Greene (heteroskedastyczność grupowa)", h["chi2"], h["p"], f"chi2({h['df']})"),
        ("Pesaran CD (FE + lata)", cd1["CD"], cd1["p"], f"średnia korelacja = {cd1['srednia_korelacja']:.3f}"),
        ("Pesaran CD (FE bez lat)", cd0["CD"], cd0["p"], f"średnia korelacja = {cd0['srednia_korelacja']:.3f}"),
    ]
    return pd.DataFrame(rows, columns=["test", "statystyka", "p", "opis"])


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Losowa permutacja bez punktów stałych (każde województwo dostaje cudze X)."""
    while True:  # losujemy do skutku (średnio ok. 2,7 prób)
        perm = rng.permutation(n)
        if not (perm == np.arange(n)).any():
            return perm


PLACEBO_VARIANTS = {  # nazwa -> (estymator wariancji, szerokość okna)
    "klasyczny": ("unadjusted", None),
    "odporny": ("robust", None),
    "klaster": ("clustered", None),
    "Driscoll-Kraay (okno 2, domyślne)": ("kernel", None),
    "Driscoll-Kraay (okno 4)": ("kernel", 4),
}


def _placebo_draw(task: tuple) -> dict[str, int]:
    """Jedno losowanie placebo: liczba odrzuceń H0 (wśród współczynników) dla każdego estymatora."""
    shuffled, y, x, boot_reps, boot_seed, alpha = task  # ramka z przemieszanym X i parametry
    hits = {}  # nazwa estymatora -> liczba odrzuceń
    for name, (cov, bandwidth) in PLACEBO_VARIANTS.items():  # estymatory analityczne
        res = fit_one(shuffled, "fe_time", y, x, cov, bandwidth)
        hits[name] = int((res.pvalues[x] < alpha).sum())
    boot = wild_cluster_bootstrap(shuffled, y, x, reps=boot_reps, seed=boot_seed, ci=False)
    hits["wild bootstrap"] = int((boot["p_boot"] < alpha).sum())
    return hits


def placebo_size(
    frame: pd.DataFrame,
    y: str = Y_DEFAULT,
    x: list[str] | None = None,
    reps: int = 500,
    boot_reps: int = 399,
    alpha: float = 0.05,
    seed: int = 123,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """
    Symulacja placebo: przypisujemy każdemu województwu losowo cudze szeregi X (y bez zmian).

    Prawdziwy efekt wynosi wtedy zero, więc odsetek odrzuceń H0 powinien wynosić ok. alpha.
    Odsetek większy od alpha oznacza zbyt optymistyczne błędy standardowe (zbyt częste fałszywe odkrycia).
    Błąd Monte Carlo odsetka około 5% to ok. sqrt(0,05 * 0,95 / reps), czyli ok. 1 p.p. przy 500 losowaniach.
    Losowania są generowane sekwencyjnie z jednego ziarna, więc wynik nie zależy od n_jobs.
    """
    x = list(x or X_DEFAULT)  # zmienne objaśniające
    rng = np.random.default_rng(seed)  # powtarzalność
    n_units = frame.index.get_level_values("unit_id").nunique()  # liczba województw
    n_years = frame.index.get_level_values("rok").nunique()  # liczba lat
    base = frame[x].to_numpy().reshape(n_units, n_years, len(x))  # X jako (N, T, k)
    tasks = []  # parametry wszystkich losowań (generowane sekwencyjnie)
    for _ in range(reps):
        shuffled = frame.copy()  # kopia ramki
        shuffled[x] = base[_derangement(n_units, rng)].reshape(-1, len(x))  # X przypisane innym województwom
        tasks.append((shuffled, y, x, boot_reps, int(rng.integers(1_000_000)), alpha))
    totals = {name: 0 for name in [*PLACEBO_VARIANTS, "wild bootstrap"]}  # liczniki odrzuceń
    start = time.perf_counter()  # początek pomiaru czasu

    def _collect(results) -> None:
        """Sumuje wyniki losowań i raportuje postęp."""
        for i, hits in enumerate(results):
            for name, count in hits.items():
                totals[name] += count
            if (i + 1) % 25 == 0 or i == 0:  # postęp co 25 losowań
                elapsed = time.perf_counter() - start  # czas od początku
                eta = elapsed / (i + 1) * (reps - i - 1)  # szacowany czas do końca
                logger.info("Placebo %s/%s, upłynęło %.0f s, do końca ok. %.0f s", i + 1, reps, elapsed, eta)

    if n_jobs > 1:  # równolegle (osobne procesy; kolejność wyników zachowana)
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            _collect(pool.map(_placebo_draw, tasks, chunksize=5))
    else:  # sekwencyjnie
        _collect(map(_placebo_draw, tasks))
    trials = reps * len(x)  # liczba testowanych współczynników
    return pd.DataFrame({"odsetek_odrzucen": {k: v / trials for k, v in totals.items()}}).assign(cel=alpha)


# ---------------------------------------------------------------------------
# Porcja 5: odporność
# ---------------------------------------------------------------------------

TERM_NAMES = {  # fragment nazwy kolumny -> etykieta do tabel
    "pkb": "PKB per capita",
    "wynagrodz": "Wynagrodzenia",
    "inwest": "Inwestycje na mieszkańca",
    "ludnosc": "Ludność",
}


def _term_label(term: str) -> str:
    """Wspólna etykieta zmiennej niezależnie od transformacji (ln_, _indeks)."""
    for key, label in TERM_NAMES.items():  # dopasowanie po fragmencie nazwy
        if key in term:
            return label
    return term


def lag_regressors(frame: pd.DataFrame, x: list[str]) -> pd.DataFrame:
    """Zmienne objaśniające opóźnione o rok w obrębie województwa; pierwszy rok znika."""
    out = frame.copy()  # kopia
    out[x] = frame[x].groupby(level="unit_id").shift(1)  # x_{t-1}
    return out.dropna(subset=x)  # usuwa rok bez opóźnienia


def robustness_table(frame: pd.DataFrame, reps: int = 4999, seed: int = 42) -> pd.DataFrame:
    """
    Model główny i warianty odporności, każdy z wild cluster bootstrap (p i przedział ufności).

    "Pierwsze różnice + efekty lat" to ten sam model co 'fd_time' w fit_models; wariant z dryfem dodatkowo
    usuwa stałe województw z różnic (w poziomach: liniowe trendy województw).
    Kolumna 'skala': 'elastycznosc' = współczynniki porównywalne z modelem głównym (logarytmy),
    'inna' = inne jednostki (p.p., indeksy), nie porównywać wprost.
    """
    x = list(X_DEFAULT)  # logarytmy
    # wskaźniki względne (średnia = 100) zmiennych objaśniających; bezrobocie jest zmienną objaśnianą
    x_idx = [f"{c}_indeks" for c in MODEL_VARS if c != "bezrobocie"]
    not_mazowieckie = frame["unit_name"].str.upper() != "MAZOWIECKIE"  # filtr województwa
    years = frame.index.get_level_values("rok")  # rok do filtrów okresów
    scenarios = [  # (nazwa, ramka, y, x, model, skala)
        ("Model główny: FE województw i lat", frame, Y_DEFAULT, x, "fe_time", "elastycznosc"),
        ("Bez województwa mazowieckiego", frame[not_mazowieckie], Y_DEFAULT, x, "fe_time", "elastycznosc"),
        ("Bez roku 2020", frame[years != 2020], Y_DEFAULT, x, "fe_time", "elastycznosc"),
        ("Okres 2004-2008", frame[years <= 2008], Y_DEFAULT, x, "fe_time", "elastycznosc"),
        ("Okres 2009-2024", frame[years >= 2009], Y_DEFAULT, x, "fe_time", "elastycznosc"),
        ("Regresory opóźnione o rok", lag_regressors(frame, x), Y_DEFAULT, x, "fe_time", "elastycznosc"),
        ("Bez ln_ludnosc", frame, Y_DEFAULT, [c for c in x if c != "ln_ludnosc"], "fe_time", "elastycznosc"),
        ("Pierwsze różnice + efekty lat", None, Y_DEFAULT, x, "fd_time", "elastycznosc"),
        ("Pierwsze różnice + efekty lat i dryf województw", None, Y_DEFAULT, x, "fd_drift", "elastycznosc"),
        ("Bezrobocie w p.p. (poziomy)", frame, "bezrobocie", x, "fe_time", "inna"),
        ("Wskaźniki względne, FE województw", frame, "bezrobocie_indeks", x_idx, "fe", "inna"),
    ]
    parts = []  # tabele per scenariusz
    for name, data, y, xs, model, scale in scenarios:  # po scenariuszach
        annihilator = None  # domyślnie: efekty województw i lat (lub tylko województw dla "fe")
        if model in ("fd_time", "fd_drift"):  # różnice liczymy na pełnej ramce
            data = first_difference(frame, [y, *xs])
        if model == "fd_time":  # różnice z efektami lat, bez stałej województwa (dryfu)
            annihilator, _ = effects_annihilator(data, time_effects=True, unit_effects=False)
        val.raise_if_problems(check_balanced(data), name)  # każdy wariant musi być zbalansowany
        boot = wild_cluster_bootstrap(
            data, y, xs, reps=reps, seed=seed, time_effects=(model != "fe"), annihilator=annihilator
        )
        boot = boot.reset_index().assign(
            scenariusz=name,
            skala=scale,
            nobs=len(data),
            n_wojewodztw=data.index.get_level_values("unit_id").nunique(),
            n_lat=data.index.get_level_values("rok").nunique(),
        )
        boot["zmienna"] = boot["term"].map(_term_label)  # wspólne etykiety
        parts.append(boot)
        logger.info("Odporność: %s (N = %s)", name, len(data))
    cols = ["scenariusz", "zmienna", "coef", "se_cluster", "p_boot", "ci_low", "ci_high"]  # wyniki
    cols += ["nobs", "n_wojewodztw", "n_lat", "skala"]  # opis próby i skala współczynnika
    return pd.concat(parts, ignore_index=True)[cols]


# ---------------------------------------------------------------------------
# Porcja 7: trendy województw i efekty lat osobne dla Polski Wschodniej
# ---------------------------------------------------------------------------


def effects_annihilator(
    frame: pd.DataFrame,
    time_effects: bool = True,
    unit_trends: bool = False,
    east_by_year: bool = False,
    unit_effects: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Macierz M (NT x NT), która usuwa z dowolnej zmiennej efekty stałe wskazane w argumentach.

    Domyślnie: efekty województw. Opcjonalnie: efekty lat, liniowe trendy województw,
    efekty lat osobne dla Polski Wschodniej i pozostałych (east_by_year). unit_effects = False pomija efekty
    województw (model w pierwszych różnicach bez dryfu). Zwraca też rząd macierzy efektów.
    """
    idx = frame.index  # indeks (unit_id, rok), ramka posortowana
    units = pd.factorize(idx.get_level_values("unit_id"))[0]  # numery województw
    years = idx.get_level_values("rok").to_numpy()  # lata
    n = len(frame)  # liczba obserwacji
    unit_dummies = (units[:, None] == np.unique(units)[None, :]).astype(float)  # (n, N)
    parts = [unit_dummies] if unit_effects else []  # efekty województw
    if time_effects:  # wspólne efekty lat
        parts.append((years[:, None] == np.unique(years)[None, :]).astype(float))
    if unit_trends:  # trend liniowy każdego województwa (wyśrodkowany rok)
        parts.append(unit_dummies * (years - years.mean())[:, None])
    if east_by_year:  # efekty lat osobno dla dwóch grup
        east = frame["unit_name"].str.upper().isin(EASTERN_POLAND).to_numpy()  # Polska Wschodnia
        year_dummies_all = (years[:, None] == np.unique(years)[None, :]).astype(float)  # (n, T)
        parts.append(year_dummies_all * east[:, None])
        parts.append(year_dummies_all * (~east)[:, None])
    design = np.hstack(parts)  # wszystkie efekty
    u, sing, _ = np.linalg.svd(design, full_matrices=False)  # rozkład SVD (kolumny efektów bywają zależne)
    rank = int((sing > sing.max() * 1e-10).sum())  # rząd z jawnym progiem: odcina szum numeryczny
    basis = u[:, :rank]  # ortonormalna baza przestrzeni efektów
    return np.eye(n) - basis @ basis.T, rank  # M = I - Q Q'


EFFECT_SPECS = {  # nazwa -> argumenty effects_annihilator
    "FE województw i lat (model główny)": {},
    "+ trendy liniowe województw": {"unit_trends": True},
    "FE województw + lata osobno dla Polski Wschodniej": {"time_effects": False, "east_by_year": True},
    "+ trendy województw i lata osobno dla Polski Wschodniej": {
        "time_effects": False,
        "unit_trends": True,
        "east_by_year": True,
    },
}


def spec_residuals(frame: pd.DataFrame, y: str, x: list[str], annihilator: np.ndarray) -> pd.Series:
    """Reszty modelu z efektami opisanymi macierzą M (po usunięciu efektów), z indeksem ramki."""
    yd = annihilator @ frame[y].to_numpy()  # y bez efektów
    xd = annihilator @ frame[x].to_numpy()  # X bez efektów
    beta = np.linalg.lstsq(xd, yd, rcond=None)[0]  # współczynniki (twierdzenie Frischa-Waugha-Lovella)
    return pd.Series(yd - xd @ beta, index=frame.index, name="resid")


def effects_specs_table(
    frame: pd.DataFrame, y: str = Y_DEFAULT, reps: int = 4999, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cztery struktury efektów, każda z pełnym zestawem zmiennych i bez ln_ludnosc; wild cluster bootstrap.

    Zwraca (tabela współczynników, ile zmienności X zostaje po usunięciu efektów w %).
    """
    sets = {"pełny zestaw": list(X_DEFAULT), "bez ln_ludnosc": [c for c in X_DEFAULT if c != "ln_ludnosc"]}
    parts, remaining = [], []  # wyniki
    for spec, kwargs in EFFECT_SPECS.items():  # po strukturach efektów
        m, rank = effects_annihilator(frame, **kwargs)  # macierz rzutu
        for set_name, xs in sets.items():  # po zestawach zmiennych
            boot = wild_cluster_bootstrap(frame, y, xs, reps=reps, seed=seed, annihilator=m)
            parts.append(
                boot.reset_index().assign(specyfikacja=spec, zestaw=set_name, nobs=len(frame), liczba_efektow=rank)
            )
        xv = frame[X_DEFAULT].to_numpy()  # zmienność zmiennych objaśniających
        share = ((m @ xv) ** 2).sum(axis=0) / ((xv - xv.mean(axis=0)) ** 2).sum(axis=0) * 100  # % zmienności
        remaining.append(pd.Series(share, index=X_DEFAULT, name=spec))
        logger.info("Struktura efektów: %s (rząd efektów = %s)", spec, rank)
    table = pd.concat(parts, ignore_index=True)
    table["zmienna"] = table["term"].map(_term_label)  # wspólne etykiety
    cols = ["specyfikacja", "zestaw", "zmienna", "coef", "se_cluster", "p_boot", "ci_low", "ci_high"]
    cols += ["nobs", "liczba_efektow"]  # opis próby i liczba absorbowanych efektów
    return table[cols], pd.DataFrame(remaining)


def residual_summary(frame: pd.DataFrame, y: str = Y_DEFAULT, x: list[str] | None = None) -> pd.DataFrame:
    """Dla każdej struktury efektów: odchylenie standardowe reszt i autokorelacja pierwszego rzędu w województwach."""
    x = list(x or X_DEFAULT)  # zmienne objaśniające
    rows = []  # wiersze zestawienia
    for spec, kwargs in EFFECT_SPECS.items():  # po strukturach efektów
        m, rank = effects_annihilator(frame, **kwargs)  # macierz rzutu
        resid = spec_residuals(frame, y, x, m)  # reszty po usunięciu efektów
        lag = resid.groupby(level="unit_id").shift(1)  # reszta z poprzedniego roku
        ok = lag.notna()  # pierwsze lata nie mają opóźnienia
        rows.append(
            {
                "specyfikacja": spec,
                "liczba_efektow": rank,
                "sd_reszt": float(resid.std()),
                "rho_1": float(np.corrcoef(lag[ok], resid[ok])[0, 1]),
            }
        )
    return pd.DataFrame(rows)
