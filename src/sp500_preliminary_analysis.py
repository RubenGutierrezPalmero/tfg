"""
Diagnóstico exploratorio preliminar — S&P 500 (2008–2018)
=========================================================
Anteproyecto de TFG — Modelos de Riesgo Cuantitativo (Universidad CEU San Pablo)
Autor: Rubén Gutiérrez Palmero

Disciplina de datos (anti data-snooping):
- Calentamiento inicial (varianza inicial compartida): 2007-07-02 a 2007-12-31.
- Ventana exploratoria usada aquí:                     2008-01-02 a 2018-12-31.
- Ventana ciega reservada para el TFG (NO se toca):    2019-01-01 a 2026-11-30.
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

# =============================================================================
# Configuración general
# =============================================================================
SEED = 42
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "latex" / "figures"
for carpeta in (DATA_DIR, OUTPUT_DIR, FIG_DIR):
    carpeta.mkdir(parents=True, exist_ok=True)

BURN_IN_START = "2007-07-01"
EXP_START = "2008-01-01"
EXP_END = "2018-12-31"
TRADING_DAYS = 252
ALPHA = 0.975
EWMA_LAMBDA = 0.94

# Colores coherentes con el documento LaTeX
BLUE, TEAL, RED, AMBER, SLATE, GRID = "#0F4C81", "#0D9488", "#B91C1C", "#D97706", "#475569", "#E2E8F0"


# =============================================================================
# 1. Carga de datos (caché reproducible <= 2018-12-31)
# =============================================================================
def load_data() -> pd.DataFrame:
    cache_path = DATA_DIR / "sp500_exploratory_2007_2018.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        descargas = {}
        for col, ticker, adj in [("spy_adj_close", "SPY", True), ("vix", "^VIX", False), ("irx_pct", "^IRX", False)]:
            raw = yf.download(ticker, start=BURN_IN_START, end="2019-01-01", auto_adjust=adj, progress=False)
            serie = raw["Close"].iloc[:, 0] if isinstance(raw.columns, pd.MultiIndex) else raw["Close"]
            descargas[col] = pd.Series(serie.values, index=pd.to_datetime(raw.index), dtype=float)

        df = pd.DataFrame(descargas).loc[:EXP_END].dropna(subset=["spy_adj_close"]).copy()
        df["vix"] = df["vix"].ffill()
        df["irx_pct"] = df["irx_pct"].ffill()
        df.index.name = "date"
        df.to_csv(cache_path)

    assert df.index.max() <= pd.Timestamp(EXP_END), "Error: hay datos posteriores a 2018-12-31."
    df["log_ret"] = np.log(df["spy_adj_close"] / df["spy_adj_close"].shift(1))
    df["d_vix"] = df["vix"].diff()
    return df.dropna(subset=["log_ret"]).copy()


# =============================================================================
# 2. Volatilidad condicional: EWMA y GJR-GARCH(1,1) por máxima verosimilitud
# =============================================================================
def ewma_sigma(returns: np.ndarray, init_var: float, lam: float = EWMA_LAMBDA) -> np.ndarray:
    sigma2 = np.empty(len(returns))
    sigma2[0] = init_var
    for t in range(1, len(returns)):
        sigma2[t] = lam * sigma2[t - 1] + (1.0 - lam) * (returns[t - 1] ** 2)
    return np.sqrt(sigma2)


def _gjr_filter(r_pct: np.ndarray, mu: float, omega: float, alpha: float, gamma: float, beta: float, init_var: float):
    eps = r_pct - mu
    sigma2 = np.empty(len(r_pct))
    sigma2[0] = init_var
    for t in range(1, len(r_pct)):
        e = eps[t - 1]
        sigma2[t] = omega + (alpha + (gamma if e < 0.0 else 0.0)) * (e * e) + beta * sigma2[t - 1]
    return eps, sigma2


def fit_gjr_garch(returns: np.ndarray, init_var_pct2: float, dist: str = "t", symmetric: bool = False) -> dict:
    """Estima GARCH(1,1) o GJR-GARCH(1,1) (Normal o t-Student) con retornos en %."""
    r_pct = returns * 100.0

    def unpack(p):
        mu, omega, alpha = p[0], p[1], p[2]
        gamma = 0.0 if symmetric else p[3]
        beta = p[3] if symmetric else p[4]
        nu = None if dist == "normal" else p[-1]
        return mu, omega, alpha, gamma, beta, nu

    def neg_loglik(p):
        mu, omega, alpha, gamma, beta, nu = unpack(p)
        pers = alpha + 0.5 * gamma + beta
        if omega <= 1e-8 or alpha < 0 or beta < 0 or (alpha + gamma) < 0 or pers >= 0.9995:
            return 1e12
        if nu is not None and not (2.05 < nu <= 100.0):
            return 1e12

        eps, s2 = _gjr_filter(r_pct, mu, omega, alpha, gamma, beta, init_var_pct2)
        if np.any(s2 <= 1e-12) or not np.all(np.isfinite(s2)):
            return 1e12

        if dist == "normal":
            ll = -0.5 * (np.log(2.0 * np.pi) + np.log(s2) + (eps * eps) / s2)
        else:
            c = special.gammaln(0.5 * (nu + 1.0)) - special.gammaln(0.5 * nu) - 0.5 * np.log(np.pi * (nu - 2.0))
            ll = c - 0.5 * np.log(s2) - 0.5 * (nu + 1.0) * np.log1p((eps * eps) / ((nu - 2.0) * s2))
        val = -float(np.sum(ll))
        return val if np.isfinite(val) else 1e12

    # Puntos iniciales y cotas según especificación
    base_starts = [[float(np.mean(r_pct)), 0.03 * init_var_pct2, 0.02, 0.14, 0.86],
                   [0.04, 0.04 * init_var_pct2, 0.01, 0.18, 0.84]]
    bounds = [(-1.0, 1.0), (1e-6, 2.0), (0.0, 0.5), (-0.1, 0.6), (0.0, 0.995)]
    if symmetric:
        base_starts = [[float(np.mean(r_pct)), 0.02 * init_var_pct2, 0.08, 0.88],
                       [0.03, 0.05 * init_var_pct2, 0.12, 0.82]]
        bounds = [(-1.0, 1.0), (1e-6, 2.0), (0.0, 0.5), (0.0, 0.995)]
    if dist == "t":
        base_starts = [s + [6.5] for s in base_starts]
        bounds = bounds + [(2.1, 60.0)]

    constraints = [{"type": "ineq", "fun": lambda p: 0.999 - (unpack(p)[2] + 0.5 * unpack(p)[3] + unpack(p)[4])}]
    if not symmetric:
        constraints.append({"type": "ineq", "fun": lambda p: p[2] + p[3]})

    candidatos = []
    for x0 in base_starts:
        res = optimize.minimize(
            neg_loglik, x0=np.array(x0), method="SLSQP",
            bounds=bounds, constraints=constraints, options={"maxiter": 600, "ftol": 1e-10},
        )
        if res.success and np.isfinite(res.fun) and res.fun < 1e11:
            candidatos.append(res)

    assert candidatos, "No convergió la estimación MLE."
    best = min(candidatos, key=lambda r: r.fun)
    mu, omega, alpha, gamma, beta, nu = unpack(best.x)
    eps, s2 = _gjr_filter(r_pct, mu, omega, alpha, gamma, beta, init_var_pct2)
    z = eps / np.sqrt(s2)

    lb_z = float(acorr_ljungbox(z, lags=[10], return_df=True)["lb_pvalue"].iloc[0])
    var_df = 2 if symmetric else 3
    lb_z2 = float(acorr_ljungbox(z**2, lags=[10], model_df=var_df, return_df=True)["lb_pvalue"].iloc[0])

    return {
        "mu_pct": float(mu), "omega_pct2": float(omega), "alpha": float(alpha),
        "gamma": float(gamma), "beta": float(beta), "nu": None if nu is None else float(nu),
        "persistence": float(alpha + 0.5 * gamma + beta),
        "aic": float(2 * len(best.x) + 2 * best.fun),
        "lb_z_pval": lb_z, "lb_z2_pval": lb_z2,
        "z_skew": float(stats.skew(z)),
        "mu": mu / 100.0, "sigma": np.sqrt(s2) / 100.0, "z": z,
    }


# =============================================================================
# 3. Riesgo de cola (Normal, t-Student, EVT-GPD) y diagnóstico VaR / ES
# =============================================================================
def normal_var_es(alpha: float = ALPHA) -> tuple[float, float]:
    q = float(stats.norm.ppf(alpha))
    return q, float(stats.norm.pdf(q) / (1.0 - alpha))


def student_t_var_es(nu: float, alpha: float = ALPHA) -> tuple[float, float]:
    escala = math.sqrt((nu - 2.0) / nu)
    t_q = float(stats.t.ppf(alpha, df=nu))
    es_t = (float(stats.t.pdf(t_q, df=nu)) / (1.0 - alpha)) * ((nu + t_q**2) / (nu - 1.0))
    return escala * t_q, escala * es_t


def fit_evt_gpd(z: np.ndarray, u_quantile: float = 0.90, alpha: float = ALPHA) -> dict:
    """Ajuste EVT-GPD sobre el 10% de las peores pérdidas estandarizadas Y = -z."""
    y = -z
    u = float(np.quantile(y, u_quantile))
    excesos = y[y > u] - u
    n, n_u = len(y), len(excesos)

    xi, _, scale = stats.genpareto.fit(excesos, floc=0.0)
    if xi >= 1.0:
        raise ValueError(f"Estimación GPD inválida para ES finito: xi={xi:.4f} >= 1.")
    if abs(xi) < 1e-8:
        var_z = u + scale * math.log((n_u / n) / (1.0 - alpha))
        es_z = var_z + scale
    else:
        var_z = u + (scale / xi) * ((((1.0 - alpha) / (n_u / n)) ** (-xi)) - 1.0)
        es_z = (var_z + scale - xi * u) / (1.0 - xi)

    return {"u": u, "n_exc": int(n_u), "xi": float(xi), "scale": float(scale), "var_z": float(var_z), "es_z": float(es_z)}


def eval_tail(losses: np.ndarray, var_s: np.ndarray, es_s: np.ndarray, alpha: float = ALPHA) -> dict:
    """Cuenta excepciones de VaR y calcula el estadístico Z2 de Acerbi-Székely para el ES."""
    hits = (losses > var_s).astype(float)
    z2 = float(1.0 - np.sum(losses * hits / es_s) / (len(losses) * (1.0 - alpha)))
    return {
        "n_exceptions": int(hits.sum()),
        "exception_rate_pct": float(100.0 * hits.mean()),
        "acerbi_z2": z2,
        "mean_es_pct": float(100.0 * np.mean(es_s)),
    }


# =============================================================================
# 4. Figuras vectoriales del anteproyecto
# =============================================================================
def _style_ax(ax, title: str, ylabel: str, grid_axis: str = "both"):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def generate_figures(exp_df, s_ewma, s_gjr_t, var_ewma, gjr_t, gpd, diag):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                         "axes.titleweight": "bold", "axes.edgecolor": "#CBD5E1", "legend.fontsize": 8})

    dates = exp_df.index
    wealth = np.exp(exp_df["log_ret"].cumsum().values)
    run_max = np.maximum(1.0, np.maximum.accumulate(wealth))
    dd_pct = 100.0 * (wealth / run_max - 1.0)
    losses = -exp_df["log_ret"].values

    # Figura 1: Evolución, volatilidad condicional y excepciones EWMA-Normal
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.2, 0.9]})

    axes[0].plot(dates, wealth, color=BLUE, lw=1.35, label="SPY (Índice de riqueza acumulada, base 1,0)")
    axes[0].fill_between(dates, wealth, run_max, color=RED, alpha=0.14, label="Pérdida desde máximos (Drawdown)")
    _style_ax(axes[0], "A. Evolución de SPY (retorno total ajustado) y episodios de estrés — Ventana exploratoria 2008–2018", "Riqueza (base 1)")
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID)

    axes[1].plot(dates, exp_df["vix"].values, color=SLATE, lw=0.9, alpha=0.55, label="VIX (volatilidad implícita, %)")
    axes[1].plot(dates, s_ewma * math.sqrt(TRADING_DAYS) * 100, color=AMBER, lw=1.1, ls="--", label="EWMA ($\\lambda=0{,}94$)")
    axes[1].plot(dates, s_gjr_t * math.sqrt(TRADING_DAYS) * 100, color=BLUE, lw=1.3, label="GJR-GARCH(1,1)-$t$")
    axes[1].set_ylim(0, 108)
    _style_ax(axes[1], "B. Volatilidad condicional anualizada (EWMA vs. GJR-GARCH(1,1)-$t$) frente a volatilidad implícita (VIX)", "Volatilidad anual (%)")
    axes[1].legend(loc="upper right", ncol=3, frameon=True, facecolor="white", edgecolor=GRID)

    exc = losses > var_ewma
    axes[2].plot(dates, dd_pct, color=RED, lw=1.1, label="Drawdown SPY (%)")
    axes[2].scatter(dates[exc], dd_pct[exc], color=RED, s=11, zorder=4, alpha=0.85,
                    label=f"Excepciones $\\mathrm{{VaR}}_{{97,5\\%}}$ EWMA-Normal ($n={int(exc.sum())}$)")
    axes[2].set_ylim(-60, 4)
    _style_ax(axes[2], "C. Drawdown histórico y exceso de excepciones de cola bajo EWMA-Normal (2008–2018)", "Drawdown (%)")
    axes[2].legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID)
    axes[2].xaxis.set_major_locator(mdates.YearLocator(1))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_sp500_vol_regimes.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_sp500_vol_regimes.png", bbox_inches="tight", dpi=240)
    plt.close(fig)

    # Figura 2: QQ-plot de cola izquierda y barras de cobertura VaR / ES
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))

    y_sorted = np.sort(-gjr_t["z"])
    n = len(y_sorted)
    probs = (np.arange(1, n + 1) - 0.5) / n
    mask = probs >= 0.50
    p_tail, emp_q = probs[mask], y_sorted[mask]

    norm_q = stats.norm.ppf(p_tail)
    nu = gjr_t["nu"]
    t_q = math.sqrt((nu - 2.0) / nu) * stats.t.ppf(p_tail, df=nu)
    tail_frac = gpd["n_exc"] / n
    mask_gpd = p_tail > (1.0 - tail_frac)
    p_gpd = p_tail[mask_gpd]
    if abs(gpd["xi"]) < 1e-8:
        gpd_q = gpd["u"] - gpd["scale"] * np.log((1.0 - p_gpd) / tail_frac)
    else:
        gpd_q = gpd["u"] + (gpd["scale"] / gpd["xi"]) * (((1.0 - p_gpd) / tail_frac) ** (-gpd["xi"]) - 1.0)

    fmt_es = lambda val, dec=2, sign=False: (f"{val:+.{dec}f}" if sign else f"{val:.{dec}f}").replace(".", ",")

    ax = axes[0]
    ax.plot(emp_q, emp_q, color=SLATE, lw=0.9, ls=":", label="Ajuste exacto ($y=x$)")
    ax.plot(norm_q, emp_q, color=AMBER, lw=1.4, label="Cuantil teórico Normal $\\mathcal{N}(0,1)$")
    ax.plot(t_q, emp_q, color=BLUE, lw=1.4, label=f"Cuantil teórico $t$-Student ($\\hat{{\\nu}}={fmt_es(nu, 2)}$)")
    ax.plot(gpd_q, emp_q[mask_gpd], color=TEAL, lw=2.0, label=f"Ajuste cola EVT–GPD ($\\hat{{\\xi}}={fmt_es(gpd['xi'], 3)}$)")
    ax.axhline(gpd["u"], color=SLATE, lw=0.7, ls="--", alpha=0.6)
    ax.text(2.85, gpd["u"] + 0.14, f"Umbral $u={fmt_es(gpd['u'], 2)}$ ($q_{{90\\%}}$)", fontsize=7.5, color=SLATE)
    ax.set_xlim(0, 5.2); ax.set_ylim(0, 5.8)
    ax.set_xlabel("Cuantil teórico de pérdidas estandarizadas")
    _style_ax(ax, "A. Cola izquierda de residuos GJR-GARCH(1,1)-$t$", "Cuantil empírico ($-z_t$)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.4)

    ax = axes[1]
    keys = ["ewma_normal", "gjr_normal", "gjr_t", "gjr_evt"]
    labels = ["EWMA\nNormal", "GJR-GARCH\nNormal", "GJR-GARCH\n$t$-Student", "GJR-GARCH\nEVT (GPD)"]
    rates = [diag[k]["exception_rate_pct"] for k in keys]
    z2s = [diag[k]["acerbi_z2"] for k in keys]
    bars = ax.bar(np.arange(4), rates, width=0.56, color=[AMBER, "#64748B", BLUE, TEAL], edgecolor="white")
    ax.axhline(2.5, color=RED, lw=1.2, ls="--", label="Tasa objetivo ($1-\\alpha = 2{,}50\\%$)")
    for b, r_val, z2 in zip(bars, rates, z2s):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, f"{fmt_es(r_val, 2)}%\n($Z_2={fmt_es(z2, 2, sign=True)}$)",
                ha="center", va="bottom", fontsize=7.3, color="#1E293B")
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(labels)
    ax.set_ylim(0, max(rates) + 1.35)
    _style_ax(ax, "B. Diagnóstico de cobertura $\\mathrm{VaR}/\\mathrm{ES}_{97,5\\%}$ (2008–2018)",
              "Tasa de excepciones $\\mathrm{VaR}_{97,5\\%}$ (%)", grid_axis="y")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_tail_diagnostics.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_tail_diagnostics.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


# =============================================================================
# 5. Ejecución principal
# =============================================================================
def main():
    full_df = load_data()
    burn_var = float(np.var(full_df.loc[full_df.index < EXP_START, "log_ret"].values, ddof=1))

    exp_df = full_df.loc[full_df.index >= EXP_START].copy()
    r = exp_df["log_ret"].values
    losses = -r

    # 1. Hechos estilizados (Tabla 1)
    cum_w = np.exp(np.cumsum(r))
    max_dd = float(np.min(cum_w / np.maximum(1.0, np.maximum.accumulate(cum_w)) - 1.0))
    valid_vix = exp_df[["log_ret", "d_vix"]].dropna()
    q_norm, es_norm = normal_var_es()
    emp_var = float(np.quantile(losses, ALPHA))
    emp_es = float(losses[losses >= emp_var].mean())
    gauss_es = float(-np.mean(r) + np.std(r, ddof=1) * es_norm)

    stylized = {
        "n_obs": len(r),
        "ann_mean_pct": float(100 * np.mean(r) * TRADING_DAYS),
        "ann_vol_pct": float(100 * np.std(r, ddof=1) * math.sqrt(TRADING_DAYS)),
        "max_drawdown_pct": float(100 * max_dd),
        "excess_kurtosis": float(stats.kurtosis(r, fisher=True)),
        "jarque_bera_pval": float(stats.jarque_bera(r)[1]),
        "arch_lm_pval": float(het_arch(r, nlags=10)[1]),
        "corr_r_dvix": float(np.corrcoef(valid_vix["log_ret"], valid_vix["d_vix"])[0, 1]),
        "emp_es_975_pct": float(100 * emp_es),
        "gauss_es_975_pct": float(100 * gauss_es),
    }

    # 2. Volatilidad condicional (todos arrancan con la misma burn_var de 2007-S2)
    s_ewma = ewma_sigma(r, init_var=burn_var)
    init_pct2 = burn_var * 1e4
    garch_norm = fit_gjr_garch(r, init_pct2, dist="normal", symmetric=True)
    gjr_norm = fit_gjr_garch(r, init_pct2, dist="normal", symmetric=False)
    gjr_t = fit_gjr_garch(r, init_pct2, dist="t", symmetric=False)

    # 3. Cola izquierda EVT-GPD sobre residuos de GJR-GARCH(1,1)-t
    gpd = fit_evt_gpd(gjr_t["z"])

    # 4. Diagnóstico exploratorio VaR / ES al 97,5% (Tabla 2)
    var_t, es_t = student_t_var_es(gjr_t["nu"])
    var_ewma = s_ewma * q_norm
    diag = {
        "ewma_normal": eval_tail(losses, var_ewma, s_ewma * es_norm),
        "gjr_normal": eval_tail(losses, -gjr_norm["mu"] + gjr_norm["sigma"] * q_norm, -gjr_norm["mu"] + gjr_norm["sigma"] * es_norm),
        "gjr_t": eval_tail(losses, -gjr_t["mu"] + gjr_t["sigma"] * var_t, -gjr_t["mu"] + gjr_t["sigma"] * es_t),
        "gjr_evt": eval_tail(losses, -gjr_t["mu"] + gjr_t["sigma"] * gpd["var_z"], -gjr_t["mu"] + gjr_t["sigma"] * gpd["es_z"]),
    }

    # 5. Figuras y JSON resumen
    generate_figures(exp_df, s_ewma, gjr_t["sigma"], var_ewma, gjr_t, gpd, diag)

    clean = lambda m: {k: v for k, v in m.items() if k not in ("mu", "sigma", "z")}
    summary = {
        "seed": SEED,
        "window": {"exploratory": f"{exp_df.index.min().date()} a {exp_df.index.max().date()}",
                   "blind_oos_reserved": "2019-01-01 a 2026-11-30 (sin consultar)"},
        "stylized_facts": stylized,
        "volatility_models": {"garch_normal": clean(garch_norm), "gjr_normal": clean(gjr_norm), "gjr_t": clean(gjr_t)},
        "evt_gpd": gpd,
        "tail_diagnostics_975": diag,
    }
    (OUTPUT_DIR / "preliminary_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"SPY 2008-2018 (N={stylized['n_obs']}): Media={stylized['ann_mean_pct']:.2f}%, Vol={stylized['ann_vol_pct']:.2f}%, MDD={stylized['max_drawdown_pct']:.2f}%")
    print(f"AIC: GARCH-Normal={garch_norm['aic']:.1f} | GJR-GARCH-t={gjr_t['aic']:.1f} (alpha={gjr_t['alpha']:.2f}, gamma={gjr_t['gamma']:.2f}, nu={gjr_t['nu']:.2f}, skew_z={gjr_t['z_skew']:.2f})")
    print(f"EVT-GPD: u={gpd['u']:.2f}, xi={gpd['xi']:.3f} | Excepciones/Z2:")
    for k, v in diag.items():
        print(f"  - {k:12s}: {v['n_exceptions']:3d} ({v['exception_rate_pct']:.2f}%) | Z2 = {v['acerbi_z2']:+.2f}")


if __name__ == "__main__":
    main()
