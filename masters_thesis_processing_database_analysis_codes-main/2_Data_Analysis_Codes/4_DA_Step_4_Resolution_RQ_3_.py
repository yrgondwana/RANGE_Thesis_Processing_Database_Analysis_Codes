#!/usr/bin/env python3
"""
Data Analysis - Step 4: Livestock Count Quantification 

Reads: ThermalContrastDatabase_Complete.csv  (DP Step 4 output)
Writes: Step4/figures/main/      - 3 main thesis figures
         Step4/figures/appendix/  - 1 supporting figure
         Step4/tables/main/       - 3 condensed thesis tables
         Step4/tables/appendix/   - 7 full-detail CSV tables
         Step4/reports/           - summary report + log

Answers RQ3: can thermal contrast quantify livestock count precisely,
or only discriminate broad density categories?

"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime
import warnings
import logging

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    f1_score, cohen_kappa_score, classification_report,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import LeaveOneGroupOut
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel



# CONFIGURATION

CSV_PATH = Path(
    r"D:\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP"
    r"\4_Thermal_Contrast_Database\ThermalContrastDatabase_Complete_v2.csv"
)

OUT_DIR  = Path(
    r"D:\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP"
    r"\7_Data_Analysis\Step4_1"
)

FIG_MAIN = OUT_DIR / "figures"  / "main"
FIG_APP  = OUT_DIR / "figures"  / "appendix"
TAB_MAIN = OUT_DIR / "tables"   / "main"
TAB_APP  = OUT_DIR / "tables"   / "appendix"
REP_DIR  = OUT_DIR / "reports"

for _d in [FIG_MAIN, FIG_APP, TAB_MAIN, TAB_APP, REP_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(REP_DIR / "step4_v6_run.log", mode="w",
                            encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)



# CONSTANTS

GOOD_FLAG      = "good"
TIME_ORDER     = ["18:00","20:00","22:00","00:00","02:00","04:00","06:00"]
SIZE_ORDER     = ["Small","Medium","Large"]
DENSITY_ORDER  = ["Empty","Low","Medium","High"]
RES_VALID      = [0.10, 1.0, 2.5]   # ring-BG valid resolutions [D7]

BOMA_COLORS    = {"Small": "#2196F3", "Medium": "#FF9800", "Large": "#4CAF50"}
DENSITY_COLORS = {"Empty": "#9E9E9E", "Low": "#64B5F6",
                  "Medium": "#FF9800", "High": "#F44336"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.constrained_layout.use": True,
    "axes.spines.top": False, "axes.spines.right": False,
})

# core temperature columns for the clean filter [S4-D1]
CORE_TEMP_COLS = [
    "T_mean_boma", "T_median_boma", "T_p95_boma",
    "T_bg_49m_mean", "T_bg_49m_median", "T_bg_49m_p95",
    "T_bg_98m_mean", "T_bg_98m_median", "T_bg_98m_p95",
    "T_bg_global_median_native",
]



# HELPERS

def clean_time_label(t) -> str:
    if pd.isna(t): return "Unknown"
    parts = str(t).strip().split(":")
    try: return f"{int(parts[0]) % 24:02d}:00"
    except: return "Unknown"


def sig_stars(p: float) -> str:
    if not np.isfinite(p): return ""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


# figure save helpers
def save_fig_main(fig, name):
    """Save to figures/main/ (thesis body)."""
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(FIG_MAIN / name, dpi=300)
    plt.close(fig)
    log.info(f"  [MAIN]     figures/main/{name}")


def save_fig_app(fig, name):
    """Save to figures/appendix/."""
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(FIG_APP / name, dpi=300)
    plt.close(fig)
    log.info(f"  [APPENDIX] figures/appendix/{name}")


def save_fig_cl_main(fig, name):
    """Bar-chart crash workaround -> figures/main/ [S4-D5]."""
    fig.tight_layout(pad=2.0)
    fig.subplots_adjust(top=0.87)
    fig.savefig(FIG_MAIN / name, dpi=300)
    plt.close(fig)
    log.info(f"  [MAIN]     figures/main/{name}")


def save_fig_cl_app(fig, name):
    """Bar-chart crash workaround -> figures/appendix/ [S4-D5]."""
    fig.tight_layout(pad=2.0)
    fig.subplots_adjust(top=0.87)
    fig.savefig(FIG_APP / name, dpi=300)
    plt.close(fig)
    log.info(f"  [APPENDIX] figures/appendix/{name}")


# table save helpers
def save_tab_main(df, name):
    """Save to tables/main/ (thesis body)."""
    df.to_csv(TAB_MAIN / name, index=False)
    log.info(f"  [MAIN]     tables/main/{name}")


def save_tab_app(df, name):
    """Save to tables/appendix/."""
    df.to_csv(TAB_APP / name, index=False)
    log.info(f"  [APPENDIX] tables/appendix/{name}")


def fit_regression(df: pd.DataFrame, formula: str,
                   label: str) -> tuple:
    """MixedLM (lbfgs->nm->powell) with OLS+C(boma_id) fallback. Returns (result, method_used)."""
    for opt in ["lbfgs", "nm", "powell"]:
        try:
            md = smf.mixedlm(formula, df, groups=df["boma_id"])
            res = md.fit(method=opt, reml=False)
            if res.converged:
                log.info(f"    {label}: MixedLM converged ({opt})")
                return res, f"MixedLM ({opt})"
        except Exception:
            pass

    # OLS fallback
    try:
        fixed_part = formula.split("~")[1].strip()
        ols_f = f"dT_median_49m ~ {fixed_part} + C(boma_id)"
        res = smf.ols(ols_f, df).fit()
        log.info(f"    {label}: OLS fallback with C(boma_id)")
        return res, "OLS fallback"
    except Exception as e:
        log.warning(f"    {label}: all fitting failed - {e}")
        return None, "failed"


def model_row(res, method, label, n):
    """AIC, BIC, and R2 from a fitted model."""
    if res is None:
        return {"label": label, "method": method, "n": n,
                "AIC": np.nan, "BIC": np.nan, "R2": np.nan}
    row = {"label": label, "method": method, "n": n}
    try: row["AIC"] = round(res.aic, 2)
    except: row["AIC"] = np.nan
    try: row["BIC"] = round(res.bic, 2)
    except: row["BIC"] = np.nan
    try: row["R2"]  = round(res.rsquared, 4)
    except: row["R2"] = np.nan
    return row



# STARTUP & LOAD

log.info("=" * 70)
log.info("DATA ANALYSIS - STEP 4: LIVESTOCK COUNT QUANTIFICATION  (v6)")
log.info(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}")
log.info("=" * 70)

LOAD_COLS = [
    "flight_stem", "mission_number", "night", "date", "time_utc",
    "boma_id", "spatial_resolution_m", "offset_id",
    "T_mean_boma", "T_median_boma", "T_p95_boma", "T_std_boma",
    "T_bg_49m_mean", "T_bg_49m_median", "T_bg_49m_p95", "T_bg_49m_std",
    "T_bg_98m_mean", "T_bg_98m_median", "T_bg_98m_p95", "T_bg_98m_std",
    "T_bg_global_median_native",
    "n_boma_pixels", "n_bg_49m_pixels",
    "insufficient_sample_49m", "insufficient_sample_98m",
    "SNR_local_49m",
    "animal_count", "boma_area_m2", "animal_density_m2",
    "Boma_Size_Category", "Animal_Density_Category",
    "data_quality_flag",
]

log.info(f"\nLoading: {CSV_PATH.name}")
df_raw = pd.read_csv(CSV_PATH,
                     usecols=lambda c: c in LOAD_COLS,
                     low_memory=False)
log.info(f"  Raw: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")

# derive contrast metrics
df_raw["time_label"]       = df_raw["time_utc"].apply(clean_time_label)
df_raw["dT_median_49m"]    = df_raw["T_median_boma"] - df_raw["T_bg_49m_median"]
df_raw["dT_median_98m"]    = df_raw["T_median_boma"] - df_raw["T_bg_98m_median"]
df_raw["dT_median_global"] = df_raw["T_median_boma"] - df_raw["T_bg_global_median_native"]
df_raw["dT_p95_49m"]       = df_raw["T_p95_boma"]   - df_raw["T_bg_49m_median"]
df_raw["SNR_median_49m"]   = np.where(
    df_raw["T_bg_49m_std"].fillna(0) > 0,
    df_raw["dT_median_49m"] / df_raw["T_bg_49m_std"], np.nan)
df_raw["occupied"]         = (df_raw["animal_count"].fillna(0) > 0).astype(int)

# clean filter F1+F2+F3 [S4-D1]
f1 = (~df_raw["insufficient_sample_49m"].fillna(True).astype(bool)) & \
     (~df_raw["insufficient_sample_98m"].fillna(True).astype(bool))
f2 = pd.Series(True, index=df_raw.index)
for col in CORE_TEMP_COLS:
    if col in df_raw.columns:
        f2 &= df_raw[col].isna() | (df_raw[col] >= -5.0)
f3 = (df_raw["T_bg_49m_mean"].isna() | (df_raw["T_bg_49m_mean"] >= 1.0)) & \
     (df_raw["T_bg_98m_mean"].isna() | (df_raw["T_bg_98m_mean"] >= 1.0))

df_clean = df_raw[f1 & f2 & f3 &
                  df_raw["spatial_resolution_m"].isin(RES_VALID)].copy()
log.info(f"  After clean filter + res<=2.5m: {len(df_clean):,} rows")

# good-quality primary subset
df_good = df_clean[df_clean["data_quality_flag"] == GOOD_FLAG].copy()
log.info(f"  Good-quality: {len(df_good):,} rows "
         f"({df_good['flight_stem'].nunique()} missions)")

# encode categoricals
for col, order in [("Boma_Size_Category",    SIZE_ORDER),
                   ("Animal_Density_Category", DENSITY_ORDER),
                   ("time_label",              TIME_ORDER)]:
    df_good[col]  = pd.Categorical(df_good[col],  categories=order, ordered=True)
    df_clean[col] = pd.Categorical(df_clean[col], categories=order, ordered=True)



# OFFSET AGGREGATION

log.info("\nAggregating offsets -> 1 row per mission x boma x resolution...")

AGG = {
    "dT_median_49m":     "median",
    "dT_median_98m":     "median",
    "dT_median_global":  "median",
    "dT_p95_49m":        "median",
    "SNR_median_49m":    "median",
    "T_std_boma":        "median",   
    "n_boma_pixels":     "median",
    "animal_count":      "first",
    "boma_area_m2":      "first",
    "animal_density_m2": "first",
    "Boma_Size_Category":     "first",
    "Animal_Density_Category":"first",
    "time_label":             "first",
    "night":                  "first",
    "occupied":               "first",
}

df_agg = (
    df_good
    .groupby(["flight_stem", "boma_id", "spatial_resolution_m"], observed=True)
    .agg({k: v for k, v in AGG.items() if k in df_good.columns})
    .reset_index()
)
df_agg_all = (
    df_clean
    .groupby(["flight_stem", "boma_id", "spatial_resolution_m"], observed=True)
    .agg({k: v for k, v in AGG.items() if k in df_clean.columns})
    .reset_index()
)

log.info(f"  Aggregated (good): {len(df_agg)} rows "
         f"({df_agg['flight_stem'].nunique()} missions x "
         f"{df_agg['boma_id'].nunique()} bomas x "
         f"{df_agg['spatial_resolution_m'].nunique()} resolutions)")
log.info(f"  Aggregated (all):  {len(df_agg_all)} rows")




# PART A - REGRESSION: dT_median_49m ~ animal_count

log.info("\n" + "=" * 60)
log.info("PART A: Regression - dT_median_49m vs Animal Count")
log.info("=" * 60)

# base regression formula [S4-D3]
BASE_FORMULA = ("dT_median_49m ~ animal_count "
                "+ C(Boma_Size_Category, Treatment('Small')) "
                "+ C(time_label, Treatment('18:00'))")

reg_rows  = []   # model comparison table - kept for Model B R² lookup and log
# coef_rows removed - S4_02 dropped

for res in RES_VALID:
    sub = df_agg[df_agg["spatial_resolution_m"] == res].dropna(
        subset=["dT_median_49m", "animal_count"]).copy()
    sub_no_large = sub[sub["Boma_Size_Category"] != "Large"].copy()

    log.info(f"\n  Resolution = {res}m  (n={len(sub)}, "
             f"n_no_large={len(sub_no_large)})")

    for label, data in [
        (f"{res}m_all",        sub),
        (f"{res}m_no_large",   sub_no_large),
    ]:
        if len(data) < 10:
            log.warning(f"    {label}: too few rows ({len(data)}) - skip")
            continue

        res_fit, method = fit_regression(data, BASE_FORMULA, label)
        reg_rows.append(model_row(res_fit, method, label, len(data)))

        if res_fit is not None:
            log.info(f"    {label}: AIC={reg_rows[-1]['AIC']}  "
                     f"method={method}")
            # log animal_count coefficient
            count_params = [p for p in res_fit.params.index
                            if "animal_count" in p]
            for p in count_params:
                pval = res_fit.pvalues[p] if hasattr(res_fit,"pvalues") else np.nan
                log.info(f"      animal_count: β={res_fit.params[p]:.4f}  "
                         f"p={pval:.4f} {sig_stars(pval)}")

# S4_01 and S4_02 not saved - AIC/R^2 and beta/p logged to run log

# Spearman: dT_median_49m x animal_count by resolution
log.info("\n  Spearman rho (dT_median_49m x animal_count) by resolution x size:")
spear_rows = []
for res in RES_VALID:
    sub = df_agg[df_agg["spatial_resolution_m"] == res]
    for size in ["All"] + SIZE_ORDER:
        if size == "All":
            data = sub
        else:
            data = sub[sub["Boma_Size_Category"] == size]
        data = data[["dT_median_49m","animal_count"]].dropna()
        if len(data) < 5: continue
        rho, p = stats.spearmanr(data["dT_median_49m"], data["animal_count"])
        spear_rows.append({
            "resolution_m": res, "group": size,
            "n": len(data), "rho": round(rho,4), "p": round(p,4),
            "sig": sig_stars(p),
        })
        log.info(f"    {res}m  {size:<8}: rho={rho:.4f}  p={p:.4f} {sig_stars(p)}")

df_spear = pd.DataFrame(spear_rows)
save_tab_app(df_spear, "S4_03_spearman_correlations.csv")   # [APPENDIX] full

# MAIN TABLE 1: Spearman correlations
save_tab_main(df_spear, "S4_main_01_spearman.csv")
log.info("  -> Condensed Spearman table saved to tables/main/")



# PART A - FIGURE S4_01: dT vs animal_count scatter + regression
#           -> MAIN


log.info("\n  Building Figure S4_01 (scatter: dT vs animal count) [MAIN]...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=False)
fig.suptitle(
    "Part A - dT_median_49m vs Animal Count: Three Resolutions\n"
    "(Offset-aggregated; good-quality missions; coloured by boma size)",
    fontsize=11,
)

for ax, res in zip(axes, RES_VALID):
    sub = df_agg[df_agg["spatial_resolution_m"] == res].dropna(
        subset=["dT_median_49m","animal_count"])

    for size in SIZE_ORDER:
        s = sub[sub["Boma_Size_Category"] == size]
        ax.scatter(s["animal_count"], s["dT_median_49m"],
                   color=BOMA_COLORS[size], s=55, alpha=0.75,
                   label=f"{size} (n={len(s)})", zorder=5)

    # pooled OLS trendline
    pool = sub[["animal_count","dT_median_49m"]].dropna()
    if len(pool) > 5:
        m, b, r, p, _ = stats.linregress(pool["animal_count"],
                                          pool["dT_median_49m"])
        x_r = np.linspace(pool["animal_count"].min(),
                          pool["animal_count"].max(), 100)
        ax.plot(x_r, m*x_r + b, "k--", linewidth=1.5, alpha=0.7,
                label=f"OLS (R²={r**2:.3f})")

    # Spearman annotation
    rho_row = df_spear[(df_spear["resolution_m"]==res) &
                       (df_spear["group"]=="All")]
    if len(rho_row):
        r = rho_row.iloc[0]
        ax.text(0.05, 0.95, f"rho={r['rho']:.3f} {r['sig']}",
                transform=ax.transAxes, fontsize=9,
                va="top", bbox=dict(boxstyle="round,pad=0.3",
                                    facecolor="white", alpha=0.7))

    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Animal Count")
    ax.set_ylabel("dT_median_49m (°C)" if ax == axes[0] else "")
    ax.set_title(f"Resolution = {res}m", fontweight="bold")
    ax.legend(fontsize=8)

save_fig_main(fig, "S4_01_scatter_dT_vs_count.png")



# PART A-II - MODEL B: DENSITY AS PREDICTOR 
# animal_density_m2 (rho=0.756***) is stronger than animal_count (rho~0.49-0.59).
# Tests whether density normalises the Large boma anomaly.
# Model A: dT ~ animal_count + C(size) + C(time) + C(boma_id)
# Model B: dT ~ animal_density_m2 + C(time) + C(boma_id)
# C(size) omitted from B - size is implicit in density; including it
# reintroduces the confounding density is meant to normalise.

log.info("\n" + "=" * 60)
log.info("PART A-II: Model B - animal_density_m2 as predictor  [S4-I1]")
log.info("=" * 60)

DENSITY_FORMULA = ("dT_median_49m ~ animal_density_m2 "
                   "+ C(time_label, Treatment('18:00'))")

density_reg_rows  = []
density_coef_rows = []

# Spearman for density vs dT
log.info("\n  Spearman rho (dT_median_49m x animal_density_m2) by resolution:")
for res in RES_VALID:
    sub = df_agg[df_agg["spatial_resolution_m"] == res]
    for size in ["All"] + SIZE_ORDER:
        data = sub if size == "All" else sub[sub["Boma_Size_Category"] == size]
        data = data[["dT_median_49m", "animal_density_m2"]].dropna()
        if len(data) < 5: continue
        rho, p = stats.spearmanr(data["dT_median_49m"], data["animal_density_m2"])
        log.info(f"    {res}m  {size:<8}: rho={rho:.4f}  p={p:.4f} {sig_stars(p)}  n={len(data)}")

log.info("")

for res in RES_VALID:
    sub = df_agg[df_agg["spatial_resolution_m"] == res].dropna(
        subset=["dT_median_49m", "animal_density_m2"]).copy()
    if len(sub) < 10:
        continue

    log.info(f"  Resolution = {res}m  (n={len(sub)})")

    # MixedLM -> OLS fallback
    method_used = "failed"
    res_b = None
    for opt in ["lbfgs", "nm", "powell"]:
        try:
            md = smf.mixedlm(DENSITY_FORMULA, sub, groups=sub["boma_id"])
            res_b = md.fit(method=opt, reml=False)
            if res_b.converged:
                method_used = f"MixedLM ({opt})"
                break
        except Exception:
            pass
    if res_b is None:
        try:
            ols_f = (DENSITY_FORMULA + " + C(boma_id)")
            res_b = smf.ols(ols_f, sub).fit()
            method_used = "OLS fallback"
        except Exception as e:
            log.warning(f"    ModelB_{res}m: all fitting failed - {e}")

    if res_b is not None:
        try:
            aic_b = round(res_b.aic, 2)
            r2_b  = round(res_b.rsquared, 4) if hasattr(res_b, "rsquared") else np.nan
        except Exception:
            aic_b, r2_b = np.nan, np.nan

        # Model A R^2 for comparison
        r2_a = next((row["R2"] for row in reg_rows
                     if row.get("label") == f"{res}m_all"), np.nan)

        # density coefficient
        dens_params = [p for p in res_b.params.index
                       if "animal_density_m2" in str(p)]
        for param in dens_params:
            pval = res_b.pvalues[param] if hasattr(res_b, "pvalues") else np.nan
            beta = res_b.params[param]
            log.info(f"    animal_density_m2: β={beta:.4f}°C/(animal/m²)  "
                     f"p={pval:.4f} {sig_stars(pval)}  method={method_used}")
            log.info(f"    Model B R²={r2_b:.4f}  vs Model A R²={r2_a:.4f}  "
                     f"(deltaR²={r2_b - r2_a:+.4f})")

            density_reg_rows.append({
                "resolution_m":         res,
                "model":                "Model_B_density",
                "n":                    len(sub),
                "predictor":            "animal_density_m2",
                "beta":                 round(float(beta), 5),
                "se":                   round(float(res_b.bse[param]), 5)
                                        if hasattr(res_b, "bse") else np.nan,
                "pvalue":               round(float(pval), 5),
                "sig":                  sig_stars(pval),
                "AIC_modelB":           aic_b,
                "R2_modelB":            r2_b,
                "R2_modelA_count":      r2_a,
                "delta_R2_B_minus_A":   round(r2_b - r2_a, 4)
                                        if np.isfinite(r2_b) and np.isfinite(r2_a)
                                        else np.nan,
                "method":               method_used,
            })

df_density_reg = pd.DataFrame(density_reg_rows)
save_tab_app(df_density_reg, "S4_08_density_regression.csv")   # [APPENDIX]

# S4_05 removed - rho stated from log; S4_08 (kept) has full Model B results
log.info("  Part A-II complete.")



# PART A-III - PER-BOMA REGRESSION SLOPES 

# Pooled regression masks boma-level variation. Per-boma OLS at native 0.10m
# reveals Boma 2's near-zero slope: negligible thermal response at low density.
# Simple OLS per boma: dT_median_49m ~ animal_count (all records, native only).

log.info("\n" + "=" * 60)
log.info("PART A-III: Per-Boma Regression Slopes  [S4-I3]")
log.info("=" * 60)

df_native_agg = df_agg[df_agg["spatial_resolution_m"] == 0.10].copy()

perboma_rows = []
log.info(f"\n  {'Boma':<6} {'Size':<8} {'n':>4} {'β(°C/animal)':>14} "
         f"{'SE':>8} {'p':>8} {'sig':>5} {'R²':>6}")
log.info("  " + "-" * 60)

for boma_id in sorted(df_native_agg["boma_id"].dropna().unique()):
    sub = df_native_agg[df_native_agg["boma_id"] == boma_id].dropna(
        subset=["dT_median_49m", "animal_count"]).copy()
    size = sub["Boma_Size_Category"].iloc[0] if len(sub) else "Unknown"
    n    = len(sub)

    if n < 3:
        log.warning(f"  Boma {int(boma_id)}: too few rows ({n}) - skip")
        continue

    try:
        res_b = smf.ols("dT_median_49m ~ animal_count", sub).fit()
        beta      = res_b.params.get("animal_count", np.nan)
        se        = res_b.bse.get("animal_count",    np.nan)
        pval      = res_b.pvalues.get("animal_count", np.nan)
        r2        = res_b.rsquared
        intercept = res_b.params.get("Intercept", np.nan)

        log.info(f"  B{int(boma_id):<4} {str(size):<8} {n:>4} "
                 f"{beta:>13.4f}  {se:>7.4f}  {pval:>7.4f} "
                 f"{sig_stars(pval):>5} {r2:>6.4f}")

        perboma_rows.append({
            "boma_id":            int(boma_id),
            "Boma_Size_Category": size,
            "n":                  n,
            "intercept":          round(float(intercept), 4),
            "beta_animal_count":  round(float(beta), 5),
            "se":                 round(float(se),   5),
            "pvalue":             round(float(pval), 5),
            "sig":                sig_stars(pval),
            "R2":                 round(float(r2),   4),
        })
    except Exception as e:
        log.warning(f"  Boma {int(boma_id)}: OLS failed - {e}")

df_perboma = pd.DataFrame(perboma_rows)
# S4_10 not saved - df_perboma retained (feeds S4_06 figure and summary)

# S4_06: per-boma slopes [APPENDIX FIG]
log.info("  Building Figure S4_06 (per-boma regression slopes) [APPENDIX]...")

if not df_perboma.empty:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=False)
    fig.suptitle(
        "Part A-III - Per-Boma Regression Slopes: dT ~ animal_count  [S4-I3]\n"
        "(Native 0.10 m; individual OLS per boma; error bars = ±1 SE)",
        fontsize=11,
    )

    bids   = df_perboma["boma_id"].tolist()
    betas  = df_perboma["beta_animal_count"].tolist()
    ses    = df_perboma["se"].tolist()
    r2s    = df_perboma["R2"].tolist()
    pvals  = df_perboma["pvalue"].tolist()
    colors = [BOMA_COLORS.get(str(df_perboma.loc[i, "Boma_Size_Category"]), "#95A5A6")
              for i in df_perboma.index]
    labels = [f"B{b}" for b in bids]
    x_pos  = np.arange(len(bids))

    # Panel A: slope per boma
    ax = axes[0]
    bars = ax.bar(x_pos, betas, color=colors, alpha=0.85,
                  edgecolor="white", linewidth=0.8, width=0.6)
    ax.errorbar(x_pos, betas, yerr=ses,
                fmt="none", color="black", capsize=5, linewidth=1.5, zorder=5)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.5)

    for xi, (beta, pv) in enumerate(zip(betas, pvals)):
        ax.text(xi, beta + (max(ses)*1.2 if beta >= 0 else -max(ses)*1.2),
                f"{beta:.3f}\n{sig_stars(pv)}",
                ha="center", va="bottom" if beta >= 0 else "top",
                fontsize=8, fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Boma ID")
    ax.set_ylabel("β (°C per animal)")
    ax.set_title("A) β(animal_count) per Boma\n(error bars = ±1 SE)")

    size_handles = [
        plt.Rectangle((0,0),1,1, fc=BOMA_COLORS[s], alpha=0.85, label=s)
        for s in SIZE_ORDER
    ]
    ax.legend(handles=size_handles, title="Boma Size",
              fontsize=8, title_fontsize=9)

    # Panel B: R^2 per boma
    ax = axes[1]
    ax.bar(x_pos, r2s, color=colors, alpha=0.85,
           edgecolor="white", linewidth=0.8, width=0.6)
    for xi, val in enumerate(r2s):
        ax.text(xi, val + 0.01, f"{val:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Boma ID")
    ax.set_ylabel("R²")
    ax.set_ylim(0, 1.15)
    ax.set_title("B) R² per Boma\n(individual OLS: dT ~ animal_count)")
    ax.legend(handles=size_handles, title="Boma Size",
              fontsize=8, title_fontsize=9)

    save_fig_app(fig, "S4_06_per_boma_slopes.png")
    log.info("  Part A-III complete.")



# PART B - DENSITY CATEGORY CLASSIFICATION

log.info("\n" + "=" * 60)
log.info("PART B: Density Category Classification")
log.info("=" * 60)

FEATURE_COLS = ["dT_median_49m", "SNR_median_49m", "dT_p95_49m"]
DENSITY_NUMERIC = {"Empty": 0, "Low": 1, "Medium": 2, "High": 3}

classif_rows  = []
# feat_imp_rows removed - S4_11 dropped

for res in RES_VALID:
    sub = df_agg[df_agg["spatial_resolution_m"] == res].copy()
    sub = sub.dropna(subset=FEATURE_COLS + ["Animal_Density_Category"])
    if len(sub) < 10:
        log.warning(f"  Skipping classification at {res}m - n={len(sub)}")
        continue

    X = sub[FEATURE_COLS].values
    y_cat = sub["Animal_Density_Category"].astype(str).values
    y_num = sub["Animal_Density_Category"].map(DENSITY_NUMERIC).values
    groups = sub["boma_id"].values

    log.info(f"\n  Resolution = {res}m  (n={len(sub)})")
    log.info(f"  Class distribution: "
             f"{pd.Series(y_cat).value_counts().to_dict()}")

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    # Ordinal Logistic Regression
    try:
        df_ord = sub[FEATURE_COLS + ["Animal_Density_Category"]].copy()
        df_ord["ord_target"] = pd.Categorical(
            df_ord["Animal_Density_Category"],
            categories=DENSITY_ORDER, ordered=True)
        ord_model = OrderedModel(
            df_ord["ord_target"],
            df_ord[FEATURE_COLS],
            distr="logit"
        )
        ord_res = ord_model.fit(method="bfgs", disp=False)
        _pred_ord = ord_res.predict()
        y_pred_ord = (_pred_ord.values if hasattr(_pred_ord, 'values')
                      else _pred_ord).argmax(axis=1)
        y_pred_cat = [DENSITY_ORDER[i] for i in y_pred_ord]

        f1_ord  = f1_score(y_cat, y_pred_cat, average="weighted",
                           zero_division=0, labels=DENSITY_ORDER)
        kap_ord = cohen_kappa_score(
            [DENSITY_NUMERIC[c] for c in y_cat],
            [DENSITY_NUMERIC[c] for c in y_pred_cat],
            weights="linear")
        log.info(f"    Ordinal LR: weighted F1={f1_ord:.4f}  κ={kap_ord:.4f}")

        classif_rows.append({
            "resolution_m": res, "method": "OrdinalLogistic",
            "n": len(sub),
            "weighted_F1": round(f1_ord, 4),
            "cohens_kappa": round(kap_ord, 4),
            "F1_Empty":  round(f1_score(y_cat, y_pred_cat,
                               labels=["Empty"],   average="macro",
                               zero_division=0), 4),
            "F1_Low":    round(f1_score(y_cat, y_pred_cat,
                               labels=["Low"],     average="macro",
                               zero_division=0), 4),
            "F1_Medium": round(f1_score(y_cat, y_pred_cat,
                               labels=["Medium"],  average="macro",
                               zero_division=0), 4),
            "F1_High":   round(f1_score(y_cat, y_pred_cat,
                               labels=["High"],    average="macro",
                               zero_division=0), 4),
        })

        log.info(f"\n{classification_report(y_cat, y_pred_cat, labels=DENSITY_ORDER, zero_division=0)}")

    except Exception as e:
        log.warning(f"    Ordinal LR failed: {e}")

    # Random Forest, LOGO-CV (exploratory)
    try:
        logo   = LeaveOneGroupOut()
        y_pred_rf = np.empty(len(sub), dtype=object)

        for train_idx, test_idx in logo.split(X_sc, y_cat, groups):
            if len(np.unique(y_cat[train_idx])) < 2:
                y_pred_rf[test_idx] = y_cat[train_idx][0]
                continue
            rf = RandomForestClassifier(n_estimators=200, random_state=42,
                                        class_weight="balanced")
            rf.fit(X_sc[train_idx], y_cat[train_idx])
            y_pred_rf[test_idx] = rf.predict(X_sc[test_idx])

        f1_rf  = f1_score(y_cat, y_pred_rf, average="weighted",
                          zero_division=0, labels=DENSITY_ORDER)
        kap_rf = cohen_kappa_score(
            [DENSITY_NUMERIC.get(c,0) for c in y_cat],
            [DENSITY_NUMERIC.get(c,0) for c in y_pred_rf],
            weights="linear")
        log.info(f"    RF (LOGO-CV): weighted F1={f1_rf:.4f}  κ={kap_rf:.4f}")

        classif_rows.append({
            "resolution_m": res, "method": "RandomForest_LOGO",
            "n": len(sub),
            "weighted_F1": round(f1_rf, 4),
            "cohens_kappa": round(kap_rf, 4),
            "F1_Empty":  round(f1_score(y_cat, y_pred_rf,
                               labels=["Empty"],  average="macro",
                               zero_division=0), 4),
            "F1_Low":    round(f1_score(y_cat, y_pred_rf,
                               labels=["Low"],    average="macro",
                               zero_division=0), 4),
            "F1_Medium": round(f1_score(y_cat, y_pred_rf,
                               labels=["Medium"], average="macro",
                               zero_division=0), 4),
            "F1_High":   round(f1_score(y_cat, y_pred_rf,
                               labels=["High"],   average="macro",
                               zero_division=0), 4),
        })

        

    except Exception as e:
        log.warning(f"    RF failed: {e}")

df_classif = pd.DataFrame(classif_rows)
save_tab_app(df_classif, "S4_04_classification_metrics.csv")   # [APPENDIX]
log.info(f"\n  Classification table saved.")
log.info(f"\n{df_classif[['resolution_m','method','weighted_F1','cohens_kappa']].to_string(index=False)}")



# PART B-II - 4-FEATURE CLASSIFICATION WITH T_std_boma
# ====================================================================
# T_std_boma (within-boma heterogeneity): clustered animals create hotspots,
# empty bomas have near-uniform temperatures. Adding it as a 4th feature
# may improve Empty vs Low discrimination - the hardest boundary.
# FEATURE_COLS   (3): dT_median_49m, SNR_median_49m, dT_p95_49m
# FEATURE_COLS_4 (4): + T_std_boma

log.info("\n" + "=" * 60)
log.info("PART B-II: 4-Feature Classification with T_std_boma  [S4-I2]")
log.info("=" * 60)

FEATURE_COLS_4 = ["dT_median_49m", "SNR_median_49m", "dT_p95_49m", "T_std_boma"]

classif_4feat_rows = []

for res in RES_VALID:
    sub = df_agg[df_agg["spatial_resolution_m"] == res].copy()
    sub = sub.dropna(subset=FEATURE_COLS_4 + ["Animal_Density_Category"])
    n_3feat = len(df_agg[df_agg["spatial_resolution_m"] == res].dropna(
        subset=FEATURE_COLS + ["Animal_Density_Category"]))

    if len(sub) < 10:
        log.warning(f"  Skipping 4-feature classification at {res}m - n={len(sub)}")
        continue

    log.info(f"\n  Resolution = {res}m  (n_4feat={len(sub)}, n_3feat={n_3feat})")

    X4     = sub[FEATURE_COLS_4].values
    y_cat  = sub["Animal_Density_Category"].astype(str).values
    groups = sub["boma_id"].values
    X4_sc  = StandardScaler().fit_transform(X4)

    # Ordinal LR, 4 features
    try:
        df_ord4 = sub[FEATURE_COLS_4 + ["Animal_Density_Category"]].copy()
        df_ord4["ord_target"] = pd.Categorical(
            df_ord4["Animal_Density_Category"],
            categories=DENSITY_ORDER, ordered=True)
        ord_model4 = OrderedModel(
            df_ord4["ord_target"],
            df_ord4[FEATURE_COLS_4],
            distr="logit"
        )
        ord_res4    = ord_model4.fit(method="bfgs", disp=False)
        _pred_ord4 = ord_res4.predict()
        y_pred_ord4 = (_pred_ord4.values if hasattr(_pred_ord4, 'values')
                       else _pred_ord4).argmax(axis=1)
        y_pred_cat4 = [DENSITY_ORDER[i] for i in y_pred_ord4]
        f1_ord4  = f1_score(y_cat, y_pred_cat4, average="weighted",
                            zero_division=0, labels=DENSITY_ORDER)
        kap_ord4 = cohen_kappa_score(
            [DENSITY_NUMERIC[c] for c in y_cat],
            [DENSITY_NUMERIC[c] for c in y_pred_cat4],
            weights="linear")

        f1_3feat = next((r["weighted_F1"] for r in classif_rows
                         if r["resolution_m"] == res
                         and r["method"] == "OrdinalLogistic"), np.nan)
        delta_f1 = f1_ord4 - f1_3feat if np.isfinite(f1_3feat) else np.nan
        log.info(f"    Ordinal LR (4-feat): F1={f1_ord4:.4f}  κ={kap_ord4:.4f}  "
                 f"deltaF1={delta_f1:+.4f} vs 3-feat")

        classif_4feat_rows.append({
            "resolution_m": res, "method": "OrdinalLogistic_4feat",
            "n": len(sub),
            "weighted_F1":  round(f1_ord4,  4),
            "cohens_kappa": round(kap_ord4, 4),
            "F1_3feat_reference": round(f1_3feat, 4) if np.isfinite(f1_3feat) else np.nan,
            "delta_F1":     round(delta_f1, 4) if np.isfinite(delta_f1) else np.nan,
            "F1_Empty":  round(f1_score(y_cat, y_pred_cat4,
                               labels=["Empty"],  average="macro",
                               zero_division=0), 4),
            "F1_Low":    round(f1_score(y_cat, y_pred_cat4,
                               labels=["Low"],    average="macro",
                               zero_division=0), 4),
            "F1_Medium": round(f1_score(y_cat, y_pred_cat4,
                               labels=["Medium"], average="macro",
                               zero_division=0), 4),
            "F1_High":   round(f1_score(y_cat, y_pred_cat4,
                               labels=["High"],   average="macro",
                               zero_division=0), 4),
        })
    except Exception as e:
        log.warning(f"    Ordinal LR 4-feat failed: {e}")

    # Random Forest LOGO-CV, 4 features
    try:
        logo4      = LeaveOneGroupOut()
        y_pred_rf4 = np.empty(len(sub), dtype=object)
        for train_idx, test_idx in logo4.split(X4_sc, y_cat, groups):
            if len(np.unique(y_cat[train_idx])) < 2:
                y_pred_rf4[test_idx] = y_cat[train_idx][0]
                continue
            rf4 = RandomForestClassifier(n_estimators=200, random_state=42,
                                         class_weight="balanced")
            rf4.fit(X4_sc[train_idx], y_cat[train_idx])
            y_pred_rf4[test_idx] = rf4.predict(X4_sc[test_idx])

        f1_rf4  = f1_score(y_cat, y_pred_rf4, average="weighted",
                           zero_division=0, labels=DENSITY_ORDER)
        kap_rf4 = cohen_kappa_score(
            [DENSITY_NUMERIC.get(c,0) for c in y_cat],
            [DENSITY_NUMERIC.get(c,0) for c in y_pred_rf4],
            weights="linear")

        f1_rf3 = next((r["weighted_F1"] for r in classif_rows
                       if r["resolution_m"] == res
                       and r["method"] == "RandomForest_LOGO"), np.nan)
        delta_rf = f1_rf4 - f1_rf3 if np.isfinite(f1_rf3) else np.nan
        log.info(f"    RF LOGO-CV (4-feat): F1={f1_rf4:.4f}  κ={kap_rf4:.4f}  "
                 f"deltaF1={delta_rf:+.4f} vs 3-feat")

        classif_4feat_rows.append({
            "resolution_m": res, "method": "RandomForest_LOGO_4feat",
            "n": len(sub),
            "weighted_F1":  round(f1_rf4,  4),
            "cohens_kappa": round(kap_rf4, 4),
            "F1_3feat_reference": round(f1_rf3, 4) if np.isfinite(f1_rf3) else np.nan,
            "delta_F1":     round(delta_rf, 4) if np.isfinite(delta_rf) else np.nan,
            "F1_Empty":  round(f1_score(y_cat, y_pred_rf4,
                               labels=["Empty"],  average="macro",
                               zero_division=0), 4),
            "F1_Low":    round(f1_score(y_cat, y_pred_rf4,
                               labels=["Low"],    average="macro",
                               zero_division=0), 4),
            "F1_Medium": round(f1_score(y_cat, y_pred_rf4,
                               labels=["Medium"], average="macro",
                               zero_division=0), 4),
            "F1_High":   round(f1_score(y_cat, y_pred_rf4,
                               labels=["High"],   average="macro",
                               zero_division=0), 4),
        })
    except Exception as e:
        log.warning(f"    RF LOGO-CV 4-feat failed: {e}")

df_classif_4feat = pd.DataFrame(classif_4feat_rows)
# S4_09 not saved - df_classif_4feat retained (feeds S4_main_02)
if not df_classif_4feat.empty:
    log.info(f"\n{df_classif_4feat[['resolution_m','method','weighted_F1','cohens_kappa','delta_F1']].to_string(index=False)}")
log.info("  Part B-II complete.")

# MAIN TABLE 2: 3-feature and 4-feature classification results combined
log.info("\n  Building condensed classification main table...")
main_cls_rows = []
for res in RES_VALID:
    for method_base, method_4feat in [
        ("OrdinalLogistic",    "OrdinalLogistic_4feat"),
        ("RandomForest_LOGO",  "RandomForest_LOGO_4feat"),
    ]:
        base = df_classif[(df_classif["resolution_m"] == res) &
                          (df_classif["method"] == method_base)]
        ext  = df_classif_4feat[
            (df_classif_4feat["resolution_m"] == res) &
            (df_classif_4feat["method"] == method_4feat)
        ]
        if len(base) == 0:
            continue
        row = base.iloc[0]
        delta = ext.iloc[0]["delta_F1"] if len(ext) > 0 else np.nan
        main_cls_rows.append({
            "resolution_m":    res,
            "method":          method_base,
            "n":               row["n"],
            "weighted_F1":     row["weighted_F1"],
            "cohens_kappa":    row["cohens_kappa"],
            "F1_Empty":        row["F1_Empty"],
            "F1_High":         row["F1_High"],
            "delta_F1_4feat":  round(delta, 4) if np.isfinite(float(delta)) else np.nan,
        })

df_main_cls = pd.DataFrame(main_cls_rows)
save_tab_main(df_main_cls, "S4_main_02_classification.csv")
log.info("  -> Condensed classification table saved to tables/main/")


# confusion matrices per resolution
log.info("\n  Building confusion matrices...")

for res in RES_VALID:
    sub = df_agg[df_agg["spatial_resolution_m"] == res].copy()
    sub = sub.dropna(subset=FEATURE_COLS + ["Animal_Density_Category"])
    if len(sub) < 10: continue

    X_sc  = StandardScaler().fit_transform(sub[FEATURE_COLS].values)
    y_cat = sub["Animal_Density_Category"].astype(str).values
    groups = sub["boma_id"].values

    logo   = LeaveOneGroupOut()
    y_pred = np.empty(len(sub), dtype=object)
    for train_idx, test_idx in logo.split(X_sc, y_cat, groups):
        if len(np.unique(y_cat[train_idx])) < 2:
            y_pred[test_idx] = y_cat[train_idx][0]
            continue
        rf = RandomForestClassifier(n_estimators=200, random_state=42,
                                    class_weight="balanced")
        rf.fit(X_sc[train_idx], y_cat[train_idx])
        y_pred[test_idx] = rf.predict(X_sc[test_idx])

    cm    = confusion_matrix(y_cat, y_pred, labels=DENSITY_ORDER)
    df_cm = pd.DataFrame(cm, index=DENSITY_ORDER, columns=DENSITY_ORDER)
    cm_name = f"S4_05_confusion_matrix_{str(res).replace('.','p')}m.csv"
    save_tab_app(df_cm, cm_name)                        # [APPENDIX]
    log.info(f"\n  Confusion matrix {res}m (RF LOGO-CV):\n{df_cm.to_string()}")


# ====================================================================
# S4_02: classification performance [MAIN] - constrained_layout=False [S4-D5]
# ====================================================================

log.info("\n  Building Figure S4_02 (classification F1 by resolution) [MAIN]...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=False)
fig.suptitle(
    "Part B - Density Category Classification Performance\n"
    "(Features: dT_median_49m, SNR_median_49m, dT_p95_49m; "
    "good-quality missions; RF = LOGO cross-validation)",
    fontsize=11,
)

methods     = ["OrdinalLogistic", "RandomForest_LOGO"]
method_cols = {"OrdinalLogistic": "#E74C3C", "RandomForest_LOGO": "#2980B9"}
method_lbls = {"OrdinalLogistic": "Ordinal LR", "RandomForest_LOGO": "Random Forest (LOGO-CV)"}

# Panel A: overall weighted F1
ax = axes[0]
bar_w = 0.30
x_pos = np.arange(len(RES_VALID))
for i, method in enumerate(methods):
    sub = df_classif[df_classif["method"] == method]
    vals = [sub[sub["resolution_m"]==r]["weighted_F1"].values[0]
            if len(sub[sub["resolution_m"]==r]) else np.nan
            for r in RES_VALID]
    offset = (i - 0.5) * bar_w
    bars = ax.bar(x_pos + offset, vals, width=bar_w,
                  color=method_cols[method], label=method_lbls[method],
                  alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, vals):
        if pd.notna(val):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=9)

ax.axhline(0.90, color="#2C3E50", linestyle="--", linewidth=1.2,
           label="F1=0.90 target")
ax.set_xticks(x_pos)
ax.set_xticklabels([f"{r}m" for r in RES_VALID])
ax.set_ylabel("Weighted F1-Score")
ax.set_ylim(0, 1.18)
ax.set_title("A) Overall Weighted F1 by Resolution")
ax.legend(fontsize=8)

# Panel B: per-class F1 at native resolution
ax = axes[1]
sub_rf = df_classif[(df_classif["method"]=="RandomForest_LOGO") &
                    (df_classif["resolution_m"]==0.10)]
if len(sub_rf):
    classes = ["Empty","Low","Medium","High"]
    f1_vals = [sub_rf[f"F1_{c}"].values[0] for c in classes]
    colors  = [DENSITY_COLORS[c] for c in classes]
    x_c     = np.arange(len(classes))
    bars    = ax.bar(x_c, f1_vals, color=colors, alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, f1_vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(0.90, color="#2C3E50", linestyle="--", linewidth=1.2,
               label="F1=0.90 target")
    ax.set_xticks(x_c)
    ax.set_xticklabels(classes)
    ax.set_ylabel("F1-Score")
    ax.set_ylim(0, 1.18)
    ax.set_title("B) Per-Class F1 at Native 0.10m\n(Random Forest LOGO-CV)")
    ax.legend(fontsize=8)

save_fig_cl_main(fig, "S4_02_classification_performance.png")



# PART C - SENSITIVITY: WITH vs WITHOUT LARGE BOMAS

log.info("\n" + "=" * 60)
log.info("PART C: Sensitivity - With vs Without Large Bomas")
log.info("=" * 60)

sens_rows = []
for res in RES_VALID:
    for subset_label, subset_mask in [
        ("all_sizes",  df_agg["Boma_Size_Category"] != "___"),  # all
        ("no_large",   df_agg["Boma_Size_Category"] != "Large"),
    ]:
        sub = df_agg[
            (df_agg["spatial_resolution_m"] == res) & subset_mask
        ].dropna(subset=["dT_median_49m","animal_count"])
        if len(sub) < 8: continue

        rho, p = stats.spearmanr(sub["dT_median_49m"], sub["animal_count"])
        sens_rows.append({
            "resolution_m": res,
            "subset":       subset_label,
            "n":            len(sub),
            "spearman_rho": round(rho, 4),
            "p_value":      round(p,   4),
            "sig":          sig_stars(p),
        })
        log.info(f"  {res}m  {subset_label:<12}: rho={rho:.4f}  p={p:.4f} {sig_stars(p)}  n={len(sub)}")

df_sens = pd.DataFrame(sens_rows)
# S4_06 not saved - result stated from log; df_sens retained for summary



# PART D - QUANTIFICATION ACCURACY: CAN WE ESTIMATE COUNT?

log.info("\n" + "=" * 60)
log.info("PART D: Count Estimation Accuracy (RF Regression, LOGO-CV)")
log.info("=" * 60)

quant_rows  = []
quant_preds = {}   # [Tier-A4] store predictions keyed by res - reused in Figure S4_03

for res in RES_VALID:
    sub = df_agg[df_agg["spatial_resolution_m"] == res].dropna(
        subset=FEATURE_COLS + ["animal_count"]).copy()
    if len(sub) < 10: continue

    X_sc   = StandardScaler().fit_transform(sub[FEATURE_COLS].values)
    y_cnt  = sub["animal_count"].values.astype(float)
    groups = sub["boma_id"].values

    logo    = LeaveOneGroupOut()
    y_pred  = np.zeros(len(sub))
    for train_idx, test_idx in logo.split(X_sc, y_cnt, groups):
        rfr = RandomForestRegressor(n_estimators=200, random_state=42)
        rfr.fit(X_sc[train_idx], y_cnt[train_idx])
        y_pred[test_idx] = rfr.predict(X_sc[test_idx])

    # store predictions for figure
    quant_preds[res] = {
        "sub":    sub,
        "y_cnt":  y_cnt,
        "y_pred": y_pred,
    }

    mae   = mean_absolute_error(y_cnt, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_cnt, y_pred))   # [Tier-A1]
    nonzero = y_cnt > 0
    mape  = np.mean(np.abs((y_cnt[nonzero] - y_pred[nonzero]) /
                            y_cnt[nonzero])) * 100 if nonzero.sum() > 0 else np.nan
    r2    = r2_score(y_cnt, y_pred)
    rho, p = stats.spearmanr(y_cnt, y_pred)

    log.info(f"  {res}m: MAE={mae:.1f} animals  RMSE={rmse:.1f}  "
             f"MAPE={mape:.1f}%  R²={r2:.3f}  "
             f"rho(pred,true)={rho:.3f} {sig_stars(p)}")

    quant_rows.append({
        "resolution_m":           res,
        "n":                      len(sub),
        "MAE_animals":            round(mae,  2),
        "RMSE_animals":           round(rmse, 2),
        "MAPE_pct":               round(mape, 2) if np.isfinite(mape) else np.nan,
        "n_nonzero_for_MAPE":     int(nonzero.sum()),
        "R2":                     round(r2,   4),
        "spearman_rho_pred_true": round(rho,  4),
        "p_value":                round(p,    4),
        "sig":                    sig_stars(p),
    })

df_quant = pd.DataFrame(quant_rows)
save_tab_app(df_quant, "S4_07_count_estimation_accuracy.csv")   # [APPENDIX]
log.info(f"\n{df_quant[['resolution_m','n','MAE_animals','RMSE_animals','MAPE_pct','R2','spearman_rho_pred_true','sig']].to_string(index=False)}")

# MAIN TABLE 3: count estimation accuracy
QUANT_MAIN_COLS = ["resolution_m", "n", "MAE_animals", "RMSE_animals",
                   "MAPE_pct", "R2", "spearman_rho_pred_true", "sig"]
save_tab_main(df_quant[QUANT_MAIN_COLS], "S4_main_03_count_accuracy.csv")
log.info("  -> Condensed count accuracy table saved to tables/main/")



# S4_03: predicted vs actual count [MAIN]

log.info("\n  Building Figure S4_03 (predicted vs actual count) [MAIN]...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=False)
fig.suptitle(
    "Part D - Predicted vs Actual Animal Count (RF Regression, LOGO-CV)\n"
    "(Features: dT_median_49m, SNR_median_49m, dT_p95_49m; "
    "good-quality missions)",
    fontsize=11,
)

for ax, res in zip(axes, RES_VALID):
    if res not in quant_preds:
        ax.set_title(f"{res}m - insufficient data")
        continue

    sub    = quant_preds[res]["sub"]
    y_cnt  = quant_preds[res]["y_cnt"]
    y_pred = quant_preds[res]["y_pred"]

    for size in SIZE_ORDER:
        mask = (sub["Boma_Size_Category"] == size).values
        ax.scatter(y_cnt[mask], y_pred[mask],
                   color=BOMA_COLORS[size], s=55, alpha=0.75,
                   label=size, zorder=5)

    max_val = max(y_cnt.max(), y_pred.max()) * 1.05
    ax.plot([0, max_val], [0, max_val], "k--", linewidth=1.2,
            alpha=0.6, label="1:1 line")

    qr = df_quant[df_quant["resolution_m"]==res]
    if len(qr):
        q = qr.iloc[0]
        ax.text(0.05, 0.95,
                f"MAE={q['MAE_animals']:.0f}  RMSE={q['RMSE_animals']:.0f}  R²={q['R2']:.3f}",
                transform=ax.transAxes, fontsize=9,
                va="top", bbox=dict(boxstyle="round,pad=0.3",
                                    facecolor="white", alpha=0.7))

    ax.set_xlabel("Actual Animal Count")
    ax.set_ylabel("Predicted Animal Count" if ax == axes[0] else "")
    ax.set_title(f"Resolution = {res}m", fontweight="bold")
    ax.legend(fontsize=8)

save_fig_main(fig, "S4_03_predicted_vs_actual_count.png")




# SUMMARY REPORT

log.info("\n" + "=" * 70)
log.info("WRITING SUMMARY REPORT (v6)")
log.info("=" * 70)

summary = [
    "=" * 70,
    "DATA ANALYSIS - STEP 4: LIVESTOCK COUNT QUANTIFICATION  (v6)",
    f"Run: {datetime.now():%Y-%m-%d %H:%M:%S}",
    "=" * 70,
    "",
    "INPUT:",
    f"  Database        : ThermalContrastDatabase_Complete.csv",
    f"  Filter          : clean (F1+F2+F3) + res<=2.5m + good-quality",
    f"  Aggregated rows : {len(df_agg)} (good) / {len(df_agg_all)} (all missions)",
    "",
    "RESEARCH QUESTION 3:",
    "  Can thermal contrast quantify livestock count precisely,",
    "  or only discriminate broad density categories?",
    "",
    "=" * 60,
    "PART A - Regression: dT_median_49m ~ animal_count",
    "=" * 60,
    "",
]
for _, row in df_spear[df_spear["group"]=="All"].iterrows():
    summary.append(
        f"  {row['resolution_m']}m: Spearman rho={row['rho']:.4f}  "
        f"p={row['p']:.4f} {row['sig']}  n={row['n']}"
    )
summary += [""]

summary += [
    "=" * 60,
    "PART A-II - Model B: animal_density_m2 as predictor  [S4-I1]",
    "=" * 60,
    "",
]
for _, row in df_density_reg.iterrows():
    summary.append(
        f"  {row['resolution_m']}m: β={row['beta']:.4f}°C/(animal/m²)  "
        f"p={row['pvalue']:.4f} {row['sig']}  "
        f"R²(B)={row['R2_modelB']:.4f}  R²(A)={row['R2_modelA_count']:.4f}  "
        f"deltaR²={row['delta_R2_B_minus_A']:+.4f}  method={row['method']}"
    )
summary += [""]

summary += [
    "=" * 60,
    "PART A-III - Per-Boma Regression Slopes  [S4-I3]",
    "=" * 60,
    "",
    f"  {'Boma':<6} {'Size':<8} {'n':>4} {'β(°C/animal)':>14} "
    f"{'SE':>8} {'p':>8} {'sig':>5} {'R²':>6} {'Intercept':>10}",
    "  " + "-" * 65,
]
for _, row in df_perboma.iterrows():
    summary.append(
        f"  B{int(row['boma_id']):<4} {str(row['Boma_Size_Category']):<8} "
        f"{row['n']:>4} {row['beta_animal_count']:>13.4f}  "
        f"{row['se']:>7.4f}  {row['pvalue']:>7.4f} "
        f"{row['sig']:>5} {row['R2']:>6.4f} {row['intercept']:>10.4f}"
    )
summary += [""]

summary += [
    "=" * 60,
    "PART B - Density Category Classification",
    "=" * 60,
    "",
]
for _, row in df_classif.iterrows():
    summary.append(
        f"  {row['method']:<25} @ {row['resolution_m']}m: "
        f"F1={row['weighted_F1']:.4f}  κ={row['cohens_kappa']:.4f}"
    )
summary += [""]

summary += [
    "=" * 60,
    "PART C - Sensitivity: With vs Without Large Bomas",
    "=" * 60,
    "",
]
for _, row in df_sens.iterrows():
    summary.append(
        f"  {row['resolution_m']}m  {row['subset']:<14}: "
        f"rho={row['spearman_rho']:.4f}  p={row['p_value']:.4f} {row['sig']}"
    )
summary += [""]

summary += [
    "=" * 60,
    "PART D - Count Estimation Accuracy (RF Regression LOGO-CV)",
    "=" * 60,
    "",
]
for _, row in df_quant.iterrows():
    summary.append(
        f"  {row['resolution_m']}m: MAE={row['MAE_animals']} animals  "
        f"RMSE={row['RMSE_animals']}  MAPE={row['MAPE_pct']:.1f}%  "
        f"R²={row['R2']:.4f}  "
        f"rho(pred,true)={row['spearman_rho_pred_true']:.4f} {row['sig']}"
    )
summary += [""]

summary += [
    "=" * 60,
    "OUTPUTS  (v6 - main/appendix split)",
    "=" * 60,
    "",
    "  ── Main figures (3): figures/main/",
    "    [MAIN]     S4_01_scatter_dT_vs_count.png",
    "    [MAIN]     S4_02_classification_performance.png",
    "    [MAIN]     S4_03_predicted_vs_actual_count.png",
    "",
    "  ── Appendix figures (1): figures/appendix/",
    "    [APPENDIX] S4_06_per_boma_slopes.png           [S4-I3]",
    "",
    "  ── Main tables (3): tables/main/",
    "    [MAIN]     S4_main_01_spearman.csv",
    "    [MAIN]     S4_main_02_classification.csv",
    "    [MAIN]     S4_main_03_count_accuracy.csv",
    "",
    "  ── Appendix tables (7): tables/appendix/",
    "    [APPENDIX] S4_03_spearman_correlations.csv     (Step 5 dependency)",
    "    [APPENDIX] S4_04_classification_metrics.csv    (Step 5 dependency)",
    "    [APPENDIX] S4_05_confusion_matrix_0p1m.csv     (occupancy evidence)",
    "    [APPENDIX] S4_05_confusion_matrix_1p0m.csv     (occupancy evidence)",
    "    [APPENDIX] S4_05_confusion_matrix_2p5m.csv     (occupancy evidence)",
    "    [APPENDIX] S4_07_count_estimation_accuracy.csv (Step 5 dependency)",
    "    [APPENDIX] S4_08_density_regression.csv        (Step 5 dependency) [S4-I1]",
    "",
    "  ── Reports: reports/",
    "    S4_v6_summary.txt",
    "    step4_v6_run.log",
    "",
    "  ── REMOVED IN v6 (traceability):",
    "    S4_04_dT_by_density_category.png  -> KW result cited qualitatively; F1 in S4_02",
    "    S4_05_scatter_dT_vs_density.png   -> density rho~0.82*** in run log; S4_08 kept",
    "    S4_00_aggregated_dataset.csv      -> raw intermediate; no cited numbers",
    "    S4_01_regression_model_comparison -> AIC/R2 values in run log",
    "    S4_02_regression_coefficients.csv -> beta/p values in run log (Part A-III)",
    "    S4_06_sensitivity_large_bomas.csv -> df_sens in summary Part C; run log",
    "    S4_09_classification_4feature.csv -> delta_F1 in S4_main_02 table",
    "    S4_10_per_boma_slopes.csv         -> beta/R2 per boma in summary Part A-III",
    "    S4_11_feature_importances.csv     -> stated qualitatively in one sentence",
    "",
    "NOTE FOR STEP 5:",
    "  Update STEP4_DIR references to tables/appendix/ for:",
    "    S4_03_spearman_correlations.csv",
    "    S4_04_classification_metrics.csv",
    "    S4_07_count_estimation_accuracy.csv",
    "    S4_08_density_regression.csv",
    "",
    "NEXT STEPS:",
    "  Proceed to Analysis Step 5: Synthesis & Satellite Mission Assessment.",
    "  Update Step 5 STEP4_DIR path per note above.",
]

(REP_DIR / "S4_v6_summary.txt").write_text("\n".join(summary), encoding="utf-8")
log.info("\n" + "\n".join(summary))

log.info("\n" + "=" * 70)
log.info("STEP 4 v6 COMPLETE")
log.info(f"  Main figures   : {FIG_MAIN}")
log.info(f"  App  figures   : {FIG_APP}")
log.info(f"  Main tables    : {TAB_MAIN}")
log.info(f"  App  tables    : {TAB_APP}")
log.info(f"  Reports        : {REP_DIR}")
log.info(f"Finished  : {datetime.now():%Y-%m-%d %H:%M:%S}")
log.info("=" * 70)
