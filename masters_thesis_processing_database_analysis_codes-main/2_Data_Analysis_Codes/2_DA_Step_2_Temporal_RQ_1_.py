#!/usr/bin/env python3
"""
Data Analysis - Step 2: Temporal Thermal Contrast Analysis 

Reads: ThermalContrastDatabase_Complete_v2.csv  (DP Step 4 output)
Writes : Step2/figures/main/     - 2 thesis body figures
         Step2/figures/appendix/ - 2 supporting figures
         Step2/tables/main/      - 1 condensed thesis body table
         Step2/tables/appendix/  - 3 cited appendix tables
         Step2/reports/          - model summary + threshold JSON + run log

Answers RQ1: optimal acquisition time for boma detection.
Design decisions annotated with codes for thesis traceability.

  Appendix condensed from 5 figures / 12 tables to 2 / 3.
  All computation retained; only save() calls removed for dropped outputs.

  Figures kept:  S2_01 (3-panel BG comparison), S2_04 (residual diagnostics)
  Figures dropped: S2_03 (duplicates main Panel B), S2_05 (n~15 per boma),
                   S2_06 (EMMs stated in text)

  Tables kept:   S2_03 (posthoc contrasts), S2_06 (P_detect by time),
                 S2_08 (M4 interaction slopes)
  Tables dropped: S2_02/04/05/07/09/10/11/12/13

  Computations dropped (no downstream dependency):
    det_rows2 / df_det_size, per-boma ROC block, S2_06 figure,
    df_roc construction, sens_rows loop

  Computations retained:
    res_sensitivity fit (logged), r2_rows (logged),
    df_det_time (feeds main Panel B), density stratum fits (logged),
    df_contrasts / emm_vals (feed S2_03)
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
from scipy import stats
from sklearn.metrics import roc_curve, auc, confusion_matrix
import statsmodels.formula.api as smf
import json



# CONFIGURATION -- edit paths before running

CSV_PATH = Path(
    r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP"
    r"\4_Thermal_Contrast_Database\ThermalContrastDatabase_Complete_v2.csv"
)

OUT_DIR = Path(
    r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP"
    r"\7_Data_Analysis\Step2_1"
)

FIG_DIR      = OUT_DIR / "figures"
FIG_MAIN_DIR = FIG_DIR / "main"       # 2 thesis body figures
FIG_APP_DIR  = FIG_DIR / "appendix"   # 2 supporting figures
TAB_DIR      = OUT_DIR / "tables"
TAB_MAIN_DIR = TAB_DIR / "main"       # 1 condensed table
TAB_APP_DIR  = TAB_DIR / "appendix"   # 3 cited appendix tables
REP_DIR      = OUT_DIR / "reports"

for _d in [FIG_DIR, FIG_MAIN_DIR, FIG_APP_DIR,
           TAB_DIR, TAB_MAIN_DIR, TAB_APP_DIR, REP_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(REP_DIR / "step2_run.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# Constants 
NATIVE_RES    = 0.10
GOOD_FLAG     = "good"
TIME_ORDER    = ["18:00", "20:00", "22:00", "00:00", "02:00", "04:00", "06:00"]
SIZE_ORDER    = ["Small", "Medium", "Large"]
DENSITY_ORDER = ["Empty", "Low", "Medium", "High"]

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



# HELPERS

def clean_time_label(t) -> str:
    if pd.isna(t):
        return "Unknown"
    parts = str(t).strip().split(":")
    if len(parts) >= 2:
        try:
            return f"{int(parts[0]) % 24:02d}:00"
        except ValueError:
            pass
    return "Unknown"


def sig_stars(p: float) -> str:
    if not np.isfinite(p): return ""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def save_fig_main(fig: plt.Figure, name: str) -> None:
    """Save to figures/main/ (thesis body)."""
    path = FIG_MAIN_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [MAIN]     Saved: {path.name}")


def save_fig_app(fig: plt.Figure, name: str) -> None:
    """Save to figures/appendix/."""
    path = FIG_APP_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [APPENDIX] Saved: {path.name}")


def extract_r2(result) -> dict:
    is_ols = getattr(result, "_is_ols_fallback", False)
    if is_ols:
        return {
            "r2":     round(float(result.rsquared),     4),
            "r2_adj": round(float(result.rsquared_adj), 4),
            "type":   "OLS_R2",
        }
    try:
        sigma2_res    = float(result.scale)
        sigma2_random = float(result.cov_re.values[0][0])
        fe_pred       = (result.fittedvalues - result.random_effects_values
                         if hasattr(result, "random_effects_values")
                         else result.fittedvalues)
        sigma2_fixed  = float(np.var(fe_pred, ddof=1))
        total         = sigma2_fixed + sigma2_random + sigma2_res
        r2_m = sigma2_fixed / total if total > 0 else np.nan
        r2_c = (sigma2_fixed + sigma2_random) / total if total > 0 else np.nan
        return {
            "r2_marginal":    round(r2_m, 4),
            "r2_conditional": round(r2_c, 4),
            "sigma2_fixed":   round(sigma2_fixed, 4),
            "sigma2_random":  round(sigma2_random, 4),
            "sigma2_residual":round(sigma2_res, 4),
            "type": "MixedLM_Nakagawa",
        }
    except Exception as e:
        return {"r2": np.nan, "type": f"MixedLM_failed: {e}"}



# LOAD & PREPROCESS

log.info("=" * 70)
log.info("DATA ANALYSIS -- STEP 2: TEMPORAL THERMAL CONTRAST ANALYSIS  (v6)")
log.info(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}")
log.info("=" * 70)
log.info(f"\nLoading: {CSV_PATH.name}")

LOAD_COLS = [
    "flight_stem", "mission_number", "night", "date", "time_utc",
    "boma_id", "spatial_resolution_m", "offset_id",
    "T_median_boma", "T_bg_49m_median", "T_bg_98m_median",
    "T_bg_49m_std", "T_bg_98m_std",
    "T_bg_global_median_native",
    "n_boma_pixels", "n_bg_49m_pixels",
    "insufficient_sample_49m", "insufficient_sample_98m",
    "animal_count", "boma_area_m2", "animal_density_m2",
    "Boma_Size_Category", "Animal_Density_Category",
    "temperature_C", "relativehumidity", "windspeed_ms",
    "precipitation_mm", "radiation_Wm2",
    "data_quality_flag",
]

df_all = pd.read_csv(CSV_PATH, usecols=lambda c: c in LOAD_COLS, low_memory=False)
log.info(f"  Full dataset : {df_all.shape[0]:,} rows x {df_all.shape[1]} columns")

df_all["time_label"]       = df_all["time_utc"].apply(clean_time_label)
df_all["dT_median_49m"]    = df_all["T_median_boma"] - df_all["T_bg_49m_median"]
df_all["dT_median_98m"]    = df_all["T_median_boma"] - df_all["T_bg_98m_median"]
df_all["dT_median_global"] = df_all["T_median_boma"] - df_all["T_bg_global_median_native"]
df_all["SNR_median_49m"]   = np.where(
    df_all["T_bg_49m_std"].fillna(0) > 0,
    df_all["dT_median_49m"] / df_all["T_bg_49m_std"], np.nan
)
df_all["occupied"] = (df_all["animal_count"].fillna(0) > 0).astype(int)

df_native = df_all[df_all["spatial_resolution_m"] == NATIVE_RES].copy()
log.info(f"  Native (0.10m) : {len(df_native):,} rows")

df_good = df_native[df_native["data_quality_flag"] == GOOD_FLAG].copy()
log.info(
    f"  Primary subset (good only): {len(df_good):,} rows "
    f"({df_good['flight_stem'].nunique()} missions x "
    f"{df_good['boma_id'].nunique()} bomas)"
)

df_good["boma_id"]   = df_good["boma_id"].astype(int)
df_native["boma_id"] = df_native["boma_id"].astype(int)

for _df in [df_good, df_native]:
    _df["time_label"] = pd.Categorical(_df["time_label"], categories=TIME_ORDER, ordered=True)
    _df["Boma_Size_Category"] = pd.Categorical(_df["Boma_Size_Category"], categories=SIZE_ORDER)

t20_good = df_good[df_good["time_label"] == "20:00"]
log.info(
    f"  20:00 slot: {len(t20_good)} records "
    f"(occupied={t20_good['occupied'].sum()}, empty={(t20_good['occupied']==0).sum()})"
)



# PART A- MIXED-EFFECTS REGRESSION

log.info("\n--- Part A: Mixed-Effects Regression ---")


def fit_mixedlm(df, formula, reml=True, label=""):
    """MixedLM with lbfgs -> nm -> powell optimiser chain; OLS fallback if all fail [S2-D7]."""
    data   = df.dropna(subset=["dT_median_49m", "boma_id"]).copy()
    groups = data["boma_id"]
    for method in ["lbfgs", "nm", "powell"]:
        try:
            result = smf.mixedlm(formula, data=data, groups=groups).fit(reml=reml, method=method)
            result._is_ols_fallback = False
            result._fit_method      = method
            if label:
                log.info(f"  [{label}] MixedLM ({method}) AIC={result.aic:.2f}")
            return result
        except Exception as e:
            log.warning(f"  [{label}] MixedLM/{method} failed: {e}")
    log.warning(f"  [{label}] All MixedLM failed -> OLS fallback.")
    try:
        result = smf.ols(formula + " + C(boma_id)", data=data).fit()
        result._is_ols_fallback = True
        result._fit_method      = "OLS_fallback"
        if label:
            log.info(f"  [{label}] OLS fallback AIC={result.aic:.2f} R2={result.rsquared:.4f}")
        return result
    except Exception as e2:
        log.error(f"  [{label}] OLS also failed: {e2}")
        return None


def model_summary_text(result, label):
    if result is None:
        return [f"{label}: FAILED TO CONVERGE", ""]
    is_ols = getattr(result, "_is_ols_fallback", False)
    method = getattr(result, "_fit_method", "unknown")
    header = [f"{'='*70}", f"MODEL: {label}", f"{'='*70}"]
    if is_ols:
        header += [
            f"FIT METHOD     : OLS + C(boma_id) fixed dummy [S2-D7]",
            f"N observations : {int(result.nobs)}",
            f"R2             : {result.rsquared:.4f}",
            f"AIC            : {result.aic:.4f}",
        ]
    else:
        header += [
            f"FIT METHOD     : MixedLM -- {method}",
            f"N observations : {int(result.nobs)}",
            f"N groups       : {result.ngroups}",
            f"LogLik         : {result.llf:.4f}",
            f"AIC            : {result.aic:.4f}",
        ]
    header += [
        "",
        f"{'Parameter':<55} {'Coef':>8} {'SE':>8} {'stat':>7} {'p':>8} {'Sig'}",
        "-" * 95,
    ]
    params, bse, pvals = result.params, result.bse, result.pvalues
    for pname in params.index:
        if is_ols and "boma_id" in str(pname):
            continue
        coef = params[pname]; se = bse[pname]; p = pvals[pname]
        stat = coef / se if se > 0 else np.nan
        header.append(
            f"{pname:<55} {coef:>8.4f} {se:>8.4f} {stat:>7.3f} {p:>8.4f} {sig_stars(p)}"
        )
    footer = ["-" * 95]
    if not is_ols:
        footer.append(f"Random effect variance: {result.cov_re.values[0][0]:.4f}")
        footer.append(f"Residual variance     : {result.scale:.4f}")
    footer.append("")
    return header + footer


# fit M0-M4 with ML for AIC/BIC comparison
log.info("  Fitting M0-M4 comparison (ML) ...")
FORMULAS = {
    "M0_Null":       "dT_median_49m ~ 1",
    "M1_Time":       "dT_median_49m ~ C(time_label, Treatment(reference='18:00'))",
    "M2_Full":      ("dT_median_49m ~ C(time_label, Treatment(reference='18:00'))"
                     " + animal_count"
                     " + C(Boma_Size_Category, Treatment(reference='Small'))"
                     " + radiation_Wm2"),
    "M3_Reduced":   ("dT_median_49m ~ C(time_label, Treatment(reference='18:00'))"
                     " + animal_count"
                     " + C(Boma_Size_Category, Treatment(reference='Small'))"),
    "M4_Interaction":(
        "dT_median_49m ~ C(time_label, Treatment(reference='18:00'))"
        " + animal_count"
        " + C(Boma_Size_Category, Treatment(reference='Small'))"
        " + animal_count:C(Boma_Size_Category, Treatment(reference='Small'))"
    ),
}

model_results_ml = {}
comparison_rows  = []

for mname, formula in FORMULAS.items():
    res = fit_mixedlm(df_good, formula, reml=False, label=mname)
    model_results_ml[mname] = res
    if res is not None:
        comparison_rows.append({
            "model":           mname,
            "fit_method":      getattr(res, "_fit_method", "unknown"),
            "is_ols_fallback": getattr(res, "_is_ols_fallback", False),
            "formula":         formula,
            "n":               int(res.nobs),
            "AIC":             round(res.aic, 3),
            "BIC":             round(res.bic, 3),
            "LogLik":          round(res.llf, 3),
        })

df_comparison = pd.DataFrame(comparison_rows)
if not df_comparison.empty:
    df_comparison["dAIC"] = (df_comparison["AIC"] - df_comparison["AIC"].min()).round(3)
    df_comparison["dBIC"] = (df_comparison["BIC"] - df_comparison["BIC"].min()).round(3)
    # full comparison CSV dropped; condensed 5-row table retained
    log.info(f"\n{df_comparison[['model','fit_method','AIC','BIC','dAIC','dBIC']].to_string(index=False)}\n")

    # MAIN TABLE 1: condensed 5-row model comparison
    best_model = df_comparison.loc[df_comparison["AIC"].idxmin(), "model"]
    condensed  = df_comparison[["model", "AIC", "BIC", "dAIC", "dBIC"]].copy()
    condensed.columns = ["Model", "AIC", "BIC", "dAIC", "dBIC"]
    condensed["Best"] = condensed["Model"].apply(lambda m: "yes" if m == best_model else "")
    condensed.to_csv(TAB_MAIN_DIR / "T1_model_comparison_condensed.csv", index=False)
    log.info("  [MAIN TABLE 1] T1_model_comparison_condensed.csv")

# M4 interaction coefficients [S2-I1]
log.info("\n  [S2-I1] M4 interaction extraction ...")
res_m4 = model_results_ml.get("M4_Interaction")
interaction_rows = []

if res_m4 is not None:
    params = res_m4.params; pvals = res_m4.pvalues
    bse = res_m4.bse; conf = res_m4.conf_int()
    beta_small = params.get("animal_count", np.nan)
    se_small   = bse.get("animal_count", np.nan)
    p_small    = pvals.get("animal_count", np.nan)

    def _get_ix(size_label):
        cands = [k for k in params.index if "animal_count" in str(k) and size_label in str(k)]
        if cands:
            k = cands[0]
            return params[k], bse[k], pvals[k], conf.loc[k, 0], conf.loc[k, 1]
        return np.nan, np.nan, np.nan, np.nan, np.nan

    d_med, se_d_med, p_d_med, lo_d_med, hi_d_med = _get_ix("Medium")
    d_lrg, se_d_lrg, p_d_lrg, lo_d_lrg, hi_d_lrg = _get_ix("Large")
    beta_medium = beta_small + d_med if np.isfinite(d_med) else np.nan
    beta_large  = beta_small + d_lrg if np.isfinite(d_lrg) else np.nan

    log.info(f"    beta_Small : {beta_small:.4f} C/animal  p={p_small:.4f} {sig_stars(p_small)}")
    if np.isfinite(d_med):
        log.info(f"    Delta_Medium: {d_med:.4f}  p={p_d_med:.4f} {sig_stars(p_d_med)}")
    if np.isfinite(d_lrg):
        log.info(f"    Delta_Large : {d_lrg:.4f}  p={p_d_lrg:.4f} {sig_stars(p_d_lrg)}")
    log.info(f"    => beta_Medium={beta_medium:.4f}  beta_Large={beta_large:.4f}")

    if not df_comparison.empty:
        m4r = df_comparison[df_comparison["model"] == "M4_Interaction"]
        m3r = df_comparison[df_comparison["model"] == "M3_Reduced"]
        if not m4r.empty and not m3r.empty:
            log.info(f"    M4 vs M3: dAIC={float(m4r['AIC'].values[0]) - float(m3r['AIC'].values[0]):+.2f}")

    for size, beta_val, d_val, se_d, p_d, lo_d, hi_d in [
        ("Small",  beta_small,  0.0,   se_small,  p_small,  np.nan, np.nan),
        ("Medium", beta_medium, d_med, se_d_med,  p_d_med,  lo_d_med, hi_d_med),
        ("Large",  beta_large,  d_lrg, se_d_lrg,  p_d_lrg,  lo_d_lrg, hi_d_lrg),
    ]:
        interaction_rows.append({
            "Boma_Size_Category":  size,
            "beta_animal_count":   round(float(beta_val), 5) if np.isfinite(beta_val) else None,
            "delta_beta_vs_Small": round(float(d_val), 5)   if np.isfinite(d_val)   else None,
            "se_delta_beta":       round(float(se_d), 5)    if np.isfinite(se_d)    else None,
            "p_delta_beta":        round(float(p_d), 5)     if np.isfinite(p_d)     else None,
            "sig":                 sig_stars(p_d)           if np.isfinite(p_d)     else "",
            "ci_lower":            round(float(lo_d), 5)    if np.isfinite(lo_d)    else None,
            "ci_upper":            round(float(hi_d), 5)    if np.isfinite(hi_d)    else None,
            "fit_method":          getattr(res_m4, "_fit_method", "unknown"),
        })
else:
    log.warning("  [S2-I1] M4 failed -- interaction table empty.")

# APPENDIX TABLE 3: M4 interaction slopes
pd.DataFrame(interaction_rows).to_csv(TAB_APP_DIR / "S2_08_m4_interaction_slopes.csv", index=False)
log.info("  [APPENDIX TABLE 3] S2_08_m4_interaction_slopes.csv")

# refit with REML for inference (ML used above for AIC/BIC only)
log.info("  Fitting M2_Full (REML) and M3_Reduced (REML) ...")
formula_full = (
    "dT_median_49m ~ C(time_label, Treatment(reference='18:00'))"
    " + animal_count"
    " + C(Boma_Size_Category, Treatment(reference='Small'))"
    " + radiation_Wm2"
)
formula_reduced = (
    "dT_median_49m ~ C(time_label, Treatment(reference='18:00'))"
    " + animal_count"
    " + C(Boma_Size_Category, Treatment(reference='Small'))"
)
res_full    = fit_mixedlm(df_good, formula_full,    reml=True, label="M2_Full_REML")
res_reduced = fit_mixedlm(df_good, formula_reduced, reml=True, label="M3_Reduced_REML")

# R^2 - logged; CSV not saved (values stated in text)
r2_rows = []
for lbl, res_r2 in [("M2_Full_REML", res_full), ("M3_Reduced_REML", res_reduced)]:
    if res_r2 is None:
        continue
    r2_info = extract_r2(res_r2)
    r2_info["model"] = lbl
    r2_rows.append(r2_info)
    if r2_info["type"] == "OLS_R2":
        log.info(f"  [{lbl}] R2={r2_info['r2']:.4f}  Adj-R2={r2_info['r2_adj']:.4f}")
    else:
        log.info(f"  [{lbl}] marginal R2={r2_info.get('r2_marginal','N/A')}  "
                 f"conditional R2={r2_info.get('r2_conditional','N/A')}")
# S2_10 not saved

# safe defaults if model did not converge
emm = {}

# model summary report - always written
rpt_lines = []
rpt_lines += model_summary_text(res_full,    "M2_Full (REML) -- Primary")
rpt_lines += model_summary_text(res_reduced, "M3_Reduced (REML) -- No radiation")
if res_full is not None and "radiation_Wm2" in res_full.pvalues.index:
    p_rad    = res_full.pvalues["radiation_Wm2"]
    coef_rad = res_full.params["radiation_Wm2"]
    is_ols   = getattr(res_full, "_is_ols_fallback", False)
    rpt_lines += [
        f"D6 MEDIATION TEST {'[OLS fallback]' if is_ols else '[MixedLM]'}:",
        f"  radiation_Wm2 coef={coef_rad:.4f}  p={p_rad:.4f} {sig_stars(p_rad)}",
        ("  -> CONFIRMED: non-significant once C(time_label) in model."
         if p_rad >= 0.05 else
         "  -> NOT CONFIRMED: radiation remains significant -- investigate."),
        "",
    ]
(REP_DIR / "S2_01_model_summary.txt").write_text("\n".join(rpt_lines), encoding="utf-8")
log.info("  [REPORT]   S2_01_model_summary.txt")

# sensitivity: refit on all 18 missions including rain-flagged; result logged only
log.info("  Sensitivity: M2_Full on all missions ...")
res_sensitivity = fit_mixedlm(df_native, formula_full, reml=True, label="M2_Full_AllMissions")
if res_full is not None and res_sensitivity is not None:
    log.info("  Sensitivity check -- key temporal coefficients (good-only vs all missions):")
    for param in [p for p in res_full.params.index if "time_label" in str(p)]:
        if param not in res_sensitivity.params.index:
            continue
        c_g = res_full.params[param]; p_g = res_full.pvalues[param]
        c_a = res_sensitivity.params[param]; p_a = res_sensitivity.pvalues[param]
        log.info(f"    {param[:50]}: good={c_g:+.4f}({sig_stars(p_g)})  all={c_a:+.4f}({sig_stars(p_a)})")
# S2_04 not saved



# PART A-II -- DENSITY STRATUM SENSITIVITY
# Per-stratum coefficients and EMMs logged; S2_11/12/13 CSVs not saved.

log.info("\n--- Part A-II: Density Stratum Sensitivity [S2-D10] ---")

formula_dens = (
    "dT_median_49m ~ C(time_label, Treatment(reference='18:00'))"
    " + animal_count"
    " + C(Boma_Size_Category, Treatment(reference='Small'))"
)
density_emm_rows  = []
OCCUPIED_STRATA   = ["Low", "Medium", "High"]

for stratum in OCCUPIED_STRATA:
    df_stratum = df_good[df_good["Animal_Density_Category"] == stratum].copy()
    n_stratum  = len(df_stratum)
    n_sizes    = df_stratum["Boma_Size_Category"].nunique()
    log.info(f"\n  Stratum '{stratum}': n={n_stratum}, unique_sizes={n_sizes}")
    if n_stratum < 10:
        log.warning(f"    Skipping -- insufficient records")
        continue

    formula_use = (
        "dT_median_49m ~ C(time_label, Treatment(reference='18:00')) + animal_count"
        if n_sizes <= 1 else formula_dens
    )
    if n_sizes <= 1:
        log.info("    Note: single size class -- dropping C(Boma_Size_Category)")

    res_dens = fit_mixedlm(df_stratum, formula_use, reml=True, label=f"M3_{stratum}")
    if res_dens is None:
        log.warning(f"    Model failed for '{stratum}'")
        continue

    r2_d = extract_r2(res_dens)
    log.info(f"    R2={r2_d.get('r2', r2_d.get('r2_marginal', 'N/A'))}  "
             f"method={getattr(res_dens, '_fit_method', 'unknown')}")

    for pname in res_dens.params.index:
        if "time_label" not in str(pname) or "boma_id" in str(pname):
            continue
        coef = res_dens.params[pname]; se = res_dens.bse[pname]; pval = res_dens.pvalues[pname]
        log.info(f"    {pname[:50]}: beta={coef:+.4f}  p={pval:.4f} {sig_stars(pval)}")

    mean_count_d = df_stratum["animal_count"].mean()
    mean_rad_d   = df_stratum["radiation_Wm2"].mean() if "radiation_Wm2" in df_stratum.columns else 0.0

    for tlab in TIME_ORDER:
        if tlab not in df_stratum["time_label"].values:
            continue
        try:
            pred_df_d = pd.DataFrame({
                "time_label":         pd.Categorical([tlab], categories=TIME_ORDER),
                "animal_count":       [mean_count_d],
                "Boma_Size_Category": pd.Categorical(["Small"], categories=SIZE_ORDER),
                "radiation_Wm2":      [mean_rad_d],
                "boma_id":            [int(df_stratum["boma_id"].iloc[0])],
            })
            pred_val = float(res_dens.predict(pred_df_d).iloc[0])
        except Exception:
            pred_val = np.nan
        density_emm_rows.append({
            "density_stratum": stratum, "time_label": tlab,
            "EMM": round(pred_val, 4) if np.isfinite(pred_val) else np.nan,
            "mean_animal_count": round(mean_count_d, 1),
        })

df_dens_emm = pd.DataFrame(density_emm_rows)
log.info("\n  Density stratum EMMs at 04:00 UTC:")
for stratum in OCCUPIED_STRATA:
    row = df_dens_emm[(df_dens_emm["density_stratum"] == stratum) &
                      (df_dens_emm["time_label"] == "04:00")]
    if not row.empty:
        log.info(f"    {stratum}: EMM={float(row['EMM'].values[0]):.3f}C")
# S2_11/12/13 not saved

# post-hoc contrasts [S2-D9] - APPENDIX TABLE 1
log.info("  Post-hoc time contrasts [S2-D9] ...")
contrast_rows = []
if res_full is not None:
    mean_count = df_good["animal_count"].mean()
    mean_rad   = df_good["radiation_Wm2"].mean()
    is_ols_ph  = getattr(res_full, "_is_ols_fallback", False)
    n_obs_ph   = int(res_full.nobs)
    emm_vals   = {}
    emm_var    = {}

    for tlab in TIME_ORDER:
        pred_df = pd.DataFrame({
            "time_label":         pd.Categorical([tlab], categories=TIME_ORDER),
            "animal_count":       [mean_count],
            "Boma_Size_Category": pd.Categorical(["Small"], categories=SIZE_ORDER),
            "radiation_Wm2":      [mean_rad],
            "boma_id":            [int(df_good["boma_id"].iloc[0])],
        })
        try:
            emm_vals[tlab] = float(res_full.predict(pred_df).iloc[0])
        except Exception:
            emm_vals[tlab] = np.nan; emm_var[tlab] = np.nan; continue
        try:
            if is_ols_ph:
                emm_var[tlab] = float(res_full.get_prediction(pred_df).se_mean.iloc[0]) ** 2
            else:
                emm_var[tlab] = float(res_full.scale) / n_obs_ph
        except Exception:
            emm_var[tlab] = np.nan

    emm = emm_vals
    df_degrees = n_obs_ph - len(res_full.params) if is_ols_ph else None

    for i, t1 in enumerate(TIME_ORDER):
        for t2 in TIME_ORDER[i + 1:]:
            v1, v2 = emm_vals.get(t1, np.nan), emm_vals.get(t2, np.nan)
            var1, var2 = emm_var.get(t1, np.nan), emm_var.get(t2, np.nan)
            diff = v1 - v2 if (np.isfinite(v1) and np.isfinite(v2)) else np.nan
            if np.isfinite(var1) and np.isfinite(var2):
                se_diff = float(np.sqrt(var1 + var2))
            elif is_ols_ph:
                n_g = max(len(df_good[df_good["time_label"] == t1]),
                          len(df_good[df_good["time_label"] == t2]), 1)
                se_diff = float(np.sqrt(2 * res_full.mse_resid / n_g))
            else:
                se_diff = float(np.sqrt(2 * res_full.scale / n_obs_ph))
            if np.isfinite(diff) and se_diff > 0:
                sv = diff / se_diff
                pv = float(2 * (stats.t.sf(abs(sv), df=df_degrees)
                                if is_ols_ph and df_degrees else stats.norm.sf(abs(sv))))
                ci_lo, ci_hi = diff - 1.96 * se_diff, diff + 1.96 * se_diff
            else:
                sv = pv = ci_lo = ci_hi = np.nan
            contrast_rows.append({
                "time_A": t1, "time_B": t2,
                "EMM_A":              round(v1, 4)    if np.isfinite(v1)    else np.nan,
                "EMM_B":              round(v2, 4)    if np.isfinite(v2)    else np.nan,
                "contrast_A_minus_B": round(diff, 4)  if np.isfinite(diff)  else np.nan,
                "SE":                 round(se_diff, 4) if np.isfinite(se_diff) else np.nan,
                "stat":               round(sv, 3)    if np.isfinite(sv)    else np.nan,
                "p_value":            round(pv, 4)    if np.isfinite(pv)    else np.nan,
                "sig":                sig_stars(pv)   if np.isfinite(pv)    else "",
                "CI_lower_95":        round(ci_lo, 4) if np.isfinite(ci_lo) else np.nan,
                "CI_upper_95":        round(ci_hi, 4) if np.isfinite(ci_hi) else np.nan,
                "stat_type":          "t" if is_ols_ph else "z",
                "EMM_reference":      "Small boma, mean animal_count, mean radiation_Wm2",
            })

    df_contrasts = pd.DataFrame(contrast_rows)
    # APPENDIX TABLE 1
    df_contrasts.to_csv(TAB_APP_DIR / "S2_03_posthoc_contrasts.csv", index=False)
    log.info("  [APPENDIX TABLE 1] S2_03_posthoc_contrasts.csv")
    log.info("  Key EMMs (Small boma, mean count/rad):")
    for tlab, val in emm_vals.items():
        log.info(f"    {tlab} : {val:.3f}C" if np.isfinite(val) else f"    {tlab} : N/A")


# PART B- ROC-BASED DETECTION THRESHOLD

log.info("\n--- Part B: ROC-Based Detection Threshold [S2-D5] ---")

roc_df = df_good[
    ["dT_median_49m", "occupied", "time_label",
     "Boma_Size_Category", "Animal_Density_Category", "animal_count", "boma_id"]
].dropna(subset=["dT_median_49m"])

y_true  = roc_df["occupied"].values
y_score = roc_df["dT_median_49m"].values

fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
roc_auc = auc(fpr, tpr)
log.info(f"  ROC AUC = {roc_auc:.4f}")

youden_j   = tpr - fpr
best_idx   = int(np.argmax(youden_j))
youden_thr = float(thresholds[best_idx])
youden_tpr = float(tpr[best_idx])
youden_fpr = float(fpr[best_idx])
youden_tnr = 1.0 - youden_fpr
log.info(f"  Youden threshold = {youden_thr:.4f}C  Sens={youden_tpr:.3f}  Spec={youden_tnr:.3f}")
# df_roc not constructed; threshold values written to JSON only

y_pred = (y_score >= youden_thr).astype(int)
cm_arr = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm_arr.ravel()
ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
log.info(f"  Confusion: TP={tp}, FP={fp}, TN={tn}, FN={fn}  PPV={ppv:.3f}  NPV={npv:.3f}")

# detection probability by time slot - APPENDIX TABLE 2
det_rows = []
for tlab in TIME_ORDER:
    sub = roc_df[roc_df["time_label"] == tlab]
    occ = sub[sub["occupied"] == 1]; emp = sub[sub["occupied"] == 0]
    n_occ = len(occ); n_emp = len(emp)
    n_det_occ = int((occ["dT_median_49m"] >= youden_thr).sum())
    n_det_emp = int((emp["dT_median_49m"] >= youden_thr).sum())
    det_rows.append({
        "time_label":              tlab,
        "n_total":                 len(sub),
        "n_occupied":              n_occ,
        "n_detected_occupied":     n_det_occ,
        "detection_prob_occupied": round(n_det_occ / n_occ, 4) if n_occ > 0 else np.nan,
        "n_empty":                 n_emp,
        "n_false_alarm_empty":     n_det_emp,
        "false_alarm_rate":        round(n_det_emp / n_emp, 4) if n_emp > 0 else np.nan,
        "median_dT_occupied":      round(occ["dT_median_49m"].median(), 4) if n_occ > 0 else np.nan,
        "median_dT_empty":         round(emp["dT_median_49m"].median(), 4) if n_emp > 0 else np.nan,
    })

df_det_time = pd.DataFrame(det_rows)
df_det_time.to_csv(TAB_APP_DIR / "S2_06_detection_by_time.csv", index=False)
log.info("  [APPENDIX TABLE 2] S2_06_detection_by_time.csv")
for _, row in df_det_time.iterrows():
    p_det = row["detection_prob_occupied"]; fa = row["false_alarm_rate"]
    log.info(f"    {row['time_label']} : P_detect="
             f"{'N/A' if pd.isna(p_det) else f'{p_det:.3f}'}  "
             f"FA={'N/A' if pd.isna(fa) else f'{fa:.3f}'}  "
             f"n_occ={int(row['n_occupied'])}")

# det_rows2 / df_det_size not constructed; S2_07 not saved

# Youden threshold JSON - always written; Step 3 reads this
youden_record = {
    "youden_threshold_dT_median_49m": round(youden_thr, 6),
    "roc_auc":                        round(roc_auc, 6),
    "sensitivity_at_threshold":       round(youden_tpr, 6),
    "specificity_at_threshold":       round(youden_tnr, 6),
    "ppv_at_threshold":               round(float(ppv) if np.isfinite(ppv) else 0.0, 6),
    "npv_at_threshold":               round(float(npv) if np.isfinite(npv) else 0.0, 6),
    "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    "n_occupied":       int(y_true.sum()),
    "n_empty":          int((y_true == 0).sum()),
    "derived_from":     "good-quality missions only (n=90)",
    "model_fit_method": getattr(res_full, "_fit_method", "N/A") if res_full else "N/A",
    "generated":        str(datetime.now()),
}
(REP_DIR / "S2_youden_threshold.json").write_text(
    json.dumps(youden_record, indent=2), encoding="utf-8"
)
log.info(f"  [REPORT]   S2_youden_threshold.json (thr={youden_thr:.4f}C, AUC={roc_auc:.4f}) -- Step 3 input")

# per-boma ROC [S2-I2] removed; S2_05 and S2_09 dropped



# PART C- APPENDIX FIGURES

log.info("\n--- Part C: Appendix Figures ---")

is_ols_primary = getattr(res_full, "_is_ols_fallback", False) if res_full else False
emm_note = "(OLS predictions)" if is_ols_primary else "(MixedLM predictions)"

# S2_01: temporal contrast all 3 BG metrics [APPENDIX FIG 1]
# the only figure showing 98m and Global BG profiles side by side
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(
    "Temporal Thermal Contrast -- Observed dT_median + Model Predictions\n"
    f"(Native 0.10m; good-quality missions; shaded=IQR; EMM {emm_note})",
    fontsize=11,
)
bg_configs = [
    ("dT_median_49m",    "49 m Ring (primary)",  "#E74C3C"),
    ("dT_median_98m",    "98 m Ring",             "#2980B9"),
    ("dT_median_global", "Global BG",             "#27AE60"),
]
for ax_idx, (dt_col, bg_label, color) in enumerate(bg_configs):
    ax = axes[ax_idx]
    obs = (
        df_good.groupby("time_label", observed=True)[dt_col]
        .agg(median="median",
             p25=lambda x: x.quantile(0.25),
             p75=lambda x: x.quantile(0.75))
        .reindex(TIME_ORDER)
    )
    x_ticks    = list(range(len(TIME_ORDER)))
    valid_mask = obs["median"].notna().values
    valid_x    = [x for x, v in zip(x_ticks, valid_mask) if v]
    valid_med  = obs["median"].dropna().values
    valid_p25  = obs["p25"][valid_mask].values
    valid_p75  = obs["p75"][valid_mask].values

    ax.fill_between(valid_x, valid_p25, valid_p75, alpha=0.2, color=color, label="IQR")
    ax.plot(valid_x, valid_med, "o-", color=color, linewidth=2, markersize=7,
            label="Observed median", zorder=3)

    if ax_idx == 0:
        ax.annotate("20:00\n(rain mission\nexcluded)",
                    xy=(TIME_ORDER.index("20:00"), 0.15), fontsize=7, ha="center",
                    color="grey", style="italic",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="lightgrey", alpha=0.8))
    if ax_idx == 0 and res_full is not None and emm:
        ax.plot(x_ticks, [emm.get(t, np.nan) for t in TIME_ORDER], "s--",
                color="#2C3E50", linewidth=1.5, markersize=6, alpha=0.8,
                label=f"Model EMM {emm_note}", zorder=4)
    if ax_idx == 0:
        ax.axhline(youden_thr, color="#E74C3C", linestyle=":", linewidth=1.2, alpha=0.8,
                   label=f"Youden thr. {youden_thr:.3f}C")
    if ax_idx > 0:
        ax.text(0.98, 0.03, "Observed medians only\n(model EMM on 49m ring)",
                transform=ax.transAxes, fontsize=7, ha="right", va="bottom",
                color="grey", style="italic")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xticks(x_ticks); ax.set_xticklabels(TIME_ORDER, rotation=45, ha="right")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("dT_median (C)" if ax_idx == 0 else "")
    ax.set_title(bg_label); ax.legend(fontsize=8)
save_fig_app(fig, "S2_01_temporal_contrast_model.png")   # [APPENDIX FIG 1]

# S2_02: ROC curve [MAIN FIG 2]
fig, ax = plt.subplots(1, 1, figsize=(7, 7))
ax.plot(fpr, tpr, color="#E74C3C", linewidth=2.5,
        label=f"ROC curve (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random classifier")
ax.scatter([youden_fpr], [youden_tpr], color="#2C3E50", s=120, zorder=5,
           label=(f"Youden's Index\nthreshold = {youden_thr:.3f}C\n"
                  f"Sens={youden_tpr:.3f}, Spec={youden_tnr:.3f}"))
ax.annotate(
    f"  dT = {youden_thr:.3f}C\n  J = {youden_j[best_idx]:.3f}",
    xy=(youden_fpr, youden_tpr), xytext=(youden_fpr + 0.08, youden_tpr - 0.12),
    arrowprops=dict(arrowstyle="->", color="#2C3E50"), fontsize=9, color="#2C3E50",
)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
ax.set_xlabel("1 - Specificity (False Positive Rate)")
ax.set_ylabel("Sensitivity (True Positive Rate)")
ax.set_title(
    "ROC Curve -- Occupied vs. Empty Boma Detection\n"
    f"(dT_median_49m; good-quality missions; n={len(roc_df)})", fontsize=11,
)
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.3)
save_fig_main(fig, "S2_02_roc_curve.png")   # [MAIN FIG 2]

# S2_03 removed - duplicates main fig Panel B

# S2_04: residual diagnostics [APPENDIX FIG 2]
# constrained_layout=False - avoids tight_layout conflict [v4-FIX]
if res_full is not None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=False)
    fig.suptitle(
        f"Model Diagnostics -- M2_Full {'(OLS fallback)' if is_ols_primary else '(MixedLM)'}",
        fontsize=11,
    )
    fitted = res_full.fittedvalues; resids = res_full.resid

    ax = axes[0, 0]
    ax.scatter(fitted, resids, alpha=0.5, color="#2980B9", s=30)
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Fitted values"); ax.set_ylabel("Residuals"); ax.set_title("Residuals vs Fitted")

    ax = axes[0, 1]
    stats.probplot(resids, dist="norm", plot=ax)
    ax.set_title("Normal Q-Q")
    ax.get_lines()[0].set(color="#2980B9", alpha=0.6, markersize=4)
    ax.get_lines()[1].set(color="red", linewidth=1.5)

    ax = axes[1, 0]
    ax.scatter(fitted, np.sqrt(np.abs(resids)), alpha=0.5, color="#27AE60", s=30)
    ax.set_xlabel("Fitted values"); ax.set_ylabel("sqrt|Residuals|"); ax.set_title("Scale-Location")

    ax = axes[1, 1]
    boma_obs = (
        df_good.groupby("boma_id")["dT_median_49m"]
        .agg(mean="mean", sem=lambda x: x.std(ddof=1) / np.sqrt(len(x)))
        .reset_index().sort_values("boma_id")
    )
    boma_size_map = df_good.groupby("boma_id")["Boma_Size_Category"].first().to_dict()
    bids  = boma_obs["boma_id"].tolist()
    means = boma_obs["mean"].tolist(); sems = boma_obs["sem"].tolist()
    x_pos = np.arange(len(bids))
    bar_colors = [BOMA_COLORS.get(str(boma_size_map.get(b, "")), "#95A5A6") for b in bids]
    ax.bar(x_pos, means, width=0.6, color=bar_colors, alpha=0.85, edgecolor="white")
    ax.errorbar(x_pos, means, yerr=sems, fmt="none", color="#2C3E50", capsize=4, linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.axhline(youden_thr, color="#E74C3C", linewidth=1.2, linestyle=":", alpha=0.8,
               label=f"Youden thr. {youden_thr:.3f}C")
    for xi, val in zip(x_pos, means):
        ax.text(xi, val + (0.05 if val >= 0 else -0.15),
                f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x_pos); ax.set_xticklabels([str(b) for b in bids])
    ax.set_xlabel("Boma ID"); ax.set_ylabel("Mean dT_median_49m (C) +- SEM")
    ax.set_title("Observed Thermal Contrast by Boma (mean +- SEM)")
    ax.legend(handles=[
        plt.Rectangle((0,0),1,1, fc=BOMA_COLORS[s], alpha=0.85, label=f"{s} boma")
        for s in SIZE_ORDER] + [
        plt.Line2D([0],[0], color="#E74C3C", linestyle=":", linewidth=1.2,
                   label=f"Youden thr. {youden_thr:.3f}C")
    ], fontsize=8, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_APP_DIR / "S2_04_residual_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("  [APPENDIX FIG 2] Saved: S2_04_residual_diagnostics.png")

# S2_05 removed - illustrative only at n~15
# S2_06 removed - EMMs stated in text



# PART D -- THESIS MAIN FIGURE  [MAIN FIG 1]
# S2_thesis_main.png: Panel A = temporal profile, Panel B = detection probability

log.info("\n--- Part D: Thesis Main Figure [MAIN FIG 1] ---")

fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
fig.suptitle(
    "RQ1 -- Nocturnal Thermal Contrast and Boma Detection Probability\n"
    f"(dT_median_49m; good-quality missions, n=90; "
    f"Youden threshold = {youden_thr:.3f}C, AUC = {roc_auc:.3f})",
    fontsize=11, fontweight="bold",
)

COL_OBS = "#E74C3C"; COL_EMM = "#2C3E50"; COL_THR = "#C0392B"
COL_OPT = "#F39C12"; COL_DET = "#27AE60"; COL_FA  = "#E74C3C"

# Panel A: temporal profile
ax = axes[0]
obs_49 = (
    df_good.groupby("time_label", observed=True)["dT_median_49m"]
    .agg(median="median",
         p25=lambda x: x.quantile(0.25),
         p75=lambda x: x.quantile(0.75))
    .reindex(TIME_ORDER)
)
x_ticks = list(range(len(TIME_ORDER)))

for oi in [TIME_ORDER.index(t) for t in ["00:00", "02:00", "04:00", "06:00"]]:
    ax.axvspan(oi - 0.45, oi + 0.45, color=COL_OPT, alpha=0.10, zorder=0)

valid_mask_A = obs_49["median"].notna().values
valid_x_A    = [x for x, v in zip(x_ticks, valid_mask_A) if v]
ax.fill_between(valid_x_A,
                obs_49["p25"][valid_mask_A].values,
                obs_49["p75"][valid_mask_A].values,
                alpha=0.18, color=COL_OBS, label="IQR (25th-75th pct.)")
ax.plot(valid_x_A, obs_49["median"][valid_mask_A].values, "o-",
        color=COL_OBS, linewidth=2.2, markersize=7, zorder=4, label="Observed median")

if res_full is not None and emm:
    emm_vals_plot = [emm.get(t, np.nan) for t in TIME_ORDER]
    valid_emm_x   = [i for i, v in enumerate(emm_vals_plot) if np.isfinite(v)]
    valid_emm_y   = [v for v in emm_vals_plot if np.isfinite(v)]
    ax.plot(valid_emm_x, valid_emm_y, "s--",
            color=COL_EMM, linewidth=1.8, markersize=5, alpha=0.85, zorder=3,
            label="Model EMM (Small boma ref.)")

ax.axhline(youden_thr, color=COL_THR, linestyle=":", linewidth=1.8, alpha=0.9, zorder=2,
           label=f"Youden threshold ({youden_thr:.3f}C)")
ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.45, zorder=1)

t22_x = TIME_ORDER.index("22:00")
if pd.notna(obs_49["median"].get("22:00", np.nan)):
    t22_y = float(obs_49["median"]["22:00"])
    ax.annotate("22:00 dip",
                xy=(t22_x, t22_y), xytext=(t22_x + 0.7, t22_y - 0.45),
                fontsize=8, color="#555555", style="italic",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9))

ax.annotate("20:00\n(rain mission\nexcluded)",
            xy=(TIME_ORDER.index("20:00"), 0.12), fontsize=7, ha="center", va="bottom",
            color="grey", style="italic",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="lightgrey", alpha=0.85))

# y=0.97 in axes fraction - keeps label inside the panel [BUG-FIX]
ax.text(
    (TIME_ORDER.index("00:00") + TIME_ORDER.index("06:00")) / 2,
    0.97,
    "<- Optimal window ->",
    ha="center", va="top", fontsize=8, color=COL_OPT, fontweight="bold",
    transform=ax.get_xaxis_transform(),
)

ax.set_xticks(x_ticks); ax.set_xticklabels(TIME_ORDER, rotation=40, ha="right", fontsize=9)
ax.set_xlabel("Acquisition Time (UTC)")
ax.set_ylabel("dT_median_49m (C)\n(boma - 49 m ring background)")
ax.set_title("A) Nocturnal Thermal Contrast Profile\n(observed median +- IQR + model EMM)",
             fontweight="bold", pad=6)
ax.legend(fontsize=8, loc="upper left", framealpha=0.85)

# Panel B: detection probability
ax = axes[1]
times_B = [str(t) for t in df_det_time["time_label"].tolist()]
probs_B = df_det_time["detection_prob_occupied"].tolist()
fa_B    = df_det_time["false_alarm_rate"].tolist()
x_B = np.arange(len(times_B)); w_B = 0.36

bars_det = ax.bar(x_B - w_B / 2,
                  [v if pd.notna(v) else 0 for v in probs_B],
                  width=w_B, color=COL_DET, alpha=0.85,
                  edgecolor="white", linewidth=0.6, label="P_detect (occupied bomas)")
ax.bar(x_B + w_B / 2,
       [v if pd.notna(v) else 0 for v in fa_B],
       width=w_B, color=COL_FA, alpha=0.55,
       edgecolor="white", linewidth=0.6, label="False alarm rate (empty bomas)")

for i, (bar, val, tlab) in enumerate(zip(bars_det, probs_B, times_B)):
    if pd.notna(val) and val > 0:
        is_optimal = (val == 1.0 and [v if pd.notna(v) else 1.0 for v in fa_B][i] == 0.0)
        label_txt  = f"{val:.2f}" + (" *" if is_optimal else "")
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, label_txt,
                ha="center", va="bottom", fontsize=8, color=COL_EMM,
                fontweight="bold" if is_optimal else "normal")
    elif pd.isna(val):
        ax.text(i, 0.04, "no data\n(excl.)", ha="center", va="bottom",
                fontsize=6.5, color="grey", style="italic")

ax.axhline(0.90, color=COL_EMM, linestyle="--", linewidth=1.4,
           alpha=0.75, label="90% detection target")
for tlab in ["00:00", "02:00", "04:00", "06:00"]:
    if tlab in times_B:
        xi = times_B.index(tlab)
        ax.axvspan(xi - 0.45, xi + 0.45, color=COL_OPT, alpha=0.10, zorder=0)

ax.set_xticks(x_B); ax.set_xticklabels(times_B, rotation=40, ha="right", fontsize=9)
ax.set_xlabel("Acquisition Time (UTC)"); ax.set_ylabel("Probability")
ax.set_ylim(0, 1.22)
ax.set_title("B) Detection Probability at Youden Threshold\n(* = P_detect=1.000, FA=0)",
             fontweight="bold", pad=6)
ax.legend(fontsize=8, loc="upper left", framealpha=0.85)

fig.text(
    0.5, -0.02,
    "Note: EMM in Panel A at Small boma reference and mean animal count. "
    "Observed pooled medians are lower because they include Large bomas "
    "with suppressed ring-background contrast. "
    "Amber shading marks the optimal acquisition window (00:00-06:00 UTC).",
    ha="center", fontsize=7.5, color="#555555", style="italic", wrap=True,
)
save_fig_main(fig, "S2_thesis_main.png")   # [MAIN FIG 1]



# SUMMARY

log.info("\n--- Summary ---")
model_method_str = getattr(res_full, "_fit_method", "N/A") if res_full else "FAILED"

summary = [
    "STEP 2 SUMMARY REPORT  (v6 -- condensed main/appendix split)",
    "=" * 70,
    f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}",
    "",
    "DATASET:",
    f"  Primary subset (good-quality)    : {len(df_good):,} rows "
    f"({df_good['flight_stem'].nunique()} missions x 6 bomas)",
    f"  Sensitivity subset (all missions): {len(df_native):,} rows",
    "",
    f"MODEL FIT METHOD: {model_method_str}",
    "",
    "MODEL COMPARISON (ML fitting):",
]
if not df_comparison.empty:
    for _, row in df_comparison.iterrows():
        summary.append(
            f"  {row['model']:<20} [{row['fit_method']:<14}] "
            f"AIC={row['AIC']:>9.3f}  dAIC={row['dAIC']:>7.3f}"
        )
else:
    summary.append("  (no comparison models converged)")

summary += [
    "",
    "DETECTION THRESHOLD (Youden's Index):",
    f"  ROC AUC          : {roc_auc:.4f}",
    f"  Youden threshold : {youden_thr:.4f}C",
    f"  Sensitivity      : {youden_tpr:.4f}",
    f"  Specificity      : {youden_tnr:.4f}",
    f"  PPV / NPV        : {ppv:.4f} / {npv:.4f}" if (np.isfinite(ppv) and np.isfinite(npv)) else "  PPV / NPV : N/A",
    f"  Confusion        : TP={tp}, FP={fp}, TN={tn}, FN={fn}",
    "",
    "DETECTION PROBABILITIES BY TIME:",
]
for _, row in df_det_time.iterrows():
    p_det = row["detection_prob_occupied"]; fa = row["false_alarm_rate"]
    summary.append(
        f"  {row['time_label']} : P_detect="
        f"{'N/A' if pd.isna(p_det) else f'{p_det:.3f}'}  "
        f"FA={'N/A' if pd.isna(fa) else f'{fa:.3f}'}  "
        f"n_occ={int(row['n_occupied'])}"
    )

summary += [
    "",
    "SCOPE NOTE [S2-D8]: Temporal modelling at native 0.10m only.",
    "",
    "OUTPUTS -- MAIN TEXT (thesis body):",
    f"  figures/main/  ({FIG_MAIN_DIR})",
    "    S2_thesis_main.png             <- MAIN FIG 1 (temporal profile + P_detect)",
    "    S2_02_roc_curve.png            <- MAIN FIG 2 (ROC with Youden point)",
    f"  tables/main/   ({TAB_MAIN_DIR})",
    "    T1_model_comparison_condensed.csv  <- MAIN TABLE 1 (M0-M4 AIC/BIC)",
    "",
    "OUTPUTS -- APPENDIX:",
    f"  figures/appendix/  ({FIG_APP_DIR})",
    "    S2_01_temporal_contrast_model.png  [APPENDIX FIG 1] (3-panel BG comparison)",
    "    S2_04_residual_diagnostics.png     [APPENDIX FIG 2] (model diagnostics)",
    f"  tables/appendix/  ({TAB_APP_DIR})",
    "    S2_03_posthoc_contrasts.csv    [APPENDIX TABLE 1] (pairwise EMM p-values)",
    "    S2_06_detection_by_time.csv    [APPENDIX TABLE 2] (P_detect verification)",
    "    S2_08_m4_interaction_slopes.csv [APPENDIX TABLE 3] (M4 interaction [S2-I1])",
    f"  reports/  ({REP_DIR})",
    "    S2_01_model_summary.txt",
    "    S2_youden_threshold.json  <- Step 3 input",
    "    S2_summary.txt",
    "    step2_run.log",
    "",
    "REMOVED IN v6 (computed, not saved):",
    "    Figures: S2_03, S2_05, S2_06",
    "    Tables : S2_02, S2_04, S2_05, S2_07, S2_09, S2_10, S2_11, S2_12, S2_13",
    "",
    "NEXT STEPS:",
    "  Proceed to Analysis Step 3: Spatial Resolution Assessment.",
    "  Inputs: ThermalContrastDatabase_Complete_v2.csv + S2_youden_threshold.json",
]

(REP_DIR / "S2_summary.txt").write_text("\n".join(summary), encoding="utf-8")
log.info("\n" + "\n".join(summary))

log.info("\n" + "=" * 70)
log.info("STEP 2 COMPLETE  (v6 -- condensed output)")
log.info(f"  Main figures   : {FIG_MAIN_DIR}  (2 files)")
log.info(f"  Appendix figs  : {FIG_APP_DIR}  (2 files)")
log.info(f"  Main tables    : {TAB_MAIN_DIR}  (1 file)")
log.info(f"  Appendix tables: {TAB_APP_DIR}  (3 files)")
log.info(f"  Reports        : {REP_DIR}  (4 files)")
log.info(f"Finished : {datetime.now():%Y-%m-%d %H:%M:%S}")
log.info("=" * 70)
