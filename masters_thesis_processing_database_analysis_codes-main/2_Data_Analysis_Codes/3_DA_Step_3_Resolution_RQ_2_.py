#!/usr/bin/env python3
"""
Data Analysis - Step 3: Spatial Resolution Assessment
Reads: ThermalContrastDatabase_Complete.csv  (DP Step 4 output)
         Step2/reports/S2_youden_threshold.json (Step 2 - 49m Youden threshold)
Writes: Step3/figures/main/      - 2 main-chapter figures
         Step3/figures/appendix/  - 3 supporting figures
         Step3/tables/main/       - 2 condensed thesis-body tables
         Step3/tables/appendix/   - 3 cited appendix CSVs
         Step3/reports/           - summary TXT + log + JSON

Answers RQ2: minimum spatial resolution for reliable boma detection.

"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime
import warnings
import logging
import json

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import KMeans
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc,
)
from sklearn.preprocessing import StandardScaler



# CONFIGURATION
CSV_PATH = Path(
    r"D:\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP"
    r"\4_Thermal_Contrast_Database\ThermalContrastDatabase_Complete_v2.csv"
)

YOUDEN_JSON = Path(
    r"D:\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP"
    r"\7_Data_Analysis\Step2_1\reports\S2_youden_threshold.json"
)

OUT_DIR = Path(
    r"D:\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP"
    r"\7_Data_Analysis\Step3_1"
)
FIG_DIR      = OUT_DIR / "figures"
FIG_MAIN_DIR = FIG_DIR / "main"       # [v4-MAIN1] Main chapter figures (max 2)
FIG_APP_DIR  = FIG_DIR / "appendix"   # [v4-MAIN1] Appendix figures
TAB_DIR      = OUT_DIR / "tables"
TAB_MAIN_DIR = TAB_DIR / "main"       # [v4-MAIN2] Condensed thesis-body tables
TAB_APP_DIR  = TAB_DIR / "appendix"   # [v4-MAIN2] Full-detail appendix CSVs
REP_DIR      = OUT_DIR / "reports"

for _d in [FIG_MAIN_DIR, FIG_APP_DIR, TAB_MAIN_DIR, TAB_APP_DIR, REP_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(REP_DIR / "step3_v6_run.log", mode="w",
                            encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)



# CONSTANTS
NATIVE_RES    = 0.10
GOOD_FLAG     = "good"
TIME_ORDER    = ["18:00","20:00","22:00","00:00","02:00","04:00","06:00"]
SIZE_ORDER    = ["Small","Medium","Large"]
DENSITY_ORDER = ["Empty","Low","Medium","High"]

RES_RING_VALID = [0.10, 1.0, 2.5]
RES_GLOBAL_FB  = [5.0, 10.0]
RES_SUBPIXEL   = [15.0, 20.0, 25.0, 30.0, 50.0, 60.0, 75.0, 100.0]
ALL_RES        = sorted(RES_RING_VALID + RES_GLOBAL_FB + RES_SUBPIXEL)

# anomaly detection up to 10m; global BG valid there, ring is not [v3-FIX2]
RES_ANOMALY    = RES_RING_VALID + RES_GLOBAL_FB   # [0.10, 1.0, 2.5, 5.0, 10.0]

# pixel adequacy threshold: >=9 pixels (3x3 kernel) [v3-FIX1]
PIXEL_ADEQUACY_THRESHOLD = 9

# three background metrics
METRICS = {
    "49m":    {"col": "dT_median_49m",    "label": "49 m Ring",    "color": "#E74C3C", "ls": "-",  "marker": "o"},
    "98m":    {"col": "dT_median_98m",    "label": "98 m Ring",    "color": "#2980B9", "ls": "--", "marker": "s"},
    "global": {"col": "dT_median_global", "label": "Global BG",    "color": "#27AE60", "ls": ":",  "marker": "^"},
}

BOMA_COLORS    = {"Small": "#2196F3", "Medium": "#FF9800", "Large": "#4CAF50"}
DENSITY_COLORS = {"Empty": "#9E9E9E", "Low": "#64B5F6", "Medium": "#FF9800", "High": "#F44336"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "legend.fontsize": 9,
    # constrained_layout not set globally - handled per figure [v3-FIX4, S3v2-D4]
    "axes.spines.top": False, "axes.spines.right": False,
})

DETECTION_THRESHOLDS = [0.90, 0.80, 0.70]



# HELPERS

def clean_time_label(t) -> str:
    if pd.isna(t): return "Unknown"
    parts = str(t).strip().split(":")
    try: return f"{int(parts[0]) % 24:02d}:00"
    except: return "Unknown"


# save helpers

def save_fig_main(fig, name):
    """Save to figures/main/ (thesis body)."""
    fig.savefig(FIG_MAIN_DIR / name, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [MAIN]     Saved: figures/main/{name}")


def save_fig_app(fig, name):
    """Save to figures/appendix/."""
    fig.savefig(FIG_APP_DIR / name, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [APPENDIX] Saved: figures/appendix/{name}")


def save_fig_cl_app(fig, name):
    """Bar-chart crash workaround -> figures/appendix/ [S3v2-D4]."""
    fig.tight_layout(pad=2.0)
    fig.savefig(FIG_APP_DIR / name, dpi=300)
    plt.close(fig)
    log.info(f"  [APPENDIX] Saved: figures/appendix/{name}")


def save_tab_main(df, name):
    """Save to tables/main/ (thesis body)."""
    df.to_csv(TAB_MAIN_DIR / name, index=False)
    log.info(f"  [MAIN]     Table: tables/main/{name}")


def save_tab_app(df, name):
    """Save to tables/appendix/."""
    df.to_csv(TAB_APP_DIR / name, index=False)
    log.info(f"  [APPENDIX] Table: tables/appendix/{name}")


def youden_threshold(y_true, y_score):
    """Youden-optimal threshold, AUC, sensitivity, and specificity from binary labels."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    roc_auc = auc(fpr, tpr)
    j = tpr - fpr
    best = int(np.argmax(j))
    return {
        "threshold":   float(thresholds[best]),
        "auc":         float(roc_auc),
        "sensitivity": float(tpr[best]),
        "specificity": float(1 - fpr[best]),
        "fpr_arr":     fpr,
        "tpr_arr":     tpr,
    }


def exp_decay(x, a, b):
    return a * np.exp(-b * x)


def power_law(x, a, b):
    return a * np.power(x, -b)


def fit_curve(x, y, func, p0=None, bounds=(0, np.inf)):
    try:
        popt, _ = curve_fit(func, x, y, p0=p0, bounds=bounds, maxfev=5000)
        rmse = np.sqrt(np.mean((y - func(x, *popt))**2))
        return popt, rmse
    except Exception:
        return None, np.inf


def critical_res_from_data(sub_df, threshold):
    above = sub_df[sub_df["P_detect"] >= threshold]
    return above["resolution_m"].max() if len(above) > 0 else np.nan


def critical_res_from_fit(func, popt, threshold, res_grid):
    """Largest resolution at which the fitted curve meets the detection threshold [v3-FIX3]."""
    if popt is None:
        return np.nan
    try:
        y_hat = func(res_grid, *popt)
        above = res_grid[y_hat >= threshold]
        return float(above.max()) if len(above) > 0 else np.nan
    except Exception:
        return np.nan



# STARTUP & LOAD

log.info("=" * 70)
log.info("DATA ANALYSIS - STEP 3 v3: SPATIAL RESOLUTION ASSESSMENT")
log.info("(Three-metric comparative: 49m ring, 98m ring, global BG)")
log.info(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}")
log.info("=" * 70)

# Step 2 Youden threshold for 49m - used as cross-check only; re-derived below
with open(YOUDEN_JSON) as f:
    s2_record = json.load(f)
s2_thr_49m = s2_record["youden_threshold_dT_median_49m"]
log.info(f"\nStep 2 Youden threshold (49m, cross-check): {s2_thr_49m:.4f}°C")

LOAD_COLS = [
    "flight_stem", "mission_number", "night", "date", "time_utc",
    "boma_id", "spatial_resolution_m", "offset_id",
    "T_median_boma", "T_bg_49m_median", "T_bg_98m_median",
    "T_bg_49m_std", "T_bg_98m_std",
    "T_bg_global_median_native",
    "n_boma_pixels", "n_bg_49m_pixels", "n_bg_98m_pixels",
    "insufficient_sample_49m", "insufficient_sample_98m",
    "SNR_local_49m", "SNR_local_98m",
    "animal_count", "boma_area_m2", "animal_density_m2",
    "Boma_Size_Category", "Animal_Density_Category",
    "data_quality_flag",
]

log.info(f"\nLoading: {CSV_PATH.name}")
df_all = pd.read_csv(CSV_PATH, usecols=lambda c: c in LOAD_COLS,
                     low_memory=False)
log.info(f"  Full dataset: {df_all.shape[0]:,} rows x {df_all.shape[1]} columns")

# derive all three dT_median metrics at load time
df_all["time_label"]        = df_all["time_utc"].apply(clean_time_label)
df_all["dT_median_49m"]     = df_all["T_median_boma"] - df_all["T_bg_49m_median"]
df_all["dT_median_98m"]     = df_all["T_median_boma"] - df_all["T_bg_98m_median"]
df_all["dT_median_global"]  = df_all["T_median_boma"] - df_all["T_bg_global_median_native"]
df_all["SNR_median_49m"]    = np.where(
    df_all["T_bg_49m_std"].fillna(0) > 0,
    df_all["dT_median_49m"] / df_all["T_bg_49m_std"], np.nan)
df_all["SNR_median_98m"]    = np.where(
    df_all["T_bg_98m_std"].fillna(0) > 0,
    df_all["dT_median_98m"] / df_all["T_bg_98m_std"], np.nan)
df_all["occupied"]          = (df_all["animal_count"].fillna(0) > 0).astype(int)

for col, order in [("Boma_Size_Category", SIZE_ORDER),
                   ("Animal_Density_Category", DENSITY_ORDER),
                   ("time_label", TIME_ORDER)]:
    df_all[col] = pd.Categorical(df_all[col], categories=order, ordered=True)

df_good_all = df_all[df_all["data_quality_flag"] == GOOD_FLAG].copy()
log.info(f"  Good-quality: {len(df_good_all):,} rows "
         f"({df_good_all['flight_stem'].nunique()} missions)")

# native, good-quality subset for ROC derivation
df_native_good = df_good_all[df_good_all["spatial_resolution_m"] == NATIVE_RES].copy()
log.info(f"  Native good: {len(df_native_good)} rows (n=90 boma-mission pairs)")

# pixel collapse table
pixel_collapse = (
    df_good_all[df_good_all["spatial_resolution_m"].isin(RES_SUBPIXEL)]
    .groupby(["spatial_resolution_m", "Boma_Size_Category"], observed=True)
    .agg(
        median_n_boma        =("n_boma_pixels", "median"),
        pct_zero_boma        =("n_boma_pixels", lambda x: (x == 0).mean() * 100),
        pct_insufficient_49m =("insufficient_sample_49m",
                                lambda x: x.fillna(True).mean() * 100),
    )
    .reset_index().round(2)
)
# S3_01 not saved - adequacy stated in text; S3_06 figure retained
log.info("  [v6-TRIM] S3_01_pixel_collapse.csv not saved - pixel adequacy stated in text")



# PART 0 - ROC ANALYSIS: THREE SEPARATE THRESHOLDS

log.info("\n" + "=" * 60)
log.info("PART 0: ROC Analysis - Three Youden Thresholds")
log.info("=" * 60)

y_true = df_native_good["occupied"].values
thresholds = {}

roc_rows = []
for key, info in METRICS.items():
    col = info["col"]
    y_score = df_native_good[col].values
    valid = np.isfinite(y_score)
    res = youden_threshold(y_true[valid], y_score[valid])
    thresholds[key] = res
    log.info(f"  {info['label']:<12}: AUC={res['auc']:.4f}  "
             f"threshold={res['threshold']:.4f}°C  "
             f"Sens={res['sensitivity']:.4f}  Spec={res['specificity']:.4f}")
    roc_rows.append({
        "metric":      key,
        "label":       info["label"],
        "auc":         round(res["auc"], 4),
        "threshold":   round(res["threshold"], 4),
        "sensitivity": round(res["sensitivity"], 4),
        "specificity": round(res["specificity"], 4),
    })

# cross-check: Step 2 threshold vs Part 0 re-derived value
log.info(f"\n  Cross-check: Step 2 threshold={s2_thr_49m:.4f}°C  "
         f"Part 0 re-derived={thresholds['49m']['threshold']:.4f}°C")

df_roc_summary = pd.DataFrame(roc_rows)
# S3_00 CSV not saved - values already in S3_main_02

# MAIN TABLE 2: condensed ROC thresholds (3 rows)
_thr_main = pd.DataFrame([
    {
        "metric":         METRICS[k]["label"],
        "auc":            round(thresholds[k]["auc"],         4),
        "threshold_dT_C": round(thresholds[k]["threshold"],   4),
        "sensitivity":    round(thresholds[k]["sensitivity"], 4),
        "specificity":    round(thresholds[k]["specificity"], 4),
        "valid_resolutions": "<=2.5m only [D7]" if k in ("49m", "98m") else "All resolutions",
        "note": (
            "Primary metric; Step 2 cross-check = "
            f"{s2_thr_49m:.4f}°C"
        ) if k == "49m" else (
            "[S3-I1] Use per-size threshold for global BG"
            if k == "global" else ""
        ),
    }
    for k in METRICS
])
save_tab_main(_thr_main, "S3_main_02_roc_thresholds.csv")

# save all three thresholds to JSON - read by downstream scripts
thr_record = {
    k: {
        "threshold": round(thresholds[k]["threshold"], 6),
        "auc":       round(thresholds[k]["auc"], 6),
        "label":     METRICS[k]["label"],
    }
    for k in METRICS
}
thr_record["step2_49m_threshold_crosscheck"] = s2_thr_49m
(REP_DIR / "S3_three_thresholds.json").write_text(
    json.dumps(thr_record, indent=2), encoding="utf-8")
log.info("  Three thresholds -> reports/S3_three_thresholds.json")

# S3_00: three ROC curves [APPENDIX FIG]
fig, ax = plt.subplots(figsize=(7, 6))
for key, info in METRICS.items():
    res = thresholds[key]
    ax.plot(res["fpr_arr"], res["tpr_arr"],
            color=info["color"], linestyle=info["ls"], linewidth=2,
            label=f"{info['label']}  AUC={res['auc']:.3f}  thr={res['threshold']:.3f}°C")
ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5)
ax.set_xlabel("False Positive Rate (1 − Specificity)")
ax.set_ylabel("True Positive Rate (Sensitivity)")
ax.set_title("Part 0 - ROC Curves: Three Background Metrics\n"
             "(Native 0.10m, good-quality missions, n=90)")
ax.legend(fontsize=9)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.08)
save_fig_app(fig, "S3_00_roc_three_metrics.png")



# PART 0b - PER-SIZE YOUDEN THRESHOLDS FOR GLOBAL BG 
# The pooled global BG Youden threshold is biased upward by Large/High bomas
# (Boma 1 at 125-150 animals, contrast 4-6 deg C), pulling the optimal threshold
# to ~1.3 deg C - too strict for Small/Medium bomas (contrast 0.5-2.0 deg C).
# Fix: derive per-size thresholds (Small+Medium pooled, Large separate) and
# report them alongside the pooled threshold, not replacing it.

log.info("\n" + "=" * 60)
log.info("PART 0b: Per-Size Youden Thresholds - Global BG  [S3-I1]")
log.info("=" * 60)

# size-group masks
mask_sm  = df_native_good["Boma_Size_Category"].isin(["Small", "Medium"])
mask_lrg = df_native_good["Boma_Size_Category"] == "Large"

global_col = METRICS["global"]["col"]

# Small+Medium pooled
sub_sm = df_native_good[mask_sm].dropna(subset=[global_col])
res_sm  = youden_threshold(sub_sm["occupied"].values,
                           sub_sm[global_col].values)

# Large (requires both occupied and empty records)
sub_lrg = df_native_good[mask_lrg].dropna(subset=[global_col])
n_occ_lrg = int((sub_lrg["occupied"] == 1).sum())
n_emp_lrg = int((sub_lrg["occupied"] == 0).sum())

if n_occ_lrg > 0 and n_emp_lrg > 0:
    res_lrg = youden_threshold(sub_lrg["occupied"].values,
                               sub_lrg[global_col].values)
    lrg_roc_ok = True
else:
    log.warning(f"  Large boma ROC skipped: n_occ={n_occ_lrg}, n_emp={n_emp_lrg}")
    res_lrg = None
    lrg_roc_ok = False

thr_sm_global  = res_sm["threshold"]
thr_lrg_global = res_lrg["threshold"] if lrg_roc_ok else thresholds["global"]["threshold"]

log.info(f"  Pooled global threshold (reference)  : "
         f"{thresholds['global']['threshold']:.4f}°C  "
         f"AUC={thresholds['global']['auc']:.4f}")
log.info(f"  Small+Medium global threshold [S3-I1]: "
         f"{thr_sm_global:.4f}°C  "
         f"AUC={res_sm['auc']:.4f}  "
         f"Sens={res_sm['sensitivity']:.4f}  Spec={res_sm['specificity']:.4f}  "
         f"(n_sm={len(sub_sm)})")
if lrg_roc_ok:
    log.info(f"  Large global threshold [S3-I1]       : "
             f"{thr_lrg_global:.4f}°C  "
             f"AUC={res_lrg['auc']:.4f}  "
             f"Sens={res_lrg['sensitivity']:.4f}  Spec={res_lrg['specificity']:.4f}  "
             f"(n_lrg={len(sub_lrg)})")

# per-size threshold dict - used in detection block below
thresholds_global_persize = {
    "Small":  thr_sm_global,
    "Medium": thr_sm_global,   # same threshold as Small+Medium pooled
    "Large":  thr_lrg_global,
}

# per-size ROC summary
persize_roc_rows = [
    {
        "group":         "Small+Medium",
        "n_total":       len(sub_sm),
        "n_occupied":    int((sub_sm["occupied"] == 1).sum()),
        "n_empty":       int((sub_sm["occupied"] == 0).sum()),
        "auc":           round(res_sm["auc"],         4),
        "threshold_dT":  round(thr_sm_global,         4),
        "sensitivity":   round(res_sm["sensitivity"], 4),
        "specificity":   round(res_sm["specificity"], 4),
        "note":          "per-size threshold [S3-I1]",
    },
]
if lrg_roc_ok:
    persize_roc_rows.append({
        "group":         "Large",
        "n_total":       len(sub_lrg),
        "n_occupied":    n_occ_lrg,
        "n_empty":       n_emp_lrg,
        "auc":           round(res_lrg["auc"],         4),
        "threshold_dT":  round(thr_lrg_global,         4),
        "sensitivity":   round(res_lrg["sensitivity"], 4),
        "specificity":   round(res_lrg["specificity"], 4),
        "note":          "per-size threshold [S3-I1]",
    })
# append pooled reference row
persize_roc_rows.append({
    "group":         "Pooled (all sizes - reference)",
    "n_total":       len(df_native_good),
    "n_occupied":    int(df_native_good["occupied"].sum()),
    "n_empty":       int((df_native_good["occupied"] == 0).sum()),
    "auc":           round(thresholds["global"]["auc"],         4),
    "threshold_dT":  round(thresholds["global"]["threshold"],   4),
    "sensitivity":   round(thresholds["global"]["sensitivity"], 4),
    "specificity":   round(thresholds["global"]["specificity"], 4),
    "note":          "pooled threshold (biased by Large/High bomas)",
})

df_persize_roc = pd.DataFrame(persize_roc_rows)
# S3_00b CSV not saved - numbers cited in text; figure retained
log.info("  [v6-TRIM] S3_00b_persize_global_roc.csv not saved - figure S3_00b is retained")

# extend JSON with per-size global entries
thr_record["global_persize"] = {
    "Small_Medium": round(thr_sm_global,  6),
    "Large":        round(thr_lrg_global, 6),
    "note":         "[S3-I1] per-size thresholds; pooled threshold is primary",
}
(REP_DIR / "S3_three_thresholds.json").write_text(
    json.dumps(thr_record, indent=2), encoding="utf-8")
log.info("  Updated reports/S3_three_thresholds.json with per-size global entries")

# S3_00b: per-size global ROC [APPENDIX FIG]
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(
    "Part 0b - Per-Size Youden Thresholds for Global BG  [S3-I1]\n"
    "(Corrects pooled-threshold bias; small/medium and large bomas analysed separately)",
    fontsize=11,
)
fig.subplots_adjust(top=0.86)   # [v5-FIX2] push axes down to clear two-line suptitle

# left: ROC curves, pooled vs per-size
ax = axes[0]
ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.4, label="Chance")

# pooled global (reference)
res_pooled = thresholds["global"]
ax.plot(res_pooled["fpr_arr"], res_pooled["tpr_arr"],
        color=METRICS["global"]["color"], linestyle=":", linewidth=1.5, alpha=0.6,
        label=f"Pooled  AUC={res_pooled['auc']:.3f}  thr={res_pooled['threshold']:.3f}°C")

# Small+Medium
ax.plot(res_sm["fpr_arr"], res_sm["tpr_arr"],
        color="#2196F3", linestyle="-", linewidth=2.2,
        label=f"Small+Medium  AUC={res_sm['auc']:.3f}  thr={thr_sm_global:.3f}°C")

# Large
if lrg_roc_ok:
    ax.plot(res_lrg["fpr_arr"], res_lrg["tpr_arr"],
            color="#4CAF50", linestyle="--", linewidth=2.2,
            label=f"Large  AUC={res_lrg['auc']:.3f}  thr={thr_lrg_global:.3f}°C")

ax.set_xlabel("False Positive Rate (1 − Specificity)")
ax.set_ylabel("True Positive Rate (Sensitivity)")
ax.set_title("A) Global BG ROC - Pooled vs Per-Size\n(Native 0.10m, good-quality missions)")
ax.legend(fontsize=9, loc="lower right")
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.08)

# right: threshold comparison bar chart
ax = axes[1]
groups      = ["Pooled\n(all sizes)", "Small+Medium", "Large"]
thr_vals    = [
    thresholds["global"]["threshold"],
    thr_sm_global,
    thr_lrg_global if lrg_roc_ok else np.nan,
]
bar_colors  = [METRICS["global"]["color"], "#2196F3", "#4CAF50"]
x_pos = np.arange(len(groups))
bars = ax.bar(x_pos, thr_vals, color=bar_colors, alpha=0.85,
              edgecolor="white", linewidth=0.8, width=0.5)
for bar, val in zip(bars, thr_vals):
    if np.isfinite(val):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + 0.02, f"{val:.3f}°C",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_xticks(x_pos)
ax.set_xticklabels(groups)
ax.set_ylabel("Youden Threshold (°C)")
ax.set_title(
    "B) Global BG Youden Threshold by Size Group\n"
    "(Pooled threshold is biased upward by Large/High bomas)"
)
# annotation: bias explanation
ax.text(0.5, 0.05,
        "Pooled threshold too strict for Small/Medium;\n"
        "per-size thresholds give fairer performance estimate.",
        transform=ax.transAxes, fontsize=8, ha="center", va="bottom",
        style="italic", color="grey")

save_fig_app(fig, "S3_00b_persize_global_roc.png")

log.info("\n" + "=" * 60)
log.info("PART A: Detection Probability - Three Metrics")
log.info("=" * 60)

# detection flags per metric per resolution [S3v2-D2]

mask_ring   = df_good_all["spatial_resolution_m"].isin(RES_RING_VALID)
mask_global = df_good_all["spatial_resolution_m"].isin(RES_GLOBAL_FB)

for key in METRICS:
    col   = METRICS[key]["col"]
    thr   = thresholds[key]["threshold"]
    det_col = f"detected_{key}"
    df_good_all[det_col] = np.nan

    if key in ("49m", "98m"):
        # ring metrics: valid at <=2.5m only
        df_good_all.loc[mask_ring, det_col] = (
            df_good_all.loc[mask_ring, col] >= thr).astype(float)
    else:
        # global: valid at <=2.5m and 5-10m
        df_good_all.loc[mask_ring,   det_col] = (
            df_good_all.loc[mask_ring,   col] >= thr).astype(float)
        df_good_all.loc[mask_global, det_col] = (
            df_good_all.loc[mask_global, col] >= thr).astype(float)

# per-size detection flag for global BG using size-appropriate thresholds [S3-I1]
df_good_all["detected_global_persize"] = np.nan
for size, size_thr in thresholds_global_persize.items():
    size_mask_ring   = mask_ring   & (df_good_all["Boma_Size_Category"] == size)
    size_mask_global = mask_global & (df_good_all["Boma_Size_Category"] == size)
    df_good_all.loc[size_mask_ring,   "detected_global_persize"] = (
        df_good_all.loc[size_mask_ring,   global_col] >= size_thr).astype(float)
    df_good_all.loc[size_mask_global, "detected_global_persize"] = (
        df_good_all.loc[size_mask_global, global_col] >= size_thr).astype(float)

# aggregate to P_detect per metric x resolution x boma_size x density
partA_rows = []
res_range = {
    "49m":    RES_RING_VALID,
    "98m":    RES_RING_VALID,
    "global": RES_RING_VALID + RES_GLOBAL_FB,
}

for key, info in METRICS.items():
    det_col = f"detected_{key}"
    thr     = thresholds[key]["threshold"]
    for res in res_range[key]:
        sub_res = df_good_all[df_good_all["spatial_resolution_m"] == res].copy()
        for size in SIZE_ORDER:
            for dens in DENSITY_ORDER:
                sub = sub_res[
                    (sub_res["Boma_Size_Category"] == size) &
                    (sub_res["Animal_Density_Category"] == dens)
                ]
                if len(sub) == 0: continue
                occ = sub[sub["occupied"] == 1]
                emp = sub[sub["occupied"] == 0]
                p_detect = occ[det_col].mean() if len(occ) > 0 else np.nan
                fa_rate  = emp[det_col].mean() if len(emp) > 0 else np.nan
                partA_rows.append({
                    "metric":                  key,
                    "metric_label":            info["label"],
                    "threshold_used":          round(thr, 4),
                    "resolution_m":            res,
                    "Boma_Size_Category":      size,
                    "Animal_Density_Category": dens,
                    "n_occupied_rows":         len(occ),
                    "n_empty_rows":            len(emp),
                    "P_detect":                round(p_detect, 4) if pd.notna(p_detect) else np.nan,
                    "false_alarm_rate":        round(fa_rate,  4) if pd.notna(fa_rate)  else np.nan,
                })

df_partA = pd.DataFrame(partA_rows)
# S3_02 not saved - superseded by S3_03 (kept)
log.info(f"  [v6-TRIM] S3_02_detection_three_metrics.csv not saved ({len(df_partA)} rows computed)")

# pooled P_detect across all densities
partA_pooled_rows = []
for key in METRICS:
    det_col = f"detected_{key}"
    for res in res_range[key]:
        sub_res = df_good_all[
            (df_good_all["spatial_resolution_m"] == res) &
            (df_good_all["occupied"] == 1)
        ]
        for size in SIZE_ORDER:
            sub = sub_res[sub_res["Boma_Size_Category"] == size]
            if len(sub) == 0: continue
            partA_pooled_rows.append({
                "metric":             key,
                "resolution_m":       res,
                "Boma_Size_Category": size,
                "n_occupied_rows":    len(sub),
                "P_detect":           round(sub[det_col].mean(), 4),
            })

df_partA_pooled = pd.DataFrame(partA_pooled_rows)
save_tab_app(df_partA_pooled, "S3_03_detection_pooled_three_metrics.csv")
log.info("  [APPENDIX] Pooled detection table -> tables/appendix/S3_03_detection_pooled_three_metrics.csv")

# MAIN TABLE 1: condensed detection table - 49m ring at <=2.5m, global at 5-10m
_cond_49 = df_partA_pooled[df_partA_pooled["metric"] == "49m"].pivot_table(
    index="resolution_m",
    columns="Boma_Size_Category",
    values="P_detect",
).reindex(index=RES_RING_VALID, columns=SIZE_ORDER).round(4).reset_index()
_cond_49.insert(0, "background_metric", "49m Ring BG")
_cond_49.insert(2, "ring_BG_valid", True)

_cond_glob = df_partA_pooled[
    (df_partA_pooled["metric"] == "global") &
    (df_partA_pooled["resolution_m"].isin(RES_GLOBAL_FB))
].pivot_table(
    index="resolution_m",
    columns="Boma_Size_Category",
    values="P_detect",
).reindex(index=RES_GLOBAL_FB, columns=SIZE_ORDER).round(4).reset_index()
_cond_glob.insert(0, "background_metric", "Global BG")
_cond_glob.insert(2, "ring_BG_valid", False)

_condensed = pd.concat([_cond_49, _cond_glob], ignore_index=True)
_condensed.rename(columns={"resolution_m": "resolution_m"}, inplace=True)
_condensed["note"] = _condensed["ring_BG_valid"].map(
    {True: "Ring BG valid <=2.5m [D7]",
     False: "Global BG fallback, pooled threshold (biased - see [S3-I1] rows below)"})
save_tab_main(_condensed, "S3_main_01_condensed_detection.csv")   # initial save; overwritten below [v5-FIX3]

# log the comparison table
log.info("\n  P_detect comparison (pooled occupied, <=2.5m resolutions):")
for size in SIZE_ORDER:
    log.info(f"\n  {size} boma:")
    log.info(f"  {'Metric':<14} {'0.10m':>8} {'1.0m':>8} {'2.5m':>8}")
    log.info("  " + "-" * 38)
    for key, info in METRICS.items():
        row_vals = []
        for res in RES_RING_VALID:
            sub = df_partA_pooled[
                (df_partA_pooled["metric"] == key) &
                (df_partA_pooled["resolution_m"] == res) &
                (df_partA_pooled["Boma_Size_Category"] == size)
            ]
            row_vals.append(f"{sub['P_detect'].values[0]:.4f}" if len(sub) else "  N/A")
        log.info(f"  {info['label']:<14} {row_vals[0]:>8} {row_vals[1]:>8} {row_vals[2]:>8}")


# S3_01 removed - covered by S3_main_01
log.info("  [v6-TRIM] S3_01_detection_heatmap_three_metrics.png not produced (covered by S3_main_01)")


# S3_02 removed - same data as S3_main_01
log.info("  [v6-TRIM] S3_02_detection_bars_three_metrics.png not produced (covered by S3_main_01)")
log.info("  Part A complete.")

# per-size global BG detection [S3-I1]
log.info("  [S3-I1] Computing per-size global BG detection probabilities ...")

persize_det_rows = []
for res in res_range["global"]:
    sub_res = df_good_all[
        (df_good_all["spatial_resolution_m"] == res) &
        (df_good_all["occupied"] == 1)
    ]
    for size in SIZE_ORDER:
        sub = sub_res[sub_res["Boma_Size_Category"] == size]
        if len(sub) == 0:
            continue
        # pooled threshold
        p_pooled   = sub["detected_global"].mean()
        # per-size threshold
        p_persize  = sub["detected_global_persize"].mean()
        persize_det_rows.append({
            "resolution_m":       res,
            "Boma_Size_Category": size,
            "n_occupied_rows":    len(sub),
            "thr_pooled":         round(thresholds["global"]["threshold"], 4),
            "thr_persize":        round(thresholds_global_persize[size],    4),
            "P_detect_pooled":    round(float(p_pooled),  4),
            "P_detect_persize":   round(float(p_persize), 4),
            "delta_P":            round(float(p_persize) - float(p_pooled), 4),
        })

df_persize_det = pd.DataFrame(persize_det_rows)
save_tab_app(df_persize_det, "S3_03b_detection_persize_global.csv")
log.info("  [APPENDIX] Per-size global detection -> tables/appendix/S3_03b_detection_persize_global.csv")

# extend S3_main_01 with per-size global BG rows
_cond_persize_rows = []
for _res in RES_GLOBAL_FB:
    _row = {
        "background_metric": "Global BG (per-size thr) [S3-I1]",
        "resolution_m":      _res,
        "ring_BG_valid":     False,
    }
    for _sz in SIZE_ORDER:
        _ps = df_persize_det[
            (df_persize_det["resolution_m"]       == _res) &
            (df_persize_det["Boma_Size_Category"] == _sz)
        ]
        _row[_sz] = round(float(_ps["P_detect_persize"].values[0]), 4) if len(_ps) else np.nan
    _row["note"] = (
        f"Per-size threshold: thr=0.246°C (Small/Medium), 1.295°C (Large) [S3-I1]"
    )
    _cond_persize_rows.append(_row)

_cond_persize_df = pd.DataFrame(_cond_persize_rows)
_condensed_full = pd.concat([_condensed, _cond_persize_df], ignore_index=True)
save_tab_main(_condensed_full, "S3_main_01_condensed_detection.csv")   # overwrites initial save
log.info("  [v5-FIX3] [MAIN] Condensed table extended with per-size global BG -> overwritten")

# log per-size comparison at native resolution
log.info("\n  [S3-I1] Global BG P_detect: pooled threshold vs per-size threshold")
log.info(f"  {'Size':<8} {'Res':>6} {'Thr_pool':>10} {'Thr_size':>10} "
         f"{'P_pool':>8} {'P_size':>8} {'deltaP':>8}")
log.info("  " + "-" * 58)
for _, row in df_persize_det[
        df_persize_det["resolution_m"].isin(RES_RING_VALID)
].sort_values(["Boma_Size_Category", "resolution_m"]).iterrows():
    log.info(
        f"  {row['Boma_Size_Category']:<8} {row['resolution_m']:>5}m "
        f"  {row['thr_pooled']:>8.4f}°C  {row['thr_persize']:>8.4f}°C "
        f"  {row['P_detect_pooled']:>6.4f}  {row['P_detect_persize']:>6.4f} "
        f"  {row['delta_P']:>+6.4f}"
    )

# S3_02b removed - numbers cited from S3_03b; df_persize_det retained
log.info("  [v6-TRIM] S3_02b_persize_global_detection.png not produced (numbers in S3_03b + text)")



# PART B - UNSUPERVISED ANOMALY DETECTION (expanded features)

log.info("\n" + "=" * 60)
log.info("PART B: Unsupervised Anomaly Detection (expanded - up to 10m)")
log.info("=" * 60)
log.info("  [v3-FIX2] Extended from <=2.5m to <=10m using global BG features")
log.info("  Rationale: dT_median_global valid at all resolutions;")
log.info("  at >=15m bomas are sub-pixel (n_boma_pixels->0) - no valid signal.")

# aggregate to one row per (mission x boma x resolution) [S3v2-D3]
AGG_FEATURES = {
    "dT_median_49m":    "median",
    "dT_median_98m":    "median",
    "dT_median_global": "median",
    "SNR_median_49m":   "median",
    "SNR_median_98m":   "median",
    "n_boma_pixels":    "median",
    "occupied":              "first",
    "animal_count":          "first",
    "Boma_Size_Category":    "first",
    "Animal_Density_Category":"first",
}

# aggregate across RES_ANOMALY (up to 10m) [v3-FIX2]
df_agg = (
    df_good_all[df_good_all["spatial_resolution_m"].isin(RES_ANOMALY)]
    .groupby(["flight_stem", "boma_id", "spatial_resolution_m"], observed=True)
    .agg({k: v for k, v in AGG_FEATURES.items() if k in df_good_all.columns})
    .reset_index()
)

# features: ring+global at <=2.5m, global-only at 5-10m [v3-FIX2]
FEATURE_SETS_BY_RES = {
    0.10: {
        "3-feature (v1)": ["dT_median_49m", "SNR_median_49m", "n_boma_pixels"],
        "5-feature (v2)": ["dT_median_49m", "dT_median_98m", "dT_median_global",
                           "SNR_median_49m", "n_boma_pixels"],
    },
    1.0: {
        "3-feature (v1)": ["dT_median_49m", "SNR_median_49m", "n_boma_pixels"],
        "5-feature (v2)": ["dT_median_49m", "dT_median_98m", "dT_median_global",
                           "SNR_median_49m", "n_boma_pixels"],
    },
    2.5: {
        "3-feature (v1)": ["dT_median_49m", "SNR_median_49m", "n_boma_pixels"],
        "5-feature (v2)": ["dT_median_49m", "dT_median_98m", "dT_median_global",
                           "SNR_median_49m", "n_boma_pixels"],
    },
    # beyond ring validity cap: global BG only
    5.0:  {
        "global-only (v3)": ["dT_median_global", "n_boma_pixels"],
    },
    10.0: {
        "global-only (v3)": ["dT_median_global", "n_boma_pixels"],
    },
}

partB_rows = []

for res in RES_ANOMALY:
    sub = df_agg[df_agg["spatial_resolution_m"] == res].copy()
    if len(sub) < 6:
        log.warning(f"  Skipping res={res}m - too few samples ({len(sub)})")
        continue

    y_true = sub["occupied"].values.astype(int)
    feat_sets = FEATURE_SETS_BY_RES.get(res, {})

    for feat_label, feat_cols in feat_sets.items():
        valid_cols = [c for c in feat_cols if c in sub.columns]
        sub_feat = sub[valid_cols].copy()
        mask_valid = sub_feat.notna().all(axis=1)
        X_raw  = sub_feat[mask_valid].values
        y_sub  = y_true[mask_valid]

        scaler = StandardScaler()
        X = scaler.fit_transform(X_raw)

        preds = {}

        # Isolation Forest
        iso = IsolationForest(n_estimators=200, contamination="auto",
                              random_state=42)
        preds["IsolationForest"] = (iso.fit_predict(X) == -1).astype(int)

        # LOF
        n_nb = min(5, len(sub_feat[mask_valid]) - 1)
        lof  = LocalOutlierFactor(n_neighbors=n_nb, contamination="auto")
        preds["LOF"] = (lof.fit_predict(X) == -1).astype(int)

        # K-Means k=2
        km = KMeans(n_clusters=2, random_state=42, n_init=20)
        km.fit(X)
        labels = km.labels_
        boma_cluster = max([0, 1],
                           key=lambda k: X_raw[labels == k, 0].mean())
        preds["KMeans_k2"] = (labels == boma_cluster).astype(int)

        for method, y_pred in preds.items():
            prec = precision_score(y_sub, y_pred, zero_division=0)
            rec  = recall_score(y_sub, y_pred, zero_division=0)
            f1   = f1_score(y_sub, y_pred, zero_division=0)
            cm   = confusion_matrix(y_sub, y_pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
            row = {
                "feature_set":  feat_label,
                "resolution_m": res,
                "method":       method,
                "n":            len(y_sub),
                "n_occupied":   int(y_sub.sum()),
                "precision":    round(prec, 4),
                "recall":       round(rec,  4),
                "F1":           round(f1,   4),
                "TP": int(tp), "FP": int(fp),
                "TN": int(tn), "FN": int(fn),
                "ring_bg_valid": res <= 2.5,   # [v3-FIX2] flag for reader
            }
            for size in SIZE_ORDER:
                mask_s = (sub[mask_valid]["Boma_Size_Category"] == size).values
                if mask_s.sum() == 0:
                    row[f"F1_{size}"] = np.nan
                else:
                    row[f"F1_{size}"] = round(
                        f1_score(y_sub[mask_s], y_pred[mask_s],
                                 zero_division=0), 4)
            partB_rows.append(row)

df_partB = pd.DataFrame(partB_rows)
# S3_05 not saved - F1 scores cited qualitatively; df_partB retained for summary
log.info(f"  [v6-TRIM] S3_05_anomaly_detection_metrics.csv not saved; df_partB retained for summary")

# log F1 summary
log.info("\n  F1 summary by resolution and method (best feature set per resolution):")
log.info(f"  {'Res':>5}  {'Feature set':<22} {'Method':<18} {'F1':>8} {'P':>8} {'R':>8}")
log.info("  " + "-" * 75)
for res in RES_ANOMALY:
    best_label = "global-only (v3)" if res > 2.5 else "5-feature (v2)"
    for method in ["IsolationForest", "LOF", "KMeans_k2"]:
        r = df_partB[
            (df_partB["feature_set"] == best_label) &
            (df_partB["resolution_m"] == res) &
            (df_partB["method"] == method)
        ]
        if len(r):
            log.info(f"  {res:>5}m  {best_label:<22} {method:<18} "
                     f"  {r['F1'].values[0]:>6.4f}"
                     f"  {r['precision'].values[0]:>6.4f}"
                     f"  {r['recall'].values[0]:>6.4f}")

# anomaly detection stated qualitatively; df_partB retained
log.info("  [v6-TRIM] S3_03_anomaly_detection_f1_comparison.png not produced (qualitative summary only)")



# PART C - DETECTION DEGRADATION CURVES: THREE METRICS

log.info("\n" + "=" * 60)
log.info("PART C: Detection Degradation Curves - Three Metrics")
log.info("=" * 60)

# resolution range per metric [S3v2-D2]
res_range_C = {
    "49m":    RES_RING_VALID,
    "98m":    RES_RING_VALID,
    "global": ALL_RES,            # global valid at all resolutions
}

partC_rows = []
for key, info in METRICS.items():
    col = info["col"]
    thr = thresholds[key]["threshold"]
    det_col = f"detected_{key}"

    for res in res_range_C[key]:
        sub_res = df_good_all[
            (df_good_all["spatial_resolution_m"] == res) &
            (df_good_all["occupied"] == 1)
        ]
        for size in SIZE_ORDER:
            sub = sub_res[sub_res["Boma_Size_Category"] == size]
            if len(sub) == 0: continue

            if res in RES_RING_VALID:
                p_detect = (sub[col] >= thr).mean()
                metric_used = col
            elif res in RES_GLOBAL_FB and key == "global":
                p_detect = (sub[col] >= thr).mean()
                metric_used = col
            else:
                # sub-pixel collapse: n_boma_pixels < 9 [v3-FIX1]
                p_detect = (sub["n_boma_pixels"] >= PIXEL_ADEQUACY_THRESHOLD).mean()
                metric_used = f"n_boma_pixels>={PIXEL_ADEQUACY_THRESHOLD}"

            partC_rows.append({
                "metric":             key,
                "metric_label":       info["label"],
                "resolution_m":       res,
                "Boma_Size_Category": size,
                "n_occupied_rows":    len(sub),
                "P_detect":           round(p_detect, 4),
                "metric_used":        metric_used,
                "threshold":          round(thr, 4),
            })

df_partC = pd.DataFrame(partC_rows)
# S3_06 not saved - visualised in S3_04; df_partC retained 
log.info("  [v6-TRIM] S3_06_degradation_three_metrics.csv not saved; df_partC retained for S3_04")

# curve fitting and critical resolution thresholds 
res_grid = np.logspace(np.log10(0.10), np.log10(100), 10000)

# cap prediction grid to each metric's valid range 
MAX_VALID_RES = {"49m": 2.5, "98m": 2.5, "global": max(ALL_RES)}

curve_rows = []
for key in METRICS:
    for size in SIZE_ORDER:
        sub = df_partC[
            (df_partC["metric"] == key) &
            (df_partC["Boma_Size_Category"] == size) &
            df_partC["P_detect"].notna() &
            (df_partC["P_detect"] > 0)
        ].copy()
        if len(sub) < 3: continue

        x = sub["resolution_m"].values.astype(float)
        y = sub["P_detect"].values.astype(float)

        popt_exp, rmse_exp = fit_curve(x, y, exp_decay,
                                       p0=[1.0, 0.05], bounds=([0,0],[2,10]))
        popt_pow, rmse_pow = fit_curve(x, y, power_law,
                                       p0=[1.0, 0.5],  bounds=([0,0],[2,10]))
        best      = "exponential" if rmse_exp <= rmse_pow else "power_law"
        best_func = exp_decay     if best == "exponential" else power_law
        best_popt = popt_exp      if best == "exponential" else popt_pow

        row = {
            "metric":             key,
            "metric_label":       METRICS[key]["label"],
            "Boma_Size_Category": size,
            "best_fit":           best,
            "exp_a":              round(popt_exp[0], 6) if popt_exp is not None else np.nan,
            "exp_b":              round(popt_exp[1], 6) if popt_exp is not None else np.nan,
            "exp_RMSE":           round(rmse_exp, 4),
            "pow_a":              round(popt_pow[0], 6) if popt_pow is not None else np.nan,
            "pow_b":              round(popt_pow[1], 6) if popt_pow is not None else np.nan,
            "pow_RMSE":           round(rmse_pow, 4),
        }
        for thr_val in DETECTION_THRESHOLDS:
            pct = int(thr_val * 100)
            # observed critical resolution
            row[f"crit_res_{pct}pct_obs_m"] = critical_res_from_data(sub, thr_val)
            # fitted critical resolution, capped to valid range [v5-FIX1]
            _cap = MAX_VALID_RES.get(key, 2.5)
            _res_grid_cap = res_grid[res_grid <= _cap]
            row[f"crit_res_{pct}pct_fit_m"] = (
                round(critical_res_from_fit(best_func, best_popt, thr_val,
                                            _res_grid_cap), 4)
                if best_popt is not None and len(_res_grid_cap) > 0
                else np.nan
            )
        curve_rows.append(row)

df_curves = pd.DataFrame(curve_rows)
# S3_07 not saved - thresholds cited qualitatively; df_curves retained for summary
log.info("  [v6-TRIM] S3_07_curve_fit_three_metrics.csv not saved; df_curves retained for summary")

log.info("\n  Critical resolution thresholds (observed data):")
for size in SIZE_ORDER:
    log.info(f"\n  {size} boma:")
    log.info(f"  {'Metric':<14} {'>=90%':>8} {'>=80%':>8} {'>=70%':>8}")
    log.info("  " + "-" * 42)
    for key, info in METRICS.items():
        sub = df_curves[
            (df_curves["metric"] == key) &
            (df_curves["Boma_Size_Category"] == size)
        ]
        if sub.empty:
            log.info(f"  {info['label']:<14} {'N/A':>8} {'N/A':>8} {'N/A':>8}")
        else:
            row = sub.iloc[0]
            log.info(f"  {info['label']:<14} "
                     f"{str(row.get('crit_res_90pct_obs_m','N/A'))+'m':>8} "
                     f"{str(row.get('crit_res_80pct_obs_m','N/A'))+'m':>8} "
                     f"{str(row.get('crit_res_70pct_obs_m','N/A'))+'m':>8}")



# PART C - FIGURE 9: Degradation curves - three metrics per panel


log.info("\n  Building Figure S3_04 (three-metric degradation curves)...")

# explicit tick positions on log scale
RES_TICKS        = [0.10, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0]
RES_TICK_LABELS  = ["0.1", "1", "2.5", "5", "10", "25", "50", "100"]

fig, axes = plt.subplots(1, 3, figsize=(18, 7), constrained_layout=True)
fig.suptitle(
    "Part C - Detection Probability Degradation Curves: Three Background Metrics\n"
    "49m/98m rings valid <=2.5m [D7]  ·  Global BG extends to 100m  ·  occupied bomas, good-quality missions",
    fontsize=10,
)   # [v5-FIX2] subtitle folded into suptitle second line - eliminates constrained_layout overlap

for ax, size in zip(axes, SIZE_ORDER):
    for key, info in METRICS.items():
        sub = df_partC[
            (df_partC["metric"] == key) &
            (df_partC["Boma_Size_Category"] == size)
        ].sort_values("resolution_m")
        if sub.empty: continue

        # log scale requires positive values
        sub = sub[sub["resolution_m"] > 0]

        ax.scatter(sub["resolution_m"], sub["P_detect"],
                   color=info["color"], marker=info["marker"],
                   s=70, zorder=5,
                   label=f"{info['label']} (thr={thresholds[key]['threshold']:.3f}°C)")
        ax.plot(sub["resolution_m"], sub["P_detect"],
                color=info["color"], linestyle=info["ls"],
                linewidth=1.8, alpha=0.65)

    # detection threshold lines
    thr_styles = {
        0.90: ("#2C3E50", "--", "90% detection"),
        0.80: ("#7F8C8D", "-.", "80% detection"),
        0.70: ("#BDC3C7", ":",  "70% detection"),
    }
    for thr_val, (col, ls, lbl) in thr_styles.items():
        ax.axhline(thr_val, color=col, linestyle=ls, linewidth=1.1,
                   alpha=0.85, label=lbl)

    # ring BG validity cap (2.5m)
    ax.axvline(2.5, color="red", linestyle=":", linewidth=1.8, alpha=0.75,
               label="Ring BG cap [D7] (2.5m)")

    # explicit log scale ticks
    ax.set_xscale("log")
    ax.set_xlim(0.08, 120)          # ensures 0.10 plots correctly inside axes
    ax.set_xticks(RES_TICKS)
    ax.set_xticklabels(RES_TICK_LABELS, fontsize=8)
    ax.xaxis.set_minor_locator(mticker.NullLocator())  # suppress minor ticks

    ax.set_xlabel("Spatial Resolution (m)")
    ax.set_ylabel("P_detect (occupied bomas)" if ax == axes[0] else "")
    ax.set_title(f"{size} Boma", fontweight="bold")
    ax.set_ylim(-0.08, 1.18)

    if ax == axes[0]:
        ax.legend(fontsize=7.5, ncol=1, loc="upper right")
    # note pooled threshold bias for Small/Medium
    if size in ("Small", "Medium"):
        ax.text(0.03, 0.04,
                "Global BG: pooled threshold\nmay be conservative\nfor this size class",
                transform=ax.transAxes, fontsize=7, color="#888888",
                va="bottom", style="italic")

save_fig_main(fig, "S3_04_degradation_three_metrics.png")   # [v4-MAIN1] -> figures/main/



# PART D - COMPARATIVE SUMMARY: which metric is best.

log.info("\n" + "=" * 60)
log.info("PART D: Comparative Summary - Best Metric per Context")
log.info("=" * 60)

partD_rows = []
for res in RES_RING_VALID:
    for size in SIZE_ORDER:
        for dens in DENSITY_ORDER:
            if dens == "Empty": continue
            best_metric = None
            best_p      = -1.0
            row_out = {
                "resolution_m":            res,
                "Boma_Size_Category":      size,
                "Animal_Density_Category": dens,
            }
            for key, info in METRICS.items():
                sub = df_partA[
                    (df_partA["metric"] == key) &
                    (df_partA["resolution_m"] == res) &
                    (df_partA["Boma_Size_Category"] == size) &
                    (df_partA["Animal_Density_Category"] == dens)
                ]
                p = sub["P_detect"].values[0] if len(sub) > 0 else np.nan
                row_out[f"P_detect_{key}"] = p
                if pd.notna(p) and p > best_p:
                    best_p      = p
                    best_metric = info["label"]
            row_out["best_metric"]   = best_metric
            row_out["best_P_detect"] = round(best_p, 4) if best_p >= 0 else np.nan
            partD_rows.append(row_out)

df_partD = pd.DataFrame(partD_rows)
# S3_08 not saved - win-count stated from log; df_partD retained
log.info("  [v6-TRIM] S3_08_comparative_best_metric.csv not saved; df_partD retained for summary")

# log win counts
wins = df_partD["best_metric"].value_counts()
log.info("\n  Best metric win counts (across all size x density x resolution cells):")
for metric, count in wins.items():
    log.info(f"    {metric}: {count} wins")

# conclusion stated in text; df_partD retained
log.info("  [v6-TRIM] S3_05_best_metric_heatmap.png not produced (conclusion stated in text)")



# NEW FIGURE S3_07: UNIFIED THREE-WAY FEASIBILITY SPACE 
# RQ2: Boma Diameter x Animal Density x Minimum Detectable Resolution

# Two-condition framework:
#   Pixel adequacy:   pi*(d/2)^2 / GSD^2 >= 9  ->  GSD_max = d * 0.2956
#   Thermal contrast: animal_density >= 0.35 animals/m^2
# Shows diameter x density feasibility space with resolution boundaries
# and study bomas in their observed diameter x density range.

log.info("\n" + "=" * 60)
log.info("FIGURE S3_07: Unified Three-Way Feasibility Space  [v3-NEW1]")
log.info("=" * 60)

import math

# representative resolutions to overlay
REP_RESOLUTIONS = [0.10, 1.0, 2.5, 3.5, 10.0, 30.0]
RES_COLORS_FEA  = {
    0.10: ("#1A237E", "-",  "0.10m (UAV native)"),
    1.0:  ("#1565C0", "--", "1.0m"),
    2.5:  ("#2196F3", "-.", "2.5m (minimum viable)"),
    3.5:  ("#FF9800", "--", "3.5m (SatVu HotSat)"),
    10.0: ("#E53935", "-",  "10m (Constellr fused)"),
    30.0: ("#880E4F", ":",  "30m (Landsat TIRS)"),
}

# pixel adequacy boundary: d_min = 2 * GSD * sqrt(9 / pi)
def min_diameter_for_pixels(gsd, n_pix=PIXEL_ADEQUACY_THRESHOLD):
    return 2.0 * gsd * math.sqrt(n_pix / math.pi)

# density threshold line
DENSITY_THR = 0.35  # animals/m²

# study boma dimensions
STUDY_BOMAS = [
    ("Small B1",  8,  0, 40,  math.pi * 4**2),
    ("Small B2",  8,  0, 40,  math.pi * 4**2),
    ("Medium B3", 12, 20, 80, math.pi * 6**2),
    ("Medium B4", 12, 20, 80, math.pi * 6**2),
    ("Large B1",  17, 80, 150, math.pi * 8.5**2),   # high-loading boma
    ("Large B2",  17, 0,  73,  math.pi * 8.5**2),   # low-loading boma (detection failures)
]

# diameter range for boundary curves
d_range = np.linspace(1, 120, 2000)

# animal count required to meet density threshold at each diameter
areas     = np.pi * (d_range / 2) ** 2
req_count = DENSITY_THR * areas

# feasibility boundary summary
feasibility_rows = []
for gsd in REP_RESOLUTIONS:
    d_min = min_diameter_for_pixels(gsd)
    feasibility_rows.append({
        "gsd_m":             gsd,
        "min_diameter_m":    round(d_min, 2),
        "pixel_adequacy_thr": PIXEL_ADEQUACY_THRESHOLD,
        "density_thr_animals_m2": DENSITY_THR,
        "note": "detectable if diameter > min_diameter AND density >= 0.35 /m²",
    })
df_feas = pd.DataFrame(feasibility_rows)
save_tab_app(df_feas, "S3_09_feasibility_boundaries.csv")
log.info("  [APPENDIX] Feasibility boundary table -> tables/appendix/S3_09_feasibility_boundaries.csv")

fig, axes = plt.subplots(1, 2, figsize=(18, 8), constrained_layout=True)
fig.suptitle(
    "Unified Detection Feasibility Space - Boma Size x Animal Density x Resolution\n"
    "Two-condition framework: pixel adequacy (>=9 pixels)  ·  thermal contrast (density >= 0.35 animals/m²)",
    fontsize=11, fontweight="bold",
)   # Subtitle folded into suptitle second line - eliminates constrained_layout overlap

# Panel A: diameter vs animals required
ax = axes[0]

# shade detectable and non-detectable zones
ax.fill_between(d_range, req_count, 1200,
                alpha=0.10, color="#27AE60", label="Density condition satisfied")
ax.fill_between(d_range, 0, req_count,
                alpha=0.10, color="#E74C3C", label="Density condition NOT satisfied")

# density threshold line
ax.plot(d_range, req_count, color="#E74C3C", linewidth=2.2,
        linestyle="-", label=f"Density = {DENSITY_THR} animals/m² boundary")

# pixel adequacy boundaries per resolution
for gsd, (col, ls, lbl) in RES_COLORS_FEA.items():
    d_min = min_diameter_for_pixels(gsd)
    ax.axvline(d_min, color=col, linestyle=ls, linewidth=1.8, alpha=0.85,
               label=f"{lbl}\n  -> d_min = {d_min:.1f}m")

# study bomas as arrow spans
boma_plot_colors = {
    "Small":  "#2196F3",
    "Medium": "#FF9800",
    "Large":  "#4CAF50",
}
plotted_labels = set()
for label, diam, amin, amax, area in STUDY_BOMAS:
    size_cat = label.split()[0]
    col  = boma_plot_colors[size_cat]
    is_b2 = "B2" in label and size_cat == "Large"
    lbl_key = f"{size_cat} boma (observed range)"
    ax.annotate("", xy=(diam, amax), xytext=(diam, max(amin, 1)),
                arrowprops=dict(arrowstyle="<->", color=col, lw=2.2))
    # centroid marker
    ax.scatter(diam, (amin + amax) / 2, color=col, s=50, zorder=6,
               marker="D" if is_b2 else "o",
               label=lbl_key if lbl_key not in plotted_labels else "")
    plotted_labels.add(lbl_key)
    # Boma 2 annotation (low-density detection failures)
    if is_b2:
        ax.annotate("Large B2\n(det. failures)",
                    xy=(diam + 0.5, (amin + amax) / 2),
                    fontsize=7.5, color=col,
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
                    xytext=(diam + 8, (amin + amax) / 2 - 60))

ax.set_xlabel("Boma Diameter (m)", fontsize=10)
ax.set_ylabel("Animal Count (animals)", fontsize=10)
ax.set_title("A) Density Condition: Animals Required vs Boma Size\n"
             "(vertical lines = pixel-adequacy limit per resolution)",
             fontweight="bold", pad=8)
ax.set_xlim(0, 110)
ax.set_ylim(0, 1000)
ax.legend(fontsize=7.5, ncol=1, loc="upper left",
          framealpha=0.8, edgecolor="#cccccc")
ax.axhline(0, color="grey", linewidth=0.6, alpha=0.4)

# Panel B: diameter vs density with resolution contours
ax = axes[1]

# density axis
dens_range = np.linspace(0, 5, 1000)

# background shading by detection zone
ax.fill_betweenx(dens_range[dens_range < DENSITY_THR],
                 0, 110,
                 alpha=0.07, color="#E74C3C")
ax.fill_betweenx(dens_range[dens_range >= DENSITY_THR],
                 0, 110,
                 alpha=0.07, color="#27AE60")

# density threshold
ax.axhline(DENSITY_THR, color="#E74C3C", linewidth=2.2, linestyle="-",
           label=f"Density threshold = {DENSITY_THR} animals/m²")
ax.text(112, DENSITY_THR, f"{DENSITY_THR}/m²",
        va="center", fontsize=8, color="#E74C3C", fontweight="bold")

# pixel adequacy boundaries
for gsd, (col, ls, lbl) in RES_COLORS_FEA.items():
    d_min = min_diameter_for_pixels(gsd)
    ax.axvline(d_min, color=col, linestyle=ls, linewidth=1.8, alpha=0.90,
               label=f"{lbl}")
    ax.text(d_min + 0.3, 4.7, f"{gsd}m", fontsize=7.5, color=col,
            rotation=90, va="top", fontweight="bold")

# study bomas
for label, diam, amin, amax, area in STUDY_BOMAS:
    size_cat = label.split()[0]
    col  = boma_plot_colors[size_cat]
    is_b2 = "B2" in label and size_cat == "Large"
    if area > 0:
        dens_lo = amin / area
        dens_hi = amax / area
        ax.annotate("", xy=(diam, dens_hi), xytext=(diam, max(dens_lo, 0.001)),
                    arrowprops=dict(arrowstyle="<->", color=col, lw=2.2))
        ax.scatter(diam, (dens_lo + dens_hi) / 2, color=col, s=60, zorder=7,
                   marker="D" if is_b2 else "o")
        # label
        ax.text(diam + 0.8, (dens_lo + dens_hi) / 2,
                label.replace(" ", "\n"), fontsize=7, color=col, va="center")

# zone annotations
ax.text(5, DENSITY_THR * 0.45, "Below density threshold:\nno detection regardless of resolution",
        fontsize=8, color="#C0392B", va="center", style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75, edgecolor="#FFCCCC"))
ax.text(5, DENSITY_THR + 0.25, "Above density threshold:\ndetectable if GSD <= boma pixel-adequacy limit",
        fontsize=8, color="#27AE60", va="bottom", style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75, edgecolor="#CCFFCC"))

ax.set_xlabel("Boma Diameter (m)", fontsize=10)
ax.set_ylabel("Animal Density (animals/m²)", fontsize=10)
ax.set_title("B) Joint Detection Space: Diameter x Density x Resolution\n"
             "(detectable region = right of vertical line AND above horizontal line)",
             fontweight="bold", pad=8)
ax.set_xlim(0, 110)
ax.set_ylim(0, 5)
ax.legend(fontsize=7.5, ncol=1, loc="upper right",
          framealpha=0.8, edgecolor="#cccccc")

save_fig_main(fig, "S3_07_threeway_feasibility.png")          # [v4-MAIN1] -> figures/main/
log.info("  [MAIN]  [v3-NEW1] Three-way feasibility figure -> figures/main/S3_07_threeway_feasibility.png")
log.info(f"  [APPENDIX] [v3-NEW1] Feasibility boundary CSV -> tables/appendix/S3_09_feasibility_boundaries.csv")

# log pixel adequacy boundaries
log.info("\n  Pixel adequacy boundaries (>=9 pixels, 3x3 kernel):")
log.info(f"  {'GSD (m)':>8}  {'Min boma diameter (m)':>22}")
log.info("  " + "-" * 35)
for gsd in REP_RESOLUTIONS:
    d_min = min_diameter_for_pixels(gsd)
    log.info(f"  {gsd:>8.2f}  {d_min:>22.2f}")




# PIXEL COLLAPSE (updated pixel threshold)

log.info("\n  Building Figure S3_06 (pixel collapse)...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
fig.suptitle(
    f"Pixel Count Collapse at Sub-Pixel Resolutions (>=15m)\n"
    f"Good-quality missions; pixel adequacy threshold = {PIXEL_ADEQUACY_THRESHOLD} pixels",
    fontsize=11,
)   # Ssubtitle folded into suptitle second line - eliminates constrained_layout overlap

ax = axes[0]
for size in SIZE_ORDER:
    sub = df_good_all[df_good_all["Boma_Size_Category"] == size]
    med_vals = [sub[sub["spatial_resolution_m"] == r]["n_boma_pixels"].median()
                for r in ALL_RES]
    ax.plot(ALL_RES, med_vals, marker="o", color=BOMA_COLORS[size],
            linewidth=2, markersize=7, label=size)
ax.axvline(2.5, color="red", linestyle=":", linewidth=1.5, alpha=0.8,
           label="Ring-BG cap (2.5m)")
ax.axhline(PIXEL_ADEQUACY_THRESHOLD, color="#FF9800", linestyle="--",
           linewidth=1.5, alpha=0.9,
           label=f"Pixel adequacy threshold ({PIXEL_ADEQUACY_THRESHOLD} px)")
ax.axhline(1, color="grey", linestyle="--", linewidth=0.9, alpha=0.5,
           label="1 pixel (absolute minimum)")
# explicit tick positions - prevents 0.10 rendering as "0" on log scale
_ticks_A      = [0.10, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0]
_tick_labels_A = ["0.1", "1", "2.5", "5", "10", "25", "50", "100"]
ax.set_xscale("log")
ax.set_xlim(0.07, 130)
ax.set_xticks(_ticks_A)
ax.set_xticklabels(_tick_labels_A, fontsize=8)
ax.xaxis.set_minor_locator(mticker.NullLocator())
ax.set_xlabel("Spatial Resolution (m)")
ax.set_ylabel("Median n_boma_pixels")
ax.set_title("A) Median Boma Pixel Count vs Resolution")
ax.legend(fontsize=9)

ax = axes[1]
res_coarse = [r for r in ALL_RES if r >= 5.0]
for size in SIZE_ORDER:
    sub = df_good_all[df_good_all["Boma_Size_Category"] == size]
    pct_zero = [
        (sub[sub["spatial_resolution_m"] == r]["n_boma_pixels"] == 0).mean() * 100
        if len(sub[sub["spatial_resolution_m"] == r]) > 0 else np.nan
        for r in res_coarse
    ]
    ax.plot(res_coarse, pct_zero, marker="s", color=BOMA_COLORS[size],
            linewidth=2, markersize=7, linestyle="--", label=size)
# same explicit tick approach for Panel B
_ticks_B      = [5.0, 10.0, 25.0, 50.0, 100.0]
_tick_labels_B = ["5", "10", "25", "50", "100"]
ax.set_xscale("log")
ax.set_xlim(3.5, 130)
ax.set_xticks(_ticks_B)
ax.set_xticklabels(_tick_labels_B, fontsize=8)
ax.xaxis.set_minor_locator(mticker.NullLocator())
ax.set_xlabel("Spatial Resolution (m)")
ax.set_ylabel("% Rows with Zero Boma Pixels")
ax.set_title("B) Pixel Collapse Rate (>=5m)")
ax.legend(fontsize=9)

save_fig_app(fig, "S3_06_pixel_collapse.png")



# SUMMARY REPORT

log.info("\n" + "=" * 70)
log.info("WRITING SUMMARY REPORT")
log.info("=" * 70)

summary = [
    "=" * 70,
    "DATA ANALYSIS - STEP 3 v6: SPATIAL RESOLUTION ASSESSMENT",
    "(Three-metric comparative: 49m ring, 98m ring, global background)",
    f"Run: {datetime.now():%Y-%m-%d %H:%M:%S}",
    "=" * 70,
    "",
    "",
    "  Appendix reduced from 8 figures + 11 tables to 3 figures + 3 tables.",
    "  All computations retained; only save calls removed.",
    "  Removed figures (5): S3_01, S3_02, S3_02b, S3_03, S3_05",
    "  Removed tables (8): S3_00, S3_00b, S3_01_pixel, S3_02, S3_05,",
    "                      S3_06_degradation, S3_07_curves, S3_08_comparative",
    "",
    "",
    "Curve-fit critical resolution capped to metric's valid data range",
    "             Ring BG (49m, 98m): cap at 2.5m - prevents spurious 100m extrapolation",
    "             Global BG: cap at 100m (unchanged; full range already covered)",
    "Figure subtitle overlap eliminated on all 4 affected figures:",
    "             S3_04, S3_06, S3_07 (constrained_layout): fig.text folded into suptitle",
    "             S3_00b (non-constrained): subplots_adjust(top=0.86) added",
    "S3_main_01 condensed table extended with per-size global BG rows:",
    "             Adds Global BG (per-size thr) at 5m and 10m, correctly showing",
    "             Small=0.911, Medium=0.869, Large=0.905 at 5m with thr=0.246°C",
    "",
    ":",
    "  Main/appendix directory split for thesis writing",
    "  Two condensed thesis-body tables added",
    "  Suptitle y=1.02/y=1.01 removed from constrained_layout figs",
    "  Save helpers: save_fig_main/app, save_tab_main/app",
    "",
    "",
    "  Pixel adequacy threshold: n_boma_pixels >= 9 (was >= 1)",
    "  Anomaly detection extended to 5m and 10m (global BG features)",
    "  Curve fit predicted critical thresholds now extracted and stored",
    "  rcParams constrained_layout conflict resolved",
    "  Figure title/subtitle overlap fixed on all affected figures",
    "  Unified three-way feasibility figure added (S3_07)",
    "",
    "MOTIVATION (from diagnostic_large_boma_detection.py):",
    "  All 6 Large boma detection failures at native 0.10m resolution are",
    "  Boma 2 with 43-73 animals. At low animal loading the boma floor cools",
    "  below its surroundings; the 49m ring (slightly warmer soil) produces",
    "  negative dT. The global background resolves all 6 cases (P=1.000).",
    "  This motivates a three-metric comparative assessment.",
    "",
    "=" * 60,
    "PART 0 - ROC Thresholds (derived separately per metric)",
    "=" * 60,
    "",
]
for key, info in METRICS.items():
    res = thresholds[key]
    summary.append(
        f"  {info['label']:<14}: AUC={res['auc']:.4f}  "
        f"threshold={res['threshold']:.4f}°C  "
        f"Sensitivity={res['sensitivity']:.4f}  "
        f"Specificity={res['specificity']:.4f}"
    )
summary += ["",
            f"  Step 2 49m threshold (cross-check): {s2_thr_49m:.4f}°C",
            ""]

summary += [
    "=" * 60,
    "PART A - Detection Probability (pooled, <=2.5m)",
    "=" * 60,
    "",
]
for size in SIZE_ORDER:
    summary.append(f"  {size} boma:")
    for key, info in METRICS.items():
        vals = []
        for res in RES_RING_VALID:
            sub = df_partA_pooled[
                (df_partA_pooled["metric"] == key) &
                (df_partA_pooled["resolution_m"] == res) &
                (df_partA_pooled["Boma_Size_Category"] == size)
            ]
            vals.append(f"{sub['P_detect'].values[0]:.4f}" if len(sub) else " N/A")
        summary.append(
            f"    {info['label']:<14}: 0.10m={vals[0]}  1.0m={vals[1]}  2.5m={vals[2]}"
        )
    summary.append("")

summary += [
    "=" * 60,
    "PART B - Anomaly Detection (extended to 5m/10m) [v3-FIX2]",
    "=" * 60,
    "",
]
for res in RES_ANOMALY:
    best_label = "global-only (v3)" if res > 2.5 else "5-feature (v2)"
    summary.append(f"  Resolution = {res}m  (feature set: {best_label}):")
    for method in ["IsolationForest", "LOF", "KMeans_k2"]:
        r = df_partB[(df_partB["feature_set"] == best_label) &
                     (df_partB["resolution_m"] == res) &
                     (df_partB["method"] == method)]
        if len(r):
            summary.append(
                f"    {method:<18}: F1={r['F1'].values[0]:.4f}  "
                f"P={r['precision'].values[0]:.4f}  "
                f"R={r['recall'].values[0]:.4f}"
            )
    summary.append("")

summary += [
    "=" * 60,
    "PART C - Critical Resolution Thresholds (observed + fitted) [v3-FIX3]",
    "=" * 60,
    "",
    f"  {'Boma':<8} {'Metric':<14} {'>=90% obs':>10} {'>=90% fit':>10} "
    f"{'>=80% obs':>10} {'>=80% fit':>10}",
    "  " + "-" * 65,
]
for size in SIZE_ORDER:
    for key, info in METRICS.items():
        sub = df_curves[
            (df_curves["metric"] == key) &
            (df_curves["Boma_Size_Category"] == size)
        ]
        if sub.empty:
            summary.append(f"  {size:<8} {info['label']:<14}  (no data)")
        else:
            r = sub.iloc[0]
            summary.append(
                f"  {size:<8} {info['label']:<14} "
                f"  {str(r.get('crit_res_90pct_obs_m','N/A'))+'m':>10} "
                f"  {str(round(r.get('crit_res_90pct_fit_m', float('nan')), 2))+'m':>10} "
                f"  {str(r.get('crit_res_80pct_obs_m','N/A'))+'m':>10} "
                f"  {str(round(r.get('crit_res_80pct_fit_m', float('nan')), 2))+'m':>10}"
            )

summary += [
    "",
    "=" * 60,
    "PART D - Best Metric per Context",
    "=" * 60,
    "",
]
for metric, count in wins.items():
    summary.append(f"  {metric}: best in {count} sizexdensityxresolution cells")

summary += [
    "",
    "=" * 60,
    "THREE-WAY FEASIBILITY SPACE BOUNDARIES [v3-NEW1]",
    "=" * 60,
    "",
    f"  Pixel adequacy threshold: {PIXEL_ADEQUACY_THRESHOLD} pixels (3x3 kernel)",
    f"  Density threshold: 0.35 animals/m²",
    "",
    f"  {'GSD (m)':>8}  {'Min boma diameter (m)':>22}",
    "  " + "-" * 35,
]
for gsd in REP_RESOLUTIONS:
    d_min = min_diameter_for_pixels(gsd)
    summary.append(f"  {gsd:>8.2f}  {d_min:>22.2f}")

summary += [
    "",
    "KEY FINDING:",
    "  49m ring: highest P_detect for HIGH-density bomas at fine resolution",
    "  98m ring: intermediate - never outperforms 49m ring or global BG",
    "  Global BG: most robust - highest or equal P_detect in most contexts",
    "             AND valid across ALL 13 resolutions (ring BG capped at 2.5m)",
    "  -> Operational recommendation: use global BG as primary detection metric",
    "    with 49m ring as secondary for high-density, fine-resolution contexts",
    "",
    "=" * 60,
    "OUTPUTS  [v6] - main/appendix split  [v6-TRIM applied]",
    "=" * 60,
    "",
    "  figures/main/ (2 - RQ2 thesis chapter body):",
    "    S3_04_degradation_three_metrics.png   - detection curves, 2.5m step-change",
    "    S3_07_threeway_feasibility.png         - headline RQ2 synthesis figure",
    "",
    "  figures/appendix/ (3 - cited appendix figures):",
    "    S3_00_roc_three_metrics.png            - validates threshold derivation (3 AUCs)",
    "    S3_00b_persize_global_roc.png          - validates [S3-I1] per-size correction",
    "    S3_06_pixel_collapse.png               - supports two-condition framework",
    "",
    "  tables/main/ (2 - condensed thesis-body tables):",
    "    S3_main_01_condensed_detection.csv     - P_detect x resolution x boma size",
    "    S3_main_02_roc_thresholds.csv          - three Youden thresholds reference",
    "",
    "  tables/appendix/ (3 - cited appendix tables):",
    "    S3_03_detection_pooled_three_metrics.csv  - P_detect verification source",
    "    S3_03b_detection_persize_global.csv        - [S3-I1] correction verification",
    "    S3_09_feasibility_boundaries.csv           - S3_07 data source",
    "",
    "  REMOVED IN v6 (computed internally, not saved to disk):",
    "    Figures: S3_01, S3_02, S3_02b, S3_03, S3_05",
    "    Tables:  S3_00_roc (csv), S3_00b_roc (csv), S3_01_pixel_collapse,",
    "             S3_02_detection, S3_05_anomaly, S3_06_degradation,",
    "             S3_07_curve_fit, S3_08_comparative",
    "",
    "  reports/ (always kept):",
    "    S3_v6_summary.txt",
    "    step3_v6_run.log",
    "    S3_three_thresholds.json",
    "",
    "NEXT STEPS:",
    "  Proceed to Analysis Step 4: Livestock Count Quantification.",
    "  Input filter: resolution <= 2.5m (ring BG) or all resolutions (global BG).",
]

(REP_DIR / "S3_v6_summary.txt").write_text("\n".join(summary), encoding="utf-8")
log.info("\n" + "\n".join(summary))

log.info("\n" + "=" * 70)
log.info("STEP 3 v6 COMPLETE")
log.info(f"  figures/main/    : {FIG_MAIN_DIR}")
log.info(f"  figures/appendix/: {FIG_APP_DIR}")
log.info(f"  tables/main/     : {TAB_MAIN_DIR}")
log.info(f"  tables/appendix/ : {TAB_APP_DIR}")
log.info(f"  Reports          : {REP_DIR}")
log.info(f"Finished  : {datetime.now():%Y-%m-%d %H:%M:%S}")
log.info("=" * 70)
