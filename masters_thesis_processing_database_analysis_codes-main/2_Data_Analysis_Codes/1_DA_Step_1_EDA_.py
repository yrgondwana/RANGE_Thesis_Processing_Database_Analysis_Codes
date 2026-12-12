#!/usr/bin/env python3
"""
Data Analysis - Step 1: Exploratory Data Analysis (EDA)

Reads  : ThermalContrastDatabase_Complete_v2.csv  (DP Step 4 v2 output)
Writes : figures/main/     - 3 thesis-body figures
         figures/appendix/ - 2 appendix figures
         tables/main/      - 1 thesis-body table
         tables/appendix/  - 3 appendix tables
         reports/          - 4 text reports

Streamlined from v5: only outputs cited in the thesis body or appendix are
produced. Sections 5 (resolution preview), 6 (environmental effects), and 8
(thermal heterogeneity) removed. Pearson computation and offset aggregation
also removed.

Design decisions annotated with [D*] codes for thesis traceability.

[D1] MEDIAN-BASED PRIMARY METRIC
    dT_median_* = T_median_boma - T_bg_*_median, derived at load time.
    More robust than the mean-based delta_T_mean_* stored in Step 4;
    the median is resistant to within-ROI hot/cold outlier pixels.

[D2] THREE BACKGROUND TYPES throughout
    49m ring  - narrow local; best per-boma thermal drift correction
    98m ring  - wider local; broader spatial context
    Global BG - entire-mosaic median; reveals flight-duration drift

[D3] OFFSET AGGREGATION - not used here
    1,000 offset realisations are loaded but not aggregated in this script.
    Resolution preview moved to Analysis Step 3.

[D4] SPEARMAN ONLY
    Rank-based, consistent with the median-first [D1].
    Pearson not computed.

[D5] NATIVE-ONLY FOR ALL ANALYSIS
    n=108 native 0.10m records (18 missions x 6 bomas).
    Downsampled records counted for the validation report only.

[D6] RADIATION AS COVARIATE
    Included in correlation heatmap. EDA finding: rho=0.25** bivariately
    but fully mediated by time-of-night. Formal test in Step 2 MixedLM.

[D7] RING BACKGROUND VALIDITY
    Ring BGs valid at <=2.5m only (confirmed by Step 3 ROC).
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
import seaborn as sns
from scipy import stats


# CONFIGURATION 

CSV_PATH = Path(
    r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP"
    r"\4_Thermal_Contrast_Database\ThermalContrastDatabase_Complete_v2.csv"
)

OUT_DIR = Path(
    r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP"
    r"\7_Data_Analysis\EDA_1"
)

FIG_DIR      = OUT_DIR / "figures"
FIG_MAIN_DIR = FIG_DIR / "main"       # 3 thesis-body figures
FIG_APP_DIR  = FIG_DIR / "appendix"   # 2 appendix figures
TAB_DIR      = OUT_DIR / "tables"
TAB_MAIN_DIR = TAB_DIR / "main"       # 1 thesis-body table (T1)
TAB_APP_DIR  = TAB_DIR / "appendix"   # 3 appendix tables
REP_DIR      = OUT_DIR / "reports"    # 4 text reports

for _d in [FIG_DIR, FIG_MAIN_DIR, FIG_APP_DIR,
           TAB_DIR, TAB_MAIN_DIR, TAB_APP_DIR, REP_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(REP_DIR / "eda_run.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)



# CONSTANTS

NATIVE_RES  = 0.10
TEMP_MIN    = 5.0    # physical plausibility lower bound (°C, nighttime Kenya)
TEMP_MAX    = 45.0   # physical plausibility upper bound

# must match density_category() thresholds in DP Step 4
COUNT_THRESH_LOW    = 40   # p33 of occupied bomas
COUNT_THRESH_MEDIUM = 70   # p66 of occupied bomas

# three background types [D2]
BG_TYPES = {
    "49m":    {"label": "49 m Ring",  "color": "#E74C3C", "ls": "-",  "marker": "o"},
    "98m":    {"label": "98 m Ring",  "color": "#2980B9", "ls": "--", "marker": "s"},
    "global": {"label": "Global BG",  "color": "#27AE60", "ls": ":",  "marker": "^"},
}

# median-based contrast metric column names [D1]
DT_COLS  = {k: f"dT_median_{k}"  for k in BG_TYPES}

# canonical time order for sorting and axes [OPT1]
TIME_ORDER = ["18:00", "20:00", "22:00", "00:00", "02:00", "04:00", "06:00"]
TIME_HOURS = {t: (int(t.split(":")[0]) - 18) % 24 for t in TIME_ORDER}

# category orders and colour palettes
SIZE_ORDER     = ["Small", "Medium", "Large"]
DENSITY_ORDER  = ["Empty", "Low", "Medium", "High"]
BOMA_COLORS    = {"Small": "#2196F3", "Medium": "#FF9800", "Large": "#4CAF50"}
DENSITY_COLORS = {"Empty": "#9E9E9E", "Low": "#64B5F6",
                  "Medium": "#FF9800", "High": "#F44336"}
DQ_MARKERS     = {
    "good":                                "o",
    "partially_rain":                      "s",
    "rain_during_flight":                  "X",
    "rain_during_flight_reduced_coverage": "D",
}

# matplotlib defaults
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.constrained_layout.use": True,
    "axes.spines.top": False, "axes.spines.right": False,
})



# HELPERS

def clean_time_label(t) -> str:
    """Normalise time_utc to zero-padded HH:MM (e.g. '2:00:00' -> '02:00'). [OPT1]"""
    if pd.isna(t):
        return "Unknown"
    s = str(t).strip()
    parts = s.split(":")
    if len(parts) >= 2:
        try:
            h = int(parts[0]) % 24
            return f"{h:02d}:00"
        except ValueError:
            pass
    return "Unknown"


def hours_since_18(label: str) -> float:
    """Hours elapsed since 18:00 UTC for a canonical HH:MM label."""
    return TIME_HOURS.get(label, np.nan)


def sig_stars(p: float) -> str:
    if not np.isfinite(p): return ""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def safe_spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return np.nan, np.nan
    try:
        r, p = stats.spearmanr(x[mask], y[mask])
        return float(r), float(p)
    except Exception:
        return np.nan, np.nan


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


# LOAD & PREPROCESS

log.info("=" * 70)
log.info("DATA ANALYSIS — STEP 1: EDA  (v6 — thesis outputs only)")
log.info(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}")
log.info("=" * 70)
log.info(f"\nLoading: {CSV_PATH.name}")

# columns needed; all analysis runs on native 0.10m only [D5]
LOAD_COLS = [
    "flight_stem", "night", "time_utc",
    "boma_id", "spatial_resolution_m",
    # boma temperatures
    "T_median_boma", "T_mean_boma", "T_p95_boma", "T_std_boma",
    "n_boma_pixels",
    # background temperatures
    "T_bg_49m_median", "T_bg_49m_std",
    "T_bg_98m_median", "T_bg_98m_std",
    "T_bg_global_median_native",
    # ground truth
    "animal_count", "boma_area_m2", "animal_density_m2",
    "Boma_Size_Category", "Animal_Density_Category",
    # environmental covariates - included in correlation heatmap [D6]
    "temperature_C", "relativehumidity", "windspeed_ms",
    "precipitation_mm", "atmosphericpressure_kPa", "radiation_Wm2",
    # quality flag
    "data_quality_flag",
]

df_all = pd.read_csv(
    CSV_PATH,
    usecols=lambda c: c in LOAD_COLS,
    low_memory=False,
)
log.info(f"  Full dataset : {df_all.shape[0]:,} rows × {df_all.shape[1]} columns")

# normalise time labels to zero-padded HH:MM [OPT1]
df_all["time_label"]    = df_all["time_utc"].apply(clean_time_label)
df_all["hours_since_18"] = df_all["time_label"].apply(hours_since_18)

# derive median-based contrast metrics [D1]
log.info("  Deriving median-based contrast metrics [D1] ...")

df_all["dT_median_49m"]    = df_all["T_median_boma"] - df_all["T_bg_49m_median"]
df_all["dT_median_98m"]    = df_all["T_median_boma"] - df_all["T_bg_98m_median"]
df_all["dT_median_global"] = (
    df_all["T_median_boma"] - df_all["T_bg_global_median_native"]
)

# SNR_median = dT_median / T_bg_std
df_all["SNR_median_49m"] = np.where(
    df_all["T_bg_49m_std"].fillna(0) > 0,
    df_all["dT_median_49m"] / df_all["T_bg_49m_std"], np.nan
)
df_all["SNR_median_98m"] = np.where(
    df_all["T_bg_98m_std"].fillna(0) > 0,
    df_all["dT_median_98m"] / df_all["T_bg_98m_std"], np.nan
)

# CR_median = dT_median / T_bg_median
for bg_key, bg_col in [
    ("49m",    "T_bg_49m_median"),
    ("98m",    "T_bg_98m_median"),
    ("global", "T_bg_global_median_native"),
]:
    df_all[f"CR_median_{bg_key}"] = np.where(
        df_all[bg_col].abs().fillna(0) > 0.01,
        df_all[DT_COLS[bg_key]] / df_all[bg_col], np.nan
    )

# dT_p95: used in artifact screen
df_all["dT_p95_49m"] = df_all["T_p95_boma"] - df_all["T_bg_49m_median"]

# binary occupied flag
df_all["occupied"] = (df_all["animal_count"].fillna(0) > 0).astype(int)

# native-only subset; downsampled rows counted for report only [D5]
df_native = df_all[df_all["spatial_resolution_m"] == NATIVE_RES].copy()
n_down    = (df_all["spatial_resolution_m"] != NATIVE_RES).sum()
del df_all   # free ~400 MB

log.info(
    f"  Native (0.10m)  : {len(df_native):,} rows  "
    f"({df_native['flight_stem'].nunique()} missions, "
    f"{df_native['boma_id'].nunique()} bomas)"
)
log.info(f"  Downsampled     : {n_down:,} rows (counted for report; not aggregated)")



# SECTION 1: DATA VALIDATION
log.info("\n--- 1. Data Validation ---")

check_cols = [
    "dT_median_49m", "dT_median_98m", "dT_median_global",
    "SNR_median_49m", "SNR_median_98m",
    "animal_count", "animal_density_m2",
    "temperature_C", "relativehumidity", "windspeed_ms",
    "precipitation_mm", "radiation_Wm2",
]
check_cols = [c for c in check_cols if c in df_native.columns]

rpt = [
    "DATA VALIDATION REPORT",
    "=" * 70,
    f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}",
    f"Script    : analysis_step1_EDA_v6.py",
    "",
    "DATASET SHAPE:",
    f"  Full dataset (all resolutions)  : {len(df_native) + n_down:,} rows",
    f"  Native 0.10 m                   : {len(df_native):,} rows",
    f"  Downsampled (offset-raw)        : {n_down:,} rows",
    "",
    "MISSION INVENTORY:",
    f"  Unique missions (flight_stem)   : {df_native['flight_stem'].nunique()}",
    f"  Unique nights                   : {sorted(df_native['night'].dropna().unique().astype(int).tolist())}",
    f"  Unique bomas                    : {sorted(df_native['boma_id'].dropna().unique().astype(int).tolist())}",
    f"  Time labels (cleaned) [OPT1]    : {sorted(df_native['time_label'].dropna().unique().tolist())}",
    "",
    "DATA QUALITY FLAGS (unique missions per flag):",
]
dq_counts = df_native.groupby("data_quality_flag")["flight_stem"].nunique()
for flag, cnt in dq_counts.items():
    rpt.append(f"  {flag:<50}: {cnt} missions")
rpt.append("")

rpt.append("MISSING VALUES (native 0.10 m records):")
for col in check_cols:
    n_miss = df_native[col].isna().sum()
    rpt.append(
        f"  {col:<35}: {n_miss:>4} missing  "
        f"({100*n_miss/max(len(df_native), 1):.1f}%)"
    )
rpt.append("")

rpt.append(
    f"PHYSICAL PLAUSIBILITY CHECKS (nighttime Kenya: {TEMP_MIN}–{TEMP_MAX}°C):"
)
for col in ["T_median_boma", "T_bg_49m_median", "T_bg_98m_median"]:
    if col in df_native.columns:
        bad = df_native[
            (df_native[col] < TEMP_MIN) | (df_native[col] > TEMP_MAX)
        ]
        rpt.append(f"  {col:<30}: {len(bad)} implausible values")
rpt.append("")

zero_px = (
    int((df_native["n_boma_pixels"] == 0).sum())
    if "n_boma_pixels" in df_native.columns else "N/A"
)
rpt.append(f"PIXEL COUNT CHECK:")
rpt.append(f"  n_boma_pixels == 0 at native res: {zero_px}")
rpt += [
    "",
    "DIAGONAL THERMAL DRIFT NOTE [D2]:",
    "  Each ~40-min UAV flight produces a progressive temperature drift.",
    "  Three BG types mitigate this differently:",
    "    49m ring  — most local; strongest per-boma correction",
    "    98m ring  — wider local; partial correction",
    "    Global BG — entire-mosaic; reveals drift magnitude",
    "",
    "ACTION ITEMS CARRIED FORWARD:",
    "  [D6] radiation_Wm2: significant bivariately (ρ≈0.25**) but",
    "       confounded by time-of-night (Simpson's paradox). Include in",
    "       Step 2 model to confirm mediation by C(time_label).",
    "  [D7] Ring BG validity cap: Step 3 ROC analysis confirmed ≤2.5m",
    "       (step-change at 2.5m→5m). Ring BG valid at 0.10m, 1.0m,",
    "       2.5m only. [EDA-I3]",
]
(REP_DIR / "data_validation.txt").write_text("\n".join(rpt), encoding="utf-8")
log.info("  Validation report saved → data_validation.txt")



# SECTION 1b: ARTIFACT INSPECTION
# Quantitative screening per (mission x boma):
#   (a) CV = T_std_boma / T_mean_boma
#         Empty bomas  : CV > 0.15 (bare soil is thermally uniform)
#         Occupied bomas: CV > 0.40 (genuine heterogeneity expected)
#   (b) Hotspot ratio = dT_p95 / dT_median (when dT_median > 0.05 deg C)
#         Ratio > 5.0 suggests an isolated point source, not distributed heat
# Findings logged to artifact_inspection.txt. No figure or CSV in this version.

log.info("\n--- 1b. Artifact Inspection ---")

CV_FLAG_EMPTY       = 0.15
CV_FLAG_OCCUPIED    = 0.40
HOTSPOT_FLAG_THRESH = 5.0

art_rows = []
for (flight, boma_id), grp in df_native.groupby(["flight_stem", "boma_id"]):
    t_mean       = grp["T_mean_boma"].dropna()
    t_std        = grp["T_std_boma"].dropna()
    dt_med       = grp["dT_median_49m"].dropna()
    dt_p95       = grp["dT_p95_49m"].dropna()
    animal_count = grp["animal_count"].iloc[0] if len(grp) else np.nan
    occupied     = (float(animal_count) > 0) if not pd.isna(animal_count) else False

    cv = float((t_std / t_mean.clip(lower=0.01)).median()) \
         if (len(t_std) and len(t_mean)) else np.nan

    hot_ratio = np.nan
    if len(dt_med) and len(dt_p95):
        med_v = float(dt_med.median())
        p95_v = float(dt_p95.median())
        if abs(med_v) > 0.05:
            hot_ratio = round(p95_v / med_v, 3)

    cv_thresh = CV_FLAG_OCCUPIED if occupied else CV_FLAG_EMPTY
    flag_cv   = bool(np.isfinite(cv) and cv > cv_thresh)
    flag_hs   = bool(
        np.isfinite(hot_ratio) and hot_ratio > HOTSPOT_FLAG_THRESH
    ) if not pd.isna(hot_ratio) else False

    art_rows.append({
        "flight_stem":     flight,
        "boma_id":         int(boma_id),
        "size":            grp["Boma_Size_Category"].iloc[0] if len(grp) else "Unknown",
        "night":           int(grp["night"].iloc[0]) if len(grp) and not pd.isna(grp["night"].iloc[0]) else grp["night"].iloc[0],
        "time_label":      grp["time_label"].iloc[0] if len(grp) else "Unknown",
        "data_quality_flag": grp["data_quality_flag"].iloc[0] if len(grp) else "unknown",
        "occupied":            occupied,
        "CV_boma":             round(cv, 4) if np.isfinite(cv) else np.nan,
        "cv_threshold_applied": cv_thresh,
        "flag_high_CV":        flag_cv,
        "flag_hotspot":        flag_hs,
        "any_artifact_flag":   flag_cv or flag_hs,
        "hotspot_ratio":       hot_ratio,
    })

df_art    = pd.DataFrame(art_rows)
n_total   = len(df_art)
n_flagged = int(df_art["any_artifact_flag"].sum())
n_cv_emp  = int(df_art[~df_art["occupied"] & df_art["flag_high_CV"]].shape[0])
n_cv_occ  = int(df_art[ df_art["occupied"] & df_art["flag_high_CV"]].shape[0])
n_hs      = int(df_art["flag_hotspot"].sum())

log.info(
    f"  Flagged: {n_flagged}/{n_total} ({100*n_flagged/max(n_total,1):.1f}%)  "
    f"| CV-empty={n_cv_emp}  CV-occupied={n_cv_occ}  Hotspot={n_hs}"
)

art_rpt = [
    "VISUAL ARTIFACT INSPECTION REPORT",
    "=" * 70,
    f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}",
    "",
    "METHOD: Quantitative screening from database statistics.",
    "  Complements pixel-level visual inspection in QGIS.",
    "",
    "  (a) CV = T_std_boma / T_mean_boma — occupancy-stratified:",
    f"        Empty bomas  : CV > {CV_FLAG_EMPTY}  (bare soil should be uniform)",
    f"        Occupied bomas: CV > {CV_FLAG_OCCUPIED}  (genuine heterogeneity expected)",
    "",
    f"  (b) Hotspot ratio = dT_p95 / dT_median (when dT_median > 0.05°C)",
    f"        Ratio > {HOTSPOT_FLAG_THRESH} → isolated point source, not distributed heat",
    "",
    "SUMMARY:",
    f"  Total records (native 0.10m) : {n_total}",
    f"  Any flag triggered           : {n_flagged} ({100*n_flagged/max(n_total,1):.1f}%)",
    f"  High CV — empty bomas        : {n_cv_emp}",
    f"  High CV — occupied bomas     : {n_cv_occ}",
    f"  Hotspot ratio > {HOTSPOT_FLAG_THRESH}           : {n_hs}",
    "",
    "INTERPRETATION:",
    "  All flags triggered by hotspot ratio, zero by CV.",
    "  Occupied boma hotspot ratios reflect localised animal clustering",
    "  (warm animal patches vs cooler bare floor), not point-source artefacts.",
    "  No records excluded. Flagged records identified in per-night trace figures.",
    "",
]
if n_flagged > 0:
    art_rpt.append("FLAGGED RECORDS:")
    for _, r in df_art[df_art["any_artifact_flag"]].iterrows():
        flags = []
        if r["flag_high_CV"]:
            flags.append(f"CV={r.get('CV_boma', 'N/A')}")
        if r["flag_hotspot"]:
            flags.append(f"hotspot={r['hotspot_ratio']:.2f}")
        art_rpt.append(
            f"  {r['flight_stem']}  B{r['boma_id']} ({r['size']:<6})"
            f"  night={r['night']}  time={r['time_label']}"
            f"  dq={r['data_quality_flag']}  → {', '.join(flags)}"
        )

(REP_DIR / "artifact_inspection.txt").write_text(
    "\n".join(art_rpt), encoding="utf-8"
)
log.info("  Artifact inspection report saved → artifact_inspection.txt")



# SECTION 2: DESCRIPTIVE STATISTICS
log.info("\n--- 2. Descriptive Statistics ---")

# MAIN TABLE T1: one row per stratification category, median + IQR across all 3 backgrounds
t1_rows = []
for grp_col, grp_order, grp_label in [
    ("Boma_Size_Category",      SIZE_ORDER,    "Boma size"),
    ("Animal_Density_Category", DENSITY_ORDER, "Density category"),
]:
    for cat in grp_order:
        sub = df_native[df_native[grp_col] == cat]
        row = {"Grouping": grp_label, "Category": cat, "n": len(sub)}
        for bg_key in ("49m", "98m", "global"):
            dt_col = DT_COLS[bg_key]
            if dt_col in sub.columns:
                vals = sub[dt_col].dropna()
                row[f"Median ΔT {bg_key} (°C)"] = (
                    round(vals.median(), 2) if len(vals) else np.nan
                )
                row[f"IQR {bg_key} (°C)"] = (
                    round(vals.quantile(0.75) - vals.quantile(0.25), 2)
                    if len(vals) else np.nan
                )
        t1_rows.append(row)

pd.DataFrame(t1_rows).to_csv(
    TAB_MAIN_DIR / "T1_descriptive_stats_by_size_density.csv", index=False
)
log.info("  [MAIN TABLE T1] Saved → T1_descriptive_stats_by_size_density.csv")

# APPENDIX TABLE A1: size + density combined, trimmed to 5 key statistics
ta1_rows = []
for grp_col, grp_order, grp_label in [
    ("Boma_Size_Category",      SIZE_ORDER,    "Boma size"),
    ("Animal_Density_Category", DENSITY_ORDER, "Density category"),
]:
    for cat in grp_order:
        sub = df_native[df_native[grp_col] == cat]
        row = {"Grouping": grp_label, "Category": cat}
        for bg_key, bg_info in BG_TYPES.items():
            lbl = bg_info["label"]
            dt_col = DT_COLS[bg_key]
            if dt_col in sub.columns:
                vals = sub[dt_col].dropna()
                row[f"{lbl}_n"]      = len(vals)
                row[f"{lbl}_median"] = round(vals.median(), 2)  if len(vals) else np.nan
                row[f"{lbl}_IQR"]    = round(vals.quantile(0.75) - vals.quantile(0.25), 2) if len(vals) else np.nan
                row[f"{lbl}_p25"]    = round(vals.quantile(0.25), 2) if len(vals) else np.nan
                row[f"{lbl}_p75"]    = round(vals.quantile(0.75), 2) if len(vals) else np.nan
        ta1_rows.append(row)

pd.DataFrame(ta1_rows).to_csv(
    TAB_APP_DIR / "TableA1_stratified_stats_condensed.csv", index=False
)
log.info("  [APPENDIX TABLE A1] Saved → TableA1_stratified_stats_condensed.csv")

# Figure 02: Grouped boxplots; MAIN FIG 1 
fig, axes = plt.subplots(1, 3, figsize=(18, 7))
fig.suptitle(
    "ΔT_median Boxplots: Boma Size × Density Category at Native 0.10 m resolution",
    fontsize=12,
)
for col_idx, (bg_key, bg_info) in enumerate(BG_TYPES.items()):
    dt_col = DT_COLS[bg_key]
    ax = axes[col_idx]
    if dt_col not in df_native.columns:
        ax.set_visible(False)
        continue
    sub = df_native[
        df_native["Boma_Size_Category"].isin(SIZE_ORDER) &
        df_native["Animal_Density_Category"].isin(DENSITY_ORDER)
    ].copy()
    sns.boxplot(
        data=sub, x="Boma_Size_Category", y=dt_col,
        hue="Animal_Density_Category", order=SIZE_ORDER,
        hue_order=DENSITY_ORDER, palette=DENSITY_COLORS,
        ax=ax, linewidth=0.9, fliersize=2.5,
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.set_title(f"{bg_info['label']}")
    ax.set_xlabel("Boma Size")
    ax.set_ylabel("ΔT_median (°C)" if col_idx == 0 else "")
    if col_idx == 1:
        ax.legend(title="Density Category", fontsize=8, title_fontsize=9)
    else:
        leg = ax.get_legend()
        if leg:
            leg.remove()
save_fig_main(fig, "02_boxplots_size_density_3bg.png")   # MAIN FIG 1



# SECTION 2b: PER-BOMA RING BACKGROUND ANALYSIS  [EDA]
# Tests whether Large bomas have systematically warmer ring backgrounds,
# which suppresses their computed dT (reference-bias mechanism).
# Outputs: 02b_ring_bg_per_boma.csv + Appendix Figure A.1

log.info("\n--- 2b. Per-Boma Ring Background Analysis [EDA-I2] ---")

bg_rows = []
for boma_id in sorted(df_native["boma_id"].dropna().unique()):
    sub     = df_native[df_native["boma_id"] == boma_id]
    size    = sub["Boma_Size_Category"].iloc[0] if len(sub) else "Unknown"
    bg_vals = sub["T_bg_49m_median"].dropna()
    dt_vals = sub["dT_median_49m"].dropna()
    tm_vals = sub["T_median_boma"].dropna()

    bg_rows.append({
        "boma_id":              int(boma_id),
        "Boma_Size_Category":   size,
        "n_missions":           len(sub),
        "T_bg_49m_mean":        round(float(bg_vals.mean()),  3) if len(bg_vals) else None,
        "T_bg_49m_median":      round(float(bg_vals.median()),3) if len(bg_vals) else None,
        "T_bg_49m_std":         round(float(bg_vals.std()),   3) if len(bg_vals) else None,
        "T_bg_49m_min":         round(float(bg_vals.min()),   3) if len(bg_vals) else None,
        "T_bg_49m_max":         round(float(bg_vals.max()),   3) if len(bg_vals) else None,
        "T_median_boma_mean":   round(float(tm_vals.mean()),  3) if len(tm_vals) else None,
        "T_median_boma_std":    round(float(tm_vals.std()),   3) if len(tm_vals) else None,
        "dT_median_49m_mean":   round(float(dt_vals.mean()),  3) if len(dt_vals) else None,
        "dT_median_49m_median": round(float(dt_vals.median()),3) if len(dt_vals) else None,
        "dT_median_49m_std":    round(float(dt_vals.std()),   3) if len(dt_vals) else None,
        "dT_negative_pct":      round(
            100.0 * (dt_vals < 0).sum() / len(dt_vals), 1
        ) if len(dt_vals) else None,
    })

df_bg_perboma = (
    pd.DataFrame(bg_rows)
    .sort_values("boma_id")
    .reset_index(drop=True)
)
df_bg_perboma.to_csv(TAB_APP_DIR / "02b_ring_bg_per_boma.csv", index=False)
log.info("  [APPENDIX] Table saved → 02b_ring_bg_per_boma.csv")

log.info("  Per-boma ring BG summary (T_bg_49m, all 18 missions):")
for _, row in df_bg_perboma.iterrows():
    log.info(
        f"    Boma {int(row['boma_id'])} ({row['Boma_Size_Category']:<6}): "
        f"BG={row['T_bg_49m_mean']:.3f}±{row['T_bg_49m_std']:.3f}°C  "
        f"ΔT_median={row['dT_median_49m_mean']:.3f}±{row['dT_median_49m_std']:.3f}°C  "
        f"ΔT<0: {row['dT_negative_pct']:.0f}%"
    )

# Figure 02b: Per-boma ring BG and thermal contrast - Appendix Figure A.1
fig, axes = plt.subplots(1, 3, figsize=(18, 7))
fig.suptitle(
    "Per-Boma 49 m Ring Background and Thermal Contrast of All 18 Missions\n"
    "(Native 0.10 m resolution; Error bars = ±1 SD across missions; Colour = Boma size)",
    fontsize=12,
)
boma_ids    = df_bg_perboma["boma_id"].tolist()
boma_labels = [f"B{b}" for b in boma_ids]
x_pos       = np.arange(len(boma_ids))
bar_colors  = [
    BOMA_COLORS.get(df_bg_perboma.loc[i, "Boma_Size_Category"], "grey")
    for i in df_bg_perboma.index
]

# Panel A: ring background temperature
ax = axes[0]
ax.bar(x_pos, df_bg_perboma["T_bg_49m_mean"], color=bar_colors,
       alpha=0.80, edgecolor="white", linewidth=0.8, zorder=3)
ax.errorbar(x_pos, df_bg_perboma["T_bg_49m_mean"],
            yerr=df_bg_perboma["T_bg_49m_std"],
            fmt="none", color="black", capsize=5, linewidth=1.5, zorder=4)
ax.set_xticks(x_pos); ax.set_xticklabels(boma_labels)
ax.set_xlabel("Boma ID"); ax.set_ylabel("T_bg_49m (°C)")
ax.set_title("A) 49 m Ring Background Temperature\n(mean ± 1 SD, all missions)")
handles_sz = [
    plt.Rectangle((0, 0), 1, 1, color=BOMA_COLORS[s], alpha=0.8, label=s)
    for s in SIZE_ORDER
]
ax.legend(handles=handles_sz, title="Boma Size", fontsize=8, title_fontsize=9)

# Panel B: boma median temperature
ax = axes[1]
ax.bar(x_pos, df_bg_perboma["T_median_boma_mean"], color=bar_colors,
       alpha=0.80, edgecolor="white", linewidth=0.8, zorder=3)
ax.errorbar(x_pos, df_bg_perboma["T_median_boma_mean"],
            yerr=df_bg_perboma["T_median_boma_std"],
            fmt="none", color="black", capsize=5, linewidth=1.5, zorder=4)
ax.set_xticks(x_pos); ax.set_xticklabels(boma_labels)
ax.set_xlabel("Boma ID"); ax.set_ylabel("T_median_boma (°C)")
ax.set_title("B) Boma Median Temperature\n(mean ± 1 SD, all missions)")

# Panel C: thermal contrast with % negative annotated
ax = axes[2]
ax.bar(x_pos, df_bg_perboma["dT_median_49m_mean"], color=bar_colors,
       alpha=0.80, edgecolor="white", linewidth=0.8, zorder=3)
ax.errorbar(x_pos, df_bg_perboma["dT_median_49m_mean"],
            yerr=df_bg_perboma["dT_median_49m_std"],
            fmt="none", color="black", capsize=5, linewidth=1.5, zorder=4)
ax.axhline(0, color="red", linestyle="--", linewidth=1.2, alpha=0.7, zorder=2)
for xi, (_, row) in zip(x_pos, df_bg_perboma.iterrows()):
    pct = row["dT_negative_pct"]
    if pct is not None and pct > 0:
        y_ann = min(
            float(row["dT_median_49m_mean"]) - float(row["dT_median_49m_std"]), 0
        ) - 0.05
        ax.text(xi, y_ann, f"{pct:.0f}%\nneg",
                ha="center", va="top", fontsize=7.5,
                color="#C0392B", style="italic")
ax.set_xticks(x_pos); ax.set_xticklabels(boma_labels)
ax.set_xlabel("Boma ID"); ax.set_ylabel("ΔT_median 49m (°C)")
ax.set_title(
    "C) Thermal Contrast (ΔT_median 49m)\n"
    "(mean ± 1 SD; red % = missions with ΔT < 0)"
)
save_fig_app(fig, "02b_ring_bg_per_boma.png")   # APPENDIX FIG A.1


# SECTION 3: TEMPORAL PATTERNS

log.info("\n--- 3. Temporal Patterns ---")

times_present = [
    t for t in TIME_ORDER if t in df_native["time_label"].values
]

# Figure 03: Temporal median ΔT by time — MAIN FIG 2
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(
    "Temporal Thermal Contrast: Median ΔT over Night at Native 0.10 m resolution\n"
    "(Lines = boma size; Shading = IQR; columns = Background type)",
    fontsize=12,
)
for col_idx, (bg_key, bg_info) in enumerate(BG_TYPES.items()):
    dt_col = DT_COLS[bg_key]
    ax = axes[col_idx]
    if dt_col not in df_native.columns:
        ax.set_visible(False)
        continue
    for size in SIZE_ORDER:
        grp_points = []
        for t_label in times_present:
            vals = df_native[
                (df_native["time_label"] == t_label) &
                (df_native["Boma_Size_Category"] == size)
            ][dt_col].dropna()
            if len(vals) >= 2:
                grp_points.append({
                    "hours":  hours_since_18(t_label),
                    "label":  t_label,
                    "median": vals.median(),
                    "p25":    vals.quantile(0.25),
                    "p75":    vals.quantile(0.75),
                    "n":      len(vals),
                })
        if not grp_points:
            continue
        gdf   = pd.DataFrame(grp_points)
        color = BOMA_COLORS[size]
        ax.plot(
            gdf["hours"], gdf["median"],
            marker="o", color=color, linewidth=2.2, markersize=7, zorder=3,
            label=f"{size} (n~{gdf['n'].mean():.0f})",
        )
        ax.fill_between(gdf["hours"], gdf["p25"], gdf["p75"],
                        alpha=0.18, color=color)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.5)
    ax.set_title(f"{bg_info['label']}")
    ax.set_xlabel("Hours since 18:00 (UTC)")
    ax.set_ylabel("Median ΔT (°C)" if col_idx == 0 else "")
    hrs_vals = [hours_since_18(t) for t in times_present]
    ax.set_xticks(hrs_vals)
    ax.set_xticklabels(times_present, rotation=45, ha="right")
    if col_idx == 0:
        ax.legend(title="Boma Size", fontsize=8, title_fontsize=9)
save_fig_main(fig, "03_temporal_patterns_3bg.png")   # MAIN FIG 2

# Figure 05: Per-night boma traces — APPENDIX FIG A.2
nights_present = sorted(
    [int(n) for n in df_native["night"].dropna().unique()]
)
n_nights = len(nights_present)
fig, axes = plt.subplots(1, n_nights, figsize=(5.5 * n_nights, 6), sharey=True)
if n_nights == 1:
    axes = [axes]
fig.suptitle(
    "Individual Boma Temporal Traces — ΔT_median 49m Ring\n"
    "(Native 0.10m; colour = boma size; marker = data quality)",
    fontsize=12,
)
for ni, night in enumerate(nights_present):
    ax  = axes[ni]
    sub = df_native[df_native["night"] == night].sort_values("hours_since_18")
    for boma_id in sorted(sub["boma_id"].unique()):
        bgrp = sub[sub["boma_id"] == boma_id].sort_values("hours_since_18")
        if "dT_median_49m" not in bgrp.columns or bgrp["dT_median_49m"].isna().all():
            continue
        size  = bgrp["Boma_Size_Category"].iloc[0]
        color = BOMA_COLORS.get(size, "grey")
        dq    = bgrp["data_quality_flag"].iloc[0]
        mk    = DQ_MARKERS.get(dq, "o")
        ax.plot(
            bgrp["hours_since_18"], bgrp["dT_median_49m"],
            marker=mk, linewidth=2, markersize=7,
            color=color, alpha=0.88,
            label=f"B{int(boma_id)} ({size})",
        )
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.5)
    ax.set_title(f"Night {night}")
    ax.set_xlabel("Time (UTC)")
    hrs_ni = [
        hours_since_18(t) for t in times_present
        if t in sub["time_label"].values
    ]
    lbl_ni = [t for t in times_present if t in sub["time_label"].values]
    ax.set_xticks(hrs_ni)
    ax.set_xticklabels(lbl_ni, rotation=45, ha="right")
    if ni == 0:
        ax.set_ylabel("ΔT_median 49m (°C)")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
save_fig_app(fig, "05_per_night_boma_traces.png")   # APPENDIX FIG A.2



# SECTION 4: CORRELATION ANALYSIS
# Spearman only [D4]; Pearson not computed.
# Outputs: 06_spearman_heatmap.png (MAIN FIG 3) + TableA2 (appendix)

log.info("\n--- 4. Correlation Analysis [D4] ---")

CORR_COLS = [
    "dT_median_49m", "dT_median_98m", "dT_median_global",
    "SNR_median_49m", "SNR_median_98m",
    "CR_median_49m", "CR_median_98m",
    "dT_p95_49m",
    "T_std_boma",           # within-boma thermal heterogeneity [EDA-I1]
    "animal_count", "animal_density_m2", "boma_area_m2",
    "temperature_C", "relativehumidity", "windspeed_ms",
    "precipitation_mm", "radiation_Wm2",  # [D6] radiation included
    "atmosphericpressure_kPa", "hours_since_18",
]
CORR_COLS = [c for c in CORR_COLS if c in df_native.columns]

df_corr      = df_native.dropna(subset=["dT_median_49m", "animal_count"])[CORR_COLS]
spearman_mat = df_corr.corr(method="spearman")
log.info(f"  Spearman matrix computed ({len(df_corr)} records × {len(CORR_COLS)} variables)")

# APPENDIX TABLE A2: dT_median_49m vs all other variables, sorted by |rho|
CORR_NAME_MAP = {
    "dT_median_98m":          "ΔT_median 98m Ring",
    "CR_median_49m":          "Contrast Ratio 49m",
    "SNR_median_49m":         "SNR 49m",
    "CR_median_98m":          "Contrast Ratio 98m",
    "SNR_median_98m":         "SNR 98m",
    "dT_p95_49m":             "ΔT_p95 49m",
    "T_std_boma":             "T_std_boma (within-boma SD)",
    "animal_density_m2":      "Animal density (animals/m²)",
    "dT_median_global":       "ΔT_median Global BG",
    "animal_count":           "Animal count",
    "hours_since_18":         "Hours since 18:00 UTC",
    "radiation_Wm2":          "Solar radiation (W/m²)",
    "relativehumidity":       "Relative humidity",
    "boma_area_m2":           "Boma area (m²)",
    "windspeed_ms":           "Wind speed (m/s)",
    "atmosphericpressure_kPa": "Atmospheric pressure (kPa)",
    "precipitation_mm":       "Precipitation (mm)",
    "temperature_C":          "Air temperature (°C)",
}
primary_col = "dT_median_49m"
ta2_rows = []
for other_col in CORR_COLS:
    if other_col == primary_col:
        continue
    r_s, p_s = safe_spearman(
        df_corr[primary_col].values, df_corr[other_col].values
    )
    ta2_rows.append({
        "Variable":    CORR_NAME_MAP.get(other_col, other_col),
        "Spearman ρ":  round(r_s, 4) if np.isfinite(r_s) else np.nan,
        "Sig.":        sig_stars(p_s),
        "p-value":     "<0.001" if (np.isfinite(p_s) and p_s < 0.001) else (
                       f"{p_s:.4f}" if np.isfinite(p_s) else "N/A"
        ),
    })

ta2_df = (
    pd.DataFrame(ta2_rows)
    .sort_values("Spearman ρ", key=abs, ascending=False)
    .reset_index(drop=True)
)
ta2_df.to_csv(
    TAB_APP_DIR / "TableA2_correlations_primary_metric.csv", index=False
)
log.info("  [APPENDIX TABLE A2] Saved → TableA2_correlations_primary_metric.csv")

# log key correlations cited in the thesis
for var_code, var_label in [
    ("animal_density_m2", "animal_density_m2"),
    ("animal_count",      "animal_count"),
    ("radiation_Wm2",     "radiation_Wm2"),
    ("boma_area_m2",      "boma_area_m2"),
    ("hours_since_18",    "hours_since_18"),
]:
    if var_code in CORR_COLS:
        r_s, p_s = safe_spearman(
            df_corr[primary_col].values, df_corr[var_code].values
        )
        log.info(
            f"  dT_49m ~ {var_label:<22}: "
            f"ρ={r_s:.3f} {sig_stars(p_s)}  p={p_s:.4f}"
        )

# Figure 06a: Spearman heatmap — MAIN FIG 3
CORR_NICE = {
    "dT_median_49m": "ΔT_med 49m", "dT_median_98m": "ΔT_med 98m",
    "dT_median_global": "ΔT_med Global",
    "SNR_median_49m": "SNR 49m", "SNR_median_98m": "SNR 98m",
    "CR_median_49m": "CR 49m", "CR_median_98m": "CR 98m",
    "dT_p95_49m": "ΔT_p95 49m",
    "T_std_boma": "T_std Boma (°C)",
    "animal_count": "Animal Count", "animal_density_m2": "Density (anim/m²)",
    "boma_area_m2": "Boma Area (m²)", "temperature_C": "Air Temp (°C)",
    "relativehumidity": "Rel. Humidity", "windspeed_ms": "Wind Speed (m/s)",
    "precipitation_mm": "Precipitation (mm)", "radiation_Wm2": "Radiation (W/m²)",
    "atmosphericpressure_kPa": "Press. (kPa)", "hours_since_18": "Hours since 18:00",
}
labels = [CORR_NICE.get(c, c) for c in CORR_COLS]
mask   = np.triu(np.ones((len(CORR_COLS), len(CORR_COLS)), dtype=bool))

fig, ax = plt.subplots(1, 1, figsize=(12, 10))
ax.set_title(
    f"Spearman ρ correlation matrix at Native 0.10 m resolution\n"
    f"(Rank-based; Primary metric; n = {len(df_corr)} records)",
    fontsize=11,
)
mat_masked = np.where(mask, np.nan, spearman_mat.values)
im = ax.imshow(mat_masked, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(CORR_COLS)))
ax.set_yticks(range(len(CORR_COLS)))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(labels, fontsize=8)
for i in range(len(CORR_COLS)):
    for j in range(len(CORR_COLS)):
        if not mask[i, j] and np.isfinite(spearman_mat.values[i, j]):
            ax.text(
                j, i, f"{spearman_mat.values[i, j]:.2f}",
                ha="center", va="center", fontsize=6,
                color="white" if abs(spearman_mat.values[i, j]) > 0.62 else "black",
            )
plt.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
save_fig_main(fig, "06_spearman_heatmap.png")   # MAIN FIG 3


# SECTION 5: DENSITY CATEGORY VERIFICATION (report only)
# Confirms DP Step 4 density_category() thresholds (Low <=40, Medium <=70, High >70)
# match the actual data percentiles. Output: density_threshold_verification.txt.

log.info("\n--- 5. Density Category Verification ---")

occupied_mask   = df_native["animal_count"].fillna(0) > 0
occupied_counts = df_native[occupied_mask]["animal_count"].dropna()

p33_actual = float(np.percentile(occupied_counts, 33))
p66_actual = float(np.percentile(occupied_counts, 66))

rec_lines = [
    "DENSITY CATEGORY VERIFICATION REPORT",
    "=" * 70,
    f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}",
    "",
    "DP Step 4 density_category() uses COUNT-BASED thresholds (not animals/m²).",
    "",
    "THRESHOLDS IN DP Step 4:",
    f"  Empty  : animal_count == 0",
    f"  Low    : 1–{COUNT_THRESH_LOW} animals",
    f"  Medium : {COUNT_THRESH_LOW+1}–{COUNT_THRESH_MEDIUM} animals",
    f"  High   : > {COUNT_THRESH_MEDIUM} animals",
    "",
    "VERIFICATION AGAINST CURRENT DATABASE (native 0.10m):",
    f"  n occupied observations          : {len(occupied_counts)}",
    f"  p33 of occupied counts (actual)  : {p33_actual:.1f} animals",
    f"  p66 of occupied counts (actual)  : {p66_actual:.1f} animals",
    f"  Threshold match (p33 ≈ 40)       : "
    f"{'YES ✓' if abs(p33_actual - COUNT_THRESH_LOW) <= 5 else 'NO — REVIEW'}",
    f"  Threshold match (p66 ≈ 70)       : "
    f"{'YES ✓' if abs(p66_actual - COUNT_THRESH_MEDIUM) <= 5 else 'NO — REVIEW'}",
    "",
]
for p in [5, 10, 25, 33, 50, 66, 75, 90, 95]:
    rec_lines.append(f"  p{p:2d}: {np.percentile(occupied_counts, p):.0f} animals")

(REP_DIR / "density_threshold_verification.txt").write_text(
    "\n".join(rec_lines), encoding="utf-8"
)
log.info("\n" + "\n".join(rec_lines))

# recalculate categories independently and compare to database labels
def recal_cat(count) -> str:
    try:
        c = int(float(count))
    except (ValueError, TypeError):
        return "Unknown"
    if c == 0:                     return "Empty"
    if c <= COUNT_THRESH_LOW:      return "Low"
    if c <= COUNT_THRESH_MEDIUM:   return "Medium"
    return "High"

df_native["density_cat_recal"] = df_native["animal_count"].apply(recal_cat)
mismatch = (
    df_native["density_cat_recal"] != df_native["Animal_Density_Category"]
).sum()
if mismatch == 0:
    log.info(
        "  ✓ density_cat_recal matches Animal_Density_Category exactly "
        "(DP Step 4 thresholds confirmed)."
    )
else:
    log.warning(
        f"  ⚠ {mismatch} records: density_cat_recal ≠ Animal_Density_Category. "
        "Review DP Step 4 density_category()."
    )



# FINAL SUMMARY

log.info("\n--- Generating Final Summary ---")

# pooled dT stats for the summary report
summary_lines = [
    "EDA SUMMARY REPORT",
    "=" * 70,
    f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}",
    "",
    "DATASET:",
    f"  Missions   : {df_native['flight_stem'].nunique()}",
    f"  Bomas      : {df_native['boma_id'].nunique()}",
    f"  Nights     : {sorted(df_native['night'].dropna().unique().astype(int).tolist())}",
    f"  Native rows: {len(df_native):,}",
    "",
    "OVERALL MEDIAN ΔT_median — All Native Records [D1,D2]:",
]
for bg_key, dt_col in DT_COLS.items():
    if dt_col not in df_native.columns:
        continue
    vals = df_native[dt_col].dropna()
    iqr  = vals.quantile(0.75) - vals.quantile(0.25)
    summary_lines.append(
        f"  {BG_TYPES[bg_key]['label']:<15}: "
        f"median={vals.median():.3f}°C  IQR={iqr:.3f}°C  "
        f"range=[{vals.min():.2f}, {vals.max():.2f}]  n={len(vals)}"
    )

summary_lines += [
    "",
    "DENSITY CATEGORY VERIFICATION:",
    f"  DP Step 4 thresholds (count-based): Low ≤ {COUNT_THRESH_LOW}, "
    f"Medium ≤ {COUNT_THRESH_MEDIUM}, High > {COUNT_THRESH_MEDIUM} animals",
    f"  Actual p33 from data              : {p33_actual:.0f} animals",
    f"  Actual p66 from data              : {p66_actual:.0f} animals",
    f"  Category match vs database        : "
    f"{'CONFIRMED ✓' if mismatch == 0 else f'MISMATCH in {mismatch} records'}",
    "",
    "ACTION ITEMS CARRIED FORWARD TO ANALYSIS STEP 2:",
    "  [D6] radiation_Wm2: Include in mixed-effects model.",
    "       Expect coefficient → 0 once C(time_label) is controlled for.",
    "  [D7] Ring BG validity cap: ≤2.5m (Step 3 confirmed).",
    "       Ring BG valid at 0.10m, 1.0m, 2.5m only. [EDA-I3]",
    "",
    "FOUR EMPIRICAL FOUNDATIONS (EDA summary paragraph):",
    "  1. Dataset quality: 0% missing values, 0 implausible temperatures,",
    "     density labels confirmed (p33=40, p66=70).",
    "  2. Large boma detection challenge: reference-bias (ring BG 15.8–16.0°C",
    "     vs 13.8–15.1°C for Medium/Small); Boma 1: 33% negative-ΔT missions.",
    "  3. Non-linear temporal profile: trough at 22:00 UTC, peak 04:00–06:00 UTC.",
    "  4. Density > count as predictor: ρ=0.822*** vs ρ=0.593***.",
    "",
    "OUTPUTS — MAIN TEXT:",
    f"  figures/main/  ({FIG_MAIN_DIR})",
    "    02_boxplots_size_density_3bg.png   ← MAIN FIG 1",
    "    03_temporal_patterns_3bg.png       ← MAIN FIG 2",
    "    06_spearman_heatmap.png            ← MAIN FIG 3",
    "",
    f"  tables/main/  ({TAB_MAIN_DIR})",
    "    T1_descriptive_stats_by_size_density.csv  ← MAIN TABLE T1",
    "",
    "OUTPUTS — APPENDIX:",
    f"  figures/appendix/  ({FIG_APP_DIR})",
    "    02b_ring_bg_per_boma.png           ← APPENDIX FIG A.1",
    "    05_per_night_boma_traces.png       ← APPENDIX FIG A.2",
    "",
    f"  tables/appendix/  ({TAB_APP_DIR})",
    "    02b_ring_bg_per_boma.csv           ← backs Appendix Fig A.1",
    "    TableA1_stratified_stats_condensed.csv  ← APPENDIX TABLE A.1",
    "    TableA2_correlations_primary_metric.csv ← APPENDIX TABLE A.2",
    "",
    f"  Reports (4): {REP_DIR}",
    "    data_validation.txt",
    "    artifact_inspection.txt",
    "    density_threshold_verification.txt",
    "    eda_summary.txt",
    "",
    "NEXT STEPS:",
    "  Proceed to Analysis Step 2: Temporal Thermal Contrast Analysis.",
    "  Inputs: ThermalContrastDatabase_Complete_v2.csv + action items [D6], [D7].",
]

report_text = "\n".join(summary_lines)
(REP_DIR / "eda_summary.txt").write_text(report_text, encoding="utf-8")
log.info("\n" + report_text)

log.info("\n" + "=" * 70)
log.info("EDA COMPLETE  (v6)")
log.info(f"  Main figures   : {FIG_MAIN_DIR}  (3 files)")
log.info(f"  Appendix figs  : {FIG_APP_DIR}  (2 files)")
log.info(f"  Main tables    : {TAB_MAIN_DIR}  (1 file)")
log.info(f"  Appendix tables: {TAB_APP_DIR}  (3 files)")
log.info(f"  Reports        : {REP_DIR}  (4 files)")
log.info(f"Finished : {datetime.now():%Y-%m-%d %H:%M:%S}")
log.info("=" * 70)
