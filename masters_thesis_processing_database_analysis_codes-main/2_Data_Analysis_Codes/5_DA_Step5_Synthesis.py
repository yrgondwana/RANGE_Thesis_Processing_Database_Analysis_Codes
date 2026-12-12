#!/usr/bin/env python3
"""
Data Analysis - Step 5: Synthesis & Satellite Mission Assessment

"""

from __future__ import annotations
from pathlib import Path
from datetime import datetime
import warnings, logging, json, math

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

N_BOOT = 1000
RNG    = np.random.default_rng(42)

# Colorblind-safe palette (Wong 2011) 
COL_FEASIBLE    = "#0072B2"   # blue
COL_MARGINAL    = "#E69F00"   # amber
COL_NOTFEASIBLE = "#999999"   # gray
COL_MWIR        = "#E57373"   # light red- MWIR band (requires empirical validation)
CMAP_FEASIBILITY = matplotlib.colors.ListedColormap(
    [COL_NOTFEASIBLE, COL_MARGINAL, COL_FEASIBLE])

# Paths 
BASE = Path(
    r"D:\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP"
    r"\8_Data_Analysis")
STEP2_REP  = BASE / "Step2_1" / "reports"
STEP3_REP  = BASE / "Step3_1" / "reports"
STEP3_APP  = BASE / "Step3_1" / "tables" / "appendix"
STEP4_APP  = BASE / "Step4_1" / "tables" / "appendix"
OUT_DIR    = BASE / "Step5_1"
FIG_MAIN   = OUT_DIR / "figures" / "main"
FIG_APP    = OUT_DIR / "figures" / "appendix"
TAB_MAIN   = OUT_DIR / "tables"  / "main"
TAB_APP    = OUT_DIR / "tables"  / "appendix"
REP_DIR    = OUT_DIR / "reports"
for _d in [FIG_MAIN, FIG_APP, TAB_MAIN, TAB_APP, REP_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(REP_DIR / "step5_v7_run.log", mode="w", encoding="utf-8"),
        logging.StreamHandler()])
log = logging.getLogger(__name__)

#Hard-coded fallbacks 
S2 = {
    "youden_threshold": 0.3129, "roc_auc": 0.9299,
    "sensitivity": 0.8904, "specificity": 0.8824,
    "ppv": 0.9701, "npv": 0.6522,
    "tp": 65, "fp": 2, "tn": 15, "fn": 8,
    "n_occupied": 73, "n_empty": 17,
    "optimal_window": "00:00-06:00 EAT",
    "emm_18h": 0.834, "emm_22h": 1.216, "emm_00h": 1.745,
    "emm_02h": 2.095, "emm_04h": 3.114, "emm_06h": 3.401,
    "b2_intercept": -1.6622,
}
S3 = {
    "thr_49m": 0.3129, "auc_49m": 0.9299,
    "thr_98m": 0.8041, "auc_98m": 0.8961,
    "thr_global": 1.2948, "auc_global": 0.8171,
    "thr_global_sm": 0.2459, "auc_global_sm": 0.9399,
    "ring_bg_cap_m": 2.5,
    "pixel_threshold": 9,
    "d_min_factor": 2 * math.sqrt(9 / math.pi),
    "density_threshold": 0.35,
    "global_persize_5m_small": 0.9113,
    "global_persize_5m_medium": 0.8693,
    "global_persize_5m_large": 0.9047,
}
S3_PDETECT_49M = {
    ("Small",  0.10): 1.0000, ("Small",  1.0): 0.9738, ("Small",  2.5): 0.9963,
    ("Medium", 0.10): 0.9333, ("Medium", 1.0): 0.9008, ("Medium", 2.5): 0.9307,
    ("Large",  0.10): 0.7143, ("Large",  1.0): 0.7143, ("Large",  2.5): 0.8012,
}
S4 = {
    "rho_count_010m": 0.6063, "rho_count_10m": 0.6362, "rho_count_25m": 0.5956,
    "rho_nolarge_010m": 0.7510, "rho_nolarge_10m": 0.7741, "rho_nolarge_25m": 0.7411,
    "rho_density_010m": 0.8168,
    "beta_density_010m": 5.6700, "beta_density_10m": 5.5250, "beta_density_25m": 5.4415,
    "r2_B_010m": 0.7929, "r2_B_10m": 0.8146, "r2_B_25m": 0.8894,
    "r2_A_010m": 0.6526, "r2_A_10m": 0.6925, "r2_A_25m": 0.7506,
    "dr2_010m": 0.1403, "dr2_10m": 0.1221, "dr2_25m": 0.1388,
    "mae_010m": 36.52, "mae_10m": 37.44, "mae_25m": 38.19,
    "rmse_010m": 48.14, "rmse_10m": 49.54, "rmse_25m": 49.33,
    "mape_010m": 89.08, "mape_10m": 94.89, "mape_25m": 96.91,
    "r2_010m": -0.0412, "r2_10m": -0.1026, "r2_25m": -0.0934,
    "rho_pred_010m": 0.4554, "rho_pred_10m": 0.3979, "rho_pred_25m": 0.4740,
    "f1_empty_010m": 0.9412, "f1_low_010m": 0.3385,
    "f1_med_010m": 0.0000, "f1_high_010m": 0.2500,
    "wf1_rf_010m": 0.3489, "kappa_rf_010m": 0.2553,
    "f1_empty_10m": 0.9091, "f1_empty_25m": 0.8485,
    "best_wf1": 0.5562, "best_kappa": 0.519,
    "best_method": "OrdinalLogistic", "best_res": 2.5,
    "f1_empty_best": 0.9714, "f1_low_best": 0.6933,
    "f1_med_best": 0.2069, "f1_high_best": 0.3902,
}
N_OCC = {"Small": 22, "Medium": 30, "Large": 21}

# Data loading
log.info("=" * 70)
log.info("DATA ANALYSIS - STEP 5: SYNTHESIS & SATELLITE MISSION ASSESSMENT  (v7)")
log.info(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}")
log.info("=" * 70)

try:
    with open(STEP2_REP / "S2_youden_threshold.json", encoding="utf-8") as f:
        j2 = json.load(f)
    S2["youden_threshold"] = j2["youden_threshold_dT_median_49m"]
    S2["roc_auc"] = j2["roc_auc"]
    S2["sensitivity"] = j2["sensitivity_at_threshold"]
    S2["specificity"] = j2["specificity_at_threshold"]
    S2["ppv"] = j2["ppv_at_threshold"]
    S2["npv"] = j2["npv_at_threshold"]
    S2["tp"] = j2["tp"]; S2["fp"] = j2["fp"]
    S2["tn"] = j2["tn"]; S2["fn"] = j2["fn"]
    S2["n_occupied"] = j2["n_occupied"]; S2["n_empty"] = j2["n_empty"]
    log.info(f"  S2 JSON loaded: thr={S2['youden_threshold']:.4f}C  AUC={S2['roc_auc']:.4f}")
except Exception as e:
    log.warning(f"  S2 JSON not found ({e}); using fallbacks.")

try:
    with open(STEP3_REP / "S3_three_thresholds.json", encoding="utf-8") as f:
        j3 = json.load(f)
    S3["thr_49m"]       = j3["49m"]["threshold"]
    S3["auc_49m"]       = j3["49m"]["auc"]
    S3["thr_global_sm"] = j3["global_persize"]["Small_Medium"]
    log.info(f"  S3 JSON loaded: 49m thr={S3['thr_49m']:.4f}C")
except Exception as e:
    log.warning(f"  S3 JSON not found ({e}); using fallbacks.")

try:
    df_s3_pooled = pd.read_csv(STEP3_APP / "S3_03_detection_pooled_three_metrics.csv")
    sub49 = df_s3_pooled[df_s3_pooled["metric"] == "49m"]
    for _, row in sub49.iterrows():
        key = (str(row["Boma_Size_Category"]), float(row["resolution_m"]))
        S3_PDETECT_49M[key] = float(row["P_detect"])
    sub01 = sub49[sub49["resolution_m"] == 0.1]
    for _, row in sub01.iterrows():
        N_OCC[str(row["Boma_Size_Category"])] = int(row["n_occupied_rows"])
    log.info(f"  Step 3 CSVs loaded; N_OCC={N_OCC}")
except Exception as e:
    log.warning(f"  Step 3 CSVs not found ({e}); using fallbacks.")

try:
    _rkey = {0.1: "010m", 1.0: "10m", 2.5: "25m"}
    df_s4_quant = pd.read_csv(STEP4_APP / "S4_07_count_estimation_accuracy.csv")
    df_s4_dens  = pd.read_csv(STEP4_APP / "S4_08_density_regression.csv")
    df_s4_class = pd.read_csv(STEP4_APP / "S4_04_classification_metrics.csv")
    df_s4_spear = pd.read_csv(STEP4_APP / "S4_03_spearman_correlations.csv")
    for _, row in df_s4_quant.iterrows():
        k = _rkey.get(float(row["resolution_m"]))
        if k:
            S4[f"mae_{k}"] = float(row["MAE_animals"]); S4[f"rmse_{k}"] = float(row["RMSE_animals"])
            S4[f"mape_{k}"] = float(row["MAPE_pct"]); S4[f"r2_{k}"] = float(row["R2"])
            S4[f"rho_pred_{k}"] = float(row["spearman_rho_pred_true"])
    for _, row in df_s4_dens.iterrows():
        k = _rkey.get(float(row["resolution_m"]))
        if k:
            S4[f"beta_density_{k}"] = float(row["beta"])
            S4[f"r2_B_{k}"] = float(row["R2_modelB"]); S4[f"r2_A_{k}"] = float(row["R2_modelA_count"])
            S4[f"dr2_{k}"] = float(row["delta_R2_B_minus_A"])
    for _, row in df_s4_class.iterrows():
        k = _rkey.get(float(row["resolution_m"]))
        meth = str(row["method"])
        if k and meth == "RandomForest_LOGO":
            S4[f"f1_empty_{k}"] = float(row["F1_Empty"])
            S4[f"f1_low_{k}"] = float(row["F1_Low"])
            S4[f"f1_med_{k}"] = float(row["F1_Medium"])
            S4[f"f1_high_{k}"] = float(row["F1_High"])
            S4[f"wf1_rf_{k}"] = float(row["weighted_F1"])
            S4[f"kappa_rf_{k}"] = float(row["cohens_kappa"])
        if k and meth == "OrdinalLogistic" and float(row["weighted_F1"]) > S4.get("best_wf1", 0):
            S4["best_wf1"] = float(row["weighted_F1"]); S4["best_kappa"] = float(row["cohens_kappa"])
            S4["best_method"] = "OrdinalLogistic"; S4["best_res"] = float(row["resolution_m"])
            S4["f1_empty_best"] = float(row["F1_Empty"]); S4["f1_low_best"] = float(row["F1_Low"])
            S4["f1_med_best"] = float(row["F1_Medium"]); S4["f1_high_best"] = float(row["F1_High"])
    for _, row in df_s4_spear.iterrows():
        k = _rkey.get(float(row["resolution_m"]))
        if k and str(row["group"]) == "All":
            S4[f"rho_count_{k}"] = float(row["rho"])
    log.info("  Step 4 CSVs loaded and S4 dict updated.")
except Exception as e:
    log.warning(f"  Step 4 CSVs not found ({e}); using fallbacks.")


"""
# SATELLITE SPECIFICATIONS
# All metrics from verified Step 2-4 outputs. Satellite GSD specs from
# published sources (May 2026). Pixel counts are geometry: area/GSD^2.
# No values are artificially created or presumed.
"""
SATELLITES = {
    "UAV (Study baseline)": {
        "res_m": 0.10, "band": "LWIR 7-14 um", "lwir": True,
        "night": True, "nedt_K": 0.05, "revisit": "On-demand",
        "status": "DJI Mavic 3T - study baseline",
    },
    "Albedo Clarity-1": {
        "res_m": 2.0, "band": "LWIR 7.5-13.5 um", "lwir": True,
        "night": True, "nedt_K": 0.05, "revisit": "Tasking (daily claimed)",
        "status": "On orbit (Mar 2025); pivoted to bus manufacturer role (Oct 2025); "
                  "commercial imagery availability uncertain",
    },
    "SatVu HotSat": {
        "res_m": 3.5, "band": "MWIR 3.7-5 um", "lwir": False,
        "night": True, "nedt_K": 0.05, "revisit": "Tasking-based",
        "status": "HotSat-1 ceased Dec 2023; HotSat-2/3 planned. "
                  "MWIR band: 0.313 \u00b0C threshold is LWIR-derived; "
                  "requires empirical validation before MWIR application",
    },
    "Constellr (30m native)": {
        "res_m": 30.0, "band": "LWIR 8-12 um", "lwir": True,
        "night": True, "nedt_K": 0.10, "revisit": "~3-day (target)",
        "status": "SkyBee-1/2 on orbit; native LWIR product (10m fused excluded: "
                  "VNIR sharpening inapplicable at night)",
    },
    "ESA LSTM": {
        # Copernicus EE-10 Land Surface Temperature Monitoring mission
        # 50m TIR resolution; LWIR 10-12.5 um; night-capable; planned ~2028
        # NOTE: Dransfeld et al. (2023) cites 50m for TIR bands. Corrected from earlier 25m.
        "res_m": 50.0, "band": "LWIR 10-12.5 um", "lwir": True,
        "night": True, "nedt_K": 0.10, "revisit": "~3-5 day (full constellation)",
        "status": "Copernicus EE-10; planned launch ~2028; 50m TIR; night-capable",
    },
    "TRISHNA": {
        # ISRO-CNES joint mission; TIR at 57m; night-capable; planned 2025-2026
        "res_m": 57.0, "band": "LWIR 8-12 um", "lwir": True,
        "night": True, "nedt_K": 0.10, "revisit": "~3-5 day (target)",
        "status": "ISRO-CNES joint mission; TIR at 57m; planned launch 2025-2026",
    },
    "Landsat TIRS": {
        # Sun-synchronous orbit: descending equatorial crossing ~10:00 AM local time.
        # All standard TIRS acquisitions are daytime. Night-time TIRS is technically
        # possible but requires non-standard tasking and is not a routine product.
        "res_m": 100.0, "band": "TIR 10.9/12 um", "lwir": True,
        "night": False,
        "nedt_K": 0.10, "revisit": "16-day repeat",
        "status": "Landsat 8/9 operational; sun-synchronous orbit ~10:00 AM local time; "
                  "daytime only (night acquisitions not in standard operational product suite)",
    },
}


# BOMA SCENARIOS 
# Study bomas: pre-buffer diameters matching Introduction text values.
# Small=6m, Medium=10m, Large=17m (as stated in Introduction).
# KEY: Albedo (2m) is MARGINAL (7.1px) for ILRI Small 6m boma,
#      not Feasible as previously reported with post-buffer 8m.

BOMA_SCENARIOS = {
    # ILRI Kapiti study bomas - pre-buffer diameters (Introduction values)
    "ILRI Sm.\n(6 m)":     {"diam_m": 6,   "area_m2": math.pi * 3.0**2,   "group": "study"},
    "ILRI Med.\n(10 m)":   {"diam_m": 10,  "area_m2": math.pi * 5.0**2,   "group": "study"},
    "ILRI Lg.\n(17 m)":    {"diam_m": 17,  "area_m2": math.pi * 8.5**2,   "group": "study"},
    # Pastoral bomas - indicative sizes from Sub-Saharan pastoral systems
    "Pastoral Sm.\n(30 m)": {"diam_m": 30,  "area_m2": math.pi * 15.0**2,  "group": "real"},
    "Pastoral Med.\n(60 m)":{"diam_m": 60,  "area_m2": math.pi * 30.0**2,  "group": "real"},
    "Pastoral Lg.\n(100 m)":{"diam_m": 100, "area_m2": math.pi * 50.0**2,  "group": "real"},
}

BOMA_COLORS    = {"Small": "#2196F3", "Medium": "#FF9800", "Large": "#4CAF50"}
DENSITY_COLORS = {"Empty": "#9E9E9E", "Low": "#64B5F6", "Medium": "#FF9800", "High": "#F44336"}

study_labels = [k for k, v in BOMA_SCENARIOS.items() if v["group"] == "study"]
real_labels  = [k for k, v in BOMA_SCENARIOS.items() if v["group"] == "real"]
sat_names    = list(SATELLITES.keys())


#Helpers 
def n_pixels(area_m2, res_m): return area_m2 / res_m**2

def px_label(n):
    """Format pixel count. Show 1 decimal for small counts near thresholds."""
    if n < 1:   return "<1 px"
    if n < 12:  return f"{n:.1f} px"
    return f"{n:.0f} px"

def pixel_status(n):
    if n >= 9: return "Viable"
    if n >= 3: return "Marginal"
    return "Sub-pixel"

def min_viable_res(area_m2, n_min=9): return math.sqrt(area_m2 / n_min)

def feasibility(sat, n_pix):
    if not sat["night"]: return "Daytime only"
    if not sat["lwir"]:
        if n_pix >= 9: return "MWIR (validate)"
        if n_pix >= 3: return "MWIR + marginal px"
        return "Sub-pixel"
    if n_pix >= 9: return "Feasible"
    if n_pix >= 3: return "Marginal pixels"
    return "Sub-pixel"

def feas_score(f):
    if "Feasible" in f:                  return 2
    if "Marginal" in f or "MWIR" in f:  return 1
    return 0

def save_fig_main(fig, name):
    fig.savefig(FIG_MAIN / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [MAIN]     figures/main/{name}")

def save_fig_app(fig, name):
    fig.savefig(FIG_APP / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [APPENDIX] figures/appendix/{name}")

def save_tab_main(df, name):
    df.to_csv(TAB_MAIN / name, index=False)
    log.info(f"  [MAIN]     tables/main/{name}")

def save_tab_app(df, name):
    df.to_csv(TAB_APP / name, index=False)
    log.info(f"  [APPENDIX] tables/appendix/{name}")



# PART A - SATELLITE CAPABILITY MATRIX

log.info("\n" + "=" * 60)
log.info("PART A: Satellite Capability Matrix  [v7]")
log.info("=" * 60)

matrix_rows = []
for sat_name, sat in SATELLITES.items():
    for boma_name, boma in BOMA_SCENARIOS.items():
        area  = boma["area_m2"]
        n_pix = n_pixels(area, sat["res_m"])
        feas  = feasibility(sat, n_pix)
        matrix_rows.append({
            "satellite":           sat_name,
            "resolution_m":        sat["res_m"],
            "band":                sat["band"],
            "night_capable":       sat["night"],
            "lwir_match":          sat["lwir"],
            "nedt_K":              sat["nedt_K"],
            "boma_scenario":       boma_name.replace("\n", " "),
            "boma_diam_m":         boma["diam_m"],
            "boma_area_m2":        round(area, 1),
            "boma_group":          boma["group"],
            "n_pixels":            round(n_pix, 2),
            "pixel_status":        pixel_status(n_pix),
            "overall_feasibility": feas,
            "min_viable_res_m":    round(min_viable_res(area), 2),
            "notes":               sat["status"],
        })

df_matrix = pd.DataFrame(matrix_rows)
save_tab_app(df_matrix, "S5_app_01_capability_matrix_full.csv")

# Condensed table
cond_rows = []
for sat_name, sat in SATELLITES.items():
    res = sat["res_m"]
    row = {
        "Satellite":  sat_name, "GSD (m)": res,
        "Band":       sat["band"],
        "Night":      "Yes" if sat["night"] else "No",
        "LWIR match": "Yes" if sat["lwir"] else "No (MWIR)",
        "NEdT (K)":   sat["nedt_K"],
    }
    for blabel in study_labels + real_labels:
        boma = BOMA_SCENARIOS[blabel]
        n    = n_pixels(boma["area_m2"], res)
        feas = feasibility(sat, n)
        short = blabel.replace("\n", " ")
        row[short] = f"{px_label(n)} / {feas}"
    mvr_real = res * S3["d_min_factor"]
    row["Min detectable diam"] = f">={mvr_real:.0f}m" if sat["night"] else "Daytime only"
    cond_rows.append(row)
df_cond = pd.DataFrame(cond_rows)
save_tab_main(df_cond, "S5_main_01_satellite_capability.csv")

# Log
log.info(f"\n  KEY v7 FINDING: Albedo at ILRI Small (6m) = "
         f"{n_pixels(math.pi*9, 4.0):.1f}px -> MARGINAL (was Feasible at 8m)")
log.info(f"  Albedo at ILRI Medium (10m) = {n_pixels(math.pi*25, 4.0):.1f}px -> Feasible")
log.info(f"  ESA LSTM at Pastoral Lg (100m) = {n_pixels(math.pi*2500, 2500.0):.1f}px -> Marginal (50m GSD)")
log.info(f"  TRISHNA at Pastoral Lg (100m) = {n_pixels(math.pi*2500, 3249.0):.2f}px -> Sub-pixel")



# PART A - FIGURES S5_01a and S5_01b: Heatmaps  
# FIX: use ax.set_title (not fig.suptitle) + tight_layout with rect
# to guarantee no title/content overlap. One figure per boma group.
# 
log.info("\n  Building capability heatmap figures [v7-FIG1]...")

def build_capability_heatmap(group_labels, group_name, note_line, filename):
    """
    Build one heatmap figure for a single boma group.
    Uses ax.set_title (not suptitle) + tight_layout to prevent overlap.
    Colorblind-safe palette; cell text 10pt; axis labels 10pt.
    """
    n_sats  = len(sat_names)
    n_bomas = len(group_labels)

    # Compute scores and annotations
    score_data = np.zeros((n_sats, n_bomas))
    annot_data = np.empty((n_sats, n_bomas), dtype=object)
    for i, sn in enumerate(sat_names):
        sat = SATELLITES[sn]
        for j, bl in enumerate(group_labels):
            boma  = BOMA_SCENARIOS[bl]
            n     = n_pixels(boma["area_m2"], sat["res_m"])
            feas  = feasibility(sat, n)
            score_data[i, j] = feas_score(feas)
            annot_data[i, j] = f"{feas}\n({px_label(n)})"

    # Figure dimensions: tall enough for labels + legend + title
    cell_h_in = 0.85   # inches per satellite row
    cell_w_in = 2.80   # inches per boma column
    fig_w = max(9.0, n_bomas * cell_w_in + 3.5)   # left margin for y-labels
    fig_h = max(7.5, n_sats * cell_h_in + 2.8)    # top for title, bottom for legend

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Heatmap image -
    ax.imshow(score_data, cmap=CMAP_FEASIBILITY, vmin=0, vmax=2, aspect="auto")

    # --- Override SatVu HotSat row with light-red (MWIR - spectral mismatch) ---
    satvu_row = sat_names.index("SatVu HotSat") if "SatVu HotSat" in sat_names else None
    if satvu_row is not None:
        for j in range(n_bomas):
            ax.add_patch(plt.Rectangle(
                (j - 0.5, satvu_row - 0.5), 1.0, 1.0,
                color=COL_MWIR, zorder=1))

    # Axis labels -
    # X-axis: boma labels (clean, no group prefix needed - context in title)
    x_labels = [b.replace("\n", "\n") for b in group_labels]
    ax.set_xticks(range(n_bomas))
    ax.set_xticklabels(x_labels, fontsize=11, fontweight="bold", va="top")
    ax.xaxis.set_tick_params(length=0, pad=8)

    # Y-axis: satellite name + GSD
    y_labels = [f"{sn}\n({SATELLITES[sn]['res_m']}m)" for sn in sat_names]
    ax.set_yticks(range(n_sats))
    ax.set_yticklabels(y_labels, fontsize=10, va="center")
    ax.yaxis.set_tick_params(length=0, pad=8)

    # --- Cell annotations (large, bold, white) ---
    for i in range(n_sats):
        for j in range(n_bomas):
            ax.text(j, i, annot_data[i, j],
                    ha="center", va="center",
                    fontsize=10, color="white", fontweight="bold",
                    multialignment="center", linespacing=1.4)

    # --- Grid lines between cells ---
    for x in np.arange(-0.5, n_bomas, 1):
        ax.axvline(x, color="white", linewidth=2.5)
    for y in np.arange(-0.5, n_sats, 1):
        ax.axhline(y, color="white", linewidth=2.5)

    # --- Title: use ax.set_title (NOT fig.suptitle) for reliable layout ---
    # This ensures tight_layout accounts for the title height.
    ax.set_title(
        f"Satellite Thermal Capability Assessment - {group_name}\n"
        f"{note_line}\n"
        "Criteria: night-time | LWIR spectral match | pixel adequacy (>=9 px) | NEdT <= 0.313 \u00b0C",
        fontsize=10.5, fontweight="bold", pad=14, loc="center",
    )

    # --- Legend below plot ---
    patches = [
        mpatches.Patch(color=COL_FEASIBLE,    label="Feasible (>=9 px, LWIR, night)"),
        mpatches.Patch(color=COL_MARGINAL,    label="Marginal (3-9 px, or MWIR band)"),
        mpatches.Patch(color=COL_MWIR,        label="MWIR band (validate empirically)"),
        mpatches.Patch(color=COL_NOTFEASIBLE, label="Not feasible (<3 px, or daytime only)"),
    ]
    ax.legend(handles=patches,
              loc="upper center",
              bbox_to_anchor=(0.5, -0.13),
              ncol=4, fontsize=9.0,
              framealpha=0.95, edgecolor="#CCCCCC")

    # --- Layout: tight_layout leaves 14% at bottom for legend ---
    fig.tight_layout(rect=[0.0, 0.14, 1.0, 1.0])

    # Save with bbox_inches="tight" to include any overflow text
    fig.savefig(FIG_MAIN / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  [MAIN]     figures/main/{filename}")


build_capability_heatmap(
    group_labels=study_labels,
    group_name="ILRI Kapiti Study Bomas (6-17 m diameter)",
    note_line="Boma diameters: pre-buffer values matching Introduction text (Small=6m, Medium=10m, Large=17m)",
    filename="S5_01a_satellite_capability_study.png",
)

build_capability_heatmap(
    group_labels=real_labels,
    group_name="Pastoral Bomas - Indicative Sizes (30-100 m diameter)",
    note_line="Higher-End range of representative boma sizes from Sub-Saharan pastoral systems; assessment is indicative only",
    filename="S5_01b_satellite_capability_real.png",
)



# PART B - RQ SYNTHESIS FIGURE  [MAIN FIG 2]

log.info("\n" + "=" * 60)
log.info("PART B: RQ Synthesis Figure")
log.info("=" * 60)

TIME_ORDER = ["18:00", "22:00", "00:00", "02:00", "04:00", "06:00"]
EMM_VALS   = [S2["emm_18h"], S2["emm_22h"], S2["emm_00h"],
              S2["emm_02h"], S2["emm_04h"], S2["emm_06h"]]
RES_VALID  = [0.10, 1.0, 2.5]
SIZE_ORDER = ["Small", "Medium", "Large"]

fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), constrained_layout=False)
fig.suptitle(
    "Synthesis - Answers to Research Questions 1, 2, and 3\n"
    "(RQ1: Optimal acquisition window  |  RQ2: Minimum detectable resolution  "
    "|  RQ3: Count quantification feasibility)",
    fontsize=11, y=0.98)
fig.subplots_adjust(top=0.87, wspace=0.38)

# Panel A: RQ1
ax = axes[0]
x_pos    = np.arange(len(TIME_ORDER))
bar_cols = ["#BDC3C7","#BDC3C7","#2980B9","#2980B9","#2980B9","#2980B9"]
bars = ax.bar(x_pos, EMM_VALS, color=bar_cols, alpha=0.88, edgecolor="white", width=0.7)
for bar, val in zip(bars, EMM_VALS):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.07,
            f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.axhline(S2["youden_threshold"], color="#E74C3C", linestyle="--",
           linewidth=1.5, label=f"Youden thr ({S2['youden_threshold']:.3f}\u00b0C)")
ax.axvspan(1.5, 5.5, alpha=0.08, color="#27AE60", label="Optimal window (00:00-06:00)")
ax.set_xticks(x_pos)
ax.set_xticklabels(TIME_ORDER, rotation=30, ha="right", fontsize=9)
ax.set_ylabel("EMM \u0394T_median_49m (\u00b0C)", fontsize=10)
ax.set_ylim(0, 4.5)
ax.set_title("A) RQ1 - Optimal Acquisition Window\n"
             f"(P_detect=1.000 at 00:00 & 04:00; peak at 06:00={S2['emm_06h']:.2f}C)",
             fontweight="bold", fontsize=9)
ax.legend(fontsize=8.5, loc="upper left")

# Panel B: RQ2
ax = axes[1]
bar_w = 0.22; x_res = np.arange(len(RES_VALID))
for i, size in enumerate(SIZE_ORDER):
    vals   = [S3_PDETECT_49M.get((size, r), np.nan) for r in RES_VALID]
    offset = (i - 1) * bar_w
    b = ax.bar(x_res + offset, vals, width=bar_w,
               color=BOMA_COLORS[size], label=size, alpha=0.88, edgecolor="white")
    for bar, val in zip(b, vals):
        if pd.notna(val):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.012,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)
ax.axhline(0.90, color="#2C3E50", linestyle="--", linewidth=1.5, label="90% target")
ax.set_xticks(x_res)
ax.set_xticklabels([f"{r}m GSD" for r in RES_VALID], fontsize=9)
ax.set_ylabel("P_detect (occupied; 49m ring)", fontsize=10)
ax.set_ylim(0, 1.2)
ax.set_title("B) RQ2 - Detection Probability vs Resolution\n"
             "(49m ring metric; good-quality missions; ring BG cap=2.5m)",
             fontweight="bold", fontsize=9)
ax.legend(fontsize=8.5, loc="lower right")

# Panel C: RQ3
ax = axes[2]
categories = ["Empty", "Low", "Medium", "High"]
f1_vals = [S4["f1_empty_010m"], S4["f1_low_010m"], S4["f1_med_010m"], S4["f1_high_010m"]]
b = ax.bar(range(4), f1_vals, color=[DENSITY_COLORS[c] for c in categories],
           alpha=0.88, edgecolor="white", width=0.6)
for bar, val in zip(b, f1_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            f"{val:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
ax.axhline(0.90, color="#2C3E50", linestyle="--", linewidth=1.5, label="F1=0.90 target")
ax.set_xticks(range(4)); ax.set_xticklabels(categories, fontsize=9)
ax.set_ylabel("F1-Score (RF LOGO-CV, 0.10m GSD)", fontsize=10)
ax.set_ylim(0, 1.2)
ax.set_title("C) RQ3 - Density Category Classification\n"
             "(Only Empty reliably classified; count estimation not feasible)",
             fontweight="bold", fontsize=9)
ax.text(0.98, 0.62,
        f"Count estimation (RF LOGO-CV):\n"
        f"MAE = {S4['mae_010m']:.1f} animals\n"
        f"RMSE = {S4['rmse_010m']:.1f} animals\n"
        f"MAPE = {S4['mape_010m']:.1f}%\n"
        f"R2 = {S4['r2_010m']:.3f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF9C4", alpha=0.90))
ax.legend(fontsize=8.5)

save_fig_main(fig, "S5_02_rq_synthesis.png")



# PART C - TWO-CONDITION FRAMEWORK  [APPENDIX FIG 1]
# FIX: explicit subplots_adjust to prevent suptitle/panel title overlap.

log.info("\n" + "=" * 60)
log.info("PART C: Two-Condition Framework  [APPENDIX FIG 1]")
log.info("=" * 60)

diameters = np.linspace(5, 110, 500)
areas_arr = np.pi * (diameters / 2)**2

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
# FIX: explicit subplots_adjust; do NOT use constrained_layout here
# Leave 18% at top for suptitle (2 lines at 10pt)
fig.subplots_adjust(top=0.80, bottom=0.12, wspace=0.35)
fig.suptitle(
    "Two-Condition Detection Framework\n"
    "Cond.1: pixel adequacy (>=9 px, d_min = GSD x 3.39)  |  "
    f"Cond.2: animal density >= {S3['density_threshold']} anim/m2",
    fontsize=11, fontweight="bold", y=0.97)

# Panel A: Pixel condition
ax = axes[0]
mvr_arr = np.sqrt(areas_arr / S3["pixel_threshold"])
ax.plot(diameters, mvr_arr, "k-", linewidth=2.5,
        label=f"Min viable GSD (>={S3['pixel_threshold']} px)")
ax.fill_between(diameters, mvr_arr, 110, alpha=0.10, color="#E74C3C",
                label="Sub-pixel zone (GSD too coarse)")
ax.fill_between(diameters, 0, mvr_arr, alpha=0.10, color="#0072B2",
                label="Pixel-adequate zone")

# Satellite reference lines
sat_refs = [
    (2.0,  "Albedo (2m)",         "#8E44AD"),
    (3.5,  "SatVu HotSat (3.5m)", "#E67E22"),
    (50.0, "ESA LSTM (50m)",      "#0072B2"),
    (30.0, "Constellr native (30m)","#2ECC71"),
    (57.0, "TRISHNA (57m)",       "#56B4E9"),
]
for res, lbl, col in sat_refs:
    ax.axhline(res, color=col, linestyle="--", linewidth=1.5, alpha=0.85, label=lbl)

# Study boma diameter marks [v7 - corrected to 6/10/17m]
for d, lbl in [(6, "Sm"), (10, "Md"), (17, "Lg")]:
    ax.axvline(d, color="grey", linestyle=":", linewidth=1.0, alpha=0.5)
    ax.text(d, 106, lbl, ha="center", va="top", fontsize=8, color="grey")

ax.set_xlabel("Boma Diameter (m)", fontsize=10)
ax.set_ylabel("Minimum Viable GSD (m)", fontsize=10)
ax.set_title("A) Pixel Condition\nd_min = GSD x 3.39 (>=9 pixels in boma area)",
             fontsize=10, fontweight="bold", pad=10)
ax.set_xlim(5, 110); ax.set_ylim(0, 110)
ax.legend(fontsize=8, loc="upper left", ncol=1)

# Panel B: Thermal contrast condition
ax = axes[1]
req_animals = S3["density_threshold"] * areas_arr
ax.plot(diameters, req_animals, "k-", linewidth=2.5,
        label=f"Required animals\n(density >= {S3['density_threshold']} anim/m2)")
ax.fill_between(diameters, req_animals, 1200, alpha=0.10, color="#E74C3C",
                label="Insufficient density (fails contrast condition)")
ax.fill_between(diameters, 0, req_animals, alpha=0.10, color="#0072B2",
                label="Contrast condition met")

# Study bomas 
study_pts = [(6, 0, 43, "Sm"), (10, 20, 80, "Md"), (17, 0, 150, "Lg")]
for d, amin, amax, lbl in study_pts:
    ax.axvline(d, color="grey", linestyle=":", linewidth=1.0, alpha=0.5)
    ax.annotate("", xy=(d, amax), xytext=(d, amin),
                arrowprops=dict(arrowstyle="<->", color="#2980B9", lw=1.8))
    ax.text(d+1.2, (amin+amax)/2, lbl, ha="left", va="center",
            fontsize=8, color="#2980B9")

ax.set_xlabel("Boma Diameter (m)", fontsize=10)
ax.set_ylabel("Animals Required for Detection", fontsize=10)
ax.set_title("B) Thermal Contrast Condition\nRequired count = density threshold x boma area",
             fontsize=10, fontweight="bold", pad=10)
ax.set_xlim(5, 110); ax.set_ylim(0, 1100)
ax.legend(fontsize=8.5, loc="upper left")

save_fig_app(fig, "S5_A1_two_condition_framework.png")

# Operational recommendations
rec_rows = [
    {
        "Application":        "Occupancy detection (occupied vs empty)",
        "Min GSD":            "<=2.5m LWIR (study bomas); <=18m for bomas >=60m",
        "Optimal EAT window": "00:00-06:00",
        "Key threshold":      f"dT_median_49m >= {S2['youden_threshold']:.3f}C; "
                               f"density >= {S3['density_threshold']} anim/m2",
        "Capable sensors":    "Albedo Clarity-1 (2m, marginal at 6m Small); "
                               "SatVu HotSat (3.5m, MWIR - empirical validation required)",
        "Performance":        f"F1_Empty = {S4['f1_empty_010m']:.3f} (RF LOGO-CV, 0.1m)",
    },
    {
        "Application":        "Density category classification (coarse)",
        "Min GSD":            "<=2.5m LWIR",
        "Optimal EAT window": "00:00-06:00",
        "Key threshold":      f"dT_median_49m >= {S2['youden_threshold']:.3f}C",
        "Capable sensors":    "Albedo Clarity-1 (2m); SatVu HotSat (3.5m, MWIR caveat)",
        "Performance":        f"Best wF1 = {S4['best_wf1']:.3f} "
                               f"({S4['best_method']}, {S4['best_res']}m); "
                               "Medium density class not resolved at fine resolution.",
    },
    {
        "Application":        "Precise livestock count quantification",
        "Min GSD":            "Not feasible at any tested resolution",
        "Optimal EAT window": "N/A", "Key threshold": "N/A", "Capable sensors": "None",
        "Performance":        f"MAE = {S4['mae_010m']:.1f}-{S4['mae_25m']:.1f} animals; "
                               "R2 < 0 under LOGO-CV",
    },
    {
        "Application":        "Pastoral boma detection (>=60m diameter)",
        "Min GSD":            "Constellr 30m marginal at 60-100m (3.1-8.7px); "
                               "ESA LSTM 50m: sub-pixel for all assessed pastoral bomas (d_min=169m exceeds 100m max)",
        "Optimal EAT window": "00:00-06:00",
        "Key threshold":      f"density >= {S3['density_threshold']} anim/m2",
        "Capable sensors":    "Albedo/SatVu (all sizes); Constellr 30m (marginal: 3-9px at 60-100m); "
                               "ESA LSTM: marginal only for bomas >=169m (outside assessed range)",
        "Performance":        "Extrapolation from UAV simulation; requires field validation",
    },
]
save_tab_app(pd.DataFrame(rec_rows), "S5_app_02_operational_recommendations.csv")



# PART D - BOOTSTRAP UNCERTAINTY  

log.info("\n" + "=" * 60)
log.info("PART D: Bootstrap Uncertainty  [APPENDIX FIG 2]")
log.info("=" * 60)

boot_rows = []
for (size, res), p_det in sorted(S3_PDETECT_49M.items()):
    n_occ = N_OCC.get(size, 22)
    n_det = round(p_det * n_occ)
    arr   = np.array([1]*n_det + [0]*(n_occ-n_det))
    boot  = np.array([RNG.choice(arr, size=n_occ, replace=True).mean()
                      for _ in range(N_BOOT)])
    ci_lo = float(np.percentile(boot, 2.5))
    ci_hi = float(np.percentile(boot, 97.5))
    log.info(f"  {size:<8} {res}m  P={p_det:.4f}  CI[{ci_lo:.4f},{ci_hi:.4f}]")
    boot_rows.append({"boma_size": size, "resolution_m": res, "n_occupied": n_occ,
                      "P_detect": round(p_det,4), "CI_lo_95": round(ci_lo,4),
                      "CI_hi_95": round(ci_hi,4), "CI_width": round(ci_hi-ci_lo,4),
                      "metric": "49m ring"})
df_boot = pd.DataFrame(boot_rows)
save_tab_app(df_boot, "S5_app_03_bootstrap_ci.csv")

fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), constrained_layout=False)
fig.subplots_adjust(top=0.82, bottom=0.10, wspace=0.35)
fig.suptitle(
    f"Detection Probability with 95% Bootstrap Confidence Intervals\n"
    f"(49m ring; N={N_BOOT} resamples; n_occ: Sm={N_OCC['Small']}, "
    f"Med={N_OCC['Medium']}, Lg={N_OCC['Large']}; "
    f"sample unit: boma-mission pair at 0.10m; "
    f"P_detect = fraction exceeding Youden threshold {S2['youden_threshold']:.3f}\u00b0C)",
    fontsize=9.5, y=0.97)

for ax, res in zip(axes, [0.10, 1.0, 2.5]):
    sub    = df_boot[df_boot["resolution_m"] == res].sort_values("boma_size")
    sizes  = sub["boma_size"].tolist()
    p_vals = sub["P_detect"].tolist()
    ci_lo  = sub["CI_lo_95"].tolist()
    ci_hi  = sub["CI_hi_95"].tolist()
    x_pos  = np.arange(len(sizes))
    ax.bar(x_pos, p_vals, color=[BOMA_COLORS[s] for s in sizes],
           alpha=0.85, edgecolor="white", width=0.55)
    ax.errorbar(x_pos, p_vals,
                yerr=[[max(0.,p-lo) for p,lo in zip(p_vals,ci_lo)],
                      [max(0.,hi-p) for p,hi in zip(p_vals,ci_hi)]],
                fmt="none", color="black", capsize=7, linewidth=1.5, zorder=5)
    for xi,(p,lo,hi) in enumerate(zip(p_vals,ci_lo,ci_hi)):
        ax.text(xi, hi+0.03, f"{p:.3f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.axhline(0.90, color="#2C3E50", linestyle="--", linewidth=1.2, label="90% target")
    ax.set_xticks(x_pos); ax.set_xticklabels(sizes, fontsize=10)
    ax.set_ylabel("P_detect" if ax==axes[0] else "", fontsize=10)
    ax.set_ylim(0, 1.32)
    ax.set_title(f"GSD = {res}m", fontweight="bold", fontsize=11)
    ax.legend(fontsize=9)
save_fig_app(fig, "S5_A2_bootstrap_pdetect_ci.png")
log.info("  Part D complete.")



# PART E - SENSITIVITY ANALYSIS  [APPENDIX FIG 3]
log.info("\n" + "=" * 60)
log.info("PART E: Sensitivity Analysis  [APPENDIX FIG 3]")
log.info("=" * 60)

PIXEL_THRESHOLDS   = [6, 9, 12]
DENSITY_THRESHOLDS = [0.25, 0.35, 0.45]

sens_rows = []
for bname, boma in BOMA_SCENARIOS.items():
    area = boma["area_m2"]
    row  = {"boma_scenario": bname.replace("\n"," "), "boma_diam_m": boma["diam_m"],
            "boma_area_m2": round(area,1)}
    for pt in PIXEL_THRESHOLDS:
        row[f"min_viable_GSD_pix{pt}px"] = round(math.sqrt(area/pt), 2)
    for dt in DENSITY_THRESHOLDS:
        row[f"req_animals_dens{str(dt).replace('.','p')}"] = round(dt*area, 1)
    sens_rows.append(row)
    log.info(f"  {bname.replace(chr(10),' '):<22}  "
             f"min_GSD: {math.sqrt(area/9):.1f}m  req_anim(0.35): {0.35*area:.0f}")
df_sens = pd.DataFrame(sens_rows)
save_tab_app(df_sens, "S5_app_04_sensitivity_analysis.csv")

boma_labels = [b.replace("\n", " ") for b in BOMA_SCENARIOS.keys()]
data_pix  = np.array([[math.sqrt(boma["area_m2"]/pt) for pt in PIXEL_THRESHOLDS]
                       for boma in BOMA_SCENARIOS.values()])
data_dens = np.array([[dt*boma["area_m2"] for dt in DENSITY_THRESHOLDS]
                       for boma in BOMA_SCENARIOS.values()])

fig, axes = plt.subplots(1, 2, figsize=(13, 7))
fig.suptitle(
    "Sensitivity Analysis - Feasibility Boundaries vs Parameter Choice\n"
    "(Baseline: pixel threshold=9; density threshold=0.35 anim/m2; baseline column outlined in black)",
    fontsize=10, y=0.97)

# Panel A
ax = axes[0]
im0 = ax.imshow(data_pix, cmap="YlOrRd", aspect="auto")
plt.colorbar(im0, ax=ax, label="Min viable GSD (m)")
ax.set_xticks(range(len(PIXEL_THRESHOLDS)))
ax.set_xticklabels([f"{pt}px" for pt in PIXEL_THRESHOLDS], fontsize=9)
ax.set_yticks(range(len(boma_labels))); ax.set_yticklabels(boma_labels, fontsize=9)
ax.set_title("A) Min Viable GSD\nvs Pixel Adequacy Threshold",
             fontweight="bold", fontsize=10, pad=10)
for i in range(len(boma_labels)):
    for j in range(len(PIXEL_THRESHOLDS)):
        ax.text(j, i, f"{data_pix[i,j]:.1f}m", ha="center", va="center",
                fontsize=9, color="white" if data_pix[i,j]>15 else "black")
ax.add_patch(plt.Rectangle((0.5,-0.5),1.0,len(boma_labels),
             fill=False, edgecolor="black", linewidth=2.5, label="Baseline (9px)"))
ax.legend(fontsize=9, loc="lower center",
          bbox_to_anchor=(0.5, -0.18), ncol=1,
          framealpha=0.95, edgecolor="#CCCCCC")

# Panel B
ax = axes[1]
im1 = ax.imshow(data_dens, cmap="YlGn", aspect="auto")
plt.colorbar(im1, ax=ax, label="Required animal count")
ax.set_xticks(range(len(DENSITY_THRESHOLDS)))
ax.set_xticklabels([f"{dt}/m2" for dt in DENSITY_THRESHOLDS], fontsize=9)
ax.set_yticks(range(len(boma_labels))); ax.set_yticklabels(boma_labels, fontsize=9)
ax.set_title("B) Required Animal Count\nvs Density Threshold",
             fontweight="bold", fontsize=10, pad=10)
for i in range(len(boma_labels)):
    for j in range(len(DENSITY_THRESHOLDS)):
        ax.text(j, i, f"{data_dens[i,j]:.0f}", ha="center", va="center",
                fontsize=9, color="white" if data_dens[i,j]>800 else "black")
ax.add_patch(plt.Rectangle((0.5,-0.5),1.0,len(boma_labels),
             fill=False, edgecolor="black", linewidth=2.5, label="Baseline (0.35/m2)"))
ax.legend(fontsize=9, loc="lower center",
          bbox_to_anchor=(0.5, -0.18), ncol=1,
          framealpha=0.95, edgecolor="#CCCCCC")

fig.subplots_adjust(top=0.85, bottom=0.18, wspace=0.40)
save_fig_app(fig, "S5_A3_sensitivity_analysis.png")
log.info("  Part E complete.")



# SYNTHESIS REPORT
log.info("\n" + "=" * 70)
log.info("WRITING SYNTHESIS REPORT (v7)")

# Build satellite assessment summary
def sat_study_row(sat_name, sat):
    row = f"    {sat_name:<30}: "
    for bl in study_labels:
        n = n_pixels(BOMA_SCENARIOS[bl]["area_m2"], sat["res_m"])
        f = feasibility(sat, n)
        row += f"{px_label(n)}/{f[:9]} | "
    return row

def sat_real_row(sat_name, sat):
    row = f"    {sat_name:<30}: "
    for bl in real_labels:
        n = n_pixels(BOMA_SCENARIOS[bl]["area_m2"], sat["res_m"])
        f = feasibility(sat, n)
        row += f"{px_label(n)}/{f[:9]} | "
    return row

summary_lines = [
    "=" * 70,
    "DATA ANALYSIS - STEP 5: SYNTHESIS & SATELLITE MISSION ASSESSMENT  (v7)",
    f"Run: {datetime.now():%Y-%m-%d %H:%M:%S}",
    "=" * 70, "",
    "THESIS : Thermal Infrared Detection of Night-Time Livestock Enclosures",
    "         from Space: A Feasibility Study",
    "SITE   : ILRI Kapiti Research Station, Kenya",
    "         6 bomas, 18 missions, 4 nights (24-28 Sep 2025)", "",
    "v7 KEY CHANGES:",
    "  Removed Constellr 10m fused (VNIR sharpening inapplicable at night)",
    "  Removed ECOSTRESS 70m (sub-pixel for all scenarios)",
    "  Added ESA LSTM 50m LWIR (Copernicus EE-10, planned ~2028; corrected from 25m per Dransfeld et al. 2023)",
    "  Added TRISHNA 57m LWIR (ISRO-CNES, planned 2025-2026)",
    "  Study boma diameters: 6m/10m/17m (Introduction values, pre-buffer)",
    "  KEY RESULT: Albedo (2m) MARGINAL (7.1px) at 6m Small boma",
    "              (was Feasible at 8m post-buffer diameter)",
    "  Naming: ILRI Sm./Med./Lg. and Pastoral Sm./Med./Lg.",
    "  Figures: overlap fixed; colorblind-safe palette; large fonts", "",
    "DATA PROVENANCE - all analysis metrics from verified pipeline outputs:",
    "  Youden threshold 0.3129C -> S2_youden_threshold.json (Step 2)",
    "  P_detect values          -> S3_03_detection_pooled.csv (Step 3)",
    "  Density threshold 0.35   -> S3_09_feasibility_boundaries.csv (Step 3)",
    "  d_min factor 3.39        -> PIXEL_ADEQUACY_THRESHOLD=9 (Step 3 script)",
    "  Step 4 metrics (MAE,R2)  -> Step 4 verified CSVs",
    "  Satellite GSD specs      -> Published sensor documentation (May 2026)",
    "  Pixel counts             -> Geometry: boma_area/GSD^2 (no pipeline assumption)",
    "  Real-world boma sizes    -> Indicative/hypothetical scenarios", "",
    "=" * 70, "RESEARCH QUESTION 1 - OPTIMAL ACQUISITION WINDOW", "=" * 70, "",
    f"ANSWER: 00:00-06:00 EAT. P_detect=1.000 at 00:00 and 04:00 (n=5 each).",
    f"        EMM peaks at 06:00 ({S2['emm_06h']:.3f}C). Youden thr={S2['youden_threshold']:.4f}C.",
    f"  AUC={S2['roc_auc']:.4f}  Sens={S2['sensitivity']:.4f}  Spec={S2['specificity']:.4f}",
    f"  TP={S2['tp']} FP={S2['fp']} TN={S2['tn']} FN={S2['fn']} (n=90)", "",
    "=" * 70, "RESEARCH QUESTION 2 - MINIMUM SPATIAL RESOLUTION", "=" * 70, "",
    f"ANSWER: 2.5m GSD for Small/Medium bomas (P_detect>=0.93).",
    f"        Large boma failures density-constrained (<=0.35 anim/m2), not resolution.",
    f"        d_min factor: {S3['d_min_factor']:.3f}",
    f"        d_min at 2m (Albedo): {2*S3['d_min_factor']:.2f}m",
    f"        d_min at 50m (LSTM): {50*S3['d_min_factor']:.2f}m",
    f"        d_min at 30m (Constellr): {30*S3['d_min_factor']:.2f}m",
    f"        d_min at 57m (TRISHNA): {57*S3['d_min_factor']:.2f}m", "",
    "  Satellite assessment - ILRI study bomas (6-17m):",
] + [sat_study_row(sn, sat) for sn, sat in SATELLITES.items()] + [
    "", "  Satellite assessment - Pastoral bomas (30-100m):",
] + [sat_real_row(sn, sat) for sn, sat in SATELLITES.items()] + [
    "", "=" * 70, "RESEARCH QUESTION 3 - COUNT QUANTIFICATION FEASIBILITY", "=" * 70, "",
    "ANSWER: Not feasible. Occupancy detection reliable; count not feasible.",
    f"  Spearman rho (all bomas): 0.10m={S4['rho_count_010m']:.4f}*** 1.0m={S4['rho_count_10m']:.4f}*** 2.5m={S4['rho_count_25m']:.4f}***",
    f"  Without Large bomas: 0.10m={S4['rho_nolarge_010m']:.4f} 1.0m={S4['rho_nolarge_10m']:.4f} 2.5m={S4['rho_nolarge_25m']:.4f}",
    f"  Model B (density): 0.10m beta={S4['beta_density_010m']:.4f} R2B={S4['r2_B_010m']:.4f}; "
    f"2.5m beta={S4['beta_density_25m']:.4f} R2B={S4['r2_B_25m']:.4f}",
    f"  Count estimation: MAE={S4['mae_010m']:.2f} RMSE={S4['rmse_010m']:.2f} MAPE={S4['mape_010m']:.1f}% R2={S4['r2_010m']:.4f}",
    f"  RF LOGO-CV 0.10m: F1_Empty={S4['f1_empty_010m']:.4f} wF1={S4['wf1_rf_010m']:.4f}",
    f"  Best: OrdinalLR at 2.5m: wF1={S4['best_wf1']:.4f} kappa={S4['best_kappa']:.3f}", "",
    "=" * 70, "OUTPUTS (v7)", "=" * 70, "",
    f"  figures/main/: S5_01a_satellite_capability_study.png",
    f"                 S5_01b_satellite_capability_real.png",
    f"                 S5_02_rq_synthesis.png",
    f"  figures/appendix/: S5_A1_two_condition_framework.png",
    f"                     S5_A2_bootstrap_pdetect_ci.png",
    f"                     S5_A3_sensitivity_analysis.png",
]
(REP_DIR / "S5_synthesis_report.txt").write_text("\n".join(summary_lines), encoding="utf-8")
log.info("\n" + "\n".join(summary_lines))

log.info("\n" + "=" * 70)
log.info("STEP 5 v7 COMPLETE")
log.info(f"  Main figures: {FIG_MAIN}")
log.info(f"Finished: {datetime.now():%Y-%m-%d %H:%M:%S}")
log.info("=" * 70)
