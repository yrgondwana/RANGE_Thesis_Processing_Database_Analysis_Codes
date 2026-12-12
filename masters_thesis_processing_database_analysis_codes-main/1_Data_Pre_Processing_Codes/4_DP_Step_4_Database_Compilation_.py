#!/usr/bin/env python3
"""
Step 4: Thermal Contrast Extraction & Database Compilation

Reads 216,018 rasters (216,000 downsampled + 18 native 0.10m baselines), extracts
zonal temperature statistics for all 6 bomas and their ring backgrounds per raster,
computes 9 thermal contrast metrics, and joins ground truth and environmental metadata.
Output is a single analysis-ready CSV of ~1,296,108 records x 60 columns.

Corrections over original:
  1.  Master lookup keyed on 'flight' column - matches orthomosaic filenames directly,
      no date/time parsing. Night taken from 'Night' column.
  2.  All 9 environmental columns included (added: precipitation, atmosphericpressure,
      radiation, winddirection, window_start, window_end).
  3.  data_quality_flag marks rain-affected missions for sensitivity filtering.
  4.  Mission 5 (not flown) excluded automatically - no files exist for it.
  5.  Night 4 two-empty-boma case (Boma 1 and Boma 6 = 0) handled correctly.
  6.  Boma size assignments confirmed: 1 & 2=Large, 3 &4 =Medium, 5 & 6=Small.
  7.  Contrast ratio: dT_mean / bg_mean (was incorrectly boma_mean / bg_mean).
  8.  delta_T_max: boma_max - bg_mean (was incorrectly boma_max - bg_max).
  9.  Sample std (ddof=1) throughout.
  10. Shapefiles loaded once before the parallel loop - not per raster.
  11. ProcessPoolExecutor for true CPU parallelism across 16 workers.
"""

from __future__ import annotations
import csv, logging, re, time, json
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
import pandas as pd


# LOGGING

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# PATHS

# downsampled rasters from Step 3
downsampled_dir = Path(r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP\2_Downsampled_Rasters_v2")

# cleaned native orthomosaics from Step 1 (0.10m baseline)
native_dir = Path(r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP\1_Cleaned_Thermal_Orthomosaics")

# boma ROI and ring background shapefiles
boma_shp_path   = r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP\3_Vector_Files\0_Boma_ROI_1m_Buffers\Boma_ROI_with_1m_Buffer.shp"
ring49_shp_path = r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP\3_Vector_Files\1_Local_Background_49m_Ring\Local_Background_49m.shp"
ring98_shp_path = r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP\3_Vector_Files\2_Local_Background_98m_Ring\Local_Background_98m.shp"

# Step 2 output - native global background lookup
bgcsv_path = r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP\1_Cleaned_Thermal_Orthomosaics\background_metrics_per_boma_ALL.csv"

# ground truth animal counts and environmental metadata
mastercsv_path = r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP\Boma_master_18missions.csv"

# output analysis database
outcsv_path = Path(r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP\4_Thermal_Contrast_Database\ThermalContrastDatabase_Complete_v2.csv")
outcsv_path.parent.mkdir(parents=True, exist_ok=True)

N_WORKERS               = 16
INSUFFICIENT_MIN_PIXELS = 3
NODATA_VALUE            = -10000.0

#  DATA QUALITY FLAGS 
# Flags derived from field notes in Boma_master_18missions.csv.
# Mission 5 (not flown) is excluded upstream - no files exist for it.
# Mission 6  (1_2025-09-25_22_00): partially_rain - "Partially rain, started later"
# Mission 9  (0_2025-09-26_18_00): rain_during_flight - "Rain at start and throughout"
# Mission 10 (1_2025-09-26_20_00): rain_during_flight - "Slight rain continues"
#                                    + reduced spatial coverage (~75% of study area)

DATA_QUALITY_FLAGS = {
    "1_2025-09-25_22_00_OP_GEOREF_clean":  "partially_rain",
    "0_2025-09-26_18_00_OP_GEOREF_clean":  "rain_during_flight",
    "1_2025-09-26_20_00_OP_GEOREF_clean":  "rain_during_flight_reduced_coverage",
}
# all other missions are "good"


# AVAILABLE RESOLUTIONS 

AVAILABLE_RESOLUTIONS = {
    1.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 50.0, 60.0, 75.0, 100.0
}


# MASTER LOOKUP 

def load_master_lookup(mastercsv_path: str) -> dict:
    """
    Load ground truth and environmental metadata, keyed by 'flight' column.
    The flight key matches orthomosaic stems directly - no filename parsing needed.
    Night comes from the 'Night' column. Mission 5 (n_Thermal=0) is skipped.
    """
    lookup = {}

    def safe_float(val, default=np.nan):
        try:
            v = float(val)
            return v if np.isfinite(v) else default
        except (ValueError, TypeError):
            return default

    def safe_int(val, default=None):
        try:
            return int(float(val))
        except (ValueError, TypeError):
            return default

    with open(mastercsv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):

            # skip mission 5 - not flown
            if row.get("n_Thermal", "").strip() == "0":
                log.info(f"  Skipping not-flown mission: {row['flight']} "
                         f"(n_Thermal=0, Notes: {row.get('Notes','')})")
                continue

            flight_key = row["flight"].strip()

            # animal counts per boma (0 = empty/control)
            boma_counts = {}
            for b in range(1, 7):
                boma_counts[f"boma_{b}"] = safe_int(row.get(f"boma_{b}", ""), default=None)

            lookup[flight_key] = {
                # identity
                "mission_number": safe_int(row.get("mission", "")),
                "night":          safe_int(row.get("Night", "")),
                "date":           row.get("Date", "").strip(),
                "time":           row.get("Time", "").strip(),
                "window_start":   row.get("window_start", "").strip(),
                "window_end":     row.get("window_end", "").strip(),

                # flight metadata
                "altitude_m":     safe_float(row.get("Altitude", "")),
                "gsd_cm":         safe_float(row.get("GSD", "")),
                "n_thermal":      safe_int(row.get("n_Thermal", "")),
                "notes":          row.get("Notes", "").strip(),

                # animal counts
                **boma_counts,

                # environmental metadata
                "precipitation_mm":       safe_float(row.get("precipitation (mm)", "")),
                "atmosphericpressure_kPa": safe_float(row.get("atmosphericpressure (kPa)", "")),
                "radiation_Wm2":          safe_float(row.get("radiation (W/m2)", "")),
                "relativehumidity":       safe_float(row.get("relativehumidity (-)", "")),
                "temperature_C":          safe_float(row.get("temperature (degrees Celsius)", "")),
                "winddirection_deg":      safe_float(row.get("winddirection (degrees)", "")),
                "windgusts_ms":           safe_float(row.get("windgusts (m/s)", "")),
                "windspeed_ms":           safe_float(row.get("windspeed (m/s)", "")),
            }

    log.info(f"Master lookup loaded: {len(lookup)} missions "
             f"(1 not-flown mission excluded)")
    return lookup


#  BACKGROUND LOOKUP 

def load_background_lookup(bgcsv_path: str) -> dict:
    """
    Native global background median per (flight_stem, boma_id), from Step 2 output.
    This value is invariant across the 1,000 offset realisations for the same mission.
    """
    lookup = {}
    with open(bgcsv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            # strip .tif to get the flight stem key
            fname = row["file"].strip()
            stem  = fname.replace(".tif", "")
            bid   = int(row["boma_id"])
            try:
                lookup[(stem, bid)] = float(row["T_bg_global_median"])
            except (ValueError, KeyError):
                lookup[(stem, bid)] = np.nan
    log.info(f"Background lookup loaded: {len(lookup)} entries")
    return lookup


# BOMA METADATA 

def boma_size_category(boma_id: int) -> str:
    """Boma size: 1&2=Large, 3&4=Medium, 5&6=Small."""
    if boma_id in (1, 2): return "Large"
    if boma_id in (3, 4): return "Medium"
    if boma_id in (5, 6): return "Small"
    return "Unknown"


def load_boma_areas(boma_shp_path: str) -> dict:
    """Boma polygon areas in m2, keyed by boma_id."""
    gdf = gpd.read_file(boma_shp_path)
    areas = {}
    for _, row in gdf.iterrows():
        try:
            bid  = int(str(row["boma_id"]))
            areas[bid] = float(row.geometry.area)
        except (ValueError, TypeError):
            pass
    return areas



def density_category(animal_count, density=None) -> str:
    """
    Count-based density categories (thresholds from EDA 33rd/66th percentiles, n=73).
    Raw headcount used rather than animals/m2 - boma area estimates carry geometric uncertainty.
      Empty:  0 animals
      Low:    1-40 animals
      Medium: 41-70 animals
      High:   >70 animals
    """
    if animal_count is None:
        return "Unknown"
    try:
        count = int(float(animal_count))
    except (ValueError, TypeError):
        return "Unknown"
    
    if count == 0:    return "Empty"
    if count <= 40:   return "Low"
    if count <= 70:   return "Medium"
    return "High"




# RING SHAPEFILES 
def load_background_rings_dict(ring49_shp: str, ring98_shp: str):
    """Ring shapefiles as {boma_id: geometry} dicts. boma_id cast to int (string in shapefile)."""
    def to_dict(shp_path):
        d = {}
        gdf = gpd.read_file(shp_path)
        for _, row in gdf.iterrows():
            try:
                bid  = int(str(row["boma_id"]))
                geom = row.geometry
                if geom is None or geom.is_empty:
                    continue
                d[bid] = d[bid].union(geom) if bid in d else geom
            except (ValueError, TypeError):
                pass
        return d
    return to_dict(ring49_shp), to_dict(ring98_shp)


#  ROI STATISTICS 

def polygon_mask(geom, src) -> np.ndarray:
    """
    Rasterize a polygon with centroid-based pixel inclusion (all_touched=False).
    Consistent with Steps 1 and 2 throughout the pipeline.
    """
    if geom is None or geom.is_empty:
        return np.zeros((src.height, src.width), dtype=bool)
    mask = rasterize(
        shapes=[(geom, 1)],
        out_shape=(src.height, src.width),
        transform=src.transform,
        fill=0,
        all_touched=False,
        dtype="uint8",
    )
    return mask.astype(bool)


def roi_stats(arr: np.ndarray, mask: np.ndarray, nodata: float) -> dict:
    """Zonal stats for pixels inside mask: mean, max, min, median, std (ddof=1), p95, count."""
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= (arr != nodata)
    vals = arr[valid & mask]
    n = vals.size

    if n == 0:
        return dict(mean=np.nan, max=np.nan, min=np.nan,
                    median=np.nan, std=np.nan, p95=np.nan, count=0)
    return dict(
        mean   = float(np.mean(vals)),
        max    = float(np.max(vals)),
        min    = float(np.min(vals)),
        median = float(np.median(vals)),
        std    = float(np.std(vals, ddof=1)),
        p95    = float(np.percentile(vals, 95)),
        count  = int(n),
    )


# RASTER INVENTORY 

def inventory_rasters(downsampled_dir: Path, native_dir: Path):
    """
    Yield (raster_path, flight_stem, resolution_m, offset_id) for all 216,018 rasters.
    Native: resolution_m=0.10, offset_id=-1. Downsampled: parsed from folder/filename.
    Mission 5 excluded automatically - no files exist for it.
    """
    # native 0.10m baselines
    if native_dir and native_dir.is_dir():
        for f in sorted(native_dir.glob("*_OP_GEOREF_clean.tif")):
            flight_stem = f.stem  # e.g. '0_2025-09-24_18_00_OP_GEOREF_clean'
            yield f, flight_stem, 0.10, -1

    # downsampled rasters
    if downsampled_dir and downsampled_dir.is_dir():
        for f in sorted(downsampled_dir.rglob("*.tif")):
            parent = f.parent.name   # e.g. 'res10m'
            res_match = re.match(r"res(\d+(?:p\d+)?)m", parent)
            if not res_match:
                continue
            res_str = res_match.group(1).replace("p", ".")
            res_m   = float(res_str)
            if res_m not in AVAILABLE_RESOLUTIONS:
                continue

            # offset index from filename
            off_match = re.search(r"offset(\d+)", f.stem)
            offset_id = int(off_match.group(1)) if off_match else -1

            # flight stem from grandparent folder: downsampled_dir/flight_stem/res_label/file.tif
            flight_stem = f.parent.parent.name

            yield f, flight_stem, res_m, offset_id


# CORE PROCESSING

def process_one_raster(
    raster_path: Path,
    resolution_m: float,
    offset_id: int,
    flight_stem: str,
    gdf_boma,
    ring49_dict: dict,
    ring98_dict: dict,
    bg_lookup_native: dict,
    master_lookup: dict,
    boma_areas: dict,
) -> list[dict]:
    """Extract thermal contrast metrics for all 6 bomas from one raster. Returns up to 6 records."""
    records = []

    # mission metadata
    meta = master_lookup.get(flight_stem, {})
    if not meta:
        # not in master lookup - skip (catches any stray mission 5 files)
        return records

    with rasterio.open(raster_path) as src:
        arr    = src.read(1).astype(np.float32)
        nodata = src.profile.get("nodata", NODATA_VALUE)

        for _, brow in gdf_boma.iterrows():
            try:
                bid = int(str(brow["boma_id"]))
            except (ValueError, TypeError):
                continue

            # boma temperature stats
            boma_stats = roi_stats(arr, polygon_mask(brow.geometry, src), nodata)

            # ring background stats
            ring49_geom = ring49_dict.get(bid)
            ring98_geom = ring98_dict.get(bid)

            ring49_mask_arr = polygon_mask(ring49_geom, src) if ring49_geom else \
                              np.zeros((src.height, src.width), bool)
            ring98_mask_arr = polygon_mask(ring98_geom, src) if ring98_geom else \
                              np.zeros((src.height, src.width), bool)

            bg49 = roi_stats(arr, ring49_mask_arr, nodata)
            bg98 = roi_stats(arr, ring98_mask_arr, nodata)

            # native global background - invariant across offsets for this mission
            T_bg_global = bg_lookup_native.get((flight_stem, bid), np.nan)

            # thermal contrast metrics
            T_boma = boma_stats["mean"]
            T_max  = boma_stats["max"]

            # delta_T_mean: three background references
            dT_49m   = (T_boma - bg49["mean"]) if (np.isfinite(T_boma) and np.isfinite(bg49["mean"])) else np.nan
            dT_98m   = (T_boma - bg98["mean"]) if (np.isfinite(T_boma) and np.isfinite(bg98["mean"])) else np.nan
            dT_global = (T_boma - T_bg_global) if (np.isfinite(T_boma) and np.isfinite(T_bg_global)) else np.nan

            # delta_T_max: boma_max - bg_mean (corrected from boma_max - bg_max)
            dT_max_49m = (T_max - bg49["mean"]) if (np.isfinite(T_max) and np.isfinite(bg49["mean"])) else np.nan
            dT_max_98m = (T_max - bg98["mean"]) if (np.isfinite(T_max) and np.isfinite(bg98["mean"])) else np.nan

            # SNR: delta_T_mean / bg_std
            SNR_49m = (dT_49m / bg49["std"]) if (np.isfinite(dT_49m) and np.isfinite(bg49["std"]) and bg49["std"] > 0) else np.nan
            SNR_98m = (dT_98m / bg98["std"]) if (np.isfinite(dT_98m) and np.isfinite(bg98["std"]) and bg98["std"] > 0) else np.nan

            # contrast ratio: delta_T_mean / bg_mean (corrected from boma_mean / bg_mean)
            cr_49m = (dT_49m / bg49["mean"]) if (np.isfinite(dT_49m) and np.isfinite(bg49["mean"]) and bg49["mean"] != 0) else np.nan
            cr_98m = (dT_98m / bg98["mean"]) if (np.isfinite(dT_98m) and np.isfinite(bg98["mean"]) and bg98["mean"] != 0) else np.nan

            # flag records where boma or ring has fewer than 3 valid pixels
            insuf_49m = (boma_stats["count"] < INSUFFICIENT_MIN_PIXELS) or \
                        (bg49["count"] < INSUFFICIENT_MIN_PIXELS)
            insuf_98m = (boma_stats["count"] < INSUFFICIENT_MIN_PIXELS) or \
                        (bg98["count"] < INSUFFICIENT_MIN_PIXELS)

            # animal density and categorical labels
            barea        = boma_areas.get(bid, np.nan)
            animal_count = meta.get(f"boma_{bid}", None)

            if animal_count is not None and np.isfinite(barea) and barea > 0:
                density = animal_count / barea
            else:
                density = np.nan

            def rnd(v, d=4):
                return round(float(v), d) if (v is not None and np.isfinite(v)) else None

            # data quality flag for this mission
            dq_flag = DATA_QUALITY_FLAGS.get(flight_stem, "good")

            records.append({
                # identity
                "flight_stem":         flight_stem,
                "mission_number":      meta.get("mission_number"),
                "night":               meta.get("night"),
                "date":                meta.get("date"),
                "time_utc":            meta.get("time"),
                "window_start":        meta.get("window_start"),
                "window_end":          meta.get("window_end"),
                "boma_id":             bid,
                "spatial_resolution_m": resolution_m,
                "offset_id":           offset_id,
                "Thermal_Contrast_Type": "Baseline_0p10m" if resolution_m == 0.10 else "Downsampled",

                # boma temperature stats
                "T_mean_boma":   rnd(boma_stats["mean"]),
                "T_max_boma":    rnd(boma_stats["max"]),
                "T_min_boma":    rnd(boma_stats["min"]),
                "T_median_boma": rnd(boma_stats["median"]),
                "T_std_boma":    rnd(boma_stats["std"]),
                "T_p95_boma":    rnd(boma_stats["p95"]),
                "n_boma_pixels": boma_stats["count"],

                # 49m ring background
                "T_bg_49m_mean":   rnd(bg49["mean"]),
                "T_bg_49m_max":    rnd(bg49["max"]),
                "T_bg_49m_min":    rnd(bg49["min"]),
                "T_bg_49m_median": rnd(bg49["median"]),
                "T_bg_49m_std":    rnd(bg49["std"]),
                "T_bg_49m_p95":    rnd(bg49["p95"]),
                "n_bg_49m_pixels": bg49["count"],

                # 98m ring background
                "T_bg_98m_mean":   rnd(bg98["mean"]),
                "T_bg_98m_max":    rnd(bg98["max"]),
                "T_bg_98m_min":    rnd(bg98["min"]),
                "T_bg_98m_median": rnd(bg98["median"]),
                "T_bg_98m_std":    rnd(bg98["std"]),
                "T_bg_98m_p95":    rnd(bg98["p95"]),
                "n_bg_98m_pixels": bg98["count"],

                # global native background (Step 2)
                "T_bg_global_median_native": rnd(T_bg_global),

                # thermal contrast metrics
                # delta_T_mean: three background references
                "delta_T_mean_49m":    rnd(dT_49m),
                "delta_T_mean_98m":    rnd(dT_98m),
                "delta_T_mean_global": rnd(dT_global),

                # delta_T_max
                "delta_T_max_49m":     rnd(dT_max_49m),
                "delta_T_max_98m":     rnd(dT_max_98m),

                # SNR: delta_T_mean / bg_std
                "SNR_local_49m":       rnd(SNR_49m),
                "SNR_local_98m":       rnd(SNR_98m),

                # contrast ratio
                "contrast_ratio_49m":  rnd(cr_49m),
                "contrast_ratio_98m":  rnd(cr_98m),

                # insufficient sample flags
                "insufficient_sample_49m": insuf_49m,
                "insufficient_sample_98m": insuf_98m,

                # ground truth
                "animal_count":            animal_count,
                "boma_area_m2":            rnd(barea, 2),
                "animal_density_m2":       rnd(density, 6),
                "Boma_Size_Category":      boma_size_category(bid),
                "Animal_Density_Category": density_category(animal_count),

                # environmental metadata
                "temperature_C":           rnd(meta.get("temperature_C"), 3),
                "relativehumidity":        rnd(meta.get("relativehumidity"), 4),
                "windspeed_ms":            rnd(meta.get("windspeed_ms"), 3),
                "windgusts_ms":            rnd(meta.get("windgusts_ms"), 3),
                "winddirection_deg":       rnd(meta.get("winddirection_deg"), 2),
                "precipitation_mm":        rnd(meta.get("precipitation_mm"), 3),
                "atmosphericpressure_kPa": rnd(meta.get("atmosphericpressure_kPa"), 3),
                "radiation_Wm2":           rnd(meta.get("radiation_Wm2"), 2),
                "altitude_m":              rnd(meta.get("altitude_m"), 1),

                # data quality
                "data_quality_flag": dq_flag,
                "notes":             meta.get("notes", ""),
            })

    return records


# TASK RUNNER 

def run_task(task, gdf_boma, ring49_dict, ring98_dict,
             bg_lookup_native, master_lookup, boma_areas):
    raster_path, flight_stem, resolution_m, offset_id = task
    try:
        return process_one_raster(
            raster_path=raster_path,
            resolution_m=resolution_m,
            offset_id=offset_id,
            flight_stem=flight_stem,
            gdf_boma=gdf_boma,
            ring49_dict=ring49_dict,
            ring98_dict=ring98_dict,
            bg_lookup_native=bg_lookup_native,
            master_lookup=master_lookup,
            boma_areas=boma_areas,
        )
    except Exception as e:
        log.error(f"FAILED {raster_path.name}: {e}")
        return []


#  MAIN 

if __name__ == "__main__":

    log.info("=" * 60)
    log.info("STEP 4: THERMAL CONTRAST DATABASE COMPILATION")
    log.info("=" * 60)

    # load all lookups before the parallel loop
    log.info("Loading shapefiles and lookup tables ...")
    gdf_boma         = gpd.read_file(boma_shp_path)
    master_lookup    = load_master_lookup(mastercsv_path)
    bg_lookup_native = load_background_lookup(bgcsv_path)
    boma_areas       = load_boma_areas(boma_shp_path)
    ring49_dict, ring98_dict = load_background_rings_dict(
        ring49_shp_path, ring98_shp_path
    )

    log.info(f"  Master missions loaded  : {len(master_lookup)}")
    log.info(f"  Background entries      : {len(bg_lookup_native)}")
    log.info(f"  Boma areas loaded       : {len(boma_areas)}")
    log.info(f"  Ring49 bomas            : {len(ring49_dict)}")
    log.info(f"  Ring98 bomas            : {len(ring98_dict)}")

    # log data quality flags for audit
    log.info("\nData quality flags:")
    for stem, flag in DATA_QUALITY_FLAGS.items():
        log.info(f"  {stem}: {flag}")

    # build task list
    log.info("\nInventorying rasters ...")
    tasks = list(inventory_rasters(downsampled_dir, native_dir))
    log.info(f"  Total rasters to process: {len(tasks):,}")

    # sanity check: native vs downsampled counts
    native_count = sum(1 for t in tasks if t[2] == 0.10)
    down_count   = sum(1 for t in tasks if t[2] != 0.10)
    log.info(f"  Native (0.10m)          : {native_count}")
    log.info(f"  Downsampled             : {down_count:,}")
    expected_records = len(tasks) * 6
    log.info(f"  Expected records        : {expected_records:,} ({len(tasks):,} rasters × 6 bomas)")

    worker_fn = partial(
        run_task,
        gdf_boma=gdf_boma,
        ring49_dict=ring49_dict,
        ring98_dict=ring98_dict,
        bg_lookup_native=bg_lookup_native,
        master_lookup=master_lookup,
        boma_areas=boma_areas,
    )

    # parallel extraction
    all_records = []
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(worker_fn, task): task for task in tasks}
        for i, fut in enumerate(as_completed(futures), start=1):
            recs = fut.result()
            if recs:
                all_records.extend(recs)
            if i % 1000 == 0 or i == 1 or i == len(tasks):
                elapsed_h = (time.time() - t0) / 3600
                rate      = i / (time.time() - t0)
                eta_h     = (len(tasks) - i) / rate / 3600
                log.info(f"  {i:>7,}/{len(tasks):,} rasters | "
                         f"{elapsed_h:.2f}h elapsed | ETA {eta_h:.2f}h | "
                         f"{len(all_records):,} records")

    elapsed = time.time() - t0
    log.info(f"\nProcessing complete in {elapsed/3600:.2f} hours")
    log.info(f"Total records: {len(all_records):,}")

    # write output database
    if all_records:
        log.info("Writing database CSV ...")
        df = pd.DataFrame(all_records)
        df.to_csv(outcsv_path, index=False)
        log.info(f"  Database written to: {outcsv_path}")
        log.info(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

        # summary stats
        log.info("\n=== DATABASE SUMMARY ===")
        log.info(f"  Unique flight stems     : {df['flight_stem'].nunique()}")
        log.info(f"  Unique resolutions      : {sorted(df['spatial_resolution_m'].unique())}")
        log.info(f"  Nights                  : {sorted(df['night'].unique())}")
        log.info(f"  Boma IDs                : {sorted(df['boma_id'].unique())}")
        log.info(f"  Data quality flags      : {df['data_quality_flag'].value_counts().to_dict()}")
        log.info(f"  Insufficient 49m flags  : {df['insufficient_sample_49m'].sum():,}")
        log.info(f"  Insufficient 98m flags  : {df['insufficient_sample_98m'].sum():,}")
        log.info(f"  Records with 0 animals  : {(df['animal_count'] == 0).sum():,}")
        log.info(f"  Records with NaN animals: {df['animal_count'].isna().sum():,}")
    else:
        log.warning("No records produced — CSV not written.")

    log.info(f"  Animal_Density_Category : {df['Animal_Density_Category'].value_counts().to_dict()}")
