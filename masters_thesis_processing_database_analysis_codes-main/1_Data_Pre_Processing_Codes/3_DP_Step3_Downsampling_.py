#!/usr/bin/env python3
"""
Step 3: Spatial Resolution Downsampling with Randomised Grid Registration

Each cleaned orthomosaic is degraded to 12 coarser resolutions to simulate satellite
sensor sampling. At each resolution, 1,000 independent sub-pixel grid offsets sample
the full range of possible pixel-boma alignments a real satellite overpass might produce.

Bug fix over v1:
  fill_val was computed from np.nanmean(raw), but raw still contained the -10000.0 NoData
  sentinel. nanmean ignores NaN, not -10000.0, so fill_val was ~-2983 degrees C. The
  Gaussian kernel then smeared this into valid edge pixels, producing artefacts up to
  ~-4000 degrees C that worsened at coarser resolutions. Fix: NoData locations are
  converted to NaN in a working copy before nanmean, so fill_val is the actual scene mean.

Optimisations retained from v1:
  1. Gaussian filter computed once per (mosaic x resolution), reused across all 1,000 offsets.
  2. Block averaging via numpy reshape - no Python loops.
  3. Geotransform origin from integer start_col/start_row.
  4. float32 throughout.
  5. Resume-safe: existing output files are skipped.
"""

from pathlib import Path
import time
import json

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter
from concurrent.futures import ProcessPoolExecutor, as_completed


# MAIN INPUTS

INPUT_DIR = Path(
    r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP\1_Cleaned_Thermal_Orthomosaics"
)
OUTPUT_DIR = Path(
    r"\\WIN880\Data\Personal\GondwanaYR\Codes_Thesis\1_All_Final_DP\2_Downsampled_Rasters_v2"
)

FILE_PATTERN = "*_clean.tif"
NATIVE_RES   = 0.10

TARGET_RESOLUTIONS = [
    1.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 50.0, 60.0, 75.0, 100.0
]

N_OFFSETS            = 1000
NODATA_VALUE         = -10000.0
MAX_PARALLEL_MOSAICS = 20   # tuned to available CPU cores (ran on NRS department's server, which had 64 cores, thus to be adjusted accordingly)


#  HELPERS

def resolution_label(res: float) -> str:
    if res == int(res):
        return f"res{int(res)}m"
    return f"res{str(res).replace('.', 'p')}m"


def gaussian_sigma(target_res: float, native_res: float) -> float:
    """sigma in native pixels = FWHM / 2.355; FWHM = target_res / native_res."""
    return (target_res / native_res) / 2.355


def block_average_vectorized(
    filtered: np.ndarray,
    start_row: int,
    start_col: int,
    block_size: int,
) -> np.ndarray:
    """
    Block-average a filtered array at the given offset and block size.
    NaN-aware: output pixel is NaN only when every native pixel in the block is NaN.
    Implemented via numpy reshape - roughly 500-1000x faster than a Python loop.
    Returns float32 array of shape (nrows_out, ncols_out).
    """
    nrows_in, ncols_in = filtered.shape
    nrows_out = (nrows_in - start_row) // block_size
    ncols_out = (ncols_in - start_col) // block_size

    if nrows_out < 1 or ncols_out < 1:
        return None

    trunc = filtered[
        start_row : start_row + nrows_out * block_size,
        start_col : start_col + ncols_out * block_size,
    ]

    valid_mask = ~np.isnan(trunc)
    filled     = np.where(valid_mask, trunc, 0.0)

    shape4 = (nrows_out, block_size, ncols_out, block_size)
    block_sums   = filled.reshape(shape4).sum(axis=(1, 3))
    block_counts = valid_mask.reshape(shape4).sum(axis=(1, 3))

    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(block_counts > 0, block_sums / block_counts, np.nan)

    return out.astype(np.float32)


def save_raster(arr: np.ndarray, transform, crs, out_path: Path, nodata_value: float):
    """Write a single-band float32 GeoTIFF with deflate compression and 256x256 tiling."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr_out = arr.copy()
    arr_out[np.isnan(arr_out)] = nodata_value
    profile = {
        "driver":    "GTiff",
        "dtype":     "float32",
        "width":     arr_out.shape[1],
        "height":    arr_out.shape[0],
        "count":     1,
        "crs":       crs,
        "transform": transform,
        "nodata":    nodata_value,
        "compress":  "deflate",
        "predictor": 2,
        "tiled":     True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr_out, 1)


# CORE FUNCTION

def process_one_mosaic(t_idx: int, t_path: Path, total_files: int):
    """
    Downsample one orthomosaic to all target resolutions.

    The Gaussian filter runs once per resolution; all 1,000 offset block-averages
    then reuse that filtered array. Only the cheap numpy reshape varies per offset.
    """
    mission_id     = t_path.stem
    mosaic_summary = []

    print(f"\n[{t_idx+1}/{total_files}] Loading {t_path.name} ...")

    with rasterio.open(t_path) as src:
        raw = src.read(1).astype(np.float32)
        src_transform = src.transform
        src_crs       = src.crs
        orig_x = src_transform.c   # top-left X coordinate
        orig_y = src_transform.f   # top-left Y coordinate

    # NoData mask: sentinel values and non-finite pixels
    nodata_mask = (raw == NODATA_VALUE) | (~np.isfinite(raw))

    # nanmean ignores NaN but not -10000.0, so convert NoData to NaN first
    raw_for_mean = raw.copy()
    raw_for_mean[nodata_mask] = np.nan
    fill_val = float(np.nanmean(raw_for_mean)) if np.any(~nodata_mask) else 0.0

    for res in TARGET_RESOLUTIONS:
        res_label  = resolution_label(res)
        sigma      = gaussian_sigma(res, NATIVE_RES)
        block_size = int(round(res / NATIVE_RES))
        out_folder = OUTPUT_DIR / mission_id / res_label

        # filter computed once; all 1,000 offsets reuse this array
        arr_filled = raw.copy()
        arr_filled[nodata_mask] = fill_val   # valid-pixel scene mean

        print(f"  [{res}m] Gaussian filter (sigma={sigma:.2f} px) ...", flush=True)
        t_filt = time.time()
        filtered = gaussian_filter(
            arr_filled.astype(np.float64), sigma=sigma, mode="reflect"
        ).astype(np.float32)
        filtered[nodata_mask] = np.nan
        print(f"  [{res}m] Filter done in {time.time()-t_filt:.1f} s", flush=True)

        # seed derived from mission and resolution - offsets are reproducible across runs
        seed = hash((mission_id, res)) % (2**32)
        rng  = np.random.RandomState(seed)
        offsets_x = rng.uniform(0, res, size=N_OFFSETS)
        offsets_y = rng.uniform(0, res, size=N_OFFSETS)

        res_start = time.time()
        count = 0

        for k in range(N_OFFSETS):
            out_name = f"{mission_id}_{res_label}_offset{k:04d}.tif"
            out_path = out_folder / out_name

            if out_path.exists():
                count += 1
                continue

            start_col = int(np.floor(offsets_x[k] / NATIVE_RES))
            start_row = int(np.floor(offsets_y[k] / NATIVE_RES))

            out = block_average_vectorized(filtered, start_row, start_col, block_size)
            if out is None:
                continue

            new_origin_x = orig_x + start_col * NATIVE_RES
            new_origin_y = orig_y - start_row * NATIVE_RES
            out_transform = from_origin(new_origin_x, new_origin_y, res, res)

            save_raster(out, out_transform, src_crs, out_path, NODATA_VALUE)
            count += 1

        elapsed = time.time() - res_start
        print(f"  [{res}m] {count}/{N_OFFSETS} rasters written in {elapsed:.1f} s")

        mosaic_summary.append({
            "mission":      mission_id,
            "resolution_m": res,
            "sigma_px":     round(sigma, 3),
            "n_offsets":    count,
            "folder":       str(out_folder),
        })

    return mosaic_summary


# MAIN

if __name__ == "__main__":
    thermal_files = sorted(INPUT_DIR.glob(FILE_PATTERN))
    total = len(thermal_files)
    total_rasters = total * len(TARGET_RESOLUTIONS) * N_OFFSETS
    print(f"Found {total} mosaics | {len(TARGET_RESOLUTIONS)} resolutions | "
          f"{N_OFFSETS} offsets -> {total_rasters:,} rasters total")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    global_start = time.time()

    with ProcessPoolExecutor(max_workers=MAX_PARALLEL_MOSAICS) as pool:
        futures = {
            pool.submit(process_one_mosaic, idx, p, total): p
            for idx, p in enumerate(thermal_files)
        }
        for fut in as_completed(futures):
            t_path = futures[fut]
            try:
                summary.extend(fut.result())
            except Exception as exc:
                print(f"FAILED {t_path.name}: {exc}")

    summary_path = OUTPUT_DIR / "processing_summary_optimized_v2.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    total_elapsed = time.time() - global_start
    print(f"\nDone! Total time: {total_elapsed/3600:.2f} hours")
    print(f"Summary saved to: {summary_path}")
