"""
nisar_ts_utils.py
-----------------
Helper functions for preprocessing, geocoding, clipping, and visualizing
NISAR L2 GCOV (.h5) time-series data for workshop and cookbook workflows.
"""

from pathlib import Path
import re
from datetime import datetime
import numpy as np
import pandas as pd
import h5py
from osgeo import gdal
import rasterio
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from rasterio.warp import reproject, Resampling
from shapely import wkt
from shapely.ops import transform as shapely_transform
from pyproj import Transformer
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import ipywidgets as widgets
from IPython.display import display, clear_output

gdal.UseExceptions()


# ==============================================================================
# 1. METADATA & FILENAME PARSING
# ==============================================================================


def date_from_filename(filepath: str | Path) -> datetime:
    """Extract acquisition start date from a NISAR GCOV filename."""
    fname = Path(filepath).name
    match = re.search(r"_(\d{8}T\d{6})_", fname)
    if match:
        return datetime.strptime(match.group(1), "%Y%m%dT%H%M%S")
    raise ValueError(f"Could not parse acquisition timestamp from: {fname}")


def parse_nisar_metadata(h5_files: list[str | Path]) -> pd.DataFrame:
    """Build a sorted DataFrame of local NISAR GCOV .h5 files with orbit/CRID metadata."""
    records = []
    for f in h5_files:
        p = Path(f)
        parts = p.stem.split("_")
        records.append(
            {
                "Dates": date_from_filename(p),
                "FILENAME": p.stem,
                "PATH": p,
                "CYCLE": parts[4] if len(parts) > 4 else None,
                "TRACK": parts[5] if len(parts) > 5 else None,
                "ORBIT": parts[6]
                if len(parts) > 6
                else None,  # 'A' (Ascending) or 'D' (Descending)
                "POL_MODE": parts[9] if len(parts) > 9 else None,  # e.g., DHDH, DVNA
                "CRID": parts[13] if len(parts) > 13 else None,  # e.g., P05023
            }
        )
    df = pd.DataFrame(records).sort_values("Dates").reset_index(drop=True)
    return df


# ==============================================================================
# 2. GDAL GEOCODING CHECK (ILLUSTRATING RAW HDF5 SUBDATASET BEHAVIOR)
# ==============================================================================

def inspect_gcov_with_gdal(h5_path: str | Path, pol: str = "HHHH") -> dict:
    """
    Attempt to open a NISAR GCOV subdataset directly with GDAL to demonstrate
    why preprocessing is required: either GDAL lacks the HDF5 driver plugin or
    the raw HDF5 raster array has no attached CRS/GeoTransform without explicitly
    reading xCoordinates, yCoordinates, and projection from the HDF5 grid group.
    """
    h5_path = Path(h5_path).resolve()
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found on disk: {h5_path}")

    subdataset_uri = f'HDF5:"{h5_path}":/science/LSAR/GCOV/grids/frequencyA/{pol}'

    try:
        # 1. Query exact GDAL subdataset URI from the HDF5 container
        root_ds = gdal.Open(str(h5_path), gdal.GA_ReadOnly)
        if root_ds is not None:
            for uri, _desc in root_ds.GetSubDatasets():
                if uri.endswith(f"/{pol}"):
                    subdataset_uri = uri
                    break
            root_ds = None

        # 2. Open the subdataset to inspect projection and geotransform
        ds = gdal.Open(subdataset_uri, gdal.GA_ReadOnly)
        proj = ds.GetProjection()
        gt = ds.GetGeoTransform(can_return_null=True)
        shape = (ds.RasterYSize, ds.RasterXSize)
        ds = None

        return {
            "subdataset": subdataset_uri,
            "shape": shape,
            "projection_wkt": proj if proj else "NONE (Empty Projection)",
            "geotransform": gt if gt is not None else "NONE (No GeoTransform)",
            "is_geocoded_by_default": bool(proj) and (gt is not None),
        }

    except RuntimeError as e:
        # Graceful fallback when GDAL HDF5 plugin (libgdal-hdf5) is not installed
        with h5py.File(h5_path, "r") as f:
            arr = f["science"]["LSAR"]["GCOV"]["grids"]["frequencyA"][pol]
            return {
                "subdataset": subdataset_uri,
                "shape": arr.shape,
                "gdal_status": "GDAL cannot open raw .h5 directly (install libgdal-hdf5 or preprocess via h5py)",
                "projection_wkt": "NONE (Not exposed to GDAL)",
                "geotransform": "NONE (Not exposed to GDAL)",
                "is_geocoded_by_default": False,
                "gdal_error": str(e),
            }

# ==============================================================================
# 3. PREPROCESSING: GEOCODING, QUALITY MASKING, & AOI CLIPPING
# ==============================================================================


def clip_and_geocode_gcov(
    h5_path: str | Path,
    aoi_wkt: str,
    out_dir: str | Path,
    pols: tuple[str, ...] = ("HHHH", "HVHV"),
    overwrite: bool = False,
) -> dict[str, Path]:
    """
    Read geolocation arrays (xCoordinates, yCoordinates, projection) from a NISAR GCOV .h5 file,
    subset to the provided WKT AOI (EPSG:4326), apply valid-pixel quality masks
    (mask > 0, numberOfLooks > 0, gamma0 > 0), and export geocoded GeoTIFFs (linear gamma0).
    """
    h5_path = Path(h5_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    aoi_geom = wkt.loads(aoi_wkt)
    saved_files = {}

    with h5py.File(h5_path, "r") as f:
        root_key = list(f.keys())[0]  # Typically 'science'
        grid = f[root_key]["LSAR"]["GCOV"]["grids"]["frequencyA"]

        # Extract geolocation metadata stored as separate datasets in GCOV
        ds_x = grid["xCoordinates"][()]
        ds_y = grid["yCoordinates"][()]
        ds_epsg = int(grid["projection"][()])

        height, width = len(ds_y), len(ds_x)
        dx = float(np.median(np.diff(ds_x)))
        dy = float(np.median(np.diff(ds_y)))

        # Construct Affine GeoTransform (pixel center to top-left corner shift)
        full_transform = rasterio.Affine(
            dx, 0.0, ds_x[0] - dx / 2.0, 0.0, dy, ds_y[0] - dy / 2.0
        )
        raster_bounds = rasterio.transform.array_bounds(height, width, full_transform)
        r_left, r_bottom, r_right, r_top = raster_bounds

        # Reproject AOI from WGS84 (EPSG:4326) to the GCOV UTM/Projected CRS
        transformer = Transformer.from_crs(
            "EPSG:4326", f"EPSG:{ds_epsg}", always_xy=True
        )
        aoi_proj = shapely_transform(transformer.transform, aoi_geom)
        a_left, a_bottom, a_right, a_top = aoi_proj.bounds

        # Check spatial overlap
        if (
            a_right <= r_left
            or a_left >= r_right
            or a_top <= r_bottom
            or a_bottom >= r_top
        ):
            print(f"[SKIP] AOI does not overlap {h5_path.name}")
            return {}

        # Compute pixel window indices
        x_min, x_max = max(a_left, r_left), min(a_right, r_right)
        y_min, y_max = max(a_bottom, r_bottom), min(a_top, r_top)

        col_start = max(0, min(int(np.floor((x_min - r_left) / abs(dx))), width))
        col_stop = max(0, min(int(np.ceil((x_max - r_left) / abs(dx))), width))
        row_start = max(0, min(int(np.floor((r_top - y_max) / abs(dy))), height))
        row_stop = max(0, min(int(np.ceil((r_top - y_min) / abs(dy))), height))

        win_w = col_stop - col_start
        win_h = row_stop - row_start
        if win_w <= 0 or win_h <= 0:
            print(f"[SKIP] Empty pixel window for {h5_path.name}")
            return {}

        win = Window(col_start, row_start, win_w, win_h)
        clipped_transform = window_transform(win, full_transform)

        out_meta = {
            "driver": "GTiff",
            "dtype": "float32",
            "nodata": np.nan,
            "width": win_w,
            "height": win_h,
            "count": 1,
            "crs": rasterio.CRS.from_epsg(ds_epsg),
            "transform": clipped_transform,
            "compress": "LZW",
        }

        # Read ancillary quality layers once for the AOI window
        mask_arr = grid["mask"][row_start:row_stop, col_start:col_stop]
        nlooks_arr = grid["numberOfLooks"][row_start:row_stop, col_start:col_stop]

        for pol in pols:
            if pol not in grid:
                print(f"[WARN] Polarization {pol} not found in {h5_path.name}")
                continue

            out_tif = out_dir / f"{h5_path.stem}_{pol}_CLIPPED.tif"
            if out_tif.exists() and not overwrite:
                saved_files[pol] = out_tif
                continue

            gamma0 = grid[pol][row_start:row_stop, col_start:col_stop].astype(
                np.float32
            )
            valid = (
                (mask_arr > 0)
                & np.isfinite(gamma0)
                & np.isfinite(nlooks_arr)
                & (nlooks_arr > 0)
                & (gamma0 > 0)
            )
            gamma0[~valid] = np.nan

            with rasterio.open(out_tif, "w", **out_meta) as dst:
                dst.write(gamma0, 1)

            saved_files[pol] = out_tif

    return saved_files


def align_rasters_to_grid(
    tif_paths: list[Path],
    target_res: float = 100.0,
    out_dir: str | Path | None = None,
) -> list[Path]:
    """
    Align and resample a stack of clipped GeoTIFFs to a common reference grid
    (using the first valid raster's extent and CRS at `target_res` meters) so all
    time steps share identical array dimensions and pixel coordinates.
    """
    if not tif_paths:
        return []

    out_dir = (
        Path(out_dir)
        if out_dir
        else tif_paths[0].parent / f"aligned_{int(target_res)}m"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Define common grid from first raster
    with rasterio.open(tif_paths[0]) as ref:
        dst_crs = ref.crs
        left, bottom, right, top = ref.bounds
        dst_width = max(1, int(np.ceil((right - left) / target_res)))
        dst_height = max(1, int(np.ceil((top - bottom) / target_res)))
        dst_transform = rasterio.Affine(target_res, 0.0, left, 0.0, -target_res, top)

    aligned_paths = []
    for src_path in tif_paths:
        dst_path = out_dir / f"{src_path.stem}_{int(target_res)}m.tif"
        if dst_path.exists():
            aligned_paths.append(dst_path)
            continue

        with rasterio.open(src_path) as src:
            src_data = src.read(1)
            dst_data = np.full((dst_height, dst_width), np.nan, dtype=np.float32)

            reproject(
                source=src_data,
                destination=dst_data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.average,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )

            profile = src.profile.copy()
            profile.update(
                {
                    "width": dst_width,
                    "height": dst_height,
                    "transform": dst_transform,
                    "crs": dst_crs,
                    "nodata": np.nan,
                    "compress": "LZW",
                }
            )
            with rasterio.open(dst_path, "w", **profile) as dst:
                dst.write(dst_data, 1)

        aligned_paths.append(dst_path)

    return aligned_paths


# ==============================================================================
# 4. BACKSCATTER CONVERSION & TIME-SERIES EXTRACTION
# ==============================================================================


def linear_to_db(gamma0_linear: np.ndarray) -> np.ndarray:
    """Convert linear gamma0 backscatter to decibels (dB)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(gamma0_linear)
        db[~np.isfinite(db)] = np.nan
    return db


def build_time_series_cube(
    dates: list[datetime],
    hh_paths: list[Path],
    hv_paths: list[Path],
) -> dict:
    """
    Load aligned HH and HV GeoTIFF stacks into 3D arrays (time, y, x) in dB,
    compute cross-pol ratio (HV/HH in dB) and Radar Vegetation Index (RVI),
    and return spatial summary statistics per acquisition date.
    """
    hh_stack, hv_stack = [], []
    ref_transform, ref_crs, ref_bounds = None, None, None

    for hh_p, hv_p in zip(hh_paths, hv_paths):
        with rasterio.open(hh_p) as src_hh, rasterio.open(hv_p) as src_hv:
            if ref_transform is None:
                ref_transform = src_hh.transform
                ref_crs = src_hh.crs
                ref_bounds = src_hh.bounds
            hh_lin = src_hh.read(1)
            hv_lin = src_hv.read(1)

            hh_stack.append(linear_to_db(hh_lin))
            hv_stack.append(linear_to_db(hv_lin))

    hh_cube = np.stack(hh_stack, axis=0)  # (T, H, W)
    hv_cube = np.stack(hv_stack, axis=0)  # (T, H, W)
    ratio_cube = hv_cube - hh_cube  # HV/HH ratio in dB

    # Dual-pol Radar Vegetation Index (RVI = 4 * HV / (HH + HV) in linear units)
    hh_lin_cube = np.power(10.0, hh_cube / 10.0)
    hv_lin_cube = np.power(10.0, hv_cube / 10.0)
    rvi_cube = (4.0 * hv_lin_cube) / (hh_lin_cube + hv_lin_cube)

    stats_df = (
        pd.DataFrame(
            {
                "Date": pd.to_datetime(dates),
                "HH_mean_dB": np.nanmean(hh_cube, axis=(1, 2)),
                "HH_std_dB": np.nanstd(hh_cube, axis=(1, 2)),
                "HV_mean_dB": np.nanmean(hv_cube, axis=(1, 2)),
                "HV_std_dB": np.nanstd(hv_cube, axis=(1, 2)),
                "HV_HH_ratio_dB": np.nanmean(ratio_cube, axis=(1, 2)),
                "RVI_mean": np.nanmean(rvi_cube, axis=(1, 2)),
            }
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )

    return {
        "dates": pd.to_datetime(dates),
        "hh_db": hh_cube,
        "hv_db": hv_cube,
        "ratio_db": ratio_cube,
        "rvi": rvi_cube,
        "stats": stats_df,
        "transform": ref_transform,
        "crs": ref_crs,
        "bounds": ref_bounds,
    }


# ==============================================================================
# 5. VISUALIZATION FUNCTIONS FOR WORKSHOP & COOKBOOK
# ==============================================================================


def plot_backscatter_timeseries(
    stats_df: pd.DataFrame, site_name: str, application: str
):
    """Plot AOI-averaged HH, HV, and HV/HH ratio time series with +/- 1 SD shading."""
    fig, axes = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    # Top panel: HH and HV backscatter (dB)
    ax1 = axes[0]
    ax1.plot(
        stats_df["Date"],
        stats_df["HH_mean_dB"],
        "o-",
        color="#1f77b4",
        lw=2,
        label="HH Backscatter (dB)",
    )
    ax1.fill_between(
        stats_df["Date"],
        stats_df["HH_mean_dB"] - stats_df["HH_std_dB"],
        stats_df["HH_mean_dB"] + stats_df["HH_std_dB"],
        color="#1f77b4",
        alpha=0.15,
    )

    ax1.plot(
        stats_df["Date"],
        stats_df["HV_mean_dB"],
        "s-",
        color="#2ca02c",
        lw=2,
        label="HV Backscatter (dB)",
    )
    ax1.fill_between(
        stats_df["Date"],
        stats_df["HV_mean_dB"] - stats_df["HV_std_dB"],
        stats_df["HV_mean_dB"] + stats_df["HV_std_dB"],
        color="#2ca02c",
        alpha=0.15,
    )
    ax1.set_ylabel("Gamma0 Backscatter (dB)", fontsize=11)
    ax1.set_title(
        f"NISAR L-Band Time Series — {site_name} ({application})",
        fontsize=13,
        fontweight="bold",
    )
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="best")

    # Bottom panel: Cross-pol ratio (HV - HH in dB) & RVI
    ax2 = axes[1]
    ax2.plot(
        stats_df["Date"],
        stats_df["HV_HH_ratio_dB"],
        "^-",
        color="#d62728",
        lw=1.8,
        label="HV/HH Ratio (dB)",
    )
    ax2.set_ylabel("HV - HH (dB)", color="#d62728", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.grid(True, linestyle="--", alpha=0.4)

    ax2_twin = ax2.twinx()
    ax2_twin.plot(
        stats_df["Date"],
        stats_df["RVI_mean"],
        "d--",
        color="#9467bd",
        lw=1.5,
        label="Dual-Pol RVI",
    )
    ax2_twin.set_ylabel("Radar Vegetation Index (RVI)", color="#9467bd", fontsize=11)
    ax2_twin.tick_params(axis="y", labelcolor="#9467bd")

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()


def plot_spatial_change_maps(
    cube_dict: dict, idx_before: int = 0, idx_after: int = -1, pol: str = "hv_db"
):
    """Compare Before vs. After spatial maps and compute dB difference (After - Before)."""
    cube = cube_dict[pol]
    dates = cube_dict["dates"]
    bounds = cube_dict["bounds"]  # (left, bottom, right, top)
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

    img_before = cube[idx_before]
    img_after = cube[idx_after]
    diff_img = img_after - img_before

    vmin, vmax = np.nanpercentile(cube, [2, 98])
    label = "HV (dB)" if pol == "hv_db" else "HH (dB)"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    im0 = axes[0].imshow(
        img_before, cmap="viridis", vmin=vmin, vmax=vmax, extent=extent
    )
    axes[0].set_title(f"Start: {dates[idx_before].strftime('%Y-%m-%d')}\n{label}")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(img_after, cmap="viridis", vmin=vmin, vmax=vmax, extent=extent)
    axes[1].set_title(f"End: {dates[idx_after].strftime('%Y-%m-%d')}\n{label}")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(diff_img, cmap="RdBu_r", vmin=-6, vmax=6, extent=extent)
    axes[2].set_title(f"Change (End - Start)\nDelta {label}")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xlabel("Easting (m)")
    axes[0].set_ylabel("Northing (m)")

    plt.tight_layout()
    plt.show()


def plot_false_color_composite(
    cube_dict: dict, idx_t1: int = 0, idx_t2: int = -1, pol: str = "hv_db"
):
    """
    Create a multi-temporal RGB change composite:
      - Red:   Time 1 (Before)
      - Green: Time 2 (After)
      - Blue:  Time 2 (After)
    Cyan highlights backscatter increase; Red highlights backscatter drop (e.g., flood/deforestation).
    """
    cube = cube_dict[pol]
    dates = cube_dict["dates"]
    bounds = cube_dict["bounds"]
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

    vmin, vmax = np.nanpercentile(cube, [2, 98])
    b1 = np.clip((cube[idx_t1] - vmin) / (vmax - vmin), 0, 1)
    b2 = np.clip((cube[idx_t2] - vmin) / (vmax - vmin), 0, 1)

    rgb = np.dstack([b1, b2, b2])
    rgb = np.nan_to_num(rgb, nan=0.0)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.imshow(rgb, extent=extent)
    ax.set_title(
        f"Multi-Temporal RGB Composite ({pol.upper()})\n"
        f"R: {dates[idx_t1].strftime('%Y-%m-%d')} | G,B: {dates[idx_t2].strftime('%Y-%m-%d')}",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    plt.tight_layout()
    plt.show()

# ==============================================================================
# 4. BACKSCATTER CONVERSION & TIME-SERIES EXTRACTION
# ==============================================================================

def linear_to_db(gamma0_linear: np.ndarray) -> np.ndarray:
    """Convert linear gamma0 backscatter to decibels (dB)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(gamma0_linear)
        db[~np.isfinite(db)] = np.nan
    return db


def build_time_series_cube(
    dates: list[datetime],
    hh_paths: list[Path],
    hv_paths: list[Path],
) -> dict:
    """
    Load aligned HH and HV GeoTIFF stacks into 3D arrays (time, y, x) in dB,
    compute cross-pol ratio (HV/HH in dB) and Radar Vegetation Index (RVI),
    and return spatial summary statistics per acquisition date.
    """
    # Ensure chronological sorting
    paired = sorted(zip(dates, hh_paths, hv_paths), key=lambda x: x[0])
    sorted_dates = [p[0] for p in paired]
    sorted_hh = [p[1] for p in paired]
    sorted_hv = [p[2] for p in paired]

    hh_stack, hv_stack = [], []
    ref_transform, ref_crs, ref_bounds = None, None, None

    for hh_p, hv_p in zip(sorted_hh, sorted_hv):
        with rasterio.open(hh_p) as src_hh, rasterio.open(hv_p) as src_hv:
            if ref_transform is None:
                ref_transform = src_hh.transform
                ref_crs = src_hh.crs
                ref_bounds = src_hh.bounds
            hh_lin = src_hh.read(1)
            hv_lin = src_hv.read(1)

            hh_stack.append(linear_to_db(hh_lin))
            hv_stack.append(linear_to_db(hv_lin))

    hh_cube = np.stack(hh_stack, axis=0)  # (T, H, W)
    hv_cube = np.stack(hv_stack, axis=0)  # (T, H, W)
    ratio_cube = hv_cube - hh_cube        # HV/HH ratio in dB

    hh_lin_cube = np.power(10.0, hh_cube / 10.0)
    hv_lin_cube = np.power(10.0, hv_cube / 10.0)
    rvi_cube = (4.0 * hv_lin_cube) / (hh_lin_cube + hv_lin_cube)

    valid_counts = np.sum(np.isfinite(hv_cube), axis=(1, 2))
    total_pixels = hv_cube.shape[1] * hv_cube.shape[2]

    stats_df = pd.DataFrame({
        "Date": pd.to_datetime(sorted_dates),
        "HH_mean_dB": np.nanmean(hh_cube, axis=(1, 2)),
        "HH_std_dB": np.nanstd(hh_cube, axis=(1, 2)),
        "HV_mean_dB": np.nanmean(hv_cube, axis=(1, 2)),
        "HV_std_dB": np.nanstd(hv_cube, axis=(1, 2)),
        "HV_HH_ratio_dB": np.nanmean(ratio_cube, axis=(1, 2)),
        "RVI_mean": np.nanmean(rvi_cube, axis=(1, 2)),
        "Valid_Pct": np.round(100.0 * valid_counts / max(1, total_pixels), 1),
    })

    return {
        "dates": pd.to_datetime(sorted_dates),
        "hh_db": hh_cube,
        "hv_db": hv_cube,
        "ratio_db": ratio_cube,
        "rvi": rvi_cube,
        "stats": stats_df,
        "transform": ref_transform,
        "crs": ref_crs,
        "bounds": ref_bounds,
    }


# ==============================================================================
# 5. INTERACTIVE TIME-SERIES DASHBOARD WITH BACK/FORWARD ARROW NAVIGATION
# ==============================================================================

def launch_timeseries_dashboard(cube_dict: dict, site_name: str, application: str, default_layer: str = "hv_db"):
    """
    Launch an interactive workshop dashboard containing:
      - Navigation bar with Left/Right arrow buttons (< Prev / Next >), Date Slider,
        and Layer Dropdown (HV dB, HH dB, HV-HH Ratio dB, Dual-Pol RVI)
      - Left Panel : Spatial map for the selected date (highlighted on the timeline)
      - Right Panel: Multi-date HH/HV backscatter & RVI curve with vertical cursor
      - Bottom Card: Live scene statistics & delta vs. baseline (Date 0)
    """
    dates = cube_dict["dates"]
    stats = cube_dict["stats"]
    bounds = cube_dict["bounds"]
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    n_dates = len(dates)

    if n_dates == 0:
        raise ValueError("No scenes available in cube_dict to display.")

    layer_meta = {
        "hv_db": {"title": "HV Backscatter (dB)", "cmap": "viridis", "vmin": None, "vmax": None},
        "hh_db": {"title": "HH Backscatter (dB)", "cmap": "cividis", "vmin": None, "vmax": None},
        "ratio_db": {"title": "Cross-Pol Ratio HV - HH (dB)", "cmap": "plasma", "vmin": None, "vmax": None},
        "rvi": {"title": "Dual-Pol Radar Vegetation Index (RVI)", "cmap": "YlGn", "vmin": 0.0, "vmax": 1.0},
    }

    # Pre-compute consistent 2nd-98th percentile stretch across the whole time series
    for key, meta in layer_meta.items():
        if meta["vmin"] is None:
            p2, p98 = np.nanpercentile(cube_dict[key], [2, 98])
            meta["vmin"], meta["vmax"] = float(p2), float(p98)

    # Controls
    btn_prev = widgets.Button(
        description="◀ Prev",
        tooltip="Step backward to previous acquisition date",
        layout=widgets.Layout(width="95px"),
        button_style="info",
    )
    btn_next = widgets.Button(
        description="Next ▶",
        tooltip="Step forward to next acquisition date",
        layout=widgets.Layout(width="95px"),
        button_style="info",
    )
    date_slider = widgets.IntSlider(
        value=0,
        min=0,
        max=max(0, n_dates - 1),
        step=1,
        description="Step:",
        continuous_update=False,
        layout=widgets.Layout(width="340px"),
    )
    layer_dropdown = widgets.Dropdown(
        options=[
            ("HV Backscatter (dB)", "hv_db"),
            ("HH Backscatter (dB)", "hh_db"),
            ("Cross-Pol Ratio: HV - HH (dB)", "ratio_db"),
            ("Dual-Pol RVI (0 - 1)", "rvi"),
        ],
        value=default_layer if default_layer in layer_meta else "hv_db",
        description="Layer:",
        layout=widgets.Layout(width="290px"),
    )
    date_badge = widgets.HTML()
    stats_card = widgets.HTML()
    plot_out = widgets.Output()

    def render_dashboard(idx: int, layer_key: str):
        dt = dates[idx]
        dt_str = dt.strftime("%Y-%m-%d")
        row = stats.iloc[idx]
        base = stats.iloc[0]

        btn_prev.disabled = (idx <= 0)
        btn_next.disabled = (idx >= n_dates - 1)

        date_badge.value = (
            f"<div style='padding:4px 12px; background:#1b365d; color:white; "
            f"border-radius:5px; font-weight:bold; font-size:13px;'>"
            f"Scene {idx + 1} / {n_dates} &nbsp;|&nbsp; {dt_str}</div>"
        )

        d_hh = row["HH_mean_dB"] - base["HH_mean_dB"]
        d_hv = row["HV_mean_dB"] - base["HV_mean_dB"]
        d_rvi = row["RVI_mean"] - base["RVI_mean"]

        stats_card.value = f"""
        <div style="background:#f8fafc; border:1px solid #cbd5e1; border-radius:6px; padding:10px 14px; margin-top:4px; font-family:sans-serif;">
          <div style="font-size:13px; font-weight:bold; color:#0f172a; margin-bottom:6px;">
            AOI Summary Statistics — {site_name} ({application}) &nbsp;|&nbsp; Acquisition: {dt_str}
          </div>
          <table style="width:100%; border-collapse:collapse; font-size:12.5px; text-align:center;">
            <tr style="background:#e2e8f0; color:#1e293b;">
              <th style="padding:5px;">HH Mean ± SD</th>
              <th style="padding:5px;">ΔHH vs Start</th>
              <th style="padding:5px;">HV Mean ± SD</th>
              <th style="padding:5px;">ΔHV vs Start</th>
              <th style="padding:5px;">HV - HH Ratio</th>
              <th style="padding:5px;">Mean RVI (ΔRVI)</th>
              <th style="padding:5px;">Valid Pixels</th>
            </tr>
            <tr style="background:white;">
              <td style="padding:6px;"><b>{row['HH_mean_dB']:.2f}</b> ± {row['HH_std_dB']:.2f} dB</td>
              <td style="padding:6px; color:{'#b91c1c' if d_hh < -1 else ('#15803d' if d_hh > 1 else '#334155')};"><b>{d_hh:+.2f} dB</b></td>
              <td style="padding:6px;"><b>{row['HV_mean_dB']:.2f}</b> ± {row['HV_std_dB']:.2f} dB</td>
              <td style="padding:6px; color:{'#b91c1c' if d_hv < -1 else ('#15803d' if d_hv > 1 else '#334155')};"><b>{d_hv:+.2f} dB</b></td>
              <td style="padding:6px;"><b>{row['HV_HH_ratio_dB']:.2f} dB</b></td>
              <td style="padding:6px;"><b>{row['RVI_mean']:.3f}</b> ({d_rvi:+.3f})</td>
              <td style="padding:6px;">{row['Valid_Pct']:.1f}%</td>
            </tr>
          </table>
        </div>
        """

        meta = layer_meta[layer_key]
        img = cube_dict[layer_key][idx]

        with plot_out:
            clear_output(wait=True)
            fig = plt.figure(figsize=(14, 5.4), constrained_layout=True)
            gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.25], height_ratios=[1.35, 1.0])

            # Left: Spatial raster map spanning both rows
            ax_map = fig.add_subplot(gs[:, 0])
            im = ax_map.imshow(
                img,
                cmap=meta["cmap"],
                vmin=meta["vmin"],
                vmax=meta["vmax"],
                extent=extent,
            )
            ax_map.set_title(f"{meta['title']}\nDate: {dt_str}", fontsize=11.5, fontweight="bold")
            ax_map.set_xlabel("Easting (m)")
            ax_map.set_ylabel("Northing (m)")
            cbar = fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04)
            cbar.set_label(meta["title"], fontsize=9.5)

            # Top-right: HH and HV time series
            ax_ts = fig.add_subplot(gs[0, 1])
            ax_ts.plot(stats["Date"], stats["HH_mean_dB"], "o-", color="#1f77b4", lw=1.8, label="HH (dB)")
            ax_ts.fill_between(
                stats["Date"],
                stats["HH_mean_dB"] - stats["HH_std_dB"],
                stats["HH_mean_dB"] + stats["HH_std_dB"],
                color="#1f77b4",
                alpha=0.14,
            )
            ax_ts.plot(stats["Date"], stats["HV_mean_dB"], "s-", color="#2ca02c", lw=1.8, label="HV (dB)")
            ax_ts.fill_between(
                stats["Date"],
                stats["HV_mean_dB"] - stats["HV_std_dB"],
                stats["HV_mean_dB"] + stats["HV_std_dB"],
                color="#2ca02c",
                alpha=0.14,
            )
            ax_ts.axvline(dt, color="#dc2626", linestyle="--", lw=1.6, label="Selected Date")
            ax_ts.scatter([dt, dt], [row["HH_mean_dB"], row["HV_mean_dB"]], color="#dc2626", zorder=5, s=45)
            ax_ts.set_ylabel("Gamma0 (dB)")
            ax_ts.set_title(f"Temporal Backscatter Trajectory — {site_name}", fontsize=11, fontweight="bold")
            ax_ts.grid(True, linestyle="--", alpha=0.4)
            ax_ts.legend(loc="best", fontsize=9, ncol=3)

            # Bottom-right: HV-HH ratio & RVI time series
            ax_rat = fig.add_subplot(gs[1, 1], sharex=ax_ts)
            l1 = ax_rat.plot(stats["Date"], stats["HV_HH_ratio_dB"], "^-", color="#d62728", lw=1.6, label="HV - HH (dB)")
            ax_rat.axvline(dt, color="#dc2626", linestyle="--", lw=1.6)
            ax_rat.set_ylabel("HV - HH (dB)", color="#d62728")
            ax_rat.tick_params(axis="y", labelcolor="#d62728")
            ax_rat.grid(True, linestyle="--", alpha=0.4)

            ax_rvi = ax_rat.twinx()
            l2 = ax_rvi.plot(stats["Date"], stats["RVI_mean"], "d--", color="#7e22ce", lw=1.5, label="Dual-Pol RVI")
            ax_rvi.set_ylabel("RVI", color="#7e22ce")
            ax_rvi.tick_params(axis="y", labelcolor="#7e22ce")

            lines = l1 + l2
            labels = [l.get_label() for l in lines]
            ax_rat.legend(lines, labels, loc="best", fontsize=9)
            ax_rat.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
            plt.setp(ax_rat.get_xticklabels(), rotation=25, ha="right")

            plt.show()

    def on_prev(_):
        if date_slider.value > 0:
            date_slider.value -= 1

    def on_next(_):
        if date_slider.value < n_dates - 1:
            date_slider.value += 1

    def on_change(change):
        render_dashboard(date_slider.value, layer_dropdown.value)

    btn_prev.on_click(on_prev)
    btn_next.on_click(on_next)
    date_slider.observe(on_change, names="value")
    layer_dropdown.observe(on_change, names="value")

    nav_bar = widgets.HBox(
        [btn_prev, btn_next, date_slider, layer_dropdown, date_badge],
        layout=widgets.Layout(align_items="center", gap="10px", margin="0 0 6px 0"),
    )

    dashboard_ui = widgets.VBox([nav_bar, stats_card, plot_out])
    display(dashboard_ui)
    render_dashboard(0, layer_dropdown.value)