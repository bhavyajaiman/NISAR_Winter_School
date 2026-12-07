"""
nisar_ts_utils.py
Helper module for NISAR L2 GCOV Backscatter Time-Series Analysis Workshop (10 m posting)
- Crop Growth   : Dual-Pol Radar Vegetation Index (DpRVI)
- Flood Mapping : Otsu Automatic Thresholding Inundation Detection
- Deforestation : Dual-Pol Change Vector Analysis (CVA)
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import h5py
import ipywidgets as widgets
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from IPython.display import clear_output, display
from osgeo import gdal, ogr, osr

gdal.UseExceptions()

# ---------------------------------------------------------------------------
# 1. Study Site Configurations & Directory Resolver
# ---------------------------------------------------------------------------

STUDY_SITES: dict[str, dict[str, str]] = {
    "Crop Growth": {
        "folder": "ts_crop",
        "site_name": "Baghapurana–Moga Intensive Irrigated Cropland, Punjab",
        "method": "DpRVI (Dual-Pol Radar Vegetation Index)",
        "wkt": (
            "POLYGON((74.8177 30.6312,75.0104 30.6312,75.0104 30.7786,74.8177 30.7786,74.8177 30.6312))"
        ),
        "description": (
            "Pure intensive wheat-rice agricultural core (~10.5 x 10 km); "
            "DpRVI captures crop emergence, canopy volume growth, and harvest drop."
        ),
    },
    "Flood Mapping": {
        "folder": "ts_flood",
        "site_name": "Koshi Active Braided Channel & Embankment Belt, Supaul (Bihar)",
        "method": "Otsu Automatic Thresholding (Specular Water Mask)",
        "wkt": (
            "POLYGON((85.7675 25.0845,86.684 25.0845,86.684 25.6278,85.7675 25.6278,85.7675 25.0845))"
        ),
        "description": (
            "Active braided Koshi river corridor & embankment floodplain (~11 x 10 km); "
            "Otsu thresholding separates open specular floodwater from land."
        ),
    },
    "Deforestation": {
        "folder": "ts_deforestation",
        "site_name": "Yellapur–Mundgod Forest Transition & Clearing Belt, Western Ghats",
        "method": "CVA (Dual-Pol Change Vector Analysis)",
        "wkt": (
            "POLYGON ((74.7300 14.9500, 74.8200 14.9500, 74.8200 15.0400, 74.7300 15.0400, 74.7300 14.9500))"
        ),
        "description": (
            "Eastern moist-deciduous forest edge (~9.7 x 10 km); "
            "CVA magnitude and angle isolate forest canopy clearing relative to baseline."
        ),
    },
}


def setup_workspace_dirs(work_dir: str | Path, application: str) -> dict[str, Path]:
    """Resolve and create the time_series/ directory layout for the selected application."""
    if application not in STUDY_SITES:
        raise ValueError(f"Unknown application '{application}'. Choose from: {list(STUDY_SITES.keys())}")

    root = Path(work_dir).resolve()
    raw_data_dir = root / "data"
    app_slug = STUDY_SITES[application]["folder"]
    app_root = root / app_slug
    app_data_dir = app_root / f"{app_slug}_data"
    app_out_dir = app_root / f"{app_slug}_outputs"

    for d in (raw_data_dir, app_data_dir, app_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    return {
        "work_dir": root,
        "raw_data_dir": raw_data_dir,
        "app_dir": app_root,
        "app_data_dir": app_data_dir,
        "app_out_dir": app_out_dir,
        "app_slug": app_slug,
    }


# ---------------------------------------------------------------------------
# 2. Granule Discovery & GDAL Geocoding Inspection
# ---------------------------------------------------------------------------

def date_from_filename(filepath: str | Path) -> datetime:
    """Extract acquisition start UTC timestamp from a NISAR L2 GCOV filename."""
    fname = Path(filepath).name
    match = re.search(r"_(\d{8}T\d{6})_", fname)
    if match:
        return datetime.strptime(match.group(1), "%Y%m%dT%H%M%S")
    raise ValueError(f"Could not parse acquisition timestamp from: {fname}")


def discover_nisar_granules(
    data_dir: str | Path,
    pol_mode: str = "DHDH",
    aoi_wkt: str | None = None,
    validate_hdf5: bool = True,
) -> pd.DataFrame:
    """Scan `data_dir` for valid NISAR L2 GCOV .h5 granules overlapping `aoi_wkt`."""
    data_dir = Path(data_dir).resolve()
    h5_files = sorted(data_dir.glob("NISAR_L2_*_GCOV_*.h5"))

    aoi_env = None
    if aoi_wkt:
        aoi_env = ogr.CreateGeometryFromWkt(aoi_wkt).GetEnvelope()

    records = []
    for f in h5_files:
        if pol_mode and f"_{pol_mode}_" not in f.name:
            continue

        try:
            acq_dt = date_from_filename(f)
        except ValueError:
            continue

        epsg = None
        if validate_hdf5 or aoi_env is not None:
            try:
                with h5py.File(f, "r") as hf:
                    grid_grp = hf["science"]["LSAR"]["GCOV"]["grids"]["frequencyA"]
                    epsg = int(grid_grp["projection"][()])
                    if aoi_env is not None:
                        x_coords = grid_grp["xCoordinates"][:]
                        y_coords = grid_grp["yCoordinates"][:]

                        src_srs = osr.SpatialReference()
                        src_srs.ImportFromEPSG(4326)
                        src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

                        dst_srs = osr.SpatialReference()
                        dst_srs.ImportFromEPSG(epsg)
                        dst_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

                        g_copy = ogr.CreateGeometryFromWkt(aoi_wkt)
                        g_copy.Transform(osr.CoordinateTransformation(src_srs, dst_srs))
                        min_x, max_x, min_y, max_y = g_copy.GetEnvelope()

                        if (
                            max_x < float(x_coords.min())
                            or min_x > float(x_coords.max())
                            or max_y < float(y_coords.min())
                            or min_y > float(y_coords.max())
                        ):
                            continue
            except OSError as e:
                print(f"[WARNING - CORRUPT/TRUNCATED HDF5 SKIPPED] {f.name}: {e}")
                continue

        parts = f.name.split("_")
        records.append({
            "Dates": acq_dt,
            "Date_Str": acq_dt.strftime("%Y-%m-%d"),
            "Track": parts[5] if len(parts) > 5 else "NA",
            "Direction": parts[6] if len(parts) > 6 else "NA",
            "Frame": parts[7] if len(parts) > 7 else "NA",
            "EPSG": epsg,
            "Size_GB": round(f.stat().st_size / 1e9, 2),
            "Filename": f.name,
            "PATH": str(f),
        })

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("Dates").reset_index(drop=True)
    return df


def inspect_gcov_with_gdal(h5_path: str | Path, pol: str = "HHHH") -> dict:
    """Inspect raw HDF5 GCOV subdataset via GDAL to demonstrate missing CRS/GeoTransform."""
    h5_path = Path(h5_path).resolve()
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    subdataset_uri = f'HDF5:"{h5_path}":/science/LSAR/GCOV/grids/frequencyA/{pol}'
    try:
        root_ds = gdal.Open(str(h5_path), gdal.GA_ReadOnly)
        if root_ds is not None:
            for uri, _desc in root_ds.GetSubDatasets():
                if uri.endswith(f"/{pol}"):
                    subdataset_uri = uri
                    break
            root_ds = None

        ds = gdal.Open(subdataset_uri, gdal.GA_ReadOnly)
        proj = ds.GetProjection()
        gt = ds.GetGeoTransform(can_return_null=True)
        shape = (ds.RasterYSize, ds.RasterXSize)
        ds = None

        return {
            "granule": h5_path.name,
            "subdataset": subdataset_uri,
            "raster_shape_yx": shape,
            "projection_wkt": proj if proj else "NONE (Empty Projection)",
            "geotransform": gt if gt is not None else "NONE (No GeoTransform)",
            "is_geocoded_by_default": bool(proj) and (gt is not None),
        }
    except RuntimeError as e:
        with h5py.File(h5_path, "r") as hf:
            arr = hf["science"]["LSAR"]["GCOV"]["grids"]["frequencyA"][pol]
            return {
                "granule": h5_path.name,
                "subdataset": subdataset_uri,
                "raster_shape_yx": arr.shape,
                "projection_wkt": "NONE (Not exposed to GDAL)",
                "geotransform": "NONE (Not exposed to GDAL)",
                "is_geocoded_by_default": False,
                "gdal_note": str(e),
            }


def inspect_geotiff_with_gdal(tif_path: str | Path) -> dict:
    """Verify via GDAL that the preprocessed GeoTIFF now carries full CRS & GeoTransform."""
    tif_path = Path(tif_path).resolve()
    ds = gdal.Open(str(tif_path), gdal.GA_ReadOnly)
    proj = ds.GetProjection()
    gt = ds.GetGeoTransform(can_return_null=True)
    shape = (ds.RasterYSize, ds.RasterXSize)
    srs = osr.SpatialReference(wkt=proj) if proj else None
    epsg = srs.GetAuthorityCode(None) if srs else None
    ds = None

    return {
        "file": tif_path.name,
        "raster_shape_yx": shape,
        "epsg": f"EPSG:{epsg}" if epsg else "NONE",
        "projection_wkt_preview": (proj[:75] + "...") if proj else "NONE",
        "geotransform": gt,
        "is_geocoded": bool(proj) and (gt is not None),
    }


# ---------------------------------------------------------------------------
# 3. Windowed HDF5 Clipping, Geocoding & 10 m WGS84 Grid Alignment
# ---------------------------------------------------------------------------

def clip_and_geocode_gcov(
    h5_path: str | Path,
    aoi_wkt: str,
    out_dir: str | Path,
    pols: tuple[str, ...] = ("HHHH", "HVHV"),
    min_aoi_coverage: float = 0.995,
    overwrite: bool = False,
) -> dict[str, Path]:
    """
    Clip a NISAR L2 GCOV HDF5 granule to the AOI bounding box (with a 500 m UTM
    buffer to avoid corner NaNs during WGS84 reprojection), attach explicit UTM
    CRS and GeoTransform metadata, reject scenes with < `min_aoi_coverage` valid
    pixels, and save clipped GeoTIFFs inside `out_dir`.
    """
    h5_path = Path(h5_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        hf = h5py.File(h5_path, "r")
    except OSError as e:
        print(f"[SKIP - CORRUPT/TRUNCATED] {h5_path.name}: {e}")
        return {}

    outputs: dict[str, Path] = {}
    with hf:
        grid_grp = hf["science"]["LSAR"]["GCOV"]["grids"]["frequencyA"]
        epsg = int(grid_grp["projection"][()])
        x_coords = grid_grp["xCoordinates"][:]
        y_coords = grid_grp["yCoordinates"][:]

        dx = float(x_coords[1] - x_coords[0])
        dy = float(y_coords[1] - y_coords[0])

        aoi_geom = ogr.CreateGeometryFromWkt(aoi_wkt)
        src_srs = osr.SpatialReference()
        src_srs.ImportFromEPSG(4326)
        src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

        dst_srs = osr.SpatialReference()
        dst_srs.ImportFromEPSG(epsg)
        dst_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

        aoi_geom.Transform(osr.CoordinateTransformation(src_srs, dst_srs))
        min_x, max_x, min_y, max_y = aoi_geom.GetEnvelope()

        pad_m = 500.0
        min_x_pad, max_x_pad = min_x - pad_m, max_x + pad_m
        min_y_pad, max_y_pad = min_y - pad_m, max_y + pad_m

        if (
            max_x < float(x_coords.min())
            or min_x > float(x_coords.max())
            or max_y < float(y_coords.min())
            or min_y > float(y_coords.max())
        ):
            return {}

        x_origin = float(x_coords[0] - dx / 2.0)
        y_origin = float(y_coords[0] - dy / 2.0)

        col_start = max(0, int(np.floor((min_x_pad - x_origin) / dx)))
        col_stop = min(len(x_coords), int(np.ceil((max_x_pad - x_origin) / dx)))

        r1 = int(np.floor((max_y_pad - y_origin) / dy))
        r2 = int(np.ceil((min_y_pad - y_origin) / dy))
        row_start = max(0, min(r1, r2))
        row_stop = min(len(y_coords), max(r1, r2))

        if col_stop <= col_start or row_stop <= row_start:
            return {}

        clipped_min_x = x_origin + col_start * dx
        clipped_max_x = x_origin + col_stop * dx
        clipped_max_y = y_origin + row_start * dy
        clipped_min_y = y_origin + row_stop * dy

        overlap_x = max(0.0, min(max_x, clipped_max_x) - max(min_x, clipped_min_x))
        overlap_y = max(0.0, min(max_y, clipped_max_y) - max(min_y, clipped_min_y))
        env_cov = (overlap_x * overlap_y) / max(1e-6, (max_x - min_x) * (max_y - min_y))
        if env_cov < min_aoi_coverage:
            print(f"[SKIP - PARTIAL AOI ENVELOPE ({env_cov*100:.1f}%)] {h5_path.name}")
            return {}

        sub_x0 = float(x_coords[col_start] - dx / 2.0)
        sub_y0 = float(y_coords[row_start] - dy / 2.0)
        affine = Affine(dx, 0.0, sub_x0, 0.0, dy, sub_y0)

        for pol in pols:
            if pol not in grid_grp:
                continue

            out_tif = out_dir / f"{h5_path.stem}_{pol}.tif"
            if out_tif.exists() and not overwrite:
                with rasterio.open(out_tif) as chk:
                    arr_chk = chk.read(1)
                    valid_cov = float(np.mean(np.isfinite(arr_chk) & (arr_chk > 0)))
                if valid_cov < min_aoi_coverage:
                    print(f"[SKIP - CACHED PARTIAL COVERAGE ({valid_cov*100:.1f}%)] {out_tif.name}")
                    return {}
                outputs[pol] = out_tif
                continue

            sub_arr = grid_grp[pol][row_start:row_stop, col_start:col_stop].astype("float32")
            sub_arr[~np.isfinite(sub_arr) | (sub_arr <= 0)] = np.nan

            valid_cov = float(np.mean(np.isfinite(sub_arr)))
            if valid_cov < min_aoi_coverage:
                print(f"[SKIP - SWATH EDGE ({valid_cov*100:.1f}% valid)] {h5_path.name} ({pol})")
                return {}

            profile = {
                "driver": "GTiff",
                "height": sub_arr.shape[0],
                "width": sub_arr.shape[1],
                "count": 1,
                "dtype": "float32",
                "crs": f"EPSG:{epsg}",
                "transform": affine,
                "nodata": np.nan,
                "compress": "LZW",
            }
            with rasterio.open(out_tif, "w", **profile) as dst:
                dst.write(sub_arr, 1)

            outputs[pol] = out_tif

    return outputs


def align_rasters_to_wgs84_aoi(
    tif_paths: list[Path],
    aoi_wkt: str,
    target_res_m: float = 10.0,
    out_dir: str | Path | None = None,
) -> list[Path]:
    """
    Reproject and resample all clipped UTM GeoTIFFs onto a unified 10 m WGS84
    (EPSG:4326) target grid defined strictly by `aoi_wkt`.
    """
    if not tif_paths:
        return []

    aoi_geom = ogr.CreateGeometryFromWkt(aoi_wkt)
    lon_min, lon_max, lat_min, lat_max = aoi_geom.GetEnvelope()
    lat_center = 0.5 * (lat_min + lat_max)

    deg_per_m_lat = 1.0 / 111320.0
    deg_per_m_lon = 1.0 / (111320.0 * np.cos(np.deg2rad(lat_center)))
    res_lat = target_res_m * deg_per_m_lat
    res_lon = target_res_m * deg_per_m_lon

    width = max(1, int(np.round((lon_max - lon_min) / res_lon)))
    height = max(1, int(np.round((lat_max - lat_min) / res_lat)))
    dst_transform = Affine(res_lon, 0.0, lon_min, 0.0, -res_lat, lat_max)
    dst_crs = "EPSG:4326"

    if out_dir is None:
        out_dir = Path(tif_paths[0]).parent / f"aligned_wgs84_{int(target_res_m)}m"
    else:
        out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    aligned_paths: list[Path] = []
    for p in tif_paths:
        p = Path(p)
        out_p = out_dir / f"{p.stem}_wgs84_{int(target_res_m)}m.tif"

        with rasterio.open(p) as src:
            src_data = src.read(1).astype("float32")
            dst_data = np.full((height, width), np.nan, dtype="float32")

            reproject(
                source=src_data,
                destination=dst_data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                src_nodata=np.nan,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )

            profile = {
                "driver": "GTiff",
                "height": height,
                "width": width,
                "count": 1,
                "dtype": "float32",
                "crs": dst_crs,
                "transform": dst_transform,
                "nodata": np.nan,
                "compress": "LZW",
            }
            with rasterio.open(out_p, "w", **profile) as dst:
                dst.write(dst_data, 1)

        aligned_paths.append(out_p)

    return aligned_paths


# ---------------------------------------------------------------------------
# 4. Domain Algorithms: DpRVI (Crops), Otsu (Floods), CVA (Deforestation)
# ---------------------------------------------------------------------------

def compute_otsu_threshold_db(img_db: np.ndarray, nbins: int = 256) -> float:
    """
    Compute optimal Otsu bimodal threshold (in dB) separating low-backscatter
    specular open water from surrounding land without extra dependencies.
    """
    vals = img_db[np.isfinite(img_db)]
    if vals.size < 10:
        return float(np.nan)

    # Clip extreme 0.5% tails so speckle outliers do not skew histogram bins
    lo, hi = np.percentile(vals, [0.5, 99.5])
    if hi <= lo:
        return float(lo)

    hist, bin_edges = np.histogram(vals, bins=nbins, range=(lo, hi))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    weight1 = np.cumsum(hist).astype("float64")
    weight2 = np.cumsum(hist[::-1])[::-1].astype("float64")

    mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]

    # Maximize between-class variance: w1 * w2 * (mu1 - mu2)^2
    between_var = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx_max = int(np.argmax(between_var))
    return float(bin_centers[idx_max])


def build_time_series_cube(
    dates: list[datetime],
    hh_paths: list[Path],
    hv_paths: list[Path],
    target_res_m: float = 10.0,
    min_aoi_coverage: float = 0.995,
    otsu_pol: str = "HH",
) -> dict:
    """
    Build a 10 m 3D (Time, Lat, Lon) WGS84 cube and compute all three application
    products across the full stack:
      1. DpRVI (Crops): 4 * HV_lin / (HH_lin + HV_lin)
      2. Otsu Flood Mask (Floods): Automatic histogram threshold on HH (or HV) dB
      3. Change Vector Analysis (Deforestation): Magnitude ||dV|| and angle theta
         relative to the first acquisition (baseline t0).
    """
    records = sorted(zip(dates, hh_paths, hv_paths), key=lambda x: x[0])

    kept_dates, kept_hh_paths, kept_hv_paths = [], [], []
    hh_stack, hv_stack, stats_rows = [], [], []
    seen_day_strings = set()

    pixel_area_km2 = (target_res_m * target_res_m) / 1e6

    for dt, hh_p, hv_p in records:
        day_key = pd.to_datetime(dt).strftime("%Y-%m-%d")

        with rasterio.open(hh_p) as src_hh, rasterio.open(hv_p) as src_hv:
            hh_lin = src_hh.read(1).astype("float32")
            hv_lin = src_hv.read(1).astype("float32")
            bounds = src_hh.bounds
            transform = src_hh.transform
            crs = src_hh.crs

        valid_mask = np.isfinite(hh_lin) & (hh_lin > 0) & np.isfinite(hv_lin) & (hv_lin > 0)
        valid_frac = float(np.mean(valid_mask))

        if valid_frac < min_aoi_coverage:
            print(f"[EXCLUDED] {day_key} ({hh_p.name}): AOI coverage = {valid_frac*100:.1f}% (< {min_aoi_coverage*100:.1f}%)")
            continue

        if day_key in seen_day_strings:
            print(f"[SKIP DUPLICATE FRAME] {day_key} ({hh_p.name}): already retained 100% scene for this date")
            continue

        hh_lin = np.where(valid_mask, hh_lin, np.nan)
        hv_lin = np.where(valid_mask, hv_lin, np.nan)

        hh_db = 10.0 * np.log10(hh_lin)
        hv_db = 10.0 * np.log10(hv_lin)
        ratio_db = hv_db - hh_db
        dprvi = (4.0 * hv_lin) / (hh_lin + hv_lin)

        # Otsu flood thresholding on selected polarization (HH is optimal for specular open water)
        ref_db = hh_db if otsu_pol.upper() == "HH" else hv_db
        otsu_thr_db = compute_otsu_threshold_db(ref_db)
        water_mask = np.where(np.isfinite(ref_db), (ref_db < otsu_thr_db).astype("float32"), np.nan)
        flood_pct = float(np.nanmean(water_mask) * 100.0)
        flood_area_km2 = float(np.nansum(water_mask) * pixel_area_km2)

        kept_dates.append(pd.to_datetime(dt))
        kept_hh_paths.append(Path(hh_p))
        kept_hv_paths.append(Path(hv_p))
        hh_stack.append(hh_db)
        hv_stack.append(hv_db)
        seen_day_strings.add(day_key)

        stats_rows.append({
            "Date": pd.to_datetime(dt),
            "HH_mean_dB": float(np.nanmean(hh_db)),
            "HH_std_dB": float(np.nanstd(hh_db)),
            "HV_mean_dB": float(np.nanmean(hv_db)),
            "HV_std_dB": float(np.nanstd(hv_db)),
            "HV_HH_ratio_dB": float(np.nanmean(ratio_db)),
            "DpRVI_mean": float(np.nanmean(dprvi)),
            "DpRVI_std": float(np.nanstd(dprvi)),
            "Otsu_Thresh_dB": otsu_thr_db,
            "Flood_Water_Pct": flood_pct,
            "Flood_Water_km2": flood_area_km2,
            "Valid_Pct": valid_frac * 100.0,
        })

    if not hh_stack:
        raise ValueError("No acquisitions met the 100% AOI coverage threshold.")

    hh_cube = np.stack(hh_stack, axis=0)
    hv_cube = np.stack(hv_stack, axis=0)
    ratio_cube = hv_cube - hh_cube

    hh_lin_cube = np.power(10.0, hh_cube / 10.0)
    hv_lin_cube = np.power(10.0, hv_cube / 10.0)
    dprvi_cube = (4.0 * hv_lin_cube) / (hh_lin_cube + hv_lin_cube)

    # Otsu flood mask cube
    otsu_masks = []
    for t in range(hh_cube.shape[0]):
        ref_slice = hh_cube[t] if otsu_pol.upper() == "HH" else hv_cube[t]
        thr = stats_rows[t]["Otsu_Thresh_dB"]
        otsu_masks.append(np.where(np.isfinite(ref_slice), (ref_slice < thr).astype("float32"), np.nan))
    otsu_mask_cube = np.stack(otsu_masks, axis=0)

    # Change Vector Analysis (CVA) relative to baseline t0 (idx = 0)
    d_hh_cube = hh_cube - hh_cube[0:1]
    d_hv_cube = hv_cube - hv_cube[0:1]
    cva_mag_cube = np.sqrt(d_hh_cube ** 2 + d_hv_cube ** 2)
    cva_angle_cube = np.rad2deg(np.arctan2(d_hv_cube, d_hh_cube))

    # Deforestation indicator: both HH & HV decrease (-180 < angle < -90) and magnitude > (mean + 1.5*std)
    # Threshold calibrated from the final scene's magnitude distribution
    final_mag = cva_mag_cube[-1]
    cva_mag_thr = float(np.nanmean(final_mag) + 1.5 * np.nanstd(final_mag))
    deforest_mask_cube = np.where(
        np.isfinite(cva_mag_cube),
        ((cva_mag_cube > cva_mag_thr) & (d_hh_cube < 0.0) & (d_hv_cube < 0.0)).astype("float32"),
        np.nan,
    )

    stats_df = pd.DataFrame(stats_rows)
    stats_df["CVA_Mag_mean_dB"] = [float(np.nanmean(cva_mag_cube[t])) for t in range(hh_cube.shape[0])]
    stats_df["CVA_Angle_mean_deg"] = [float(np.nanmean(cva_angle_cube[t])) for t in range(hh_cube.shape[0])]
    stats_df["Deforest_Alert_Pct"] = [float(np.nanmean(deforest_mask_cube[t]) * 100.0) for t in range(hh_cube.shape[0])]
    stats_df["Deforest_Alert_km2"] = [float(np.nansum(deforest_mask_cube[t]) * pixel_area_km2) for t in range(hh_cube.shape[0])]

    return {
        "dates": kept_dates,
        "hh_db": hh_cube,
        "hv_db": hv_cube,
        "ratio_db": ratio_cube,
        "dprvi": dprvi_cube,
        "otsu_mask": otsu_mask_cube,
        "otsu_pol": otsu_pol.upper(),
        "cva_mag": cva_mag_cube,
        "cva_angle": cva_angle_cube,
        "cva_mag_threshold": cva_mag_thr,
        "deforest_mask": deforest_mask_cube,
        "stats": stats_df,
        "bounds": bounds,
        "transform": transform,
        "crs": crs,
        "aligned_hh_paths": kept_hh_paths,
        "aligned_hv_paths": kept_hv_paths,
    }


# ---------------------------------------------------------------------------
# 5. Portable VRT & Multi-Band Stack Export
# ---------------------------------------------------------------------------

def export_timeseries_stacks(
    tif_paths: list[Path],
    dates: list[datetime],
    vrt_dir: str | Path,
    multiband_dir: str | Path,
    stack_prefix: str,
) -> dict[str, Path]:
    """
    Export portable GDAL .vrt stack inside `vrt_dir` (relative paths) and a
    self-contained multi-band GeoTIFF stack inside `multiband_dir`.
    """
    if not tif_paths:
        raise ValueError("No aligned GeoTIFF paths provided.")

    paired = sorted(zip(dates, tif_paths), key=lambda x: x[0])
    sorted_dates = [pd.to_datetime(p[0]).strftime("%Y-%m-%d") for p in paired]
    sorted_paths = [Path(p[1]).resolve() for p in paired]

    vrt_dir = Path(vrt_dir).resolve()
    multiband_dir = Path(multiband_dir).resolve()
    vrt_dir.mkdir(parents=True, exist_ok=True)
    multiband_dir.mkdir(parents=True, exist_ok=True)

    vrt_path = vrt_dir / f"{stack_prefix}_stack.vrt"
    vrt_ds = gdal.BuildVRT(
        str(vrt_path),
        [str(p) for p in sorted_paths],
        options=gdal.BuildVRTOptions(separate=True, srcNodata="nan", VRTNodata="nan"),
    )
    if vrt_ds is None:
        raise RuntimeError(f"Failed to create VRT at {vrt_path}")

    for idx, dt_str in enumerate(sorted_dates, start=1):
        band = vrt_ds.GetRasterBand(idx)
        band.SetDescription(dt_str)
        band.SetMetadataItem("ACQUISITION_DATE", dt_str)
    vrt_ds.FlushCache()
    vrt_ds = None

    multiband_tif = multiband_dir / f"{stack_prefix}_stack.tif"
    with rasterio.open(sorted_paths[0]) as ref:
        meta = ref.profile.copy()
        meta.update(count=len(sorted_paths), compress="LZW")

    with rasterio.open(multiband_tif, "w", **meta) as dst:
        for idx, (dt_str, p) in enumerate(zip(sorted_dates, sorted_paths), start=1):
            with rasterio.open(p) as src:
                dst.write(src.read(1), idx)
            dst.set_band_description(idx, dt_str)
            dst.update_tags(idx, ACQUISITION_DATE=dt_str)

    return {"portable_vrt": vrt_path, "multiband_tif": multiband_tif}


def export_derived_product_stack(
    cube_3d: np.ndarray,
    dates: list[datetime],
    transform: Affine,
    crs,
    out_tif: str | Path,
) -> Path:
    """Export any 3D derived cube (DpRVI, Otsu flood mask, CVA magnitude) as a multi-band GeoTIFF."""
    out_tif = Path(out_tif).resolve()
    out_tif.parent.mkdir(parents=True, exist_ok=True)

    n_bands, height, width = cube_3d.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": n_bands,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": np.nan,
        "compress": "LZW",
    }
    with rasterio.open(out_tif, "w", **profile) as dst:
        for idx, dt in enumerate(dates, start=1):
            dt_str = pd.to_datetime(dt).strftime("%Y-%m-%d")
            dst.write(cube_3d[idx - 1].astype("float32"), idx)
            dst.set_band_description(idx, dt_str)
            dst.update_tags(idx, ACQUISITION_DATE=dt_str)

    return out_tif


# ---------------------------------------------------------------------------
# 6. Interactive Dashboard (HH + HV + Application Product in WGS84 Lat/Lon)
# ---------------------------------------------------------------------------

def launch_timeseries_dashboard(
    cube_dict: dict,
    site_name: str,
    application: str,
):
    """
    Launch an interactive 10 m WGS84 dashboard displaying 3 synchronized spatial maps:
      1. HH Backscatter (dB)
      2. HV Backscatter (dB)
      3. Application Product:
         - Crop Growth   -> DpRVI Map (0 - 1)
         - Flood Mapping -> Otsu Binary Floodwater Mask (Water vs Land)
         - Deforestation -> CVA Change Magnitude (dB) / Clearing Alert
    plus synchronized temporal curves and live AOI metrics.
    """
    dates = cube_dict["dates"]
    stats = cube_dict["stats"]
    bounds = cube_dict["bounds"]
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    n_dates = len(dates)

    if n_dates == 0:
        raise ValueError("No acquisitions available in cube_dict.")

    hh_vmin, hh_vmax = [float(v) for v in np.nanpercentile(cube_dict["hh_db"], [2, 98])]
    hv_vmin, hv_vmax = [float(v) for v in np.nanpercentile(cube_dict["hv_db"], [2, 98])]
    cva_vmax = float(np.nanpercentile(cube_dict["cva_mag"], 98))

    default_product = {
        "Crop Growth": "dprvi",
        "Flood Mapping": "otsu",
        "Deforestation": "cva_mag",
    }.get(application, "dprvi")

    btn_prev = widgets.Button(
        description="◀ Prev",
        tooltip="Previous acquisition date",
        layout=widgets.Layout(width="90px"),
        button_style="info",
    )
    btn_next = widgets.Button(
        description="Next ▶",
        tooltip="Next acquisition date",
        layout=widgets.Layout(width="90px"),
        button_style="info",
    )
    date_slider = widgets.IntSlider(
        value=0,
        min=0,
        max=max(0, n_dates - 1),
        step=1,
        description="Step:",
        continuous_update=False,
        layout=widgets.Layout(width="320px"),
    )
    product_dropdown = widgets.Dropdown(
        options=[
            ("Crop Method: DpRVI (0 - 1)", "dprvi"),
            ("Flood Method: Otsu Water Mask", "otsu"),
            ("Deforestation: CVA Magnitude (dB)", "cva_mag"),
            ("Deforestation: CVA Angle (deg)", "cva_angle"),
        ],
        value=default_product,
        description="3rd Map:",
        layout=widgets.Layout(width="310px"),
    )
    date_badge = widgets.HTML()
    stats_card = widgets.HTML()
    plot_out = widgets.Output()

    water_cmap = ListedColormap(["#d9d9d9", "#0284c7"])  # 0 = Land (gray), 1 = Floodwater (blue)

    def render_dashboard(idx: int, third_layer: str):
        dt = dates[idx]
        dt_str = dt.strftime("%Y-%m-%d")
        base_str = dates[0].strftime("%Y-%m-%d")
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
        d_dprvi = row["DpRVI_mean"] - base["DpRVI_mean"]

        # Application-specific highlight metric column in the live table
        if application == "Flood Mapping":
            app_col_hdr = f"Otsu Water ({cube_dict['otsu_pol']} < {row['Otsu_Thresh_dB']:.1f} dB)"
            app_col_val = f"<b style='color:#0369a1;'>{row['Flood_Water_Pct']:.1f}%</b> ({row['Flood_Water_km2']:.2f} km²)"
        elif application == "Deforestation":
            app_col_hdr = f"CVA Mag & Clearing (vs {base_str})"
            app_col_val = f"<b style='color:#b91c1c;'>{row['CVA_Mag_mean_dB']:.2f} dB</b> | Alert: {row['Deforest_Alert_km2']:.2f} km²"
        else:
            app_col_hdr = "Mean DpRVI (ΔDpRVI)"
            app_col_val = f"<b style='color:#15803d;'>{row['DpRVI_mean']:.3f}</b> ({d_dprvi:+.3f})"

        stats_card.value = f"""
        <div style="background:#f8fafc; border:1px solid #cbd5e1; border-radius:6px; padding:10px 14px; margin-top:4px; font-family:sans-serif;">
          <div style="font-size:13px; font-weight:bold; color:#0f172a; margin-bottom:6px;">
            10 m AOI Summary — {site_name} ({application}) &nbsp;|&nbsp; Date: {dt_str}
          </div>
          <table style="width:100%; border-collapse:collapse; font-size:12.5px; text-align:center;">
            <tr style="background:#e2e8f0; color:#1e293b;">
              <th style="padding:5px;">HH Mean ± SD</th>
              <th style="padding:5px;">ΔHH vs {base_str}</th>
              <th style="padding:5px;">HV Mean ± SD</th>
              <th style="padding:5px;">ΔHV vs {base_str}</th>
              <th style="padding:5px;">{app_col_hdr}</th>
              <th style="padding:5px;">AOI Coverage</th>
            </tr>
            <tr style="background:white;">
              <td style="padding:6px;"><b>{row['HH_mean_dB']:.2f}</b> ± {row['HH_std_dB']:.2f} dB</td>
              <td style="padding:6px;"><b>{d_hh:+.2f} dB</b></td>
              <td style="padding:6px;"><b>{row['HV_mean_dB']:.2f}</b> ± {row['HV_std_dB']:.2f} dB</td>
              <td style="padding:6px;"><b>{d_hv:+.2f} dB</b></td>
              <td style="padding:6px;">{app_col_val}</td>
              <td style="padding:6px;">{row['Valid_Pct']:.1f}%</td>
            </tr>
          </table>
        </div>
        """

        with plot_out:
            clear_output(wait=True)
            fig = plt.figure(figsize=(16.5, 7.8), constrained_layout=True)
            gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0])

            # 1. HH Backscatter Map
            ax_hh = fig.add_subplot(gs[0, 0])
            im_hh = ax_hh.imshow(cube_dict["hh_db"][idx], cmap="cividis", vmin=hh_vmin, vmax=hh_vmax, extent=extent)
            ax_hh.set_title(f"HH Backscatter (10 m) — {dt_str}", fontsize=10.5, fontweight="bold")
            ax_hh.set_xlabel("Longitude (°E)")
            ax_hh.set_ylabel("Latitude (°N)")
            ax_hh.xaxis.set_major_formatter(FormatStrFormatter("%.2f°"))
            ax_hh.yaxis.set_major_formatter(FormatStrFormatter("%.2f°"))
            fig.colorbar(im_hh, ax=ax_hh, fraction=0.046, pad=0.04, label="HH (dB)")

            # 2. HV Backscatter Map
            ax_hv = fig.add_subplot(gs[0, 1])
            im_hv = ax_hv.imshow(cube_dict["hv_db"][idx], cmap="viridis", vmin=hv_vmin, vmax=hv_vmax, extent=extent)
            ax_hv.set_title(f"HV Backscatter (10 m) — {dt_str}", fontsize=10.5, fontweight="bold")
            ax_hv.set_xlabel("Longitude (°E)")
            ax_hv.set_ylabel("Latitude (°N)")
            ax_hv.xaxis.set_major_formatter(FormatStrFormatter("%.2f°"))
            ax_hv.yaxis.set_major_formatter(FormatStrFormatter("%.2f°"))
            fig.colorbar(im_hv, ax=ax_hv, fraction=0.046, pad=0.04, label="HV (dB)")

            # 3. Application-Specific Map (DpRVI / Otsu Flood Mask / CVA)
            ax_app = fig.add_subplot(gs[0, 2])
            if third_layer == "otsu":
                im_app = ax_app.imshow(cube_dict["otsu_mask"][idx], cmap=water_cmap, vmin=0, vmax=1, extent=extent)
                ax_app.set_title(
                    f"Otsu Flood Mask ({cube_dict['otsu_pol']} < {row['Otsu_Thresh_dB']:.1f} dB) — {dt_str}",
                    fontsize=10.5,
                    fontweight="bold",
                )
                cbar = fig.colorbar(im_app, ax=ax_app, fraction=0.046, pad=0.04, ticks=[0.25, 0.75])
                cbar.ax.set_yticklabels(["Land", "Water"])
            elif third_layer == "cva_mag":
                im_app = ax_app.imshow(cube_dict["cva_mag"][idx], cmap="magma", vmin=0.0, vmax=max(1.0, cva_vmax), extent=extent)
                ax_app.set_title(f"CVA Magnitude ||ΔV|| (vs {base_str}) — {dt_str}", fontsize=10.5, fontweight="bold")
                fig.colorbar(im_app, ax=ax_app, fraction=0.046, pad=0.04, label="||ΔV|| (dB)")
            elif third_layer == "cva_angle":
                im_app = ax_app.imshow(cube_dict["cva_angle"][idx], cmap="twilight_shifted", vmin=-180, vmax=180, extent=extent)
                ax_app.set_title(f"CVA Direction Angle θ (deg) — {dt_str}", fontsize=10.5, fontweight="bold")
                fig.colorbar(im_app, ax=ax_app, fraction=0.046, pad=0.04, label="Angle θ (°)")
            else:
                im_app = ax_app.imshow(cube_dict["dprvi"][idx], cmap="YlGn", vmin=0.0, vmax=1.0, extent=extent)
                ax_app.set_title(f"Crop DpRVI (0–1) — {dt_str}", fontsize=10.5, fontweight="bold")
                fig.colorbar(im_app, ax=ax_app, fraction=0.046, pad=0.04, label="DpRVI")

            ax_app.set_xlabel("Longitude (°E)")
            ax_app.set_ylabel("Latitude (°N)")
            ax_app.xaxis.set_major_formatter(FormatStrFormatter("%.2f°"))
            ax_app.yaxis.set_major_formatter(FormatStrFormatter("%.2f°"))

            # Bottom Row: Synchronized HH, HV & Application Metric Time-Series
            ax_ts = fig.add_subplot(gs[1, :])
            ax_ts.plot(stats["Date"], stats["HH_mean_dB"], "o-", color="#1f77b4", lw=2, label="HH Mean (dB)")
            ax_ts.fill_between(
                stats["Date"],
                stats["HH_mean_dB"] - stats["HH_std_dB"],
                stats["HH_mean_dB"] + stats["HH_std_dB"],
                color="#1f77b4",
                alpha=0.14,
            )
            ax_ts.plot(stats["Date"], stats["HV_mean_dB"], "s-", color="#2ca02c", lw=2, label="HV Mean (dB)")
            ax_ts.fill_between(
                stats["Date"],
                stats["HV_mean_dB"] - stats["HV_std_dB"],
                stats["HV_mean_dB"] + stats["HV_std_dB"],
                color="#2ca02c",
                alpha=0.14,
            )
            ax_ts.axvline(dt, color="#dc2626", linestyle="--", lw=1.8, label=f"Selected ({dt_str})")
            ax_ts.scatter([dt, dt], [row["HH_mean_dB"], row["HV_mean_dB"]], color="#dc2626", zorder=5, s=55)

            ax_ts.set_ylabel("Gamma0 Backscatter (dB)", fontsize=10.5)
            ax_ts.set_title(f"10 m Temporal Backscatter & {STUDY_SITES[application]['method']} — {site_name}", fontsize=11, fontweight="bold")
            ax_ts.grid(True, linestyle="--", alpha=0.4)

            ax_r = ax_ts.twinx()
            if application == "Flood Mapping":
                ax_r.plot(stats["Date"], stats["Flood_Water_Pct"], "^--", color="#0284c7", lw=1.8, label="Otsu Flooded Area (%)")
                ax_r.set_ylabel("Inundated Area (%)", color="#0284c7", fontsize=10.5)
                ax_r.tick_params(axis="y", labelcolor="#0284c7")
            elif application == "Deforestation":
                ax_r.plot(stats["Date"], stats["CVA_Mag_mean_dB"], "D--", color="#be123c", lw=1.8, label="Mean CVA Magnitude (dB)")
                ax_r.set_ylabel("CVA Magnitude ||ΔV|| (dB)", color="#be123c", fontsize=10.5)
                ax_r.tick_params(axis="y", labelcolor="#be123c")
            else:
                ax_r.plot(stats["Date"], stats["DpRVI_mean"], "d--", color="#15803d", lw=1.8, label="Mean DpRVI")
                ax_r.set_ylabel("DpRVI (0 - 1)", color="#15803d", fontsize=10.5)
                ax_r.tick_params(axis="y", labelcolor="#15803d")

            h1, lbl1 = ax_ts.get_legend_handles_labels()
            h2, lbl2 = ax_r.get_legend_handles_labels()
            ax_ts.legend(h1 + h2, lbl1 + lbl2, loc="best", fontsize=9.5, ncol=4)

            ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
            plt.setp(ax_ts.get_xticklabels(), rotation=20, ha="right")
            plt.show()

    def on_prev(_):
        if date_slider.value > 0:
            date_slider.value -= 1

    def on_next(_):
        if date_slider.value < n_dates - 1:
            date_slider.value += 1

    def on_change(_):
        render_dashboard(date_slider.value, product_dropdown.value)

    btn_prev.on_click(on_prev)
    btn_next.on_click(on_next)
    date_slider.observe(on_change, names="value")
    product_dropdown.observe(on_change, names="value")

    nav_bar = widgets.HBox(
        [btn_prev, btn_next, date_slider, product_dropdown, date_badge],
        layout=widgets.Layout(align_items="center", gap="10px", margin="0 0 6px 0"),
    )

    display(widgets.VBox([nav_bar, stats_card, plot_out]))
    render_dashboard(0, product_dropdown.value)