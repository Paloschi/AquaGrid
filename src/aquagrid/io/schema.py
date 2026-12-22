"""Input schema validation and sowing-grid conversion.

Schema reference: ``docs/zarr-schema.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

CLIMATE_VARS = ("tmin", "tmax", "precip", "eto")
CLIMATE_DIMS = ("time", "y", "x")


def _coordinate_values_match(axis: str, left, right) -> bool:
    """True when two coordinate axes have the same labels in the same order."""
    a = np.asarray(left)
    b = np.asarray(right)
    if a.shape != b.shape:
        return False
    if axis == "time":
        return bool(np.array_equal(a, b))
    a_float = np.issubdtype(a.dtype, np.floating)
    b_float = np.issubdtype(b.dtype, np.floating)
    if not (a_float or b_float):
        return bool(np.array_equal(a, b))
    aa = a.astype(np.float64, copy=False)
    bb = b.astype(np.float64, copy=False)
    # float32 labels such as 0.1° do not round-trip through float64.
    if a.dtype == np.float32 or b.dtype == np.float32:
        return bool(np.array_equal(aa.astype(np.float32), bb.astype(np.float32)))
    if a_float and b_float:
        return bool(np.array_equal(aa, bb))
    return bool(np.allclose(aa, bb, rtol=0.0, atol=0.0, equal_nan=True))


def validate_climate(ds: xr.Dataset) -> None:
    """Raise ``ValueError`` if ``ds`` does not follow the climate schema."""
    for var in CLIMATE_VARS:
        if var not in ds:
            raise ValueError(f"climate store missing variable {var!r}")
        if tuple(ds[var].dims) != CLIMATE_DIMS:
            raise ValueError(
                f"variable {var!r} has dims {ds[var].dims}, "
                f"expected {CLIMATE_DIMS}"
            )
    if "time" not in ds.coords:
        raise ValueError("climate store missing 'time' coordinate")
    time = pd.DatetimeIndex(ds.time.values)
    step = time[1:] - time[:-1]
    if len(time) > 1 and not (step == pd.Timedelta(days=1)).all():
        raise ValueError("'time' coordinate must be daily and gap-free")


def open_climate(store: str | Path) -> xr.Dataset:
    """Open and validate a climate zarr store."""
    ds = xr.open_zarr(store, decode_timedelta=False)
    validate_climate(ds)
    return ds


def open_sowing(store: str | Path, var: str = "sowing") -> xr.DataArray:
    """Open a sowing grid (YYYYDDD int32, <=0 = not simulated)."""
    ds = xr.open_zarr(store, decode_timedelta=False)
    if var not in ds:
        raise ValueError(f"sowing store missing variable {var!r}")
    da = ds[var]
    if tuple(da.dims) != ("y", "x"):
        raise ValueError(f"sowing variable must be (y, x), got {da.dims}")
    return da


def sowing_to_plant_idx(sowing: np.ndarray,
                        time: pd.DatetimeIndex) -> np.ndarray:
    """Convert a YYYYDDD sowing grid to indices into the time axis.

    Returns int64 array of the same shape; -1 where the pixel is masked
    (``sowing <= 0``) or the date falls outside the time axis.
    """
    sow = np.asarray(sowing, np.int64)
    out = np.full(sow.shape, -1, np.int64)
    valid = sow > 0
    if not valid.any():
        return out

    years = sow[valid] // 1000
    doys = sow[valid] % 1000
    dates = (pd.to_datetime(years * 10000 + 101, format="%Y%m%d")
             + pd.to_timedelta(doys - 1, unit="D"))

    t0 = time[0]
    idx = np.array((dates - t0).days, np.int64)
    idx[(idx < 0) | (idx >= len(time))] = -1
    out[valid] = idx
    return out


def open_irrigation_schedule(
    store: str | Path, n_time: int, ny: int, nx: int, *,
    climate: xr.Dataset | None = None,
) -> np.ndarray:
    """Open a method-3 irrigation schedule.

    Variable ``depth`` (mm) with dims ``(time, y, x)``, aligned to the
    climate grid. Pass ``climate`` to check coordinate values and order.
    Equivalent floating labels, including ``float32`` vs ``float64``, match.
    Non-finite cells become 0 (no event).
    """
    ds = xr.open_zarr(store, decode_timedelta=False)
    if "depth" not in ds:
        raise ValueError("irrigation schedule missing variable 'depth'")
    da = ds["depth"]
    if tuple(da.dims) != ("time", "y", "x"):
        raise ValueError(
            f"irrigation schedule dims must be (time, y, x), got {da.dims}")
    got = (da.sizes["time"], da.sizes["y"], da.sizes["x"])
    if got != (n_time, ny, nx):
        raise ValueError(
            f"irrigation schedule shape {got} does not match climate "
            f"({n_time}, {ny}, {nx})")
    if climate is not None:
        for axis in CLIMATE_DIMS:
            if (axis != "time" and axis not in da.coords
                    and axis not in climate.coords):
                continue
            if (axis not in da.coords or axis not in climate.coords
                    or not _coordinate_values_match(
                        axis, da[axis].values, climate[axis].values)):
                raise ValueError(
                    f"irrigation schedule coordinate {axis!r} does not match climate")
    arr = np.asarray(da.values, np.float64)
    return np.where(np.isfinite(arr), arr, 0.0)
