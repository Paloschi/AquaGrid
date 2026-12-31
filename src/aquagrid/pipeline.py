"""Grid pipeline: zarr in -> tiled CPU/GPU simulation -> zarr out."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aquagrid.engine.run import run_grid_arrays
from aquagrid.io.schema import (
    open_climate, open_irrigation_schedule, open_sowing, sowing_to_plant_idx,
)
from aquagrid.io.soil import SoilGrid, open_soil, validate_soil_grid
from aquagrid.kernels import constants as C
from aquagrid.params import (
    apply_crop_cube,
    apply_irrigation_cube,
    apply_switch_gdd,
    build_season_calendar,
    co2_concentration_for_year,
    crop_params_array,
    default_field_params,
    default_irrigation_params,
    fco2_by_day,
    field_params_array,
    groundwater_depth_series,
    initial_water_content,
    irrigation_params_array,
    prepare_crop,
    soil_params,
)
from aquagrid.soil_grid import profiles_from_store

FINAL_VARS = {
    # name -> (OF index, dtype)
    "status": (C.OF_STATUS, np.int8),
    "dry_yield": (C.OF_DRY_YIELD, np.float32),
    "fresh_yield": (C.OF_FRESH_YIELD, np.float32),
    "yield_pot": (C.OF_YIELD_POT, np.float32),
    "biomass": (C.OF_BIOMASS, np.float32),
    "biomass_ns": (C.OF_BIOMASS_NS, np.float32),
    "hi_adj": (C.OF_HI_ADJ, np.float32),
    "dap_end": (C.OF_DAP_END, np.int16),
    "irr_cum": (C.OF_IRR_CUM, np.float32),
}

DAILY_VARS = {
    "canopy_cover": C.OD_CANOPY_COVER,
    "biomass": C.OD_BIOMASS,
    "z_root": C.OD_Z_ROOT,
    "gdd_cum": C.OD_GDD_CUM,
    "es": C.OD_ES,
    "tr": C.OD_TR,
    "wr": C.OD_WR,
    "irr": C.OD_IRR,
    "surface_storage": C.OD_SURFACE_STORAGE,
    "runoff": C.OD_RUNOFF,
    "z_gw": C.OD_Z_GW,
    "cr": C.OD_CR,
    "gw_in": C.OD_GW_IN,
    "tile_drain": C.OD_TILE_DRAIN,
    "ksw_exp": C.OD_KSW_EXP,
    "ksw_sto": C.OD_KSW_STO,
    "ksw_sen": C.OD_KSW_SEN,
    "ksw_pol": C.OD_KSW_POL,
    "kst_polh": C.OD_KST_POLH,
    "kst_polc": C.OD_KST_POLC,
    "ks_cold": C.OD_KS_COLD,
}


def _output_templates(time, y, x, save_daily):
    """Lazy (dask) datasets used to initialise the output zarr stores."""
    import dask.array as da

    ny, nx = len(y), len(x)
    final = xr.Dataset(
        {
            name: (("y", "x"), da.zeros((ny, nx), chunks=(ny, nx), dtype=dt))
            for name, (_, dt) in FINAL_VARS.items()
        },
        coords={"y": y, "x": x},
    )
    daily = None
    if save_daily:
        nt = len(time)
        daily = xr.Dataset(
            {
                name: (("time", "y", "x"),
                       da.full((nt, ny, nx), np.nan,
                               chunks=(nt, ny, nx), dtype=np.float32))
                for name in DAILY_VARS
            },
            coords={"time": time, "y": y, "x": x},
        )
    return final, daily


def _open_crop_cube(store: str | Path) -> xr.DataArray:
    """Open a crop-parameter cube. The data variable is ``crop``, or the
    only array with dims ``(param, y, x)``."""
    ds = xr.open_zarr(store)
    if "crop" in ds.data_vars:
        da = ds["crop"]
    else:
        found = [name for name, var in ds.data_vars.items()
                 if set(var.dims) == {"param", "y", "x"}]
        if len(found) != 1:
            raise ValueError(
                "crop store needs a variable 'crop' with dims (param, y, x)")
        da = ds[found[0]]
    if set(da.dims) != {"param", "y", "x"}:
        raise ValueError(
            f"crop cube dims must be (param, y, x), got {da.dims}")
    return da.transpose("param", "y", "x")


def _open_irrigation_cube(store: str | Path) -> xr.DataArray:
    """Open an irrigation-parameter cube. The data variable is
    ``irrigation``, or the only array with dims ``(param, y, x)``."""
    ds = xr.open_zarr(store, decode_timedelta=False)
    if "irrigation" in ds.data_vars:
        da = ds["irrigation"]
    else:
        found = [name for name, var in ds.data_vars.items()
                 if set(var.dims) == {"param", "y", "x"}]
        if len(found) != 1:
            raise ValueError(
                "irrigation store needs a variable 'irrigation' "
                "with dims (param, y, x)")
        da = ds[found[0]]
    if set(da.dims) != {"param", "y", "x"}:
        raise ValueError(
            f"irrigation cube dims must be (param, y, x), got {da.dims}")
    return da.transpose("param", "y", "x")


def run_grid(
    climate: str | Path,
    sowing: str | Path | None,
    output: str | Path,
    crop_name: str,
    soil_name: str | None = None,
    *,
    soil_zarr: str | Path | None = None,
    crop_zarr: str | Path | None = None,
    ksat_unit: str = "cm/d",
    scale_factors: dict[str, float] | None = None,
    sowing_var: str = "sowing",
    initial_wc: str = "FC",
    backend: str = "cpu",
    save_daily: bool = False,
    tile: int = 128,
    parallel: bool = True,
    evap_time_steps: int = 20,
    max_season_days: int = 400,
    ip: np.ndarray | None = None,
    fp: np.ndarray | None = None,
    gp: np.ndarray | None = None,
    groundwater=None,
    fshape_cr: float | None = None,
    irrigation_zarr: str | Path | None = None,
    irrigation_schedule: str | Path | None = None,
    clock: dict | None = None,
) -> Path:
    """Run AquaCrop over a grid, tile by tile, writing results to zarr.

    ``climate`` and ``sowing`` follow ``docs/zarr-schema.md``. ``output``
    holds final fields at the root and, when ``save_daily`` is true, daily
    fields in group ``daily``. A day outside a pixel's season is NaN.

    Provide exactly one of ``soil_name`` (one AquaCrop preset for the
    grid) or ``soil_zarr`` (per-pixel hydraulic or texture raster).
    ``ksat_unit`` (``cm/d`` or ``mm/d``) converts float hydraulic Ksat.
    ``scale_factors`` maps ``ksat``, ``wcsat``, ``wcpf2`` and ``wcpf3``
    to multipliers and replaces that conversion for each name present.
    Both apply only to a hydraulic raster; a preset or a texture raster
    ignores them. Pass lowercase names here; ``run_from_config``
    lowercases YAML keys.

    ``crop_name`` selects the AquaCrop crop. ``crop_zarr``, when given,
    is a ``(param, y, x)`` cube of per-pixel overrides. A missing layer
    or a NaN cell keeps the named-crop value.

    ``ip`` is a uniform irrigation vector (``IP_N``,). ``None`` is
    rainfed, method 0. ``irrigation_zarr``, when given, is a
    ``(param, y, x)`` cube of per-pixel overrides on that vector. A
    missing layer or a NaN cell keeps the uniform value.
    ``irrigation_schedule`` is a method-3 ``depth`` zarr, mm, dims
    ``(time, y, x)``. It is required when any pixel uses method 3.

    ``fp`` is a uniform field-management vector (``FP_N``,). ``None``
    leaves bunds off. ``z_bund`` and ``bund_water`` are millimetres.

    ``sowing_var`` is the variable in the sowing store (default
    ``sowing``). ``initial_wc`` is ``FC``, ``WP`` or ``SAT`` on either
    soil mode. Status 1: sowing is ``<= 0``, the sowing date falls
    outside the climate ``time`` axis, or the soil pixel is NaN. Other
    final fields stay 0.

    ``clock`` turns on the multi-season calendar. ``planting_date`` and
    optional ``harvest_date`` are ``mm/dd``. Seasons repeat across the
    climate window, including a season that crosses 1 January.
    ``off_season`` keeps the water balance between seasons.
    ``fallow`` is the fallow ``FieldMngt`` vector. Adaptive planting
    uses ``plant_trigger``, ``plant_temp_thr``, ``plant_t_window``,
    ``plant_rain_thr``, ``plant_rain_window`` and ``plant_max_delay``.
    The soil-moisture trigger does not move the date. When ``clock`` is
    set, ``sowing`` may be omitted and every soil pixel is simulated.
    A ``YYYYDDD`` sowing raster stays the one-date input when ``clock``
    is omitted. Seasonal records go to group ``season``.

    ``backend`` is ``cpu`` or ``gpu``. ``tile`` is the tile edge in
    pixels. ``parallel`` runs one CPU thread per pixel; the GPU backend
    ignores it. ``evap_time_steps`` is the number of soil-evaporation
    substeps per day. ``max_season_days`` caps days after planting.
    Status 0: the crop reached maturity, the canopy died, the harvest
    date arrived, or days after planting reached ``max_season_days``.
    Status 2: ``CalendarType`` 2
    and growing degree-days never rise strictly above maturity, or that
    crossing falls on day 365 or later. A calendar-day crop
    (``CalendarType`` 1) keeps the calendar prepared in Python. Other
    final fields stay 0. Status 3: the climate series ended before
    maturity, canopy death, or the ``max_season_days`` cap.
    Status 4: non-finite weather needed by the GDD calendar or daily
    simulation. Other final fields stay 0 and all daily fields are NaN.
    """
    from aquacrop import Crop, Soil

    if (soil_name is None) == (soil_zarr is None):
        raise ValueError("provide exactly one of soil_name or soil_zarr")

    ds = open_climate(climate)
    clock_on = bool(clock and clock.get("planting_date"))
    if clock_on and sowing is None:
        sow = xr.DataArray(
            np.ones((ds.sizes["y"], ds.sizes["x"]), np.int32),
            dims=("y", "x"),
        )
    else:
        if sowing is None:
            raise ValueError("sowing is required when clock.planting_date is absent")
        sow = open_sowing(sowing, var=sowing_var)
    if sow.shape != (ds.sizes["y"], ds.sizes["x"]):
        raise ValueError(
            f"sowing grid {sow.shape} does not match climate grid "
            f"({ds.sizes['y']}, {ds.sizes['x']})")

    soil_grid: SoilGrid | None = None
    if soil_zarr is not None:
        soil_grid = open_soil(
            soil_zarr, ksat_unit=ksat_unit, scale_factors=scale_factors)
        validate_soil_grid(soil_grid, ds.sizes["y"], ds.sizes["x"])

    time = pd.DatetimeIndex(ds.time.values)
    sow_np = np.asarray(sow.values)
    if clock_on:
        plant_idx = np.where(sow_np > 0, 0, -1).astype(np.int64)
    else:
        plant_idx = sowing_to_plant_idx(sow_np, time)

    valid = sow_np > 0
    if not valid.any():
        raise ValueError("sowing grid has no valid (>0) pixels")
    if clock_on:
        year = int(time[0].year)
        nominal = time[0]
    else:
        year = int(np.median(sow_np[valid] // 1000))
        base_doy = int(np.median(sow_np[valid] % 1000))
        nominal = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(
            days=base_doy - 1)

    planting_mmdd = (
        str(clock["planting_date"]) if clock_on else nominal.strftime("%m/%d"))
    crop = Crop(
        crop_name, planting_date=planting_mmdd,
        harvest_date=None if not clock_on else clock.get("harvest_date"),
        SwitchGDD=int((clock or {}).get("switch_gdd", 0) or 0),
        SwitchGDDType=str((clock or {}).get("switch_gdd_type", "mean") or "mean"),
    )
    weather_df = pd.DataFrame({
        "Date": time,
        "MinTemp": np.nanmean(ds["tmin"].values, axis=(1, 2)),
        "MaxTemp": np.nanmean(ds["tmax"].values, axis=(1, 2)),
    })
    prepare_crop(crop)
    if clock_on and not crop.harvest_date:
        from aquagrid.params import _default_harvest_mmdd
        crop.harvest_date = _default_harvest_mmdd(
            crop, weather_df, time[0], planting_mmdd)
    if clock_on and crop.SwitchGDD == 1:
        apply_switch_gdd(crop, weather_df, time[0], time[-1])
    co2 = co2_concentration_for_year(year if not clock_on else int(time[0].year))
    cp = crop_params_array(crop, co2_conc=co2, prepared=True)
    clock_args = None
    if clock_on:
        plant_seasons, harvest_seasons = build_season_calendar(
            time, planting_mmdd, crop.harvest_date, crop=crop,
            weather_df=weather_df.assign(
                MinTemp=weather_df.MinTemp, MaxTemp=weather_df.MaxTemp))
        co2_day, fco2_day = fco2_by_day(crop, time)
        fallow = None if clock.get("fallow_fp") is None else clock.get("fallow_fp")
        clock_args = dict(
            clock_on=True,
            off_season=bool(clock.get("off_season", False)),
            plant_idx_seasons=plant_seasons,
            harvest_idx_seasons=harvest_seasons,
            fco2_day=fco2_day,
            co2_day=co2_day,
            fallow_fp=default_field_params() if fallow is None else fallow,
            plant_trigger=bool(clock.get("plant_trigger", False)),
            plant_temp_thr=(
                np.nan if clock.get("plant_temp_thr") is None
                else float(clock.get("plant_temp_thr"))),
            plant_t_window=int(clock.get("plant_t_window", 5) or 5),
            plant_rain_thr=(
                np.nan if clock.get("plant_rain_thr") is None
                else float(clock.get("plant_rain_thr"))),
            plant_rain_window=int(clock.get("plant_rain_window", 5) or 5),
            plant_max_delay=int(clock.get("plant_max_delay", 60) or 60),
        )
    if crop_zarr is not None:
        cube = _open_crop_cube(crop_zarr)
        if cube.sizes["y"] != ds.sizes["y"] or cube.sizes["x"] != ds.sizes["x"]:
            raise ValueError(
                f"crop cube {(cube.sizes['y'], cube.sizes['x'])} does not "
                f"match climate grid ({ds.sizes['y']}, {ds.sizes['x']})")
        cp = apply_crop_cube(cp, cube)
        zmax = float(np.nanmax(cp[:, :, C.CP_ZMAX]))
    else:
        zmax = float(crop.Zmax)

    z_gw = groundwater_depth_series(time, groundwater)
    if soil_grid is None:
        soil = Soil(soil_name)
        if fshape_cr is not None:
            soil.fshape_cr = float(fshape_cr)
        sp, prof = soil_params(soil, zmax=zmax)
        thini = initial_water_content(soil, initial_wc)
        soil_ctx = {"mode": "named", "sp": sp, "prof": prof, "thini": thini}
    else:
        soil_ctx = {
            "mode": "zarr",
            "grid": soil_grid,
            "zmax": zmax,
            "initial_wc": initial_wc,
            "fshape_cr": fshape_cr,
        }

    if ip is None:
        ip = default_irrigation_params()
    ip = np.asarray(ip, np.float64)
    if irrigation_zarr is not None:
        if ip.ndim != 1:
            raise ValueError(
                "irrigation_zarr overrides a uniform parameter vector")
        irr_cube = _open_irrigation_cube(irrigation_zarr)
        if (irr_cube.sizes["y"] != ds.sizes["y"]
                or irr_cube.sizes["x"] != ds.sizes["x"]):
            raise ValueError(
                f"irrigation cube {(irr_cube.sizes['y'], irr_cube.sizes['x'])} "
                f"does not match climate grid "
                f"({ds.sizes['y']}, {ds.sizes['x']})")
        ip = apply_irrigation_cube(ip, irr_cube)

    ny, nx = sow_np.shape
    if irrigation_schedule is not None:
        schedule = open_irrigation_schedule(
            irrigation_schedule, len(time), ny, nx, climate=ds)
    else:
        schedule = None
    methods = ip[:, :, C.IP_METHOD] if ip.ndim == 3 else ip[C.IP_METHOD]
    if np.any(methods == 3) and schedule is None:
        raise ValueError("irrigation method 3 needs irrigation.schedule")

    # initialise output stores (metadata only)
    output = Path(output)
    final_t, daily_t = _output_templates(time, ds.y.values, ds.x.values,
                                         save_daily)
    final_t.to_zarr(output, mode="w", compute=False)
    if daily_t is not None:
        daily_t.to_zarr(output, group="daily", mode="a", compute=False)
    n_seasons = 0 if clock_args is None else int(clock_args["plant_idx_seasons"].shape[0])
    if clock_on:
        _season_template(n_seasons, ds.y.values, ds.x.values).to_zarr(
            output, group="season", mode="a", compute=False)

    ny, nx = sow_np.shape
    for y0 in range(0, ny, tile):
        y1 = min(y0 + tile, ny)
        for x0 in range(0, nx, tile):
            x1 = min(x0 + tile, nx)
            _run_tile(ds, plant_idx, cp, ip, fp, gp, z_gw, schedule, soil_ctx, time,
                      y0, y1, x0, x1, output, backend, save_daily,
                      parallel, evap_time_steps, max_season_days, clock_args)
    return output


def _season_template(n_seasons, y, x):
    import dask.array as da

    ny, nx = len(y), len(x)
    season = np.arange(n_seasons)
    return xr.Dataset(
        {
            "dry_yield": (("season", "y", "x"),
                          da.zeros((n_seasons, ny, nx), chunks=(n_seasons, ny, nx),
                                   dtype=np.float32)),
            "fresh_yield": (("season", "y", "x"),
                            da.zeros((n_seasons, ny, nx), chunks=(n_seasons, ny, nx),
                                     dtype=np.float32)),
            "yield_pot": (("season", "y", "x"),
                          da.zeros((n_seasons, ny, nx), chunks=(n_seasons, ny, nx),
                                   dtype=np.float32)),
            "irr_cum": (("season", "y", "x"),
                        da.zeros((n_seasons, ny, nx), chunks=(n_seasons, ny, nx),
                                 dtype=np.float32)),
            "harvest_step": (("season", "y", "x"),
                             da.zeros((n_seasons, ny, nx), chunks=(n_seasons, ny, nx),
                                      dtype=np.int16)),
            "harvest_day": (("season", "y", "x"),
                            da.zeros((n_seasons, ny, nx), chunks=(n_seasons, ny, nx),
                                     dtype=np.int16)),
        },
        coords={"season": season, "y": y, "x": x},
    )


def _run_tile(ds, plant_idx, cp, ip, fp, gp, z_gw, schedule, soil_ctx, time,
              y0, y1, x0, x1, output, backend, save_daily,
              parallel, evap_time_steps, max_season_days, clock_args=None):
    tny, tnx = y1 - y0, x1 - x0
    npix = tny * tnx
    nt = len(time)

    sub = ds.isel(y=slice(y0, y1), x=slice(x0, x1))
    weather = {
        name: sub[name].values.astype(np.float64).reshape(nt, npix)
        for name in ("tmin", "tmax", "precip", "eto")
    }
    pidx = plant_idx[y0:y1, x0:x1].reshape(npix)
    if cp.ndim == 3:
        cp = cp[y0:y1, x0:x1].reshape(npix, cp.shape[-1])
    if ip.ndim == 3:
        ip = ip[y0:y1, x0:x1].reshape(npix, ip.shape[-1])
    if schedule is None:
        sched = None
    else:
        sched = np.ascontiguousarray(
            schedule[:, y0:y1, x0:x1].reshape(nt, npix), np.float64)

    if soil_ctx["mode"] == "named":
        sp, prof, thini = soil_ctx["sp"], soil_ctx["prof"], soil_ctx["thini"]
    else:
        tile_soil = soil_ctx["grid"].isel(y=slice(y0, y1), x=slice(x0, x1))
        sp, prof, thini, soil_ok = profiles_from_store(
            tile_soil, soil_ctx["zmax"], soil_ctx["initial_wc"])
        pidx = pidx.copy()
        pidx[~soil_ok] = -1
        shape = soil_ctx.get("fshape_cr")
        if shape is not None:
            sp = sp.copy()
            sp[:, C.SP_FSHAPE_CR] = float(shape)

    season_buf = None
    clock_kw = {}
    if clock_args is not None:
        season_buf = np.zeros((npix, C.MAX_SEASONS, C.NS_N), np.float64)
        clock_kw = dict(clock_args, season_out=season_buf)
    fin, daily = run_grid_arrays(
        tmin=weather["tmin"], tmax=weather["tmax"],
        prcp=weather["precip"], et0=weather["eto"],
        plant_idx=pidx, cp=cp, sp=sp, profile=prof, th_init=thini,
        ip=ip, fp=fp, gp=gp, z_gw=z_gw, schedule=sched,
        backend=backend, save_daily=save_daily, parallel=parallel,
        evap_time_steps=evap_time_steps, max_season_days=max_season_days,
        **clock_kw,
    )

    region = {"y": slice(y0, y1), "x": slice(x0, x1)}
    final_ds = xr.Dataset(
        {
            name: (("y", "x"),
                   fin[:, of].reshape(tny, tnx).astype(dt))
            for name, (of, dt) in FINAL_VARS.items()
        },
        coords={"y": ds.y.values[y0:y1], "x": ds.x.values[x0:x1]},
    )
    final_ds.drop_vars(["y", "x"]).to_zarr(output, region=region)

    if save_daily:
        daily_ds = xr.Dataset(
            {
                name: (("time", "y", "x"),
                       daily[od].reshape(nt, tny, tnx).astype(np.float32))
                for name, od in DAILY_VARS.items()
            },
            coords={"time": time,
                    "y": ds.y.values[y0:y1], "x": ds.x.values[x0:x1]},
        )
        daily_ds.drop_vars(["time", "y", "x"]).to_zarr(
            output, group="daily",
            region={"time": slice(0, nt), **region})

    if season_buf is not None:
        n_seasons = int(clock_args["plant_idx_seasons"].shape[0])

        def _season_field(index, dtype):
            return (season_buf[:, :n_seasons, index]
                    .reshape(tny, tnx, n_seasons)
                    .transpose(2, 0, 1)
                    .astype(dtype))

        season_ds = xr.Dataset(
            {
                "dry_yield": (("season", "y", "x"),
                              _season_field(C.NS_DRY_YIELD, np.float32)),
                "fresh_yield": (("season", "y", "x"),
                                _season_field(C.NS_FRESH_YIELD, np.float32)),
                "yield_pot": (("season", "y", "x"),
                              _season_field(C.NS_YIELD_POT, np.float32)),
                "irr_cum": (("season", "y", "x"),
                            _season_field(C.NS_IRR_CUM, np.float32)),
                "harvest_step": (("season", "y", "x"),
                                 _season_field(C.NS_HARVEST_STEP, np.int16)),
                "harvest_day": (("season", "y", "x"),
                                _season_field(C.NS_HARVEST_DAY, np.int16)),
            },
            coords={"season": np.arange(n_seasons),
                    "y": ds.y.values[y0:y1], "x": ds.x.values[x0:x1]},
        )
        season_ds.drop_vars(["season", "y", "x"]).to_zarr(
            output, group="season",
            region={"season": slice(0, n_seasons), **region})


def run_from_config(config: str | Path, backend: str | None = None) -> Path:
    """Run a gridded simulation described by a YAML config file.

    ``backend``, when passed, overrides the file. Keys and defaults:

    - ``climate``, ``sowing``, ``output`` — zarr paths
    - ``sowing_var`` (``sowing``) — variable name in the sowing store
    - ``initial_water_content`` (``FC``) — ``FC``, ``WP`` or ``SAT``
    - ``crop.name`` — AquaCrop crop; ``crop.zarr`` — optional cube
    - ``soil.name`` or ``soil.zarr`` — exactly one soil source
    - ``soil.ksat_unit`` (``cm/d``) — float hydraulic Ksat unit
    - ``soil.scale_factors`` — hydraulic multipliers; ignored otherwise
    - ``irrigation.method`` (0) — 0 rainfed, 1 soil-moisture targets,
      2 fixed interval, 3 schedule, 4 net, 5 constant depth
    - ``irrigation.wet_surf`` (100), ``irrigation.app_eff`` (100),
      ``irrigation.max_irr`` (25), ``irrigation.max_irr_season`` (10000)
    - ``irrigation.smt`` — four stage targets (% TAW); method 1
    - ``irrigation.interval`` (3) — days; method 2
    - ``irrigation.net_irr_smt`` (80) — method 4
    - ``irrigation.depth`` (0) — mm each day; method 5
    - ``irrigation.schedule`` — method-3 depth zarr; ``irrigation.zarr``
      — optional per-pixel parameter cube
    - ``field.bunds`` (false) — pond water behind bunds
    - ``field.z_bund`` (0) — bund height in metres
    - ``field.bund_water`` (0) — initial water in the bunds, millimetres
    - ``field.mulches`` (false) — reduce soil evaporation
    - ``field.mulch_pct`` (50) — percent of the surface covered
    - ``field.f_mulch`` (0.5) — evaporation reduction factor
    - ``field.sr_inhb`` (false) — inhibit curve-number runoff
    - ``field.curve_number_adj_pct`` (0) — percent shift of the curve number
    - ``soil.fshape_cr`` (16) — capillary-rise shape factor
    - ``soil.tile_drainage`` (false) — remove water above the drain target
    - ``soil.drain_depth`` — depth (m) at and below which tile drains act
    - ``soil.drain_target`` — water content (m3/m3); omitted means field capacity
    - ``soil.drain_coeff`` (1) — fraction of the excess removed per day
    - ``groundwater.water_table`` (false) — a water table is present
    - ``groundwater.method`` (``constant``) — ``constant`` holds each depth
      until the next date; ``variable`` interpolates between dates
    - ``groundwater.dates`` — observation dates
    - ``groundwater.values`` — water-table depth (m) on those dates
    - ``backend`` (``cpu``) — ``cpu`` or ``gpu``
    - ``options.save_daily`` (false), ``options.tile`` (128),
      ``options.parallel`` (true), ``options.evap_time_steps`` (20),
      ``options.max_season_days`` (400)

    Parameter meanings match ``run_grid``. Field layout and status codes
    are in ``docs/zarr-schema.md``.
    """
    import yaml

    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    opts = cfg.get("options", {})
    soil_cfg = cfg.get("soil") or {}
    irr_cfg = cfg.get("irrigation") or {}
    scale = soil_cfg.get("scale_factors")
    if scale is not None:
        scale = {str(k).lower(): float(v) for k, v in scale.items()}
    from aquacrop import FieldMngt, IrrigationManagement

    method = int(irr_cfg.get("method", 0))
    irr_kw = {
        "WetSurf": float(irr_cfg.get("wet_surf", 100)),
        "AppEff": float(irr_cfg.get("app_eff", 100)),
        "MaxIrr": float(irr_cfg.get("max_irr", 25)),
        "MaxIrrSeason": float(irr_cfg.get("max_irr_season", 10000)),
        "IrrInterval": int(irr_cfg.get("interval", 3)),
        "NetIrrSMT": float(irr_cfg.get("net_irr_smt", 80)),
        "depth": float(irr_cfg.get("depth", 0)),
    }
    smt = irr_cfg.get("smt")
    if smt is not None:
        irr_kw["SMT"] = [float(value) for value in smt]
    ip = irrigation_params_array(IrrigationManagement(method, **irr_kw))
    field_cfg = cfg.get("field") or {}
    fp = field_params_array(FieldMngt(
        bunds=bool(field_cfg.get("bunds", False)),
        z_bund=float(field_cfg.get("z_bund", 0)),
        bund_water=float(field_cfg.get("bund_water", 0)),
        mulches=bool(field_cfg.get("mulches", False)),
        mulch_pct=float(field_cfg.get("mulch_pct", 50)),
        f_mulch=float(field_cfg.get("f_mulch", 0.5)),
        sr_inhb=bool(field_cfg.get("sr_inhb", False)),
        curve_number_adj_pct=float(field_cfg.get("curve_number_adj_pct", 0)),
    ))
    from aquacrop import GroundWater

    gw_cfg = cfg.get("groundwater") or {}
    method = str(gw_cfg.get("method", "constant"))
    if method.lower() == "constant":
        method = "Constant"
    elif method.lower() == "variable":
        method = "Variable"
    groundwater = GroundWater(
        water_table="Y" if bool(gw_cfg.get("water_table", False)) else "N",
        method=method,
        dates=list(gw_cfg.get("dates") or []),
        values=[float(value) for value in (gw_cfg.get("values") or [])],
    )
    target = soil_cfg.get("drain_target")
    gp = np.zeros(C.GP_N, dtype=np.float64)
    gp[C.GP_WATER_TABLE] = 1.0 if groundwater.water_table == "Y" else 0.0
    gp[C.GP_TILE] = 1.0 if bool(soil_cfg.get("tile_drainage", False)) else 0.0
    depth = soil_cfg.get("drain_depth")
    gp[C.GP_DRAIN_DEPTH] = 0.0 if depth is None else float(depth)
    gp[C.GP_DRAIN_TARGET] = np.nan if target is None else float(target)
    gp[C.GP_DRAIN_COEFF] = float(soil_cfg.get("drain_coeff", 1.0))
    clock_cfg = cfg.get("clock") or {}
    planting = clock_cfg.get("planting_date")
    fallow_cfg = clock_cfg.get("fallow") or {}
    clock = None
    if planting:
        clock = {
            "planting_date": planting,
            "harvest_date": clock_cfg.get("harvest_date"),
            "off_season": bool(clock_cfg.get("off_season", False)),
            "switch_gdd": int(clock_cfg.get("switch_gdd", 0) or 0),
            "switch_gdd_type": clock_cfg.get("switch_gdd_type", "mean"),
            "plant_trigger": bool(clock_cfg.get("plant_trigger", False)),
            "plant_temp_thr": clock_cfg.get("plant_temp_thr"),
            "plant_t_window": clock_cfg.get("plant_t_window", 5),
            "plant_rain_thr": clock_cfg.get("plant_rain_thr"),
            "plant_rain_window": clock_cfg.get("plant_rain_window", 5),
            "plant_max_delay": clock_cfg.get("plant_max_delay", 60),
            "fallow_fp": field_params_array(FieldMngt(
                bunds=bool(fallow_cfg.get("bunds", False)),
                z_bund=float(fallow_cfg.get("z_bund", 0)),
                bund_water=float(fallow_cfg.get("bund_water", 0)),
                mulches=bool(fallow_cfg.get("mulches", False)),
                mulch_pct=float(fallow_cfg.get("mulch_pct", 50)),
                f_mulch=float(fallow_cfg.get("f_mulch", 0.5)),
                sr_inhb=bool(fallow_cfg.get("sr_inhb", False)),
                curve_number_adj_pct=float(
                    fallow_cfg.get("curve_number_adj_pct", 0)),
            )),
        }
    return run_grid(
        climate=cfg["climate"],
        sowing=cfg.get("sowing"),
        output=cfg["output"],
        crop_name=cfg["crop"]["name"],
        soil_name=soil_cfg.get("name"),
        soil_zarr=soil_cfg.get("zarr"),
        crop_zarr=(cfg.get("crop") or {}).get("zarr"),
        ksat_unit=soil_cfg.get("ksat_unit", "cm/d"),
        scale_factors=scale,
        sowing_var=cfg.get("sowing_var", "sowing"),
        initial_wc=cfg.get("initial_water_content", "FC"),
        backend=backend or cfg.get("backend", "cpu"),
        save_daily=bool(opts.get("save_daily", False)),
        tile=int(opts.get("tile", 128)),
        parallel=bool(opts.get("parallel", True)),
        evap_time_steps=int(opts.get("evap_time_steps", 20)),
        max_season_days=int(opts.get("max_season_days", 400)),
        ip=ip,
        fp=fp,
        gp=gp,
        groundwater=groundwater,
        fshape_cr=float(soil_cfg.get("fshape_cr", 16)),
        irrigation_zarr=irr_cfg.get("zarr"),
        irrigation_schedule=irr_cfg.get("schedule"),
        clock=clock,
    )
