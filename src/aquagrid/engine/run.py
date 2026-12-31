"""Backend-agnostic grid runner operating on flat pixel arrays."""

from __future__ import annotations

import numpy as np

from aquagrid.kernels.constants import (
    CP_N, FP_N, GP_N, IP_N, MAX_SEASONS, NS_N, OD_N, OF_N,
)
from aquagrid.params import (
    default_field_params, default_groundwater_params, default_irrigation_params,
)

_HYDRAULIC = (
    "th_fc", "th_s", "th_wp", "th_dry", "ksat", "tau", "acr", "bcr",
    "penetrability",
)
_GEOMETRY = ("dz", "dzsum", "z_mid", "layer")


def _pixel_rows(arr: np.ndarray, npix: int, name: str) -> np.ndarray:
    """Broadcast a 1-D ``(n,)`` vector to ``(npix, n)``, or check a 2-D array."""
    a = np.ascontiguousarray(arr, np.float64)
    if a.ndim == 1:
        out = np.empty((npix, a.shape[0]), dtype=np.float64)
        out[:] = a
        return out
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got shape {a.shape}")
    if a.shape[0] != npix:
        raise ValueError(
            f"{name} shape {a.shape} does not match npixel={npix}")
    return a


def run_grid_arrays(
    *,
    tmin: np.ndarray,
    tmax: np.ndarray,
    prcp: np.ndarray,
    et0: np.ndarray,
    plant_idx: np.ndarray,
    cp: np.ndarray,
    sp: np.ndarray,
    profile: dict[str, np.ndarray],
    th_init: np.ndarray,
    ip: np.ndarray | None = None,
    fp: np.ndarray | None = None,
    gp: np.ndarray | None = None,
    z_gw: np.ndarray | None = None,
    schedule: np.ndarray | None = None,
    backend: str = "cpu",
    save_daily: bool = False,
    evap_time_steps: int = 20,
    max_season_days: int = 400,
    parallel: bool = True,
    clock_on: bool = False,
    off_season: bool = False,
    plant_idx_seasons: np.ndarray | None = None,
    harvest_idx_seasons: np.ndarray | None = None,
    fco2_day: np.ndarray | None = None,
    co2_day: np.ndarray | None = None,
    fallow_fp: np.ndarray | None = None,
    plant_trigger: bool = False,
    plant_temp_thr: float = np.nan,
    plant_t_window: int = 5,
    plant_rain_thr: float = np.nan,
    plant_rain_window: int = 5,
    plant_max_delay: int = 60,
    season_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run one AquaCrop season for every pixel.

    Arguments:
        tmin/tmax/prcp/et0: weather arrays, shape (time, npixel), float64.
        plant_idx: (npixel,) int64 index into the time axis of the sowing
            date for each pixel; negative = do not simulate.
        cp: crop parameters, shape (CP_N,) shared or (npixel, CP_N).
        sp: soil scalars, shape (SP_N,) shared or (npixel, SP_N).
        profile: per-compartment arrays. Geometry (``dz``, ``dzsum``,
            ``layer``) is 1-D ``(ncomp,)``. Hydraulic properties may be
            ``(ncomp,)`` (shared) or ``(npixel, ncomp)``.
        th_init: ``(ncomp,)`` or ``(npixel, ncomp)`` initial θ.
        ip: irrigation parameters, shape (IP_N,) shared or (npixel, IP_N).
            ``None`` is rainfed (method 0).
        fp: field-management parameters, shape (FP_N,) shared or
            (npixel, FP_N). ``None`` leaves field management off.
        gp: groundwater and tile-drainage parameters, shape (GP_N,)
            shared or (npixel, GP_N). ``None`` leaves both off.
        z_gw: water-table depth (m), shape (time,) or (time, npixel).
            ``None`` is an unused series. Read only when the water table
            flag in ``gp`` is on.
        schedule: method-3 depths (mm), shape (time, npixel). ``None``
            is an all-zero schedule. Other methods do not read it.

    Returns:
        (out_final (npixel, OF_N), out_daily (OD_N, time, npixel) or None)
    """
    nt, npix = tmin.shape
    ncomp = profile["dz"].shape[0]
    nlayer = int(np.unique(profile["layer"]).shape[0])

    f8 = np.float64
    tmin = np.ascontiguousarray(tmin, f8)
    tmax = np.ascontiguousarray(tmax, f8)
    prcp = np.ascontiguousarray(prcp, f8)
    et0 = np.ascontiguousarray(et0, f8)
    plant_idx = np.ascontiguousarray(plant_idx, np.int64)

    cp2 = _pixel_rows(cp, npix, "cp")
    if cp2.shape[1] != CP_N:
        raise ValueError(f"cp has {cp2.shape[1]} parameters, expected {CP_N}")
    sp2 = _pixel_rows(sp, npix, "sp")
    if ip is None:
        ip = default_irrigation_params()
    ip2 = _pixel_rows(ip, npix, "ip")
    if ip2.shape[1] != IP_N:
        raise ValueError(f"ip has {ip2.shape[1]} parameters, expected {IP_N}")
    if fp is None:
        fp = default_field_params()
    fp2 = _pixel_rows(fp, npix, "fp")
    if fp2.shape[1] != FP_N:
        raise ValueError(f"fp has {fp2.shape[1]} parameters, expected {FP_N}")
    if gp is None:
        gp = default_groundwater_params()
    gp2 = _pixel_rows(gp, npix, "gp")
    if gp2.shape[1] != GP_N:
        raise ValueError(f"gp has {gp2.shape[1]} parameters, expected {GP_N}")
    if z_gw is None:
        z_gw = np.zeros((nt, npix), f8)
    else:
        z_gw = np.ascontiguousarray(z_gw, f8)
        if z_gw.ndim == 1:
            if z_gw.shape != (nt,):
                raise ValueError(
                    f"z_gw length {z_gw.shape[0]} does not match time={nt}")
            z_gw = np.repeat(z_gw[:, None], npix, axis=1)
        elif z_gw.shape != (nt, npix):
            raise ValueError(
                f"z_gw shape {z_gw.shape} does not match ({nt}, {npix})")
    if schedule is None:
        schedule = np.zeros((nt, npix), f8)
    else:
        schedule = np.ascontiguousarray(schedule, f8)
        if schedule.shape != (nt, npix):
            raise ValueError(
                f"schedule shape {schedule.shape} does not match "
                f"({nt}, {npix})")
    thini = _pixel_rows(th_init, npix, "th_init")
    hyd = {k: _pixel_rows(profile[k], npix, k) for k in _HYDRAULIC}
    for k in _HYDRAULIC:
        if hyd[k].shape[1] != ncomp:
            raise ValueError(
                f"profile[{k!r}] ncomp {hyd[k].shape[1]} != dz {ncomp}")
    geom = {k: np.ascontiguousarray(profile[k], f8) for k in _GEOMETRY}

    # per-pixel scratch
    th2d = np.zeros((npix, ncomp), f8)
    thnew2d = np.zeros((npix, ncomp), f8)
    flux2d = np.zeros((npix, ncomp), f8)
    aer2d = np.zeros((npix, ncomp), f8)
    thfcadj2d = np.zeros((npix, ncomp), f8)

    out_final = np.zeros((npix, OF_N), f8)
    if save_daily:
        out_daily = np.full((OD_N, nt, npix), np.nan, f8)
    else:
        out_daily = np.zeros((OD_N, 1, 1), f8)

    if season_out is None:
        season_buf = np.zeros((npix, MAX_SEASONS, NS_N), f8)
    else:
        season_buf = np.ascontiguousarray(season_out, f8)
        if season_buf.shape != (npix, MAX_SEASONS, NS_N):
            raise ValueError(
                f"season_out shape {season_buf.shape} does not match "
                f"({npix}, {MAX_SEASONS}, {NS_N})")
    if plant_idx_seasons is None:
        plant_seasons = np.zeros(1, np.int64)
    else:
        plant_seasons = np.ascontiguousarray(plant_idx_seasons, np.int64)
    if harvest_idx_seasons is None:
        harvest_seasons = np.zeros(1, np.int64)
    else:
        harvest_seasons = np.ascontiguousarray(harvest_idx_seasons, np.int64)
    n_seasons = int(plant_seasons.shape[0]) if clock_on else 0
    if clock_on and harvest_seasons.shape[0] != n_seasons:
        raise ValueError("planting and harvest season counts differ")
    if n_seasons > MAX_SEASONS:
        raise ValueError(f"at most {MAX_SEASONS} seasons")
    if fco2_day is None:
        fco2_series = np.ones(nt, f8)
    else:
        fco2_series = np.ascontiguousarray(fco2_day, f8)
    if co2_day is None:
        co2_series = np.zeros(nt, f8)
    else:
        co2_series = np.ascontiguousarray(co2_day, f8)
    if fallow_fp is None:
        fallow = default_field_params()
    else:
        fallow = np.ascontiguousarray(fallow_fp, f8)
    th_start = np.zeros((npix, ncomp), f8)
    cp_day = np.zeros((npix, CP_N), f8)
    plant_work = np.zeros((npix, MAX_SEASONS), np.int64)
    harvest_work = np.zeros((npix, MAX_SEASONS), np.int64)

    args = (
        plant_idx, nt, tmin, tmax, prcp, et0,
        cp2, sp2, ip2, fp2, gp2, schedule, z_gw,
        ncomp, nlayer,
        geom["dz"], geom["dzsum"], geom["z_mid"],
        hyd["th_fc"], hyd["th_s"], hyd["th_wp"], hyd["th_dry"],
        hyd["ksat"], hyd["tau"], hyd["acr"], hyd["bcr"],
        geom["layer"], hyd["penetrability"], thini,
        th2d, thnew2d, flux2d, aer2d, thfcadj2d,
        int(evap_time_steps), int(max_season_days),
        out_final, save_daily, out_daily,
        1 if clock_on else 0, 1 if off_season else 0,
        plant_seasons, harvest_seasons, n_seasons,
        fco2_series, co2_series, fallow,
        1 if plant_trigger else 0, float(plant_temp_thr), int(plant_t_window),
        float(plant_rain_thr), int(plant_rain_window), int(plant_max_delay),
        th_start, cp_day, plant_work, harvest_work, season_buf,
    )

    if backend == "cpu":
        from aquagrid.engine.cpu import get_runner

        get_runner(parallel=parallel)(*args)
    elif backend == "gpu":
        from aquagrid.engine.gpu import run_gpu

        run_gpu(*args)
    else:
        raise ValueError(f"unknown backend: {backend!r}")

    if season_out is not None:
        season_out[:] = season_buf
    return out_final, (out_daily if save_daily else None)
