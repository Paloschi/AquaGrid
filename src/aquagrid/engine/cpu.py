"""CPU backend: one prange thread per pixel, full season per thread."""

from __future__ import annotations

from numba import njit, prange

from aquagrid.kernels.constants import OF_STATUS, STATUS_NOT_SIMULATED
from aquagrid.kernels.loader import load_kernels

# Bound by get_runner before either runner is called. A module global, not a
# closure: Numba's cache key hashes closure cells, and the two parallel flags
# would otherwise share one nested function and one cache entry.
_run_pixel = None
_run_pixel_clock = None


def get_runner(parallel: bool = True):
    global _run_pixel, _run_pixel_clock
    if _run_pixel is None:
        kernels = load_kernels("cpu")
        _run_pixel = kernels["run_pixel"]
        _run_pixel_clock = kernels["run_pixel_clock"]
    if parallel:
        return _run_all_parallel
    return _run_all_serial


@njit(parallel=True, cache=True)
def _run_all_parallel(plant_idx, nt, tmin2d, tmax2d, prcp2d, et02d,
                      cp, sp, ip, fp, gp, schedule, z_gw, ncomp, nlayer,
                      dz, dzsum, z_mid, th_fc, th_s, th_wp, th_dry, ksat, tau,
                      acr, bcr, layer, penetrability, th_init,
                      th2d, thnew2d, flux2d, aer2d, thfcadj2d,
                      evap_time_steps, max_season_days,
                      out_final, save_daily, out_daily,
                      clock_on, off_season, plant_seasons, harvest_seasons,
                      n_seasons, fco2_day, co2_day, fallow_fp,
                      plant_trigger, plant_temp_thr, plant_t_window,
                      plant_rain_thr, plant_rain_window, plant_max_delay,
                      th_start, cp_day, plant_work, harvest_work, season_out):
    npix = plant_idx.shape[0]
    for p in prange(npix):
        pi = plant_idx[p]
        if pi < 0:
            out_final[p, OF_STATUS] = STATUS_NOT_SIMULATED
        elif clock_on != 0:
            _run_pixel_clock(
                p, nt, tmin2d, tmax2d, prcp2d, et02d,
                cp[p], sp[p], ip[p], fp[p], fallow_fp, gp[p], schedule, z_gw,
                ncomp, nlayer,
                dz, dzsum, z_mid, th_fc[p], th_s[p], th_wp[p], th_dry[p],
                ksat[p], tau[p], acr[p], bcr[p],
                layer, penetrability[p], th_init[p],
                th2d[p], thnew2d[p], flux2d[p], aer2d[p], thfcadj2d[p],
                th_start[p], cp_day[p], plant_work[p], harvest_work[p],
                fco2_day, co2_day, plant_seasons, harvest_seasons, n_seasons,
                off_season, plant_trigger, plant_temp_thr, plant_t_window,
                plant_rain_thr, plant_rain_window, plant_max_delay,
                evap_time_steps, out_final, save_daily, out_daily, season_out)
        else:
            _run_pixel(p, pi, nt, tmin2d, tmax2d, prcp2d, et02d,
                       cp[p], sp[p], ip[p], fp[p], gp[p], schedule, z_gw,
                       ncomp, nlayer,
                       dz, dzsum, z_mid, th_fc[p], th_s[p], th_wp[p], th_dry[p],
                       ksat[p], tau[p], acr[p], bcr[p],
                       layer, penetrability[p], th_init[p],
                       th2d[p], thnew2d[p], flux2d[p], aer2d[p], thfcadj2d[p],
                       evap_time_steps, max_season_days,
                       out_final, save_daily, out_daily)


@njit(parallel=False, cache=True)
def _run_all_serial(plant_idx, nt, tmin2d, tmax2d, prcp2d, et02d,
                    cp, sp, ip, fp, gp, schedule, z_gw, ncomp, nlayer,
                    dz, dzsum, z_mid, th_fc, th_s, th_wp, th_dry, ksat, tau,
                    acr, bcr, layer, penetrability, th_init,
                    th2d, thnew2d, flux2d, aer2d, thfcadj2d,
                    evap_time_steps, max_season_days,
                    out_final, save_daily, out_daily,
                    clock_on, off_season, plant_seasons, harvest_seasons,
                    n_seasons, fco2_day, co2_day, fallow_fp,
                    plant_trigger, plant_temp_thr, plant_t_window,
                    plant_rain_thr, plant_rain_window, plant_max_delay,
                    th_start, cp_day, plant_work, harvest_work, season_out):
    npix = plant_idx.shape[0]
    for p in prange(npix):
        pi = plant_idx[p]
        if pi < 0:
            out_final[p, OF_STATUS] = STATUS_NOT_SIMULATED
        elif clock_on != 0:
            _run_pixel_clock(
                p, nt, tmin2d, tmax2d, prcp2d, et02d,
                cp[p], sp[p], ip[p], fp[p], fallow_fp, gp[p], schedule, z_gw,
                ncomp, nlayer,
                dz, dzsum, z_mid, th_fc[p], th_s[p], th_wp[p], th_dry[p],
                ksat[p], tau[p], acr[p], bcr[p],
                layer, penetrability[p], th_init[p],
                th2d[p], thnew2d[p], flux2d[p], aer2d[p], thfcadj2d[p],
                th_start[p], cp_day[p], plant_work[p], harvest_work[p],
                fco2_day, co2_day, plant_seasons, harvest_seasons, n_seasons,
                off_season, plant_trigger, plant_temp_thr, plant_t_window,
                plant_rain_thr, plant_rain_window, plant_max_delay,
                evap_time_steps, out_final, save_daily, out_daily, season_out)
        else:
            _run_pixel(p, pi, nt, tmin2d, tmax2d, prcp2d, et02d,
                       cp[p], sp[p], ip[p], fp[p], gp[p], schedule, z_gw,
                       ncomp, nlayer,
                       dz, dzsum, z_mid, th_fc[p], th_s[p], th_wp[p], th_dry[p],
                       ksat[p], tau[p], acr[p], bcr[p],
                       layer, penetrability[p], th_init[p],
                       th2d[p], thnew2d[p], flux2d[p], aer2d[p], thfcadj2d[p],
                       evap_time_steps, max_season_days,
                       out_final, save_daily, out_daily)
