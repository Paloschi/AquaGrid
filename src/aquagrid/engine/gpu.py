"""GPU backend: numba.cuda, one thread per pixel, state on device.

All per-pixel state (soil water, scratch buffers, outputs) lives on the
device for the whole simulation; only the final/daily outputs are copied
back to the host at the end.
"""

from __future__ import annotations

from numba import cuda

from aquagrid.kernels.constants import OF_STATUS, STATUS_NOT_SIMULATED
from aquagrid.kernels.fp_round import disable_fma_contraction
from aquagrid.kernels.loader import load_kernels

_KERNEL = None
THREADS_PER_BLOCK = 64


def _get_kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL

    ns = load_kernels("gpu")
    run_pixel = ns["run_pixel"]
    run_pixel_clock = ns["run_pixel_clock"]
    disable_fma_contraction()

    @cuda.jit
    def run_all(plant_idx, nt, tmin2d, tmax2d, prcp2d, et02d,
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
        p = cuda.grid(1)
        if p >= plant_idx.shape[0]:
            return
        pi = plant_idx[p]
        if pi < 0:
            out_final[p, OF_STATUS] = STATUS_NOT_SIMULATED
        elif clock_on != 0:
            run_pixel_clock(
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
            run_pixel(p, pi, nt, tmin2d, tmax2d, prcp2d, et02d,
                      cp[p], sp[p], ip[p], fp[p], gp[p], schedule, z_gw,
                      ncomp, nlayer,
                      dz, dzsum, z_mid, th_fc[p], th_s[p], th_wp[p], th_dry[p],
                      ksat[p], tau[p], acr[p], bcr[p],
                      layer, penetrability[p], th_init[p],
                      th2d[p], thnew2d[p], flux2d[p], aer2d[p], thfcadj2d[p],
                      evap_time_steps, max_season_days,
                      out_final, save_daily, out_daily)

    _KERNEL = run_all
    return _KERNEL


def run_gpu(plant_idx, nt, tmin2d, tmax2d, prcp2d, et02d,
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
    """Device-transfer wrapper matching the CPU runner signature."""
    if not cuda.is_available():
        raise RuntimeError("CUDA GPU not available (numba.cuda)")

    kern = _get_kernel()
    npix = plant_idx.shape[0]

    d = cuda.to_device
    d_out_final = d(out_final)
    d_out_daily = d(out_daily)
    d_season = d(season_out)

    blocks = (npix + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    kern[blocks, THREADS_PER_BLOCK](
        d(plant_idx), nt, d(tmin2d), d(tmax2d), d(prcp2d), d(et02d),
        d(cp), d(sp), d(ip), d(fp), d(gp), d(schedule), d(z_gw),
        ncomp, nlayer,
        d(dz), d(dzsum), d(z_mid), d(th_fc), d(th_s), d(th_wp), d(th_dry),
        d(ksat), d(tau), d(acr), d(bcr), d(layer), d(penetrability), d(th_init),
        d(th2d), d(thnew2d), d(flux2d), d(aer2d), d(thfcadj2d),
        evap_time_steps, max_season_days,
        d_out_final, save_daily, d_out_daily,
        clock_on, off_season, d(plant_seasons), d(harvest_seasons),
        n_seasons, d(fco2_day), d(co2_day), d(fallow_fp),
        plant_trigger, plant_temp_thr, plant_t_window,
        plant_rain_thr, plant_rain_window, plant_max_delay,
        d(th_start), d(cp_day), d(plant_work), d(harvest_work), d_season,
    )
    cuda.synchronize()

    d_out_final.copy_to_host(out_final)
    d_season.copy_to_host(season_out)
    if save_daily:
        d_out_daily.copy_to_host(out_daily)
