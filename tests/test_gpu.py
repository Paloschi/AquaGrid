"""CPU vs GPU parity.

Skipped unless a CUDA device is available, or ``NUMBA_ENABLE_CUDASIM=1``
is set before Numba is imported. The simulator compiles the same CUDA
kernel and runs it on the CPU. CI sets that variable so this test is part
of the hosted matrix; a runner with a GPU should leave it unset and
execute the same test on the device.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aquagrid.engine.run import run_grid_arrays
from aquagrid.kernels import constants as C

cuda_available = False
try:
    from numba import cuda

    cuda_available = cuda.is_available()
except Exception:  # pragma: no cover
    pass

pytestmark = pytest.mark.skipif(
    not cuda_available,
    reason="no CUDA GPU available (set NUMBA_ENABLE_CUDASIM=1 to simulate)",
)

from test_parity import (  # noqa: E402
    FIELD_CASES,
    GW_CASES,
    IRRIGATION_CASES,
    _events_frame,
    assert_ospy_parity,
    run_grid_kernel,
    run_reference,
)


@pytest.fixture(scope="module")
def grid_inputs(weather_df):
    """A small multi-pixel problem with per-pixel sowing and a masked pixel."""
    from aquacrop import Crop, Soil

    from aquagrid.params import (
        co2_concentration_for_year,
        crop_params_array,
        initial_water_content,
        soil_params,
    )

    start = pd.Timestamp("2019/05/15")
    pi = int((weather_df.Date == start).idxmax())
    sub = weather_df.iloc[pi:].reset_index(drop=True)
    nt = len(sub)

    npix = 16
    rng = np.random.default_rng(7)
    plant_idx = rng.integers(0, 20, npix).astype(np.int64)
    plant_idx[3] = -1  # masked pixel

    # per-pixel weather perturbations so pixels are not identical
    base = np.stack([
        sub.MinTemp.to_numpy(), sub.MaxTemp.to_numpy(),
        sub.Precipitation.to_numpy(), sub.ReferenceET.to_numpy(),
    ])
    dt = rng.normal(0, 0.5, npix)
    fp = 1 + rng.normal(0, 0.05, npix)

    crop = Crop("Maize", planting_date="05/15")
    soil = Soil("SandyLoam")
    cp = crop_params_array(crop, co2_conc=co2_concentration_for_year(2019))
    sp, prof = soil_params(soil, zmax=crop.Zmax)
    thini = initial_water_content(soil, "FC")

    return dict(
        tmin=base[0][:, None] + dt[None, :],
        tmax=base[1][:, None] + dt[None, :],
        prcp=np.clip(base[2][:, None] * fp[None, :], 0, None),
        et0=np.clip(base[3][:, None] * fp[None, :], 0.1, None),
        plant_idx=plant_idx, cp=cp, sp=sp, profile=prof, th_init=thini,
        save_daily=True,
    )


def test_missing_weather_gpu_matches_cpu(grid_inputs):
    from aquacrop import Crop

    from aquagrid.params import crop_params_array

    crop = Crop("MaizeGDD", planting_date="05/15")
    inputs = dict(grid_inputs, cp=crop_params_array(crop, co2_conc=410),
                  max_season_days=10)
    inputs["tmin"] = inputs["tmin"].copy()
    inputs["et0"] = inputs["et0"].copy()
    # Day 30 is needed for the GDD calendar only.
    inputs["tmin"][30, 0] = -np.inf
    inputs["et0"][30, 1] = np.nan
    inputs["et0"][inputs["plant_idx"][2] + 5, 2] = np.inf
    fin, daily = run_grid_arrays(backend="cpu", parallel=False, **inputs)
    gpu_fin, gpu_daily = run_grid_arrays(backend="gpu", **inputs)
    np.testing.assert_array_equal(fin[:4, C.OF_STATUS], [4, 0, 4, 1])
    np.testing.assert_array_equal(gpu_fin[:, C.OF_STATUS], fin[:, C.OF_STATUS])
    assert np.isnan(daily[:, :, [0, 2]]).all()
    assert np.isnan(gpu_daily[:, :, [0, 2]]).all()


def test_gpu_matches_cpu(grid_inputs):
    fin_cpu, day_cpu = run_grid_arrays(backend="cpu", parallel=False,
                                       **grid_inputs)
    fin_gpu, day_gpu = run_grid_arrays(backend="gpu", **grid_inputs)

    # status/flags must be identical
    assert np.array_equal(fin_cpu[:, C.OF_STATUS], fin_gpu[:, C.OF_STATUS])
    assert fin_cpu[3, C.OF_STATUS] == C.STATUS_NOT_SIMULATED

    # numeric outputs: tiny FMA-level differences allowed
    np.testing.assert_allclose(fin_gpu, fin_cpu, rtol=1e-9, atol=1e-9)

    assert np.array_equal(np.isnan(day_cpu), np.isnan(day_gpu))
    m = ~np.isnan(day_cpu)
    np.testing.assert_allclose(day_gpu[m], day_cpu[m], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    "crop_name,soil_name,planting,method,options", IRRIGATION_CASES)
def test_gpu_irrigation_matches_ospy(weather_df, crop_name, soil_name,
                                     planting, method, options):
    """Methods 1–5 match AquaCrop-OSPy on the CUDA kernel, including IrrDay."""
    from aquacrop import IrrigationManagement

    irrigation = IrrigationManagement(method, **options)
    model = run_reference(
        weather_df, crop_name, soil_name, planting, irrigation=irrigation)
    fin, daily, _nt = run_grid_kernel(
        weather_df, crop_name, soil_name, planting,
        irrigation=irrigation, backend="gpu")
    assert_ospy_parity(model, fin, daily)
    assert fin[0, C.OF_IRR_CUM] > 0


def test_gpu_schedule_matches_ospy(weather_df):
    from aquacrop import IrrigationManagement

    planting = "2019/05/15"
    events = [("2019-06-10", 20.0), ("2019-07-20", 15.0), ("2019-08-15", 25.0)]
    schedule, frame = _events_frame(weather_df, planting, events)
    irrigation = IrrigationManagement(
        3, Schedule=frame, MaxIrr=40, AppEff=80, WetSurf=70)
    model = run_reference(
        weather_df, "Maize", "SandyLoam", planting, irrigation=irrigation)
    fin, daily, _nt = run_grid_kernel(
        weather_df, "Maize", "SandyLoam", planting,
        irrigation=irrigation, schedule=schedule, backend="gpu")
    assert_ospy_parity(model, fin, daily)
    assert fin[0, C.OF_IRR_CUM] == pytest.approx(20 + 15 + 25)


def test_gpu_day1_pre_irrigation_matches_ospy(weather_df):
    from aquacrop import InitialWaterContent, IrrigationManagement

    planting = "2019/06/01"
    irrigation = IrrigationManagement(4, NetIrrSMT=70)
    initial = InitialWaterContent(value=["WP"])
    model = run_reference(
        weather_df, "SoybeanGDD", "ClayLoam", planting,
        irrigation=irrigation, initial_wc=initial)
    fin, daily, _nt = run_grid_kernel(
        weather_df, "SoybeanGDD", "ClayLoam", planting,
        irrigation=irrigation, initial_wc="WP", backend="gpu")
    assert_ospy_parity(model, fin, daily)
    assert daily[C.OD_IRR, 0, 0] > 1.0


@pytest.mark.parametrize("name,soil_name,options", FIELD_CASES)
def test_gpu_field_management_matches_ospy(weather_df, name, soil_name, options):
    """Field management matches AquaCrop-OSPy on the CUDA kernel."""
    from aquacrop import FieldMngt

    planting = "2019/05/15"
    field = FieldMngt(**options)
    model = run_reference(
        weather_df, "Maize", soil_name, planting, field=field)
    fin, daily, _nt = run_grid_kernel(
        weather_df, "Maize", soil_name, planting,
        field=field, backend="gpu")
    assert_ospy_parity(model, fin, daily)
    if name == "bunds":
        flux = model._outputs.water_flux
        assert float(flux["surface_storage"].max()) > 0.0
        assert float(flux["Runoff"].sum()) > 0.0


@pytest.mark.parametrize("name,soil_name,depth,method", GW_CASES)
def test_gpu_groundwater_matches_ospy(weather_df, name, soil_name, depth, method):
    """Water-table cases match AquaCrop-OSPy on the CUDA kernel."""
    from aquacrop import GroundWater

    planting = "2019/05/15"
    start = pd.Timestamp(planting)
    if name == "constant":
        groundwater = GroundWater("Y", "Constant", [start], [depth])
    else:
        later = start + pd.Timedelta(days=60)
        groundwater = GroundWater("Y", method, [start, later], [0.5, 1.4])
    model = run_reference(
        weather_df, "Maize", soil_name, planting, groundwater=groundwater)
    fin, daily, _nt = run_grid_kernel(
        weather_df, "Maize", soil_name, planting,
        groundwater=groundwater, backend="gpu")
    assert_ospy_parity(model, fin, daily)


@pytest.mark.parametrize("case", [
    "two_seasons", "year_cross", "off_season_on", "off_season_off",
    "harvest", "adaptive", "switch_gdd",
])
def test_gpu_clock_matches_ospy(weather_df, case):
    """Multi-season clock cases match AquaCrop-OSPy on the CUDA kernel."""
    from test_clock import assert_season_parity, run_clock_kernel, run_ospy_clock

    if case == "two_seasons":
        crop_kw, start, end, off = {}, "2019/05/15", "2021/04/19", False
        planting = "05/15"
    elif case == "year_cross":
        crop_kw, start, end, off = {}, "2019/10/01", "2020/06/30", False
        planting = "10/01"
    elif case == "off_season_on":
        crop_kw, start, end, off = {}, "2019/05/01", "2021/04/19", True
        planting = "05/15"
    elif case == "off_season_off":
        crop_kw, start, end, off = {}, "2019/05/01", "2021/04/19", False
        planting = "05/15"
    elif case == "harvest":
        crop_kw, start, end, off = {"harvest_date": "07/01"}, "2019/05/15", "2019/10/31", False
        planting = "05/15"
    elif case == "adaptive":
        crop_kw = dict(PlantTrigger=True, PlantTempThr=16.0, PlantTWindow=5,
                       PlantRainThr=10.0, PlantRainWindow=5, PlantMaxDelay=30)
        start, end, off, planting = "2019/05/15", "2021/04/19", False, "05/15"
    else:
        crop_kw, start, end, off = {"SwitchGDD": 1}, "2019/05/15", "2019/12/31", False
        planting = "05/15"

    from aquacrop import Crop

    model = run_ospy_clock(
        weather_df, Crop("Maize", planting, **crop_kw),
        sim_start=start, sim_end=end, off_season=off)
    _fin, _daily, seasons, time = run_clock_kernel(
        weather_df, Crop("Maize", planting, **crop_kw),
        sim_start=start, sim_end=end, off_season=off, backend="gpu")
    assert_season_parity(model, seasons, time)


def test_gpu_tile_drainage_matches_ospy(weather_df):
    """Tile drainage matches AquaCrop-OSPy on the CUDA kernel."""
    from aquacrop import InitialWaterContent, Soil

    planting = "2019/06/01"
    soil = Soil(
        "Clay", tile_drainage=True, drain_depth=0.4,
        drain_target=0.20, drain_coeff=0.5)
    initial = InitialWaterContent(value=["SAT"])
    model = run_reference(
        weather_df, "Maize", "Clay", planting, soil=soil, initial_wc=initial)
    fin, daily, _nt = run_grid_kernel(
        weather_df, "Maize", "Clay", planting, soil=Soil(
            "Clay", tile_drainage=True, drain_depth=0.4,
            drain_target=0.20, drain_coeff=0.5),
        initial_wc="SAT", backend="gpu")
    assert_ospy_parity(model, fin, daily)
