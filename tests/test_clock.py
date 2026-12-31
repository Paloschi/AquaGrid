"""Multi-season clock parity against AquaCrop-OSPy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aquacrop import AquaCropModel, Crop, InitialWaterContent, Soil

from aquagrid.engine.run import run_grid_arrays
from aquagrid.kernels import constants as C
from aquagrid.params import (
    apply_switch_gdd,
    build_season_calendar,
    co2_concentration_for_year,
    crop_params_array,
    default_field_params,
    default_irrigation_params,
    fco2_by_day,
    field_params_array,
    groundwater_depth_series,
    groundwater_params_array,
    initial_water_content,
    soil_params,
)


def run_ospy_clock(weather_df, crop, *, sim_start=None, sim_end=None,
                   off_season=False, fallow=None, field=None, soil=None,
                   initial_wc=None):
    start = pd.Timestamp(sim_start or weather_df.Date.iloc[0])
    end = pd.Timestamp(sim_end or weather_df.Date.iloc[-1])
    if soil is None:
        soil = Soil("SandyLoam")
    if initial_wc is None:
        initial_wc = InitialWaterContent(value=["FC"])
    model = AquaCropModel(
        sim_start_time=start.strftime("%Y/%m/%d"),
        sim_end_time=end.strftime("%Y/%m/%d"),
        weather_df=weather_df,
        soil=soil,
        crop=crop,
        initial_water_content=initial_wc,
        field_management=field,
        fallow_field_management=fallow,
        off_season=off_season,
    )
    model.run_model(till_termination=True)
    return model


def run_clock_kernel(weather_df, crop, *, sim_start=None, sim_end=None,
                     off_season=False, fallow=None, field=None, soil=None,
                     backend="cpu"):
    start = pd.Timestamp(sim_start or weather_df.Date.iloc[0])
    end = pd.Timestamp(sim_end or weather_df.Date.iloc[-1])
    mask = (weather_df.Date >= start) & (weather_df.Date <= end)
    sub = weather_df.loc[mask].reset_index(drop=True)
    time = pd.DatetimeIndex(sub.Date)

    from aquagrid.params import prepare_crop

    prepare_crop(crop)
    if not crop.harvest_date:
        from aquagrid.params import _default_harvest_mmdd
        crop.harvest_date = _default_harvest_mmdd(
            crop, sub, start, crop.planting_date)
    if getattr(crop, "SwitchGDD", 0) == 1 and crop.CalendarType == 1:
        apply_switch_gdd(crop, sub, start, end)
    harvest = crop.harvest_date
    plant_idx, harvest_idx = build_season_calendar(
        time, crop.planting_date, harvest, crop=crop, weather_df=sub)

    co2_day, fco2_day = fco2_by_day(crop, time)
    cp = crop_params_array(crop, co2_conc=float(co2_day[0]), prepared=True)
    if soil is None:
        soil = Soil("SandyLoam")
    sp, prof = soil_params(soil, zmax=crop.Zmax)
    thini = initial_water_content(soil, "FC")
    fp = default_field_params() if field is None else field_params_array(field)
    fallow_fp = (
        default_field_params() if fallow is None else field_params_array(fallow))
    gp = groundwater_params_array(None, soil)
    series = groundwater_depth_series(time, None)

    trigger = bool(getattr(crop, "PlantTrigger", False))
    temp_thr = getattr(crop, "PlantTempThr", None)
    rain_thr = getattr(crop, "PlantRainThr", None)
    seasons = np.zeros((1, C.MAX_SEASONS, C.NS_N), np.float64)
    fin, daily = run_grid_arrays(
        tmin=sub.MinTemp.to_numpy()[:, None],
        tmax=sub.MaxTemp.to_numpy()[:, None],
        prcp=sub.Precipitation.to_numpy()[:, None],
        et0=sub.ReferenceET.to_numpy()[:, None],
        plant_idx=np.array([0], np.int64),
        cp=cp, sp=sp, profile=prof, th_init=thini,
        ip=default_irrigation_params(), fp=fp, gp=gp, z_gw=series,
        save_daily=True, parallel=False, backend=backend,
        clock_on=True, off_season=off_season,
        plant_idx_seasons=plant_idx, harvest_idx_seasons=harvest_idx,
        fco2_day=fco2_day, co2_day=co2_day, fallow_fp=fallow_fp,
        plant_trigger=trigger,
        plant_temp_thr=np.nan if temp_thr is None else float(temp_thr),
        plant_t_window=int(getattr(crop, "PlantTWindow", 5) or 5),
        plant_rain_thr=np.nan if rain_thr is None else float(rain_thr),
        plant_rain_window=int(getattr(crop, "PlantRainWindow", 5) or 5),
        plant_max_delay=int(getattr(crop, "PlantMaxDelay", 60) or 60),
        season_out=seasons,
    )
    return fin, daily, seasons, time


def assert_season_parity(model, seasons, time, pixel=0):
    stats = model.get_simulation_results()
    n = len(stats)
    assert n >= 1
    for i in range(n):
        row = stats.iloc[i]
        harvest_date = pd.Timestamp(row["Harvest Date (YYYY/MM/DD)"])
        harvest_step = int(row["Harvest Date (Step)"])
        assert int(seasons[pixel, i, C.NS_HARVEST_STEP]) == harvest_step
        day = int(seasons[pixel, i, C.NS_HARVEST_DAY])
        if day < len(time):
            got = time[day]
        else:
            got = time[-1] + pd.Timedelta(days=day - len(time) + 1)
        assert got == harvest_date
        assert seasons[pixel, i, C.NS_DRY_YIELD] == pytest.approx(
            float(row["Dry yield (tonne/ha)"]), rel=1e-12, abs=1e-12)
        assert seasons[pixel, i, C.NS_FRESH_YIELD] == pytest.approx(
            float(row["Fresh yield (tonne/ha)"]), rel=1e-12, abs=1e-12)
        assert seasons[pixel, i, C.NS_YIELD_POT] == pytest.approx(
            float(row["Yield potential (tonne/ha)"]), rel=1e-12, abs=1e-12)
        assert seasons[pixel, i, C.NS_IRR_CUM] == pytest.approx(
            float(row["Seasonal irrigation (mm)"]), rel=1e-12, abs=1e-12)
    assert int(seasons[pixel, n, C.NS_HARVEST_STEP]) == 0 or n == C.MAX_SEASONS


def test_one_season_rainfed_stays_bit_exact(weather_df):
    """The YYYYDDD one-season path is unchanged."""
    from test_parity import run_grid_kernel, run_reference, assert_ospy_parity

    planting = "2019/05/15"
    model = run_reference(weather_df, "Maize", "SandyLoam", planting)
    fin, daily, _nt = run_grid_kernel(
        weather_df, "Maize", "SandyLoam", planting)
    assert_ospy_parity(model, fin, daily)
    fin2, daily2, _nt = run_grid_kernel(
        weather_df, "Maize", "SandyLoam", planting)
    np.testing.assert_array_equal(fin, fin2)
    np.testing.assert_array_equal(daily, daily2)


def test_two_seasons_parity(weather_df):
    crop = Crop("Maize", "05/15")
    model = run_ospy_clock(
        weather_df, crop, sim_start="2019/05/15", sim_end="2021/04/19")
    _fin, _daily, seasons, time = run_clock_kernel(
        weather_df, Crop("Maize", "05/15"),
        sim_start="2019/05/15", sim_end="2021/04/19")
    assert len(model.get_simulation_results()) == 2
    assert_season_parity(model, seasons, time)


def test_year_crossing_season_parity(weather_df):
    crop = Crop("Maize", "10/01")
    model = run_ospy_clock(
        weather_df, crop, sim_start="2019/10/01", sim_end="2020/06/30")
    _fin, _daily, seasons, time = run_clock_kernel(
        weather_df, Crop("Maize", "10/01"),
        sim_start="2019/10/01", sim_end="2020/06/30")
    assert_season_parity(model, seasons, time)
    harvest = pd.Timestamp(
        model.get_simulation_results()["Harvest Date (YYYY/MM/DD)"].iloc[0])
    assert harvest.year == 2020


@pytest.mark.parametrize("off_season", [False, True])
def test_off_season_parity(weather_df, off_season):
    crop = Crop("Maize", "05/15")
    model = run_ospy_clock(
        weather_df, crop, sim_start="2019/05/01", sim_end="2021/04/19",
        off_season=off_season)
    _fin, _daily, seasons, time = run_clock_kernel(
        weather_df, Crop("Maize", "05/15"),
        sim_start="2019/05/01", sim_end="2021/04/19",
        off_season=off_season)
    assert_season_parity(model, seasons, time)
    if off_season:
        # Off-season water balance before the first planting changes season 1.
        dry = Crop("Maize", "05/15")
        skipped = run_ospy_clock(
            weather_df, dry, sim_start="2019/05/01", sim_end="2021/04/19",
            off_season=False)
        assert float(model.get_simulation_results()["Dry yield (tonne/ha)"].iloc[0]) != (
            float(skipped.get_simulation_results()["Dry yield (tonne/ha)"].iloc[0]))


def test_harvest_date_before_maturity_parity(weather_df):
    crop = Crop("Maize", "05/15", harvest_date="07/01")
    model = run_ospy_clock(
        weather_df, crop, sim_start="2019/05/15", sim_end="2019/10/31")
    _fin, _daily, seasons, time = run_clock_kernel(
        weather_df, Crop("Maize", "05/15", harvest_date="07/01"),
        sim_start="2019/05/15", sim_end="2019/10/31")
    assert_season_parity(model, seasons, time)
    stats = model.get_simulation_results()
    assert pd.Timestamp(stats["Harvest Date (YYYY/MM/DD)"].iloc[0]) == pd.Timestamp(
        "2019-07-01")
    assert float(stats["Dry yield (tonne/ha)"].iloc[0]) == 0.0


def test_adaptive_planting_parity(weather_df):
    kwargs = dict(
        PlantTrigger=True, PlantTempThr=16.0, PlantTWindow=5,
        PlantRainThr=10.0, PlantRainWindow=5, PlantMaxDelay=30)
    model = run_ospy_clock(
        weather_df, Crop("Maize", "05/15", **kwargs),
        sim_start="2019/05/15", sim_end="2021/04/19")
    _fin, _daily, seasons, time = run_clock_kernel(
        weather_df, Crop("Maize", "05/15", **kwargs),
        sim_start="2019/05/15", sim_end="2021/04/19")
    assert_season_parity(model, seasons, time)
    assert model._clock_struct.planting_dates[0] > pd.Timestamp("2019-05-15")


def test_adaptive_planting_disabled_keeps_the_date(weather_df):
    crop = Crop("Maize", "05/15", PlantTrigger=False, PlantTempThr=16.0,
                PlantMaxDelay=30)
    model = run_ospy_clock(
        weather_df, crop, sim_start="2019/05/15", sim_end="2019/12/31")
    _fin, _daily, seasons, time = run_clock_kernel(
        weather_df, Crop("Maize", "05/15", PlantTrigger=False,
                         PlantTempThr=16.0, PlantMaxDelay=30),
        sim_start="2019/05/15", sim_end="2019/12/31")
    assert model._clock_struct.planting_dates[0] == pd.Timestamp("2019-05-15")
    assert_season_parity(model, seasons, time)


def test_soil_moisture_trigger_does_not_move_planting(weather_df):
    """Issue #41: the soil-moisture trigger does not change the date."""
    crop = Crop("Maize", "05/15", PlantTrigger=True, PlantSMThr=0.3,
                PlantMaxDelay=30)
    _fin, _daily, seasons, time = run_clock_kernel(
        weather_df, crop, sim_start="2019/05/15", sim_end="2019/12/31")
    # Nominal planting 2019-05-15 is index 14 of the 2019-05-01 series.
    plant = pd.Timestamp("2019-05-15")
    harvest_step = int(seasons[0, 0, C.NS_HARVEST_STEP])
    harvest_day = time[harvest_step]
    # Maturity is 132 days after planting, so the last growing day is
    # 131 days after 15 May when the date does not slip.
    assert harvest_day == plant + pd.Timedelta(days=131)


def test_switch_gdd_parity(weather_df):
    crop = Crop("Maize", "05/15", SwitchGDD=1)
    model = run_ospy_clock(
        weather_df, crop, sim_start="2019/05/15", sim_end="2019/12/31")
    converted = Crop("Maize", "05/15", SwitchGDD=1)
    _fin, _daily, seasons, time = run_clock_kernel(
        weather_df, converted, sim_start="2019/05/15", sim_end="2019/12/31")
    assert model.crop.CalendarType == 2
    assert_season_parity(model, seasons, time)


def test_season_calendar_crosses_new_year():
    time = pd.date_range("2019-10-01", "2020-06-30", freq="D")
    plant, harvest = build_season_calendar(time, "10/01", "03/12")
    assert list(time[plant]) == [pd.Timestamp("2019-10-01")]
    assert list(time[harvest]) == [pd.Timestamp("2020-03-12")]


def test_clock_grid_writes_one_record_per_season(tmp_path):
    from aquagrid.io import generate_synthetic
    from aquagrid.pipeline import run_grid

    generate_synthetic(tmp_path, ny=2, nx=2, days=720, start="2019-05-01")
    store = run_grid(
        tmp_path / "climate.zarr", None, tmp_path / "clock.zarr",
        "Maize", "SandyLoam",
        clock={"planting_date": "05/15", "off_season": False},
        tile=2, parallel=False,
    )
    import xarray as xr
    season = xr.open_zarr(store, group="season")
    assert season.sizes["season"] == 2
    assert (season.dry_yield.values > 0).all()
    assert season.harvest_step.values[1].min() > season.harvest_step.values[0].max()


def test_fallow_field_management_parity(weather_df):
    """Off-season days use the fallow field, not the in-season field."""
    from aquacrop import FieldMngt

    field = FieldMngt(mulches=True, mulch_pct=100, f_mulch=1.0)
    fallow = FieldMngt(mulches=False)
    model = run_ospy_clock(
        weather_df, Crop("Maize", "05/15"),
        sim_start="2019/05/01", sim_end="2021/04/19",
        off_season=True, field=field, fallow=fallow)
    _fin, _daily, seasons, time = run_clock_kernel(
        weather_df, Crop("Maize", "05/15"),
        sim_start="2019/05/01", sim_end="2021/04/19",
        off_season=True, field=field, fallow=fallow)
    assert_season_parity(model, seasons, time)
    covered = run_ospy_clock(
        weather_df, Crop("Maize", "05/15"),
        sim_start="2019/05/01", sim_end="2021/04/19",
        off_season=True, field=field,
        fallow=FieldMngt(mulches=True, mulch_pct=100, f_mulch=1.0))
    assert float(model.get_simulation_results()["Dry yield (tonne/ha)"].iloc[0]) != (
        float(covered.get_simulation_results()["Dry yield (tonne/ha)"].iloc[0]))


def test_clock_config_writes_seasons(tmp_path):
    import yaml

    from aquagrid.io import generate_synthetic
    from aquagrid.pipeline import run_from_config

    generate_synthetic(tmp_path, ny=2, nx=2, days=720, start="2019-05-01")
    cfg = {
        "climate": str(tmp_path / "climate.zarr"),
        "output": str(tmp_path / "clock.zarr"),
        "crop": {"name": "Maize"},
        "soil": {"name": "SandyLoam"},
        "clock": {
            "planting_date": "05/15",
            "harvest_date": None,
            "off_season": False,
            "switch_gdd": 0,
            "switch_gdd_type": "mean",
            "plant_trigger": False,
            "plant_temp_thr": None,
            "plant_t_window": 5,
            "plant_rain_thr": None,
            "plant_rain_window": 5,
            "plant_max_delay": 60,
            "fallow": {
                "bunds": False, "z_bund": 0, "bund_water": 0,
                "mulches": False, "mulch_pct": 50, "f_mulch": 0.5,
                "sr_inhb": False, "curve_number_adj_pct": 0,
            },
        },
        "backend": "cpu",
        "options": {"tile": 2, "parallel": True},
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    store = run_from_config(tmp_path / "config.yaml")
    import xarray as xr
    season = xr.open_zarr(store, group="season")
    assert season.sizes["season"] == 2
    assert (season.dry_yield.values > 0).all()


def test_fco2_changes_with_the_season_year(weather_df):
    crop = Crop("Maize", "05/15")
    time = pd.DatetimeIndex(weather_df.Date)
    _co2, fco2 = fco2_by_day(crop, time)
    i2019 = int(np.flatnonzero(time == pd.Timestamp("2019-05-15"))[0])
    i2020 = int(np.flatnonzero(time == pd.Timestamp("2020-05-15"))[0])
    assert fco2[i2019] != fco2[i2020]
    assert co2_concentration_for_year(2019) != co2_concentration_for_year(2020)
