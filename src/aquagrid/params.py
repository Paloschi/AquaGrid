"""Flatten aquacrop ``Crop``/``Soil`` objects into kernel parameter arrays.

Reuses the ``aquacrop`` package (Apache-2.0) for its crop database, soil
pedotransfer functions, irrigation defaults and other parameters; only
the flattening and the static (weather-independent) parts of
``compute_crop_calendar`` / ``compute_variables`` /
``reset_initial_conditions`` are replicated here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from aquagrid.kernels import constants as C


def prepare_crop(crop) -> None:
    """Fill in the static calendar values on an aquacrop ``Crop`` object,
    mirroring ``aquacrop.initialize.compute_crop_calendar`` (the parts that
    do not depend on weather)."""
    if crop.CalendarType == 1:
        if crop.Determinant == 1:
            crop.CanopyDevEndCD = round(crop.HIstartCD + (crop.FloweringCD / 2))
        else:
            crop.CanopyDevEndCD = crop.SenescenceCD
        crop.Canopy10PctCD = round(
            crop.EmergenceCD + (np.log(0.1 / crop.CC0) / crop.CGC_CD))
        crop.MaxCanopyCD = round(
            crop.EmergenceCD
            + (np.log((0.25 * crop.CCx * crop.CCx / crop.CC0)
                      / (crop.CCx - (0.98 * crop.CCx))) / crop.CGC_CD))
        crop.HIendCD = crop.HIstartCD + crop.YldFormCD

        # duplicate calendar values into the "GDD" slots (as aquacrop does)
        crop.Emergence = crop.EmergenceCD
        crop.Canopy10Pct = crop.Canopy10PctCD
        crop.MaxRooting = crop.MaxRootingCD
        crop.Senescence = crop.SenescenceCD
        crop.Maturity = crop.MaturityCD
        crop.MaxCanopy = crop.MaxCanopyCD
        crop.CanopyDevEnd = crop.CanopyDevEndCD
        crop.HIstart = crop.HIstartCD
        crop.HIend = crop.HIendCD
        crop.YldForm = crop.YldFormCD
        if crop.CropType == 3:
            crop.FloweringEndCD = crop.HIstartCD + crop.FloweringCD
        else:
            crop.FloweringEnd = -999
            crop.FloweringEndCD = -999
            crop.FloweringCD = -999
        crop.CDC = crop.CDC_CD
        crop.CGC = crop.CGC_CD
    elif crop.CalendarType == 2:
        if crop.Determinant == 1:
            crop.CanopyDevEnd = round(crop.HIstart + (crop.Flowering / 2))
        else:
            crop.CanopyDevEnd = crop.Senescence
        crop.Canopy10Pct = round(
            crop.Emergence + (np.log(0.1 / crop.CC0) / crop.CGC))
        crop.MaxCanopy = round(
            crop.Emergence
            + (np.log((0.25 * crop.CCx * crop.CCx / crop.CC0)
                      / (crop.CCx - (0.98 * crop.CCx))) / crop.CGC))
        crop.HIend = crop.HIstart + crop.YldForm
        if crop.CropType == 3:
            crop.FloweringEnd = crop.HIstart + crop.Flowering
        else:
            crop.FloweringEnd = -999
    else:
        raise ValueError(f"unknown CalendarType: {crop.CalendarType}")


def compute_fco2(crop, co2_conc: float, co2_ref: float) -> float:
    """WP adjustment factor for CO2, mirroring
    ``aquacrop.timestep.reset_initial_conditions``."""
    fco2old = np.nan
    if co2_conc <= 550:
        if co2_conc <= co2_ref:
            fw = 0.0
        elif co2_conc >= 550:
            fw = 1.0
        else:
            fw = 1 - ((550 - co2_conc) / (550 - co2_ref))
        fco2old = (co2_conc / co2_ref) / (
            1
            + (co2_conc - co2_ref)
            * ((1 - fw) * crop.bsted
               + fw * ((crop.bsted * crop.fsink)
                       + (crop.bface * (1 - crop.fsink))))
        )

    fco2new = np.nan
    if co2_conc > co2_ref:
        fshape = -4.61824 - 3.43831 * crop.fsink - 5.32587 * crop.fsink ** 2
        if co2_conc >= 2000:
            fco2new = 1.58
        else:
            co2rel = (co2_conc - co2_ref) / (2000 - co2_ref)
            fco2new = 1 + 0.58 * ((np.exp(co2rel * fshape) - 1)
                                  / (np.exp(fshape) - 1))

    if co2_conc <= co2_ref:
        fco2 = fco2old
    else:
        fco2 = fco2new
        if (co2_conc <= 550) and (fco2old < fco2new):
            fco2 = fco2old

    if crop.WP >= 40:
        ftype = 0.0
    elif crop.WP <= 20:
        ftype = 1.0
    else:
        ftype = (40 - crop.WP) / (40 - 20)

    return 1 + ftype * (fco2 - 1)


def co2_concentration_for_year(year: int) -> float:
    """Interpolated CO2 concentration (ppm) from aquacrop's CO2 dataset."""
    from aquacrop.entities.co2 import CO2

    co2 = CO2()
    data = co2.co2_data
    return float(np.interp(year, data.year, data.ppm))


def _gdd_series(crop, tmin, tmax) -> np.ndarray:
    """Daily growing degree days, matching ``compute_crop_calendar``."""
    tmin = np.asarray(tmin, np.float64)
    tmax = np.asarray(tmax, np.float64)
    if crop.GDDmethod == 1:
        tmean = (tmax + tmin) / 2.0
        tmean = np.clip(tmean, crop.Tbase, crop.Tupp)
        return tmean - crop.Tbase
    if crop.GDDmethod == 2:
        tmax_c = np.clip(tmax, crop.Tbase, crop.Tupp)
        tmin_c = np.clip(tmin, crop.Tbase, crop.Tupp)
        return (tmax_c + tmin_c) / 2.0 - crop.Tbase
    if crop.GDDmethod == 3:
        tmax_c = np.clip(tmax, crop.Tbase, crop.Tupp)
        tmin_c = np.minimum(tmin, crop.Tupp)
        tmean = (tmax_c + tmin_c) / 2.0
        tmean = np.maximum(tmean, crop.Tbase)
        return tmean - crop.Tbase
    raise ValueError(f"unknown GDDmethod: {crop.GDDmethod}")


def apply_switch_gdd(crop, weather_df: pd.DataFrame, sim_start, sim_end) -> None:
    """Convert a calendar-day crop to GDD mode, matching ``SwitchGDD``.

    Fills the calendar-day stages first, then replaces the GDD stages with
    the mean or median accumulation across every season in the window.
    ``MaturityCD`` stays the calendar-day value until a season starts.
    """
    if crop.CalendarType != 1:
        return
    prepare_crop(crop)
    if getattr(crop, "SwitchGDD", 0) != 1:
        return

    start = pd.Timestamp(sim_start)
    end = pd.Timestamp(sim_end)
    weather = weather_df.copy()
    weather["Date"] = pd.to_datetime(weather["Date"])
    weather = weather.set_index("Date").sort_index()

    planting = crop.planting_date
    first = pd.Timestamp(f"{start.year}/{planting}")
    if first < start:
        first = pd.Timestamp(f"{start.year + 1}/{planting}")

    gdd_lists = {
        "Emergence": [], "Canopy10Pct": [], "MaxRooting": [], "MaxCanopy": [],
        "CanopyDevEnd": [], "Senescence": [], "Maturity": [], "HIstart": [],
        "HIend": [], "YieldFormation": [],
    }
    if crop.CropType == 3:
        gdd_lists["FloweringEnd"] = []
        gdd_lists["FloweringDuration"] = []

    year = first.year
    season_start = first
    while season_start <= end:
        next_plant = pd.Timestamp(f"{year + 1}/{planting}")
        season_end = min(next_plant - pd.Timedelta(days=1), end)
        season = weather.loc[season_start:season_end]
        if len(season) == 0:
            break
        gdd = _gdd_series(crop, season.MinTemp, season.MaxTemp)
        gdd_cum = np.cumsum(gdd)
        gdd_lists["Emergence"].append(gdd_cum[int(crop.EmergenceCD)])
        gdd_lists["Canopy10Pct"].append(gdd_cum[int(crop.Canopy10PctCD)])
        gdd_lists["MaxRooting"].append(gdd_cum[int(crop.MaxRootingCD)])
        gdd_lists["MaxCanopy"].append(gdd_cum[int(crop.MaxCanopyCD)])
        gdd_lists["CanopyDevEnd"].append(gdd_cum[int(crop.CanopyDevEndCD)])
        gdd_lists["Senescence"].append(gdd_cum[int(crop.SenescenceCD)])
        gdd_lists["Maturity"].append(gdd_cum[int(crop.MaturityCD)])
        gdd_lists["HIstart"].append(gdd_cum[int(crop.HIstartCD)])
        gdd_lists["HIend"].append(gdd_cum[int(crop.HIendCD)])
        gdd_lists["YieldFormation"].append(crop.HIend - crop.HIstart)
        if crop.CropType == 3:
            flowering_end = gdd_cum[int(crop.FloweringEndCD)]
            gdd_lists["FloweringEnd"].append(flowering_end)
            gdd_lists["FloweringDuration"].append(flowering_end - crop.HIstart)
        year += 1
        season_start = next_plant

    reducer = np.median if crop.SwitchGDDType == "median" else np.mean
    for stage, values in gdd_lists.items():
        setattr(crop, stage, float(reducer(values)))

    crop.CGC = (
        np.log((((0.98 * crop.CCx) - crop.CCx) * crop.CC0) / (-0.25 * (crop.CCx ** 2)))
    ) / (-(crop.MaxCanopy - crop.Emergence))
    t_cd = crop.MaturityCD - crop.SenescenceCD
    if t_cd <= 0:
        t_cd = 1
    cc_i = crop.CCx * (
        1 - 0.05 * (np.exp(((3.33 * crop.CDC_CD) / (crop.CCx + 2.29)) * t_cd) - 1))
    if cc_i < 0:
        cc_i = 0
    t_gdd = crop.Maturity - crop.Senescence
    if t_gdd <= 0:
        t_gdd = 5
    crop.CDC = (
        (crop.CCx + 2.29) * np.log((((cc_i / crop.CCx) - 1) / -0.05) + 1)
    ) / (3.33 * t_gdd)
    crop.CalendarType = 2

    # AquaCrop-OSPy calls compute_crop_calendar again after the switch.
    # CalendarType is now 2, so the GDD branch rebuilds the derived stages.
    if crop.Determinant == 1:
        crop.CanopyDevEnd = round(crop.HIstart + (crop.Flowering / 2))
    else:
        crop.CanopyDevEnd = crop.Senescence
    crop.Canopy10Pct = round(
        crop.Emergence + (np.log(0.1 / crop.CC0) / crop.CGC))
    crop.MaxCanopy = round(
        crop.Emergence
        + (np.log((0.25 * crop.CCx * crop.CCx / crop.CC0)
                  / (crop.CCx - (0.98 * crop.CCx))) / crop.CGC))
    crop.HIend = crop.HIstart + crop.YldForm
    if crop.CropType == 3:
        crop.FloweringEnd = crop.HIstart + crop.Flowering

    season = weather.loc[first:end]
    gdd_cum = np.cumsum(_gdd_series(crop, season.MinTemp, season.MaxTemp))
    crop.MaturityCD = int(np.argmax(gdd_cum > crop.Maturity) + 1)
    crop.MaxCanopyCD = int(np.argmax(gdd_cum > crop.MaxCanopy) + 1)
    crop.CanopyDevEndCD = int(np.argmax(gdd_cum > crop.CanopyDevEnd) + 1)
    crop.HIstartCD = int(np.argmax(gdd_cum > crop.HIstart) + 1)
    crop.HIendCD = int(np.argmax(gdd_cum > crop.HIend) + 1)
    crop.YldFormCD = crop.HIendCD - crop.HIstartCD
    if crop.CropType == 3:
        flowering_end_cd = int(np.argmax(gdd_cum > crop.FloweringEnd) + 1)
        crop.FloweringCD = flowering_end_cd - crop.HIstartCD


def _default_harvest_mmdd(crop, weather_df, sim_start, planting_mmdd) -> str:
    """Harvest ``mm/dd`` used when the crop leaves ``harvest_date`` empty."""
    if crop.harvest_date:
        return crop.harvest_date
    if crop.CalendarType == 2:
        start = pd.Timestamp(sim_start)
        plant = pd.Timestamp(f"{start.year}/{planting_mmdd}")
        if plant < start:
            plant = pd.Timestamp(f"{start.year + 1}/{planting_mmdd}")
        weather = weather_df.copy()
        weather["Date"] = pd.to_datetime(weather["Date"])
        season = weather.loc[weather.Date >= plant]
        gdd = _gdd_series(crop, season.MinTemp, season.MaxTemp)
        gdd_cum = np.cumsum(gdd.to_numpy() if hasattr(gdd, "to_numpy") else gdd)
        maturity_cd = int(np.argmax(gdd_cum > crop.Maturity) + 1)
    else:
        maturity_cd = int(crop.MaturityCD)
    plant = pd.Timestamp("1990/" + planting_mmdd)
    harvest = plant + pd.Timedelta(days=maturity_cd + 30)
    return f"{harvest.month}/{harvest.day}"


def build_season_calendar(time, planting_mmdd, harvest_mmdd, *, crop=None,
                          weather_df=None):
    """Planting and harvest indices for every season inside ``time``.

    Dates are ``mm/dd``. A season crosses 1 January when the planting
    month/day is not before the harvest month/day. A first planting before
    the climate start is dropped. Indices are into ``time``.
    """
    time = pd.DatetimeIndex(time)
    start = time[0]
    end = time[-1]
    if harvest_mmdd is None:
        if crop is None or weather_df is None:
            raise ValueError("harvest_date is required without a crop calendar")
        harvest_mmdd = _default_harvest_mmdd(crop, weather_df, start, planting_mmdd)

    start_year, end_year = start.year, end.year
    single_year = pd.Timestamp("1990/" + planting_mmdd) < pd.Timestamp(
        "1990/" + harvest_mmdd)
    if single_year:
        mock_end = pd.Timestamp(f"1990/{end.month}/{end.day}")
        mock_plant = pd.Timestamp("1990/" + planting_mmdd)
        if mock_end <= mock_plant:
            end_year -= 1
        plant_years = list(range(start_year, end_year + 1))
        harvest_years = plant_years
    else:
        if pd.Timestamp(f"{end_year + 2}/{harvest_mmdd}") < end:
            plant_years = list(range(start_year, end_year + 1))
            harvest_years = list(range(start_year + 1, end_year + 2))
        else:
            plant_years = list(range(start_year, end_year))
            harvest_years = list(range(start_year + 1, end_year + 1))

    if pd.Timestamp(f"{plant_years[0]}/{planting_mmdd}") < start:
        plant_years = plant_years[1:]
        harvest_years = harvest_years[1:]

    plant_idx = []
    harvest_idx = []
    for plant_year, harvest_year in zip(plant_years, harvest_years):
        plant = pd.Timestamp(f"{plant_year}/{planting_mmdd}")
        harvest = pd.Timestamp(f"{harvest_year}/{harvest_mmdd}")
        plant_hit = np.flatnonzero(time == plant)
        harvest_hit = np.flatnonzero(time == harvest)
        if plant_hit.size == 0:
            continue
        plant_idx.append(int(plant_hit[0]))
        if harvest_hit.size == 0:
            # Harvest date after the climate window: one past the last day.
            harvest_idx.append(len(time) if harvest > end else -1)
        else:
            harvest_idx.append(int(harvest_hit[0]))
    if not plant_idx:
        raise ValueError("climate window contains no planting date")
    return (np.asarray(plant_idx, np.int64), np.asarray(harvest_idx, np.int64))


def fco2_by_day(crop, time) -> tuple[np.ndarray, np.ndarray]:
    """CO2 concentration and ``fCO2`` for every day, keyed by that day's year."""
    time = pd.DatetimeIndex(time)
    years = time.year.to_numpy()
    co2 = np.empty(len(time), np.float64)
    fco2 = np.empty(len(time), np.float64)
    cache = {}
    for i, year in enumerate(years):
        year = int(year)
        if year not in cache:
            conc = co2_concentration_for_year(year)
            cache[year] = (conc, compute_fco2(crop, conc, 369.41))
        co2[i], fco2[i] = cache[year]
    return co2, fco2


def crop_params_array(crop, co2_conc: float, co2_ref: float = 369.41,
                      prepared: bool = False) -> np.ndarray:
    """Flatten an aquacrop ``Crop`` into the kernel parameter array."""
    if not prepared:
        if getattr(crop, "SwitchGDD", 0) == 1 and crop.CalendarType == 1:
            raise ValueError(
                "SwitchGDD needs the climate window; call apply_switch_gdd first")
        prepare_crop(crop)
    fco2 = compute_fco2(crop, co2_conc, co2_ref)

    cp = np.zeros(C.CP_N, dtype=np.float64)
    cp[C.CP_GDD_METHOD] = crop.GDDmethod
    cp[C.CP_T_UPP] = crop.Tupp
    cp[C.CP_T_BASE] = crop.Tbase

    cp[C.CP_ZMIN] = crop.Zmin
    cp[C.CP_ZMAX] = crop.Zmax
    cp[C.CP_PCT_ZMIN] = crop.PctZmin
    cp[C.CP_FSHAPE_R] = crop.fshape_r
    cp[C.CP_FSHAPE_EX] = crop.fshape_ex
    cp[C.CP_SX_TOP] = crop.SxTop
    cp[C.CP_SX_BOT] = crop.SxBot

    cp[C.CP_P_UP0] = crop.p_up[0]
    cp[C.CP_P_UP1] = crop.p_up[1]
    cp[C.CP_P_UP2] = crop.p_up[2]
    cp[C.CP_P_UP3] = crop.p_up[3]
    cp[C.CP_P_LO0] = crop.p_lo[0]
    cp[C.CP_P_LO1] = crop.p_lo[1]
    cp[C.CP_P_LO2] = crop.p_lo[2]
    cp[C.CP_P_LO3] = crop.p_lo[3]
    cp[C.CP_FSHAPE_W0] = crop.fshape_w[0]
    cp[C.CP_FSHAPE_W1] = crop.fshape_w[1]
    cp[C.CP_FSHAPE_W2] = crop.fshape_w[2]
    cp[C.CP_FSHAPE_W3] = crop.fshape_w[3]
    cp[C.CP_ET_ADJ] = crop.ETadj
    cp[C.CP_BETA] = crop.beta

    cp[C.CP_GERM_THR] = crop.GermThr
    cp[C.CP_PLANT_METHOD] = crop.PlantMethod

    cp[C.CP_CALENDAR_TYPE] = crop.CalendarType
    cp[C.CP_EMERGENCE] = crop.Emergence
    cp[C.CP_MAX_ROOTING] = crop.MaxRooting
    cp[C.CP_SENESCENCE] = crop.Senescence
    cp[C.CP_MATURITY] = crop.Maturity
    cp[C.CP_HI_START] = crop.HIstart
    cp[C.CP_FLOWERING] = crop.Flowering
    cp[C.CP_YLD_FORM] = crop.YldForm
    cp[C.CP_CANOPY_DEV_END] = crop.CanopyDevEnd
    cp[C.CP_CANOPY_10PCT] = crop.Canopy10Pct
    cp[C.CP_MAX_CANOPY] = crop.MaxCanopy
    cp[C.CP_HI_END] = crop.HIend
    cp[C.CP_FLOWERING_END] = crop.FloweringEnd

    cp[C.CP_CC0] = crop.CC0
    cp[C.CP_CGC] = crop.CGC
    cp[C.CP_CDC] = crop.CDC
    cp[C.CP_CCX] = crop.CCx

    cp[C.CP_KCB] = crop.Kcb
    cp[C.CP_FAGE] = crop.fage
    cp[C.CP_A_TR] = crop.a_Tr
    cp[C.CP_TR_COLD_STRESS] = crop.TrColdStress
    cp[C.CP_GDD_UP] = crop.GDD_up
    cp[C.CP_GDD_LO] = crop.GDD_lo
    cp[C.CP_LAG_AER] = crop.LagAer
    cp[C.CP_AER] = crop.Aer

    cp[C.CP_HI_INI] = crop.HIini
    cp[C.CP_HI0] = crop.HI0
    cp[C.CP_CROP_TYPE] = crop.CropType
    cp[C.CP_DETERMINANT] = crop.Determinant
    cp[C.CP_WP] = crop.WP
    cp[C.CP_WPY] = crop.WPy
    cp[C.CP_F_CO2] = fco2
    cp[C.CP_DHI_PRE] = crop.dHI_pre
    cp[C.CP_CC_MIN] = crop.CCmin
    cp[C.CP_EXC] = crop.exc
    cp[C.CP_DHI0] = crop.dHI0
    cp[C.CP_A_HI] = crop.a_HI
    cp[C.CP_B_HI] = crop.b_HI
    cp[C.CP_YLD_WC] = crop.YldWC

    cp[C.CP_POL_HEAT_STRESS] = crop.PolHeatStress
    cp[C.CP_TMAX_LO] = crop.Tmax_lo
    cp[C.CP_TMAX_UP] = crop.Tmax_up
    cp[C.CP_FSHAPE_B] = crop.fshape_b
    cp[C.CP_POL_COLD_STRESS] = crop.PolColdStress
    cp[C.CP_TMIN_UP] = crop.Tmin_up
    cp[C.CP_TMIN_LO] = crop.Tmin_lo

    cp[C.CP_CO2_CONC] = co2_conc
    cp[C.CP_CO2_REF] = co2_ref

    cp[C.CP_EMERGENCE_CD] = crop.EmergenceCD
    cp[C.CP_MAX_ROOTING_CD] = crop.MaxRootingCD
    cp[C.CP_SENESCENCE_CD] = crop.SenescenceCD
    cp[C.CP_MATURITY_CD] = crop.MaturityCD
    cp[C.CP_HI_START_CD] = crop.HIstartCD
    cp[C.CP_FLOWERING_CD] = crop.FloweringCD
    cp[C.CP_YLD_FORM_CD] = crop.YldFormCD
    cp[C.CP_CGC_CD] = crop.CGC_CD
    cp[C.CP_CDC_CD] = crop.CDC_CD
    cp[C.CP_MAX_CANOPY_CD] = crop.MaxCanopyCD
    cp[C.CP_CANOPY_DEV_END_CD] = crop.CanopyDevEndCD
    cp[C.CP_HI_END_CD] = crop.HIendCD

    return cp


# Cube layer name -> kernel slot. Length-4 crop vectors are split.
CROP_PARAM_INDEX: dict[str, int] = {
    "GDDmethod": C.CP_GDD_METHOD,
    "Tupp": C.CP_T_UPP,
    "Tbase": C.CP_T_BASE,
    "Zmin": C.CP_ZMIN,
    "Zmax": C.CP_ZMAX,
    "PctZmin": C.CP_PCT_ZMIN,
    "fshape_r": C.CP_FSHAPE_R,
    "fshape_ex": C.CP_FSHAPE_EX,
    "SxTop": C.CP_SX_TOP,
    "SxBot": C.CP_SX_BOT,
    "p_up1": C.CP_P_UP0,
    "p_up2": C.CP_P_UP1,
    "p_up3": C.CP_P_UP2,
    "p_up4": C.CP_P_UP3,
    "p_lo1": C.CP_P_LO0,
    "p_lo2": C.CP_P_LO1,
    "p_lo3": C.CP_P_LO2,
    "p_lo4": C.CP_P_LO3,
    "fshape_w1": C.CP_FSHAPE_W0,
    "fshape_w2": C.CP_FSHAPE_W1,
    "fshape_w3": C.CP_FSHAPE_W2,
    "fshape_w4": C.CP_FSHAPE_W3,
    "ETadj": C.CP_ET_ADJ,
    "beta": C.CP_BETA,
    "GermThr": C.CP_GERM_THR,
    "PlantMethod": C.CP_PLANT_METHOD,
    "CalendarType": C.CP_CALENDAR_TYPE,
    "Emergence": C.CP_EMERGENCE,
    "MaxRooting": C.CP_MAX_ROOTING,
    "Senescence": C.CP_SENESCENCE,
    "Maturity": C.CP_MATURITY,
    "HIstart": C.CP_HI_START,
    "Flowering": C.CP_FLOWERING,
    "YldForm": C.CP_YLD_FORM,
    "CanopyDevEnd": C.CP_CANOPY_DEV_END,
    "Canopy10Pct": C.CP_CANOPY_10PCT,
    "MaxCanopy": C.CP_MAX_CANOPY,
    "HIend": C.CP_HI_END,
    "FloweringEnd": C.CP_FLOWERING_END,
    "CC0": C.CP_CC0,
    "CGC": C.CP_CGC,
    "CDC": C.CP_CDC,
    "CCx": C.CP_CCX,
    "Kcb": C.CP_KCB,
    "fage": C.CP_FAGE,
    "a_Tr": C.CP_A_TR,
    "TrColdStress": C.CP_TR_COLD_STRESS,
    "GDD_up": C.CP_GDD_UP,
    "GDD_lo": C.CP_GDD_LO,
    "LagAer": C.CP_LAG_AER,
    "Aer": C.CP_AER,
    "HIini": C.CP_HI_INI,
    "HI0": C.CP_HI0,
    "CropType": C.CP_CROP_TYPE,
    "Determinant": C.CP_DETERMINANT,
    "WP": C.CP_WP,
    "WPy": C.CP_WPY,
    "dHI_pre": C.CP_DHI_PRE,
    "CCmin": C.CP_CC_MIN,
    "exc": C.CP_EXC,
    "dHI0": C.CP_DHI0,
    "a_HI": C.CP_A_HI,
    "b_HI": C.CP_B_HI,
    "YldWC": C.CP_YLD_WC,
    "PolHeatStress": C.CP_POL_HEAT_STRESS,
    "Tmax_lo": C.CP_TMAX_LO,
    "Tmax_up": C.CP_TMAX_UP,
    "fshape_b": C.CP_FSHAPE_B,
    "PolColdStress": C.CP_POL_COLD_STRESS,
    "Tmin_up": C.CP_TMIN_UP,
    "Tmin_lo": C.CP_TMIN_LO,
}

# GDD stages scaled with Maturity so a shorter cycle stays internally consistent.
PHENOLOGY_WITH_MATURITY = (
    "Emergence", "Flowering", "Senescence", "MaxRooting", "HIstart", "YldForm",
    "CanopyDevEnd", "Canopy10Pct", "MaxCanopy", "HIend", "FloweringEnd",
)

# Calendar-day crops (CalendarType == 1) end the season from these slots.
_CALENDAR_CD_SLOT = {
    "Maturity": C.CP_MATURITY_CD,
    "MaxCanopy": C.CP_MAX_CANOPY_CD,
    "CanopyDevEnd": C.CP_CANOPY_DEV_END_CD,
    "HIstart": C.CP_HI_START_CD,
    "HIend": C.CP_HI_END_CD,
    "YldForm": C.CP_YLD_FORM_CD,
    "Flowering": C.CP_FLOWERING_CD,
}


def apply_crop_cube(base: np.ndarray, cube: xr.DataArray) -> np.ndarray:
    """Broadcast ``base`` ``(CP_N,)`` over a ``(param, y, x)`` cube.

    Missing layers and NaN cells keep the base value. For a calendar-day
    pixel, an override of ``Maturity``, ``MaxCanopy``, ``CanopyDevEnd``,
    ``HIstart``, ``HIend``, ``YldForm``, or ``Flowering`` is copied into the
    matching ``*CD`` slot. Returns ``(y, x, CP_N)``.
    """
    if set(cube.dims) != {"param", "y", "x"}:
        raise ValueError(
            f"crop cube dims must be (param, y, x), got {cube.dims}")
    cube = cube.transpose("param", "y", "x")
    ny, nx = cube.sizes["y"], cube.sizes["x"]
    out = np.broadcast_to(base, (ny, nx, base.shape[0])).copy()
    names = [str(name) for name in cube.param.values]
    unknown = [name for name in names if name not in CROP_PARAM_INDEX]
    if unknown:
        raise ValueError(f"unknown crop parameter(s): {unknown}")
    finite = {}
    for name in names:
        layer = np.asarray(cube.sel(param=name).values, np.float64)
        good = np.isfinite(layer)
        out[:, :, CROP_PARAM_INDEX[name]][good] = layer[good]
        finite[name] = good
    calendar = out[:, :, C.CP_CALENDAR_TYPE] == 1
    for name, good in finite.items():
        cd = _CALENDAR_CD_SLOT.get(name)
        if cd is None:
            continue
        copy = good & calendar
        out[:, :, cd][copy] = out[:, :, CROP_PARAM_INDEX[name]][copy]
    return out


def soil_params(soil, zmax: float | None = None
                ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Flatten an aquacrop ``Soil`` into (scalar array, profile arrays),
    applying the adjustments from ``compute_variables``.

    If ``zmax`` (crop maximum rooting depth, m) is given, the compartment
    discretisation is first deepened exactly like aquacrop's
    ``read_model_parameters``: while the profile is shallower than
    ``zmax + 0.1``, thicken (bottom-up) the first compartment with
    ``dz < 0.25`` by 0.1 m. Mutates ``soil`` in place, as aquacrop does.
    """
    if zmax is not None:
        while soil.zSoil < zmax + 0.1:
            for i in soil.profile.index[::-1]:
                if soil.profile.loc[i, "dz"] < 0.25:
                    soil.profile.loc[i, "dz"] += 0.1
                    soil.fill_nan()
                    break

    prof = soil.profile

    rew = soil.rew
    if soil.adj_rew == 0:
        rew = round(
            1000
            * (float(prof.th_fc.iloc[0]) - float(prof.th_dry.iloc[0]))
            * soil.evap_z_surf,
            2,
        )

    cn = soil.cn
    if soil.calc_cn == 1:
        ksat0 = float(prof.Ksat.iloc[0])
        if ksat0 > 864:
            cn = 46
        elif ksat0 > 347:
            cn = 61
        elif ksat0 > 36:
            cn = 72
        elif ksat0 > 0:
            cn = 77

    sp = np.zeros(C.SP_N, dtype=np.float64)
    sp[C.SP_CN] = cn
    sp[C.SP_ADJ_CN] = soil.adj_cn
    sp[C.SP_Z_CN] = soil.z_cn
    sp[C.SP_Z_GERM] = soil.z_germ
    sp[C.SP_Z_TOP] = soil.z_top
    sp[C.SP_EVAP_Z_MIN] = soil.evap_z_min
    sp[C.SP_EVAP_Z_MAX] = soil.evap_z_max
    sp[C.SP_REW] = rew
    sp[C.SP_KEX] = soil.kex
    sp[C.SP_FWCC] = soil.fwcc
    sp[C.SP_F_WREL_EXP] = soil.f_wrel_exp
    sp[C.SP_F_EVAP] = soil.f_evap
    sp[C.SP_FSHAPE_CR] = soil.fshape_cr

    acr, bcr = profile_capillary(prof)
    arrays = {
        "dz": prof.dz.to_numpy(np.float64),
        "dzsum": prof.dzsum.to_numpy(np.float64),
        # Midpoints are the ones AquaCrop-OSPy stored before thickening
        # compartments. fill_nan refreshes dz and dzsum and leaves zMid.
        "z_mid": prof.zMid.to_numpy(np.float64),
        "th_fc": prof.th_fc.to_numpy(np.float64),
        "th_s": prof.th_s.to_numpy(np.float64),
        "th_wp": prof.th_wp.to_numpy(np.float64),
        "th_dry": prof.th_dry.to_numpy(np.float64),
        "ksat": prof.Ksat.to_numpy(np.float64),
        "tau": prof.tau.to_numpy(np.float64),
        "acr": acr,
        "bcr": bcr,
        "layer": prof.Layer.to_numpy(np.float64),
        "penetrability": prof.penetrability.to_numpy(np.float64),
    }
    return sp, arrays


def capillary_coefficients(th_wp, th_fc, th_s, ksat):
    """AquaCrop v7 ``aCR`` and ``bCR`` from Ksat and the soil class.

    The class split is the one in ``Soil.add_capillary_rise_params``.
    A non-positive Ksat yields zeros: the logarithm is undefined and
    capillary rise does not run.
    """
    th_wp = np.asarray(th_wp, np.float64)
    th_fc = np.asarray(th_fc, np.float64)
    th_s = np.asarray(th_s, np.float64)
    ksat = np.asarray(ksat, np.float64)
    safe = np.where(ksat > 0.0, ksat, 1.0)
    logk = np.log(safe)
    a_sandy = -0.3112 - ksat / 100000.0
    b_sandy = -1.4936 + 0.2416 * logk
    a_loamy = -0.4986 + 9.0 * ksat / 100000.0
    b_loamy = -2.1320 + 0.4778 * logk
    a_sc = -0.5677 - 4.0 * ksat / 100000.0
    b_sc = -3.7189 + 0.5922 * logk
    a_sic = -0.6366 + 8.0 * ksat / 10000.0
    b_sic = -1.9165 + 0.7063 * logk

    a = np.array(a_sic, dtype=np.float64, copy=True)
    b = np.array(b_sic, dtype=np.float64, copy=True)
    shallow = th_s <= 0.55
    wet = shallow & (th_wp >= 0.20)
    silty = wet & (th_s >= 0.49) & (th_fc >= 0.40)
    sandy_clay = wet & ~silty
    dry = shallow & (th_wp < 0.20)
    sandy = dry & (th_fc < 0.23)
    rest = dry & ~sandy
    sandy_clay2 = rest & (th_wp > 0.16) & (ksat < 100.0)
    sandy2 = rest & ~sandy_clay2 & (th_wp < 0.06) & (th_fc < 0.28) & (ksat > 750.0)
    loamy = rest & ~sandy_clay2 & ~sandy2

    a = np.where(silty | ~shallow, a_sic, a)
    b = np.where(silty | ~shallow, b_sic, b)
    a = np.where(sandy_clay | sandy_clay2, a_sc, a)
    b = np.where(sandy_clay | sandy_clay2, b_sc, b)
    a = np.where(sandy | sandy2, a_sandy, a)
    b = np.where(sandy | sandy2, b_sandy, b)
    a = np.where(loamy, a_loamy, a)
    b = np.where(loamy, b_loamy, b)
    a = np.where(ksat > 0.0, a, 0.0)
    b = np.where(ksat > 0.0, b, 0.0)
    return a, b


def profile_capillary(prof) -> tuple[np.ndarray, np.ndarray]:
    """Per-compartment ``aCR``/``bCR`` from each layer's mean hydraulics."""
    n = len(prof)
    acr = np.zeros(n, np.float64)
    bcr = np.zeros(n, np.float64)
    layers = prof.Layer.to_numpy()
    for layer in np.unique(layers):
        positions = np.flatnonzero(layers == layer)
        sub = prof.iloc[positions]
        a, b = capillary_coefficients(
            float(sub.th_wp.mean()),
            float(sub.th_fc.mean()),
            float(sub.th_s.mean()),
            float(sub.Ksat.mean()),
        )
        acr[positions] = float(np.asarray(a))
        bcr[positions] = float(np.asarray(b))
    return acr, bcr


def initial_water_content(soil, kind: str = "FC") -> np.ndarray:
    """Initial volumetric water content per compartment."""
    prof = soil.profile
    kind = kind.upper()
    if kind == "FC":
        return prof.th_fc.to_numpy(np.float64).copy()
    if kind == "WP":
        return prof.th_wp.to_numpy(np.float64).copy()
    if kind == "SAT":
        return prof.th_s.to_numpy(np.float64).copy()
    raise ValueError(f"unsupported initial water content: {kind!r}")


def irrigation_params_array(management) -> np.ndarray:
    """Flatten an aquacrop ``IrrigationManagement`` into the kernel vector.

    ``SMT`` is four soil-moisture targets (% of TAW), one per growth
    stage. Method 3 depths are not stored here; they travel in the
    schedule array.
    """
    ip = np.zeros(C.IP_N, dtype=np.float64)
    ip[C.IP_METHOD] = float(management.irrigation_method)
    ip[C.IP_WET_SURF] = float(management.WetSurf)
    ip[C.IP_APP_EFF] = float(management.AppEff)
    ip[C.IP_MAX_IRR] = float(management.MaxIrr)
    ip[C.IP_MAX_IRR_SEASON] = float(management.MaxIrrSeason)
    smt = np.asarray(management.SMT, dtype=np.float64).reshape(-1)
    if smt.shape != (4,):
        raise ValueError(f"SMT must have 4 values, got {smt.shape[0]}")
    ip[C.IP_SMT0] = smt[0]
    ip[C.IP_SMT1] = smt[1]
    ip[C.IP_SMT2] = smt[2]
    ip[C.IP_SMT3] = smt[3]
    ip[C.IP_INTERVAL] = float(management.IrrInterval)
    ip[C.IP_NET_IRR_SMT] = float(management.NetIrrSMT)
    ip[C.IP_DEPTH] = float(management.depth)
    return ip


def default_irrigation_params() -> np.ndarray:
    """Rainfed management (method 0), AquaCrop-OSPy defaults."""
    from aquacrop import IrrigationManagement

    return irrigation_params_array(IrrigationManagement(0))


def field_params_array(management) -> np.ndarray:
    """Flatten an aquacrop ``FieldMngt`` into the kernel vector.

    ``z_bund`` is stored in millimetres. ``FieldMngt`` converts the
    height from metres when it is constructed.
    """
    fp = np.zeros(C.FP_N, dtype=np.float64)
    fp[C.FP_BUNDS] = 1.0 if management.bunds else 0.0
    fp[C.FP_Z_BUND] = float(management.z_bund)
    fp[C.FP_BUND_WATER] = float(management.bund_water)
    fp[C.FP_MULCHES] = 1.0 if management.mulches else 0.0
    fp[C.FP_MULCH_PCT] = float(management.mulch_pct)
    fp[C.FP_F_MULCH] = float(management.f_mulch)
    fp[C.FP_SR_INHB] = 1.0 if management.sr_inhb else 0.0
    fp[C.FP_CN_ADJ_PCT] = float(management.curve_number_adj_pct)
    return fp


def default_field_params() -> np.ndarray:
    """Field management off. Matches AquaCrop-OSPy ``FieldMngt()``."""
    from aquacrop import FieldMngt

    return field_params_array(FieldMngt())


def groundwater_params_array(groundwater, soil) -> np.ndarray:
    """Water-table flag plus the soil's tile-drainage settings.

    ``drain_target`` is NaN when the soil leaves it as ``None``, which
    means field capacity. Depths are metres.
    """
    gp = np.zeros(C.GP_N, dtype=np.float64)
    present = (
        groundwater is not None
        and str(groundwater.water_table).upper() == "Y"
    )
    gp[C.GP_WATER_TABLE] = 1.0 if present else 0.0
    gp[C.GP_TILE] = 1.0 if soil.tile_drainage else 0.0
    gp[C.GP_DRAIN_DEPTH] = (
        0.0 if soil.drain_depth is None else float(soil.drain_depth))
    gp[C.GP_DRAIN_TARGET] = (
        np.nan if soil.drain_target is None else float(soil.drain_target))
    gp[C.GP_DRAIN_COEFF] = float(soil.drain_coeff)
    return gp


def default_groundwater_params() -> np.ndarray:
    """No water table and tile drainage off. Matches ``GroundWater()``."""
    from aquacrop import GroundWater, Soil

    return groundwater_params_array(GroundWater(), Soil("SandyLoam"))


def groundwater_depth_series(time_index, groundwater) -> np.ndarray | None:
    """Daily water-table depth (m) for ``time_index``.

    ``None`` when the water table is off. One observation is constant.
    ``Constant`` holds each depth until the next observation, and the
    first depth also covers the days before it. ``Variable`` linearly
    interpolates between observations. This is
    ``read_groundwater_table``.
    """
    if groundwater is None or str(groundwater.water_table).upper() != "Y":
        return None
    time_index = pd.DatetimeIndex(time_index)
    dates = list(groundwater.dates)
    values = [float(value) for value in groundwater.values]
    if len(dates) == 0 or len(dates) != len(values):
        raise ValueError("groundwater dates and values must be the same length")
    observed = pd.DataFrame({
        "Date": pd.DatetimeIndex(dates),
        "Depth": values,
    })
    if len(observed) == 1:
        return np.full(len(time_index), float(observed["Depth"].iloc[0]), np.float64)

    method = groundwater.method
    depth = pd.Series(np.nan, index=time_index, dtype=np.float64)
    if method == "Constant":
        for row in range(len(observed)):
            date = observed.Date.iloc[row]
            value = float(observed["Depth"].iloc[row])
            depth.loc[depth.index >= date] = value
            if row == 0:
                depth.loc[depth.index <= date] = value
        return depth.to_numpy(np.float64)
    if method == "Variable":
        for row in range(len(observed)):
            depth.loc[observed.Date.iloc[row]] = float(observed["Depth"].iloc[row])
        if len(depth) != len(time_index):
            raise ValueError(
                "a variable water table observation is not on the climate calendar")
        return depth.interpolate().to_numpy(np.float64)
    raise ValueError(f"unsupported groundwater method: {method!r}")


# Cube layer name -> kernel slot.
IRRIGATION_PARAM_INDEX: dict[str, int] = {
    "method": C.IP_METHOD,
    "wet_surf": C.IP_WET_SURF,
    "app_eff": C.IP_APP_EFF,
    "max_irr": C.IP_MAX_IRR,
    "max_irr_season": C.IP_MAX_IRR_SEASON,
    "smt0": C.IP_SMT0,
    "smt1": C.IP_SMT1,
    "smt2": C.IP_SMT2,
    "smt3": C.IP_SMT3,
    "interval": C.IP_INTERVAL,
    "net_irr_smt": C.IP_NET_IRR_SMT,
    "depth": C.IP_DEPTH,
}


def apply_irrigation_cube(base: np.ndarray, cube: xr.DataArray) -> np.ndarray:
    """Broadcast ``base`` ``(IP_N,)`` over a ``(param, y, x)`` cube.

    Missing layers and NaN cells keep the base value. Returns
    ``(y, x, IP_N)``.
    """
    if set(cube.dims) != {"param", "y", "x"}:
        raise ValueError(
            f"irrigation cube dims must be (param, y, x), got {cube.dims}")
    cube = cube.transpose("param", "y", "x")
    ny, nx = cube.sizes["y"], cube.sizes["x"]
    out = np.broadcast_to(base, (ny, nx, base.shape[0])).copy()
    names = [str(name) for name in cube.param.values]
    unknown = [name for name in names if name not in IRRIGATION_PARAM_INDEX]
    if unknown:
        raise ValueError(f"unknown irrigation parameter(s): {unknown}")
    for name in names:
        layer = np.asarray(cube.sel(param=name).values, np.float64)
        good = np.isfinite(layer)
        out[:, :, IRRIGATION_PARAM_INDEX[name]][good] = layer[good]
    return out
