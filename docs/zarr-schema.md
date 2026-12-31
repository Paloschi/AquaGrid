# AquaGrid zarr schema

All gridded inputs and outputs are zarr stores read/written with xarray.
Axis convention: `time` (daily, contiguous), `y`, `x` (any projection;
AquaGrid does not reproject — climate and sowing grids must be
aligned).

## Climate (input)

Store with dims `(time, y, x)` and variables:

| var      | unit | description                    |
|----------|------|--------------------------------|
| `tmin`   | °C   | daily minimum temperature      |
| `tmax`   | °C   | daily maximum temperature      |
| `precip` | mm   | daily precipitation            |
| `eto`    | mm   | reference evapotranspiration   |

- coord `time`: `datetime64`, daily and gap-free.
- Weather values must be finite on simulated days. A GDD calendar also
  needs finite temperatures from sowing until its dates are determined,
  even if the daily simulation ends earlier. Missing values outside these
  periods are ignored.
- recommended dtype `float32`; the driver converts to `float64` in the kernel.
- recommended chunks `(time=-1, y=256, x=256)`: the simulation is sequential
  in time and parallel in space, so the full time axis stays in the chunk.

## Sowing (input)

2-D `(y, x)` integer (`int32`) variable with each pixel's sowing date in the
legacy CyMP `YYYYDDD` convention (e.g. `2019135` = DOY 135 of 2019). Values
`<= 0` mark pixels that are not simulated (nodata/mask).

May live in the same store as climate or in its own store. The variable
name defaults to `sowing` (`sowing_var` in the YAML config). A date that
falls outside the climate `time` axis is not simulated.

## Soil (input)

Two exclusive YAML modes: an AquaCrop name (`soil.name`, one profile for the
grid) **or** a per-pixel zarr raster (`soil.zarr`).

The profile is deepened to crop `Zmax + 0.1` m. In name mode, compartments
are thickened as in aquacrop; in zarr mode, 0.1 m compartments are appended
with the deepest layer's properties.

### Hydraulic raster (HiHydroSoil)

Variables `ksat`, `wcsat`, `wcpf2`, `wcpf3` (aliases `Ksat`, `WCsat`,
`WCpF2`, `WCpF3`) with dims `(depth, y, x)` aligned to climate.

| var     | AquaCrop unit | HiHydroSoil source             |
|---------|---------------|--------------------------------|
| `ksat`  | mm/d          | Ksat cm/d × 10                 |
| `wcsat` | m³/m³         | WCsat → `th_s`                 |
| `wcpf2` | m³/m³         | WCpF2 → `th_fc`                |
| `wcpf3` | m³/m³         | WCpF3 → `th_wp`                |

Coord `depth` with canonical labels `0-5`, `5-15`, `15-30`, `30-60`,
`60-100` (required) and `100-200` (optional). Accepted aliases:
`000-005cm`, `0-5cm`, `05-15cm`, `5-15cm`, `15-30cm`, `30-60cm`,
`60-100cm`, `100-200cm`.

Each band becomes one compartment (`dz` = 5, 10, 15, 30, 40 cm). Integer
HiHydroSoil v2 GeoTIFF: × `0.0001` (WC) and × `0.001` (Ksat, already includes
cm/d → mm/d). Float WC in [0, 1] does not re-apply `0.0001`; Ksat still
converts cm/d → mm/d if `soil.ksat_unit` is `cm/d` (default; `mm/d`
leaves float Ksat unchanged).

`soil.scale_factors` maps a hydraulic name to a multiplier: `ksat`,
`wcsat`, `wcpf2`, `wcpf3`. YAML keys are lowercased. A name listed there
replaces the integer scale and the `ksat_unit` conversion for that
variable. The map is applied only in this hydraulic branch. An AquaCrop
preset (`soil.name`) and a texture raster ignore `soil.scale_factors`
and `soil.ksat_unit`.

2-D grids (no `depth`) are a homogeneous 12 × 0.1 m profile.

### Texture raster

Variables `sand`, `clay`, and optionally `silt` / `orgmat` (aliases
`areia`, `argila`, `silte`). Homogeneous 2-D or `(depth, y, x)` on the same
bands. Percent 0–100 or fractions 0–1. The PTF is Saxton & Rawls (2006), as
in AquaCrop-OSPy `Soil.add_layer_from_texture` (sand + clay + organic matter;
silt only checks that the sum is ≈ 100%).

A pixel with NaN in the soil is not simulated (`status = 1`), even if sowing
is valid.

## Crop parameters (input, optional)

Store aligned to climate with one data variable `crop` and dims
`(param, y, x)`. Each `param` name is an AquaCrop `Crop` attribute already
stored in the kernel vector (`HI0`, `WP`, `Zmax`, `Maturity`, `CGC`, …).
Any name in that map is accepted. A name outside it is an error.

Three AquaCrop vectors of length 4 are one layer each: `p_up1`–`p_up4`,
`p_lo1`–`p_lo4`, `fshape_w1`–`fshape_w4`.

`fCO2` and the CO2 concentration are not layers; they come from the sowing
year. Names ending in `CD` (`MaturityCD`, …) are not layers either. On a
calendar-day pixel (`CalendarType` 1), an override of `Maturity`,
`MaxCanopy`, `CanopyDevEnd`, `HIstart`, `HIend`, `YldForm`, or `Flowering`
is copied into the matching calendar-day slot.

`crop_name` is still required. A missing layer, or a NaN cell, keeps that
parameter from the named crop. A NaN does not mask the pixel. Without this
store every pixel uses the named crop alone. Soil compartments are deepened
to the deepest finite `Zmax` in the cube.

## Irrigation (input, optional)

Absent irrigation is method 0 (rainfed). A uniform strategy lives in the
YAML `irrigation` block. A zarr `(param, y, x)` with data variable
`irrigation` overrides that vector per pixel. A missing layer, or a NaN
cell, keeps the YAML value. A NaN does not mask the pixel.

| param | meaning |
|-------|---------|
| `method` | 0 rainfed, 1 soil-moisture targets, 2 fixed interval, 3 schedule, 4 net, 5 constant depth |
| `wet_surf` | soil surface wetted by irrigation (%) |
| `app_eff` | application efficiency (%) |
| `max_irr` | maximum depth per day (mm) |
| `max_irr_season` | maximum depth over the season (mm); ignored by method 4 |
| `smt0`–`smt3` | soil-moisture targets (% of TAW) for growth stages 1–4 (method 1) |
| `interval` | days between events (method 2) |
| `net_irr_smt` | root-zone moisture to maintain (% of TAW, method 4) |
| `depth` | constant daily depth (mm, method 5) |

Method 3 reads a separate store: variable `depth` (mm), dims
`(time, y, x)`. `run_grid` requires matching dates and spatial coordinates
in the same order. Equivalent floating labels match, including the same
0.1° axis stored as `float32` in one store and `float64` in the other. A
spatial axis may be unlabeled if it is unlabeled in both stores. 0 is a
day without an event. A non-finite cell is read as 0.
The kernel indexes this series by the climate day, not by days after
planting. Method 3 requires the schedule. Methods 0, 1, 2, 4 and 5 do
not read it.

The `YYYYDDD` sowing raster is the one-date input. The YAML `clock`
block repeats seasons from `mm/dd` planting and harvest dates across
the climate window, including a season that crosses 1 January. With
`clock.planting_date` set, sowing may be omitted. Seasonal records are
written to group `season`: `dry_yield`, `fresh_yield`, `yield_pot`,
`irr_cum`, `harvest_step` (last growing day) and `harvest_day` (the
recorded harvest date index).

One season per pixel. The YAML `groundwater` block carries a water
table: one depth is constant, `method: constant` holds each depth until
the next date, and `method: variable` interpolates between dates. The
depth is metres. With the table on, field capacity is adjusted, roots
stop at the table (and stay at least at `Zmin`), capillary rise follows
infiltration, and groundwater inflow follows transpiration. `aCR` and
`bCR` use the AquaCrop v7 soil-class formulas. `fshape_cr` is the
capillary shape factor. The YAML `soil` block can turn on tile
drainage: after drainage, compartments whose midpoint is at or below
`drain_depth` lose `drain_coeff` of the water above `drain_target`
(`null` means field capacity). That water is lateral outflow. The YAML `field` block
carries bunds, mulches and runoff. Bunds pond water up to `z_bund`
(stored in millimetres; the YAML height is metres). Initial
`bund_water` (mm) is capped at that height and becomes the season's
starting surface storage. Water above the bund height runs off.
Mulches scale potential soil evaporation by
`1 - f_mulch * mulch_pct / 100` while the surface is dry, and that
reduction does not combine with partial irrigation wetting: the
smaller potential is kept. `sr_inhb` skips the curve-number split.
`curve_number_adj_pct` shifts the curve number before the
antecedent-moisture adjustment.

## Outputs

A `YYYYDDD` run writes one season per pixel. A `clock` run writes one
seasonal record per season in group `season`, and the root fields hold
the last closed season. Irrigation follows the
method above; method 0 applies none.

Final fields are `(y, x)`: `dry_yield`, `fresh_yield`, `yield_pot`
(float32, tonne/ha), `biomass`, `biomass_ns` (float32, g/m²), `hi_adj`
(float32, -), `irr_cum` (float32, mm), `dap_end` (int16, days after planting), `status` (int8).

`irr_cum` is the seasonal total: gross irrigation for methods 0–3 and 5,
net irrigation (including day-1 pre-irrigation) for method 4.

`status`:

| code | meaning |
|------|---------|
| 0 | Season closed: the crop reached maturity, the canopy died, the harvest date arrived, or days after planting reached `max_season_days`. |
| 1 | Not simulated: sowing is `<= 0`, the sowing date falls outside the climate `time` axis, or the soil pixel is NaN. Other final fields stay 0. |
| 2 | GDD calendar was not built (`CalendarType` 2). Growing degree-days never rise strictly above maturity, or that crossing falls on day 365 or later of the season. A calendar-day crop (`CalendarType` 1) keeps the calendar prepared in Python. Other final fields stay 0. |
| 3 | The climate series ended before maturity, canopy death, or the `max_season_days` cap. Final fields hold the season accumulated through the last climate day. |
| 4 | A non-finite weather value (NaN or infinity) was needed by the GDD calendar or daily simulation. Other final fields stay 0. |

Optional daily fields are `(time, y, x)`, float32, in group `daily` of
the same store: `canopy_cover` (-), `biomass` (g/m²), `z_root` (m),
`gdd_cum` (°C day), `es` (mm), `tr` (mm), `wr` (mm), `irr` (mm),
`surface_storage` (mm), `runoff` (mm), `z_gw` (m), `cr` (mm),
`gw_in` (mm), `tile_drain` (mm). `z_gw` is the water-table depth and
is NaN when the table is off. `cr` is capillary rise, `gw_in` is
groundwater inflow, and `tile_drain` is lateral outflow. `surface_storage` is water
still ponded at the end of the day, after evaporation and
transpiration; it stays 0 when bunds are off. `runoff` is that day's
surface runoff. With bunds on, the curve-number split is skipped and
only water above the bund height runs off. Stress coefficients are
dimensionless, from 0 to 1, where 1 is no stress:

| var | step that applies it |
|-----|----------------------|
| `ksw_exp` | canopy expansion, before soil evaporation |
| `ksw_sen` | senescence trigger, same canopy step |
| `ksw_sto` | stomatal coefficient at the transpiration step |
| `ks_cold` | cold stress multiplied into potential transpiration |
| `ksw_pol` | pollination water stress, after root extraction |
| `kst_polh` | heat stress on pollination |
| `kst_polc` | cold stress on pollination |

The four water-stress coefficients are not one snapshot. Soil water
changes between canopy growth, transpiration and harvest index, and each
value is the coefficient that step used. A day outside that pixel's
season is `NaN`. A pixel with status 1, 2 or 4 is `NaN` on every day.
