<div align="center">
<a href="https://github.com/Paloschi/aquagrid"><img alt="AquaGrid" src="https://img.shields.io/badge/AquaGrid-raster%20AquaCrop-0F766E?style=for-the-badge&labelColor=134E4A"></a>
<h1>AquaGrid</h1>
<p><strong>Pixel-wise AquaCrop on rasters: zarr in, Numba kernels out — CPU or GPU.</strong></p>
<p>
<a href="https://pypi.org/project/aquagrid/"><img alt="PyPI" src="https://img.shields.io/pypi/v/aquagrid.svg?style=flat-square&color=0F766E"></a>
<a href="https://github.com/Paloschi/aquagrid/actions/workflows/test.yml"><img alt="Tests" src="https://github.com/Paloschi/aquagrid/actions/workflows/test.yml/badge.svg?branch=main"></a>
<img alt="Python" src="https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white">
<a href="#license-and-attribution"><img alt="License" src="https://img.shields.io/badge/license-MIT-0F766E?style=flat-square"></a>
<img alt="Visitors" src="https://api.visitorbadge.io/api/visitors?path=github.com%2FPaloschi%2Faquagrid&label=Visitors&countColor=%230F766E&style=flat">
<a href="https://pepy.tech/projects/aquagrid"><img alt="Downloads" src="https://img.shields.io/pepy/dt/aquagrid"></a>
</p>
<p>
<img alt="Numba" src="https://img.shields.io/badge/Numba-CPU%20%7C%20CUDA-00A3E0?style=flat-square">
<img alt="NumPy" src="https://img.shields.io/badge/NumPy-1.26%2B-013243?style=flat-square&logo=numpy&logoColor=white">
<img alt="xarray" src="https://img.shields.io/badge/xarray-2026.9%2B-4D8BBD?style=flat-square">
<img alt="zarr" src="https://img.shields.io/badge/zarr-3%2B-F9C642?style=flat-square&labelColor=1A1A1A">
<img alt="Dask" src="https://img.shields.io/badge/Dask-2024%2B-FFC107?style=flat-square&logo=dask&logoColor=black">
<img alt="pytest" src="https://img.shields.io/badge/pytest-8-0A9EDC?style=flat-square&logo=pytest&logoColor=white">
<img alt="AquaCrop-OSPy" src="https://img.shields.io/badge/AquaCrop--OSPy-3.x-0F766E?style=flat-square">
</p>
<p>
<img alt="Scope" src="https://img.shields.io/badge/scope-irrigation%20%7C%20clock-134E4A?style=flat-square">
<img alt="Parity" src="https://img.shields.io/badge/parity-1e--12%20vs%20OSPy-0F766E?style=flat-square">
<a href="https://www.conventionalcommits.org/"><img alt="Conventional Commits" src="https://img.shields.io/badge/commits-conventional-FE5196?style=flat-square&logo=conventionalcommits&logoColor=white"></a>
</p>
<p>
<a href="#quick-start">Quick start</a> ·
<a href="#yaml-config">Config</a> ·
<a href="#architecture">Architecture</a> ·
<a href="#io-schema">Schema</a> ·
<a href="#testing">Testing</a> ·
<a href="#citing-this-project">Citing</a> ·
<a href="#license-and-attribution">License</a>
</p>
</div>

<p align="center">
<img src="docs/images/example-field.png" alt="Soybean field at 30 m: MapBiomas Solo collection 3 clay on the left, AquaCrop dry yield on the right" width="920">
</p>

---

## Support

If you find AquaGrid useful for your work, consider supporting its development through GitHub Sponsors:

<p align="center">
<a href="https://github.com/sponsors/Paloschi"><img alt="Sponsor" src="https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white"></a>
</p>

---

Climate as zarr cubes `(time, y, x)`, per-pixel sowing dates `(y, x)`, zarr
outputs. Daily-step kernels from
[AquaCrop-OSPy](https://github.com/aquacropos/aquacrop) 3.x are vendored and
recompiled with Numba — `njit` + `prange` on CPU (one thread per pixel) and
`numba.cuda` on GPU — with **bit-exact parity** against AquaCrop-OSPy
(`tests/test_parity.py`).

This is **not** official FAO AquaCrop and not an aquacropos extension. It
started in [CyMP](https://github.com/Paloschi/CyMP) (Unioeste-LEA).

| Layer      | Stack                                                                      |
| ---------- | -------------------------------------------------------------------------- |
| Language   | **Python 3.11 and 3.12**                                                   |
| Kernels    | **Numba** (`njit` + `prange` / `numba.cuda`)                               |
| Arrays     | **NumPy**, **xarray**, **zarr**, **Dask**                                  |
| Reference  | **AquaCrop-OSPy** ≥ 3.0.11 (crop/soil params + parity tests)               |
| CLI        | **Typer** (`aquagrid`)                                                |
| Tests      | **pytest** 8 — Ubuntu & Windows, Python 3.11 / 3.12                        |

**Current scope:** one season per pixel from a `YYYYDDD` sowing raster,
or repeated seasons from the `clock` calendar, irrigation methods 0–5 (0 is
rainfed), bunds, mulches, runoff adjustments, a water table and tile
drainage. Soil: a single AquaCrop preset **or** a
per-pixel zarr raster (HiHydroSoil hydraulics or sand/silt/clay
texture).

---

## Prerequisites

- **Python 3.11 or 3.12**
- GPU (optional): NVIDIA GPU with a CUDA driver, and `ptxas` from the CUDA
  toolkit. The GPU kernel is assembled with contracted multiply-add turned
  off so each pixel rounds like the CPU kernel.

---

## Quick start

```bash
pip install aquagrid
```

From Git (no clone, before or besides PyPI):

```bash
pip install "git+https://github.com/Paloschi/aquagrid.git"
```

For development, clone and install editable:

```bash
git clone https://github.com/Paloschi/aquagrid.git
cd aquagrid
pip install -e ".[dev]"
```

```bash
# 1. synthetic 10×10 pixels / 540 days
aquagrid synth --out ./data

# 2. config
cp examples/config.example.yaml ./data/config.yaml
# (adjust paths if needed)

# 3. run
aquagrid run --config ./data/config.yaml            # CPU
aquagrid run --config ./data/config.yaml -b gpu     # GPU
```

Output: `output.zarr` with final yield, biomass and `status` `(y, x)`
and, with `save_daily: true`, daily series `(time, y, x)` in group
`daily` (`NaN` outside that pixel's season), including water and
temperature stress. Full schema, including
status codes: [`docs/zarr-schema.md`](docs/zarr-schema.md).

### Programmatic

```python
from aquagrid.pipeline import run_grid

run_grid("climate.zarr", "sowing.zarr", "output.zarr",
         crop_name="Maize", soil_name="SandyLoam",
         backend="cpu", save_daily=False)
```

---

## CLI

| Command | Purpose |
| ------- | ------- |
| `aquagrid synth -o ./data` | Synthetic climate + sowing zarr for tests |
| `aquagrid run -c config.yaml` | Gridded simulation from YAML (`-b cpu\|gpu`) |
| `aquagrid bench` | Throughput (pixels/s), excluding JIT compile |

---

## YAML config

```yaml
climate: data/climate.zarr       # (time, y, x): tmin, tmax, precip, eto
sowing: data/sowing.zarr         # (y, x) int32 YYYYDDD; <=0 = not simulated
sowing_var: sowing               # variable name in the sowing store
initial_water_content: FC       # FC | WP | SAT, either soil mode
output: data/output.zarr

crop:
  name: Maize                    # any AquaCrop-OSPy crop
  zarr: null                     # optional (param, y, x) cube; null skips it
soil:
  name: SandyLoam                # preset; remove when zarr is a path
  zarr: null                     # hydraulic or texture raster; null uses name
  ksat_unit: cm/d                # float hydraulic Ksat: cm/d or mm/d
  scale_factors: {}              # hydraulic only, e.g. {ksat: 10}; else ignored
  fshape_cr: 16                  # capillary-rise shape factor
  tile_drainage: false           # remove water above the drain target
  drain_depth: null              # m; compartments at or below this depth
  drain_target: null             # m3/m3; null means field capacity
  drain_coeff: 1                 # fraction of the excess removed per day
irrigation:
  method: 0                      # 0 rainfed | 1 SMT | 2 interval | 3 schedule | 4 net | 5 depth
  wet_surf: 100                  # soil surface wetted by irrigation (%)
  app_eff: 100                   # application efficiency (%)
  max_irr: 25                    # maximum depth per day (mm)
  max_irr_season: 10000          # seasonal cap (mm); method 4 ignores it
  smt: [100, 100, 100, 100]      # method 1, % of TAW in four stages
  interval: 3                    # method 2, days between events
  net_irr_smt: 80                # method 4, % of TAW to maintain
  depth: 0                       # method 5, mm applied every day
  schedule: null                 # method 3 depth zarr (time, y, x); null skips it
  zarr: null                     # optional (param, y, x) cube; null skips it
field:
  bunds: false                   # pond rain behind bunds; curve-number runoff stays off
  z_bund: 0                      # bund height (m); the kernel stores millimetres
  bund_water: 0                  # initial water in the bunds (mm), capped at the height
  mulches: false                 # reduce soil evaporation where the surface is dry
  mulch_pct: 50                  # percent of the surface covered by mulch
  f_mulch: 0.5                   # evaporation reduction factor of the mulch
  sr_inhb: false                 # inhibit curve-number runoff
  curve_number_adj_pct: 0        # percent shift applied before antecedent moisture
clock:
  planting_date: null            # mm/dd; null keeps the YYYYDDD sowing raster
  harvest_date: null             # mm/dd; null uses maturity plus 30 days
  off_season: false              # keep the water balance between seasons
  switch_gdd: 0                  # 1 converts a calendar-day crop to GDD mode
  switch_gdd_type: mean          # mean | median across seasons
  plant_trigger: false           # adaptive planting
  plant_temp_thr: null           # degC; null leaves the temperature trigger off
  plant_t_window: 5              # consecutive warm days
  plant_rain_thr: null           # mm; null leaves the rain trigger off
  plant_rain_window: 5           # days of accumulated rain
  plant_max_delay: 60            # latest planting delay, days
  fallow:
    bunds: false
    z_bund: 0
    bund_water: 0
    mulches: false
    mulch_pct: 50
    f_mulch: 0.5
    sr_inhb: false
    curve_number_adj_pct: 0
groundwater:
  water_table: false             # constant or daily water-table depth
  method: constant               # constant holds each depth; variable interpolates
  dates: []                      # observation dates
  values: []                     # depth (m) on those dates

backend: cpu                     # cpu | gpu
options:
  save_daily: false
  tile: 128                      # pixels on each side of a tile
  parallel: true                 # CPU thread per pixel; GPU ignores this
  evap_time_steps: 20            # soil-evaporation substeps per day
  max_season_days: 400           # cap; reaching it records status 0
```

That block is the full set of keys `run_from_config` reads. Copy it from
[`examples/config.example.yaml`](examples/config.example.yaml).

`initial_water_content` accepts `FC`, `WP`, or `SAT` for a preset and for
a soil raster. Provide exactly one of `soil.name` and `soil.zarr`.
`soil.scale_factors` and `soil.ksat_unit` apply only when `soil.zarr` is
a hydraulic raster (`ksat`, `wcsat`, `wcpf2`, `wcpf3`); a preset or a
texture raster ignores them. `options.parallel` is the CPU
thread-per-pixel switch; the GPU backend ignores it. Status codes:
[`docs/zarr-schema.md`](docs/zarr-schema.md).

---

## Project structure

```
aquagrid/
├── docs/                    # zarr I/O schema
├── examples/                # sample YAML config
├── src/aquagrid/
│   ├── cli.py               # Typer: synth / run / bench
│   ├── pipeline.py          # zarr in → tiles → zarr out
│   ├── params.py            # Crop / Soil → kernel arrays
│   ├── soil_grid.py         # PTF + HiHydro layers → compartments
│   ├── bench.py
│   ├── engine/
│   │   ├── cpu.py           # njit + prange
│   │   ├── gpu.py           # numba.cuda
│   │   └── run.py           # shared runner over flat arrays
│   ├── kernels/
│   │   ├── impl.py          # daily step (njit / cuda.jit subset)
│   │   └── loader.py        # compile one source for both backends
│   └── io/                  # schema, validation, synthetic data
└── tests/                   # pytest: parity, grid, soil, io, gpu
```

### Where to look first

| Concern            | Location                                      |
| ------------------ | --------------------------------------------- |
| Daily AquaCrop step | `src/aquagrid/kernels/impl.py`          |
| CPU / GPU backends | `src/aquagrid/engine/`                   |
| Raster pipeline    | `src/aquagrid/pipeline.py`               |
| Crop / soil params | `src/aquagrid/params.py`                 |
| Soil rasters / PTF | `src/aquagrid/soil_grid.py`              |
| Zarr schema        | [`docs/zarr-schema.md`](docs/zarr-schema.md)  |
| Bit-exact parity   | `tests/test_parity.py`                        |

---

## Architecture

<p align="center">
<img src="docs/images/architecture.jpg" alt="AquaGrid v0.8.0 architecture: climate, sowing, soil with bunds and mulches, and irrigation with water table in; tiled into crop, soil and water-physics kernel arrays; one AquaCrop simulation per pixel on Numba CPU or CUDA with CPU/GPU parity; written to a zarr output grid with yield, biomass, status, irrigation, daily stress, bunds and mulches, and water table" width="920">
</p>

- `kernels/impl.py` — AquaCrop daily step ported to a common `njit` /
  `cuda.jit` subset (no allocation in kernels, scalar state per pixel +
  1-D compartment views). One source compiled for both backends by
  `kernels/loader.py`.
- `params.py` — flattens aquacrop `Crop` / `Soil` into kernel arrays
  (weather-independent init, including deepening the profile to
  `Zmax + 0.1`).
- GDD phenology is computed **inside the kernel per pixel** (sowing date
  changes each pixel's thermal accumulation), mirroring aquacrop
  `compute_crop_calendar`.

---

## I/O schema

| Store    | Shape        | Role |
| -------- | ------------ | ---- |
| Climate  | `(time, y, x)` | `tmin`, `tmax`, `precip`, `eto` (daily, gap-free) |
| Sowing   | `(y, x)`     | `int32` YYYYDDD; `<= 0` = mask |
| Soil     | name **or** zarr | AquaCrop preset, or hydraulic / texture raster |
| Irrigation | YAML **or** zarr | methods 0–5; optional per-pixel cube and a method-3 schedule |
| Output   | `(y, x)`     | yield, biomass, irrigation, status; optional `daily/` group |

Grids must already be aligned — AquaGrid does not reproject.
Details, units, and soil bands: [`docs/zarr-schema.md`](docs/zarr-schema.md).

---

## Benchmark

`aquagrid bench --pixels 65536 --days 540` (excluding JIT compile):

| Backend | Reference hardware | Throughput |
| ------- | ------------------ | ---------- |
| CPU (`njit` + `prange`) | Intel Core i7-13700 (all threads) | ~51k pixels/s |
| GPU (`numba.cuda`) | RTX 3060 | ~45k pixels/s |

One full season (540 days) per pixel, with the water table and tile drains off.

---

## Testing

[![Tests](https://github.com/Paloschi/aquagrid/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/Paloschi/aquagrid/actions/workflows/test.yml)

```bash
pytest            # parity vs AquaCrop-OSPy, io, grid driver, gpu (if present)
```

| File | What it covers |
| ---- | -------------- |
| `test_parity.py` | Single pixel vs AquaCrop-OSPy, 1e-12, every published final and daily field |
| `test_grid.py` | Mask, tiles, prange vs single pixel (bit-exact), crop cube vs OSPy, YAML config |
| `test_soil.py` | Hydraulic/texture zarr, Saxton–Rawls profile vs AquaCrop-OSPy |
| `test_io.py` | Synthetic I/O and schema rejections (gaps, missing variables, shape) |
| `test_gpu.py` | CPU vs GPU parity (device, or the CUDA simulator when `NUMBA_ENABLE_CUDASIM=1`) |

CI (GitHub Actions) runs on every **pull request** against `main`, and again
on push to `main`: Ubuntu and Windows × Python 3.11 / 3.12. Hosted runners
set `NUMBA_ENABLE_CUDASIM=1`, so `test_gpu.py` compiles the CUDA kernel in
the simulator instead of being skipped. A runner with a GPU should leave
that variable unset and run the same test on the device. Coverage of
`pipeline`, `io`, `params`, `soil_grid` and `engine` fails the job below
90% (`kernels/impl.py` stays outside that percentage; parity covers it).

---

## Contributing

1. Use **conventional commits** (`feat:`, `fix:`, `chore:`, `ci:`, `docs:`).
2. Put tests in the same change as the behaviour they cover.
3. Open a pull request against `main` — CI must pass before merge.

---

## Citing this project

If you use AquaGrid in research or operational work, please cite this repository:

```bibtex
@software{paloschi_aquagrid,
  author  = {Paloschi, Rennan Andres},
  title   = {AquaGrid: pixel-wise AquaCrop on rasters (Numba CPU/GPU)},
  year    = {2026},
  url     = {https://github.com/Paloschi/aquagrid},
  version = {0.8.2}
}
```

Also acknowledge [AquaCrop-OSPy](https://github.com/aquacropos/aquacrop) (and FAO AquaCrop) for the underlying crop water-productivity model that the kernels follow.


---

## License and attribution

**MIT.** Kernels in `src/aquagrid/kernels/impl.py` are derived from
[AquaCrop-OSPy](https://github.com/aquacropos/aquacrop) (**Apache-2.0**).
