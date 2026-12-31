# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.0] - 2026-12-31

### Added

- Multi-season clock: planting and harvest dates in `mm/dd` across the climate window, including a season that crosses 1 January. A season ends at maturity, canopy death, or the harvest date. One seasonal record per season stores the harvest date and harvest step.
- Off-season water balance with fallow field management. With off-season off, the next planting restores the configured initial water content.
- Each planting resets crop state, recomputes `fCO2` from that season's year, and rebuilds the GDD calendar from the coming season.
- Adaptive planting from the temperature and rain triggers, and `SwitchGDD` conversion of a calendar-day crop to GDD mode. The `YYYYDDD` sowing raster remains the one-date input.

### Changed

- README benchmark throughput on the reference hardware: ~51k pixels/s on CPU and ~45k pixels/s on GPU.

## [0.8.2] - 2026-12-22

### Fixed

- Reject method-3 irrigation schedules whose `time`, `y` or `x` coordinates do not match the climate grid. Equivalent floating labels still match.

## [0.8.1] - 2026-12-22

### Changed

- Replace the README architecture diagram with the v0.8.0 figure covering irrigation, bunds, mulches, the water table, and tile drainage.

### Fixed

- Mark pixels that need a non-finite weather value with status 4. Other final fields stay 0 and daily outputs stay NaN.

## [0.8.0] - 2026-12-13

### Added

- Water table with adjusted field capacity, capillary rise, groundwater inflow, a root-depth cap, and tile drainage. Daily `z_gw`, `cr`, `gw_in` and `tile_drain` are written when `save_daily` is true.

## [0.7.0] - 2026-11-27

### Fixed

- GPU soil-water updates are assembled without contracted multiply-add, so they round like the CPU kernel and AquaCrop-OSPy.

### Added

- Mulches on soil evaporation, curve-number runoff inhibition, and a curve-number percentage applied before the antecedent-moisture adjustment.

## [0.6.0] - 2026-11-27

### Added

- Bunds. Rainfall produces no curve-number runoff, infiltration ponds water up to the bund height, and daily `surface_storage` and `runoff` are written when `save_daily` is true.

## [0.5.0] - 2026-11-16

### Added

- Daily water-stress and temperature-stress coefficients (`ksw_exp`, `ksw_sto`, `ksw_sen`, `ksw_pol`, `kst_polh`, `kst_polc`, `ks_cold`) in the `daily` group when `save_daily` is true.

## [0.4.1] - 2026-11-11

### Added

- Parity tests for irrigation methods 1–5 on the CUDA kernel, and for day-1 pre-irrigation starting at wilting point.

## [0.4.0] - 2026-11-11

### Added

- Irrigation methods 0–5 from AquaCrop-OSPy, with seasonal `irr_cum` and daily `irr`.

## [0.3.2] - 2026-10-19

### Changed

- Cache compiled CPU kernels on disk so a later process loads them instead of compiling again.

## [0.3.1] - 2026-10-07

### Fixed

- Read `__version__` from the installed package metadata. The 0.3.0 wheel still reported 0.2.0.
- Point the license attribution and the README citation at the 0.3.0 tree.

### Changed

- Cap supported Python at 3.11 and 3.12 (`requires-python` is `>=3.11,<3.13`), the interpreters the release workflow runs.
- Publish the GitHub Release from this section, after PyPI accepts the files.
- Document every `run_from_config` key and the four output `status` codes.
- Lock the status comment, the `run_grid` docstring, the release changelog pattern, and the README Python lines to the kernel and the CI matrix.

## [0.3.0] - 2026-10-07

### Added

- Optional crop-parameter zarr `(param, y, x)` so each pixel can override AquaCrop crop attributes.

### Changed

- Require xarray 2026.9 and zarr 3. xarray 2026.9 dropped the zarr 2 compatibility layer.

## [0.2.0] - 2026-09-22

### Changed

- Rename the project to AquaGrid. The distribution, import, and command are `aquagrid`.

## [0.1.1] - 2026-09-16

### Changed

- PyPI-friendly README hero (HTML only inside the centered block; version badge from PyPI).
- CI matrix again covers Ubuntu and Windows on Python 3.11 and 3.12.

## [0.1.0] - 2026-09-16

### Added

- Initial AquaGrid package: zarr climate/sowing in, Numba CPU and GPU
  kernels, YAML CLI, and pytest suite with bit-exact AquaCrop-OSPy parity.

[Unreleased]: https://github.com/Paloschi/aquagrid/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/Paloschi/aquagrid/compare/v0.8.2...v0.9.0
[0.8.2]: https://github.com/Paloschi/aquagrid/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/Paloschi/aquagrid/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/Paloschi/aquagrid/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/Paloschi/aquagrid/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/Paloschi/aquagrid/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/Paloschi/aquagrid/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/Paloschi/aquagrid/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/Paloschi/aquagrid/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/Paloschi/aquagrid/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/Paloschi/aquagrid/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/Paloschi/aquagrid/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Paloschi/aquagrid/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/Paloschi/aquagrid/releases/tag/v0.1.1
[0.1.0]: https://github.com/Paloschi/aquagrid/releases/tag/v0.1.0
