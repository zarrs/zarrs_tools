# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Add `overwrite` as an alias for `erase` in `zarrs_filter --exists`

### Changed
- **Breaking**: `overwrite` is now an alias for `erase` in `zarrs_ome --exists`, and deletes the whole output, including non-Zarr files
  - An input inside the output group is refused

### Fixed
- Fix zeros in `--chunk-shape` and `--shard-shape` matching the input shape instead of the output shape in `zarrs_filter {crop,downsample}`
- Fix `zarrs_{reencode,filter,ome}` panicking if `--shard-shape` is set and the array has an empty dimension
- Fix `zarrs_{reencode,filter,ome}` erasing their own input if it overlaps an output: overlapping paths are now refused
- Fix `zarrs_filter` failing if a filter chain reuses an intermediate path with a different encoding
- Fix `zarrs_{reencode,filter,ome}` panicking after emptying the output directory if the output path is a symlink to it
- Fix `zarrs_validate` reporting a difference if chunks differ only in elements outside the array

## [0.9.0] - 2026-12-21

### Added
- Add generated CLI reference docs in `docs/cli/`
- Add a `__usage_spec__` endpoint to each binary, which prints its [usage](https://usage.jdx.dev) spec

### Changed
- **Breaking**: Bump MSRV to 1.95
- Switch CLI argument parsing from `clap` to `usage-rs`
- Bump `zarrs` to 0.23.15
- Bump `itertools` to 0.16.0
- Bump `ome_zarr_metadata` to 0.3.1
- Bump `rayon_iter_concurrent_limit` to 0.3.0
- Bump `sysinfo` to 0.40.5
- Bump `opendal` to 0.60.0 and `zarrs_opendal` to 0.15.0

### Fixed
- Make discrete (mode) downsampling in `zarrs_filter downsample` and `zarrs_ome` deterministic: ties choose the smallest value
- Allow `ignore_input_sharding` and the gradient magnitude `operator` to be omitted in a `zarrs_filter` run configuration
- Fix a debug assertion failure in `zarrs_filter downsample` when changing the data type
- Fix `zarrs_binary2zarr` panicking for data types larger than one byte
- Fix `zarrs_info range` returning the full range of the data type (and panicking for floats) instead of the data range

## [0.8.1] - 2026-02-02

### Fixed
- switch to `windows-11-arm` runner for `aarch64-pc-windows-msvc` builds

## [0.8.0] - 2026-02-02

### Changed
- **Breaking**: Bump MSRV to 1.91
- Switch to `mimalloc` as the global allocator
- Bump `zarrs` to 0.23.0-beta.6
- Reduce monomorphisation
- Bump `sysinfo` to 0.37.2

## [0.7.9] - 2025-12-13

### Added
- Add support for changing the data type in `zarrs_reencode`, `zarrs_filter`, and `zarrs_ome`
  - Uses standard Rust numeric casting when changing between primitive data types

### Changed
- Bump `zarrs` to 0.22.10

## [0.7.8] - 2025-10-05

### Added
- Add direct I/O support to various binaries, enabled with `--direct-io` flag

## [0.7.7] - 2025-09-18

### Fixed

- Fixed GitHub artifact release / publish process

## [0.7.6] - 2025-09-18

### Added
- Add `aarch64-pc-windows-msvc` target to release artifacts
- Add trusted publishing to crates.io

### Changed
- Bump `zarrs` to 0.22.0
- Bump `zarrs_opendal` to 0.9.0
- Bump `opendal` to 0.45.0

## [0.7.5] - 2025-07-05

### Changed
- Bump `indicatif` to 0.18
- Bump `zarrs` to 0.21.2

### Fixed
- `zarrs_ome`: validate argument dimensionality against input array

## [0.7.4] - 2025-06-05

### Added
- Add `--ignore_input_sharding` to `zarrs_{reencode,filter,ome}`
  - Ignores the outer sharding codec (if present) when copying input encoding

### Changed
- Bump `zarrs` to 0.20.1

### Fixed
- `zarrs_ome`: use a fixed relative scale factor for all levels

## [0.7.3] - 2025-05-27

### Changed
- Bump `zarrs` to 0.20.0
- Bump `opendal` to 0.53.3

## [0.7.2] - 2025-05-12

### Added
- Add `--inner-chunks` mode to benchmark binaries

### Changed
- Bump `opendal` to 0.53 and `zarrs_opendal` to 0.7
- Bump `sysinfo` to 0.35
- Bump `zarrs` to 0.20.0-beta.1

### Removed
- Remove `aarch64-pc-windows-msvc` release artifact
  - Broken with `cargo-dist` which has become unmaintained

## [0.7.1] - 2025-02-24

### Added
- Add additional platforms to release artifacts
  - `aarch64-unknown-linux-gnu`

### Changed
- Bump `opendal` to 0.52 and `zarrs_opendal` to 0.6
- Bump all dependencies in lockfile
  - `zarrs` has had a number of metadata compatibility fixes with `zarr-python`

## [0.7.0] - 2025-01-12

### Added
- Add additional platforms to release artifacts
  - `aarch64-pc-windows-msvc`, `aarch64-pc-windows-msvc`, `x86_64-pc-windows-msvc`
  - Prebuilt binaries can now be installed on more platforms with `cargo binstall zarrs_tools`
- `zarrs_filter`: support central difference operator in `gradient-magnitude` filter
  - `--operator` argument accepts `sobel` (default, existing behaviour) and `central-difference`

### Changed
- Bump MSRV to 1.82
- Bump `zarrs` to 0.19
- Bump `itertools` to 0.14
- Bump `zarrs_opendal` to 0.5
- Bump `opendal` to 0.51
- Bump `sysinfo` to 0.33
- Bump `cargo-dist` to 0.28 (CD)

### Removed
- Remove `zarrs_ncvar2zarr` [#26]
  - See [#26] for reasoning

## [0.6.2] - 2024-12-13

### Changed
- Compile x86_64 linux release artifacts for manylinux_2_28

## [0.6.1] - 2024-12-10

### Changed
- Bump `ome_zarr_metadata` to 0.2.3

### Fixed
- Fix OME-Zarr version support in docs
- Skip serialising ZarrReencodingArgs dimension names if empty
- `zarrs_ome`: fix OME-Zarr metadata not being nested under the "ome" attribute

## [0.6.0] - 2024-11-23

### Added
 - Add `zarrs_validate` to check that arrays are equivalent
 - Add `--write-shape` argument to `zarrs_reencode`
   - This enables writing sharded arrays incrementally
 - Add `cargo binstall` install instructions

### Changed
 - [#12](https://github.com/LDeakin/zarrs_tools/pull/12) Bump netcdf to 0.10.2 by [@magnusuMET]
 - **Breaking**: Bump MSRV to 1.80
 - Bump `sysinfo` to 0.32
 - Bump `zarrs` to 0.18.0
 - `ncvar2zarr`:
   - Switch to output concurrency
   - **Breaking**: Rename `concurrent-blocks` argument to `concurrent-chunks`
   - **Breaking**: Removed `validate` argument
   - **Breaking**: Removed `concat-dim` argument. Concatenation is now only supported along the first (slowest varying) dimension
   - This tool is intended to be replaced by `icechunk` / `virtualizarr` when they mature
 - Move benchmark scripts and measurements to https://github.com/LDeakin/zarr_benchmarks
 - Bump `zarrs_opendal` to 0.4.0 (`opendal` 0.50)
 - Include `zarrs` version when running binaries with `-v`/`--version`
 - Cleanup `zarrs_info` docs and CLI help
 - `zarrs_ome`
   - add [OME-Zarr 0.5](https://ngff.openmicroscopy.org/0.5/) support, remove interim 0.5 version support
   - Bump `ome_zarr_metadata` to 0.2.0
   - Rename `--version` to `--ome-zarr-version`
   - Remove `--no-gaussian` argument
   - Add `--gaussian-sigma` and `--gaussian-kernel-half-size` arguments, mean downsampling is now the default
   - Map a "channel" unit to a channel type axis
 - Bump `thiserror` to 2.0.0

### Removed
 - `zarrs_info`: Remove `--time` argument

### Fixed
 - `zarrs_ome` fix axis unit parsing (broken in 0.5.3)

## [0.6.0-beta.1] - 2024-11-15

## [0.5.5] - 2024-07-31

### Added
 - Add http read support to `zarrs_reencode`

### Changed
 - Bump `opendal` to 0.48

## [0.5.4] - 2024-07-30

### Changed
 - Bump `zarrs` to 0.16.0

### Fixed
 - Fixed `zarrs_reencode` with `--shard-shape` applying existing array-to-array and bytes-to-bytes codecs as both inner and outer codecs

## [0.5.3] - 2024-07-24

### Added
 - Add `ome_zarr_metadata` dependency for OME-Zarr metadata serialisation

### Changed
 - `zarrs_reencode`: revise output and update docs
 - Update benchmarks and add plots
 - Make the help clearer for valid chunk key encoding separators in various tools

## [0.5.2] - 2024-07-10

### Changed
 - Add `--dimension-names` arg to `zarrs_filter`, `zarrs_ome`, `zarrs_reencode` to change dimension names

### Fixed
 - Remove unused `http` feature from `zarrs` dependency

## [0.5.1] - 2024-07-07

### Added
 - `zarrs_info`: add group metadata support

### Changed
 - Bump `zarrs` to 0.15.0
 - Add `HTTP` store support to most benchmark binaries/scripts

## [0.5.0] - 2024-07-02

### Added
 - Add `zarrs_info` (requires `info` feature): returns information about a Zarr array to stdout (JSON encoded)
    - Metadata
    - Array shape, data type, fill value, dimension names, attributes, etc.
    - Value range
    - Histogram

### Changed
 - Bump `zarrs` to 0.15.0-beta.1
 - Bump `rayon` to 1.10.0
 - Bump `itertools` to 0.13
 - `zarrs_ome`: add `--version` arg, supporting `0.5-dev` or `0.5-dev1`
 - Change `zarrs_ome` default output behaviour to erase
 - Update benchmarks to use `zarrs` 0.15.0-beta.1

## [0.4.2] - 2024-05-16

### Changed
 - Bump zarrs to 0.14.0
 - Disable concurrent netCDF block processing in `zarrs_ncvar2zarr`

## [0.4.1] - 2024-05-06

### Changed
 - Replace `--no_overwrite` with `--exists` in `zarrs_filter` and `zarrs_ome`
   - Both support `erase` and `exit` options
   - `zarrs_ome` also supports an `overwrite` option
 - `zarrs_{ncvar,binary}2zarr` output size change in human readable bytes
 - Change `zarrs_{filter,ome}` to multi progress bars
 - Print input path with `zarrs_{ncva2zarr,ome}`
 - Add bytes codec to encoding/reencoding help

### Removed
 - Remove `--hide-progress` from `zarrs_filter`

## [0.4.0] - 2024-04-20

### Added
 - `zarrs_filter`: apply simple image filters (transformations) to an array
 - `zarrs_ome`: convert an array to OME-Zarr
 - Add `--endianness` option to `zarrs_binary2zarr`

### Changed
 - **Breaking**: put various tools behind feature flags
 - Bump `rayon_iter_concurrent_limit` to 0.2.0
 - Various minor fixes to clap help
 - `zarrs_reencode`: add `--attributes-append` to re-encoding options
 - Bump `zarrs` to 0.13.0
 - **Breaking**: Bump MSRV to 1.75

## [0.3.0] - 2024-02-22

### Added
 - Add benchmark data generator: `scripts/generate_benchmark_array.py`
 - Add benchmark runners: `scripts/run_benchmark_read_{all,chunks}.py`
 - Add tensorstore benchmark script

### Changed
 - Bump `cargo-dist` to to 0.10.0
 - `zarrs_benchmark_read_{sync,async}`, `zarrs_binary2zarr`, `zarrs_reencode`
   - Make `--concurrent-chunks` optional, choosing optimal by default
 - `zarrs_ncvar2zarr`
   - Change `--num-parallel-blocks` to `--concurrent-blocks` and make it optional
   - Remove `--no-parallel-codecs`
 - Improve internal concurrency
 - Update benchmarks with `zarrs` v0.12.0
 - Update dependencies

## [0.2.3] - 2024-02-06

### Added
 - `--ignore_checksums` argument to `zarrs_reencode` and `zarrs_benchmark_read_{sync,async}`
   - See the [relevant zarrs docs](https://docs.rs/zarrs/latest/zarrs/#correctness-issues-with-past-versions) on fixing errant arrays encoded with old `zarrs`/`zarrs_tools` versions

### Changed
 - Bump `zarrs` to 0.11.6

## [0.2.2] - 2024-02-02

### Added
 - Use `cargo-dist` for releases

### Changed
 - Bump dependencies
   - `zarrs` to 0.11.3

### Fixed
 - Fix typos/errors in various docs files

## [0.2.1] - 2024-01-26

### Changes
- Bump `zarrs` to 0.11

## [0.2.0] - 2023-12-26

### Changes
 - Bump `zarrs` to 0.8.0
 - Increase MSRV to 1.71

## [0.1.1] - 2023-12-11

### Changes
 - Bump `zarrs` to 0.7.1 to fix build with `rust<1.74`

## [0.1.0] - 2023-12-05

### Added
 - Initial public release

[unreleased]: https://github.com/zarrs/zarrs_tools/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.9.0
[0.8.1]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.8.1
[0.8.0]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.8.0
[0.7.9]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.7.9
[0.7.8]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.7.8
[0.7.7]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.7.7
[0.7.6]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.7.6
[0.7.5]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.7.5
[0.7.4]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.7.4
[0.7.3]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.7.3
[0.7.2]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.7.2
[0.7.1]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.7.1
[0.7.0]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.7.0
[0.6.2]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.6.2
[0.6.1]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.6.1
[0.6.0]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.6.0
[0.6.0-beta.1]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.6.0-beta.1
[0.5.5]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.5.5
[0.5.4]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.5.4
[0.5.3]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.5.3
[0.5.2]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.5.2
[0.5.1]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.5.1
[0.5.0]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.5.0
[0.4.2]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.4.2
[0.4.1]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.4.1
[0.4.0]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.4.0
[0.3.0]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.3.0
[0.2.3]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.2.2
[0.2.2]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.2.2
[0.2.1]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.2.1
[0.2.0]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.2.0
[0.1.1]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.1.1
[0.1.0]: https://github.com/LDeakin/zarrs_tools/releases/tag/v0.1.0

[@magnusuMET]: https://github.com/magnusuMET

[#26]: https://github.com/LDeakin/zarrs_tools/pull/26
