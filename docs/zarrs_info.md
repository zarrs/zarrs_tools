# zarrs_info

Get information about a Zarr array or group.

## Installation
`zarrs_info` is installed with the `info` feature of `zarrs_tools`.

### Prebuilt Binaries
```bash
# Requires cargo-binstall https://github.com/cargo-bins/cargo-binstall
cargo binstall zarrs_tools
```

### From Source
```bash
cargo install --features=info zarrs_tools
```

## Usage
See the [`zarrs_info` CLI reference](cli/zarrs_info/index.md), or run `zarrs_info --help`.

## Examples

#### Data Type
```bash
zarrs_info array.zarr data-type
```
```text
{
  "data_type": "uint16"
}
```

### Array Shape
```bash
zarrs_info array.zarr shape
```
```text
{
  "shape": [
    1243,
    1403,
    1510
  ]
}
```

### Data Range
```bash
zarrs_info array.zarr range
```
```text
{
  "min": 0,
  "max": 65535
}
```
